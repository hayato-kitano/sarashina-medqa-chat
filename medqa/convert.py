"""medqa-ja を CTranslate2 の int8 形式へ変換する（PyTorch 不要）。

Streamlit の公開環境はメモリの上限が約 2.7GB のため、約 1.6GB ある元のモデルを
そのまま載せず、重みを 1 つずつ読み込んで int8 に変換し、約半分の大きさにして使う。
変換は別プロセスで実行するので、使ったメモリは変換後に解放される。

使い方: python -m medqa.convert <元モデルのフォルダー> <出力先フォルダー>
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Iterator

import numpy as np


class SafeTensors:
    """safetensors を 1 テンソルずつ float32 で読む（bf16 / f16 / f32 対応）。"""

    def __init__(self, folder: Path):
        self.index: dict[str, tuple[Path, int, dict]] = {}
        for path in sorted(folder.glob("*.safetensors")):
            with open(path, "rb") as f:
                size = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(size))
            for name, info in header.items():
                if name != "__metadata__":
                    self.index[name] = (path, 8 + size, info)
        if not self.index:
            raise FileNotFoundError(f"safetensors がありません: {folder}")

    def rows(self, name: str, step: int = 4096) -> Iterator[np.ndarray]:
        """step 行ずつ返す。大きな行列をまとめて float32 にしない。"""
        path, base, info = self.index[name]
        kinds = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}
        if info["dtype"] not in kinds:
            raise ValueError(f"未対応の形式です: {name} {info['dtype']}")
        shape = info["shape"]
        width = int(np.prod(shape[1:], dtype=np.int64))
        dtype = np.dtype(kinds[info["dtype"]])
        with open(path, "rb") as f:
            f.seek(base + info["data_offsets"][0])
            for start in range(0, shape[0], step):
                n = min(step, shape[0] - start)
                x = np.frombuffer(f.read(n * width * dtype.itemsize), dtype)
                if info["dtype"] == "BF16":
                    x = (x.astype(np.uint32) << 16).view(np.float32)
                yield x.astype(np.float32).reshape([n, *shape[1:]])

    def get(self, name: str) -> np.ndarray:
        return np.concatenate(list(self.rows(name)))


def _set_int8(spec, weights: SafeTensors, *names: str) -> None:
    """行ごとの最大値で int8 に量子化する（CTranslate2 の int8 と同じ計算）。

    names が複数なら縦につなげる（q・k・v を 1 つの行列にまとめるため）。
    """
    values, scales = [], []
    for name in names:
        for x in weights.rows(name):
            amax = np.abs(x).max(axis=1)
            amax[amax == 0] = 127.0
            scale = (127.0 / amax).astype(np.float32)
            x *= scale[:, None]
            values.append(np.rint(x, out=x).astype(np.int8))
            scales.append(scale)
    spec.weight = np.concatenate(values)
    spec.weight_scale = np.concatenate(scales)


def convert(src: Path, dst: Path) -> None:
    from ctranslate2.specs import common_spec, transformer_spec
    from tokenizers import Tokenizer

    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "llama" or cfg.get("attention_bias") or cfg.get("mlp_bias"):
        raise ValueError("バイアスなしの Llama 形式のモデルだけに対応しています。")
    rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    if rope.get("rope_type", "default") != "default":
        raise ValueError("RoPE scaling には対応していません。")
    heads = cfg["num_attention_heads"]
    kv = cfg.get("num_key_value_heads") or heads

    spec = transformer_spec.TransformerDecoderModelSpec.from_config(
        cfg["num_hidden_layers"], heads,
        activation=common_spec.Activation.SWISH, pre_norm=True, ffn_glu=True, rms_norm=True,
        rotary_dim=0, rotary_interleave=False,
        rotary_base=float(rope.get("rope_theta") or cfg.get("rope_theta") or 10000),
        num_heads_kv=None if kv == heads else kv,
    )
    weights = SafeTensors(src)
    dec = spec.decoder
    dec.scale_embeddings = False
    _set_int8(dec.embeddings, weights, "model.embed_tokens.weight")
    dec.layer_norm.gamma = weights.get("model.norm.weight")
    head = "lm_head.weight" if "lm_head.weight" in weights.index else "model.embed_tokens.weight"
    _set_int8(dec.projection, weights, head)
    for i, layer in enumerate(dec.layer):
        p = f"model.layers.{i}."
        attn = layer.self_attention
        attn.layer_norm.gamma = weights.get(p + "input_layernorm.weight")
        layer.ffn.layer_norm.gamma = weights.get(p + "post_attention_layernorm.weight")
        _set_int8(attn.linear[0], weights, *[f"{p}self_attn.{k}_proj.weight" for k in "qkv"])
        _set_int8(attn.linear[1], weights, p + "self_attn.o_proj.weight")
        _set_int8(layer.ffn.linear_0, weights, p + "mlp.gate_proj.weight")
        _set_int8(layer.ffn.linear_0_noact, weights, p + "mlp.up_proj.weight")
        _set_int8(layer.ffn.linear_1, weights, p + "mlp.down_proj.weight")

    tok = Tokenizer.from_file(str(src / "tokenizer.json"))
    vocab = [tok.id_to_token(i) or f"<extra_id_{i}>" for i in range(cfg["vocab_size"])]
    spec.register_vocabulary(vocab)
    spec.config.bos_token = tok.id_to_token(cfg["bos_token_id"])
    spec.config.eos_token = tok.id_to_token(cfg["eos_token_id"])
    spec.config.unk_token = "<unk>"
    spec.config.layer_norm_epsilon = cfg["rms_norm_eps"]
    spec.validate()

    # 途中で止まっても壊れたモデルが残らないよう、一時フォルダーに書いてから名前を変える
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    spec.save(str(tmp))
    shutil.copy(src / "tokenizer.json", tmp / "tokenizer.json")
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
