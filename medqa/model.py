"""medqa-ja の準備と回答生成。プロンプトはモデルカードに書かれた形式に合わせる。"""
from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Iterator

REPO = "hayato-kitano/sarashina2.2-0.5b-medqa-ja"
REVISION = "d1f552b680568a2a2d7ed2de6f5123a6148aa788"  # モデルを更新したら、ここも変える
MAX_NEW_TOKENS = 512
REPETITION_PENALTY = 1.1

SYSTEM = ("あなたは医学文献に基づいて一般的な医療情報を提供するアシスタントです。"
          "診断・処方・個別の治療判断は行いません。")
NOT_FOUND = "提示された文書の中に、この質問に答える根拠が見つかりませんでした。"
INSTRUCTION = ("以下の参考文書だけを根拠に、質問に日本語で答えてください。"
               "根拠にした文書の番号を[1]のように文末に付けてください。"
               f"文書に答えがない場合は「{NOT_FOUND}」と答えてください。")
_SPECIAL = re.compile(r"<\|[^|<>]*\|>|</?s>|<(?:unk|pad|sep|cls|mask)>")


def build_prompt(question: str, docs: list[str]) -> str:
    """モデルのチャットテンプレートと同じ文字列を組み立てる。"""
    question = _SPECIAL.sub("", question).strip()
    refs = "\n\n".join(f"[{i}] {d}" for i, d in enumerate(docs, 1))
    user = f"{INSTRUCTION}\n\n{refs}\n\n質問：{question}"
    return f"<|system|>{SYSTEM}</s><|user|>{user}</s><|assistant|>"


def prepare_model() -> Path:
    """int8 に変換したモデルのフォルダーを返す。なければダウンロードして変換する。"""
    root = Path(os.environ.get("MEDQA_CACHE", Path.home() / ".cache" / "medqa-chat"))
    dst = root / f"int8-{REVISION[:8]}"
    if (dst / "model.bin").exists():
        return dst
    root.mkdir(parents=True, exist_ok=True)
    local = os.environ.get("MEDQA_SOURCE")  # 動作確認用：手元のモデルを使う
    work = Path(tempfile.mkdtemp(dir=root))
    try:
        src = Path(local) if local else work
        if not local:
            from huggingface_hub import hf_hub_download
            for name in ("config.json", "tokenizer.json", "model.safetensors"):
                hf_hub_download(REPO, name, revision=REVISION, local_dir=work)
        subprocess.run([sys.executable, "-m", "medqa.convert", str(src), str(dst)],
                       check=True, cwd=Path(__file__).resolve().parents[1])
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return dst


def _release_memory() -> None:
    """読み込みに使った不要なメモリを OS に返す（Linux のみ。約 500MB 減る）。"""
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass


class MedQA:
    def __init__(self, path: Path):
        import ctranslate2
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.generator = ctranslate2.Generator(
            str(path), device="cpu", compute_type="int8",
            inter_threads=1, intra_threads=min(os.cpu_count() or 1, 4))
        _release_memory()
        self.lock = threading.Lock()  # 同時に使われても 1 件ずつ処理し、メモリを増やさない

    def encode(self, text: str) -> list[str]:
        return self.tokenizer.encode(text, add_special_tokens=False).tokens

    def stream(self, question: str, docs: list[str]) -> Iterator[str]:
        """回答を少しずつ返す。"""
        with self.lock:
            ids: list[int] = []
            shown = ""
            steps = self.generator.generate_tokens(
                self.encode(build_prompt(question, docs)), max_length=MAX_NEW_TOKENS,
                sampling_topk=1, repetition_penalty=REPETITION_PENALTY)
            try:
                for step in steps:
                    if step.token == "</s>":
                        break
                    ids.append(step.token_id)
                    text = self.tokenizer.decode(ids, skip_special_tokens=True)
                    if text.endswith("\ufffd") or not text.startswith(shown):
                        continue  # 文字の途中なので、次のトークンを待つ
                    if len(text) > len(shown):
                        yield text[len(shown):]
                        shown = text
            finally:
                steps.close()


def cited_numbers(answer: str, n_docs: int) -> list[int]:
    """回答に書かれた [1] などの番号のうち、実在する文書の番号を返す。"""
    found = {int(x) for x in re.findall(r"[\[［](\d+)[\]］]", answer)}
    return sorted(n for n in found if 1 <= n <= n_docs)
