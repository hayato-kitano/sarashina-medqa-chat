"""6 文書の検索。文書が少ないので、追加のモデルを使わず文字の一致で探す（BM25）。

質問の重要な語が文書にどれだけ含まれるか（coverage）も調べ、低ければ回答を保留する。
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TOP_K = 3
MIN_COVERAGE = 0.5
DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"

# 内容を表さない語。検索では数えない
_STOP = re.compile(r"教えて|何|違い|方法|病気|状態|意味|一般的|目安|必要|場合|最新|今|私|主な|説明|種類|特徴|本当|数値|表す|定義|用い|使[うえっ]|文書|基本|利点|人")
# 文書での書き方に合わせる言い換え
_SYNONYMS = [
    (r"ヘモグロビンa1c|グリコヘモグロビン", "hba1c"), (r"悪玉コレステロール", "ldlコレステロール"),
    (r"善玉コレステロール", "hdlコレステロール"), (r"中性脂肪", "トリグリセライド"),
    (r"学校を休む|登校", "出席停止"), (r"塩分を(控え|減ら)\w*|塩分制限|減塩", "減塩"),
    (r"インフル(?!エンザ)", "インフルエンザ"), (r"血圧が高い|高い血圧", "高血圧"),
    (r"コレステロールが高い", "脂質異常症 コレステロール"), (r"測れば|測り方|測る", "測定"),
    (r"基準値?", " 診断 "), (r"慢性腎臓病\(ckd\)|ckd", "慢性腎臓病"),
]
_RUN = re.compile(r"[a-z0-9.\-]+|[ァ-ヶー]+|[一-龥々]+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    for pattern, to in _SYNONYMS:
        text = re.sub(pattern, to, text)
    return text


def terms(text: str, query: bool = False) -> list[str]:
    """英数字は語のまま、漢字とカタカナは 2 文字ずつに分ける。"""
    text = normalize(text)
    if query:
        text = _STOP.sub(" ", text)
    out: list[str] = []
    for run in _RUN.findall(text):
        run = run.strip(".-")
        if not run:
            continue
        if re.match(r"[a-z0-9]", run) or len(run) <= 2:
            out.append(run)
        else:
            out += [run[i:i + 2] for i in range(len(run) - 1)]
    return out


@dataclass(frozen=True)
class Chunk:
    title: str
    heading: str
    text: str
    license: str
    updated: str

    @property
    def prompt_text(self) -> str:
        # 箇条書きで始まる節だけ見出しを付ける（付けると見出しも回答に写されやすいため）
        return f"{self.heading}\n{self.text}" if self.text.startswith("- ") else self.text


@dataclass(frozen=True)
class Result:
    chunks: list[Chunk]
    coverage: float

    @property
    def enough(self) -> bool:
        return bool(self.chunks) and self.coverage >= MIN_COVERAGE


def load_chunks(folder: Path = DOCS_DIR) -> list[Chunk]:
    """Markdown を見出しごとに分ける。"""
    chunks = []
    for path in sorted(folder.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        m = re.match(r"---\n(.*?)\n---\n", raw, flags=re.S)
        meta = {}
        if m:
            for line in m.group(1).splitlines():
                key, _, value = line.partition(":")
                meta[key.strip()] = value.strip().strip('"')
        body = raw[m.end():] if m else raw
        title = re.sub(r"（.*?）$", "", meta.get("title", path.stem))
        for sec in re.split(r"^# ", body, flags=re.M):
            heading, _, text = sec.strip().partition("\n")
            if text.strip():
                chunks.append(Chunk(title, heading.strip(), text.strip(),
                                    meta.get("license", ""), meta.get("updated", "")))
    return chunks


class Searcher:
    def __init__(self, chunks: list[Chunk] | None = None):
        self.chunks = load_chunks() if chunks is None else chunks
        self.tf = [Counter(terms(f"{c.title} {c.heading} {c.heading} {c.text}")) for c in self.chunks]
        self.size = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.size) / max(len(self.size), 1)
        self.df = Counter(t for tf in self.tf for t in tf)

    def _idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log(1 + (len(self.chunks) - n + 0.5) / (n + 0.5))

    def search(self, question: str, top_k: int = TOP_K) -> Result:
        q = set(terms(question, query=True))
        if not q:
            return Result([], 0.0)
        scored = []
        for i, tf in enumerate(self.tf):
            norm = 1.2 * (0.25 + 0.75 * self.size[i] / self.avg)
            scored.append((sum(self._idf(t) * tf[t] * 2.2 / (tf[t] + norm) for t in q if t in tf), i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        hits = [i for s, i in scored[:top_k] if s > 0]
        if not hits:
            return Result([], 0.0)
        total = sum(self._idf(t) for t in q)
        coverage = max(sum(self._idf(t) for t in q if t in self.tf[i]) for i in hits) / total
        return Result([self.chunks[i] for i in hits], coverage)
