import math
import re
from collections import Counter

_CAMEL_SPLIT = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize_code(text: str) -> list[str]:
    """Code-aware tokenizer: preserves full identifiers and splits snake_case / camelCase."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        lower = raw.lower()
        tokens.append(lower)
        parts = _CAMEL_SPLIT.sub("_", raw).split("_")
        if len(parts) > 1:
            for p in parts:
                pl = p.lower()
                if pl and pl != lower:
                    tokens.append(pl)
    return tokens


class BM25Index:
    """Lightweight, zero-dependency BM25Okapi index for code chunks."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter] = []
        self.idf: dict[str, float] = {}
        self.doc_lens: list[int] = []
        self.avg_dl: float = 0.0
        self.n_docs: int = 0

    def build(self, texts: list[str]) -> None:
        self.n_docs = len(texts)
        self.doc_freqs = []
        self.doc_lens = []
        df: Counter = Counter()

        for text in texts:
            toks = tokenize_code(text)
            self.doc_lens.append(len(toks))
            tf = Counter(toks)
            self.doc_freqs.append(tf)
            for term in tf:
                df[term] += 1

        self.avg_dl = sum(self.doc_lens) / max(self.n_docs, 1)
        self.idf = {
            term: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        if self.n_docs == 0:
            return []
        q_tokens = tokenize_code(query)
        scores: list[tuple[int, float]] = []

        for idx in range(self.n_docs):
            tf = self.doc_freqs[idx]
            dl = self.doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                freq = tf[term]
                idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / max(self.avg_dl, 1.0))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]
