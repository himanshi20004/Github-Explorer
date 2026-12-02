import math
import os
import re
from collections import Counter

import faiss
import numpy as np

from chunker import chunk_file
from embedder import EMBED_DIM, client as cohere_client, embed_query, embed_texts

# Optional Cohere API rerank (disabled by default to preserve free-tier quota)
ENABLE_COHERE_RERANK = os.getenv("ENABLE_COHERE_RERANK", "false").lower() == "true"

_CAMEL_SPLIT = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize_code(text: str) -> list[str]:
    """Code-aware tokenizer: preserves full identifiers and splits snake_case / camelCase."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        lower = raw.lower()
        tokens.append(lower)
        # Split camelCase & snake_case into sub-tokens for better keyword recall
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


class RepoVectorStore:
    def __init__(self):
        self.index: faiss.Index | None = None
        self.bm25: BM25Index = BM25Index()
        self.chunks: list[dict] = []
        self.embeddings: np.ndarray | None = None

    def build_from_parts(self, chunks: list[dict], embeddings: np.ndarray) -> None:
        """Assemble FAISS + BM25 indices from precomputed chunks and embeddings."""
        self.chunks = chunks
        if len(chunks) == 0:
            self.index = None
            self.embeddings = np.zeros((0, EMBED_DIM), dtype="float32")
            self.bm25.build([])
            return

        emb = np.array(embeddings, dtype="float32", copy=True)
        faiss.normalize_L2(emb)
        self.embeddings = emb

        self.index = faiss.IndexFlatIP(EMBED_DIM)
        self.index.add(self.embeddings)

        texts = [c["text"] for c in self.chunks]
        self.bm25.build(texts)
        print(f"[VectorStore] Hybrid index ready: {self.index.ntotal} vectors + BM25")

    def build(self, files: list[dict], repo_name: str = "") -> None:
        """Chunk all files (AST/structural), embed them, and build hybrid index."""
        chunks: list[dict] = []
        for f in files:
            chunks.extend(
                chunk_file(f["path"], f["content"], sha=f.get("sha", ""), repo_name=repo_name)
            )

        print(f"[VectorStore] Created {len(chunks)} AST/structural chunks from {len(files)} files")
        if not chunks:
            self.build_from_parts([], np.zeros((0, EMBED_DIM), dtype="float32"))
            return

        texts = [c["text"] for c in chunks]
        print("[VectorStore] Embedding chunks with Cohere…")
        embeddings = embed_texts(texts)
        self.build_from_parts(chunks, embeddings)

    def _rerank_local(
        self, query: str, candidate_indices: list[int], rrf_scores: dict[int, float]
    ) -> list[tuple[int, float]]:
        """Zero-cost reranker combining RRF score with exact symbol & file-path boosts."""
        q_tokens = set(tokenize_code(query))
        reranked: list[tuple[int, float]] = []

        for idx in candidate_indices:
            chunk = self.chunks[idx]
            score = rrf_scores.get(idx, 0.0)

            # Boost if query mentions a symbol defined in this chunk
            sym_tokens = set()
            for sym in chunk.get("symbols", []):
                sym_tokens.update(tokenize_code(sym))
            sym_overlap = len(q_tokens & sym_tokens)
            if sym_overlap:
                score += 0.015 * min(sym_overlap, 3)

            # Boost if query mentions the file name or directory
            path_tokens = set(tokenize_code(chunk["path"]))
            path_overlap = len(q_tokens & path_tokens)
            if path_overlap:
                score += 0.010 * min(path_overlap, 3)

            reranked.append((idx, score))

        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked

    def _rerank_cohere(
        self, query: str, candidate_indices: list[int], top_n: int
    ) -> list[tuple[int, float]] | None:
        """Optional Cohere Rerank API call (only when ENABLE_COHERE_RERANK=true)."""
        try:
            docs = [self.chunks[idx]["text"][:2000] for idx in candidate_indices]
            resp = cohere_client.rerank(
                model="rerank-v3.5",
                query=query,
                documents=docs,
                top_n=min(top_n, len(docs)),
            )
            return [
                (candidate_indices[r.index], float(r.relevance_score))
                for r in resp.results
            ]
        except Exception as e:
            print(f"[VectorStore] Cohere rerank fallback to local RRF: {e}")
            return None

    def search(self, query: str, k: int = 8) -> list[dict]:
        """Hybrid search (FAISS dense + BM25 sparse + RRF + reranking + file diversity)."""
        if self.index is None or self.index.ntotal == 0:
            return []

        pool_k = min(30, self.index.ntotal)

        # 1. Dense search (FAISS)
        q_emb = embed_query(query)
        faiss.normalize_L2(q_emb)
        distances, indices = self.index.search(q_emb, pool_k)
        dense_ranks: list[int] = [
            int(idx) for idx in indices[0] if 0 <= idx < len(self.chunks)
        ]

        # 2. Sparse search (BM25)
        sparse_hits = self.bm25.search(query, k=pool_k)
        sparse_ranks: list[int] = [idx for idx, _ in sparse_hits]

        # 3. Reciprocal Rank Fusion (RRF, k_rrf=60)
        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(dense_ranks):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (60 + rank + 1)
        for rank, idx in enumerate(sparse_ranks):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (60 + rank + 1)

        candidates = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:pool_k]

        # 4. Reranking (optional Cohere API, otherwise zero-cost local symbol/path reranker)
        ranked: list[tuple[int, float]] | None = None
        if ENABLE_COHERE_RERANK and candidates:
            ranked = self._rerank_cohere(query, candidates, top_n=len(candidates))
        if ranked is None:
            ranked = self._rerank_local(query, candidates, rrf_scores)

        # 5. Diversity filter: at most 3 chunks from the same file
        results: list[dict] = []
        seen_paths: dict[str, int] = {}
        for idx, score in ranked:
            chunk = self.chunks[idx]
            count = seen_paths.get(chunk["path"], 0)
            if count < 3:
                seen_paths[chunk["path"]] = count + 1
                results.append({**chunk, "score": float(score)})
            if len(results) >= k:
                break

        return results
