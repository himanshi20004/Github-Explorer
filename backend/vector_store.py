import os
import re

import faiss
import numpy as np

from bm25 import BM25Index, tokenize_code
from chunker import chunk_file
from embedder import EMBED_DIM, client as cohere_client, embed_query, embed_texts

try:
    from langsmith import traceable
except ImportError:
    def traceable(*args, **kwargs):
        return lambda fn: fn

_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\s*\(")
_CALL_STOPWORDS = {
    "if", "for", "while", "switch", "catch", "return", "print", "len", "str",
    "int", "float", "bool", "list", "dict", "set", "tuple", "range", "min",
    "max", "sum", "any", "all", "isinstance", "getattr", "setattr", "open",
    "super", "type", "enumerate", "zip", "sorted", "json", "require", "console",
    "fetch", "alert", "confirm", "document", "window", "Math", "Object", "Array",
}
_FLOW_HINT_RE = re.compile(
    r"\b(flow|end[- ]to[- ]end|trace|pipeline|architecture|how does|request|lifecycle|call)\b",
    re.IGNORECASE,
)


def _extract_called_symbols(chunks: list[dict], limit: int = 8) -> list[str]:
    """Extract function/method names called inside the top retrieved chunks."""
    found: list[str] = []
    for ch in chunks:
        for m in _CALL_RE.finditer(ch.get("content", "")):
            name = m.group(1)
            if name not in _CALL_STOPWORDS and name not in found:
                found.append(name)
                if len(found) >= limit:
                    return found
    return found
ENABLE_COHERE_RERANK = os.getenv("ENABLE_COHERE_RERANK", "false").lower() == "true"


class RepoVectorStore:
    def __init__(self):
        self.index: faiss.Index | None = None
        self.bm25: BM25Index = BM25Index()
        self.chunks: list[dict] = []
        self.embeddings: np.ndarray | None = None

    def build_from_parts(self, chunks: list[dict], embeddings: np.ndarray | None) -> None:
        """Assemble FAISS + BM25 indices (or BM25-only if embeddings are unavailable)."""
        self.chunks = chunks
        if len(chunks) == 0:
            self.index = None
            self.embeddings = None
            self.bm25.build([])
            return

        texts = [c["text"] for c in self.chunks]
        self.bm25.build(texts)

        if (
            embeddings is not None
            and len(embeddings) == len(chunks)
            and embeddings.ndim == 2
            and embeddings.shape[1] > 0
            and np.any(embeddings)
        ):
            emb = np.array(embeddings, dtype="float32", copy=True)
            faiss.normalize_L2(emb)
            self.embeddings = emb
            self.index = faiss.IndexFlatIP(emb.shape[1])
            self.index.add(self.embeddings)
            print(f"[VectorStore] Hybrid index ready: {self.index.ntotal} vectors + BM25")
        else:
            self.index = None
            self.embeddings = None
            print(f"[VectorStore] BM25-only fallback ready: {len(chunks)} chunks")

    def build(self, files: list[dict], repo_name: str = "") -> None:
        """Chunk all files (AST/structural), embed them, and build hybrid index."""
        chunks: list[dict] = []
        for f in files:
            chunks.extend(
                chunk_file(f["path"], f["content"], sha=f.get("sha", ""), repo_name=repo_name)
            )

        print(f"[VectorStore] Created {len(chunks)} AST/structural chunks from {len(files)} files")
        if not chunks:
            self.build_from_parts([], None)
            return

        texts = [c["text"] for c in chunks]
        print("[VectorStore] Embedding chunks…")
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

    @traceable(name="hybrid_vector_search", run_type="retriever")
    def search(self, query: str, k: int = 8) -> list[dict]:
        """Hybrid search (FAISS dense + BM25 sparse + RRF + reranking + multi-hop),
        with graceful BM25-only degradation if embeddings are unavailable."""
        if not self.chunks:
            return []

        pool_k = min(30, len(self.chunks))

        # 1. Dense search (FAISS, optional if embeddings are available)
        dense_ranks: list[int] = []
        if self.index is not None and self.index.ntotal > 0:
            q_emb = embed_query(query)
            if q_emb is not None and q_emb.shape[1] == self.index.d:
                faiss.normalize_L2(q_emb)
                _distances, indices = self.index.search(q_emb, min(pool_k, self.index.ntotal))
                dense_ranks = [
                    int(idx) for idx in indices[0] if 0 <= idx < len(self.chunks)
                ]

        # 2. Sparse search (BM25 — always available)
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
        seen_indices: set[int] = set()
        for idx, score in ranked:
            chunk = self.chunks[idx]
            count = seen_paths.get(chunk["path"], 0)
            if count < 3:
                seen_paths[chunk["path"]] = count + 1
                seen_indices.add(idx)
                results.append({**chunk, "score": float(score)})
            if len(results) >= k:
                break

        # 6. Multi-hop code tracing (0 extra API calls): for flow/architecture questions,
        # extract called functions from top-4 chunks and pull up to 2 missing callee definitions via BM25.
        if results and _FLOW_HINT_RE.search(query):
            called = _extract_called_symbols(results[:4], limit=8)
            if called:
                hop2_hits = self.bm25.search(" ".join(called), k=10)
                added = 0
                for idx, h_score in hop2_hits:
                    if idx in seen_indices:
                        continue
                    chunk = self.chunks[idx]
                    count = seen_paths.get(chunk["path"], 0)
                    if count < 3 and any(s in called for s in chunk.get("symbols", [])):
                        seen_paths[chunk["path"]] = count + 1
                        seen_indices.add(idx)
                        results.append({**chunk, "score": float(h_score)})
                        added += 1
                        if added >= 2:
                            break

        return results
