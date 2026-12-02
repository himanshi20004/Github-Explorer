import os

import faiss
import numpy as np

from bm25 import BM25Index, tokenize_code
from chunker import chunk_file
from embedder import EMBED_DIM, client as cohere_client, embed_query, embed_texts

# Optional Cohere API rerank (disabled by default to preserve free-tier quota)
ENABLE_COHERE_RERANK = os.getenv("ENABLE_COHERE_RERANK", "false").lower() == "true"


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
