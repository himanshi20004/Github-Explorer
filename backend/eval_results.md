# RepoMind RAG Ablation Evaluation Results

- **Files evaluated:** 11
- **Queries evaluated:** 16
- **Generated at:** `2026-12-02T10:54:27.972215+00:00`

| Pipeline | Chunks | Recall@1 | Recall@3 | Recall@5 | MRR | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 1. Baseline (Line chunking + BM25) | 37 | 0.719 | 0.938 | 0.938 | 0.906 | 0.08 |
| 2. + AST / Structural Chunking | 39 | 0.781 | 0.938 | 0.969 | 0.938 | 0.10 |
| 3. + Contextual Retrieval Headers | 39 | 0.750 | 0.938 | 0.969 | 0.938 | 0.10 |
| 4. + Symbol & Path Reranking | 39 | 0.875 | 0.938 | 0.938 | 1.000 | 0.46 |
| 5. + Multi-Hop Code Tracing (Full) | 39 | 0.875 | 0.938 | 0.938 | 1.000 | 0.71 |
