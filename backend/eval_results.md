# RepoMind RAG Evaluation Results

- **Files evaluated:** 11
- **Queries evaluated:** 12
- **Generated at:** `2026-12-02T10:11:01.791461+00:00`

| Pipeline | Chunks | Recall@5 | Recall@8 | MRR | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|
| Baseline (Line chunking + BM25) | 29 | 0.958 | 0.958 | 0.917 | 0.05 |
| AST + Contextual + BM25 + Symbol Rerank | 33 | 0.958 | 0.958 | 0.958 | 0.38 |
