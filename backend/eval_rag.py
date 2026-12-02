"""Offline RAG retrieval benchmark for RepoMind (zero API calls required).

Compares:
  1. Line-based chunking + BM25
  2. AST/structural chunking + code-aware BM25 + symbol/path reranking

Measures Recall@5, Recall@8, MRR (Mean Reciprocal Rank), and query latency.
Run from backend/:
    python eval_rag.py
"""

import json
import os
import time
from datetime import datetime, timezone
from bm25 import BM25Index, tokenize_code
from chunker import _chunk_lines, chunk_file

EVAL_DATASET = [
    ("How are GitHub URLs validated and parsed?", ["backend/fetcher.py"]),
    ("Where is file_priority_score implemented?", ["backend/fetcher.py"]),
    ("How does GitHub rate limit backoff work?", ["backend/fetcher.py"]),
    ("How does Python AST chunking split functions and classes?", ["backend/chunker.py"]),
    ("Where is detect_language defined?", ["backend/chunker.py"]),
    ("How does BM25Index tokenize camelCase and snake_case?", ["backend/vector_store.py"]),
    ("How does Reciprocal Rank Fusion and reranking work?", ["backend/vector_store.py"]),
    ("How are embeddings cached on disk with LRU eviction?", ["backend/cache.py"]),
    ("How does incremental SHA diffing avoid re-embedding unchanged files?", ["backend/app.py", "backend/cache.py"]),
    ("How is conversation history and query rewriting handled?", ["backend/agent.py", "backend/app.py"]),
    ("How does RepoMind prevent prompt injection from repo code?", ["backend/agent.py"]),
    ("How are Mermaid diagrams and Markdown export rendered in the UI?", ["frontend/app.js"]),
]


def load_local_repo_files(root_dir: str) -> list[dict]:
    """Load backend/ and frontend/ source files from disk."""
    files = []
    for folder in ("backend", "frontend"):
        base = os.path.join(root_dir, folder)
        if not os.path.isdir(base):
            continue
        for fname in sorted(os.listdir(base)):
            fpath = os.path.join(base, fname)
            if not os.path.isfile(fpath) or fname == "eval_rag.py":
                continue
            ext = os.path.splitext(fname)[1].lower()
            if ext not in {".py", ".js", ".html", ".css"}:
                continue
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                files.append({"path": f"{folder}/{fname}", "content": f.read()})
    return files


def evaluate_pipeline(name: str, chunks: list[dict], use_rerank: bool) -> dict:
    bm25 = BM25Index()
    bm25.build([c["text"] for c in chunks])

    recall_5 = []
    recall_8 = []
    rr_list = []
    latencies = []

    for query, expected_paths in EVAL_DATASET:
        t0 = time.perf_counter()
        hits = bm25.search(query, k=30)

        if use_rerank:
            q_tokens = set(tokenize_code(query))
            reranked = []
            for idx, score in hits:
                ch = chunks[idx]
                boost = 0.0
                sym_toks = set()
                for s in ch.get("symbols", []):
                    sym_toks.update(tokenize_code(s))
                boost += 1.5 * min(len(q_tokens & sym_toks), 3)
                path_toks = set(tokenize_code(ch["path"]))
                boost += 1.0 * min(len(q_tokens & path_toks), 3)
                reranked.append((idx, score + boost))
            reranked.sort(key=lambda x: x[1], reverse=True)
            hits = reranked

        # Deduplicate paths preserving rank order
        ranked_paths: list[str] = []
        for idx, _ in hits:
            p = chunks[idx]["path"]
            if p not in ranked_paths:
                ranked_paths.append(p)
        latencies.append((time.perf_counter() - t0) * 1000)

        expected = set(expected_paths)
        top5 = set(ranked_paths[:5])
        top8 = set(ranked_paths[:8])
        recall_5.append(len(expected & top5) / len(expected))
        recall_8.append(len(expected & top8) / len(expected))

        rr = 0.0
        for rank, p in enumerate(ranked_paths, start=1):
            if p in expected:
                rr = 1.0 / rank
                break
        rr_list.append(rr)

    return {
        "name": name,
        "chunks": len(chunks),
        "recall@5": sum(recall_5) / len(recall_5),
        "recall@8": sum(recall_8) / len(recall_8),
        "mrr": sum(rr_list) / len(rr_list),
        "avg_ms": sum(latencies) / len(latencies),
    }


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    files = load_local_repo_files(root)
    print(f"Loaded {len(files)} local files for evaluation ({len(EVAL_DATASET)} queries).\n")

    line_chunks = []
    ast_chunks = []
    for f in files:
        line_chunks.extend(_chunk_lines(f["path"], f["content"].splitlines()))
        ast_chunks.extend(chunk_file(f["path"], f["content"], repo_name="himanshi20004/Github-Explorer"))

    results = [
        evaluate_pipeline("Baseline (Line chunking + BM25)", line_chunks, use_rerank=False),
        evaluate_pipeline("AST + Contextual + BM25 + Symbol Rerank", ast_chunks, use_rerank=True),
    ]

    print(f"{'Pipeline':<42} {'Chunks':>6} {'R@5':>7} {'R@8':>7} {'MRR':>7} {'ms':>7}")
    print("-" * 80)
    for r in results:
        print(
            f"{r['name']:<42} {r['chunks']:>6} "
            f"{r['recall@5']:>7.3f} {r['recall@8']:>7.3f} {r['mrr']:>7.3f} {r['avg_ms']:>7.2f}"
        )

    out_dir = os.path.dirname(__file__)
    json_path = os.path.join(out_dir, "eval_results.json")
    md_path = os.path.join(out_dir, "eval_results.md")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "files_evaluated": len(files),
        "queries_evaluated": len(EVAL_DATASET),
        "results": results,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    md_lines = [
        "# RepoMind RAG Evaluation Results",
        "",
        f"- **Files evaluated:** {len(files)}",
        f"- **Queries evaluated:** {len(EVAL_DATASET)}",
        f"- **Generated at:** `{payload['generated_at']}`",
        "",
        "| Pipeline | Chunks | Recall@5 | Recall@8 | MRR | Avg Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md_lines.append(
            f"| {r['name']} | {r['chunks']} | {r['recall@5']:.3f} | {r['recall@8']:.3f} | {r['mrr']:.3f} | {r['avg_ms']:.2f} |"
        )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\nSaved reports to:\n  - {json_path}\n  - {md_path}")


if __name__ == "__main__":
    main()
