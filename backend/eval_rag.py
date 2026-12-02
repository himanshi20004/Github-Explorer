"""Offline ablation RAG evaluation benchmark for RepoMind (zero API calls required).

Measures the incremental impact of each upgrade one by one:
  1. Baseline: Line-based chunking + BM25
  2. + AST / Structural chunking
  3. + Contextual retrieval headers (Repository | Language | File | Symbols)
  4. + Symbol & path reranking
  5. + Multi-hop code tracing

Measures Recall@1, Recall@3, Recall@5, MRR, and query latency (ms).
Run from backend/:
    python eval_rag.py
"""

import json
import os
import re
import time
from datetime import datetime, timezone

from bm25 import BM25Index, tokenize_code
from chunker import _chunk_lines, chunk_file

_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\s*\(")
_FLOW_HINT_RE = re.compile(
    r"\b(flow|end[- ]to[- ]end|trace|pipeline|architecture|how does|request|lifecycle|call)\b",
    re.IGNORECASE,
)

EVAL_DATASET = [
    ("How are GitHub URLs validated and parsed?", ["backend/fetcher.py"]),
    ("Where is file_priority_score implemented?", ["backend/fetcher.py"]),
    ("How does GitHub rate limit backoff work?", ["backend/fetcher.py"]),
    ("How does Python AST chunking split functions and classes?", ["backend/chunker.py"]),
    ("Where is detect_language defined?", ["backend/chunker.py"]),
    ("How does BM25Index tokenize camelCase and snake_case?", ["backend/bm25.py"]),
    ("How does Reciprocal Rank Fusion and reranking work?", ["backend/vector_store.py"]),
    ("How are embeddings cached on disk with LRU eviction?", ["backend/cache.py"]),
    ("How does incremental SHA diffing avoid re-embedding unchanged files?", ["backend/app.py", "backend/cache.py"]),
    ("How is conversation history and query rewriting handled?", ["backend/agent.py", "backend/app.py"]),
    ("How does RepoMind prevent prompt injection from repo code?", ["backend/agent.py"]),
    ("How are Mermaid diagrams and Markdown export rendered in the UI?", ["frontend/app.js"]),
    ("How does the LLM fallback chain handle Groq rate limits?", ["backend/agent.py"]),
    ("How does BM25-only degradation work when Cohere is unavailable?", ["backend/embedder.py", "backend/vector_store.py"]),
    ("How does the clickable source code viewer drawer highlight lines?", ["frontend/app.js", "frontend/style.css"]),
    ("How is per-IP rate limiting enforced on /api/load and /api/ask?", ["backend/app.py"]),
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


def _strip_context_header(chunks: list[dict]) -> list[dict]:
    """Keep AST boundaries/symbols but use plain File-only text (to isolate contextual retrieval)."""
    plain = []
    for c in chunks:
        copy = dict(c)
        copy["text"] = f"File: {c['path']}\n\n{c['content']}"
        plain.append(copy)
    return plain


def evaluate_pipeline(
    name: str,
    chunks: list[dict],
    use_rerank: bool = False,
    use_multihop: bool = False,
) -> dict:
    bm25 = BM25Index()
    bm25.build([c["text"] for c in chunks])

    r1_list, r3_list, r5_list, rr_list, latencies = [], [], [], [], []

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

        if use_multihop and hits and _FLOW_HINT_RE.search(query):
            seen_idx = {idx for idx, _ in hits[:6]}
            called = []
            for idx, _ in hits[:4]:
                for m in _CALL_RE.finditer(chunks[idx].get("content", "")):
                    sym = m.group(1)
                    if sym not in called:
                        called.append(sym)
                    if len(called) >= 8:
                        break
            if called:
                hop2 = bm25.search(" ".join(called), k=10)
                for idx, h_score in hop2:
                    if idx not in seen_idx and any(s in called for s in chunks[idx].get("symbols", [])):
                        hits.append((idx, h_score))
                        seen_idx.add(idx)

        # Deduplicate paths preserving rank order
        ranked_paths: list[str] = []
        for idx, _ in hits:
            p = chunks[idx]["path"]
            if p not in ranked_paths:
                ranked_paths.append(p)
        latencies.append((time.perf_counter() - t0) * 1000)

        expected = set(expected_paths)
        r1_list.append(len(expected & set(ranked_paths[:1])) / len(expected))
        r3_list.append(len(expected & set(ranked_paths[:3])) / len(expected))
        r5_list.append(len(expected & set(ranked_paths[:5])) / len(expected))

        rr = 0.0
        for rank, p in enumerate(ranked_paths, start=1):
            if p in expected:
                rr = 1.0 / rank
                break
        rr_list.append(rr)

    n = len(EVAL_DATASET)
    return {
        "name": name,
        "chunks": len(chunks),
        "recall@1": sum(r1_list) / n,
        "recall@3": sum(r3_list) / n,
        "recall@5": sum(r5_list) / n,
        "mrr": sum(rr_list) / n,
        "avg_ms": sum(latencies) / n,
    }


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    files = load_local_repo_files(root)
    print(f"Loaded {len(files)} local files for ablation evaluation ({len(EVAL_DATASET)} queries).\n")

    line_chunks = []
    ast_ctx_chunks = []
    for f in files:
        line_chunks.extend(_chunk_lines(f["path"], f["content"].splitlines()))
        ast_ctx_chunks.extend(
            chunk_file(f["path"], f["content"], repo_name="himanshi20004/Github-Explorer")
        )
    ast_only_chunks = _strip_context_header(ast_ctx_chunks)

    results = [
        evaluate_pipeline("1. Baseline (Line chunking + BM25)", line_chunks, use_rerank=False, use_multihop=False),
        evaluate_pipeline("2. + AST / Structural Chunking", ast_only_chunks, use_rerank=False, use_multihop=False),
        evaluate_pipeline("3. + Contextual Retrieval Headers", ast_ctx_chunks, use_rerank=False, use_multihop=False),
        evaluate_pipeline("4. + Symbol & Path Reranking", ast_ctx_chunks, use_rerank=True, use_multihop=False),
        evaluate_pipeline("5. + Multi-Hop Code Tracing (Full)", ast_ctx_chunks, use_rerank=True, use_multihop=True),
    ]

    print(f"{'Pipeline':<40} {'Chunks':>6} {'R@1':>7} {'R@3':>7} {'R@5':>7} {'MRR':>7} {'ms':>7}")
    print("-" * 86)
    for r in results:
        print(
            f"{r['name']:<40} {r['chunks']:>6} "
            f"{r['recall@1']:>7.3f} {r['recall@3']:>7.3f} {r['recall@5']:>7.3f} "
            f"{r['mrr']:>7.3f} {r['avg_ms']:>7.2f}"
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
        "# RepoMind RAG Ablation Evaluation Results",
        "",
        f"- **Files evaluated:** {len(files)}",
        f"- **Queries evaluated:** {len(EVAL_DATASET)}",
        f"- **Generated at:** `{payload['generated_at']}`",
        "",
        "| Pipeline | Chunks | Recall@1 | Recall@3 | Recall@5 | MRR | Avg Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md_lines.append(
            f"| {r['name']} | {r['chunks']} | {r['recall@1']:.3f} | {r['recall@3']:.3f} | "
            f"{r['recall@5']:.3f} | {r['mrr']:.3f} | {r['avg_ms']:.2f} |"
        )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\nSaved reports to:\n  - {json_path}\n  - {md_path}")


if __name__ == "__main__":
    main()
