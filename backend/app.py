import json
import os
import threading
import time
from collections import OrderedDict, defaultdict

import numpy as np
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from flask import Flask, Response, jsonify, request, stream_with_context
from flask_cors import CORS

from agent import answer_question, answer_question_stream, generate_repo_summary
from cache import load_cached_repo, save_cached_repo
from chunker import chunk_file
from embedder import EMBED_DIM, embed_texts
from fetcher import (
    GitHubRateLimitError,
    RepoNotFoundError,
    fetch_selected_blobs,
    get_repo_manifest,
)
from vector_store import RepoVectorStore

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# ── Per-session storage with LRU bound (safe for 512MB Render free tier) ────
MAX_SESSIONS = 10
MAX_HISTORY_MESSAGES = 12  # 6 user+assistant turns
_sessions: OrderedDict[str, dict] = OrderedDict()
_progress: dict[str, dict] = {}
_lock = threading.Lock()
DEFAULT_SESSION = "default"

# ── Per-IP sliding-window rate limiter ─────────────────────────────────────
_rate_buckets: dict[str, list[float]] = defaultdict(list)
_rate_lock = threading.Lock()


def _client_ip() -> str:
    fwd = request.headers.get("X-Forwarded-For", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.remote_addr or "unknown"


def _check_rate_limit(scope: str, limit: int, window_sec: int = 60) -> bool:
    """Return True if allowed, False if rate-limited."""
    key = f"{scope}:{_client_ip()}"
    now = time.time()
    cutoff = now - window_sec
    with _rate_lock:
        timestamps = [t for t in _rate_buckets[key] if t > cutoff]
        if len(timestamps) >= limit:
            _rate_buckets[key] = timestamps
            return False
        timestamps.append(now)
        _rate_buckets[key] = timestamps
        return True


def _set_progress(sid: str, stage: str, pct: int, detail: str = "") -> None:
    with _lock:
        _progress[sid] = {"stage": stage, "pct": pct, "detail": detail}


def _get_session(sid: str) -> dict:
    with _lock:
        if sid in _sessions:
            _sessions.move_to_end(sid)
            return _sessions[sid]
        if len(_sessions) >= MAX_SESSIONS:
            _sessions.popitem(last=False)
        _sessions[sid] = {
            "vector_store": None,
            "summary": "",
            "owner": "",
            "repo": "",
            "branch": "",
            "files_count": 0,
            "history": [],
        }
        return _sessions[sid]


def _build_or_update_index(
    github_url: str, branch: str | None = None, sid: str = DEFAULT_SESSION
) -> tuple[RepoVectorStore, str, str, str, str, int, str]:
    """Load from cache or incrementally update only changed/new files."""
    _set_progress(sid, "Fetching repository tree…", 10, "Connecting to GitHub API")
    owner, repo, resolved_branch, commit_sha, blobs = get_repo_manifest(github_url, branch=branch)
    if not blobs:
        raise ValueError("No readable files found in this repository")

    repo_name = f"{owner}/{repo}"
    cached = load_cached_repo(owner, repo, resolved_branch)

    # 1. Exact commit SHA hit -> zero GitHub file fetches, zero Cohere calls, zero LLM summary calls
    if cached and cached["commit_sha"] == commit_sha and len(cached["chunks"]) > 0:
        _set_progress(sid, "Loaded from cache", 95, f"{repo_name}@{resolved_branch}")
        print(f"[Index] Full cache HIT for {repo_name}@{resolved_branch} ({commit_sha[:7]})")
        vs = RepoVectorStore()
        vs.build_from_parts(cached["chunks"], cached["embeddings"])
        _set_progress(sid, "Ready", 100, "Index ready")
        return vs, cached["summary"], owner, repo, resolved_branch, cached["files_count"], "cache_hit"

    def on_download(done: int, total: int) -> None:
        pct = 15 + int((done / max(total, 1)) * 45)
        _set_progress(sid, f"Downloading files ({done}/{total})…", pct, f"{owner}/{repo}")

    # 2. Incremental diff against cached file SHAs
    if cached and cached["file_hashes"]:
        old_hashes: dict[str, str] = cached["file_hashes"]
        new_hashes: dict[str, str] = {b["path"]: b.get("sha", "") for b in blobs}

        unchanged_paths = {
            p for p, sha in new_hashes.items() if sha and old_hashes.get(p) == sha
        }
        changed_blobs = [b for b in blobs if b["path"] not in unchanged_paths]

        _set_progress(
            sid,
            f"Incremental update ({len(changed_blobs)} changed files)…",
            25,
            f"Reusing {len(unchanged_paths)} cached files",
        )

        kept_chunks: list[dict] = []
        kept_indices: list[int] = []
        for idx, ch in enumerate(cached["chunks"]):
            if ch["path"] in unchanged_paths:
                kept_chunks.append(ch)
                kept_indices.append(idx)

        kept_emb = (
            cached["embeddings"][kept_indices]
            if kept_indices
            else np.zeros((0, EMBED_DIM), dtype="float32")
        )

        new_files = fetch_selected_blobs(
            owner, repo, resolved_branch, changed_blobs, progress_cb=on_download
        )
        new_chunks: list[dict] = []
        for f in new_files:
            new_chunks.extend(
                chunk_file(f["path"], f["content"], sha=f.get("sha", ""), repo_name=repo_name)
            )

        if new_chunks:
            _set_progress(sid, f"Embedding {len(new_chunks)} updated chunks…", 70, "Generating embeddings")
            new_emb = embed_texts([c["text"] for c in new_chunks])
            all_chunks = kept_chunks + new_chunks
            if new_emb is not None and len(kept_emb):
                all_emb = np.vstack([kept_emb, new_emb])
            elif new_emb is not None and not len(kept_chunks):
                all_emb = new_emb
            else:
                all_emb = None
        else:
            all_chunks = kept_chunks
            all_emb = kept_emb if len(kept_emb) else None

        if not all_chunks:
            raise ValueError("No readable files found in this repository")

        _set_progress(sid, "Building hybrid FAISS + BM25 index…", 88, f"{len(all_chunks)} chunks")
        vs = RepoVectorStore()
        vs.build_from_parts(all_chunks, all_emb)

        summary = cached["summary"] or generate_repo_summary(new_files, owner, repo)
        final_hashes = {c["path"]: c.get("sha", new_hashes.get(c["path"], "")) for c in all_chunks}

        if vs.embeddings is not None:
            save_cached_repo(
                owner, repo, resolved_branch, commit_sha, summary, final_hashes, all_chunks, vs.embeddings
            )
        _set_progress(sid, "Ready", 100, "Index ready")
        return vs, summary, owner, repo, resolved_branch, len(final_hashes), "incremental"

    # 3. Cold build (no prior cache)
    files = fetch_selected_blobs(owner, repo, resolved_branch, blobs, progress_cb=on_download)
    if not files:
        raise ValueError("No readable files found in this repository")

    _set_progress(sid, f"AST chunking & embedding {len(files)} files…", 65, "Cohere embed-v3")
    vs = RepoVectorStore()
    vs.build(files, repo_name=repo_name)

    _set_progress(sid, "Generating repository summary…", 90, "Groq GPT-OSS-120B")
    summary = generate_repo_summary(files, owner, repo)

    file_hashes = {f["path"]: f.get("sha", "") for f in files}
    if vs.embeddings is not None:
        save_cached_repo(
            owner, repo, resolved_branch, commit_sha, summary, file_hashes, vs.chunks, vs.embeddings
        )

    _set_progress(sid, "Ready", 100, "Index ready")
    return vs, summary, owner, repo, resolved_branch, len(files), "full"


# ── Routes ──────────────────────────────────────────────────────────────────

@app.route("/api/load", methods=["POST"])
def load_repo():
    if not _check_rate_limit("load", limit=6, window_sec=60):
        return jsonify({"error": "Too many repository loads. Please wait a minute and try again."}), 429

    data = request.json or {}
    github_url = data.get("url", "").strip()
    branch = (data.get("branch") or "").strip() or None
    sid = data.get("session_id", DEFAULT_SESSION)

    if not github_url:
        return jsonify({"error": "No URL provided"}), 400

    try:
        vs, summary, owner, repo, resolved_branch, files_count, mode = _build_or_update_index(
            github_url, branch=branch, sid=sid
        )

        sess = _get_session(sid)
        sess["vector_store"] = vs
        sess["summary"] = summary
        sess["owner"] = owner
        sess["repo"] = repo
        sess["branch"] = resolved_branch
        sess["files_count"] = files_count
        sess["history"] = []

        return jsonify({
            "success": True,
            "session_id": sid,
            "owner": owner,
            "repo": repo,
            "branch": resolved_branch,
            "files_indexed": files_count,
            "index_mode": mode,
            "summary": summary,
        })
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except RepoNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except GitHubRateLimitError as e:
        return jsonify({"error": str(e)}), 429
    except Exception as e:
        print(f"[Error /api/load] {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/progress", methods=["GET"])
def progress():
    sid = request.args.get("session_id", DEFAULT_SESSION)
    with _lock:
        info = _progress.get(sid, {"stage": "Initializing…", "pct": 5, "detail": ""})
    return jsonify(info)


@app.route("/api/ask", methods=["POST"])
def ask():
    if not _check_rate_limit("ask", limit=25, window_sec=60):
        return jsonify({"error": "Rate limit reached (25 questions/min). Please slow down."}), 429

    data = request.json or {}
    sid = data.get("session_id", DEFAULT_SESSION)
    sess = _get_session(sid)

    if sess["vector_store"] is None:
        return jsonify({"error": "No repository loaded. Please load a repo first."}), 400

    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "No question provided"}), 400

    try:
        result = answer_question(
            question=question,
            vector_store=sess["vector_store"],
            repo_summary=sess["summary"],
            owner=sess["owner"],
            repo=sess["repo"],
            history=sess["history"],
        )

        sess["history"].append({"role": "user", "content": question})
        sess["history"].append({"role": "assistant", "content": result["answer"]})
        if len(sess["history"]) > MAX_HISTORY_MESSAGES:
            sess["history"] = sess["history"][-MAX_HISTORY_MESSAGES:]

        return jsonify(result)
    except Exception as e:
        print(f"[Error /api/ask] {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/ask/stream", methods=["POST"])
def ask_stream():
    if not _check_rate_limit("ask", limit=25, window_sec=60):
        return jsonify({"error": "Rate limit reached (25 questions/min). Please slow down."}), 429

    data = request.json or {}
    sid = data.get("session_id", DEFAULT_SESSION)
    sess = _get_session(sid)

    if sess["vector_store"] is None:
        return jsonify({"error": "No repository loaded. Please load a repo first."}), 400

    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "No question provided"}), 400

    def event_stream():
        try:
            for ev_type, payload in answer_question_stream(
                question=question,
                vector_store=sess["vector_store"],
                repo_summary=sess["summary"],
                owner=sess["owner"],
                repo=sess["repo"],
                history=sess["history"],
            ):
                if ev_type == "sources":
                    yield f"data: {json.dumps({'type': 'sources', **payload})}\n\n"
                elif ev_type == "token":
                    yield f"data: {json.dumps({'type': 'token', 'token': payload})}\n\n"
                elif ev_type == "done":
                    ans = payload["answer"] if isinstance(payload, dict) else payload
                    final_sources = payload.get("sources") if isinstance(payload, dict) else None
                    sess["history"].append({"role": "user", "content": question})
                    sess["history"].append({"role": "assistant", "content": ans})
                    if len(sess["history"]) > MAX_HISTORY_MESSAGES:
                        sess["history"] = sess["history"][-MAX_HISTORY_MESSAGES:]
                    yield f"data: {json.dumps({'type': 'done', 'answer': ans, 'sources': final_sources})}\n\n"
        except Exception as e:
            print(f"[Error /api/ask/stream] {e}")
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/api/clear", methods=["POST"])
def clear_history():
    data = request.json or {}
    sid = data.get("session_id", DEFAULT_SESSION)
    sess = _get_session(sid)
    sess["history"] = []
    return jsonify({"success": True})


@app.route("/api/status", methods=["GET"])
def status():
    sid = request.args.get("session_id", DEFAULT_SESSION)
    sess = _get_session(sid)
    return jsonify({
        "loaded": sess["vector_store"] is not None,
        "repo": f"{sess['owner']}/{sess['repo']}" if sess["owner"] else None,
        "branch": sess["branch"] or None,
        "files_indexed": sess["files_count"],
        "summary": sess["summary"],
    })


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
