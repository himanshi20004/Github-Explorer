import os
import threading
from collections import OrderedDict

import numpy as np
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from flask import Flask, jsonify, request
from flask_cors import CORS

from agent import answer_question, generate_repo_summary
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
_lock = threading.Lock()
DEFAULT_SESSION = "default"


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
    github_url: str, branch: str | None = None
) -> tuple[RepoVectorStore, str, str, str, str, int, str]:
    """Load from cache or incrementally update only changed/new files."""
    owner, repo, resolved_branch, commit_sha, blobs = get_repo_manifest(github_url, branch=branch)
    if not blobs:
        raise ValueError("No readable files found in this repository")

    repo_name = f"{owner}/{repo}"
    cached = load_cached_repo(owner, repo, resolved_branch)

    # 1. Exact commit SHA hit -> zero GitHub file fetches, zero Cohere calls, zero LLM summary calls
    if cached and cached["commit_sha"] == commit_sha and len(cached["chunks"]) > 0:
        print(f"[Index] Full cache HIT for {repo_name}@{resolved_branch} ({commit_sha[:7]})")
        vs = RepoVectorStore()
        vs.build_from_parts(cached["chunks"], cached["embeddings"])
        return vs, cached["summary"], owner, repo, resolved_branch, cached["files_count"], "cache_hit"

    # 2. Incremental diff against cached file SHAs
    if cached and cached["file_hashes"]:
        old_hashes: dict[str, str] = cached["file_hashes"]
        new_hashes: dict[str, str] = {b["path"]: b.get("sha", "") for b in blobs}

        unchanged_paths = {
            p for p, sha in new_hashes.items() if sha and old_hashes.get(p) == sha
        }
        changed_blobs = [b for b in blobs if b["path"] not in unchanged_paths]

        print(
            f"[Index] Incremental update for {repo_name}@{resolved_branch}: "
            f"{len(unchanged_paths)} unchanged, {len(changed_blobs)} new/modified"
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

        new_files = fetch_selected_blobs(owner, repo, resolved_branch, changed_blobs)
        new_chunks: list[dict] = []
        for f in new_files:
            new_chunks.extend(
                chunk_file(f["path"], f["content"], sha=f.get("sha", ""), repo_name=repo_name)
            )

        if new_chunks:
            new_emb = embed_texts([c["text"] for c in new_chunks])
            all_chunks = kept_chunks + new_chunks
            all_emb = np.vstack([kept_emb, new_emb]) if len(kept_emb) else new_emb
        else:
            all_chunks = kept_chunks
            all_emb = kept_emb

        if not all_chunks:
            raise ValueError("No readable files found in this repository")

        vs = RepoVectorStore()
        vs.build_from_parts(all_chunks, all_emb)

        summary = cached["summary"] or generate_repo_summary(new_files, owner, repo)
        final_hashes = {c["path"]: c.get("sha", new_hashes.get(c["path"], "")) for c in all_chunks}

        save_cached_repo(
            owner, repo, resolved_branch, commit_sha, summary, final_hashes, all_chunks, all_emb
        )
        return vs, summary, owner, repo, resolved_branch, len(final_hashes), "incremental"

    # 3. Cold build (no prior cache)
    files = fetch_selected_blobs(owner, repo, resolved_branch, blobs)
    if not files:
        raise ValueError("No readable files found in this repository")

    vs = RepoVectorStore()
    vs.build(files, repo_name=repo_name)
    summary = generate_repo_summary(files, owner, repo)

    file_hashes = {f["path"]: f.get("sha", "") for f in files}
    if vs.embeddings is not None:
        save_cached_repo(
            owner, repo, resolved_branch, commit_sha, summary, file_hashes, vs.chunks, vs.embeddings
        )

    return vs, summary, owner, repo, resolved_branch, len(files), "full"


# ── Routes ──────────────────────────────────────────────────────────────────

@app.route("/api/load", methods=["POST"])
def load_repo():
    data = request.json or {}
    github_url = data.get("url", "").strip()
    branch = (data.get("branch") or "").strip() or None
    sid = data.get("session_id", DEFAULT_SESSION)

    if not github_url:
        return jsonify({"error": "No URL provided"}), 400

    try:
        vs, summary, owner, repo, resolved_branch, files_count, mode = _build_or_update_index(
            github_url, branch=branch
        )

        sess = _get_session(sid)
        sess["vector_store"] = vs
        sess["summary"] = summary
        sess["owner"] = owner
        sess["repo"] = repo
        sess["branch"] = resolved_branch
        sess["files_count"] = files_count
        sess["history"] = []  # reset chat history when loading a new repo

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


@app.route("/api/ask", methods=["POST"])
def ask():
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
