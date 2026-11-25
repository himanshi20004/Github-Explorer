import os
import uuid
import threading
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from flask import Flask, request, jsonify
from flask_cors import CORS

from fetcher import fetch_repo_files
from vector_store import RepoVectorStore
from agent import answer_question, generate_repo_summary

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# ── Per-session storage (keyed by session_id) ──────────────────────────────
_sessions: dict[str, dict] = {}
_lock = threading.Lock()

DEFAULT_SESSION = "default"


def _get_session(sid: str) -> dict:
    with _lock:
        if sid not in _sessions:
            _sessions[sid] = {
                "vector_store": None,
                "summary": "",
                "owner": "",
                "repo": "",
                "files_count": 0,
            }
        return _sessions[sid]


# ── Routes ──────────────────────────────────────────────────────────────────

@app.route("/api/load", methods=["POST"])
def load_repo():
    data = request.json or {}
    github_url = data.get("url", "").strip()
    sid = data.get("session_id", DEFAULT_SESSION)

    if not github_url:
        return jsonify({"error": "No URL provided"}), 400

    try:
        files, owner, repo = fetch_repo_files(github_url)
        if not files:
            return jsonify({"error": "No readable files found in this repository"}), 400

        vs = RepoVectorStore()
        vs.build(files)
        summary = generate_repo_summary(files, owner, repo)

        sess = _get_session(sid)
        sess["vector_store"] = vs
        sess["summary"] = summary
        sess["owner"] = owner
        sess["repo"] = repo
        sess["files_count"] = len(files)

        return jsonify({
            "success": True,
            "session_id": sid,
            "owner": owner,
            "repo": repo,
            "files_indexed": len(files),
            "summary": summary,
        })
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        print(f"[Error /api/load] {e}")
        import traceback; traceback.print_exc()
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
        )
        return jsonify(result)
    except Exception as e:
        print(f"[Error /api/ask] {e}")
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/status", methods=["GET"])
def status():
    sid = request.args.get("session_id", DEFAULT_SESSION)
    sess = _get_session(sid)
    return jsonify({
        "loaded": sess["vector_store"] is not None,
        "repo": f"{sess['owner']}/{sess['repo']}" if sess["owner"] else None,
        "files_indexed": sess["files_count"],
        "summary": sess["summary"],
    })


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
