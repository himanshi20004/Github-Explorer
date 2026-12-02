import json
import os
import shutil
import tempfile
import time
import numpy as np

CACHE_DIR = os.path.join(tempfile.gettempdir(), "repomind_cache")
MAX_CACHED_REPOS = 5


def _repo_dir(owner: str, repo: str, branch: str = "main") -> str:
    safe = f"{owner}__{repo}__{branch}".replace("/", "_").replace("..", "_")
    return os.path.join(CACHE_DIR, safe)


def _evict_if_needed() -> None:
    """Keep at most MAX_CACHED_REPOS on disk using least-recently-used mtime."""
    if not os.path.isdir(CACHE_DIR):
        return
    entries = [
        os.path.join(CACHE_DIR, name)
        for name in os.listdir(CACHE_DIR)
        if os.path.isdir(os.path.join(CACHE_DIR, name))
    ]
    if len(entries) <= MAX_CACHED_REPOS:
        return
    entries.sort(key=lambda p: os.path.getmtime(p))
    for old in entries[: len(entries) - MAX_CACHED_REPOS]:
        shutil.rmtree(old, ignore_errors=True)


def load_cached_repo(owner: str, repo: str, branch: str = "main") -> dict | None:
    """Load cached metadata, chunks, and embeddings for a repo+branch if available."""
    rdir = _repo_dir(owner, repo, branch)
    meta_path = os.path.join(rdir, "meta.json")
    emb_path = os.path.join(rdir, "embeddings.npy")
    if not os.path.isfile(meta_path) or not os.path.isfile(emb_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        embeddings = np.load(emb_path)
        os.utime(rdir, None)
        return {
            "commit_sha": meta.get("commit_sha", ""),
            "summary": meta.get("summary", ""),
            "file_hashes": meta.get("file_hashes", {}),
            "files_count": meta.get("files_count", 0),
            "chunks": meta.get("chunks", []),
            "embeddings": embeddings,
        }
    except Exception as e:
        print(f"[Cache] Failed to load cache for {owner}/{repo}@{branch}: {e}")
        return None


def save_cached_repo(
    owner: str,
    repo: str,
    branch: str,
    commit_sha: str,
    summary: str,
    file_hashes: dict[str, str],
    chunks: list[dict],
    embeddings: np.ndarray,
) -> None:
    """Persist repo index, file SHAs, and embeddings to disk."""
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        rdir = _repo_dir(owner, repo, branch)
        os.makedirs(rdir, exist_ok=True)

        meta = {
            "commit_sha": commit_sha,
            "summary": summary,
            "file_hashes": file_hashes,
            "files_count": len(file_hashes),
            "chunks": chunks,
            "updated_at": time.time(),
        }
        with open(os.path.join(rdir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f)
        np.save(os.path.join(rdir, "embeddings.npy"), embeddings)
        os.utime(rdir, None)
        _evict_if_needed()
        print(f"[Cache] Saved {owner}/{repo}@{branch} ({len(chunks)} chunks, sha={commit_sha[:7]})")
    except Exception as e:
        print(f"[Cache] Failed to save cache for {owner}/{repo}@{branch}: {e}")
