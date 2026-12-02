import base64
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

import requests

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
HEADERS = {"Authorization": f"token {GITHUB_TOKEN}"} if GITHUB_TOKEN else {}

IGNORE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".webp",
    ".pdf", ".zip", ".tar", ".gz", ".exe", ".bin", ".lock",
    ".woff", ".woff2", ".ttf", ".eot", ".mp4", ".mp3", ".wav",
    ".pyc", ".pyo", ".class", ".o", ".a", ".so", ".dll",
    ".map", ".min.js", ".min.css",
}

IGNORE_DIRS = {
    "node_modules", ".git", "__pycache__", ".venv", "venv",
    "dist", "build", ".next", ".nuxt", "coverage", ".pytest_cache",
    ".mypy_cache", ".tox", "eggs", ".eggs", "htmlcov",
    "vendor", "third_party", "bower_components",
}

MAX_FILE_SIZE = 150_000   # 150 KB per file
MAX_FILES = 200           # index up to 200 files


def parse_github_url(url: str) -> tuple[str, str]:
    """Extract owner and repo from GitHub URL (supports /tree/branch and .git)."""
    url = url.rstrip("/")
    path = urlparse(url).path.strip("/")
    parts = path.split("/")
    if len(parts) < 2:
        raise ValueError("Invalid GitHub URL — expected https://github.com/owner/repo")
    owner, repo = parts[0], parts[1].removesuffix(".git")
    return owner, repo


def _repo_metadata(owner: str, repo: str) -> tuple[str, str]:
    """Get default branch name and its latest commit/tree SHA."""
    url = f"https://api.github.com/repos/{owner}/{repo}"
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    branch = resp.json().get("default_branch", "main")

    ref_url = f"https://api.github.com/repos/{owner}/{repo}/commits/{branch}"
    ref_resp = requests.get(ref_url, headers=HEADERS, timeout=15)
    commit_sha = ref_resp.json().get("sha", branch) if ref_resp.status_code == 200 else branch
    return branch, commit_sha


def fetch_repo_tree(owner: str, repo: str, branch: str) -> list[dict]:
    """Fetch the full recursive file tree using the Git Trees API."""
    api_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{branch}?recursive=1"
    resp = requests.get(api_url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if data.get("truncated"):
        print("[Fetcher] ⚠ Tree was truncated by GitHub — large repo, partial index.")
    return data.get("tree", [])


def should_include_file(path: str, size: int) -> bool:
    """Filter out binary, large, and irrelevant files."""
    parts = path.split("/")
    for part in parts[:-1]:
        if part in IGNORE_DIRS or part.startswith("."):
            return False
    lower = path.lower()
    for ext in IGNORE_EXTENSIONS:
        if lower.endswith(ext):
            return False
    if size > MAX_FILE_SIZE:
        return False
    basename = parts[-1]
    if "." not in basename and basename not in {
        "Makefile", "Dockerfile", "Procfile", "Brewfile", "Rakefile",
        "Gemfile", "Pipfile", "Vagrantfile", "Guardfile",
    }:
        return False
    return True


def _fetch_raw(owner: str, repo: str, branch: str, path: str, sha: str) -> str | None:
    """Fetch raw file content via raw.githubusercontent.com with blob SHA fallback."""
    raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{path}"
    try:
        resp = requests.get(raw_url, headers=HEADERS, timeout=10)
        if resp.status_code == 200:
            return resp.text
    except Exception:
        pass

    if sha:
        blob_url = f"https://api.github.com/repos/{owner}/{repo}/git/blobs/{sha}"
        try:
            resp = requests.get(blob_url, headers=HEADERS, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("encoding") == "base64":
                    return base64.b64decode(data["content"]).decode("utf-8", errors="ignore")
        except Exception:
            pass
    return None


def get_repo_manifest(github_url: str) -> tuple[str, str, str, str, list[dict]]:
    """Return (owner, repo, branch, commit_sha, candidate_blobs) without downloading contents."""
    owner, repo = parse_github_url(github_url)
    print(f"[Fetcher] Fetching manifest for {owner}/{repo}…")
    branch, commit_sha = _repo_metadata(owner, repo)
    tree = fetch_repo_tree(owner, repo, branch)

    blobs = [item for item in tree if item.get("type") == "blob"]
    text_blobs = [
        b for b in blobs
        if should_include_file(b["path"], b.get("size", 0))
    ]
    text_blobs.sort(key=lambda b: b.get("size", 0))
    capped = text_blobs[:MAX_FILES]

    print(
        f"[Fetcher] {len(text_blobs)} candidate files (from {len(blobs)} total); "
        f"manifest capped at {len(capped)} (commit {commit_sha[:7]})"
    )
    return owner, repo, branch, commit_sha, capped


def fetch_selected_blobs(
    owner: str, repo: str, branch: str, blobs: list[dict]
) -> list[dict]:
    """Download only the specified blobs in parallel."""
    if not blobs:
        return []

    files: list[dict] = []

    def fetch_one(item: dict) -> dict | None:
        path = item["path"]
        sha = item.get("sha", "")
        content = _fetch_raw(owner, repo, branch, path, sha)
        if content and content.strip():
            return {"path": path, "sha": sha, "content": content}
        return None

    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(fetch_one, item): item for item in blobs}
        for future in as_completed(futures):
            result = future.result()
            if result:
                files.append(result)
                print(f"[Fetcher] ✓ {result['path']}")

    files.sort(key=lambda f: f["path"])
    return files


def fetch_repo_files(github_url: str) -> tuple[list[dict], str, str]:
    """Convenience wrapper: fetch all candidate files from a GitHub repo."""
    owner, repo, branch, _commit_sha, capped = get_repo_manifest(github_url)
    files = fetch_selected_blobs(owner, repo, branch, capped)
    print(f"[Fetcher] Loaded {len(files)} files total")
    return files, owner, repo
