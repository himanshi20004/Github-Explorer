import requests
import os
import base64
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed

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


def parse_github_url(url: str):
    """Extract owner and repo from GitHub URL (supports /tree/branch paths too)."""
    url = url.rstrip("/")
    path = urlparse(url).path.strip("/")
    parts = path.split("/")
    if len(parts) < 2:
        raise ValueError("Invalid GitHub URL — expected https://github.com/owner/repo")
    owner, repo = parts[0], parts[1]
    # Strip .git suffix if present
    repo = repo.removesuffix(".git")
    return owner, repo


def _default_branch(owner: str, repo: str) -> str:
    """Get the default branch name from the GitHub API."""
    url = f"https://api.github.com/repos/{owner}/{repo}"
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    return resp.json().get("default_branch", "main")


def fetch_repo_tree(owner: str, repo: str):
    """Fetch the full recursive file tree using the Git Trees API."""
    branch = _default_branch(owner, repo)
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
    # Skip ignored directories
    for part in parts[:-1]:
        if part in IGNORE_DIRS or part.startswith("."):
            return False
    # Skip ignored extensions
    lower = path.lower()
    for ext in IGNORE_EXTENSIONS:
        if lower.endswith(ext):
            return False
    # Skip oversized files
    if size > MAX_FILE_SIZE:
        return False
    # Must have some extension or be a known config/script file
    basename = parts[-1]
    if "." not in basename and basename not in {
        "Makefile", "Dockerfile", "Procfile", "Brewfile", "Rakefile",
        "Gemfile", "Pipfile", "Vagrantfile", "Guardfile",
    }:
        return False
    return True


def _fetch_raw(owner: str, repo: str, path: str, sha: str) -> str | None:
    """Fetch raw file content via the blob SHA (fastest, no base64 overhead)."""
    # Try raw.githubusercontent.com first (no auth needed for public repos, fastest)
    branch_guess = "main"
    raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch_guess}/{path}"
    try:
        resp = requests.get(raw_url, headers=HEADERS, timeout=10)
        if resp.status_code == 200:
            return resp.text
    except Exception:
        pass

    # Fallback: use the blobs API with the SHA
    blob_url = f"https://api.github.com/repos/{owner}/{repo}/git/blobs/{sha}"
    try:
        resp = requests.get(blob_url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return None
        data = resp.json()
        if data.get("encoding") == "base64":
            return base64.b64decode(data["content"]).decode("utf-8", errors="ignore")
    except Exception:
        pass
    return None


def fetch_repo_files(github_url: str) -> tuple[list[dict], str, str]:
    """Main entry: fetch all text files from a GitHub repo (up to MAX_FILES)."""
    owner, repo = parse_github_url(github_url)
    print(f"[Fetcher] Fetching tree for {owner}/{repo}…")
    tree = fetch_repo_tree(owner, repo)

    blobs = [item for item in tree if item["type"] == "blob"]
    text_blobs = [
        b for b in blobs
        if should_include_file(b["path"], b.get("size", 0))
    ]

    # Sort by size ascending so we grab the most files in budget
    text_blobs.sort(key=lambda b: b.get("size", 0))
    capped = text_blobs[:MAX_FILES]

    print(f"[Fetcher] {len(text_blobs)} candidate files (from {len(blobs)} total); fetching up to {len(capped)}")

    files = []

    def fetch_one(item):
        path = item["path"]
        sha = item.get("sha", "")
        content = _fetch_raw(owner, repo, path, sha)
        if content and content.strip():
            return {"path": path, "content": content}
        return None

    # Parallel fetch with 10 workers
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(fetch_one, item): item for item in capped}
        for future in as_completed(futures):
            result = future.result()
            if result:
                files.append(result)
                print(f"[Fetcher] ✓ {result['path']}")

    # Sort by path for deterministic ordering
    files.sort(key=lambda f: f["path"])
    print(f"[Fetcher] Loaded {len(files)} files total")
    return files, owner, repo
