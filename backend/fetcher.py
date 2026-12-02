import base64
import os
import random
import re
import time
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

_VALID_SEGMENT = re.compile(r"^[A-Za-z0-9._-]+$")
_ALLOWED_HOSTS = {"github.com", "www.github.com"}


class RepoNotFoundError(Exception):
    """Raised when a GitHub repository or branch does not exist (HTTP 404)."""


class GitHubRateLimitError(Exception):
    """Raised when GitHub API rate limits are exhausted (HTTP 403/429)."""


def parse_github_url(url: str, branch: str | None = None) -> tuple[str, str, str | None]:
    """Validate GitHub URL (SSRF-safe) and extract (owner, repo, branch_override)."""
    parsed = urlparse(url.strip())
    if parsed.scheme != "https":
        raise ValueError("Only https://github.com URLs are allowed")
    if parsed.netloc.lower() not in _ALLOWED_HOSTS:
        raise ValueError("Host must be github.com")

    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(parts) < 2:
        raise ValueError("Invalid GitHub URL — expected https://github.com/owner/repo")

    owner, repo = parts[0], parts[1].removesuffix(".git")
    if not _VALID_SEGMENT.match(owner) or not _VALID_SEGMENT.match(repo):
        raise ValueError("Invalid GitHub owner or repository name")

    # Support URLs like https://github.com/owner/repo/tree/feature-branch
    url_branch = None
    if len(parts) >= 4 and parts[2] == "tree":
        url_branch = "/".join(parts[3:])

    selected_branch = (branch or "").strip() or url_branch
    return owner, repo, selected_branch


def _github_get(url: str, timeout: int = 15, max_retries: int = 3) -> requests.Response:
    """Perform a GET request to GitHub with rate-limit backoff and error mapping."""
    for attempt in range(1, max_retries + 1):
        resp = requests.get(url, headers=HEADERS, timeout=timeout)

        if resp.status_code == 404:
            raise RepoNotFoundError(f"GitHub resource not found: {url}")

        is_rate_limit = resp.status_code == 429 or (
            resp.status_code == 403
            and (
                resp.headers.get("X-RateLimit-Remaining") == "0"
                or "rate limit" in resp.text.lower()
            )
        )
        if is_rate_limit:
            if attempt == max_retries:
                raise GitHubRateLimitError(
                    "GitHub API rate limit exceeded. Add a GITHUB_TOKEN or try again later."
                )
            retry_after = resp.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                wait = min(int(retry_after), 15)
            else:
                wait = min((2 ** attempt) + random.uniform(0.1, 0.8), 15.0)
            print(f"[Fetcher] GitHub rate limited ({resp.status_code}) — waiting {wait:.1f}s")
            time.sleep(wait)
            continue

        resp.raise_for_status()
        return resp

    raise GitHubRateLimitError("GitHub request failed after retries")


def _repo_metadata(owner: str, repo: str, branch_override: str | None = None) -> tuple[str, str]:
    """Get target branch name and its latest commit SHA."""
    if branch_override:
        branch = branch_override
    else:
        url = f"https://api.github.com/repos/{owner}/{repo}"
        resp = _github_get(url, timeout=15)
        branch = resp.json().get("default_branch", "main")

    ref_url = f"https://api.github.com/repos/{owner}/{repo}/commits/{branch}"
    ref_resp = _github_get(ref_url, timeout=15)
    commit_sha = ref_resp.json().get("sha", branch)
    return branch, commit_sha


def fetch_repo_tree(owner: str, repo: str, branch: str) -> list[dict]:
    """Fetch the full recursive file tree using the Git Trees API."""
    api_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{branch}?recursive=1"
    resp = _github_get(api_url, timeout=30)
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


def file_priority_score(path: str, size: int) -> tuple[int, int]:
    """Rank files by architectural importance (lower tuple = higher priority).

    Tiers:
      0: README, dependency manifests, Dockerfile
      1: Entry points & root configs
      2: Core source directories (src/, backend/, app/, lib/, core/, api/)
      3: General source & docs
      4: Tests, fixtures, mocks
    """
    lower = path.lower()
    basename = lower.rsplit("/", 1)[-1]
    parts = lower.split("/")

    # Tier 4: Tests & mocks always lowest priority
    if (
        any(p in {"test", "tests", "__tests__", "spec", "specs", "fixtures", "mocks"} for p in parts[:-1])
        or basename.startswith("test_")
        or ".test." in basename
        or ".spec." in basename
        or basename.endswith("_test.py")
        or basename.endswith("_test.go")
    ):
        return (4, size)

    # Tier 0: Docs & dependency manifests
    if basename.startswith("readme") or basename in {
        "package.json", "pyproject.toml", "requirements.txt", "setup.py",
        "cargo.toml", "go.mod", "pom.xml", "build.gradle", "dockerfile",
        "docker-compose.yml", "docker-compose.yaml",
    }:
        return (0, size)

    # Tier 1: Entry points & configs
    if basename in {
        "app.py", "main.py", "server.py", "manage.py", "wsgi.py", "asgi.py",
        "index.js", "index.ts", "main.js", "main.ts", "app.jsx", "app.tsx",
        "main.go", "lib.rs", "main.rs",
    }:
        return (1, size)

    # Tier 2: Core source folders
    if any(p in {"src", "backend", "frontend", "app", "lib", "core", "api", "routes", "services"} for p in parts[:-1]):
        return (2, size)

    return (3, size)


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


def get_repo_manifest(
    github_url: str, branch: str | None = None
) -> tuple[str, str, str, str, list[dict]]:
    """Return (owner, repo, branch, commit_sha, prioritized_blobs) without downloading contents."""
    owner, repo, branch_override = parse_github_url(github_url, branch=branch)
    print(f"[Fetcher] Fetching manifest for {owner}/{repo}…")
    resolved_branch, commit_sha = _repo_metadata(owner, repo, branch_override=branch_override)
    tree = fetch_repo_tree(owner, repo, resolved_branch)

    blobs = [item for item in tree if item.get("type") == "blob"]
    text_blobs = [
        b for b in blobs
        if should_include_file(b["path"], b.get("size", 0))
    ]
    text_blobs.sort(key=lambda b: file_priority_score(b["path"], b.get("size", 0)))
    capped = text_blobs[:MAX_FILES]

    print(
        f"[Fetcher] {len(text_blobs)} candidate files (from {len(blobs)} total); "
        f"prioritized top {len(capped)} on branch '{resolved_branch}' ({commit_sha[:7]})"
    )
    return owner, repo, resolved_branch, commit_sha, capped


def fetch_selected_blobs(
    owner: str,
    repo: str,
    branch: str,
    blobs: list[dict],
    progress_cb=None,
) -> list[dict]:
    """Download only the specified blobs in parallel."""
    if not blobs:
        return []

    files: list[dict] = []
    total = len(blobs)
    completed = 0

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
            completed += 1
            result = future.result()
            if result:
                files.append(result)
                print(f"[Fetcher] ✓ {result['path']}")
            if progress_cb and (completed % 5 == 0 or completed == total):
                progress_cb(completed, total)

    files.sort(key=lambda f: f["path"])
    return files


def fetch_repo_files(github_url: str, branch: str | None = None) -> tuple[list[dict], str, str]:
    """Convenience wrapper: fetch prioritized files from a GitHub repo."""
    owner, repo, resolved_branch, _commit_sha, capped = get_repo_manifest(github_url, branch=branch)
    files = fetch_selected_blobs(owner, repo, resolved_branch, capped)
    print(f"[Fetcher] Loaded {len(files)} files total")
    return files, owner, repo
