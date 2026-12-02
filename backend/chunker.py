import ast
import os
import re


STRUCTURAL_EXTENSIONS = {
    ".js", ".jsx", ".mjs", ".cjs",
    ".ts", ".tsx",
    ".java", ".kt", ".scala",
    ".go", ".rs", ".c", ".cpp", ".cc", ".h", ".hpp", ".cs",
    ".php", ".rb", ".swift",
}

LANGUAGE_MAP = {
    ".py": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".java": "java", ".kt": "kotlin", ".scala": "scala",
    ".go": "go", ".rs": "rust",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp",
    ".cs": "csharp", ".php": "php", ".rb": "ruby", ".swift": "swift",
    ".html": "html", ".css": "css", ".scss": "scss",
    ".json": "json", ".yml": "yaml", ".yaml": "yaml", ".toml": "toml",
    ".md": "markdown", ".sh": "shell", ".sql": "sql",
}

_DECL_PATTERN = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?)?"
    r"(?:async\s+)?"
    r"(?:public|private|protected|static|final|abstract|override|virtual|pub|const|let|var)?"
    r"\s*(?:function\b|class\b|interface\b|type\b|enum\b|struct\b|impl\b|trait\b|func\b|fn\b|def\b|module\b)"
    r"|\s*(?:export\s+)?(?:const|let|var)\s+[A-Za-z_$][\w$]*\s*=\s*(?:async\s*)?\([^)]*\)\s*=>"
)

_SYMBOL_EXTRACT = re.compile(
    r"(?:function|class|interface|type|enum|struct|impl|trait|func|fn|def|module)\s+([A-Za-z_][\w]*)"
    r"|(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*="
)


def detect_language(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    return LANGUAGE_MAP.get(ext, "text")


def _infer_chunk_type(content: str, symbols: list[str]) -> str:
    if re.search(r"^\s*(?:export\s+)?class\b", content, re.MULTILINE):
        return "class"
    if symbols or re.search(r"^\s*(?:async\s+)?(?:def|function|func|fn)\b", content, re.MULTILINE):
        return "function"
    return "module"


def _format_chunk(
    path: str,
    content: str,
    start_line: int,
    end_line: int,
    symbols: list[str] | None = None,
    sha: str = "",
    repo_name: str = "",
    chunk_type: str | None = None,
) -> dict:
    """Build a metadata-rich chunk with a contextual retrieval header."""
    symbols = symbols or []
    language = detect_language(path)
    ctype = chunk_type or _infer_chunk_type(content, symbols)

    ctx_parts = []
    if repo_name:
        ctx_parts.append(f"Repository: {repo_name}")
    ctx_parts.append(f"Language: {language}")
    ctx_parts.append(f"File: {path} (L{start_line}-{end_line})")
    header = " | ".join(ctx_parts)
    sym_header = f"\nSymbols: {', '.join(symbols)}" if symbols else ""

    return {
        "repo": repo_name,
        "path": path,
        "language": language,
        "chunk_type": ctype,
        "sha": sha,
        "content": content,
        "symbols": symbols,
        "start_line": start_line,
        "end_line": end_line,
        "text": f"{header}{sym_header}\n\n{content}",
    }


def _chunk_lines(
    path: str,
    lines: list[str],
    start_offset: int = 1,
    max_chars: int = 4000,
    overlap_lines: int = 15,
    symbols: list[str] | None = None,
    sha: str = "",
    repo_name: str = "",
) -> list[dict]:
    """Fallback line-based overlapping chunker."""
    chunks: list[dict] = []
    current: list[str] = []
    current_len = 0
    chunk_start = start_offset

    for idx, line in enumerate(lines):
        current.append(line)
        current_len += len(line) + 1

        if current_len >= max_chars:
            chunk_text = "\n".join(current)
            end_line = start_offset + idx
            chunks.append(
                _format_chunk(path, chunk_text, chunk_start, end_line, symbols, sha, repo_name)
            )
            overlap = current[-overlap_lines:] if overlap_lines > 0 else []
            current = list(overlap)
            current_len = sum(len(l) + 1 for l in current)
            chunk_start = end_line - len(current) + 1

    if current:
        chunk_text = "\n".join(current)
        if chunk_text.strip():
            end_line = start_offset + len(lines) - 1
            chunks.append(
                _format_chunk(path, chunk_text, chunk_start, end_line, symbols, sha, repo_name)
            )

    return chunks


def _chunk_python_ast(
    path: str, content: str, max_chars: int = 4000, sha: str = "", repo_name: str = ""
) -> list[dict] | None:
    """Parse Python source using ast and group top-level defs/classes cleanly."""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return None

    lines = content.splitlines()
    if not lines:
        return []

    blocks: list[tuple[int, int, list[str]]] = []
    covered_until = 0

    for node in tree.body:
        start = getattr(node, "lineno", None)
        end = getattr(node, "end_lineno", None)
        if start is None or end is None:
            continue

        if hasattr(node, "decorator_list") and node.decorator_list:
            dec_starts = [d.lineno for d in node.decorator_list if hasattr(d, "lineno")]
            if dec_starts:
                start = min(start, min(dec_starts))

        if start - 1 > covered_until:
            gap_text = "\n".join(lines[covered_until : start - 1])
            if gap_text.strip():
                blocks.append((covered_until + 1, start - 1, []))

        syms: list[str] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            syms.append(node.name)
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        syms.append(f"{node.name}.{child.name}")

        blocks.append((start, end, syms))
        covered_until = max(covered_until, end)

    if covered_until < len(lines):
        tail_text = "\n".join(lines[covered_until:])
        if tail_text.strip():
            blocks.append((covered_until + 1, len(lines), []))

    if not blocks:
        return None

    chunks: list[dict] = []
    buf_lines: list[str] = []
    buf_syms: list[str] = []
    buf_start = blocks[0][0]
    buf_end = blocks[0][1]
    buf_len = 0

    def flush():
        nonlocal buf_lines, buf_syms, buf_len
        if not buf_lines:
            return
        text = "\n".join(buf_lines)
        if text.strip():
            if len(text) > max_chars:
                chunks.extend(
                    _chunk_lines(
                        path, buf_lines, buf_start, max_chars=max_chars,
                        symbols=buf_syms, sha=sha, repo_name=repo_name,
                    )
                )
            else:
                chunks.append(
                    _format_chunk(path, text, buf_start, buf_end, buf_syms, sha, repo_name)
                )
        buf_lines = []
        buf_syms = []
        buf_len = 0

    for start, end, syms in blocks:
        block_lines = lines[start - 1 : end]
        block_len = sum(len(l) + 1 for l in block_lines)

        if buf_lines and buf_len + block_len > max_chars:
            flush()
            buf_start = start

        if not buf_lines:
            buf_start = start
        buf_lines.extend(block_lines)
        buf_end = end
        buf_len += block_len
        for s in syms:
            if s not in buf_syms:
                buf_syms.append(s)

    flush()
    return chunks


def _extract_symbols(lines: list[str]) -> list[str]:
    syms: list[str] = []
    for line in lines:
        m = _SYMBOL_EXTRACT.search(line)
        if m:
            name = m.group(1) or m.group(2)
            if name and name not in syms:
                syms.append(name)
    return syms


def _chunk_structural(
    path: str, content: str, max_chars: int = 4000, sha: str = "", repo_name: str = ""
) -> list[dict]:
    """Brace/declaration-aware chunker for JS/TS/Go/Java/Rust/C-family files."""
    lines = content.splitlines()
    if not lines:
        return []

    boundaries: list[int] = [0]
    brace_depth = 0

    for i, line in enumerate(lines):
        if i > 0 and brace_depth == 0 and _DECL_PATTERN.match(line):
            boundaries.append(i)
        brace_depth += line.count("{") - line.count("}")
        if brace_depth < 0:
            brace_depth = 0

    if len(boundaries) <= 1:
        syms = _extract_symbols(lines)
        return _chunk_lines(
            path, lines, 1, max_chars=max_chars, symbols=syms, sha=sha, repo_name=repo_name
        )

    segments: list[tuple[int, int]] = []
    for idx, b_start in enumerate(boundaries):
        b_end = boundaries[idx + 1] if idx + 1 < len(boundaries) else len(lines)
        if b_end > b_start:
            segments.append((b_start, b_end))

    chunks: list[dict] = []
    buf_start = segments[0][0]
    buf_end = segments[0][1]

    def flush_seg(s_idx: int, e_idx: int):
        seg_lines = lines[s_idx:e_idx]
        text = "\n".join(seg_lines)
        if not text.strip():
            return
        syms = _extract_symbols(seg_lines)
        if len(text) > max_chars:
            chunks.extend(
                _chunk_lines(
                    path, seg_lines, s_idx + 1, max_chars=max_chars,
                    symbols=syms, sha=sha, repo_name=repo_name,
                )
            )
        else:
            chunks.append(
                _format_chunk(path, text, s_idx + 1, e_idx, syms, sha, repo_name)
            )

    for s_idx, e_idx in segments[1:]:
        cur_len = sum(len(lines[k]) + 1 for k in range(buf_start, buf_end))
        next_len = sum(len(lines[k]) + 1 for k in range(s_idx, e_idx))
        if cur_len + next_len <= max_chars:
            buf_end = e_idx
        else:
            flush_seg(buf_start, buf_end)
            buf_start, buf_end = s_idx, e_idx

    flush_seg(buf_start, buf_end)
    return chunks


def chunk_file(
    path: str, content: str, max_chars: int = 4000, sha: str = "", repo_name: str = ""
) -> list[dict]:
    """Chunk a file using AST (Python), structural parsing (JS/TS/etc.), or line overlap."""
    if not content or not content.strip():
        return []

    ext = os.path.splitext(path)[1].lower()
    if ext == ".py":
        ast_chunks = _chunk_python_ast(
            path, content, max_chars=max_chars, sha=sha, repo_name=repo_name
        )
        if ast_chunks is not None:
            return ast_chunks

    if ext in STRUCTURAL_EXTENSIONS:
        return _chunk_structural(
            path, content, max_chars=max_chars, sha=sha, repo_name=repo_name
        )

    return _chunk_lines(
        path, content.splitlines(), 1, max_chars=max_chars, sha=sha, repo_name=repo_name
    )
