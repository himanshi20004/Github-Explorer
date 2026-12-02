import os
import re
from groq import Groq
from vector_store import RepoVectorStore

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL = "openai/gpt-oss-120b"


def _clean_answer(text: str) -> str:
    """Strip leaked thinking tags and ensure we start with a heading."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(
        r"(Here'?s?\s+(a\s+)?thinking\s+process.*?(?=##))",
        "", text, flags=re.DOTALL | re.IGNORECASE,
    )
    text = re.sub(
        r"(\*{0,2}(Self-Correction|Output Generation|Proceeds?|Draft|Verification"
        r"|Step \d|Note:|Wait,|Let me|I will|I'll ensure).*?\n)",
        "", text, flags=re.IGNORECASE,
    )
    text = text.strip()
    if not text.startswith("#"):
        idx = text.find("##")
        if idx != -1:
            text = text[idx:]
    return text


def answer_question(
    question: str,
    vector_store: RepoVectorStore,
    repo_summary: str,
    owner: str,
    repo: str,
) -> dict:
    chunks = vector_store.search(question, k=8)
    context_parts = []
    sources = []

    for c in chunks:
        line_info = ""
        if c.get("start_line") and c.get("end_line"):
            line_info = f" (L{c['start_line']}-L{c['end_line']})"
        context_parts.append(f"### {c['path']}{line_info}\n```\n{c['content'][:1200]}\n```")
        if c["path"] not in sources:
            sources.append(c["path"])

    context = "\n\n".join(context_parts)

    system_prompt = f"""You are RepoMind, an expert code analyst. Answer questions about GitHub repositories.

Repository: {owner}/{repo}
Summary: {repo_summary}

OUTPUT RULES — NEVER break these:
- Output ONLY the final answer. Zero thinking. Zero reasoning steps. Zero meta-commentary.
- Begin your response with ## Overview immediately.
- Always use this exact markdown structure:

## Overview
2-3 sentence direct answer.

## How It Works
Step-by-step explanation referencing specific files and functions.

## Key Files & Their Roles
| File | Role |
|------|------|
| `file.py` | What it does |

## Architecture Notes
Design patterns, data flow, important decisions.

EXTRA FORMATTING RULES:
- If asked about file/folder structure, always render it as a code block with tree format using └──, ├──, │ characters.
- Use **bold** for important terms.
- Use `inline code` for ALL file names, function names, variables, class names.
- Use bullet points for lists of 3+ items.
- Keep sections tight — no padding sentences.
- If you cannot answer from the provided context, say so clearly."""

    user_prompt = f"""Question: {question}

Relevant code:
{context}

Answer now. Start with ## Overview immediately. No thinking."""

    response = groq_client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        max_tokens=2000,
        reasoning_effort="low",
    )

    answer = response.choices[0].message.content or ""
    answer = _clean_answer(answer)
    return {"answer": answer, "sources": sources}


def generate_repo_summary(files: list[dict], owner: str, repo: str) -> str:
    """Generate a 3-sentence summary of the repository."""
    priority_files = [
        "README.md", "readme.md", "package.json", "pyproject.toml",
        "setup.py", "main.py", "app.py", "index.js", "index.ts",
        "Cargo.toml", "go.mod", "pom.xml", "build.gradle",
    ]

    overview_content = []
    for fname in priority_files:
        for f in files:
            if f["path"].lower().endswith(fname.lower()) or f["path"] == fname:
                overview_content.append(f"### {f['path']}\n{f['content'][:1500]}")
                break

    file_list = "\n".join(f"- {f['path']}" for f in files[:80])

    prompt = f"""Analyze this GitHub repository: {owner}/{repo}

Files present:
{file_list}

Key file contents:
{''.join(overview_content[:4000])}

Reply with ONLY 3 sentences. No preamble. No labels. Just the sentences.
Cover: what it does, tech stack, architecture."""

    response = groq_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=300,
        reasoning_effort="low",
    )
    return (response.choices[0].message.content or "").strip()
