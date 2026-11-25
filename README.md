# 🧠 RepoMind — AI-Powered GitHub Repo Explorer

**Live Demo:** [github-explorer-bl8d.vercel.app](https://github-explorer-bl8d.vercel.app/)

RepoMind is an intelligent repository explorer. Paste any public GitHub URL and instantly analyze its architecture, files, and code logic using AI — powered by **Groq (Llama 3.3 70B)**, **Cohere embeddings**, and **FAISS vector search**.

---

## ✨ Features

- 🗂 **Index up to 200 files** — parallelized fetching, far beyond the old 40-file cap
- 🔍 **Semantic vector search** — Cohere `embed-english-v3.0` + FAISS inner-product index
- 🤖 **Smart AI answers** — Groq `llama-3.3-70b-versatile` with structured markdown output
- 🌙 **Dark / Light mode** — persisted in localStorage
- 📋 **Copy code blocks** — one-click copy button on every code snippet
- 📱 **Mobile responsive** — slide-in sidebar with hamburger menu
- 🔁 **Retry logic** — rate-limit aware embedder with exponential back-off
- 🛡 **Input validation** — URL checks, inline error messages (no more alert() spam)
- 🌲 **Smart filtering** — ignores `node_modules`, `venv`, binaries, lock files automatically

---

## 🏗 Architecture

```
GitHub URL
    │
    ▼
[fetcher.py] ── Git Trees API ──► 200 files (parallel fetch, 10 workers)
    │
    ▼
[vector_store.py] ── chunk_file() ──► FAISS IndexFlatIP
    │                 embed_texts() (Cohere)
    ▼
[agent.py] ── vector_store.search(k=8) ──► Groq Llama 3.3 70B ──► Markdown answer
    │
    ▼
[app.py] Flask REST API  ◄──► frontend (HTML/CSS/JS)
```

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Vanilla HTML + CSS + JS (no build step) |
| Backend | Python 3.11 · Flask · flask-cors |
| LLM | Groq API — `llama-3.3-70b-versatile` (free tier) |
| Embeddings | Cohere — `embed-english-v3.0` (free tier) |
| Vector Store | FAISS `IndexFlatIP` (cosine similarity) |
| Deployment | Render (backend) · Vercel / GitHub Pages (frontend) |

---

## 📦 Local Setup

### 1. Clone & configure

```bash
git clone https://github.com/himanshi20004/Github-Explorer.git
cd Github-Explorer
cp .env.example .env
# Fill in your API keys in .env
```

### 2. Backend

```bash
cd backend
python -m venv venv

# Windows:
.\venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
python app.py          # starts on http://localhost:5000
```

### 3. Frontend

Open `frontend/index.html` directly in your browser — **no build step needed**.

The frontend auto-connects to the Render backend. To use your local backend, open the browser console and run:

```js
localStorage.setItem("repomind_api", "http://localhost:5000/api")
```

Then refresh the page.

---

## 📂 Project Structure

```
GithubExplorer/
├── backend/
│   ├── app.py           # Flask API (thread-safe per-session storage)
│   ├── agent.py         # Groq LLM orchestration
│   ├── fetcher.py       # Parallel GitHub file fetcher (up to 200 files)
│   ├── embedder.py      # Cohere embeddings with retry logic
│   ├── vector_store.py  # FAISS index with diversity-aware search
│   └── requirements.txt
├── frontend/
│   ├── index.html       # App shell (dark/light mode, mobile)
│   ├── app.js           # UI logic (copy buttons, theme toggle, error handling)
│   └── style.css        # CSS variables for dark/light themes + responsive layout
├── .env.example         # Template — copy to .env and fill in keys
├── .gitignore
└── README.md
```

---

## 🔑 Required API Keys (all free tiers)

| Key | Where to get |
|-----|-------------|
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) |
| `COHERE_API_KEY` | [dashboard.cohere.com](https://dashboard.cohere.com) |
| `GITHUB_TOKEN` | [github.com/settings/tokens](https://github.com/settings/tokens) — optional, for higher rate limits |

> **Security:** Never commit your `.env` file. It is in `.gitignore` by default.
