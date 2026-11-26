# 🧠 RepoMind — AI-Powered GitHub Repo Explorer

**Live Demo:** [github-explorer-bl8d.vercel.app](https://github-explorer-bl8d.vercel.app/)

RepoMind is an intelligent repository explorer. Paste any public GitHub URL and instantly analyze its architecture, files, and code logic using AI — powered by **Groq (`openai/gpt-oss-120b`)**, **Cohere embeddings**, and **FAISS vector search**.

<p align="center">
  <img src="./assets/Screenshot 2026-06-23 120719.png" alt="RepoMind Dashboard Preview" width="100%">
</p>

---

## 🎯 System Architecture & Data Flow

RepoMind seamlessly ingests, embeds, searches, and reasons over remote codebases:

<p align="center">
  <img src="./assets/Screenshot 2026-06-23 121117.png" alt="RepoMind System Flow Diagram" width="85%">
</p>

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
[agent.py] ── vector_store.search(k=8) ──► Groq (openai/gpt-oss-120b) ──► Markdown answer
    │
    ▼
[app.py] Flask REST API  ◄──► frontend (HTML/CSS/JS)
```

---

## ✨ Features

- 🗂 **Index up to 200 files** — parallelized fetching, far beyond the old 40-file cap
- 🔍 **Semantic vector search** — Cohere `embed-english-v3.0` + FAISS inner-product index
- 🤖 **Smart AI answers** — Groq `openai/gpt-oss-120b` with structured markdown output
- 🌙 **Dark / Light mode** — persisted in localStorage
- 📋 **Copy code blocks** — one-click copy button on every code snippet
- 📱 **Mobile responsive** — slide-in sidebar with hamburger menu
- 🔁 **Retry logic** — rate-limit aware embedder with exponential back-off
- 🛡 **Input validation** — URL checks, inline error messages (no more `alert()` spam)
- 🌲 **Smart filtering** — ignores `node_modules`, `venv`, binaries, lock files automatically

---

## 📸 Core Walkthrough

### 1. Welcome & Entry Point
When launching RepoMind, you are presented with a clean, distraction-free empty state prompting you to input a public GitHub repository path.

<p align="center">
  <img src="./assets/Screenshot 2026-06-23 121249.png" alt="Empty Landing State" width="90%">
</p>

### 2. Live Vector Indexing
Once you hit analyze, RepoMind chunk-parses up to 200 project files, passes them through embedding models, and caches them to a local vector space.

<p align="center">
  <img src="./assets/Screenshot 2026-06-23 120623.png" alt="Indexing Modal State" width="50%">
</p>

### 3. Smart Code Mapping & Question Answering
Once indexed, the assistant gives a high-level review of what the repository does and opens a conversational chat panel where file architectures are dynamically visualized.

<p align="center">
  <img src="./assets/Screenshot 2026-06-23 120738.png" alt="Structural Analysis Interaction" width="90%">
</p>

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Vanilla HTML + CSS + JS (no build step) |
| Backend | Python 3.11 · Flask · flask-cors |
| LLM | Groq API — `openai/gpt-oss-120b` (free tier) |
| Embeddings | Cohere — `embed-english-v3.0` (free tier) |
| Vector Store | FAISS `IndexFlatIP` (cosine similarity) |
| Deployment | Render (backend) · Vercel / GitHub Pages (frontend) |

---

## 📦 Local Setup

### 1. Clone & configure

```bash
git clone https://github.com/himanshi20004/Github-Explorer.git
cd Github-Explorer
```

Create a `.env` file in the project root and add your API keys:

```env
GROQ_API_KEY=your_groq_api_key_here
COHERE_API_KEY=your_cohere_api_key_here
GITHUB_TOKEN=your_github_personal_access_token_here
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
├── assets/              # UI and architecture screenshots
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
