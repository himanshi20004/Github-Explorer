// ── Config ────────────────────────────────────────────────────────────────
// Reads the backend URL from localStorage so users can override it,
// otherwise falls back to the Render deployment.
const DEFAULT_API = "https://github-explorer-backend-rut5.onrender.com/api";
const API = localStorage.getItem("repomind_api") || DEFAULT_API;

const SESSION_ID = "user-" + Math.random().toString(36).slice(2, 10);

const SUGGESTIONS = [
  "How does this project work overall?",
  "Show me the full file structure",
  "What is the main entry point?",
  "How is data stored or fetched?",
  "What are the key dependencies?",
  "How is authentication handled?",
  "What design patterns are used?",
  "Explain the data flow end-to-end",
];

let repoLoaded = false;
let messageCount = 0;

// ── Marked configuration ───────────────────────────────────────────────────
const renderer = new marked.Renderer();

// Override code block rendering to add copy button
renderer.code = function (code, lang) {
  const language = lang && hljs.getLanguage(lang) ? lang : "plaintext";
  const highlighted =
    language === "plaintext"
      ? hljs.highlightAuto(typeof code === "object" ? code.text : code).value
      : hljs.highlight(typeof code === "object" ? code.text : code, { language }).value;
  const escapedLang = escHtml(lang || "");
  return `<div class="code-block">
    <div class="code-header">
      <span class="code-lang">${escapedLang}</span>
      <button class="copy-btn" onclick="copyCode(this)" title="Copy code">Copy</button>
    </div>
    <pre><code class="hljs language-${escapedLang}">${highlighted}</code></pre>
  </div>`;
};

marked.use({
  renderer,
  breaks: true,
  gfm: true,
});

// ── Load Repo ─────────────────────────────────────────────────────────────
async function loadRepo() {
  const url = document.getElementById("repoUrl").value.trim();
  if (!url) {
    showLoadError("Please enter a GitHub repository URL.");
    return;
  }
  if (!url.includes("github.com")) {
    showLoadError("Please enter a valid GitHub URL (e.g. https://github.com/owner/repo).");
    return;
  }

  hideLoadError();
  showOverlay();
  setLoadBtn(true);

  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 360000); // 6 min

    const res = await fetch(`${API}/load`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, session_id: SESSION_ID }),
      signal: controller.signal,
    });
    clearTimeout(timeout);

    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || "Failed to load repository");

    // Populate sidebar
    document.getElementById("repoName").textContent = `${data.owner}/${data.repo}`;
    document.getElementById("filesCount").textContent = `${data.files_indexed} files`;
    document.getElementById("repoSummary").textContent = data.summary;
    document.getElementById("repoInfo").classList.remove("hidden");

    // Build suggestion chips
    const sqList = document.getElementById("sqList");
    sqList.innerHTML = "";
    SUGGESTIONS.forEach((q) => {
      const b = document.createElement("button");
      b.className = "sq-item";
      b.textContent = q;
      b.onclick = () => {
        document.getElementById("questionInput").value = q;
        askQuestion();
        closeSidebarOnMobile();
      };
      sqList.appendChild(b);
    });
    document.getElementById("suggestedSection").classList.remove("hidden");

    // Update header
    document.getElementById("chatHeaderTitle").textContent =
      `${data.owner}/${data.repo}  ·  ${data.files_indexed} files indexed`;
    document.getElementById("emptyState").classList.add("hidden");
    document.getElementById("clearBtn").classList.remove("hidden");

    // Enable input
    document.getElementById("questionInput").disabled = false;
    document.getElementById("askBtn").disabled = false;
    document.getElementById("questionInput").focus();

    repoLoaded = true;
    hideOverlay();
    addSysMsg(`✓ ${data.files_indexed} files indexed successfully. Ask me anything about ${data.owner}/${data.repo}!`);
  } catch (err) {
    hideOverlay();
    if (err.name === "AbortError") {
      showLoadError(
        "Request timed out (6 min). The server may still be waking up on Render's free tier — please try again in 30 seconds."
      );
    } else {
      showLoadError("Error: " + err.message);
    }
  } finally {
    setLoadBtn(false);
  }
}

// ── Ask Question ──────────────────────────────────────────────────────────
async function askQuestion() {
  const input = document.getElementById("questionInput");
  const question = input.value.trim();
  if (!question || !repoLoaded) return;

  input.value = "";
  autoResize(input);
  addUserMessage(question);
  const thinkingEl = addThinking();
  document.getElementById("askBtn").disabled = true;
  messageCount++;

  try {
    const res = await fetch(`${API}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, session_id: SESSION_ID }),
    });
    const data = await res.json();
    thinkingEl.remove();
    if (!res.ok || data.error) throw new Error(data.error || "Failed to get answer");
    addAIMessage(data.answer, data.sources);
  } catch (err) {
    thinkingEl.remove();
    addAIMessage(`**Error:** ${err.message}\n\nPlease try again.`, []);
  } finally {
    document.getElementById("askBtn").disabled = false;
    input.focus();
  }
}

function handleKey(e) {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    askQuestion();
  }
  autoResize(e.target);
}

function autoResize(el) {
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 160) + "px";
}

function clearChat() {
  if (!confirm("Clear the conversation?")) return;
  document.getElementById("messages").innerHTML = "";
  messageCount = 0;
  addSysMsg("Chat cleared. The repo is still indexed — keep asking questions!");
}

// ── Message builders ──────────────────────────────────────────────────────
function addUserMessage(text) {
  const msgs = document.getElementById("messages");
  const el = document.createElement("div");
  el.className = "message";
  el.innerHTML = `
    <div class="msg-header">
      <div class="msg-avatar user">U</div>
      <span class="msg-role">You</span>
    </div>
    <div class="msg-body user-body">${escHtml(text)}</div>
  `;
  msgs.appendChild(el);
  scrollChat();
}

function addAIMessage(text, sources) {
  const msgs = document.getElementById("messages");
  const el = document.createElement("div");
  el.className = "message";

  const rendered = marked.parse(text);

  const sourcesHtml =
    sources && sources.length
      ? `<div class="sources-row">
           <span class="sources-label">Referenced files:</span>
           ${sources.map((s) => `<span class="source-chip">${escHtml(s)}</span>`).join("")}
         </div>`
      : "";

  el.innerHTML = `
    <div class="msg-header">
      <div class="msg-avatar ai">AI</div>
      <span class="msg-role">RepoMind</span>
    </div>
    <div class="msg-body markdown-body">${rendered}</div>
    ${sourcesHtml}
  `;

  msgs.appendChild(el);
  scrollChat();
}

function addSysMsg(text) {
  const msgs = document.getElementById("messages");
  const el = document.createElement("div");
  el.className = "system-msg";
  el.textContent = text;
  msgs.appendChild(el);
  scrollChat();
}

function addThinking() {
  const msgs = document.getElementById("messages");
  const el = document.createElement("div");
  el.className = "message";
  el.innerHTML = `
    <div class="msg-header">
      <div class="msg-avatar ai">AI</div>
      <span class="msg-role">RepoMind</span>
    </div>
    <div class="thinking">
      <div class="think-dots">
        <div class="think-dot"></div>
        <div class="think-dot"></div>
        <div class="think-dot"></div>
      </div>
      Analyzing codebase…
    </div>
  `;
  msgs.appendChild(el);
  scrollChat();
  return el;
}

// ── Copy Code ─────────────────────────────────────────────────────────────
function copyCode(btn) {
  const pre = btn.closest(".code-block").querySelector("pre");
  const code = pre.querySelector("code").innerText;
  navigator.clipboard.writeText(code).then(() => {
    btn.textContent = "Copied!";
    btn.classList.add("copied");
    setTimeout(() => {
      btn.textContent = "Copy";
      btn.classList.remove("copied");
    }, 2000);
  }).catch(() => {
    // Fallback for older browsers
    const ta = document.createElement("textarea");
    ta.value = code;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    document.body.removeChild(ta);
    btn.textContent = "Copied!";
    setTimeout(() => { btn.textContent = "Copy"; }, 2000);
  });
}

// ── Dark / Light mode ─────────────────────────────────────────────────────
function toggleTheme() {
  const html = document.documentElement;
  const isDark = html.getAttribute("data-theme") === "dark";
  const newTheme = isDark ? "light" : "dark";
  html.setAttribute("data-theme", newTheme);
  localStorage.setItem("repomind_theme", newTheme);
  updateThemeBtn(newTheme);
  // Swap highlight.js theme
  document.getElementById("hljs-theme").href = isDark
    ? "https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github.min.css"
    : "https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github-dark.min.css";
}

function updateThemeBtn(theme) {
  document.getElementById("themeIcon").textContent = theme === "dark" ? "☀️" : "🌙";
  document.getElementById("themeLabel").textContent = theme === "dark" ? "Light mode" : "Dark mode";
}

// ── Sidebar (mobile) ──────────────────────────────────────────────────────
function toggleSidebar() {
  const sidebar = document.getElementById("sidebar");
  const overlay = document.getElementById("sidebarOverlay");
  const isOpen = sidebar.classList.contains("sidebar-open");
  sidebar.classList.toggle("sidebar-open", !isOpen);
  overlay.classList.toggle("hidden", isOpen);
}

function closeSidebarOnMobile() {
  if (window.innerWidth <= 768) {
    document.getElementById("sidebar").classList.remove("sidebar-open");
    document.getElementById("sidebarOverlay").classList.add("hidden");
  }
}

// ── Loading overlay ───────────────────────────────────────────────────────
function showOverlay() {
  const overlay = document.createElement("div");
  overlay.id = "loadOverlay";
  overlay.className = "load-overlay";
  overlay.innerHTML = `
    <div class="load-card">
      <div class="load-icon">⬡</div>
      <h3>Indexing Repository</h3>
      <p id="overlayMsg">Fetching files, generating embeddings<br>and building vector index…</p>
      <div class="progress-bar-bg"><div class="progress-bar"></div></div>
      <p class="overlay-hint">This takes 30–120 seconds for large repos.<br>Render free tier may need a 30s warm-up.</p>
    </div>
  `;
  document.body.appendChild(overlay);

  // Animated status messages
  const messages = [
    "Fetching file tree from GitHub…",
    "Downloading source files in parallel…",
    "Chunking code into semantic segments…",
    "Generating embeddings with Cohere…",
    "Building FAISS vector index…",
    "Generating repository summary…",
    "Almost there…",
  ];
  let i = 0;
  window._overlayInterval = setInterval(() => {
    const p = document.getElementById("overlayMsg");
    if (p && i < messages.length) {
      p.textContent = messages[i++];
    }
  }, 8000);
}

function hideOverlay() {
  clearInterval(window._overlayInterval);
  const el = document.getElementById("loadOverlay");
  if (el) el.remove();
}

// ── Helpers ───────────────────────────────────────────────────────────────
function setLoadBtn(loading) {
  document.getElementById("loadBtnText").textContent = loading ? "Indexing…" : "Analyze Repository";
  document.getElementById("loadSpinner").classList.toggle("hidden", !loading);
  document.getElementById("loadBtn").disabled = loading;
}

function showLoadError(msg) {
  const el = document.getElementById("loadError");
  el.textContent = msg;
  el.classList.remove("hidden");
}

function hideLoadError() {
  document.getElementById("loadError").classList.add("hidden");
}

function scrollChat() {
  const area = document.getElementById("chatArea");
  area.scrollTop = area.scrollHeight;
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ── Init ──────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  // Restore saved theme
  const saved = localStorage.getItem("repomind_theme") || "dark";
  document.documentElement.setAttribute("data-theme", saved);
  updateThemeBtn(saved);
  if (saved === "light") {
    document.getElementById("hljs-theme").href =
      "https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github.min.css";
  }

  // Auto-resize textarea
  const ta = document.getElementById("questionInput");
  ta.addEventListener("input", () => autoResize(ta));
});
