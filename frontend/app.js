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
let currentRepoLabel = "";
let currentOwner = "";
let currentRepo = "";
let currentBranch = "main";
let currentRepoUrl = "";
let messageCount = 0;
let chatHistory = []; // used for Markdown export & localStorage persistence

// ── Marked configuration ───────────────────────────────────────────────────
const renderer = new marked.Renderer();

// Override code block rendering to support Mermaid diagrams & copy buttons
renderer.code = function (code, lang) {
  const rawCode = typeof code === "object" ? code.text : code;
  const rawLang = (typeof code === "object" ? code.lang : lang) || "";

  if (rawLang.toLowerCase() === "mermaid") {
    const sanitized = sanitizeMermaid(rawCode);
    return `<div class="mermaid-block" data-mermaid="${escHtml(sanitized)}"><div class="mermaid">${escHtml(sanitized)}</div></div>`;
  }

  const language = rawLang && hljs.getLanguage(rawLang) ? rawLang : "plaintext";
  const highlighted =
    language === "plaintext"
      ? hljs.highlightAuto(rawCode).value
      : hljs.highlight(rawCode, { language }).value;
  const escapedLang = escHtml(rawLang);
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
  const branch = (document.getElementById("repoBranch")?.value || "").trim();
  if (!url) {
    showLoadError("Please enter a GitHub repository URL.");
    return;
  }
  if (!url.startsWith("https://github.com/")) {
    showLoadError("Please enter a valid https://github.com/owner/repo URL.");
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
      body: JSON.stringify({ url, branch: branch || undefined, session_id: SESSION_ID }),
      signal: controller.signal,
    });
    clearTimeout(timeout);

    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || "Failed to load repository");

    const branchLabel = data.branch ? ` (${data.branch})` : "";
    currentOwner = data.owner;
    currentRepo = data.repo;
    currentBranch = data.branch || "main";
    currentRepoUrl = url;
    currentRepoLabel = `${data.owner}/${data.repo}${branchLabel}`;

    // Populate sidebar
    document.getElementById("repoName").textContent = currentRepoLabel;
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
      `${currentRepoLabel}  ·  ${data.files_indexed} files indexed`;
    document.getElementById("emptyState").classList.add("hidden");
    document.getElementById("clearBtn").classList.remove("hidden");
    document.getElementById("exportBtn").classList.remove("hidden");

    // Enable input
    document.getElementById("questionInput").disabled = false;
    document.getElementById("askBtn").disabled = false;
    document.getElementById("questionInput").focus();

    repoLoaded = true;
    chatHistory = [];
    hideOverlay();
    const modeNote =
      data.index_mode === "cache_hit"
        ? " (loaded from cache)"
        : data.index_mode === "incremental"
          ? " (incremental update)"
          : "";
    addSysMsg(`✓ ${data.files_indexed} files indexed${modeNote}. Ask me anything about ${currentRepoLabel}!`);
    saveRepoToStorage(data);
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

// ── Ask Question (SSE Streaming with /api/ask fallback) ───────────────────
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
    const res = await fetch(`${API}/ask/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, session_id: SESSION_ID }),
    });

    if (!res.ok || !res.body) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.error || `HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let sources = [];
    let fullText = "";
    let msgObj = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const raw = line.slice(6).trim();
        if (!raw) continue;
        let ev;
        try {
          ev = JSON.parse(raw);
        } catch {
          continue;
        }

        if (ev.type === "sources") {
          sources = ev.sources || [];
        } else if (ev.type === "token") {
          if (!msgObj) {
            thinkingEl.remove();
            msgObj = createStreamingAIMessage();
          }
          fullText += ev.token;
          msgObj.bodyEl.innerHTML = marked.parse(fullText);
          scrollChat();
        } else if (ev.type === "done") {
          const finalAnswer = ev.answer || fullText;
          const finalSources = Array.isArray(ev.sources) ? ev.sources : sources;
          if (!msgObj) {
            thinkingEl.remove();
            addAIMessage(finalAnswer, finalSources);
          } else {
            finalizeStreamingAIMessage(msgObj, finalAnswer, finalSources);
          }
        } else if (ev.type === "error") {
          throw new Error(ev.error || "Streaming error");
        }
      }
    }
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

async function clearChat() {
  if (!confirm("Clear the conversation?")) return;
  document.getElementById("messages").innerHTML = "";
  messageCount = 0;
  chatHistory = [];
  fetch(`${API}/clear`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: SESSION_ID }),
  }).catch(() => {});
  addSysMsg("Chat cleared. The repo is still indexed — keep asking questions!");
}

function exportChat() {
  if (!chatHistory.length) return alert("No messages to export yet.");
  const lines = [`# RepoMind Analysis — ${currentRepoLabel || "Repository"}\n`];
  for (const item of chatHistory) {
    if (item.role === "user") {
      lines.push(`## You\n${item.text}\n`);
    } else {
      lines.push(`## RepoMind\n${item.text}\n`);
      if (item.sources && item.sources.length) {
        const refs = item.sources.map((s) =>
          typeof s === "string" ? `\`${s}\`` : `\`${s.path}:L${s.start_line}-L${s.end_line}\``
        );
        lines.push(`**Sources:** ${refs.join(", ")}\n`);
      }
      lines.push("---\n");
    }
  }
  const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `repomind-${(currentRepoLabel || "chat").replace(/[^a-z0-9_-]/gi, "_")}.md`;
  a.click();
  URL.revokeObjectURL(a.href);
}

// ── Message builders ──────────────────────────────────────────────────────
function addUserMessage(text, skipSave = false) {
  chatHistory.push({ role: "user", text });
  if (!skipSave) saveChatHistoryToStorage();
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

function createStreamingAIMessage() {
  const msgs = document.getElementById("messages");
  const el = document.createElement("div");
  el.className = "message";
  el.innerHTML = `
    <div class="msg-header">
      <div class="msg-avatar ai">AI</div>
      <span class="msg-role">RepoMind</span>
    </div>
    <div class="msg-body markdown-body"></div>
  `;
  msgs.appendChild(el);
  return { rootEl: el, bodyEl: el.querySelector(".msg-body") };
}

function finalizeStreamingAIMessage(msgObj, text, sources) {
  chatHistory.push({ role: "assistant", text, sources });
  saveChatHistoryToStorage();
  msgObj.bodyEl.innerHTML = marked.parse(text);
  const sourcesHtml = buildSourcesHtml(sources);
  if (sourcesHtml) {
    msgObj.rootEl.insertAdjacentHTML("beforeend", sourcesHtml);
  }
  if (window.mermaid) {
    renderMermaidBlocks(msgObj.rootEl);
  }
  scrollChat();
}

function buildSourcesHtml(sources) {
  if (!sources || !sources.length) return "";
  const chips = sources
    .map((s) => {
      const path = typeof s === "string" ? s : s.path;
      const start = typeof s === "string" ? 1 : s.start_line || 1;
      const end = typeof s === "string" ? 1 : s.end_line || start;
      const label =
        typeof s === "string"
          ? s
          : s.start_line && s.end_line
            ? `${path}:L${start}-L${end}`
            : path;
      return `<button class="source-chip" onclick="openSourceViewer('${escHtml(path)}', ${start}, ${end})" title="Click to inspect code">${escHtml(label)}</button>`;
    })
    .join("");
  return `<div class="sources-row"><span class="sources-label">Referenced files:</span>${chips}</div>`;
}

function addAIMessage(text, sources, skipSave = false) {
  chatHistory.push({ role: "assistant", text, sources });
  if (!skipSave) saveChatHistoryToStorage();
  const msgs = document.getElementById("messages");
  const el = document.createElement("div");
  el.className = "message";

  const rendered = marked.parse(text);
  const sourcesHtml = buildSourcesHtml(sources);

  el.innerHTML = `
    <div class="msg-header">
      <div class="msg-avatar ai">AI</div>
      <span class="msg-role">RepoMind</span>
    </div>
    <div class="msg-body markdown-body">${rendered}</div>
    ${sourcesHtml}
  `;

  msgs.appendChild(el);

  // Render any Mermaid architecture diagrams with graceful fallback on syntax errors
  if (window.mermaid) {
    renderMermaidBlocks(el);
  }

  scrollChat();
}

function sanitizeMermaid(code) {
  // Quote unquoted [...] labels that contain parentheses, slashes, colons, or dots
  return code
    .replace(/\r\n/g, "\n")
    .replace(/([A-Za-z0-9_]+)\[([^\]"\n]+)\]/g, (_, id, label) => {
      const clean = label.replace(/"/g, "'").trim();
      return `${id}["${clean}"]`;
    })
    .trim();
}

async function renderMermaidBlocks(container) {
  const blocks = container.querySelectorAll(".mermaid-block");
  for (const block of blocks) {
    const node = block.querySelector(".mermaid");
    if (!node) continue;
    const code = block.getAttribute("data-mermaid") || node.textContent || "";
    try {
      await mermaid.parse(code);
      await mermaid.run({ nodes: [node] });
    } catch {
      // Fallback: show clean code block instead of Mermaid's bomb error SVG
      block.outerHTML = `<div class="code-block">
        <div class="code-header">
          <span class="code-lang">mermaid (diagram preview unavailable)</span>
          <button class="copy-btn" onclick="copyCode(this)" title="Copy code">Copy</button>
        </div>
        <pre><code class="hljs language-plaintext">${escHtml(code)}</code></pre>
      </div>`;
    }
  }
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

// ── Loading overlay (Real backend progress polling) ───────────────────────
function showOverlay() {
  const overlay = document.createElement("div");
  overlay.id = "loadOverlay";
  overlay.className = "load-overlay";
  overlay.innerHTML = `
    <div class="load-card">
      <div class="load-icon">⬡</div>
      <h3>Indexing Repository</h3>
      <p id="overlayMsg">Connecting to backend…</p>
      <div class="progress-bar-bg"><div class="progress-bar" id="overlayProgressBar"></div></div>
      <p class="overlay-hint" id="overlayDetail">Render free tier may take ~30s on cold start</p>
    </div>
  `;
  document.body.appendChild(overlay);

  window._overlayInterval = setInterval(async () => {
    try {
      const res = await fetch(`${API}/progress?session_id=${encodeURIComponent(SESSION_ID)}`);
      if (!res.ok) return;
      const p = await res.json();
      const msgEl = document.getElementById("overlayMsg");
      const barEl = document.getElementById("overlayProgressBar");
      const detEl = document.getElementById("overlayDetail");
      if (msgEl && p.stage) msgEl.textContent = p.stage;
      if (barEl && typeof p.pct === "number") barEl.style.width = `${Math.max(5, Math.min(100, p.pct))}%`;
      if (detEl && p.detail) detEl.textContent = p.detail;
    } catch {
      // ignore transient poll errors during cold start
    }
  }, 900);
}

function hideOverlay() {
  clearInterval(window._overlayInterval);
  const el = document.getElementById("loadOverlay");
  if (el) el.remove();
}

// ── Clickable Source Code Viewer Drawer ───────────────────────────────────
async function openSourceViewer(path, startLine = 1, endLine = 1) {
  if (!currentOwner || !currentRepo) return;
  const drawer = document.getElementById("codeDrawer");
  const overlay = document.getElementById("codeDrawerOverlay");
  const body = document.getElementById("codeDrawerBody");

  document.getElementById("drawerFilePath").textContent = path;
  document.getElementById("drawerLineBadge").textContent = `L${startLine}-L${endLine}`;
  body.innerHTML = `<div class="drawer-loading">Loading ${escHtml(path)}…</div>`;
  drawer.classList.remove("hidden");
  overlay.classList.remove("hidden");

  try {
    const rawUrl = `https://raw.githubusercontent.com/${currentOwner}/${currentRepo}/${currentBranch}/${path}`;
    const res = await fetch(rawUrl);
    if (!res.ok) throw new Error(`Could not fetch file (HTTP ${res.status})`);
    const text = await res.text();
    const lines = text.split("\n");

    body.innerHTML = lines
      .map((line, i) => {
        const ln = i + 1;
        const hl = ln >= startLine && ln <= endLine ? " highlight-line" : "";
        return `<div class="code-line${hl}" id="drawer-line-${ln}"><span class="line-num">${ln}</span><span class="line-code">${escHtml(line)}</span></div>`;
      })
      .join("");

    const target = document.getElementById(`drawer-line-${startLine}`);
    if (target) target.scrollIntoView({ block: "center", behavior: "smooth" });
  } catch (err) {
    body.innerHTML = `<div class="drawer-loading">Error: ${escHtml(err.message)}</div>`;
  }
}

function closeCodeDrawer() {
  document.getElementById("codeDrawer").classList.add("hidden");
  document.getElementById("codeDrawerOverlay").classList.add("hidden");
}

// ── Persistent Chat & Repo History (localStorage) ─────────────────────────
const STORAGE_KEY = "repomind_saved_chats";

function _getSavedChats() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
  } catch {
    return {};
  }
}

function saveRepoToStorage(data) {
  const chats = _getSavedChats();
  const key = `${data.owner}/${data.repo}@${data.branch || "main"}`;
  chats[key] = {
    key,
    url: currentRepoUrl,
    owner: data.owner,
    repo: data.repo,
    branch: data.branch || "main",
    summary: data.summary,
    files_indexed: data.files_indexed,
    messages: chatHistory,
    updatedAt: Date.now(),
  };
  // Keep at most 8 recent repos
  const sorted = Object.values(chats).sort((a, b) => b.updatedAt - a.updatedAt).slice(0, 8);
  const trimmed = {};
  for (const item of sorted) trimmed[item.key] = item;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed));
  renderRecentRepos();
}

function saveChatHistoryToStorage() {
  if (!currentOwner || !currentRepo) return;
  const chats = _getSavedChats();
  const key = `${currentOwner}/${currentRepo}@${currentBranch}`;
  if (!chats[key]) return;
  chats[key].messages = chatHistory;
  chats[key].updatedAt = Date.now();
  localStorage.setItem(STORAGE_KEY, JSON.stringify(chats));
}

function renderRecentRepos() {
  const chats = Object.values(_getSavedChats()).sort((a, b) => b.updatedAt - a.updatedAt);
  const section = document.getElementById("recentSection");
  const list = document.getElementById("recentList");
  if (!chats.length) {
    section.classList.add("hidden");
    return;
  }
  section.classList.remove("hidden");
  list.innerHTML = "";
  for (const item of chats) {
    const btn = document.createElement("button");
    btn.className = "sq-item";
    btn.textContent = `${item.owner}/${item.repo} (${item.branch})`;
    btn.title = "Restore saved conversation & re-index";
    btn.onclick = () => restoreSavedRepo(item);
    list.appendChild(btn);
  }
}

function restoreSavedRepo(item) {
  document.getElementById("repoUrl").value = item.url || `https://github.com/${item.owner}/${item.repo}`;
  document.getElementById("repoBranch").value = item.branch || "";
  document.getElementById("messages").innerHTML = "";
  chatHistory = [];

  currentOwner = item.owner;
  currentRepo = item.repo;
  currentBranch = item.branch || "main";
  currentRepoUrl = item.url || "";
  currentRepoLabel = `${item.owner}/${item.repo} (${currentBranch})`;

  document.getElementById("emptyState").classList.add("hidden");
  document.getElementById("clearBtn").classList.remove("hidden");
  document.getElementById("exportBtn").classList.remove("hidden");
  document.getElementById("chatHeaderTitle").textContent = `${currentRepoLabel} (saved history)`;

  for (const m of item.messages || []) {
    if (m.role === "user") addUserMessage(m.text, true);
    else addAIMessage(m.text, m.sources || [], true);
  }
  addSysMsg("Restored saved chat. Click 'Analyze Repository' to ask new questions.");
  closeSidebarOnMobile();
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

  // Initialize Mermaid theme
  if (window.mermaid) {
    mermaid.initialize({
      startOnLoad: false,
      theme: saved === "light" ? "default" : "dark",
    });
  }

  // Auto-resize textarea
  const ta = document.getElementById("questionInput");
  ta.addEventListener("input", () => autoResize(ta));

  // Render saved recent repositories
  renderRecentRepos();
});
