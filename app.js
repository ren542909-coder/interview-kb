(() => {
  const THEME_KEY = "interview-kb-theme";
  const AI_KEY_STORAGE = "interview-kb-gemini-key";
  const AI_MODEL_STORAGE = "interview-kb-gemini-model";
  const DEFAULT_MODEL = "gemini-2.5-flash";

  const state = {
    categories: ["传统算法", "LLM", "系统与工程", "基础"],
    notes: [],
    activeCategory: "全部",
    activeTag: "",
    query: "",
    activeNoteId: "",
    activeNoteTitle: "",
    activeNoteMarkdown: "",
    aiHistory: [],
    aiSending: false,
  };

  const els = {
    layout: document.getElementById("layout"),
    backBtn: document.getElementById("backBtn"),
    searchInput: document.getElementById("searchInput"),
    themeToggle: document.getElementById("themeToggle"),
    themeIcon: document.getElementById("themeIcon"),
    categoryTabs: document.getElementById("categoryTabs"),
    activeTagWrap: document.getElementById("activeTagWrap"),
    activeTagLabel: document.getElementById("activeTagLabel"),
    clearTagBtn: document.getElementById("clearTagBtn"),
    noteCount: document.getElementById("noteCount"),
    noteList: document.getElementById("noteList"),
    readerEmpty: document.getElementById("readerEmpty"),
    article: document.getElementById("article"),
    articleCategory: document.getElementById("articleCategory"),
    articleDate: document.getElementById("articleDate"),
    articleTitle: document.getElementById("articleTitle"),
    articleTags: document.getElementById("articleTags"),
    articleBody: document.getElementById("articleBody"),
    aiToggle: document.getElementById("aiToggle"),
    aiBackdrop: document.getElementById("aiBackdrop"),
    aiDrawer: document.getElementById("aiDrawer"),
    aiSettingsBtn: document.getElementById("aiSettingsBtn"),
    aiClearBtn: document.getElementById("aiClearBtn"),
    aiCloseBtn: document.getElementById("aiCloseBtn"),
    aiSettings: document.getElementById("aiSettings"),
    aiKeyInput: document.getElementById("aiKeyInput"),
    aiModelInput: document.getElementById("aiModelInput"),
    aiSaveKeyBtn: document.getElementById("aiSaveKeyBtn"),
    aiRemoveKeyBtn: document.getElementById("aiRemoveKeyBtn"),
    aiIncludeNote: document.getElementById("aiIncludeNote"),
    aiContextTitle: document.getElementById("aiContextTitle"),
    aiMessages: document.getElementById("aiMessages"),
    aiForm: document.getElementById("aiForm"),
    aiInput: document.getElementById("aiInput"),
    aiSendBtn: document.getElementById("aiSendBtn"),
  };

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    els.themeIcon.textContent = theme === "dark" ? "☀️" : "🌙";
    localStorage.setItem(THEME_KEY, theme);
  }

  function initTheme() {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === "light" || saved === "dark") {
      applyTheme(saved);
    } else {
      const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
      applyTheme(prefersDark ? "dark" : "light");
    }
    els.themeToggle.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme");
      applyTheme(current === "dark" ? "light" : "dark");
    });
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function fallbackMarkdown(md) {
    const codeBlocks = [];
    let html = md.replace(/```[^\n]*\n([\s\S]*?)```/g, (_, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(`<pre><code>${escapeHtml(code)}</code></pre>`);
      return `@@CODE_${idx}@@`;
    });
    html = escapeHtml(html)
      .replace(/^### (.*)$/gm, "<h3>$1</h3>")
      .replace(/^## (.*)$/gm, "<h2>$1</h2>")
      .replace(/^# (.*)$/gm, "<h1>$1</h1>")
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/^- (.*)$/gm, "<li>$1</li>")
      .replace(/\n{2,}/g, "</p><p>");
    html = `<p>${html}</p>`;
    codeBlocks.forEach((block, i) => {
      html = html.replace(`@@CODE_${i}@@`, block);
    });
    return html;
  }

  function renderMath(tex, displayMode) {
    if (window.katex && typeof window.katex.renderToString === "function") {
      try {
        return window.katex.renderToString(tex.trim(), {
          displayMode,
          throwOnError: false,
          strict: false,
        });
      } catch (_) {}
    }
    return displayMode
      ? `<pre><code>${escapeHtml(tex.trim())}</code></pre>`
      : `<code>${escapeHtml(tex.trim())}</code>`;
  }

  function renderMarkdown(md) {
    const body = md.replace(/^---\s*\n[\s\S]*?\n---\s*(?:\n|$)/, "");
    const protectedCode = [];
    const stashCode = (raw) => {
      const idx = protectedCode.length;
      protectedCode.push(raw);
      return `CODEPLACEHOLDER${idx}END`;
    };
    let text = body.replace(/```[\s\S]*?```/g, stashCode);
    text = text.replace(/`[^`\n]+`/g, stashCode);

    const mathTokens = [];
    const stashMath = (tex, displayMode) => {
      const idx = mathTokens.length;
      mathTokens.push({ tex, displayMode });
      return `MATHPLACEHOLDER${idx}END`;
    };
    text = text.replace(/\$\$([\s\S]+?)\$\$/g, (_, tex) => stashMath(tex, true));
    text = text.replace(/(^|[^\\])\$([^$\n]+?)\$/g, (_, prefix, tex) => `${prefix}${stashMath(tex, false)}`);

    text = text.replace(/CODEPLACEHOLDER(\d+)END/g, (_, idx) => protectedCode[Number(idx)]);

    let html =
      window.marked && typeof window.marked.parse === "function"
        ? window.marked.parse(text, { gfm: true, breaks: false })
        : fallbackMarkdown(text);

    html = html.replace(/MATHPLACEHOLDER(\d+)END/g, (_, idx) => {
      const item = mathTokens[Number(idx)];
      return renderMath(item.tex, item.displayMode);
    });
    return html;
  }

  function isMobile() {
    return window.matchMedia("(max-width: 820px)").matches;
  }

  function setMobileReading(reading) {
    els.layout.classList.toggle("mobile-reading", reading);
    els.backBtn.hidden = !(reading && isMobile());
  }

  function renderCategories() {
    const list = ["全部", ...state.categories];
    els.categoryTabs.innerHTML = "";
    list.forEach((cat) => {
      const btn = document.createElement("button");
      btn.className = "cat-tab" + (state.activeCategory === cat ? " active" : "");
      const count =
        cat === "全部"
          ? state.notes.length
          : state.notes.filter((n) => n.category === cat).length;
      btn.textContent = `${cat} (${count})`;
      btn.addEventListener("click", () => {
        state.activeCategory = cat;
        setMobileReading(false);
        renderCategories();
        renderNoteList();
      });
      els.categoryTabs.appendChild(btn);
    });
  }

  function getFilteredNotes() {
    const q = state.query.trim().toLowerCase();
    return state.notes.filter((note) => {
      if (state.activeCategory !== "全部" && note.category !== state.activeCategory) {
        return false;
      }
      if (state.activeTag && !(note.tags || []).includes(state.activeTag)) {
        return false;
      }
      if (!q) return true;
      const haystack = [
        note.title,
        note.category,
        note.date,
        ...(note.tags || []),
        ...(note.headings || []),
      ]
        .join(" ")
        .toLowerCase();
      return haystack.includes(q);
    });
  }

  function renderTagFilter() {
    if (state.activeTag) {
      els.activeTagLabel.textContent = `# ${state.activeTag}`;
      els.activeTagWrap.hidden = false;
    } else {
      els.activeTagWrap.hidden = true;
    }
  }

  function renderNoteList() {
    const filtered = getFilteredNotes();
    els.noteCount.textContent = `${filtered.length} 篇笔记`;
    els.noteList.innerHTML = "";

    if (filtered.length === 0) {
      const li = document.createElement("li");
      li.className = "reader-empty";
      li.textContent = "暂无匹配的笔记";
      els.noteList.appendChild(li);
      return;
    }

    filtered.forEach((note) => {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.className = "note-item" + (note.id === state.activeNoteId ? " active" : "");
      btn.innerHTML = `
        <div class="note-item-title">${escapeHtml(note.title)}</div>
        <div class="note-item-meta">
          <span>${escapeHtml(note.category)}</span>
          <span>·</span>
          <span>${escapeHtml(note.updated || note.date || "")}</span>
        </div>
      `;
      btn.addEventListener("click", () => openNote(note, true));
      li.appendChild(btn);
      els.noteList.appendChild(li);
    });
  }

  async function openNote(note, pushHash = false) {
    state.activeNoteId = note.id;
    renderNoteList();
    if (pushHash) {
      window.location.hash = `#note=${encodeURIComponent(note.id)}`;
    }
    setMobileReading(true);

    els.readerEmpty.hidden = true;
    els.article.hidden = false;
    els.articleCategory.textContent = note.category;
    els.articleDate.textContent = note.updated
      ? `${note.date}（更新于 ${note.updated}）`
      : note.date;
    els.articleTitle.textContent = note.title;

    els.articleTags.innerHTML = "";
    (note.tags || []).forEach((tag) => {
      const btn = document.createElement("button");
      btn.className = "tag-pill";
      btn.textContent = `#${tag}`;
      btn.addEventListener("click", () => {
        state.activeTag = tag;
        renderTagFilter();
        setMobileReading(false);
        renderNoteList();
      });
      els.articleTags.appendChild(btn);
    });

    els.articleBody.innerHTML = "<p style='color:var(--text-muted)'>加载中...</p>";
    try {
      const res = await fetch(note.path);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const md = await res.text();
      state.activeNoteTitle = note.title;
      state.activeNoteMarkdown = md;
      els.aiContextTitle.textContent = note.title;
      els.articleBody.innerHTML = renderMarkdown(md);
    } catch (err) {
      els.articleBody.innerHTML = `<p style="color:var(--text-muted)">读取笔记失败：${escapeHtml(
        String(err)
      )}</p>`;
    }
  }

  function syncFromHash() {
    const m = window.location.hash.match(/^#note=(.+)$/);
    if (m) {
      const id = decodeURIComponent(m[1]);
      const found = state.notes.find((n) => n.id === id);
      if (found) {
        openNote(found, false);
        return;
      }
    }
    if (!isMobile() && state.notes.length > 0 && !state.activeNoteId) {
      openNote(state.notes[0], false);
    } else if (isMobile()) {
      setMobileReading(false);
    }
  }

  function getAiConfig() {
    return {
      apiKey: (localStorage.getItem(AI_KEY_STORAGE) || "").trim(),
      model: (localStorage.getItem(AI_MODEL_STORAGE) || DEFAULT_MODEL).trim() || DEFAULT_MODEL,
    };
  }

  function openAiDrawer(open) {
    els.aiDrawer.hidden = !open;
    els.aiBackdrop.hidden = !open;
    if (open) {
      const { apiKey, model } = getAiConfig();
      els.aiKeyInput.value = apiKey;
      els.aiModelInput.value = model;
      els.aiSettings.hidden = Boolean(apiKey);
      renderAiMessages();
      if (apiKey) els.aiInput.focus();
    }
  }

  function renderAiMessages() {
    els.aiMessages.innerHTML = "";
    if (state.aiHistory.length === 0) {
      const empty = document.createElement("div");
      empty.className = "reader-empty";
      empty.style.paddingTop = "20px";
      empty.textContent = "可以针对当前笔记直接追问，或点击下方快捷问题。";
      els.aiMessages.appendChild(empty);
      return;
    }

    state.aiHistory.forEach((msg) => {
      const div = document.createElement("div");
      if (msg.role === "user") {
        div.className = "ai-msg user";
        div.textContent = msg.text;
      } else if (msg.role === "error") {
        div.className = "ai-msg error";
        div.textContent = msg.text;
      } else {
        div.className = "ai-msg model markdown-body";
        div.innerHTML = renderMarkdown(msg.text);
      }
      els.aiMessages.appendChild(div);
    });
    els.aiMessages.scrollTop = els.aiMessages.scrollHeight;
  }

  async function sendToGemini(userText) {
    const text = userText.trim();
    if (!text || state.aiSending) return;

    const { apiKey, model } = getAiConfig();
    if (!apiKey) {
      els.aiSettings.hidden = false;
      els.aiKeyInput.focus();
      state.aiHistory.push({
        role: "error",
        text: "请先在上方填入并保存你的 Gemini API Key（仅存于本机浏览器）。",
      });
      renderAiMessages();
      return;
    }

    state.aiHistory.push({ role: "user", text });
    els.aiInput.value = "";
    state.aiSending = true;
    els.aiSendBtn.disabled = true;
    els.aiSendBtn.textContent = "思考中...";
    renderAiMessages();

    const contents = state.aiHistory
      .filter((m) => m.role === "user" || m.role === "model")
      .map((m) => ({
        role: m.role,
        parts: [{ text: m.text }],
      }));

    let systemText =
      "你是一位简洁、直击要点的技术面试复习助手。请用中文回答，重点清晰，必要时给出简短直观的例子。";
    if (els.aiIncludeNote.checked && state.activeNoteMarkdown) {
      systemText += `\n\n以下是用户当前正在阅读的面试笔记《${state.activeNoteTitle}》：\n\n${state.activeNoteMarkdown}`;
    }

    const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(
      model
    )}:generateContent?key=${encodeURIComponent(apiKey)}`;

    try {
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          systemInstruction: { parts: [{ text: systemText }] },
          contents,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        const msg = data?.error?.message || `HTTP ${res.status}`;
        throw new Error(msg);
      }
      const reply = (data?.candidates?.[0]?.content?.parts || [])
        .map((p) => p.text || "")
        .join("")
        .trim();
      if (!reply) {
        throw new Error("Gemini 返回内容为空，请重试或更换模型。");
      }
      state.aiHistory.push({ role: "model", text: reply });
    } catch (err) {
      state.aiHistory.push({
        role: "error",
        text: `请求失败：${err.message || err}（请检查 API Key、模型名或网络是否可访问 Google API）`,
      });
    } finally {
      state.aiSending = false;
      els.aiSendBtn.disabled = false;
      els.aiSendBtn.textContent = "发送";
      renderAiMessages();
    }
  }

  function initAiDrawer() {
    els.aiToggle.addEventListener("click", () => {
      openAiDrawer(els.aiDrawer.hidden);
    });
    els.aiCloseBtn.addEventListener("click", () => openAiDrawer(false));
    els.aiBackdrop.addEventListener("click", () => openAiDrawer(false));
    els.aiSettingsBtn.addEventListener("click", () => {
      els.aiSettings.hidden = !els.aiSettings.hidden;
    });
    els.aiClearBtn.addEventListener("click", () => {
      state.aiHistory = [];
      renderAiMessages();
    });
    els.aiSaveKeyBtn.addEventListener("click", () => {
      const key = els.aiKeyInput.value.trim();
      const model = els.aiModelInput.value.trim() || DEFAULT_MODEL;
      if (key) {
        localStorage.setItem(AI_KEY_STORAGE, key);
      }
      localStorage.setItem(AI_MODEL_STORAGE, model);
      els.aiSettings.hidden = true;
      els.aiInput.focus();
    });
    els.aiRemoveKeyBtn.addEventListener("click", () => {
      localStorage.removeItem(AI_KEY_STORAGE);
      els.aiKeyInput.value = "";
    });
    els.aiForm.addEventListener("submit", (e) => {
      e.preventDefault();
      sendToGemini(els.aiInput.value);
    });
    els.aiInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        sendToGemini(els.aiInput.value);
      }
    });
    document.querySelectorAll(".ai-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        sendToGemini(chip.dataset.prompt || "");
      });
    });
  }

  async function init() {
    initTheme();
    initAiDrawer();

    els.searchInput.addEventListener("input", (e) => {
      state.query = e.target.value;
      renderNoteList();
    });

    els.clearTagBtn.addEventListener("click", () => {
      state.activeTag = "";
      renderTagFilter();
      renderNoteList();
    });

    els.backBtn.addEventListener("click", () => {
      setMobileReading(false);
      window.location.hash = "#/";
    });

    window.addEventListener("resize", () => {
      els.backBtn.hidden = !(els.layout.classList.contains("mobile-reading") && isMobile());
    });

    window.addEventListener("hashchange", syncFromHash);

    try {
      const res = await fetch("notes/manifest.json", { cache: "no-cache" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (Array.isArray(data.categories) && data.categories.length > 0) {
        state.categories = data.categories;
      }
      state.notes = Array.isArray(data.notes) ? data.notes : [];
      renderCategories();
      renderTagFilter();
      renderNoteList();
      syncFromHash();
    } catch (err) {
      els.readerEmpty.hidden = false;
      els.readerEmpty.innerHTML = `
        <p>无法加载 <code>notes/manifest.json</code>。</p>
        <p style="font-size:13px">本地预览请在此目录运行 <code>python3 -m http.server 8080</code> 后访问 <code>http://localhost:8080</code>，或推送到 GitHub Pages 浏览。</p>
      `;
    }
  }

  init();
})();
