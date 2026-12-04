/* Akshara Kannada NLP Studio — Frontend Controller */
(function () {
  "use strict";

  const VIEW_META = {
    studio: { title: "Studio Home", badge: "End-to-End Pipeline" },
    corpus: { title: "1. Corpus Explorer", badge: "201.3M v1 Tokens" },
    clean: { title: "2. Clean & Segment", badge: "Normalization + Splits" },
    tokenize: { title: "3. Tokenizer", badge: "SentencePiece + Aksharas" },
    embeddings: { title: "4. Embeddings", badge: "FastText & Word2Vec 300d" },
    lm: { title: "5. Language Model", badge: "Subword N-Gram / Neural" },
    classify: { title: "6. Classifier", badge: "Topic & Sentiment" },
    ner: { title: "7. NER", badge: "PER · LOC · ORG" },
  };

  const state = {
    view: "studio",
    theme: "light",
    plots: [],
    plotFilter: "all",
    lightboxIndex: -1,
    lastResult: null,
    history: [],
    cmdIndex: 0,
  };

  const $ = (id) => document.getElementById(id);

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showToast(msg) {
    const stack = $("toast-stack");
    const el = document.createElement("div");
    el.className = "toast";
    el.innerHTML = `<span style="color:var(--accent);">●</span><span>${esc(msg)}</span>`;
    stack.appendChild(el);
    setTimeout(() => el.remove(), 2600);
  }

  /* ---------- Theme (Light / Dark Night Mode) ---------- */
  function applyTheme(theme, notify = false) {
    state.theme = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", state.theme);
    try {
      localStorage.setItem("akshara_theme", state.theme);
    } catch (_) {}

    const lBtn = $("theme-light-btn");
    const dBtn = $("theme-dark-btn");
    if (lBtn) lBtn.classList.toggle("active", state.theme === "light");
    if (dBtn) dBtn.classList.toggle("active", state.theme === "dark");

    const topIcon = $("top-theme-icon");
    if (topIcon) {
      topIcon.innerHTML =
        state.theme === "dark"
          ? '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>'
          : '<path d="M21 12.79A9 9 0 1 1 11.21 3a7 7 0 0 0 9.79 9.79z"/>';
    }
    if (notify) {
      showToast(`Switched to ${state.theme === "dark" ? "Night" : "Light"} mode`);
    }
  }

  function initTheme() {
    let saved = null;
    try {
      saved = localStorage.getItem("akshara_theme");
    } catch (_) {}
    if (!saved && window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
      saved = "dark";
    }
    applyTheme(saved || "light", false);
  }

  /* ---------- Greeting ---------- */
  function updateGreeting() {
    const h = new Date().getHours();
    const greet = h < 12 ? "Good morning" : h < 17 ? "Good afternoon" : "Good evening";
    const el = $("studio-greeting");
    if (el) el.textContent = `${greet} — Akshara Kannada NLP`;
  }

  /* ---------- Sidebar & Routing ---------- */
  function setView(viewId) {
    if (!VIEW_META[viewId]) return;
    state.view = viewId;
    document.querySelectorAll(".nav-item[data-view]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewId);
    });
    document.querySelectorAll(".view-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `view-${viewId}`);
    });
    $("topbar-title").textContent = VIEW_META[viewId].title;
    $("topbar-badge").textContent = VIEW_META[viewId].badge;
    $("app-shell").classList.remove("mobile-nav-open");
  }

  function toggleSidebarCollapse() {
    const shell = $("app-shell");
    shell.classList.toggle("sidebar-collapsed");
    try {
      localStorage.setItem("akshara_sidebar_collapsed", shell.classList.contains("sidebar-collapsed") ? "1" : "0");
    } catch (_) {}
  }

  /* ---------- History (localStorage) ---------- */
  function loadHistory() {
    try {
      const raw = localStorage.getItem("akshara_history");
      state.history = raw ? JSON.parse(raw) : [];
    } catch (_) {
      state.history = [];
    }
    renderHistory();
  }

  function pushHistory(view, label, input) {
    if (!input) return;
    const item = {
      id: Date.now(),
      view,
      label,
      input: String(input).slice(0, 140),
      time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    };
    state.history = [item, ...state.history.filter((x) => !(x.view === view && x.input === item.input))].slice(0, 12);
    try {
      localStorage.setItem("akshara_history", JSON.stringify(state.history));
    } catch (_) {}
    renderHistory();
  }

  function renderHistory() {
    const box = $("history-list");
    if (!box) return;
    if (!state.history.length) {
      box.innerHTML = '<div style="padding:8px 10px;font-size:0.76rem;color:var(--text-muted);">No runs yet. Try a preset!</div>';
      return;
    }
    box.innerHTML = state.history
      .map(
        (h, idx) => `
        <button class="history-item" data-hidx="${idx}" title="${esc(h.input)}">
          <div class="history-text">${esc(h.input)}</div>
          <div class="history-meta"><span>${esc(h.label)}</span><span>${esc(h.time)}</span></div>
        </button>`
      )
      .join("");
    box.querySelectorAll(".history-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const item = state.history[Number(btn.dataset.hidx)];
        if (!item) return;
        setView(item.view);
        const inputMap = {
          studio: "studio-in",
          corpus: "corp-word",
          clean: "clean-in",
          tokenize: "tok-in",
          embeddings: "emb-word",
          lm: "lm-in",
          classify: "clf-in",
          ner: "ner-in",
        };
        const el = $(inputMap[item.view]);
        if (el) el.value = item.input;
        runActiveView();
      });
    });
  }

  /* ---------- API Wrapper with Latency ---------- */
  async function apiCall(url, method = "GET", body = null) {
    const t0 = performance.now();
    const opts = { method, headers: { "Content-Type": "application/json" } };
    if (body !== null) opts.body = JSON.stringify(body);
    const res = await fetch(url, opts);
    const data = await res.json();
    const ms = Math.round(performance.now() - t0);
    $("latency-pill").textContent = `${ms} ms`;
    state.lastResult = { endpoint: url, latency_ms: ms, data };
    return data;
  }

  /* ---------- Corpus & Plots ---------- */
  function categorizePlot(file) {
    if (file.startsWith("clf_")) return "clf";
    if (file.startsWith("emb_") || file.startsWith("lm_")) return "models";
    return "corpus";
  }

  function renderPlots() {
    const grid = $("plot-grid");
    if (!grid) return;
    const filtered = state.plots.filter((p) => state.plotFilter === "all" || categorizePlot(p.file) === state.plotFilter);
    grid.innerHTML = filtered
      .map((p) => {
        const fullIdx = state.plots.findIndex((x) => x.file === p.file);
        return `
          <div class="plot-card" data-pidx="${fullIdx}">
            <img class="plot-thumb" src="/plots/${encodeURIComponent(p.file)}" alt="${esc(p.title)}" loading="lazy" />
            <div class="plot-cap">
              <div>${esc(p.title)}</div>
              <span>Expand ↗</span>
            </div>
          </div>`;
      })
      .join("");
    grid.querySelectorAll(".plot-card").forEach((card) => {
      card.addEventListener("click", () => openLightbox(Number(card.dataset.pidx)));
    });
  }

  function openLightbox(idx) {
    if (idx < 0 || idx >= state.plots.length) return;
    state.lightboxIndex = idx;
    const p = state.plots[idx];
    const src = `/plots/${encodeURIComponent(p.file)}`;
    $("lightbox-title").textContent = `${p.title} (${idx + 1}/${state.plots.length})`;
    $("lightbox-img").src = src;
    $("lightbox-dl").href = src;
    $("lightbox-dl").setAttribute("download", p.file);
    $("lightbox-modal").classList.add("open");
  }

  async function initCorpus() {
    try {
      const d = await apiCall("/api/corpus");
      $("sys-device").textContent = d.device || "Local Ready";
      $("kpi-v0").textContent = d.v0_tokens_fmt || "217.8M";
      $("kpi-v1").textContent = d.v1_tokens_fmt || "201.3M";
      $("kpi-v1-sub").textContent = `${d.kannada_share_pct ?? 99.17}% Kannada share`;
      $("kpi-types").textContent = d.types_fmt || "5.3M";
      $("kpi-types-sub").textContent = `${d.hapax_pct ?? 62.62}% hapax legomena`;
      $("kpi-zipf").textContent = d.zipf_slope ?? "-0.9085";
      $("kpi-heaps").textContent = d.heaps_beta ?? "0.6439";
      $("cov-stat").textContent = d.cov_90 ? Number(d.cov_90).toLocaleString() : "139,241";
      $("ak-stat").textContent = d.ak_90 ? Number(d.ak_90).toLocaleString() : "273";
      $("oov-stat").textContent = `${d.oov_50k ?? 16.67}%`;

      if (Array.isArray(d.clf_models) && d.clf_models.length) {
        const opts = d.clf_models.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("");
        $("clf-model").innerHTML = opts;
        $("studio-clf-model").innerHTML = opts;
      }

      state.plots = d.plots || [];
      renderPlots();
      refreshCommandList();
    } catch (err) {
      $("sys-device").textContent = "API Error";
      showToast("Could not load corpus stats");
    }
  }

  /* ---------- Handlers ---------- */
  async function runStudioPipeline() {
    const text = $("studio-in").value.trim();
    const model = $("studio-clf-model").value || "best";
    const box = $("studio-out");
    if (!text) return showToast("Enter Kannada text first");
    box.style.display = "block";
    box.innerHTML = '<div class="card"><span style="color:var(--text-muted)">Running full Akshara pipeline…</span></div>';
    pushHistory("studio", "Pipeline", text);

    const d = await apiCall("/api/pipeline", "POST", { text, model });
    const clfBars = (d.classify || [])
      .map(
        (x) => `
      <div class="bar-row">
        <div class="bar-label">${esc(x.label)}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${(x.prob * 100).toFixed(1)}%"></div></div>
        <div class="bar-score">${(x.prob * 100).toFixed(1)}%</div>
      </div>`
      )
      .join("");
    const nerHtml = (d.ner || [])
      .map((t) =>
        t.entity === "O"
          ? `<span class="ner-tok">${esc(t.token)}</span>`
          : `<span class="ner-tok ner-${esc(t.entity)}">${esc(t.token)}<span class="ner-tag">${esc(t.tag)}</span></span>`
      )
      .join("");
    const pieces = (d.tokenize?.pieces || [])
      .map((p) => `<span class="sw-chip ${p.startsWith("▁") ? "head" : ""}">${esc(p)}</span>`)
      .join("");
    const sents = (d.sentences || []).map((s, i) => `<div><strong>${i + 1}.</strong> ${esc(s)}</div>`).join("");

    box.innerHTML = `
      <div class="stat-row">
        <span class="stat-pill">Backend time: <strong>${d.latency_ms} ms</strong></span>
        <span class="stat-pill">Sentences: <strong>${(d.sentences || []).length}</strong></span>
        <span class="stat-pill">Kannada words: <strong>${d.word_count}</strong></span>
        <span class="stat-pill">SPM fertility: <strong>${d.tokenize?.fertility ?? 0}</strong></span>
      </div>
      <div class="grid-2" style="margin-bottom:14px;">
        <div class="card">
          <div class="card-title">Classifier (${esc(model)})</div>
          <div class="bar-list">${clfBars || '<span style="color:var(--text-muted)">model not trained yet</span>'}</div>
        </div>
        <div class="card">
          <div class="card-title">Named Entities (IndicBERTv2)</div>
          <div class="ner-flow">${nerHtml || '<span style="color:var(--text-muted)">No tokens</span>'}</div>
        </div>
      </div>
      <div class="grid-2">
        <div class="card">
          <div class="card-title">Subword Pieces (chosen 16k)</div>
          <div class="subword-wrap">${pieces}</div>
        </div>
        <div class="card">
          <div class="card-title">Cleaned &amp; Segmented Sentences</div>
          <div class="kn-text" style="font-size:0.9rem;">${sents}</div>
        </div>
      </div>
    `;
  }

  async function runLookup() {
    const word = $("corp-word").value.trim();
    pushHistory("corpus", "Lookup", word);
    const d = await apiCall("/api/corpus/lookup", "POST", { word });
    const ak = (d.aksharas || []).map((a) => `<span class="ak-unit">${esc(a)}</span>`).join("");
    $("corp-lookup-out").innerHTML = `
      <div class="kn-text" style="font-weight:600;margin-bottom:8px;">${esc(d.message)}</div>
      <div>${ak ? `<span style="color:var(--text-muted);font-size:0.78rem;margin-right:6px;">Aksharas:</span>${ak}` : ""}</div>
    `;
  }

  async function runClean() {
    const text = $("clean-in").value;
    pushHistory("clean", "Clean", text);
    const d = await apiCall("/api/clean-segment", "POST", { text });
    const clsPills = Object.entries(d.token_classes || {})
      .map(([k, v]) => `<span class="stat-pill">${esc(k)}: <strong>${v}</strong></span>`)
      .join("");
    const sents = (d.sentences || []).map((s, i) => `<div><strong>${i + 1}.</strong> ${esc(s)}</div>`).join("");
    $("clean-out").innerHTML = `
      <div class="stat-row">${clsPills}</div>
      <div style="margin-bottom:10px;">
        <div class="field-label">Normalized Text</div>
        <div class="output-box kn-text">${esc(d.cleaned)}</div>
      </div>
      <div>
        <div class="field-label">Segmented Sentences (${(d.sentences || []).length})</div>
        <div class="output-box kn-text">${sents || "—"}</div>
      </div>
    `;
  }

  async function runTokenize() {
    const text = $("tok-in").value;
    const model = $("tok-model").value;
    pushHistory("tokenize", "Tokenizer", text);
    const d = await apiCall("/api/tokenize", "POST", { text, model });
    if (d.error) {
      $("tok-out").innerHTML = `<div class="output-box">${esc(d.error)}</div>`;
      return;
    }
    const chips = (d.pieces || [])
      .map((p) => `<span class="sw-chip ${p.startsWith("▁") ? "head" : ""}">${esc(p)}</span>`)
      .join("");
    const aks = (d.aksharas || [])
      .map((w) => `<span class="ak-group">${w.map((a) => `<span class="ak-unit">${esc(a)}</span>`).join("")}</span>`)
      .join("");
    $("tok-out").innerHTML = `
      <div class="stat-row">
        <span class="stat-pill">Model: <strong>${esc(d.model)}</strong></span>
        <span class="stat-pill">Subwords: <strong>${d.piece_count}</strong></span>
        <span class="stat-pill">Kannada words: <strong>${d.word_count}</strong></span>
        <span class="stat-pill">Fertility: <strong>${d.fertility}</strong></span>
      </div>
      <div class="field-label">SentencePiece Tokens</div>
      <div class="subword-wrap" style="margin-bottom:14px;">${chips}</div>
      <div class="field-label">Akshara Syllables (first 12 words)</div>
      <div>${aks || '<span style="color:var(--text-muted)">No Kannada words detected</span>'}</div>
    `;
  }

  async function runTokenizeCompare() {
    const text = $("tok-in").value;
    const d = await apiCall("/api/tokenize/compare", "POST", { text });
    if (d.error) return showToast(d.error);
    const rows = (d.models || [])
      .map(
        (r) => `
        <tr>
          <td class="mono" style="font-weight:600;">${esc(r.model)}</td>
          <td class="mono">${r.piece_count}</td>
          <td class="mono">${r.fertility}</td>
          <td><div class="subword-wrap">${r.pieces.map((p) => `<span class="sw-chip ${p.startsWith("▁") ? "head" : ""}">${esc(p)}</span>`).join("")}</div></td>
        </tr>`
      )
      .join("");
    $("tok-out").innerHTML = `
      <table class="data-table">
        <thead><tr><th>Model</th><th>Pieces</th><th>Fertility</th><th>Segmentation</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  async function runEmbNeighbours() {
    const word = $("emb-word").value.trim();
    const model = $("emb-model").value;
    pushHistory("embeddings", "Neighbours", word);
    const d = await apiCall("/api/embeddings/neighbours", "POST", { word, model, k: 8 });
    if (d.error) {
      $("emb-nbr-out").innerHTML = `<div class="output-box">${esc(d.error)}</div>`;
      return;
    }
    const items = d.neighbours || [];
    if (!items.length) {
      $("emb-nbr-out").innerHTML = `<div class="output-box">No neighbours found for "${esc(word)}" (OOV or empty).</div>`;
      return;
    }
    $("emb-nbr-out").innerHTML = `<div class="bar-list">${items
      .map(
        (x) => `
      <div class="bar-row">
        <div class="bar-label kn-text">${esc(x.word)}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.max(4, Math.min(100, x.score * 100)).toFixed(1)}%"></div></div>
        <div class="bar-score">${Number(x.score).toFixed(4)}</div>
      </div>`
      )
      .join("")}</div>`;
  }

  async function runEmbAnalogy() {
    const a = $("ana-a").value.trim();
    const b = $("ana-b").value.trim();
    const c = $("ana-c").value.trim();
    const model = $("emb-model").value;
    const d = await apiCall("/api/embeddings/analogy", "POST", { a, b, c, model, k: 5 });
    if (d.error) {
      $("emb-ana-out").innerHTML = `<div class="output-box">${esc(d.error)}</div>`;
      return;
    }
    const items = d.results || [];
    $("emb-ana-out").innerHTML = items.length
      ? `<div class="bar-list">${items
          .map(
            (x) => `
          <div class="bar-row">
            <div class="bar-label kn-text">${esc(x.word)}</div>
            <div class="bar-track"><div class="bar-fill" style="width:${Math.max(4, Math.min(100, x.score * 100)).toFixed(1)}%"></div></div>
            <div class="bar-score">${Number(x.score).toFixed(4)}</div>
          </div>`
          )
          .join("")}</div>`
      : '<div class="output-box">Terms missing from vocabulary or model not trained yet.</div>';
  }

  async function runLM() {
    const prompt = $("lm-in").value;
    const mode = $("lm-mode").value;
    const model = $("lm-model").value;
    pushHistory("lm", "LM", prompt);
    const d = await apiCall("/api/lm", "POST", { prompt, mode, model });
    if (d.error) {
      $("lm-out").innerHTML = `<div class="output-box">${esc(d.error)}</div>`;
      return;
    }
    if (d.next_words) {
      const maxP = Math.max(...d.next_words.map((x) => x.prob), 0.01);
      $("lm-out").innerHTML = `<div class="bar-list">${d.next_words
        .map(
          (x) => `
        <div class="bar-row">
          <div class="bar-label kn-text mono">${esc(x.token)}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${((x.prob / maxP) * 100).toFixed(1)}%"></div></div>
          <div class="bar-score">${Number(x.prob).toFixed(4)}</div>
        </div>`
        )
        .join("")}</div>`;
      return;
    }
    $("lm-out").innerHTML = `<div class="output-box kn-text">${esc(d.text)}</div>`;
  }

  async function runClassify() {
    const text = $("clf-in").value;
    const model = $("clf-model").value;
    pushHistory("classify", "Classifier", text);
    const d = await apiCall("/api/classify", "POST", { text, model });
    if (d.error && !(d.predictions || []).length) {
      $("clf-out").innerHTML = `<div class="output-box">${esc(d.error)}</div>`;
      return;
    }
    const preds = d.predictions || [];
    $("clf-out").innerHTML = `
      <div class="stat-row">
        <span class="stat-pill">Top prediction: <strong style="color:var(--accent)">${esc(preds[0]?.label || "-")}</strong></span>
        <span class="stat-pill">Confidence: <strong>${preds[0] ? (preds[0].prob * 100).toFixed(1) + "%" : "-"}</strong></span>
      </div>
      <div class="bar-list">
        ${preds
          .map(
            (p) => `
          <div class="bar-row">
            <div class="bar-label">${esc(p.label)}</div>
            <div class="bar-track"><div class="bar-fill" style="width:${(p.prob * 100).toFixed(1)}%"></div></div>
            <div class="bar-score">${(p.prob * 100).toFixed(1)}%</div>
          </div>`
          )
          .join("")}
      </div>
    `;
  }

  async function runClassifyCompare() {
    const text = $("clf-in").value;
    const d = await apiCall("/api/classify/compare", "POST", { text });
    const rows = (d.models || [])
      .map(
        (m) => `
      <tr>
        <td class="mono" style="font-weight:600;">${esc(m.model)}</td>
        <td><span class="stat-pill"><strong>${esc(m.top)}</strong></span></td>
        <td class="mono">${(m.prob * 100).toFixed(1)}%</td>
        <td class="mono" style="font-size:0.76rem;color:var(--text-secondary);">
          ${m.predictions.map((p) => `${esc(p.label)}: ${(p.prob * 100).toFixed(1)}%`).join(" · ")}
        </td>
      </tr>`
      )
      .join("");
    $("clf-out").innerHTML = `
      <table class="data-table">
        <thead><tr><th>Model</th><th>Top Label</th><th>Conf.</th><th>Full Distribution</th></tr></thead>
        <tbody>${rows || '<tr><td colspan="4">No models available</td></tr>'}</tbody>
      </table>
    `;
  }

  async function runNer() {
    const text = $("ner-in").value;
    const model = $("ner-model").value;
    pushHistory("ner", "NER", text);
    const d = await apiCall("/api/ner", "POST", { text, model });
    if (d.error && !(d.tokens || []).length) {
      $("ner-out").innerHTML = `<div class="output-box">${esc(d.error)}</div>`;
      return;
    }
    const toks = d.tokens || [];
    const counts = { PER: 0, LOC: 0, ORG: 0 };
    toks.forEach((t) => {
      if (t.tag && t.tag.startsWith("B-")) counts[t.entity] = (counts[t.entity] || 0) + 1;
    });
    const flow = toks
      .map((t) =>
        t.entity === "O"
          ? `<span class="ner-tok">${esc(t.token)}</span>`
          : `<span class="ner-tok ner-${esc(t.entity)}">${esc(t.token)}<span class="ner-tag">${esc(t.tag)}</span></span>`
      )
      .join("");
    $("ner-out").innerHTML = `
      <div class="stat-row">
        <span class="stat-pill">PER spans: <strong>${counts.PER}</strong></span>
        <span class="stat-pill">LOC spans: <strong>${counts.LOC}</strong></span>
        <span class="stat-pill">ORG spans: <strong>${counts.ORG}</strong></span>
      </div>
      <div class="ner-flow" style="margin-bottom:14px;">${flow}</div>
      <table class="data-table">
        <thead><tr><th>#</th><th>Token</th><th>BIO Tag</th></tr></thead>
        <tbody>${toks.map((t, i) => `<tr><td class="mono">${i + 1}</td><td class="kn-text">${esc(t.token)}</td><td class="mono">${esc(t.tag)}</td></tr>`).join("")}</tbody>
      </table>
    `;
  }

  async function runNerCompare() {
    const text = $("ner-in").value;
    const d = await apiCall("/api/ner/compare", "POST", { text });
    const rows = (d.models || [])
      .map((m) => {
        const flow = m.tokens
          .map((t) =>
            t.entity === "O"
              ? `<span class="ner-tok">${esc(t.token)}</span>`
              : `<span class="ner-tok ner-${esc(t.entity)}">${esc(t.token)}<span class="ner-tag">${esc(t.tag)}</span></span>`
          )
          .join("");
        return `<tr><td class="mono" style="font-weight:700;vertical-align:top;padding-top:14px;">${esc(m.model)}</td><td><div class="ner-flow">${flow}</div></td></tr>`;
      })
      .join("");
    $("ner-compare-out").innerHTML = `
      <div class="card" style="margin-top:16px;">
        <div class="card-title">4-Model Side-by-Side Comparison</div>
        <table class="data-table">
          <thead><tr><th>Model</th><th>Predicted Entities</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    `;
  }

  function runActiveView() {
    const map = {
      studio: runStudioPipeline,
      corpus: runLookup,
      clean: runClean,
      tokenize: runTokenize,
      embeddings: runEmbNeighbours,
      lm: runLM,
      classify: runClassify,
      ner: runNer,
    };
    const fn = map[state.view];
    if (fn) fn();
  }

  /* ---------- Command Palette ---------- */
  function getCommands() {
    const items = Object.entries(VIEW_META).map(([k, v], i) => ({
      title: `Go to ${v.title}`,
      hint: `Shortcut ${i + 1}`,
      action: () => setView(k),
    }));
    items.push(
      {
        title: "Switch Theme (Light / Night)",
        hint: "Ctrl+D",
        action: () => applyTheme(state.theme === "dark" ? "light" : "dark", true),
      },
      {
        title: "Toggle Sidebar",
        hint: "Ctrl+B",
        action: toggleSidebarCollapse,
      },
      {
        title: "Run Active Workspace",
        hint: "Ctrl+Enter",
        action: runActiveView,
      },
      {
        title: "Show Keyboard Shortcuts",
        hint: "?",
        action: () => $("shortcuts-modal").classList.add("open"),
      }
    );
    state.plots.forEach((p, idx) => {
      items.push({
        title: `View Plot: ${p.title}`,
        hint: p.file,
        action: () => openLightbox(idx),
      });
    });
    return items;
  }

  function refreshCommandList(query = "") {
    const list = $("cmd-list");
    if (!list) return;
    const q = query.trim().toLowerCase();
    const matches = getCommands().filter((c) => !q || c.title.toLowerCase().includes(q) || c.hint.toLowerCase().includes(q));
    state.cmdIndex = 0;
    list.innerHTML = matches
      .slice(0, 12)
      .map(
        (m, idx) => `
      <button class="cmd-row ${idx === 0 ? "selected" : ""}" data-cidx="${idx}">
        <span>${esc(m.title)}</span>
        <small class="mono">${esc(m.hint)}</small>
      </button>`
      )
      .join("");
    list.querySelectorAll(".cmd-row").forEach((btn, idx) => {
      btn.addEventListener("click", () => {
        $("cmd-modal").classList.remove("open");
        matches[idx].action();
      });
    });
  }

  function openCmdPalette() {
    $("cmd-input").value = "";
    refreshCommandList("");
    $("cmd-modal").classList.add("open");
    setTimeout(() => $("cmd-input").focus(), 20);
  }

  /* ---------- Export Last Result ---------- */
  async function copyLastResult() {
    if (!state.lastResult) return showToast("Run a tool first to export output");
    const json = JSON.stringify(state.lastResult, null, 2);
    try {
      await navigator.clipboard.writeText(json);
      showToast("Copied JSON result to clipboard");
    } catch (_) {
      const blob = new Blob([json], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `akshara-${state.view}-result.json`;
      a.click();
      showToast("Downloaded JSON result");
    }
  }

  /* ---------- Event Wiring ---------- */
  function bindEvents() {
    document.querySelectorAll(".nav-item[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => setView(btn.dataset.view));
    });

    $("collapse-btn")?.addEventListener("click", toggleSidebarCollapse);
    $("mobile-menu-btn")?.addEventListener("click", () => $("app-shell").classList.add("mobile-nav-open"));
    $("sidebar-scrim")?.addEventListener("click", () => $("app-shell").classList.remove("mobile-nav-open"));

    $("new-run-btn")?.addEventListener("click", () => {
      setView("studio");
      $("studio-out").style.display = "none";
      $("studio-in").focus();
    });

    $("theme-light-btn")?.addEventListener("click", () => applyTheme("light", true));
    $("theme-dark-btn")?.addEventListener("click", () => applyTheme("dark", true));
    $("top-theme-btn")?.addEventListener("click", () => applyTheme(state.theme === "dark" ? "light" : "dark", true));

    $("clear-history-btn")?.addEventListener("click", () => {
      state.history = [];
      try {
        localStorage.removeItem("akshara_history");
      } catch (_) {}
      renderHistory();
      showToast("Cleared recent history");
    });

    $("cmd-trigger")?.addEventListener("click", openCmdPalette);
    $("cmd-input")?.addEventListener("input", (e) => refreshCommandList(e.target.value));
    $("shortcuts-btn")?.addEventListener("click", () => $("shortcuts-modal").classList.add("open"));
    $("export-btn")?.addEventListener("click", copyLastResult);

    // Preset chips anywhere
    document.querySelectorAll(".chip[data-fill]").forEach((chip) => {
      chip.addEventListener("click", () => {
        const target = $(chip.dataset.fill);
        if (!target) return;
        target.value = chip.dataset.val;
        if (chip.dataset.autorun) runActiveView();
      });
    });

    // Plot category filters
    document.querySelectorAll(".gallery-filters .chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        document.querySelectorAll(".gallery-filters .chip").forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        state.plotFilter = chip.dataset.pcat;
        renderPlots();
      });
    });

    // Lightbox & modal close
    $("lightbox-close")?.addEventListener("click", () => $("lightbox-modal").classList.remove("open"));
    $("lightbox-prev")?.addEventListener("click", () =>
      openLightbox((state.lightboxIndex - 1 + state.plots.length) % state.plots.length)
    );
    $("lightbox-next")?.addEventListener("click", () =>
      openLightbox((state.lightboxIndex + 1) % state.plots.length)
    );
    $("shortcuts-close")?.addEventListener("click", () => $("shortcuts-modal").classList.remove("open"));

    document.querySelectorAll(".modal-backdrop").forEach((m) => {
      m.addEventListener("click", (e) => {
        if (e.target === m) m.classList.remove("open");
      });
    });

    // Buttons
    $("studio-run-btn")?.addEventListener("click", runStudioPipeline);
    $("corp-lookup-btn")?.addEventListener("click", runLookup);
    $("clean-run-btn")?.addEventListener("click", runClean);
    $("tok-run-btn")?.addEventListener("click", runTokenize);
    $("tok-cmp-btn")?.addEventListener("click", runTokenizeCompare);
    $("emb-nbr-btn")?.addEventListener("click", runEmbNeighbours);
    $("emb-ana-btn")?.addEventListener("click", runEmbAnalogy);
    $("lm-run-btn")?.addEventListener("click", runLM);
    $("clf-run-btn")?.addEventListener("click", runClassify);
    $("clf-cmp-btn")?.addEventListener("click", runClassifyCompare);
    $("ner-run-btn")?.addEventListener("click", runNer);
    $("ner-cmp-btn")?.addEventListener("click", runNerCompare);

    // Keyboard Shortcuts
    document.addEventListener("keydown", (e) => {
      const mod = e.ctrlKey || e.metaKey;
      const inField = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName);

      if (mod && e.key.toLowerCase() === "k") {
        e.preventDefault();
        openCmdPalette();
        return;
      }
      if (mod && e.key.toLowerCase() === "b") {
        e.preventDefault();
        toggleSidebarCollapse();
        return;
      }
      if (mod && e.key.toLowerCase() === "d") {
        e.preventDefault();
        applyTheme(state.theme === "dark" ? "light" : "dark", true);
        return;
      }
      if (mod && e.key === "Enter") {
        e.preventDefault();
        runActiveView();
        return;
      }
      if (e.key === "Escape") {
        document.querySelectorAll(".modal-backdrop.open").forEach((m) => m.classList.remove("open"));
        return;
      }
      if (!inField && e.key === "?") {
        e.preventDefault();
        $("shortcuts-modal").classList.add("open");
        return;
      }
      if (!inField && !mod && /^[1-8]$/.test(e.key)) {
        const order = Object.keys(VIEW_META);
        const v = order[Number(e.key) - 1];
        if (v) setView(v);
      }
    });
  }

  /* ---------- Init ---------- */
  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    updateGreeting();
    try {
      if (localStorage.getItem("akshara_sidebar_collapsed") === "1") {
        $("app-shell").classList.add("sidebar-collapsed");
      }
    } catch (_) {}
    loadHistory();
    bindEvents();
    initCorpus();
  });
})();

