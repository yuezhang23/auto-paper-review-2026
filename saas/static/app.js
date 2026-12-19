// app.html's logic: a ChatGPT-style chat column plus a collapsible "canvas" column that
// renders each feature's output as a templated report (one tab per open report), mirroring
// how a doc-canvas split works — chat narrates, the canvas holds the artifact.
requireAuth();

let activePaperId = localStorage.getItem("saas_active_paper") || "";
let chatSessionId = null;
let papersById = {};
let tabs = []; // {key, kind, title, status, data, pollHandle}
let activeTabKey = null;
let canvasCollapsed = true;
let pendingImage = null; // {dataUrl, name}

// ---------------------------------------------------------------- bootstrap

async function loadMe() {
  const me = await api("/api/auth/me");
  document.getElementById("vendorBadge").textContent =
    `${me.tier} · gen: ${me.preferred_vendor} · chat: ${me.preferred_chat_vendor}`;
}

async function loadModels() {
  try {
    const m = await api("/api/llm/models");
    document.getElementById("modelsBadge").textContent =
      `${m.text_models.length} text · ${m.vision_models.length} vision`;
    document.getElementById("modelsBadge").title =
      `text: ${m.text_models.join(", ")}\nvision: ${m.vision_models.join(", ")}`;
  } catch { /* gateway not configured — badge just stays empty */ }
}

async function loadTemplates() {
  const { templates } = await api("/api/review/templates");
  document.getElementById("reviewTemplate").innerHTML =
    templates.map(t => `<option value="${t}">${t}</option>`).join("");
}

async function loadPapers(selectId) {
  const papers = await api("/api/papers");
  papersById = Object.fromEntries(papers.map(p => [p.id, p]));
  const select = document.getElementById("paperSelect");
  select.innerHTML = `<option value="">(no paper selected)</option>` + papers.map(p =>
    `<option value="${p.id}">${(p.title || "(untitled)")} — ${p.id.slice(0, 8)} [${p.status}]</option>`
  ).join("");
  const want = selectId || activePaperId;
  if (want && papersById[want]) {
    select.value = want;
    activePaperId = want;
  } else {
    activePaperId = "";
  }
  localStorage.setItem("saas_active_paper", activePaperId);
}

document.getElementById("paperSelect").onchange = (e) => {
  activePaperId = e.target.value;
  localStorage.setItem("saas_active_paper", activePaperId);
};

document.getElementById("logoutBtn").onclick = () => { clearToken(); window.location.href = "index.html"; };

// ---------------------------------------------------------------- image attach (vision switch)

document.getElementById("attachImageBtn").onclick = () => document.getElementById("imageInput").click();
document.getElementById("imageInput").onchange = (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    pendingImage = { dataUrl: reader.result, name: file.name };
    renderImagePreview();
  };
  reader.readAsDataURL(file);
};

function renderImagePreview() {
  const row = document.getElementById("imagePreviewRow");
  if (!pendingImage) { row.style.display = "none"; row.innerHTML = ""; return; }
  row.style.display = "flex";
  row.innerHTML = `<img src="${pendingImage.dataUrl}" style="height:48px;border-radius:6px;" />
    <span class="muted">${escapeHtml(pendingImage.name)} — will switch to a vision model for this turn</span>
    <button class="icon-btn" id="removeImageBtn">×</button>`;
  document.getElementById("removeImageBtn").onclick = () => { pendingImage = null; renderImagePreview(); };
}

// ---------------------------------------------------------------- add-paper popover

const popover = document.getElementById("addPaperPopover");
document.getElementById("addPaperBtn").onclick = () => { popover.style.display = "block"; };
document.getElementById("cancelNewPaper").onclick = () => { popover.style.display = "none"; };
document.getElementById("submitNewPaper").onclick = async () => {
  const markdown = document.getElementById("newPaperMarkdown").value.trim();
  const title = document.getElementById("newPaperTitle").value.trim() || null;
  if (!markdown) { document.getElementById("addPaperMsg").textContent = "paste some markdown first"; return; }
  try {
    const paper = await api("/api/papers/markdown", { method: "POST", body: { markdown, title } });
    document.getElementById("newPaperMarkdown").value = "";
    document.getElementById("newPaperTitle").value = "";
    document.getElementById("addPaperMsg").textContent = "";
    popover.style.display = "none";
    await loadPapers(paper.id);
    appendSystemNote(`Added paper "${paper.title || paper.id.slice(0, 8)}".`);
  } catch (e) {
    document.getElementById("addPaperMsg").textContent = e.message;
  }
};

// ---------------------------------------------------------------- chat log

function append(role, html, { isHtml = false } = {}) {
  const log = document.getElementById("log");
  const div = document.createElement("div");
  div.className = `chat-msg ${role}`;
  if (isHtml) div.innerHTML = html; else div.textContent = html;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}

function appendSystemNote(text) { append("tool-chip", `▶ ${escapeHtml(text)}`, { isHtml: true }); }

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function toolChipHtml(name, input, resultSummary) {
  const inputStr = input && Object.keys(input).length ? ` ${escapeHtml(JSON.stringify(input))}` : "";
  return `🔧 <span class="tool-name">${escapeHtml(name)}</span>${inputStr}${resultSummary ? ` — ${escapeHtml(resultSummary)}` : ""}`;
}

// ---------------------------------------------------------------- tool-result parsing

function parseToolResult(raw) {
  if (raw == null) return null;
  if (typeof raw === "object" && !Array.isArray(raw)) return raw;
  let text = raw;
  if (Array.isArray(raw)) {
    text = raw.map(b => (b && typeof b === "object" && "text" in b) ? b.text : (typeof b === "string" ? b : JSON.stringify(b))).join("");
  }
  if (typeof text === "string") {
    try { return JSON.parse(text); } catch { return { _raw: text }; }
  }
  return { _raw: text };
}

// ---------------------------------------------------------------- send a chat message

async function sendMessage(rawMessage) {
  const message = rawMessage.trim();
  const image = pendingImage;
  if (!message && !image) return;
  const context = activePaperId && papersById[activePaperId]
    ? `(active paper: ${activePaperId} — "${papersById[activePaperId].title || "untitled"}")\n`
    : "";
  append("user", (image ? `📎 ${escapeHtml(image.name)}<br>` : "") + escapeHtml(message || "(describe this image)"), { isHtml: true });
  pendingImage = null;
  renderImagePreview();
  try {
    const result = await api("/api/chat/message", {
      method: "POST",
      body: {
        message: context + (message || "Describe this image."),
        session_id: chatSessionId, paper_id: activePaperId || null,
        images: image ? [image.dataUrl] : null,
      },
    });
    chatSessionId = result.session_id;
    if (result.vision_model) append("tool-chip", `👁 switched to vision model <span class="tool-name">${escapeHtml(result.vision_model)}</span> for this turn`, { isHtml: true });
    append("assistant", result.reply);
    for (const used of result.tools_used || []) {
      const data = parseToolResult(used.result);
      handleToolUsed(used.name, used.input || {}, data, used.is_error);
    }
  } catch (e) {
    append("assistant", `error: ${e.message}`);
  }
}

document.getElementById("send").onclick = () => {
  const input = document.getElementById("msg");
  const text = input.value;
  input.value = "";
  sendMessage(text);
};
document.getElementById("msg").addEventListener("keydown", e => {
  if (e.key === "Enter") document.getElementById("send").click();
});

// ---------------------------------------------------------------- dispatch a tool result into the canvas

function handleToolUsed(name, input, data, isError) {
  const paper = input.paper_id ? papersById[input.paper_id] : (activePaperId ? papersById[activePaperId] : null);
  const title = paper ? (paper.title || paper.id.slice(0, 8)) : (input.paper_id || "paper");

  if (isError || (data && data.error)) {
    const err = data && data.error ? data.error : "tool call failed";
    append("tool-chip", toolChipHtml(name, input, `error: ${err}`), { isHtml: true });
    if (data && data.checkout_url) {
      append("assistant", `This needs a premium subscription. <a href="billing.html">Upgrade on the billing page</a>.`, { isHtml: true });
    }
    return;
  }

  switch (name) {
    case "run_presubmission_check":
      append("tool-chip", toolChipHtml(name, input, "report ready"), { isHtml: true });
      openOrUpdateTab(`presubmission:${input.paper_id || activePaperId}`, "presubmission", title, { ...data, status: "done" });
      break;
    case "regenerate_review": {
      append("tool-chip", toolChipHtml(name, input, "queued"), { isHtml: true });
      const tab = openOrUpdateTab(`review:${data.review_id}`, "review", title, {
        status: "queued", paperId: input.paper_id || activePaperId,
      });
      appendChatProgress(tab);
      startReviewPolling(data.review_id, title);
      break;
    }
    case "run_novelty_check": {
      append("tool-chip", toolChipHtml(name, input, "queued"), { isHtml: true });
      const tab = openOrUpdateTab(`novelty:${data.check_id}`, "novelty", title, {
        status: "queued", paperId: input.paper_id || activePaperId,
      });
      appendChatProgress(tab);
      startNoveltyPolling(data.check_id, title);
      break;
    }
    case "revise_section":
      append("tool-chip", toolChipHtml(name, input, data.diff_summary || "revised"), { isHtml: true });
      loadPapers(data.new_paper_id);
      break;
    case "start_checkout":
      append("assistant", `<a href="${data.checkout_url}" target="_blank" rel="noopener">Open Stripe checkout →</a>`, { isHtml: true });
      break;
    default:
      append("tool-chip", toolChipHtml(name, input, data && data._raw ? data._raw : JSON.stringify(data)), { isHtml: true });
  }
}

// ---------------------------------------------------------------- canvas tabs

function findTab(key) { return tabs.find(t => t.key === key); }

// A second "Review"/"Novelty" click for the same paper while one is still in flight used to
// either queue a pointless duplicate or, once the backend's per-paper lock (saas/cache.py's
// acquire_paper_lock, keyed by content hash) rejected it with a 409, just print an error with
// no way to see the run that's actually in progress. Tracking paperId on the tab lets both
// paths — pre-empting the duplicate call, and recovering from the 409 — pop the existing tab
// open instead.
function findRunningTab(kind, paperId) {
  return tabs.find(t => t.kind === kind && t.data && t.data.paperId === paperId &&
    (t.data.status === "queued" || t.data.status === "running"));
}

function focusTab(key) {
  activeTabKey = key;
  setCanvasCollapsed(false);
  renderTabs();
  renderActiveTab();
}

function openOrUpdateTab(key, kind, title, data) {
  let tab = findTab(key);
  if (!tab) {
    tab = { key, kind, title, data };
    tabs.push(tab);
  } else {
    tab.data = { ...tab.data, ...data };
  }
  activeTabKey = key;
  setCanvasCollapsed(false);
  renderTabs();
  renderActiveTab();
  return tab;
}

function closeTab(key) {
  const idx = tabs.findIndex(t => t.key === key);
  if (idx === -1) return;
  const tab = tabs[idx];
  if (tab.pollHandle) clearTimeout(tab.pollHandle);
  if (tab._streamAbort) tab._streamAbort.abort();
  tabs.splice(idx, 1);
  if (activeTabKey === key) activeTabKey = tabs.length ? tabs[tabs.length - 1].key : null;
  if (!tabs.length) setCanvasCollapsed(true);
  renderTabs();
  renderActiveTab();
}

function renderTabs() {
  const bar = document.getElementById("canvasTabs");
  const actions = bar.querySelector(".canvas-tabs-actions");
  bar.querySelectorAll(".canvas-tab").forEach(el => el.remove());
  const icons = { review: "📄", presubmission: "🩺", novelty: "🔎" };
  for (const tab of tabs) {
    const el = document.createElement("div");
    el.className = `canvas-tab${tab.key === activeTabKey ? " active" : ""}`;
    el.innerHTML = `${icons[tab.kind] || "📄"} ${escapeHtml(tab.title)} <span class="tab-close">×</span>`;
    el.onclick = (e) => {
      if (e.target.classList.contains("tab-close")) { closeTab(tab.key); return; }
      activeTabKey = tab.key;
      renderTabs();
      renderActiveTab();
    };
    bar.insertBefore(el, actions);
  }
}

function renderActiveTab() {
  const body = document.getElementById("canvasBody");
  const tab = findTab(activeTabKey);
  if (!tab) {
    body.innerHTML = `<div class="canvas-empty">Reports open here — run a pre-submission check, a
      review, or the novelty checker from the chat or the buttons above.</div>`;
    return;
  }
  if (tab.kind === "review") body.innerHTML = renderReviewReport(tab);
  else if (tab.kind === "presubmission") body.innerHTML = renderPresubmissionReport(tab);
  else if (tab.kind === "novelty") body.innerHTML = renderNoveltyReport(tab);
}

// ---------------------------------------------------------------- report templates (papereview.com-style page)

function statusPill(status) {
  return `<span class="status-pill ${status}">${status}</span>`;
}

// ---------------------------------------------------------------- stage progress bar
//
// Weights come from a real measured breakdown (research/data/samples/6.md, a 70KB paper):
// extract_sections ~0s, build_ledger ~87s, generate_review ~92s — build_ledger and
// generate_review dominate, parsing/rendering are free. A short (uncompacted) paper skips
// building_ledger entirely and jumps straight from parsing_sections to generating_review,
// which just makes the bar advance in one bigger step — still correct, not a bug.
const REVIEW_STAGES = [
  { key: "queued", pct: 0, label: "Queued" },
  { key: "started", pct: 4, label: "Starting" },
  { key: "loading_paper", pct: 8, label: "Loading paper" },
  { key: "parsing_sections", pct: 14, label: "Parsing sections" },
  { key: "building_ledger", pct: 60, label: "Building evidence ledger" },
  { key: "generating_review", pct: 95, label: "Generating review" },
  { key: "done", pct: 100, label: "Done" },
];
const NOVELTY_STAGES = [
  { key: "queued", pct: 0, label: "Queued" },
  { key: "started", pct: 10, label: "Retrieving prior work" },
  { key: "done", pct: 100, label: "Done" },
];

function stageInfo(stages, stageKey, status) {
  const idx = stages.findIndex(s => s.key === (stageKey || status || "queued"));
  return idx === -1 ? stages[0] : stages[idx];
}

function renderProgressBar(stages, d) {
  const isError = d.status === "error" || d.status === "timeout";
  const info = stageInfo(stages, d.stage, d.status);
  const pct = isError ? Math.max(info.pct, 4) : info.pct;
  const elapsed = d._startedAt ? Math.round((Date.now() - d._startedAt) / 1000) : null;
  return `<div class="progress-wrap">
    <div class="progress-track"><div class="progress-fill${isError ? " error" : ""}" style="width:${pct}%"></div></div>
    <div class="progress-stage-label">
      <span>${escapeHtml(isError ? "Failed" : info.label)}</span>
      <span>${elapsed !== null ? `${elapsed}s elapsed` : ""}</span>
    </div>
  </div>`;
}

// ------------------------------------------------------ progress card inline in the chat log
//
// The canvas tab already gets live stage updates (streamJobProgress's SSE handler and the 4s
// REST poll both call renderActiveTab()); this mirrors the same progress bar into a chat
// bubble so a user who hasn't opened the canvas still watches the job advance, without needing
// a second polling loop — tab._chatProgressEl is just re-rendered from the same tab.data every
// place the canvas already gets updated.
const CHAT_PROGRESS_LABELS = { review: "Generating review", novelty: "Checking novelty" };

function syncChatProgress(tab) {
  const el = tab && tab._chatProgressEl;
  if (!el) return;
  const stages = tab.kind === "novelty" ? NOVELTY_STAGES : REVIEW_STAGES;
  const d = tab.data || {};
  const isDone = d.status === "done";
  const isError = d.status === "error" || d.status === "timeout";
  const icon = isDone ? "✅" : isError ? "⚠️" : "⏳";
  const label = CHAT_PROGRESS_LABELS[tab.kind] || "Working";
  const openLabel = isDone ? "View report →" : isError ? "View details →" : "View progress →";
  el.innerHTML = `<div class="chat-progress-title">${icon} ${escapeHtml(label)} — ${escapeHtml(tab.title)}</div>
    ${renderProgressBar(stages, d)}
    <button class="chat-progress-open" data-tab-key="${escapeHtml(tab.key)}">${openLabel}</button>`;
}

function appendChatProgress(tab) {
  const div = append("assistant", "", { isHtml: true });
  div.classList.add("chat-progress-msg");
  tab._chatProgressEl = div;
  syncChatProgress(tab);
}

document.getElementById("log").addEventListener("click", (e) => {
  const btn = e.target.closest(".chat-progress-open");
  if (!btn) return;
  if (findTab(btn.dataset.tabKey)) focusTab(btn.dataset.tabKey);
});

function renderReviewReport(tab) {
  const d = tab.data || {};
  const s = d.structured || {};
  if (d.status === "error") {
    return `<div class="report-page"><h1>${escapeHtml(tab.title)}</h1>
      <div class="report-meta">${statusPill("error")}</div>
      ${renderProgressBar(REVIEW_STAGES, d)}
      <p>Review failed: ${escapeHtml(d.error || "unknown error")}</p></div>`;
  }
  if (d.status !== "done") {
    return `<div class="report-page"><h1>${escapeHtml(tab.title)}</h1>
      <div class="report-meta">${statusPill(d.status || "queued")}</div>
      ${renderProgressBar(REVIEW_STAGES, d)}
      <p class="muted">Generating the review — this can take up to a few minutes.</p></div>`;
  }
  return `<div class="report-page">
    <h1>${escapeHtml(tab.title)}</h1>
    <div class="report-meta">${statusPill("done")}
      ${d.wall_clock_seconds ? `<span>${d.wall_clock_seconds.toFixed(0)}s</span>` : ""}
      ${d.template ? `<span>template: ${escapeHtml(d.template)}</span>` : ""}
    </div>
    <h2>Summary</h2><p>${escapeHtml(s.summary || "")}</p>
    <h2>Strengths</h2><ul>${(s.strengths || []).map(x => `<li>${escapeHtml(x)}</li>`).join("") || "<li class=\"muted\">none listed</li>"}</ul>
    <h2>Weaknesses</h2><ul>${(s.weaknesses || []).map(x => `<li>${escapeHtml(x)}</li>`).join("") || "<li class=\"muted\">none listed</li>"}</ul>
    <h2>Questions for authors</h2><ol>${(s.questions || []).map(x => `<li>${escapeHtml(x)}</li>`).join("") || "<li class=\"muted\">none</li>"}</ol>
    <h2>Rating</h2><p><strong>${s.rating ?? "?"}/10</strong></p>
    <h2>Confidence</h2><p><strong>${s.confidence ?? "?"}/5</strong></p>
  </div>`;
}

const CHECK_LABELS = {
  unclear_contribution: "Unclear contribution",
  weak_method_description: "Weak method description",
  disconnected_results: "Disconnected results",
  overstated_conclusions: "Overstated conclusions",
  poor_reviewer_readability: "Poor reviewer readability",
};

function renderPresubmissionReport(tab) {
  const d = tab.data || {};
  const checks = d.checks || [];
  const passed = checks.filter(c => c.passed).length;
  return `<div class="report-page">
    <h1>${escapeHtml(tab.title)}</h1>
    <div class="report-meta">${statusPill("done")} <span>${passed}/${checks.length || 5} checks passed</span></div>
    ${checks.map(c => `
      <div class="check-row">
        <span class="check-icon ${c.passed ? "pass" : "fail"}">${c.passed ? "✓" : "✗"}</span>
        <div class="check-body">
          <strong>${escapeHtml(CHECK_LABELS[c.check] || c.check)}</strong>
          ${c.flag ? `<p class="check-flag">${escapeHtml(c.flag)}</p>` : ""}
          ${(c.cited_record_ids || []).map(id => `<span class="evidence-chip">${escapeHtml(id)}</span>`).join("")}
        </div>
      </div>`).join("") || "<p class=\"muted\">No checks returned.</p>"}
  </div>`;
}

function renderNoveltyReport(tab) {
  const d = tab.data || {};
  if (d.status === "error") {
    return `<div class="report-page"><h1>${escapeHtml(tab.title)}</h1>
      <div class="report-meta">${statusPill("error")}</div>
      ${renderProgressBar(NOVELTY_STAGES, d)}
      <p>Novelty check failed: ${escapeHtml(d.error || "unknown error")}</p></div>`;
  }
  if (d.status !== "done") {
    return `<div class="report-page"><h1>${escapeHtml(tab.title)}</h1>
      <div class="report-meta">${statusPill(d.status || "queued")}</div>
      ${renderProgressBar(NOVELTY_STAGES, d)}
      <p class="muted">Retrieving and adjudicating prior work — this can take a few minutes.</p></div>`;
  }
  const g = d.graph || {};
  const nodes = g.nodes || {};
  const claims = nodes.claims || [];
  const sourcesById = Object.fromEntries((nodes.sources || []).map(s => [s.id, s]));
  const edgesByClaim = {};
  for (const e of g.edges || []) (edgesByClaim[e.claim_id] = edgesByClaim[e.claim_id] || []).push(e);
  const summary = g.verdict_summary || {};
  const unconnected = (g.unconnected_sources || []).map(id => sourcesById[id]).filter(Boolean);

  return `<div class="report-page">
    <h1>${escapeHtml(tab.title)}</h1>
    <div class="report-meta">${statusPill("done")}
      <span>${summary.n_decided ?? 0}/${summary.n_claims ?? claims.length} claims decided</span>
    </div>
    <h2>Claims checked against prior work</h2>
    ${claims.map(c => `
      <div class="claim-card">
        <strong>${escapeHtml(c.text || c.core_mechanism || c.id)}</strong>
        ${c.quote ? `<p class="claim-quote">"${escapeHtml(c.quote)}"</p>` : ""}
        ${(edgesByClaim[c.id] || []).map(e => {
          const src = sourcesById[e.target];
          return `<div class="edge-row">
            <span class="edge-badge ${e.type}">${e.type.replace(/_/g, " ")}</span>
            <span class="source-chip">${escapeHtml(src ? src.title : e.target)}${src && src.arxiv_id ? ` (${escapeHtml(src.arxiv_id)})` : ""}</span>
            ${e.residual_novelty ? `<span class="muted">— ${escapeHtml(e.residual_novelty)}</span>` : ""}
          </div>`;
        }).join("") || `<p class="muted" style="font-size:0.8rem;">no prior work matched this claim</p>`}
      </div>`).join("") || "<p class=\"muted\">No claims extracted.</p>"}
    ${unconnected.length ? `<h2>Other related work found (not matched to a claim)</h2>
      <ul class="unconnected-list">${unconnected.map(s => `<li>${escapeHtml(s.title)}${s.arxiv_id ? ` (${escapeHtml(s.arxiv_id)})` : ""}</li>`).join("")}</ul>` : ""}
  </div>`;
}

// ---------------------------------------------------------------- polling (review / novelty jobs)

function schedule(tab, fn, ms) {
  tab.pollHandle = setTimeout(fn, ms);
}

// Stage events come over SSE (saas/jobs.py's Redis pub/sub channel, see
// saas/usage_ui/router.py:job_events), keyed by the review/novelty-check id itself — not the
// arq job id, despite the route's {job_id} name; tasks.py publishes under that id. Native
// EventSource can't send an Authorization header, so this reads the stream by hand with
// fetch()'s ReadableStream, which can. One id's stream is opened at most once per tab
// (guarded by tab._streamStarted) and aborted when the tab closes.
async function streamJobProgress(id, tab) {
  if (tab._streamStarted) return;
  tab._streamStarted = true;
  tab._streamAbort = new AbortController();
  try {
    const res = await fetch(`/api/jobs/${id}/events`, {
      headers: { Authorization: `Bearer ${getToken()}` },
      signal: tab._streamAbort.signal,
    });
    if (!res.ok || !res.body) return;
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) !== -1) {
        const chunk = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        const line = chunk.split("\n").find(l => l.startsWith("data: "));
        if (!line) continue;
        let payload;
        try { payload = JSON.parse(line.slice(6)); } catch { continue; }
        if (!tab.data._startedAt) tab.data._startedAt = Date.now();
        tab.data.stage = payload.stage;
        if (activeTabKey === tab.key) renderActiveTab();
        syncChatProgress(tab);
        if (["done", "error", "timeout"].includes(payload.stage)) return;
      }
    }
  } catch {
    // aborted on tab close, or the connection dropped — the 4s REST poll is still the source
    // of truth for final status, so a dropped stream just means the bar stops updating early.
  }
}

async function startReviewPolling(reviewId, title) {
  const key = `review:${reviewId}`;
  const tab = findTab(key);
  if (tab) streamJobProgress(reviewId, tab);
  const tick = async () => {
    const tab = findTab(key);
    if (!tab) return; // tab closed — stop polling
    try {
      const review = await api(`/api/review/${reviewId}`);
      tab.data = { ...tab.data, ...review };
      if (activeTabKey === key) renderActiveTab();
      renderTabs();
      syncChatProgress(tab);
      if (review.status === "queued" || review.status === "running") schedule(tab, tick, 4000);
    } catch (e) {
      tab.data = { ...tab.data, status: "error", error: e.message };
      if (activeTabKey === key) renderActiveTab();
      syncChatProgress(tab);
    }
  };
  tick();
}

async function startNoveltyPolling(checkId, title) {
  const key = `novelty:${checkId}`;
  const tab = findTab(key);
  if (tab) streamJobProgress(checkId, tab);
  const tick = async () => {
    const tab = findTab(key);
    if (!tab) return;
    try {
      const check = await api(`/api/novelty/${checkId}`);
      tab.data = { ...tab.data, ...check };
      if (activeTabKey === key) renderActiveTab();
      renderTabs();
      syncChatProgress(tab);
      if (check.status === "queued" || check.status === "running") schedule(tab, tick, 4000);
    } catch (e) {
      tab.data = { ...tab.data, status: "error", error: e.message };
      if (activeTabKey === key) renderActiveTab();
      syncChatProgress(tab);
    }
  };
  tick();
}

// ---------------------------------------------------------------- quick-action buttons (bypass chat)

document.querySelectorAll(".quick-actions button[data-action]").forEach(btn => {
  btn.onclick = async () => {
    if (!activePaperId) { appendSystemNote("Select or add a paper first."); return; }
    const paper = papersById[activePaperId];
    const title = paper ? (paper.title || paper.id.slice(0, 8)) : activePaperId;
    const action = btn.dataset.action;

    if (action === "presubmission") {
      appendSystemNote(`Running pre-submission check on "${title}"...`);
      try {
        const result = await api("/api/presubmission/check", { method: "POST", body: { paper_id: activePaperId } });
        openOrUpdateTab(`presubmission:${activePaperId}`, "presubmission", title, { ...result, status: "done" });
        appendSystemNote("Pre-submission report ready.");
      } catch (e) { appendSystemNote(`Pre-submission check failed: ${e.message}`); }
    } else if (action === "review") {
      const existing = findRunningTab("review", activePaperId);
      if (existing) {
        appendSystemNote(`A review is already running for "${title}" — opening it.`);
        focusTab(existing.key);
        return;
      }
      const template = document.getElementById("reviewTemplate").value || "iclr";
      appendSystemNote(`Queuing a ${template} review for "${title}"...`);
      try {
        const review = await api("/api/review/generate", { method: "POST", body: { paper_id: activePaperId, template } });
        const tab = openOrUpdateTab(`review:${review.id}`, "review", title, { status: review.status, template, paperId: activePaperId });
        appendChatProgress(tab);
        startReviewPolling(review.id, title);
      } catch (e) {
        if (e.status === 409) {
          const again = findRunningTab("review", activePaperId);
          if (again) { appendSystemNote(`A review is already running for "${title}" — opening it.`); focusTab(again.key); return; }
        }
        appendSystemNote(`Could not queue review: ${e.message}`);
      }
    } else if (action === "novelty") {
      const existing = findRunningTab("novelty", activePaperId);
      if (existing) {
        appendSystemNote(`A novelty check is already running for "${title}" — opening it.`);
        focusTab(existing.key);
        return;
      }
      appendSystemNote(`Queuing a novelty check for "${title}"...`);
      try {
        const check = await api("/api/novelty/check", { method: "POST", body: { paper_id: activePaperId } });
        const tab = openOrUpdateTab(`novelty:${check.id}`, "novelty", title, { status: check.status, paperId: activePaperId });
        appendChatProgress(tab);
        startNoveltyPolling(check.id, title);
      } catch (e) {
        if (e.status === 402) {
          append("assistant", `Novelty checking is a premium feature. <a href="billing.html">Upgrade</a>.`, { isHtml: true });
        } else if (e.status === 409) {
          const again = findRunningTab("novelty", activePaperId);
          if (again) { appendSystemNote(`A novelty check is already running for "${title}" — opening it.`); focusTab(again.key); return; }
          appendSystemNote(`Could not queue novelty check: ${e.message}`);
        } else {
          appendSystemNote(`Could not queue novelty check: ${e.message}`);
        }
      }
    }
  };
});

// ---------------------------------------------------------------- canvas collapse / resize / maximize

function setCanvasCollapsed(collapsed) {
  canvasCollapsed = collapsed;
  document.getElementById("canvasCol").classList.toggle("collapsed", collapsed);
  document.getElementById("collapseCanvasBtn").textContent = collapsed ? "⏴" : "⏵";
}
setCanvasCollapsed(true);

document.getElementById("collapseCanvasBtn").onclick = () => setCanvasCollapsed(!canvasCollapsed);

let dragging = false, dragStartX = 0, dragStartWidth = 0;
const splitterEl = document.getElementById("splitter");
const canvasColEl = document.getElementById("canvasCol");
splitterEl.addEventListener("mousedown", (e) => {
  dragging = true;
  dragStartX = e.clientX;
  dragStartWidth = canvasColEl.getBoundingClientRect().width;
  e.preventDefault();
});
document.addEventListener("mousemove", (e) => {
  if (!dragging) return;
  if (canvasCollapsed) setCanvasCollapsed(false);
  const delta = dragStartX - e.clientX;
  const newWidth = Math.max(280, Math.min(window.innerWidth - 360, dragStartWidth + delta));
  canvasColEl.style.flex = `0 0 ${newWidth}px`;
});
document.addEventListener("mouseup", (e) => {
  if (!dragging) return;
  dragging = false;
  if (Math.abs(e.clientX - dragStartX) < 3) setCanvasCollapsed(!canvasCollapsed);
});

document.getElementById("maximizeBtn").onclick = () => {
  document.getElementById("workspace").classList.toggle("maximized");
};

// ---------------------------------------------------------------- deep links (papers.html -> app.html?paper_id=&action=)

async function handleDeepLink() {
  const params = new URLSearchParams(location.search);
  const paperId = params.get("paper_id");
  const action = params.get("action");
  if (paperId) {
    await loadPapers(paperId);
    document.getElementById("paperSelect").value = paperId;
  }
  if (action) {
    const btn = document.querySelector(`.quick-actions button[data-action="${action}"]`);
    if (btn) btn.click();
  }
}

// ---------------------------------------------------------------- init

(async function init() {
  await Promise.all([loadMe(), loadModels(), loadTemplates(), loadPapers()]);
  await handleDeepLink();
  append("assistant",
    "Hi — I can run a pre-submission check, generate or revise a review, run the premium " +
    "novelty checker, search for related work, or manage your subscription. Pick a paper " +
    "above, then ask me or use the buttons.");
})();
