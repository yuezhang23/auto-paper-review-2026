/* Paper analytics dashboard — three windows, no build step, no dependencies.
 *
 * Everything the third window shows is addressable: the URL hash carries the tab, the run,
 * the document, the open section and the review being read, so a view can be reloaded,
 * bookmarked or pasted to someone else. Navigation writes the hash; the hash change is what
 * renders. The only exception is state that is a *position* rather than a view (which
 * section is open, which review is selected) — that is recorded with replaceState so it
 * survives a reload without pushing a history entry per click.
 */

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};
const num = (n) => (n == null ? "—" : n.toLocaleString());

/* GET responses are cached: the hash router re-renders a whole tab on every navigation, and
 * these reads are all local disk. `Refresh` and the freshness poll clear it. */
const CACHE = new Map();

async function api(path, options) {
  if (!options && CACHE.has(path)) return CACHE.get(path);
  const res = await fetch(path, options);
  let body = null;
  try { body = await res.json(); } catch { /* non-JSON error page */ }
  if (!res.ok) throw new Error((body && body.detail) || `${res.status} ${res.statusText}`);
  if (!options) CACHE.set(path, body);
  return body;
}

function setStatus(node, text, kind) {
  node.className = "status" + (kind ? " " + kind : "");
  node.textContent = text || "";
}

/* ── routing ──────────────────────────────────────────────────────── */

function route() {
  const state = {};
  for (const part of location.hash.replace(/^#/, "").split("&")) {
    const i = part.indexOf("=");
    if (i > 0) state[decodeURIComponent(part.slice(0, i))] = decodeURIComponent(part.slice(i + 1));
  }
  return state;
}

/* Paths keep their slashes — a hash is not a path segment, and %2F everywhere is unreadable. */
const enc = (v) => encodeURIComponent(v).replace(/%2F/g, "/");

function hashFor(patch) {
  const next = { ...route(), ...patch };
  const parts = Object.entries(next)
    .filter(([, v]) => v != null && v !== "")
    .map(([k, v]) => `${k}=${enc(v)}`);
  return "#" + parts.join("&");
}

/** Navigate — pushes a history entry and re-renders through `hashchange`. */
function nav(patch) {
  const hash = hashFor(patch);
  if (hash !== (location.hash || "#")) location.hash = hash;
}

/** Record where we are without re-rendering: open sections, selected review. */
function mark(patch) {
  history.replaceState(null, "", hashFor(patch));
}

/* ── the input rail ───────────────────────────────────────────────── */

function applyRail() {
  const hidden = route().rail === "0";
  document.body.classList.toggle("rail-hidden", hidden);
  const button = $("rail-toggle");
  const label = `${hidden ? "Show" : "Hide"} the paper and prior-work panels (⌘\\)`;
  button.title = label;
  button.setAttribute("aria-label", label);
  button.setAttribute("aria-expanded", String(!hidden));
}

$("rail-toggle").addEventListener("click", () => nav({ rail: route().rail === "0" ? null : "0" }));
document.addEventListener("keydown", (ev) => {
  if ((ev.metaKey || ev.ctrlKey) && ev.key === "\\") {
    ev.preventDefault();
    nav({ rail: route().rail === "0" ? null : "0" });
  }
});

/* ── window 1 · paper ─────────────────────────────────────────────── */

/* A dropzone that also accepts clicks and drags. */
function wireDrop(dropId, inputId, onFile) {
  const drop = $(dropId), input = $(inputId);
  input.addEventListener("change", () => { if (input.files[0]) onFile(input.files[0]); input.value = ""; });
  ["dragenter", "dragover"].forEach((e) =>
    drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((e) =>
    drop.addEventListener(e, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (ev) => {
    ev.preventDefault();
    const f = ev.dataTransfer.files[0];
    if (f) onFile(f);
  });
  return drop;
}

const paperDrop = wireDrop("drop-paper", "file-paper", parsePaper);

async function parsePaper(file) {
  const status = $("status-paper");
  paperDrop.classList.add("busy");
  setStatus(status, `Parsing ${file.name}…`, "work");
  $("paper-result").classList.add("hidden");

  const form = new FormData();
  form.append("file", file);
  try {
    const data = await api("/api/parse", { method: "POST", body: form });
    renderPaper(data);
    setStatus(status, `${data.name} — ${data.sections.length} major sections`, "ok");
  } catch (err) {
    setStatus(status, err.message, "err");
  } finally {
    paperDrop.classList.remove("busy");
  }
}

function renderPaper(data) {
  const meta = $("paper-meta");
  meta.replaceChildren();
  const stats = [
    ["sections", data.sections.length],
    ["words", num(data.words)],
    ["chars", num(data.chars)],
    ["figures", data.n_figures],
    ["source", data.kind],
  ];
  for (const [label, value] of stats) {
    const s = el("span", "stat");
    s.append(el("b", null, String(value)), " " + label);
    meta.append(s);
  }

  const notes = $("paper-notes");
  notes.replaceChildren(...data.notes.map((n) => el("p", null, n)));

  const list = $("paper-sections");
  list.replaceChildren();
  data.sections.forEach((sec) => {
    const li = el("li");
    const title = el("div", "sec-title", sec.title);
    if (sec.subheadings.length) {
      title.append(el("span", "sec-subs", sec.subheadings.join(" · ")));
    }
    li.append(title, el("span", "sec-size", `${num(sec.words)} w`));
    li.addEventListener("click", () => {
      list.querySelectorAll("li").forEach((x) => x.classList.remove("active"));
      li.classList.add("active");
      $("viewer-title").textContent = sec.title;
      $("viewer-body").textContent = sec.raw;
      $("section-viewer").classList.remove("hidden");
    });
    list.append(li);
  });

  $("section-viewer").classList.add("hidden");
  $("paper-result").classList.remove("hidden");
}

$("viewer-close").addEventListener("click", () => {
  $("section-viewer").classList.add("hidden");
  $("paper-sections").querySelectorAll("li").forEach((x) => x.classList.remove("active"));
});

/* ── window 2 · prior work ────────────────────────────────────────── */

const priorDrop = wireDrop("drop-prior", "file-prior", uploadPrior);

async function uploadPrior(file) {
  const status = $("status-prior");
  priorDrop.classList.add("busy");
  setStatus(status, `Uploading ${file.name}…`, "work");
  const form = new FormData();
  form.append("file", file);
  try {
    const data = await api("/api/prior-work", { method: "POST", body: form });
    renderPrior(data);
    const bits = [`Saved to prior_work/${data.saved}.`];
    if (data.naming_hint) bits.push(data.naming_hint);
    if (!data.registered) bits.push(data.next_step);
    setStatus(status, bits.join(" "), data.registered ? "ok" : "work");
  } catch (err) {
    setStatus(status, err.message, "err");
  } finally {
    priorDrop.classList.remove("busy");
  }
}

const CHIP = { shipped: "shipped", held: "held", deferred: "deferred", "n/a": "na", undeclared: "miss" };

function renderPrior(data) {
  const box = $("prior-list");
  box.replaceChildren();

  if (!data.entries.length) box.append(el("p", "muted", "No PDFs in prior_work/ yet."));

  for (const w of data.entries) {
    const card = el("div", "work");
    const head = el("div", "work-head");
    head.append(
      el("span", "work-idx", w.index || "—"),
      el("span", "work-pdf", w.pdf),
      el("span", "sec-size", `${num(w.size_kb)} KB`)
    );
    card.append(head);

    if (w.citation) card.append(el("div", "work-cite", w.citation));
    else {
      const note = el("div", "work-cite");
      note.append(el("span", "chip miss", "unregistered"), " Not declared in experiments/registry.py.");
      card.append(note);
    }

    if (w.uses.length) {
      const uses = el("div", "uses");
      for (const u of w.uses) {
        const row = el("div", "use");
        const title = el("span", "use-title");
        title.textContent = u.title;
        if (u.package) title.append(el("em", null, ` → ${u.package}`));
        if (u.arms.length) title.append(el("em", null, ` · ${u.arms.join(" · ")}`));
        row.append(
          el("span", "use-no", u.number),
          title,
          el("span", "chip " + (CHIP[u.status] || "na"), u.status)
        );
        row.title = u.summary + (u.reason ? `\n\nwhy: ${u.reason}` : "");
        if (u.package) {
          row.classList.add("clickable");
          row.addEventListener("click", () => nav({ tab: u.package, run: null, doc: null, sec: null }));
        }
        uses.append(row);
      }
      card.append(uses);
    }
    box.append(card);
  }

  for (const pdf of data.missing) {
    const card = el("div", "work");
    const head = el("div", "work-head");
    head.append(el("span", "chip miss", "missing"), el("span", "work-pdf", pdf));
    card.append(head, el("div", "work-cite", "Declared in the registry but not on disk."));
    box.append(card);
  }

  if (data.problems && data.problems.length) {
    const card = el("div", "work");
    card.append(el("span", "chip miss", "registry"));
    card.append(...data.problems.map((p) => el("div", "work-cite", p)));
    box.append(card);
  }
}

/* ── window 3 · tabs ──────────────────────────────────────────────── */

let TABS = [];

async function loadTabs() {
  const data = await api("/api/experiments");
  TABS = data.tabs;
  window.__matrix = data.matrix;
  window.__problems = data.problems;

  const GROUP_LABEL = {
    overview: "overview",
    generation: "produce reviews",
    evaluation: "measure reviews",
    undeclared: "not in the registry",
  };
  // One row per group, each labelled on the left. What produces a review and what measures
  // one are different kinds of thing, and a single wrapping strip of buttons hid that.
  const bar = $("tabs");
  bar.replaceChildren();
  const rows = new Map();
  for (const tab of TABS) {
    let row = rows.get(tab.group);
    if (!row) {
      const wrap = el("div", "tab-row");
      const buttons = el("div", "tab-row-buttons");
      wrap.append(el("span", "tab-group", GROUP_LABEL[tab.group] || tab.group), buttons);
      bar.append(wrap);
      row = buttons;
      rows.set(tab.group, row);
    }
    const b = el("button", null, tab.label);
    b.dataset.tab = tab.id;
    b.addEventListener("click", () => nav({ tab: tab.id, run: null, doc: null, sec: null, view: null }));
    row.append(b);
  }
}

function currentTab() {
  const wanted = route().tab;
  return TABS.find((t) => t.id === wanted) || TABS[0];
}

async function renderTab() {
  const tab = currentTab();
  if (!tab) return;
  // The URL always names what is on screen, including the tab we fell back to, so a reload
  // or a pasted link lands in the same place.
  if (route().tab !== tab.id) {
    mark({ tab: tab.id });
    LAST = route();
  }
  $("tabs").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.tab === tab.id));

  const sub = $("tab-sub");
  sub.replaceChildren(document.createTextNode(tab.subtitle || ""));
  if (tab.question) sub.append(" ", el("span", "q", tab.question));
  if (tab.status && tab.status !== "shipped") {
    sub.append(" ", el("span", "chip " + (CHIP[tab.status] || "na"), tab.status));
    if (tab.reason) sub.append(" ", el("span", "q", tab.reason));
  }

  const body = $("tab-body");
  body.replaceChildren(el("p", "muted", "Loading…"));
  try {
    if (tab.kind === "arms") await renderArms(body);
    else if (tab.kind === "compare") await renderCompare(body, tab);
    else await renderExperiment(body, tab);
  } catch (err) {
    body.replaceChildren(el("p", "muted", err.message));
  }
  revealSection(route().sec);
}

/* ── the cross-experiment comparison ──────────────────────────────── */

async function renderCompare(body, tab) {
  const view = route().view || "matrix";
  body.replaceChildren();

  const bar = el("div", "viewbar");
  for (const [id, label] of [["matrix", "Cross-experiment matrix"], ["report", "Comparison report"]]) {
    const b = el("button", id === view ? "on" : null, label);
    b.addEventListener("click", () => nav({ view: id, doc: null, sec: null }));
    bar.append(b);
  }
  body.append(bar);

  const host = el("div");
  body.append(host);
  if (view === "report") await renderExperiment(host, tab);
  else await renderMatrix(host);
}

/* Every arm-keyed metric any experiment wrote, one column per arm.
 *
 * The two reference columns are pinned to the left and tinted: an absolute coverage number
 * means nothing without v0 beside it (what the intervention changed) and the held-out human
 * beside that (what the number would be if a real reviewer produced it). Every group names
 * the package, the run and the block it came from, so a cell can be traced to its file. */
async function renderMatrix(host) {
  const data = await api("/api/matrix");
  host.replaceChildren();

  const opts = { ci: true, delta: true, onlyMoved: false, filter: "" };
  const tools = el("div", "mx-tools");

  const filter = el("input");
  filter.type = "search";
  filter.placeholder = "filter metrics…";
  filter.addEventListener("input", () => { opts.filter = filter.value.trim().toLowerCase(); draw(); });
  tools.append(filter);

  for (const [key, label, title] of [
    ["ci", "95% CI", "Show each estimate's confidence interval"],
    ["delta", "Δ vs v0", "Show the paired difference against v0 where the harness computed one"],
    ["onlyMoved", "only rows that moved", "Keep only rows where some arm's paired CI excludes 0"],
  ]) {
    const b = el("button", opts[key] ? "on" : null, label);
    b.title = title;
    b.addEventListener("click", () => { opts[key] = !opts[key]; b.classList.toggle("on", opts[key]); draw(); });
    tools.append(b);
  }
  host.append(tools);

  const legend = el("p", "muted mx-legend");
  legend.append(
    "One row per metric, one column per arm — read across a row. ",
    el("b", null, "v0"), " is the unmodified pipeline every intervention is measured against; ",
    el("b", null, "Human (held-out reviewer)"), " is one real reviewer judged against their " +
    "colleagues, the ceiling that makes an absolute number interpretable. A Δ is shown in " +
    "bold when its interval excludes 0; † marks an estimate the harness flagged as underpowered."
  );
  host.append(legend);

  const table = el("div", "mx-wrap");
  host.append(table);
  draw();

  function draw() {
    table.replaceChildren();
    let shown = 0;
    for (const group of data.groups) {
      const rows = group.rows.filter((r) => keep(r));
      if (!rows.length) continue;
      shown += rows.length;
      table.append(groupHead(group), groupTable(group, rows));
    }
    if (!shown) table.append(el("p", "muted", "No metric matches that filter."));
  }

  function keep(row) {
    if (opts.filter && !row.metric.toLowerCase().includes(opts.filter)) return false;
    if (opts.onlyMoved) return Object.values(row.deltas).some(excludesZero);
    return true;
  }

  function groupHead(group) {
    const head = el("div", "mx-head");
    const title = el("div", "mx-title");
    title.append(el("b", null, group.package), el("code", null, group.run_id));
    if (group.block !== "arms") title.append(el("span", "mx-block", group.block));
    if (group.n_papers != null) title.append(el("span", "mx-block", `${group.n_papers} papers`));
    head.append(title);

    const links = el("div", "mx-links");
    const open = el("button", "link", "open this experiment →");
    open.addEventListener("click", () => nav({
      tab: group.package,
      run: group.run_id,
      doc: group.report || null,
      // The comparison tab is where we already are; sending it back to the matrix would
      // look like the click did nothing.
      view: group.package === "compare" ? "report" : null,
      sec: null,
    }));
    links.append(open, el("code", null, `experiments/results/${group.dir}/run.json`));
    head.append(links);
    return head;
  }

  function groupTable(group, rows) {
    const t = el("table", "mx");
    const hr = el("tr");
    hr.append(el("th", "mx-metric", "metric"));
    for (const col of data.columns) {
      const th = el("th", col.is_reference ? "ref" : null);
      th.append(el("div", null, col.label));
      th.append(el("code", null, col.arm_id));
      hr.append(th);
    }
    const thead = el("thead");
    thead.append(hr);
    t.append(thead);

    const tbody = el("tbody");
    for (const row of rows) {
      const tr = el("tr");
      const label = el("th", "mx-metric");
      label.append(row.metric.replace(/_/g, " "));
      if (row.delta_only) label.append(el("span", "mx-note", "paired Δ only"));
      tr.append(label);
      for (const col of data.columns) {
        tr.append(cellFor(row, col.arm_id, col.is_reference));
      }
      tbody.append(tr);
    }
    t.append(tbody);
    return t;
  }

  function cellFor(row, armId, isRef) {
    const td = el("td", isRef ? "ref" : null);
    const cell = row.cells[armId];
    const delta = row.deltas[armId];
    if (!cell && !delta) {
      td.append(el("span", "muted", "—"));
      return td;
    }
    if (cell) {
      const v = el("span", "mx-val", fmtValue(row.metric, cell.value));
      if (cell.underpowered) v.append(el("span", "dagger", "†"));
      td.append(v);
      if (opts.ci && cell.ci_low != null) {
        td.append(el("span", "mx-ci", `[${fmtValue(row.metric, cell.ci_low)}, ${fmtValue(row.metric, cell.ci_high)}]`));
      }
      td.title = [
        cell.method ? `method: ${cell.method}` : null,
        cell.n != null ? `n = ${cell.n}` : null,
        cell.p != null ? `p = ${cell.p.toPrecision(3)}` : null,
      ].filter(Boolean).join("\n");
    }
    if (opts.delta && delta && delta.value != null) {
      const moved = excludesZero(delta);
      const chip = el("span", "mx-delta" + (moved ? " moved" : ""),
        `Δ ${signed(row.metric, delta.value)} vs ${delta.base}`);
      if (delta.ci_low != null) {
        chip.title = `[${fmtValue(row.metric, delta.ci_low)}, ${fmtValue(row.metric, delta.ci_high)}]` +
          (moved ? " — excludes 0" : " — includes 0");
      }
      td.append(chip);
    }
    return td;
  }
}

const excludesZero = (d) =>
  d && d.ci_low != null && d.ci_high != null && (d.ci_low > 0) === (d.ci_high > 0);

/* Which metrics are fractions of something, and so read better as percentages. Everything
 * else keeps its own scale — a correlation, an MAE and a 1-10 score are not percentages, and
 * showing one as a percentage would assert a unit the harness never claimed. The two nested
 * groups are named explicitly: `by_category · novelty` is a coverage rate and
 * `per_dimension · originality` a consistency rate, but neither leaf name says so. */
const AS_PERCENT = /rate|coverage|accuracy|_f1$|\bf1\b|consistency|by_category|per_dimension/i;

function fmtNumber(v) {
  const a = Math.abs(v);
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(2);
  return v.toFixed(3);
}

function fmtValue(metric, v) {
  if (v == null) return "—";
  return AS_PERCENT.test(metric) ? `${(v * 100).toFixed(1)}%` : fmtNumber(v);
}

function signed(metric, v) {
  const s = fmtValue(metric, v);
  return v > 0 ? "+" + s : s;
}

/* ── one experiment package ───────────────────────────────────────── */

async function renderExperiment(body, tab) {
  const state = route();
  const data = await api(`/api/experiments/${tab.package}`);
  body.replaceChildren();

  const runs = data.runs || [];
  const idx = Math.max(0, runs.findIndex((r) => r.run_id === state.run));
  const run = runs[idx];

  if (!runs.length) {
    body.append(el("p", "muted", data.message || "No runs on disk."));
  } else {
    body.append(runBar(runs, idx, run));
  }
  if (run && run.error) {
    body.append(el("p", "muted", run.error));
    return;
  }

  const docs = data.docs || { landings: [], collections: [] };
  // The landing document is *this run's* report. A run that wrote none says so rather than
  // opening a neighbouring run's report, which would put one run's provenance bar above
  // another run's numbers.
  const landing = run ? run.report : (docs.landings[0] || {}).path || null;
  const path = state.doc || landing;

  const rail = docBar(docs, run, path, landing);
  if (rail) body.append(rail);

  const docHost = el("div", "doc-host");
  body.append(docHost);
  if (path) {
    await renderDoc(docHost, path, landing);
  } else if (runs.length) {
    docHost.append(el("p", "muted",
      `Run ${run.run_id} wrote no report of its own — its numbers are in the comparison ` +
      `matrix and in the summary below.` + (docs.landings.length ? " Other reports for this package are above." : "")));
  }

  if (run && run.charts.length) body.append(chartGrid(run.charts));

  const vendors = await vendorCompare(tab.package);
  if (vendors) body.append(vendors);

  if (tab.arms && tab.arms.length) body.append(reviewBrowser(tab.arms));
  if (run && run.summary) {
    const d = el("details", "raw");
    d.append(el("summary", null, `run.json · summary${run.report ? "" : " — the artifact"}`));
    d.append(el("pre", null, JSON.stringify(run.summary, null, 2)));
    body.append(d);
  }
}

function runBar(runs, idx, run) {
  const bar = el("div", "runbar");
  if (runs.length > 1) {
    const sel = el("select");
    runs.forEach((r, i) => {
      const o = el("option", null, `${r.run_id}${r.n_papers != null ? ` · ${r.n_papers} papers` : ""}`);
      o.value = r.run_id;
      if (i === idx) o.selected = true;
      sel.append(o);
    });
    sel.addEventListener("change", () => nav({ run: sel.value, doc: null, sec: null }));
    bar.append("run ", sel);
  } else {
    bar.append(el("code", null, run.run_id));
    if (run.n_papers != null) bar.append(` · ${run.n_papers} papers`);
  }
  if (run.corpus) bar.append(` · corpus ${run.corpus}`);
  if (run.timestamp) bar.append(` · ${run.timestamp}`);
  if (run.git_sha) bar.append(` · ${run.git_sha}${run.git_dirty ? "-dirty" : ""}`);
  bar.append(el("code", "path", `experiments/results/${run.dir}/`));
  return bar;
}

/* The documents a package wrote: its landing reports, then the per-paper evidence behind
 * them. The evidence is one click from the report, but never in the way of it. */
function docBar(docs, run, active, landing) {
  const paths = new Map();
  if (run && run.report) paths.set(run.report, run.report.split("/").pop());
  for (const l of docs.landings) if (!paths.has(l.path)) paths.set(l.path, l.label);
  if (!paths.size && !docs.collections.length) return null;

  const box = el("div", "docbar");
  if (paths.size) {
    const row = el("div", "docbar-row");
    row.append(el("span", "docbar-label", "report"));
    for (const [path, label] of paths) {
      const b = el("button", path === active ? "on" : null, label);
      b.addEventListener("click", () => nav({ doc: path, sec: null }));
      row.append(b);
    }
    box.append(row);
  }

  for (const collection of docs.collections) {
    const row = el("div", "docbar-row");
    const label = el("span", "docbar-label", collection.name);
    label.title = collection.label;
    row.append(label);
    for (const doc of collection.docs) {
      const b = el("button", "stem" + (doc.path === active ? " on" : ""), doc.stem);
      b.addEventListener("click", () => nav({ doc: doc.path, sec: null }));
      row.append(b);
    }
    if (landing && collection.docs.some((d) => d.path === active)) {
      const back = el("button", "link back", "← back to the report");
      back.addEventListener("click", () => nav({ doc: null, sec: null }));
      row.append(back);
    }
    box.append(row);
  }
  return box;
}

/* A report as a landing page: what it found, then the evidence behind it on demand.
 *
 * The highlights and the section split come from the report itself — its own headline
 * bullets, its own callouts, its own `##` headings. Nothing is summarized here, because a
 * dashboard that writes its own summary of a report can contradict it. */
async function renderDoc(host, path, landing) {
  host.replaceChildren(el("p", "muted", "Loading…"));
  let doc;
  try {
    doc = await api(`/api/doc?path=${enc(path)}`);
  } catch (err) {
    return host.replaceChildren(el("p", "muted", err.message));
  }
  host.replaceChildren();

  const head = el("div", "doc-head");
  head.append(el("h3", null, doc.title));
  const src = el("div", "doc-src");
  if (doc.generated_by) src.append(el("code", null, doc.generated_by), " · ");
  src.append(el("code", null, `experiments/results/${doc.path}`));
  head.append(src);
  host.append(head);

  if (doc.lede_html) {
    const lede = el("div", "md doc-lede");
    lede.innerHTML = doc.lede_html;
    host.append(lede);
  }

  if (doc.highlights.length) {
    const band = el("div", "highlights");
    for (const h of doc.highlights) {
      const card = el("div", "hl " + h.kind);
      const text = el("div", "hl-text");
      text.innerHTML = h.html;
      card.append(text);
      if (h.section) {
        card.classList.add("clickable");
        card.addEventListener("click", () => openSection(h.section));
      }
      band.append(card);
    }
    host.append(band);
  }

  if (doc.sections.length > 1) {
    const toc = el("nav", "doc-toc");
    toc.append(el("span", "docbar-label", "sections"));
    for (const s of doc.sections) {
      const b = el("button", s.quiet ? "quiet" : null, s.title);
      b.addEventListener("click", () => openSection(s.id));
      toc.append(b);
    }
    host.append(toc);
  }

  // `toggle` fires asynchronously, so the initial open/closed state would otherwise land in
  // the URL as if the reader had clicked every result section on the way in.
  let settled = false;
  for (const s of doc.sections) {
    const box = el("details", "doc-sec" + (s.quiet ? " quiet" : ""));
    box.id = "sec-" + s.id;
    box.open = !s.quiet;
    const summary = el("summary");
    summary.append(el("span", "doc-sec-title", s.title));
    if (s.quiet) summary.append(el("span", "chip na", "method"));
    box.append(summary);
    const md = el("div", "md");
    md.innerHTML = s.html;
    box.append(md);
    box.addEventListener("toggle", () => { if (settled && box.open) mark({ sec: s.id }); });
    host.append(box);
  }
  setTimeout(() => { settled = true; }, 0);

  if (landing && path !== landing) {
    const back = el("button", "link doc-back", "← back to the report");
    back.addEventListener("click", () => nav({ doc: null, sec: null }));
    host.append(back);
  }
}

function openSection(id) {
  const box = $("sec-" + id);
  if (!box) return;
  box.open = true;
  box.scrollIntoView({ behavior: "smooth", block: "start" });
  mark({ sec: id });
}

function revealSection(id) {
  if (!id) return;
  const box = $("sec-" + id);
  if (box) { box.open = true; box.scrollIntoView({ block: "start" }); }
}

/* ── the same arm on different vendors ────────────────────────────── */

/* One row per paper, one column per vendor — the shape the question "does the model change
 * the review?" actually has. The paired Δ against the base vendor is the number that means
 * something: the two columns are the same paper under the same prompt, so the difference is
 * the model and nothing else. */
async function vendorCompare(pkg) {
  if (!pkg) return null;
  let data;
  try {
    data = await api(`/api/vendors/${pkg}`);
  } catch {
    return null;              // a package with no reviews at all
  }
  if (!data.vendors.length || !data.papers.length) return null;

  const box = el("section", "vendors");
  box.append(el("h3", "reviews-h", "The same arm, on different vendors"));

  const strip = el("div", "vendor-strip");
  for (const v of data.vendors) {
    const card = el("div", "vendor-card" + (v.vendor === data.base ? " base" : ""));
    const head = el("div", "vendor-name");
    head.append(v.vendor);
    if (v.vendor === data.base) head.append(el("span", "chip ref", "reference"));
    card.append(head);
    card.append(el("code", null, v.model || "—"));
    const stats = el("div", "vendor-stats");
    stats.append(
      stat(v.n, "reviews"),
      stat(v.mean_rating ?? "—", "mean rating"),
      stat(num(v.mean_words), "mean words"),
    );
    if (v.n_unparsed) stats.append(el("span", "chip miss", `${v.n_unparsed} unparsed`));
    card.append(stats, el("code", "path", `experiments/results/${v.dir}/`));
    strip.append(card);
  }
  box.append(strip);

  if (data.vendors.length < 2) {
    box.append(el("p", "muted",
      "Only one vendor has been run for this arm — run another with " +
      "`python -m experiments.v0_pipeline.run --vendor <name>` to fill the table."));
    return box;
  }

  const base = data.vendors.find((v) => v.vendor === data.base) || data.vendors[0];
  const others = data.vendors.filter((v) => v !== base);

  const table = el("table", "vendor-table");
  const hr = el("tr");
  hr.append(el("th", null, "paper"));
  for (const v of data.vendors) hr.append(el("th", v.vendor === base.vendor ? "ref" : null, v.vendor));
  // Named per vendor: with three or more columns, "Δ vs deepseek" repeated is ambiguous.
  for (const v of others) hr.append(el("th", null, `Δ ${v.vendor} − ${base.vendor}`));
  hr.append(el("th", null, "read"));
  const thead = el("thead");
  thead.append(hr);
  table.append(thead);

  const tbody = el("tbody");
  for (const paper of data.papers) {
    const tr = el("tr");
    tr.append(el("th", "mx-metric", paper.stem));
    for (const v of data.vendors) tr.append(vendorCell(paper.cells[v.vendor], v.vendor === base.vendor));
    for (const v of others) {
      const a = paper.cells[base.vendor], b = paper.cells[v.vendor];
      const td = el("td", "n");
      if (a && b && a.rating && b.rating) {
        const d = b.rating - a.rating;
        td.append(el("span", "mx-delta" + (d ? " moved" : ""), d > 0 ? `+${d}` : String(d)));
      } else {
        td.append(el("span", "muted", "—"));
      }
      tr.append(td);
    }
    const open = el("td");
    const button = el("button", "link", "side by side →");
    button.addEventListener("click", () => showSideBySide(box, paper, data.vendors));
    open.append(button);
    tr.append(open);
    tbody.append(tr);
  }
  table.append(tbody);

  const wrap = el("div", "mx-wrap");
  wrap.append(table);
  box.append(wrap);

  const reader = el("div", "vendor-reader");
  box.append(reader);
  const wanted = route().vp;
  const preselect = data.papers.find((p) => p.stem === wanted);
  if (preselect) setTimeout(() => showSideBySide(box, preselect, data.vendors), 0);

  return box;
}

function stat(value, label) {
  const s = el("span", "stat");
  s.append(el("b", null, String(value)), " " + label);
  return s;
}

function vendorCell(cell, isRef) {
  const td = el("td", isRef ? "ref" : null);
  if (!cell) {
    td.append(el("span", "muted", "—"));
    return td;
  }
  if (!cell.parsed) {
    td.append(el("span", "chip miss", "unparsed"));
    td.title = "The review did not match the Stage-9a format — often a truncated response.";
    return td;
  }
  td.append(el("span", "mx-val", cell.rating ? String(cell.rating) : "—"));
  if (cell.confidence) td.append(el("span", "mx-ci", `conf ${cell.confidence}`));
  td.append(el("span", "mx-ci", `${num(cell.words)} w · ${cell.n_strengths}S/${cell.n_weaknesses}W`));
  return td;
}

async function showSideBySide(box, paper, vendors) {
  mark({ vp: paper.stem });
  const reader = box.querySelector(".vendor-reader");
  reader.replaceChildren(el("p", "muted", `Loading paper ${paper.stem}…`));

  const present = vendors.filter((v) => paper.cells[v.vendor]);
  const loaded = await Promise.all(present.map(async (v) => {
    try {
      return [v, await api(`/api/review?path=${enc(paper.cells[v.vendor].path)}`)];
    } catch (err) {
      return [v, { html: `<p class="muted">${err.message}</p>` }];
    }
  }));

  reader.replaceChildren();
  const head = el("div", "vendor-reader-head");
  head.append(el("strong", null, `Paper ${paper.stem}`));
  const close = el("button", "link", "close");
  close.addEventListener("click", () => { reader.replaceChildren(); mark({ vp: null }); });
  head.append(close);
  reader.append(head);

  const cols = el("div", "vendor-cols");
  cols.style.gridTemplateColumns = `repeat(${loaded.length}, minmax(0, 1fr))`;
  for (const [v, doc] of loaded) {
    const col = el("div", "vendor-col");
    const label = el("div", "vendor-col-head");
    label.append(el("b", null, v.vendor), el("code", null, paper.cells[v.vendor].path.split("/")[1]));
    const md = el("div", "md");
    md.innerHTML = doc.html;
    col.append(label, md);
    cols.append(col);
  }
  reader.append(cols);
  reader.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* ── reviews, charts, arms ────────────────────────────────────────── */

/* Read the reviews an arm actually wrote: pick an arm, pick a paper, read it. */
function reviewBrowser(armIds) {
  const box = el("section", "reviews");
  box.append(el("h3", "reviews-h", "Reviews produced"));

  const picker = el("div", "rv-arms");
  const list = el("ul", "rv-list");
  const view = el("div", "rv-view");
  view.append(el("p", "muted", "Pick a paper to read its review."));

  const split = el("div", "rv-split");
  split.append(list, view);
  box.append(picker, split);

  async function loadArm(armId, button) {
    picker.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b === button));
    mark({ arm: armId });
    list.replaceChildren(el("li", "muted", "Loading…"));
    view.replaceChildren(el("p", "muted", "Pick a paper to read its review."));
    let data;
    try {
      data = await api(`/api/arms/${encodeURIComponent(armId)}/reviews`);
    } catch (err) {
      return list.replaceChildren(el("li", "muted", err.message));
    }
    if (!data.papers.length) {
      return list.replaceChildren(el("li", "muted", data.message || "No review files."));
    }
    list.replaceChildren();
    const wanted = route().rev;
    for (const p of data.papers) {
      const li = el("li", null, p.stem);
      li.append(el("span", "sec-size", `${p.size_kb} KB`));
      li.addEventListener("click", () => select(li, armId, p));
      list.append(li);
      if (p.stem === wanted) setTimeout(() => select(li, armId, p), 0);
    }
  }

  function select(li, armId, paper) {
    list.querySelectorAll("li").forEach((x) => x.classList.remove("active"));
    li.classList.add("active");
    mark({ arm: armId, rev: paper.stem });
    showReview(armId, paper, paper.default);
  }

  async function showReview(armId, paper, format) {
    view.replaceChildren(el("p", "muted", "Loading…"));
    const formats = Object.keys(paper.formats);
    try {
      const r = await api(
        `/api/arms/${encodeURIComponent(armId)}/reviews/${encodeURIComponent(paper.formats[format])}`);
      view.replaceChildren();
      if (formats.length > 1) {
        const toggle = el("div", "rv-formats");
        for (const f of formats) {
          const b = el("button", f === format ? "on" : null, f);
          b.addEventListener("click", () => showReview(armId, paper, f));
          toggle.append(b);
        }
        view.append(toggle);
      }
      view.append(renderReview(r));
    } catch (err) {
      view.replaceChildren(el("p", "muted", err.message));
    }
  }

  const wanted = route().arm;
  const start = armIds.includes(wanted) ? wanted : armIds[0];
  armIds.forEach((armId) => {
    const b = el("button", null, armId);
    b.addEventListener("click", () => loadArm(armId, b));
    picker.append(b);
    if (armId === start) setTimeout(() => loadArm(armId, b), 0);
  });

  return box;
}

/* Structured reviews carry a rating and per-dimension scores; prose ones are markdown. */
function renderReview(r) {
  if (r.format === "markdown") {
    const md = el("div", "md");
    md.innerHTML = r.html;
    return md;
  }
  if (r.format === "text") return el("pre", "review-raw", r.text);

  const wrap = el("div");
  const d = r.data || {};
  const headline = [
    ["rating", d.rating], ["confidence", d.confidence], ["decision", d.decision],
  ].filter(([, v]) => v != null);
  if (headline.length) {
    const meta = el("div", "meta");
    for (const [k, v] of headline) {
      const s = el("span", "stat");
      s.append(el("b", null, String(v)), " " + k);
      meta.append(s);
    }
    wrap.append(meta);
  }
  for (const [key, value] of Object.entries(d)) {
    if (value == null || headline.some(([k]) => k === key)) continue;
    wrap.append(el("h4", "rv-key", key.replace(/_/g, " ")));
    wrap.append(
      typeof value === "string"
        ? el("p", "rv-text", value)
        : el("pre", "review-raw", JSON.stringify(value, null, 2))
    );
  }
  return wrap;
}

function chartGrid(charts) {
  const grid = el("div", "charts");
  for (const c of charts) {
    const fig = el("figure", "chart");
    const img = el("img");
    img.src = `/api/asset?path=${enc(c.path)}`;
    img.alt = c.name;
    img.loading = "lazy";
    img.addEventListener("click", () => lightbox(img.src));
    fig.append(img, el("figcaption", null, c.name));
    grid.append(fig);
  }
  return grid;
}

function lightbox(src) {
  const box = el("div", "lightbox");
  const img = el("img");
  img.src = src;
  box.append(img);
  box.addEventListener("click", () => box.remove());
  document.body.append(box);
}

async function renderArms(body) {
  const data = await api("/api/arms");
  body.replaceChildren();

  if (window.__matrix) body.append(el("pre", "matrix", window.__matrix));
  if (window.__problems && window.__problems.length) {
    const warn = el("div", "notes");
    warn.append(...window.__problems.map((p) => el("p", null, p)));
    body.append(warn);
  }

  const table = el("table", "arms");
  const head = el("tr");
  ["arm", "from", "slot", "reviews", "what it is"].forEach((h) => head.append(el("th", null, h)));
  const thead = el("thead");
  thead.append(head);
  table.append(thead);

  const tbody = el("tbody");
  for (const a of data.arms) {
    const tr = el("tr", a.available ? "" : "off");

    const first = el("td");
    first.append(el("div", null, a.label));
    first.append(el("code", null, a.arm_id));
    if (a.arm_id === data.base_arm) first.append(" ", el("span", "chip ref", "baseline"));
    if (a.is_reference && a.arm_id !== data.base_arm) first.append(" ", el("span", "chip ref", "ceiling"));
    tr.append(first);

    tr.append(el("td", null, a.origin));
    tr.append(el("td", null, a.is_reference ? "reference" : `${a.slot} ${a.slot_title}`));

    const n = el("td", "n");
    n.append(a.available ? String(a.n_reviews) : el("span", "chip warn", "not run"));
    tr.append(n);

    tr.append(el("td", "desc", a.description));
    tbody.append(tr);
  }
  table.append(tbody);
  body.append(table);

  const readable = data.arms.filter((a) => a.available && a.n_reviews > 0).map((a) => a.arm_id);
  if (readable.length) body.append(reviewBrowser(readable));
}

/* ── freshness: the results directory is written by something else ── */

/* The server re-reads the directory on every request and caches nothing, so a browser
 * reload is all it takes to pick up a new run. The only thing the page adds is *noticing*:
 * an open tab is told when the directory changed underneath it, and reloads on the spot. */
let VERSION = null;

async function checkVersion() {
  try {
    const res = await fetch("/api/version");
    const v = await res.json();
    if (VERSION && v.token !== VERSION) $("fresh-pill").classList.remove("hidden");
    VERSION = VERSION || v.token;
    $("topbar-note").textContent = `${v.files} result files · reading experiments/results/`;
  } catch { /* the server went away; the next tick will notice it came back */ }
}

$("fresh-pill").addEventListener("click", () => location.reload());

/* ── boot ─────────────────────────────────────────────────────────── */

let LAST = {};

/* Only a change of *view* re-renders. Position keys (`sec`, `arm`, `rev`) are written with
 * replaceState and handled where they are used, so reading a review does not rebuild the
 * page underneath it. */
function onRoute() {
  const s = route();
  applyRail();
  const changed = ["tab", "run", "doc", "view"].some((k) => s[k] !== LAST[k]);
  LAST = s;
  if (changed) renderTab();
}

window.addEventListener("hashchange", onRoute);

(async function boot() {
  applyRail();
  try {
    renderPrior(await api("/api/prior-work"));
  } catch (err) {
    setStatus($("status-prior"), err.message, "err");
  }
  try {
    await loadTabs();
    LAST = route();
    await renderTab();
  } catch (err) {
    $("tab-body").replaceChildren(el("p", "muted", err.message));
  }
  await checkVersion();
  setInterval(checkVersion, 20000);
})();
