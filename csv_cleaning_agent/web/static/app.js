// Front end for the CSV cleaning agent. Plain JavaScript, no build step.
// All values from files are inserted with textContent, never as HTML.
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
};

let config = { needs_token: false, max_mb: 200, ttl_hours: 6, llm_providers: [] };
let currentJob = null;
let pollTimer = null;

// ---------- API ----------
function token() { return sessionStorage.getItem("csvclean-token") || ""; }
function withToken(url) {
  const t = token();
  return t ? `${url}${url.includes("?") ? "&" : "?"}token=${encodeURIComponent(t)}` : url;
}
async function api(path, options = {}) {
  const headers = options.headers || {};
  if (token()) headers.Authorization = `Bearer ${token()}`;
  const res = await fetch(path, { ...options, headers });
  let body = null;
  try { body = await res.json(); } catch { /* not JSON */ }
  if (!res.ok) throw new Error((body && (body.error || body.detail)) || `Request failed (${res.status})`);
  return body;
}

// ---------- page state ----------
function showError(msg) {
  const box = $("#error");
  box.textContent = msg;
  box.hidden = !msg;
  if (msg) box.scrollIntoView({ behavior: "smooth", block: "center" });
}
function show(panel) {
  for (const p of ["upload", "progress", "review", "results"]) $(`#panel-${p}`).hidden = p !== panel;
  document.body.classList.toggle("is-working", panel !== "upload");
  // While working, keep the stepper on the step that was last shown.
  if (panel === "progress") return;
  const order = ["upload", "review", "download"];
  const current = panel === "results" ? "download" : panel;
  $$(".stepper li").forEach((li) => {
    li.classList.toggle("is-current", li.dataset.step === current);
    li.classList.toggle("is-done", order.indexOf(li.dataset.step) < order.indexOf(current));
  });
}
function setMode(mode) {
  $("#mode-clean").hidden = mode !== "clean";
  $("#mode-apply").hidden = mode !== "apply";
  $$("button.mode").forEach((b) => {
    const on = b.dataset.mode === mode;
    b.classList.toggle("is-current", on);
    b.setAttribute("aria-pressed", on);
  });
  showError("");
}

// ---------- upload ----------
function chosenFile() { return $("#file").files[0] || null; }
function updateChosen() {
  const f = chosenFile();
  $("#chosen").textContent = f ? `${f.name} (${(f.size / 1024 / 1024).toFixed(1)} MB)` : "";
  $("#start").disabled = !f;
}

async function startClean(event) {
  event.preventDefault();
  const f = chosenFile();
  if (!f) return;
  if (f.size > config.max_mb * 1024 * 1024) {
    showError(`That file is ${(f.size / 1024 / 1024).toFixed(0)} MB. This server accepts up to ${config.max_mb} MB.`);
    return;
  }
  const form = new FormData();
  form.append("file", f);
  form.append("planner", $("input[name=planner]:checked").value);
  form.append("model", $("#model").value);
  form.append("region", $("#region").value);
  form.append("private", $("#private").checked);
  form.append("hide", $("#hide").value);
  form.append("auto", $("#auto").checked);
  await launch(() => api("/api/jobs", { method: "POST", body: form }), "Uploading…");
}

async function launch(request, message) {
  showError("");
  show("progress");
  $("#progress-text").textContent = message;
  try {
    currentJob = await request();
    poll();
  } catch (e) {
    show("upload");
    showError(e.message);
  }
}

const progressMessages = [
  "Reading the file and checking each column…",
  "Planning the cleaning steps…",
  "Applying the steps and checking the result…",
];
function poll() {
  clearTimeout(pollTimer);
  let tick = 0;
  const step = async () => {
    try {
      currentJob = await api(`/api/jobs/${currentJob.id}`);
    } catch (e) {
      show("upload");
      showError(e.message);
      return;
    }
    const s = currentJob.status;
    if (s === "queued" || s === "running") {
      $("#progress-text").textContent = progressMessages[Math.min(Math.floor(tick / 3), 2)];
      tick += 1;
      pollTimer = setTimeout(step, 700);
    } else if (s === "needs_review") {
      renderReview(currentJob);
    } else if (s === "done") {
      renderResults(currentJob, $("#panel-results"));
      show("results");
    } else {
      show("upload");
      showError(`Cleaning failed: ${currentJob.error || "unknown error"}`);
    }
  };
  step();
}

// ---------- review ----------
function renderReview(job) {
  const container = $("#review-items");
  container.replaceChildren();
  for (const item of job.review_items) {
    const section = el("div", { class: "review-item", "data-step": item.step });
    section.append(el("h3", { text: `Step ${item.step}: ${item.description}` }));
    const note = item.note.charAt(0).toUpperCase() + item.note.slice(1);
    section.append(el("p", { class: "why", text: item.reason ? `${note}. ${item.reason}` : `${note}.` }));
    const risky = (item.pairs || []).filter((p) => p.needs_review);
    if (risky.length) {
      const table = el("table", { class: "merges" });
      const tbody = el("tbody");
      for (const p of risky) {
        const id = `pair-${item.step}-${p.index}`;
        const box = el("input", { type: "checkbox", id, "data-index": p.index });
        box.checked = true;
        const row = el("tr", {},
          el("td", {}, el("label", { for: id }, box, el("span", { class: "visually-hidden", text: `Apply ${p.from} to ${p.to}` }))),
          el("td", {}, el("del", { text: p.from }), el("ins", { text: p.to })));
        box.addEventListener("change", () => row.classList.toggle("is-off", !box.checked));
        tbody.append(row);
      }
      table.append(tbody);
      section.append(table);
    } else {
      const id = `step-${item.step}`;
      const box = el("input", { type: "checkbox", id, "data-whole": "1" });
      box.checked = true;
      section.append(el("label", { class: "choice", for: id }, box, document.createTextNode("Apply this step")));
    }
    container.append(section);
  }
  show("review");
}

async function sendReview(decision) {
  await launch(() => api(`/api/jobs/${currentJob.id}/review`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(decision),
  }), "Applying your choices…");
}

function collectReview(event) {
  event.preventDefault();
  const steps = {};
  for (const section of $$(".review-item")) {
    const step = section.dataset.step;
    const whole = $("input[data-whole]", section);
    if (whole) {
      if (!whole.checked) steps[step] = "reject";
      continue;
    }
    const boxes = $$("input[data-index]", section);
    const off = boxes.filter((b) => !b.checked).map((b) => Number(b.dataset.index));
    if (off.length === boxes.length) steps[step] = "reject";
    else if (off.length) steps[step] = { reject_pairs: off };
  }
  sendReview({ steps });
}

// ---------- results ----------
const fmt = (n) => Number(n).toLocaleString();

function summaryLine(job) {
  const s = job.summary;
  const failed = job.checks.filter((c) => !c.passed && c.severity === "error").length;
  const p = el("p", { class: "summary" });
  const part = (text, strong) => p.append(strong ? el("b", { text }) : document.createTextNode(text));
  part(fmt(s.rows_in), true); part(" rows in, ");
  part(fmt(s.rows_out), true); part(" out. ");
  part(s.rows_rejected ? `${fmt(s.rows_rejected)} removed. ` : "None removed. ");
  part(s.cells_with_issues ? `${fmt(s.cells_with_issues)} values couldn't be converted and are now blank. `
    : "Every value converted. ");
  part(`${job.checks.length - failed} of ${job.checks.length} checks passed.`);
  return p;
}

function cellContent(cell) {
  const after = cell.after == null ? "" : String(cell.after);
  const frag = document.createDocumentFragment();
  if (!cell.changed) { frag.append(document.createTextNode(after)); return frag; }
  if (cell.before != null && cell.before !== "") {
    // Make invisible differences visible: leading, trailing and doubled spaces show as dots.
    const shown = cell.before.trim() === after || /^\s|\s$|\s{2,}/.test(cell.before)
      ? cell.before.replace(/^\s+|\s+$|\s{2,}/g, (m) => "·".repeat(m.length)) : cell.before;
    frag.append(el("del", { text: shown, title: JSON.stringify(cell.before) }));
  }
  frag.append(after === "" ? el("ins", { class: "blank", text: "blank" }) : el("ins", { text: after }));
  return frag;
}

function changesPanel(job) {
  const ch = job.changes;
  const wrap = document.createDocumentFragment();
  wrap.append(el("p", { class: "hint", text:
    `First ${ch.rows.length} rows. Red is what the file had, blue is what it has now. ` +
    `${fmt(ch.changed_cells)} cells changed in these rows.` }));
  const thead = el("tr", {}, el("th", { class: "rownum", text: "Row" }));
  for (const c of ch.columns) {
    const th = el("th", { text: c.name });
    if (c.original !== c.name) th.append(el("small", { text: `was "${c.original}"` }));
    thead.append(th);
  }
  const tbody = el("tbody");
  for (const r of ch.rows) {
    const tr = el("tr", {}, el("td", { class: "rownum", text: r.row }));
    for (const cell of r.cells) {
      const td = el("td", cell.changed ? { class: "changed" } : {});
      td.append(cellContent(cell));
      tr.append(td);
    }
    tbody.append(tr);
  }
  wrap.append(el("div", { class: "scroller" }, el("table", { class: "grid" }, el("thead", {}, thead), tbody)));
  return wrap;
}

function plainTable(data, emptyText) {
  if (!data.total) return el("p", { class: "hint", text: emptyText });
  const head = el("tr");
  data.columns.forEach((c) => head.append(el("th", { text: c })));
  const tbody = el("tbody");
  for (const row of data.rows) {
    const tr = el("tr");
    row.forEach((v) => tr.append(el("td", { text: v == null ? "" : String(v) })));
    tbody.append(tr);
  }
  const frag = document.createDocumentFragment();
  if (data.total > data.rows.length) {
    frag.append(el("p", { class: "hint", text: `Showing ${data.rows.length} of ${fmt(data.total)}. The download has them all.` }));
  }
  frag.append(el("div", { class: "scroller" }, el("table", { class: "grid" }, el("thead", {}, head), tbody)));
  return frag;
}

function checksPanel(job) {
  if (!job.checks.length) return el("p", { class: "hint", text: "This recipe has no checks." });
  const ul = el("ul", { class: "checks" });
  for (const c of job.checks) {
    const kind = c.passed ? "pass" : c.severity === "error" ? "fail" : "warn";
    const detail = c.passed && c.detail === "ok" ? "" : `: ${c.detail}`;
    ul.append(el("li", { class: kind }, el("b", { text: c.name }), document.createTextNode(detail)));
  }
  return ul;
}

function stepsPanel(job) {
  const data = {
    columns: ["Step", "What", "Why", "Changed", "Not converted", "Removed", "Flagged"],
    rows: job.steps.map((s) => [s.step, s.description + (s.error ? ` (error: ${s.error})` : s.skipped ? ` (skipped: ${s.skipped})` : ""),
      s.reason, s.cells_changed, s.failures, s.rows_dropped, s.flagged]),
    total: job.steps.length,
  };
  return plainTable(data, "No steps.");
}

function renderResults(job, target) {
  const frag = $("#results-template").content.cloneNode(true);
  target.replaceChildren(frag);
  $(".summary", target).replaceWith(summaryLine(job));

  for (const a of $$("[data-file]", target)) {
    const url = job.files[a.dataset.file];
    if (url) a.href = withToken(url); else a.remove();
  }
  const notes = $(".notes", target);
  for (const n of [...(job.notes || []), ...(job.summary.warnings || [])]) notes.append(el("p", { text: n }));

  const panels = {
    changes: () => changesPanel(job),
    checks: () => checksPanel(job),
    steps: () => stepsPanel(job),
    issues: () => plainTable(job.issues, "Every value converted."),
    rejected: () => plainTable(job.rejected, "No rows were removed."),
    recipe: () => {
      const f = document.createDocumentFragment();
      f.append(el("p", { class: "hint", text: "Download this and use \"Apply a saved recipe\" (or csv-clean apply) on next month's file." }));
      f.append(el("pre", { class: "recipe", text: job.recipe_yaml }));
      return f;
    },
  };
  for (const [name, build] of Object.entries(panels)) $(`[data-panel="${name}"]`, target).append(build());

  $$(".tabs button", target).forEach((btn) => btn.addEventListener("click", () => {
    $$(".tabs button", target).forEach((b) => b.setAttribute("aria-selected", b === btn));
    $$("[data-panel]", target).forEach((p) => { p.hidden = p.dataset.panel !== btn.dataset.tab; });
  }));
  const again = $(".start-over", target);
  if (again) again.addEventListener("click", resetClean);
}

function resetClean() {
  clearTimeout(pollTimer);
  currentJob = null;
  $("#file").value = "";
  updateChosen();
  show("upload");
  showError("");
  window.scrollTo({ top: 0 });
}

// ---------- apply a saved recipe ----------
async function applyRecipe(event) {
  event.preventDefault();
  showError("");
  const form = new FormData();
  form.append("recipe", $("#apply-recipe").files[0]);
  form.append("file", $("#apply-file").files[0]);
  form.append("allow_missing_columns", $("#apply-missing").checked);
  const target = $("#apply-results");
  const button = $("#apply-form button[type=submit]");
  button.disabled = true;
  button.textContent = "Applying…";
  try {
    const job = await api("/api/apply", { method: "POST", body: form });
    renderResults(job, target);
    $(".again", target)?.remove();
    target.hidden = false;
    target.scrollIntoView({ behavior: "smooth" });
  } catch (e) {
    showError(e.message);
  } finally {
    button.disabled = false;
    button.textContent = "Apply recipe";
  }
}

// ---------- wiring ----------
async function init() {
  try { config = await api("/api/config"); } catch { /* use defaults */ }
  if (config.needs_token) {
    $("#token-box").hidden = false;
    $("#token").value = token();
    $("#token").addEventListener("input", (e) => sessionStorage.setItem("csvclean-token", e.target.value.trim()));
  }
  $("#foot-text").textContent =
    `Files stay on this server and are deleted after ${config.ttl_hours} hours. Largest upload: ${config.max_mb} MB.`;
  $("#providers").textContent = config.llm_providers.length
    ? `Installed here: ${config.llm_providers.join(", ")}. Write it as provider:model.`
    : "No AI providers are installed on this server. Install one, e.g. pip install \"csv-cleaning-agent[openai]\".";

  $$("button.mode").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  $$("input[name=planner]").forEach((r) => r.addEventListener("change", () => {
    $("#model-field").hidden = $("input[name=planner]:checked").value !== "llm";
  }));

  const drop = $("#drop");
  $("#file").addEventListener("change", updateChosen);
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("is-over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("is-over")));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    if (e.dataTransfer.files.length) { $("#file").files = e.dataTransfer.files; updateChosen(); }
  });

  $("#upload-form").addEventListener("submit", startClean);
  $("#sample").addEventListener("click", () =>
    launch(() => api(`/api/jobs/sample?auto=${$("#auto").checked}`, { method: "POST" }), "Making a messy sample file…"));
  $("#review-form").addEventListener("submit", collectReview);
  $("#reject-all").addEventListener("click", () => sendReview("reject"));
  $("#apply-form").addEventListener("submit", applyRecipe);
}

init();
