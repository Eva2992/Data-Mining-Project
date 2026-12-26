// Front-end logic for the Decision Tree Churn Predictor.
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const LANG_META = {
  python: { icon: "Py", name: "Python" },
  java: { icon: "☕", name: "Java" },
  cpp: { icon: "C++", name: "C++" },
};
const FEATURES = ["Age", "Gender", "City", "Category", "Qty", "UnitPrice",
  "DiscountPct", "Payment", "DeliveryDays", "Rating", "Returned"];
const NUMERIC = new Set(["Age", "Qty", "UnitPrice", "DiscountPct", "DeliveryDays", "Rating"]);
const WEKA_REFERENCE_TREE = {
  feature: "Returned",
  leftLabel: "≤ 1.5",
  rightLabel: "> 1.5",
  left: {
    feature: "Rating",
    leftLabel: "≤ 2",
    rightLabel: "> 2",
    left: {
      feature: "Gender",
      leftLabel: "≤ 1",
      rightLabel: "> 1",
      left: { leaf: true, output: "Yes (4.0)" },
      right: {
        feature: "DeliveryDays",
        leftLabel: "≤ 5",
        rightLabel: "> 5",
        left: {
          feature: "DeliveryDays",
          leftLabel: "≤ 5",
          rightLabel: "> 5",
          left: { leaf: true, output: "Yes (2.0)" },
          right: { leaf: true, output: "No (0.0/1.0)" },
        },
        right: { leaf: true, output: "No (2.0)" },
      },
    },
    right: { leaf: true, output: "No (44.0/3.0)" },
  },
  right: { leaf: true, output: "Yes (11.0)" },
};
const WEKA_GUESS_CONFUSION = { tn: 8, fp: 2, fn: 2, tp: 2 };
const WEKA_GUESS_METRICS = (() => {
  const { tn, fp, fn, tp } = WEKA_GUESS_CONFUSION;
  const total = tn + fp + fn + tp;
  const precision = tp / (tp + fp);
  const recall = tp / (tp + fn);
  return {
    accuracy: (tn + tp) / total,
    precision,
    recall,
    f1: 2 * precision * recall / (precision + recall),
  };
})();

let languages = {};
let selectedLang = null;
let dataset = null;
let datasetPage = 1;

const pct = (v) => (v * 100).toFixed(1) + "%";
const fmtNum = (v) => (Number.isInteger(v) ? v : +v.toFixed(2));
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ------------------------------------------------------------------ tabs --
function activateTab(tab) {
  $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === tab));
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + tab));
  if (tab === "source" && !$("#sourceCode").textContent) loadSource("python");
}

$$(".tab").forEach((b) => b.addEventListener("click", () => {
  activateTab(b.dataset.tab);
}));
$$("[data-back-to-run]").forEach((b) => b.addEventListener("click", () => activateTab("run")));

// ---------------------------------------------------------------- params --
function params() {
  return {
    max_depth: +$("#maxDepth").value,
    min_samples: +$("#minSamples").value,
    test_ratio: +$("#testRatio").value,
    seed: +$("#seed").value || 0,
  };
}
const bindOut = (inp, out, f = (v) => v) => {
  const u = () => ($(out).textContent = f($(inp).value));
  $(inp).addEventListener("input", u); u();
};
bindOut("#maxDepth", "#depthOut");
bindOut("#minSamples", "#minOut");
bindOut("#testRatio", "#ratioOut", (v) => Math.round(v * 100) + "%");

// --------------------------------------------------------------- console --
function log(html) {
  const c = $("#console");
  if (c.dataset.fresh !== "no") { c.innerHTML = ""; c.dataset.fresh = "no"; }
  c.innerHTML += html + "\n";
  c.scrollTop = c.scrollHeight;
}
$("#clearConsole").addEventListener("click", () => ($("#console").innerHTML = ""));

// ------------------------------------------------------------- languages --
async function loadLanguages() {
  const response = await fetch("/api/languages");
  if (!response.ok) throw new Error(`Language request failed (${response.status})`);
  languages = await response.json();
  const grid = $("#langGrid");
  grid.innerHTML = "";
  const sel = $("#predictLang");
  sel.innerHTML = "";
  const settingsLang = $("#settingsLanguage");
  settingsLang.innerHTML = "";
  for (const key of ["python", "java", "cpp"]) {
    const info = languages[key];
    if (!info) continue;
    const el = document.createElement("button");
    el.type = "button";
    el.className = "lang" + (info.available ? "" : " unavailable");
    el.dataset.lang = key;
    el.title = info.available ? info.source : info.hint;
    el.setAttribute("aria-pressed", "false");
    el.innerHTML = `<div class="icon">${LANG_META[key].icon}</div>
      <div class="name">${info.name}</div>
      <div class="ver">${esc(info.version || info.hint || "")}</div>
      <span class="badge ${info.available ? "ok" : "missing"}">${info.available ? "available" : "not installed"}</span>`;
    el.addEventListener("click", () => selectLanguage(key));
    grid.appendChild(el);
    sel.innerHTML += `<option value="${key}" ${info.available ? "" : "disabled"}>${info.name}</option>`;
    const option = document.createElement("option");
    option.value = key;
    option.textContent = info.name + (info.available ? "" : " (not installed)");
    settingsLang.appendChild(option);
  }
  const compareSelect = $("#wekaCompareLanguage");
  compareSelect.innerHTML = "";
  for (const key of ["python", "java", "cpp"]) {
    const info = languages[key];
    if (!info) continue;
    const option = document.createElement("option");
    option.value = key;
    option.textContent = info.name + (info.available ? "" : " (not installed)");
    option.disabled = !info.available;
    compareSelect.appendChild(option);
  }
}

function selectLanguage(lang) {
  selectedLang = lang;
  $("#settingsLanguage").value = lang;
  const pairSelect = $("#pairCompareLanguage");
  pairSelect.innerHTML = `<option value="">Choose another language</option>`;
  for (const key of ["python", "java", "cpp"]) {
    if (key === lang || !languages[key]?.available) continue;
    const option = document.createElement("option");
    option.value = key;
    option.textContent = languages[key].name;
    pairSelect.appendChild(option);
  }
  $("#pairCompareOut").innerHTML = "";
  $("#pairCompareStatus").textContent = "Choose a language, then click Run Comparison.";
  $("#pairCompareBtn").disabled = true;
  $$(".lang").forEach((el) => {
    const selected = el.dataset.lang === lang;
    el.classList.toggle("selected", selected);
    el.setAttribute("aria-pressed", String(selected));
  });
  $("#selectedLanguage").textContent = languages[lang].name;
  $("#languageStep").classList.add("hidden");
  $("#settingsStep").classList.remove("hidden");
  $("#consolePanel").classList.add("hidden");
  $("#results").classList.add("hidden");
  $("#runBtn").disabled = !languages[lang].available;
  $("#runBtn").textContent = `▶ Run ${languages[lang].name} Decision Tree`;
  if (!languages[lang].available) {
    log(`<span class="err">✘ ${esc(languages[lang].name)} is not available. ${esc(languages[lang].hint || "Install its compiler/runtime and restart the server.")}</span>`);
    $("#consolePanel").classList.remove("hidden");
  }
}

$("#settingsLanguage").addEventListener("change", (event) => selectLanguage(event.target.value));
$("#settingsBackBtn").addEventListener("click", () => {
  $("#settingsStep").classList.add("hidden");
  $("#languageStep").classList.remove("hidden");
});

// ------------------------------------------------------------------- run --
async function runLang(lang, extra = {}) {
  const name = languages[lang]?.name || lang;
  $("#consolePanel").classList.remove("hidden");
  log(`<span class="dim">────────── ${name} ──────────</span>`);
  const res = await fetch("/api/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ language: lang, ...params(), ...extra }),
  });
  const data = await res.json();
  if (data.compile) {
    if (data.compile.skipped) log(`<span class="dim">[compile] ${data.compile.message}</span>`);
    else {
      log(`<span class="cmd">$ ${esc(data.compile.command)}</span>`);
      if (data.compile.output) log(esc(data.compile.output));
      log(data.compile.ok ? `<span class="ok">✔ compiled in ${data.compile.ms.toFixed(0)} ms</span>`
        : `<span class="err">✘ compilation failed</span>`);
    }
  }
  if (data.command) log(`<span class="cmd">$ ${esc(data.command)}</span>`);
  if (data.stderr) log(`<span class="err">${esc(data.stderr)}</span>`);
  if (data.ok) {
    const r = data.result;
    log(`<span class="ok">✔ ${name}: accuracy ${pct(r.metrics.accuracy)}, depth ${r.tree_depth}, ${r.leaves} leaves — ` +
      `algorithm ${r.elapsed_ms.toFixed(2)} ms, process ${data.wall_ms.toFixed(0)} ms</span>`);
  } else {
    log(`<span class="err">✘ ${esc(data.error || "Unknown error")}</span>`);
  }
  return data;
}

async function withBusy(btns, fn) {
  btns.forEach((b) => (b.disabled = true));
  try { await fn(); } catch (e) { log(`<span class="err">✘ ${esc(e.message)}</span>`); }
  finally { btns.forEach((b) => (b.disabled = false)); }
}

$("#runBtn").addEventListener("click", () => withBusy([$("#runBtn")], async () => {
  if (!selectedLang) return;
  if (!languages[selectedLang]?.available) {
    log(`<span class="err">✘ ${languages[selectedLang].name} is not installed. ${esc(languages[selectedLang].hint)}</span>`);
    return;
  }
  const data = await runLang(selectedLang);
  if (data.ok) showResults(data);
}));

$("#pairCompareLanguage").addEventListener("change", (event) => {
  const otherLang = event.target.value;
  $("#pairCompareOut").innerHTML = "";
  if (!otherLang) {
    $("#pairCompareStatus").textContent = "";
    $("#pairCompareBtn").disabled = true;
    return;
  }
  $("#pairCompareBtn").disabled = false;
  $("#pairCompareStatus").textContent = `Ready to compare ${languages[selectedLang].name} with ${languages[otherLang].name}.`;
});

$("#pairCompareBtn").addEventListener("click", () => withBusy([$("#pairCompareBtn"), $("#pairCompareLanguage")], async () => {
  const otherLang = $("#pairCompareLanguage").value;
  if (!selectedLang || !otherLang || !languages[otherLang]?.available) {
    $("#pairCompareStatus").textContent = "Select another available language to compare.";
    return;
  }
  $("#pairCompareStatus").textContent = `Training ${languages[selectedLang].name} and ${languages[otherLang].name}…`;
  $("#pairCompareOut").innerHTML = "";
  const first = await runLang(selectedLang);
  if (!first.ok) {
    $("#pairCompareStatus").textContent = `${languages[selectedLang].name} could not be run.`;
    $("#pairCompareOut").innerHTML = `<div class="error-box">${esc(first.error || "Unknown model error")}</div>`;
    return;
  }
  const second = await runLang(otherLang);
  if (!second.ok) {
    $("#pairCompareStatus").textContent = `${languages[otherLang].name} could not be run.`;
    $("#pairCompareOut").innerHTML = `<div class="error-box">${esc(second.error || "Unknown model error")}</div>`;
    return;
  }
  renderLanguagePair(first.result, second.result);
  $("#pairCompareStatus").textContent = `${first.result.language} and ${second.result.language} comparison complete.`;
}));

async function runAll(extra) {
  const out = [];
  for (const lang of Object.keys(languages)) {
    if (!languages[lang].available) {
      log(`<span class="err">⚠ ${languages[lang].name} skipped — ${esc(languages[lang].hint)}</span>`);
      out.push({ lang, data: { ok: false, error: "Not installed. " + languages[lang].hint } });
      continue;
    }
    out.push({ lang, data: await runLang(lang, extra) });
  }
  return out;
}

// --------------------------------------------------------------- results --
function showResults(data) {
  const r = data.result;
  $("#results").classList.remove("hidden");
  $("#resLang").textContent = r.language;
  $("#resMeta").textContent = `evaluation train ${r.train_size} · test ${r.test_size} · displayed tree ${r.tree_training_size || r.train_size} rows · depth ${r.tree_depth} · ${r.leaves} leaves · ${r.elapsed_ms.toFixed(2)} ms`;
  $("#treeNote").textContent = r.tree_scope === "full_dataset"
    ? `Python Colab-compatible tree trained on all ${r.tree_training_size} dataset rows. Accuracy and confusion metrics below are still measured on the holdout split. Left branch = condition true; right branch = false.`
    : "Left branch = condition true, right branch = false. Leaf colour shows the predicted class.";

  const m = [["Holdout accuracy", r.metrics.accuracy], ["Precision", r.metrics.precision], ["Recall", r.metrics.recall],
    ["F1 score", r.metrics.f1], ["Train accuracy", r.train_accuracy]];
  $("#metrics").innerHTML = m.map(([l, v]) => `<div class="metric"><div class="label">${l}</div>
    <div class="value">${pct(v)}</div><div class="bar"><span style="width:${v * 100}%"></span></div></div>`).join("");

  const c = r.confusion;
  const falsePositiveRate = c.fp + c.tn ? c.fp / (c.fp + c.tn) : 0;
  const specificity = c.fp + c.tn ? c.tn / (c.fp + c.tn) : 0;
  $("#confusion").innerHTML = `<div class="cm">
    <div></div><div class="h">Predicted: No</div><div class="h">Predicted: Yes</div>
    <div class="h">Actual: No</div><div class="cell good">${c.tn}<small>True Negative</small></div><div class="cell bad">${c.fp}<small>False Positive</small></div>
    <div class="h">Actual: Yes</div><div class="cell bad">${c.fn}<small>False Negative</small></div><div class="cell good">${c.tp}<small>True Positive</small></div>
  </div><p class="muted small">False positive rate: ${pct(falsePositiveRate)} · Specificity: ${pct(specificity)}</p>`;

  const imp = Object.entries(r.feature_importance).sort((a, b) => b[1] - a[1]);
  $("#importance").innerHTML = imp.map(([f, v]) => `<div class="imp-row"><span>${f}</span>
    <div class="imp-bar"><span style="width:${v * 100}%"></span></div><span class="muted">${pct(v)}</span></div>`).join("");

  $("#tree").innerHTML = `<ul>${treeHtml(r.tree, null)}</ul>`;
  const wrap = $(".tree-wrap");
  wrap.scrollLeft = (wrap.scrollWidth - wrap.clientWidth) / 2;
  $("#rules").textContent = treeText(r.tree, "");

  $("#predTable").innerHTML = `<tr><th>OrderID</th><th>Actual</th><th>Predicted</th><th></th></tr>` +
    r.predictions.map((p) => `<tr><td>${p.order_id}</td><td>${tag(p.actual)}</td><td>${tag(p.predicted)}</td>
      <td class="${p.actual === p.predicted ? "correct" : "wrong"}">${p.actual === p.predicted ? "✔" : "✘"}</td></tr>`).join("");
}

const tag = (v) => `<span class="tag ${v === "Yes" ? "yes" : "no"}">${v}</span>`;
const cond = (n) => (n.numeric ? `${n.feature} ≤ ${fmtNum(n.threshold)}` : `${n.feature} = ${n.value}`);

function treeHtml(n, edge) {
  const e = edge ? `<div class="edge">${edge}</div>` : "";
  const stats = `<div class="stats">n=${n.samples} · [No ${n.counts[0]} / Yes ${n.counts[1]}] · gini ${n.gini.toFixed(3)}</div>`;
  if (n.leaf) {
    return `<li>${e}<div class="node leaf ${n.label === "Yes" ? "yes" : "no"}">
      <div class="cond">Churn: ${n.label}</div>${stats}</div></li>`;
  }
  return `<li>${e}<div class="node"><div class="cond">${esc(cond(n))}</div>${stats}</div>
    <ul>${treeHtml(n.left, "true")}${treeHtml(n.right, "false")}</ul></li>`;
}

function wekaTreeHtml(n, edge = "") {
  const branch = edge ? `<div class="edge">${esc(edge)}</div>` : "";
  if (n.leaf) {
    return `<li>${branch}<div class="node weka-node weka-leaf">${esc(n.output)}</div></li>`;
  }
  return `<li>${branch}<div class="node weka-node weka-decision">${esc(n.feature)}</div>
    <ul>${wekaTreeHtml(n.left, n.leftLabel)}${wekaTreeHtml(n.right, n.rightLabel)}</ul></li>`;
}

function treeText(n, ind) {
  if (n.leaf) return `${ind}→ Churned = ${n.label}  (${n.counts[0]} No / ${n.counts[1]} Yes)\n`;
  const notCond = n.numeric ? `${n.feature} > ${fmtNum(n.threshold)}` : `${n.feature} ≠ ${n.value}`;
  return `${ind}if ${cond(n)}:\n${treeText(n.left, ind + "│   ")}${ind}else (${notCond}):\n${treeText(n.right, ind + "    ")}`;
}

// --------------------------------------------------------------- compare --
$("#compareBtn").addEventListener("click", () => withBusy([$("#compareBtn")], async () => {
  $("#compareOut").innerHTML = `<p class="muted">Running available implementations…</p>`;
  renderCompare(await runAll());
}));

$("#compareWekaBtn").addEventListener("click", () => withBusy([$("#compareWekaBtn")], async () => {
  const lang = $("#wekaCompareLanguage").value;
  if (!lang || !languages[lang]?.available) {
    $("#wekaCompareStatus").textContent = "Select an installed language to run its tree.";
    return;
  }
  $("#wekaCompareStatus").textContent = `Training ${languages[lang].name} decision tree…`;
  $("#wekaCompareOut").innerHTML = "";
  const data = await runLang(lang);
  if (!data.ok) {
    $("#wekaCompareStatus").textContent = "The selected model could not be run.";
    $("#wekaCompareOut").innerHTML = `<div class="error-box">${esc(data.error || "Unknown model error")}</div>`;
    return;
  }
  showResults(data);
  renderWekaTreeComparison(data.result);
  $("#wekaCompareStatus").textContent = `${data.result.language} tree completed.`;
}));

function renderWekaTreeComparison(result) {
  const featureList = (result.features || []).join(", ");
  const modelName = result.model || `${result.language} decision tree`;
  const localRows = result.tree_training_size || result.train_size;
  const treeContext = result.tree_scope === "full_dataset"
    ? `Tree fitted on all ${localRows} dataset rows`
    : `Tree fitted on ${localRows} training rows`;
  $("#wekaCompareOut").innerHTML = `
    <div class="tree-compare-grid">
      <article class="card compare-tree-card weka-reference-card">
        <div class="compare-tree-heading">
          <div><span class="step-label">REFERENCE TREE</span><h3>WEKA J48</h3></div>
          <span class="pill">from screenshot</span>
        </div>
        <p class="muted small">J48 · C4.5 · displayed leaf counts transcribed from the provided screenshot</p>
        <div class="tree-wrap comparison-tree"><div class="tree weka-tree"><ul>${wekaTreeHtml(WEKA_REFERENCE_TREE)}</ul></div></div>
      </article>
      <article class="card compare-tree-card">
        <div class="compare-tree-heading">
          <div><span class="step-label">SELECTED IMPLEMENTATION</span><h3>${esc(result.language)}</h3></div>
          <span class="pill">${esc(modelName)}</span>
        </div>
        <p class="muted small">${esc(treeContext)}${featureList ? ` · Features: ${esc(featureList)}` : ""}</p>
        <div class="tree-wrap comparison-tree"><div class="tree"><ul>${treeHtml(result.tree, null)}</ul></div></div>
      </article>
    </div>
    ${wekaMetricsTable(result)}
    <p class="muted small comparison-footnote">The WEKA tree is reproduced from the supplied image; the selected tree was freshly trained by this workbench using the current parameter settings.</p>`;
}

function evaluationRow(label, metrics, confusion) {
  const c = confusion;
  const fpr = c.fp + c.tn ? pct(c.fp / (c.fp + c.tn)) : "N/A";
  const specificity = c.fp + c.tn ? pct(c.tn / (c.fp + c.tn)) : "N/A";
  return `<tr><td><b>${esc(label)}</b></td>
    <td>${pct(metrics.accuracy)}</td><td>${pct(metrics.precision)}</td>
    <td>${pct(metrics.recall)}</td><td>${pct(metrics.f1)}</td>
    <td>${fpr}</td><td>${specificity}</td>
    <td>TN ${c.tn} · FP ${c.fp} · FN ${c.fn} · TP ${c.tp}</td></tr>`;
}

function evaluationTable(rows) {
  return `<div class="table-wrap weka-metrics-wrap"><table class="compare-table weka-metrics-table">
    <thead><tr><th>Implementation</th><th>Accuracy</th><th>Precision</th><th>Recall</th>
      <th>F1</th><th>False-positive rate</th><th>Specificity</th><th>Confusion matrix</th></tr></thead>
    <tbody>${rows}</tbody></table></div>`;
}

function wekaMetricsTable(result = null) {
  const rows = [
    evaluationRow("WEKA J48 (estimated)", WEKA_GUESS_METRICS, WEKA_GUESS_CONFUSION),
  ];
  if (result) rows.push(evaluationRow(result.language, result.metrics, result.confusion));
  return evaluationTable(rows.join(""));
}

$("#wekaMetricsReference").innerHTML = wekaMetricsTable();

function renderLanguagePair(first, second) {
  const treeCard = (result) => {
    const featureList = (result.features || []).join(", ");
    const modelName = result.model || `${result.language} decision tree`;
    const rowCount = result.tree_training_size || result.train_size;
    const fitScope = result.tree_scope === "full_dataset"
      ? `Tree fitted on all ${rowCount} dataset rows`
      : `Tree fitted on ${rowCount} training rows`;
    return `<article class="card compare-tree-card">
      <div class="compare-tree-heading">
        <div><span class="step-label">DECISION TREE</span><h3>${esc(result.language)}</h3></div>
        <span class="pill">${esc(modelName)}</span>
      </div>
      <p class="muted small">${esc(fitScope)} · Depth ${result.tree_depth} · ${result.leaves} leaves${featureList ? ` · Features: ${esc(featureList)}` : ""}</p>
      <div class="tree-wrap comparison-tree"><div class="tree"><ul>${treeHtml(result.tree, null)}</ul></div></div>
    </article>`;
  };
  $("#pairCompareOut").innerHTML = `
    <div class="tree-compare-grid">${treeCard(first)}${treeCard(second)}</div>
    ${evaluationTable([
      evaluationRow(first.language, first.metrics, first.confusion),
      evaluationRow(second.language, second.metrics, second.confusion),
    ].join(""))}
    <p class="muted small comparison-footnote">Metrics use each implementation’s current evaluation split. Python uses its four-feature Colab-compatible profile; Java and C++ use the full feature set.</p>`;
}

function renderCompare(all) {
  const ok = all.filter((x) => x.data.ok);
  const maxT = Math.max(...ok.map((x) => x.data.wall_ms), 1);
  const rows = all.map(({ lang, data }) => {
    if (!data.ok) return `<tr><td><b>${languages[lang].name}</b></td><td colspan="8" class="wrong">${esc(data.error)}</td></tr>`;
    const r = data.result;
    return `<tr><td><b>${r.language}</b></td><td>${pct(r.metrics.accuracy)}</td><td>${pct(r.metrics.precision)}</td>
      <td>${pct(r.metrics.recall)}</td><td>${pct(r.metrics.f1)}</td><td>${r.tree_depth} / ${r.leaves}</td>
      <td>${r.elapsed_ms.toFixed(3)} ms</td><td>${data.wall_ms.toFixed(0)} ms</td>
      <td style="min-width:120px"><div class="speed" style="width:${(data.wall_ms / maxT) * 100}%"></div></td></tr>`;
  }).join("");
  let verdict = "";
  if (ok.length > 1) {
    const sig = (r) => JSON.stringify([r.tree, r.predictions, r.confusion]);
    const same = ok.every((x) => sig(x.data.result) === sig(ok[0].data.result));
    const fastest = ok.reduce((a, b) => (a.data.result.elapsed_ms < b.data.result.elapsed_ms ? a : b));
    const pythonProfile = ok.some((x) => x.lang === "python" && x.data.result.tree_scope === "full_dataset");
    const comparisonNote = same
      ? "✔ All languages produced the <b>identical decision tree and predictions</b>."
      : pythonProfile
        ? "⚠ Python uses the four-feature Colab setup; Java and C++ use the full feature set, so this is not a like-for-like language comparison."
        : "⚠ Results differ between language implementations.";
    verdict = `<div class="verdict ${same ? "" : "warn"}">${comparisonNote} Fastest algorithm time: <b>${fastest.data.result.language}</b>.</div>`;
  }
  const html = `<div class="table-wrap" style="margin-top:1rem"><table class="compare-table">
    <tr><th>Language</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>Depth / Leaves</th>
    <th>Algorithm time</th><th>Process time</th><th>Relative process time</th></tr>${rows}</table></div>${verdict}`;
  $("#compareOut").innerHTML = html;
}

// --------------------------------------------------------------- predict --
function buildPredictForm() {
  const cols = dataset.columns;
  const form = $("#predictForm");
  const example = dataset.rows[0];
  form.innerHTML = FEATURES.map((f) => {
    const i = cols.indexOf(f);
    if (NUMERIC.has(f)) {
      return `<label>${f}<input type="number" step="any" name="${f}" value="${example[i]}"></label>`;
    }
    const opts = [...new Set(dataset.rows.map((r) => r[i]).filter(Boolean))].sort();
    return `<label>${f}<select name="${f}">${opts.map((o) => `<option ${o === example[i] ? "selected" : ""}>${esc(o)}</option>`).join("")}</select></label>`;
  }).join("");
}
const predictCsv = () => FEATURES.map((f) => $(`#predictForm [name="${f}"]`).value.trim()).join(",");

function renderPredictions(list) {
  $("#predictOut").innerHTML = `<div class="predict-result">${list.map(({ lang, data }) => {
    if (!data.ok) return `<div class="error-box">${languages[lang].name}: ${esc(data.error)}</div>`;
    const p = data.result.custom_prediction;
    return `<div class="big-pred ${p === "Yes" ? "yes" : "no"}"><div class="muted">${data.result.language}</div>
      <div class="v">${p === "Yes" ? "Will churn" : "Will stay"}</div>
      <div class="muted small">Churned = ${p} · model accuracy ${pct(data.result.metrics.accuracy)}</div></div>`;
  }).join("")}</div>`;
}

$("#predictBtn").addEventListener("click", (e) => withBusy([$("#predictBtn"), $("#predictAllBtn")], async () => {
  e.preventDefault();
  const lang = $("#predictLang").value;
  renderPredictions([{ lang, data: await runLang(lang, { predict: predictCsv() }) }]);
}));
$("#predictAllBtn").addEventListener("click", (e) => withBusy([$("#predictBtn"), $("#predictAllBtn")], async () => {
  e.preventDefault();
  renderPredictions(await runAll({ predict: predictCsv() }));
}));

// --------------------------------------------------------------- dataset --
async function loadDataset() {
  const response = await fetch("/api/dataset");
  if (!response.ok) throw new Error(`Dataset request failed (${response.status})`);
  dataset = await response.json();
  const { columns, rows } = dataset;
  const ti = columns.indexOf("Churned");
  const churn = rows.filter((r) => r[ti] === "Yes").length;
  const missing = rows.reduce((s, r) => s + r.filter((c) => c === "").length, 0);
  const customers = new Set(rows.map((r) => r[columns.indexOf("CustomerID")])).size;
  $("#dataStats").innerHTML = [["Orders", rows.length], ["Customers", customers], ["Columns", columns.length],
    ["Churn rate", pct(churn / rows.length)], ["Missing cells", missing]]
    .map(([l, v]) => `<div class="metric"><div class="label">${l}</div><div class="value">${v}</div></div>`).join("");
  renderDatasetTable();
  buildPredictForm();
}

function renderDatasetTable() {
  const { columns, rows } = dataset;
  const query = $("#datasetSearch").value.trim().toLocaleLowerCase();
  const filtered = rows.filter((row) => row.some((cell) => cell.toLocaleLowerCase().includes(query)));
  const pageSize = $("#datasetPageSize").value;
  const pageCount = pageSize === "all" ? 1 : Math.max(1, Math.ceil(filtered.length / Number(pageSize)));
  datasetPage = Math.min(datasetPage, pageCount);
  const start = pageSize === "all" ? 0 : (datasetPage - 1) * Number(pageSize);
  const visible = pageSize === "all" ? filtered : filtered.slice(start, start + Number(pageSize));
  const ti = columns.indexOf("Churned");
  $("#dataTable").innerHTML = `<thead><tr>${columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>` +
    visible.map((r) => `<tr>${r.map((c, i) => i === ti ? `<td>${tag(c)}</td>`
      : `<td class="${c === "" ? "missing" : ""}">${esc(c)}</td>`).join("")}</tr>`).join("") + "</tbody>";
  const first = filtered.length ? start + 1 : 0;
  const last = pageSize === "all" ? filtered.length : Math.min(start + visible.length, filtered.length);
  $("#datasetPageInfo").textContent = `${first}–${last} of ${filtered.length} matching orders`;
  $("#datasetPrev").disabled = pageSize === "all" || datasetPage <= 1;
  $("#datasetNext").disabled = pageSize === "all" || datasetPage >= pageCount;
}

$("#datasetSearch").addEventListener("input", () => { datasetPage = 1; renderDatasetTable(); });
$("#datasetPageSize").addEventListener("change", () => { datasetPage = 1; renderDatasetTable(); });
$("#datasetPrev").addEventListener("click", () => { datasetPage--; renderDatasetTable(); });
$("#datasetNext").addEventListener("click", () => { datasetPage++; renderDatasetTable(); });

// ---------------------------------------------------------------- source --
async function loadSource(lang) {
  $$("#sourceTabs .btn").forEach((b) => b.classList.toggle("active", b.dataset.lang === lang));
  const response = await fetch("/api/source/" + lang);
  if (!response.ok) throw new Error(`Source request failed (${response.status})`);
  const d = await response.json();
  $("#sourceCode").textContent = d.source;
  $("#sourcePath").textContent = d.path;
}
$$("#sourceTabs .btn").forEach((b) => b.addEventListener("click", () => loadSource(b.dataset.lang)));

// ------------------------------------------------------------------ init --
loadLanguages().catch((e) => log(`<span class="err">Cannot reach server: ${esc(e.message)}</span>`));
loadDataset().catch((e) => log(`<span class="err">Cannot load dataset: ${esc(e.message)}</span>`));
