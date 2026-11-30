/* Distillation page. Model data comes from data/distill/ (built by src/build_distill_page.py). */
"use strict";
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pct = v => Math.round(v * 100) + "%";
const words = s => s.replace(/_/g, " ");

const STEPS = [
  ["The wine", "A base wine, usually light and sharp. Its quality limits what the spirit can be.",
   "Critics' tasting notes, and Jev's answers to 231 questions about each. The student can only be as good as these answers."],
  ["Heat", "Gentle, steady heat. Too fierce and the pot boils over, carrying unwanted things across.",
   "Training. The student answers, is told how far it is from Jev, and its numbers are nudged. The step size (learning rate) is the flame."],
  ["Vapour", "Alcohol boils at about 78 °C and water at 100 °C, so the vapour is richer in alcohol than the wine.",
   "Jev's probabilities (\"70% vanilla\"), called soft labels. They carry how sure the teacher was, not only yes or no."],
  ["Condenser", "Cooling turns the vapour back into a much smaller volume of liquid.",
   "What was learned settles into the student's weights: a model small enough to run on an ordinary computer."],
  ["The cuts", "The distiller discards the first (heads) and last (tails) fractions and keeps the heart.",
   "Thresholds. A descriptor is kept only if its probability passes a cut-off. Set it low and noise comes through; high and real aromas are lost."],
  ["Cask and tasting", "Maturation, then tasting before release. Some is lost to evaporation: the angels' share.",
   "Testing on wineries never seen in training. What the student fails to copy from the teacher is our angels' share."],
];
function step(i) {
  $("stepA").textContent = STEPS[i][1];
  $("stepB").textContent = STEPS[i][2];
  document.querySelectorAll("#still g[data-s]").forEach(g => g.classList.toggle("on", +g.dataset.s === i));
  [...$("stepbtns").children].forEach((b, j) => { b.classList.toggle("on", i === j); b.setAttribute("aria-pressed", i === j); });
}
$("stepbtns").innerHTML = STEPS.map((s, i) => `<button class="chip" data-s="${i}">${i + 1}. ${s[0]}</button>`).join("");
$("stepbtns").onclick = e => { if (e.target.dataset.s) step(+e.target.dataset.s); };
document.querySelectorAll("#still g[data-s]").forEach(g => g.onclick = () => step(+g.dataset.s));
step(0);

$("theme").onclick = () => { const d = document.documentElement.dataset; d.theme = d.theme === "dark" ? "light" : "dark"; };

let REG, M, D, EX = 0, PICK = null;
const cache = {};

const chips = (el, items, on, f) => {
  el.innerHTML = items.map((t, i) => `<button class="chip${i === on ? " on" : ""}" aria-pressed="${i === on}" data-i="${i}">${esc(t)}</button>`).join("");
  el.onclick = e => { if (e.target.dataset.i !== undefined) f(+e.target.dataset.i); };
};
// "nose__oak__vanilla" -> where it is read and what it is called; the family keeps same-named descriptors apart
const parse = q => { const p = q.split("__"); return { scope: p[0], family: p.length > 2 ? words(p[1]) : "", label: words(p[p.length - 1]) }; };

function descriptors() {
  const ex = D.examples[EX], shift = +$("thr").value, groups = {};
  $("thrtxt").textContent = shift === 0 ? "as trained" : (shift > 0 ? "stricter by " : "looser by ") + Math.round(Math.abs(shift) * 100) + " points";
  ex.binary.forEach((p, j) => {
    const cut = Math.min(0.99, Math.max(0.01, D.thresholds[j] + shift));
    if (!ex.shares[j]) return;                       // only descriptors with at least 10% are saved with token detail
    const q = parse(D.binary[j]);
    (groups[q.scope] = groups[q.scope] || []).push({ j, p, cut, q });
  });
  const names = { nose: "Nose", palate: "Palate", tnature: "Tannin nature", texture: "Texture", appother: "Appearance", stated: "What the note talks about" };
  const keys = Object.keys(names).filter(k => groups[k]).concat(Object.keys(groups).filter(k => !names[k]));
  // the trap note denies vanilla: report what this model actually did, so the text stays right after a model swap
  const hit = ex.binary.some((p, j) => D.binary[j].endsWith("__vanilla") && p >= Math.min(0.99, Math.max(0.01, D.thresholds[j] + shift)));
  $("lesson").textContent = !ex.title.includes("trap") ? "" : hit
    ? "The note says there is no vanilla, yet the model reports it. It reacts to the word and misses the “no”. High scores on average do not rule out plain mistakes."
    : "The note says there is no vanilla, and at this threshold the model does not report it.";
  $("desc").innerHTML = keys.map(k => {
    const rows = groups[k].sort((a, b) => b.p - a.p), twice = l => rows.filter(r => r.q.label === l).length > 1;
    return `<h3>${esc(names[k] || words(k))}</h3>` + rows.map(r =>
      `<button class="dr${r.p < r.cut ? " off" : ""}${PICK === r.j ? " on" : ""}" aria-pressed="${PICK === r.j}" data-j="${r.j}"><span>${esc(r.q.label)}${twice(r.q.label) ? ` <small>(${esc(r.q.family)})</small>` : ""}</span>
       <span class="bar"><b style="width:${r.p * 100}%"></b><u style="left:${r.cut * 100}%"></u></span><span>${pct(r.p)}</span></button>`).join("");
  }).join("") || `<p class="note">No descriptor reached 10% for this note.</p>`;
}
$("desc").onclick = e => { const b = e.target.closest("[data-j]"); if (!b) return; PICK = PICK === +b.dataset.j ? null : +b.dataset.j; descriptors(); tokens(); };
$("thr").oninput = descriptors;

function tokens() {
  const ex = D.examples[EX], sh = PICK === null ? null : ex.shares[PICK];
  const max = sh ? Math.max(...sh.map(Math.abs), 1e-6) : 1;
  $("tokens").innerHTML = ex.tokens.map((t, i) => {
    const v = sh ? sh[i] / max : 0;
    const bg = sh ? `background:rgba(${v > 0 ? "46,160,67" : "214,60,60"},${(Math.abs(v) * 0.6).toFixed(2)})` : "";
    return `<span class="tok" style="${bg}"${sh ? ` title="${sh[i]}"` : ""}>${esc(t.special ? "·" : t.s.trim() || "␣")}<small>${t.id}</small></span>`;
  }).join("") + `<p class="note">${ex.tokens.length} tokens.${sh ? ` Showing: <b>${esc(words(D.binary[PICK]).replace(/  /g, " → "))}</b>. Each colour is that position's exact share of the score; a position also carries meaning from its neighbours.` : ""}</p>`;
}

function levels() {
  const ex = D.examples[EX];
  $("levels").innerHTML = Object.entries(D.groups).map(([q, opts]) => {
    const p = ex.levels[q], best = p.indexOf(Math.max(...p));
    const name = words(q.split("__").pop());
    const said = opts[best] === "not_stated" ? "not stated" : words(opts[best]);
    return `<div class="lvq"><b>${esc(name)}</b>: ${esc(said)} (${pct(p[best])})${p[best] < 0.5 ? ' <span class="unsure">unsure</span>' : ""}
      <div class="opts">${opts.map((o, i) => `<span class="o" title="${esc(words(o))}: ${pct(p[i])}" style="background:rgba(0,153,153,${(p[i] * 0.75).toFixed(2)})">${esc(words(o))}</span>`).join("")}</div></div>`;
  }).join("");
}

function example(i) {
  EX = i; PICK = null;
  chips($("expick"), D.examples.map(e => e.title), EX, example);
  $("notetext").textContent = "“" + D.examples[EX].text + "”";
  descriptors(); tokens(); levels();
}

async function model(i) {
  M = REG.models[i];
  D = cache[M.id] || (cache[M.id] = await getJSON(`data/distill/${M.id}.json`));
  chips($("modelpick"), REG.models.map(m => m.name), i, model);
  $("modelnote").textContent = `Starting point: ${M.base}. ${M.note}`;
  $("flow").innerHTML = [`note`, `tokens (up to ${M.max_len})`, `body: ${M.layers} layers, ${M.width} numbers per token, ${M.heads} attention heads`, `average`,
    `head A: ${M.n_binary} descriptors<br>head B: ${M.n_level_questions} level questions`, `WSET-style card`].map(s => `<span>${s}</span>`).join("<i>→</i>");
  example(Math.min(EX, D.examples.length - 1));
}

function tables() {
  const rows = [];
  for (const m of REG.models) if (m.scores) rows.push([m.name, m.scores]);
  const base = REG.models.find(m => m.baseline);
  if (base) rows.push(["Word counting (no neural network)", base.baseline]);
  const cells = s => `<td>${s.auc.toFixed(3)}</td><td>${s.exact.toFixed(3)}</td><td>${s.within_one.toFixed(3)}</td>`;
  $("scores").innerHTML = !rows.length ? "No scores have been measured yet." : ["val", "test"].map(k =>
    `<table><tr><th>${k === "val" ? "Validation" : "Test"} (${rows[0][1][k].notes.toLocaleString("en-GB")} notes)</th><th>Descriptors, AUC</th><th>Level exact</th><th>Within one</th></tr>${rows.map(([n, s]) => `<tr><td>${esc(n)}</td>${cells(s[k])}</tr>`).join("")}</table>`).join("<br>");
  const d = REG.models.find(m => m.id === REG.default);
  if (d && d.scores) {
    const say = (a, b) => Math.abs(a - b) < 0.0015 ? "about the same as" : a > b ? "better than" : "slightly worse than";
    $("verdict").innerHTML = `<p><b>What this says about ${esc(d.name)}:</b> on test notes it is ${say(d.scores.test.auc, d.baseline.test.auc)} word counting at spotting descriptors, and ${say(d.scores.test.exact, d.baseline.test.exact)} it at choosing levels. A neural network is not automatically the better tool; always compare with something simple.</p>`;
  }
  $("sizes").innerHTML = `<table><tr><th>Model</th><th>Numbers (weights)</th><th>File as trained</th><th>Compressed, estimate</th></tr>${REG.models.map(m =>
    `<tr><td>${esc(m.name)}</td><td>${(m.params / 1e6).toFixed(0)} million</td><td>${m.file_mb} MB</td><td>about ${m.int8_mb_estimate} MB</td></tr>`).join("")}</table>`;
}

async function getJSON(u) { const r = await fetch(u, { cache: "no-cache" }); if (!r.ok) throw new Error(u + ": " + r.status); return r.json(); }

(async () => {
  try {
    REG = await getJSON("data/distill/models.json");
    tables();
    await model(Math.max(0, REG.models.findIndex(m => m.id === REG.default)));
  } catch (e) {
    $("modelnote").textContent = "The model data could not be loaded (" + e.message + "). Serve this folder over HTTP and build the data with src/build_distill_page.py.";
  }
})();
