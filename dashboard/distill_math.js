/* The numbers behind the stages: merges, lookup, matrices, one attention head, one answer, one learning step.
   Uses D (model data) and EX (chosen note) from distill.js. */
"use strict";
let WORD = 0, TOK = 1;
const f2 = v => (Math.abs(v) < 0.005 ? "0" : v.toFixed(2));
const tint = (v, max) => `rgba(${v >= 0 ? "0,153,153" : "209,140,28"},${(Math.min(1, Math.abs(v) / (max || 1)) * 0.75).toFixed(2)})`;
const maxAbs = m => Math.max(1e-9, ...m.flat().map(Math.abs));
const vec = (label, values, max = maxAbs(values)) =>
  `<div class="vec"><span title="${esc(label)}">${esc(label)}</span>${values.map(v => `<i style="background:${tint(v, max)}" title="${v}">${f2(v)}</i>`).join("")}<i>…</i></div>`;
const tokName = t => (t.special ? "·" : t.s.trim() || "␣");
const nice = j => D.binary[j].split("__").map(words).join(" → ");

/* A matrix as a rectangle, 16 numbers to the pixel. Very tall tables are cut and marked. */
function rect(name, rows, cols, patchValues, row = -1) {
  const k = 1 / 16, w = Math.max(10, cols * k), full = rows * k, h = Math.max(10, Math.min(full, 200));
  const cut = full > 200, cell = Math.min(w, h, 48) / (patchValues ? patchValues.length : 1), max = patchValues ? maxAbs(patchValues) : 1;
  const corner = patchValues ? patchValues.map((r, i) => r.map((v, j) => `<rect x="${1 + j * cell}" y="${1 + i * cell}" width="${cell}" height="${cell}" fill="${tint(v, max)}"/>`).join("")).join("") : "";
  const zig = cut ? `<path d="M0 ${h * 0.7} l${w / 4} -6 l${w / 4} 12 l${w / 4} -12 l${w / 4} 6" fill="none" stroke="var(--muted)"/>` : "";
  const mark = row >= 0 ? `<rect x="0" y="${Math.min(h - 3, 1 + (row / rows) * h)}" width="${w + 2}" height="3" fill="var(--spirit)"/>` : "";
  return `<div class="mx"><svg width="${w + 2}" height="${h + 2}" role="img" aria-label="${esc(name)}, ${rows} by ${cols}"><rect x="1" y="1" width="${w}" height="${h}" fill="var(--soft)" stroke="var(--muted)"/>${corner}${zig}${mark}</svg><b>${esc(name)}</b><br>${rows.toLocaleString("en-GB")} × ${cols}${cut ? "<br><small>shortened</small>" : ""}</div>`;
}

function merge() {
  const b = D.examples[EX].bpe;
  if (!b) { $("wordpick").innerHTML = ""; $("merge").textContent = "This model splits words by a different method, so there are no merge steps to show."; return; }
  chips($("wordpick"), b.map(w => w.word.trim()), WORD, i => { WORD = i; merge(); });
  const w = b[WORD];
  $("merge").innerHTML = w.steps.map((st, i) => {
    const before = i ? w.steps[i - 1] : st;
    return `<div class="mg"><small style="width:52px">${i ? "merge " + i : "start"}</small>${st.map(p => `<i class="${i && !before.includes(p) ? "new" : ""}">${esc(p)}</i>`).join("")}</div>`;
  }).join("") + `<p class="note">Result: ${w.steps[w.steps.length - 1].length} token(s) for “${esc(w.word.trim())}”.</p>`;
}

function lookup() {
  const ex = D.examples[EX], W = ex.walk, m = D.matrices;
  chips($("tokpick"), ex.tokens.map(tokName), TOK, i => { TOK = i; lookup(); attention(); });
  const t = ex.tokens[TOK], all = [W.word[TOK], W.x[TOK]];
  $("lookup").innerHTML = `<div class="rects">${rect("Word table", m.word.rows, m.word.cols, m.word.patch, t.id)}${rect("Position table", m.pos.rows, m.pos.cols, m.pos.patch, TOK)}</div>
    <p>Token <b>${esc(tokName(t))}</b> is number <b>${t.id.toLocaleString("en-GB")}</b>, so we read row ${t.id.toLocaleString("en-GB")} of the word table (marked). First ${all[0].length} of its ${m.word.cols} numbers:</p>
    ${vec("from the table", all[0])}${vec("after position", all[1])}
    <p class="note">"After position" is the word row plus the position row, then rescaled. Stacking this for all ${ex.tokens.length} tokens gives the matrix X, ${ex.tokens.length} × ${m.word.cols}.</p>`;
}

function matrixRects() {
  const m = D.matrices, one = k => rect(m[k].name, m[k].rows, m[k].cols, m[k].patch);
  $("rects").innerHTML = `<p><b>One layer</b> (the body repeats this plan, each layer with its own weights)</p><div class="rects">${["wq", "wk", "wv", "wo", "w1", "w2"].map(one).join("")}</div>
    <p><b>The two heads</b>, after the last layer</p><div class="rects">${one("hb")}${one("hg")}</div>
    <code class="eq">attention: Q = X·W_Q, K = X·W_K, V = X·W_V → mix → ·W_O → add X, rescale</code><br>
    <code class="eq">feed-forward: X·W_1 → GELU (a fixed curve) → ·W_2 → add X, rescale</code>
    <p class="note">Rectangles are to scale with each other. Each product also adds a small list of "bias" numbers.</p>`;
}

function attention() {
  const ex = D.examples[EX], W = ex.walk, T = ex.tokens.length, t = TOK;
  const row = W.attention[t], top = row.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
  const heat = `<table style="width:auto;font-size:10px"><tr><th></th>${ex.tokens.map(x => `<th style="writing-mode:vertical-rl;padding:2px">${esc(tokName(x))}</th>`).join("")}</tr>${W.attention.map((r, i) =>
    `<tr data-t="${i}" style="cursor:pointer${i === t ? ";outline:2px solid var(--spirit)" : ""}"><td style="padding:0 4px;white-space:nowrap">${esc(tokName(ex.tokens[i]))}</td>${r.map((v, j) => `<td title="${esc(tokName(ex.tokens[i]))} → ${esc(tokName(ex.tokens[j]))}: ${pct(v)}" style="width:15px;height:15px;padding:0;background:rgba(0,153,153,${v.toFixed(2)})"></td>`).join("")}</tr>`).join("")}</table>`;
  $("attn").innerHTML = `<p>Layer 1, head 1 of ${M.heads}. It uses the first ${W.d_head} columns of the result. Following token <b>${esc(tokName(ex.tokens[t]))}</b>:</p>
    <p><b>Step 1.</b> Its row of X times three matrices gives a query, a key and a value:</p>${vec("X row", W.x[t])}${vec("query  X·W_Q", W.q[t])}${vec("key  X·W_K", W.k[t])}${vec("value  X·W_V", W.v[t])}
    <p><b>Step 2.</b> Compare its query with every token's key, then turn the scores into shares that add to 100%:</p><code class="eq">shares = softmax(Q·Kᵀ / √${W.d_head}), a ${T} × ${T} table</code>
    ${heat}<p class="note">Each row shows where one token looks. Click a row to follow that token. This one looks most at ${top.map(([v, i]) => `<b>${esc(tokName(ex.tokens[i]))}</b> (${pct(v)})`).join(", ")}.</p>
    <p><b>Step 3.</b> Blend the values using those shares:</p>${vec("new vector", W.z[t])}
    <p class="note">Then the other ${M.heads - 1} heads do the same, their results are joined, and the layer finishes. After all ${M.layers} layers this token's vector is:</p>${vec("after " + M.layers + " layers", W.out[t])}`;
  $("attn").querySelectorAll("tr[data-t]").forEach(tr => tr.onclick = () => { TOK = +tr.dataset.t; lookup(); attention(); });
}

const sigmoid = z => 1 / (1 + Math.exp(-z));

function headCalc() {
  const ex = D.examples[EX], W = ex.walk, j = +$("lq").value, c = ex.calc[j];
  const products = c.w.map((w, i) => w * W.summary[i]), shown = products.reduce((a, b) => a + b, 0);
  $("headcalc").innerHTML = `<p>Average all ${ex.tokens.length} final vectors into one summary. Then <b>${esc(nice(j))}</b> is one column of Head A: multiply pair by pair, and add.</p>
    ${vec("summary", W.summary)}${vec("head column", c.w)}${vec("products", products.map(v => +v.toFixed(4)))}
    <code class="eq">first ${products.length} products ${shown.toFixed(2)} + other ${M.width - products.length} products ${c.rest.toFixed(2)} + bias ${c.bias.toFixed(2)} = ${c.logit.toFixed(2)}</code><br>
    <code class="eq">sigmoid(${c.logit.toFixed(2)}) = ${pct(sigmoid(c.logit))}</code><p class="note">Change the question in the box under "Distilling" to see another answer.</p>`;
}

/* Plain gradient descent on this one column and its bias; the body is held still. */
function learn() {
  const c = D.examples[EX].calc[+$("lq").value], t = +$("lt").value, steps = +$("ls").value, lr = 1e-3;
  let z = c.logit;
  for (let i = 0; i < steps; i++) z -= lr * (sigmoid(z) - t) * (c.norm2 + 1);
  const p0 = sigmoid(c.logit), p = sigmoid(z), eps = 1e-9;
  const loss = q => -(t * Math.log(q + eps) + (1 - t) * Math.log(1 - q + eps));
  $("ltv").textContent = pct(t); $("lsv").textContent = steps;
  $("lout").innerHTML = `<table><tr><th></th><th>Before</th><th>After ${steps} steps</th></tr>
    <tr><td>Student says</td><td>${pct(p0)}</td><td><b>${pct(p)}</b></td></tr>
    <tr><td>Gap to teacher (student − teacher)</td><td>${(p0 - t).toFixed(2)}</td><td>${(p - t).toFixed(2)}</td></tr>
    <tr><td>Loss (how wrong)</td><td>${loss(p0).toFixed(3)}</td><td>${loss(p).toFixed(3)}</td></tr></table>
    <code class="eq">each step: head column ← head column − ${lr} × (student − teacher) × summary</code>
    <p class="note">Simplified: real training also adjusts the body, mixes in thousands of other notes, and uses a cleverer update rule. The loss cannot reach zero unless the teacher is fully sure.</p>`;
}

function smaller() {
  const planned = { width: 384, layers: 6, heads: 12, vocab: 30522, ff: 1536, params: 22.7e6 };
  const col = (title, d, ff, vocab, foot) => `<div><p><b>${esc(title)}</b></p><div class="rects">${rect("Word table", vocab, d)}${["W_Q", "W_K", "W_V", "W_O"].map(n => rect(n, d, d)).join("")}${rect("W_1", d, ff)}${rect("W_2", ff, d)}${rect("Head A", d, M.n_binary)}${rect("Head B", d, M.n_level_outputs)}</div><p class="note">${foot}</p></div>`;
  const m = D.matrices;
  $("small").innerHTML = col(M.name, M.width, m.w1.cols, M.vocab, `${M.layers} layers, about ${(M.params / 1e6).toFixed(0)} million numbers.`) +
    col("MiniLM student (planned, not trained yet)", planned.width, planned.ff, planned.vocab,
      `${planned.layers} layers, about ${(planned.params / 1e6 + 0.1).toFixed(0)} million numbers: roughly ${Math.round(M.params / (planned.params + 1e5))} times fewer. Its accuracy is not known until it is trained and tested.`);
}

function drawMath() {
  const ex = D.examples[EX], ok = !!(D.matrices && ex.walk);
  $("math").style.display = ok ? "" : "none";
  if (!ok) return;
  WORD = 0; TOK = Math.min(1, ex.tokens.length - 1);
  const ids = Object.keys(ex.calc).sort((a, b) => ex.binary[b] - ex.binary[a]);
  // on the trap note, start with the mistake so it can be "corrected"
  const first = (ex.title.includes("trap") && ids.find(j => D.binary[j].endsWith("__vanilla"))) || ids[0];
  $("lq").innerHTML = ids.map(j => `<option value="${j}"${j === first ? " selected" : ""}>${esc(nice(j))} (${pct(ex.binary[j])})</option>`).join("");
  $("lt").value = ex.title.includes("trap") ? 0 : 1; $("ls").value = 0;
  $("lq").onchange = () => { headCalc(); learn(); };
  $("lt").oninput = $("ls").oninput = learn;
  merge(); lookup(); matrixRects(); attention(); headCalc(); learn(); smaller();
}
