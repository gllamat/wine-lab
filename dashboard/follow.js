/* "Words -> numbers -> words": follow one token of a note through the model, with its real numbers.
   Uses the data and helpers of model3d.js ($, esc, num, M, N, notes, show). */
"use strict";
let TOK = 1;                                              // the token being followed (0 is the start marker)

const cell = (v, max) => `<i style="background:rgba(${v >= 0 ? "0,140,140" : "196,125,20"},${(Math.min(1, Math.abs(v) / max) * 0.55).toFixed(2)})">${v.toFixed(2)}</i>`;
const vector = (name, v, more) => {
  const max = Math.max(...v.map(Math.abs), 0.001);
  return `<div class="vec"><span>${name}</span>${v.map(x => cell(x, max)).join("")}<em>… ${num(more)} more</em></div>`;
};
const shown = t => t === "<s>" ? "start" : t === "</s>" ? "end" : t;
const label = j => M.binary[j].split("__").join(" › ").replace(/_/g, " ");
const chipsFor = list => list.map((t, i) => `<button class="tk${i === TOK ? " on" : ""}" data-t="${i}" aria-pressed="${i === TOK}">${t}</button>`).join("");

// which tokens belong to which word (the merge replay lists the words in order, after the start marker)
function wordsOfNote() {
  if (!N.bpe) return null;
  let at = 1;
  return N.bpe.map(w => { const n = w.steps[w.steps.length - 1].length, out = { word: w.word.trim(), from: at, to: at + n, steps: w.steps }; at += n; return out; });
}

function gelu(z, out) {                                   // the curve, with this number marked
  const f = x => { const t = 1 / (1 + 0.2316419 * Math.abs(x)), d = 0.3989423 * Math.exp(-x * x / 2);
    const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
    return x * (x > 0 ? 1 - p : p); };
  const lim = Math.max(3, Math.ceil(Math.abs(z)) + 1), X = x => 10 + (x + lim) / (2 * lim) * 220, Y = y => 90 - (y + 0.4) / (lim + 0.4) * 80;
  const path = Array.from({ length: 61 }, (_, i) => -lim + i * lim / 30).map((x, i) => `${i ? "L" : "M"}${X(x).toFixed(1)} ${Y(f(x)).toFixed(1)}`).join(" ");
  return `<svg viewBox="0 0 240 100" width="240" height="100" role="img" aria-label="The GELU curve: negative sums give almost zero, positive sums pass through">
    <path d="M10 ${Y(0)} H230 M${X(0)} 6 V96" stroke="var(--line)" fill="none"/><path d="${path}" stroke="var(--accent)" stroke-width="2" fill="none"/>
    <circle cx="${X(z)}" cy="${Y(out)}" r="4.5" fill="#c47d14"/></svg>`;
}

function card(n, title, body, step) {
  return `<section class="card3"><h3><b>${n}</b> ${title}</h3>${body}${step === undefined ? "" : `<p><button class="b" data-see="${step}">See this on the map →</button></p>`}</section>`;
}

function journey() {
  const el = $("cards");
  if (!el) return;
  $("jnote").value = $("note").value;
  if (!M || M.planned || !N || !N.follow) {
    el.innerHTML = `<p class="panel">This model has no numbers to follow yet. Choose the trained model on the model map.</p>`;
    return;
  }
  TOK = Math.min(Math.max(TOK, 0), N.tokens.length - 1);
  const F = N.follow, t = F.tokens[TOK], name = `“${esc(shown(N.tokens[TOK]))}”`, W = M.width, words = wordsOfNote();
  const word = words && words.find(w => TOK >= w.from && TOK < w.to);

  const sentence = words
    ? words.map(w => `<button class="tk${word === w ? " on" : ""}" data-t="${w.from}" aria-pressed="${word === w}">${esc(w.word)}</button>`).join("")
    : `<p>“${esc(notes[+$("note").value].text)}”</p>`;
  const merges = !word ? `<p class="note">The start and end markers are added by the tokenizer; they are not words of the note.</p>`
    : word.steps.map((s, i) => `<div class="mg">${s.map(p => `<i>${esc(p)}</i>`).join("")}<span class="note">${i === 0 ? "single characters" : i === word.steps.length - 1 ? "final tokens" : ""}</span></div>`).join("")
      + `<p class="note">Pairs are glued in the order of a fixed list. <code>␣</code> means “a space came before”.</p>`;

  const row = N.layers[0], probs = (row.bytes || (row.bytes = bytes(row.att))).slice(TOK * N.tokens.length, (TOK + 1) * N.tokens.length);
  const looks = [...probs].map((v, i) => [v / 255, i]).sort((a, b) => b[0] - a[0]).slice(0, 4)
    .map(([p, i]) => `<div class="hbar"><span>${esc(shown(N.tokens[i]))}</span><s><b style="width:${p * 100}%"></b></s><span>${Math.round(p * 100)}%</span></div>`).join("");

  const f = t.ffn;
  const sums = `<div class="scroll"><table class="calc"><tr><th>token's number</th>${f.a.map(v => `<td>${v.toFixed(2)}</td>`).join("")}<td>…</td></tr>
    <tr><th>× weight</th>${f.w.map(v => `<td>${v.toFixed(2)}</td>`).join("")}<td>…</td></tr>
    <tr><th>= product</th>${f.a.map((v, i) => `<td>${(v * f.w[i]).toFixed(3)}</td>`).join("")}<td>…</td></tr></table></div>`;

  const first = F.top[0], p = j => N.pa[j];
  let k = 0;
  const levels = Object.entries(M.levelq).map(([q, opts]) => {
    const probs = N.pb.slice(k, k += opts.length), i = probs.indexOf(Math.max(...probs));
    return [q.split("__").pop().replace(/_/g, " "), opts[i].replace(/_/g, " "), probs[i]];
  }).filter(r => r[1] !== "not stated").slice(0, 6);

  el.innerHTML = [
    card(1, "Words", `<p>The model receives plain text. <b>Choose a word to follow.</b></p><div>${sentence}</div>`),
    card(2, "Words become tokens", `${merges}<p>The whole note, as ${N.tokens.length} tokens:</p><div>${chipsFor(N.tokens.map(x => esc(shown(x))))}</div>`, 1),
    card(3, "Tokens become numbers", `<p>Each token has a fixed number in a list of ${num(M.vocab)}.</p>
      <p class="big">${name} → <b>${N.ids[TOK]}</b></p><div>${chipsFor(N.ids)}</div><p class="note">The number is only a label: a row number. It has no size or meaning of its own.</p>`),
    card(4, "Numbers become vectors", `<p>Row <b>${N.ids[TOK]}</b> is copied out of the word table, and the row for position ${t.position} out of the position table. They are added, then rescaled.</p>
      <div class="scroll">${vector("word row", t.word, W - t.word.length)}${vector("+ position row", t.pos, W - t.pos.length)}${vector("= token vector", t.x, W - t.x.length)}</div>
      <p class="note">${num(W)} numbers now stand for ${name}. (A small third row, the same for every token, is added too.)</p>`, 2),
    card(5, "Matrix, then function", `<h4>First, the tokens share: attention</h4><p>${name} compares itself with every token and mixes in their values. In layer 1 (all heads averaged) it takes most from:</p>${looks}
      <p class="note">A function called softmax turns the comparison scores into these shares.</p>
      <h4>Then each token calculates alone: multiply, add, bend</h4><p>One of ${num(M.ffn)} such sums in layer 1 (number ${num(f.neuron + 1)}, the one that reacted most to ${name}):</p>${sums}
      <p><code>first ${f.a.length} products ${(f.a.reduce((s, v, i) => s + v * f.w[i], 0)).toFixed(3)} + other ${num(W - f.a.length)} products ${f.rest.toFixed(3)} + bias ${f.bias.toFixed(3)} = ${f.sum.toFixed(3)}</code></p>
      <p>The function <b>GELU</b> then bends the result: <code>GELU(${f.sum.toFixed(2)}) = ${f.out.toFixed(2)}</code></p>${gelu(f.sum, f.out)}
      <p class="note">Without this bend, all the matrices would collapse into one. Shown numbers are rounded, so adding them by hand differs slightly.</p>`, 6),
    card(6, "Vectors again", `<p>A second matrix brings the result back to ${num(W)} numbers. After all ${M.layers} layers, ${name} has a new vector that reflects its context.</p>
      <div class="scroll">${vector("at the start", t.x, W - t.x.length)}${vector(`after ${M.layers} layers`, t.last, W - t.last.length)}${vector("average of all tokens", F.pooled, W - F.pooled.length)}</div>
      <p class="note">The last line is the summary of the whole note, used for the answers.</p>`, 8),
    card(7, "Words again", `<p>The summary is multiplied by one column of weights per answer word, then squashed into a percentage by a function called <b>sigmoid</b>. For <b>${esc(label(first.j))}</b>:</p>
      <p><code>sum ${first.logit.toFixed(2)} → sigmoid → ${Math.round(p(first.j) * 100)}%</code></p>
      <div class="two"><div><h4>Descriptors</h4>${F.top.map(r => `<div class="hbar"><span>${esc(label(r.j))}</span><s><b style="width:${p(r.j) * 100}%"></b></s><span>${Math.round(p(r.j) * 100)}%</span></div>`).join("")}</div>
      <div><h4>Levels (softmax picks within each question)</h4><table>${levels.map(r => `<tr><td>${esc(r[0])}</td><td><b>${esc(r[1])}</b></td><td>${Math.round(r[2] * 100)}%</td></tr>`).join("")}</table></div></div>
      <p class="note">The vectors are <b>not</b> turned back into your sentence. This model only chooses from a fixed list of answer words. A chatbot would instead score every token in its list and pick the next one.</p>`, 9),
  ].join(`<div class="down" aria-hidden="true">↓</div>`);
}

function tab(words) {
  $("journey").hidden = !words; $("app").hidden = words;
  $("tabw").classList.toggle("on", words); $("tab3").classList.toggle("on", !words);
  $("tabw").setAttribute("aria-pressed", words); $("tab3").setAttribute("aria-pressed", !words);
  history.replaceState(null, "", words ? "#words" : location.pathname);
  if (words) journey(); else if (M) show(chapter);
}
$("tabw").onclick = () => tab(true);
$("tab3").onclick = () => tab(false);
$("journey").onclick = e => {
  const t = e.target.closest("[data-t]"), see = e.target.closest("[data-see]");
  if (t) {
    TOK = +t.dataset.t;
    const section = [...$("cards").querySelectorAll(".card3")].indexOf(t.closest(".card3")), before = t.getBoundingClientRect().top;
    journey();
    const again = $("cards").querySelectorAll(".card3")[section].querySelector(`[data-t="${TOK}"]`);
    if (again) { window.scrollBy(0, again.getBoundingClientRect().top - before); again.focus({ preventScroll: true }); }
  }
  if (see) { chapter = +see.dataset.see; tab(false); window.scrollTo(0, 0); }
};
$("jnote").onchange = () => { TOK = 1; $("note").value = $("jnote").value; load(true); };
if (location.hash === "#words") { $("journey").hidden = false; $("app").hidden = true; $("tabw").classList.add("on"); $("tab3").classList.remove("on"); }
