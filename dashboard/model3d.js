/* 3D viewer of a student model's matrices. Data: data/model/ (built by src/build_model_view.py).
   No libraries: every matrix is a flat sheet, so an orthographic view is just a 2D canvas transform.
   The idea of a walk-through beside a tower of matrices follows Brendan Bycroft's LLM Visualization. */
"use strict";
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const num = n => n.toLocaleString("en-GB");

// MiniLM's published shapes; no pictures until a student has been trained
const PLANNED = { id: "minilm-planned", name: "MiniLM student (planned, not trained)", planned: true,
  layers: 6, width: 384, heads: 12, ffn: 1536, vocab: 30522, positions: 512, nbin: 216, nlevel: 76 };

let M, N = null, notes = [], layerSel = 0, headSel = 0, chapter = 0;
let blocks = [], links = [], cam = { x: 0, y: 0, z: 1, yaw: 0, pitch: 0 }, anim = null, focus = null;
const cv = $("cv"), g = cv.getContext("2d"), cache = {};

/* ---------- textures ---------- */
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
function texture(r, c, value) {                          // value(i) in -1..1: teal positive, amber negative
  const el = document.createElement("canvas"); el.width = c; el.height = r;
  const x = el.getContext("2d"), im = x.createImageData(c, r), dark = document.documentElement.dataset.theme === "dark";
  const base = dark ? [38, 50, 52] : [228, 232, 232];
  for (let i = 0; i < r * c; i++) {
    const v = value(i), to = v >= 0 ? [0, 140, 140] : [196, 125, 20], a = Math.min(1, Math.abs(v)) ** 0.75;
    for (let k = 0; k < 3; k++) im.data[i * 4 + k] = base[k] + (to[k] - base[k]) * a;
    im.data[i * 4 + 3] = 255;
  }
  x.putImageData(im, 0, 0);
  return el;
}
const fromShrunk = t => { const b = new Int8Array(bytes(t.d).buffer); return texture(t.r, t.c, i => b[i] / 127); };

/* ---------- layout: one unit = 4 numbers, y downwards. Every matrix is drawn rows down, columns across ---------- */
function build() {
  blocks = []; links = [];
  const w = M.width, T = N ? N.tokens.length : 20, W = w / 4, F = M.ffn / 4;
  const rowH = T * 14;                                    // token rows are drawn much taller than scale, so each word can be written beside its row
  const dh = w / M.heads, P = M.weights;                  // P is undefined for a planned model
  let y = 0;
  const add = o => { o.z = 0; blocks.push(o); return o; };
  const join = (a, b) => links.push([a, b]);
  const act = (key, title, wide, data, shape, rows, cols, extra) => add(Object.assign(
    { key, title, x: -wide / 2, y, w: wide, h: rowH, kind: "act", data, shape, rows, cols, tokenRows: true }, extra));
  const mat = (key, title, x, wide, tall, data, shape, rows, cols, extra) => add(Object.assign(
    { key, title, x, y, w: wide, h: tall, kind: "weight", data, shape, rows, cols, count: shape[0] * shape[1] }, extra));
  const op = (text, math, extra, fn) => {                 // one operation, drawn as a labelled step; fn marks a function that bends the numbers
    const o = add(Object.assign({ key: "op", kind: "op", title: text, math, fn, x: -150, y, w: 300, h: 40 }, extra));
    y += 40 + 78;                                         // room for the formula below and the next matrix's labels above
    return o;
  };
  const feat = n => `${num(n)} features`;

  const wt = mat("word", "Word table", -W / 2 - 140 - W, W, 520, P && P.word, [M.vocab, w],
    "one per entry in the token list", feat(w), { cut: true, group: "embed", marks: "word" });
  const pt = mat("pos", "Position table", 140, W, 130, P && P.pos, [M.positions, w],
    "one per place in the text", feat(w), { cut: true, group: "embed", marks: "pos" });
  y += 580;
  const e0 = op("copy rows and add", "word row + position row", { group: "embed" });
  join(wt, e0); join(pt, e0);
  const e1 = op("LayerNorm", "rescale each token's numbers", { group: "embed" }, true);
  join(e0, e1);
  let prev = act("x", "X: token vectors", W, N && N.x, [T, w], "one per token", feat(w), { group: "embed" });
  join(e1, prev);
  y += rowH + 110;

  // layers are set out in columns, read top to bottom then left to right, so the whole model fits a screen
  const cols = M.layers > 6 ? 4 : 2, per = Math.ceil(M.layers / cols), colW = Math.max(F, 3 * W + 60) + 330;
  const spans = [];
  let tall = 0;
  for (let l = 0; l < M.layers; l++) {
    const first = blocks.length, start = y;
    const L = P && P.layers[l], A = N && N.layers[l], tag = o => Object.assign({ layer: l }, o);
    const gap = 60, left = -(3 * W + 2 * gap) / 2;
    const q = ["wq", "wk", "wv"].map((k, i) => mat(k, ["W_Q (queries)", "W_K (keys)", "W_V (values)"][i], left + i * (W + gap), W, W,
      L && L[k], [w, w], `${feat(w)} coming in`, `${["query", "key", "value"][i]} features: ${M.heads} heads × ${dh}`, tag({ group: "qkv", strips: M.heads })));
    q[0].heading = { label: `Layer ${l + 1}`, y: y - 40 };
    y += W + 50;
    const m = op("matrix multiply, three times", `Q = X·W_Q   K = X·W_K   V = X·W_V   (each ${T} × ${w})`, tag({ group: "qkv" }));
    q.forEach(b => { join(prev, b); join(b, m); });
    const sc = op("compare every pair of tokens", `scores = Q·Kᵀ ÷ √${dh}   (${T} × ${T}, per head)`, tag({ group: "att" }));
    join(m, sc);
    const sm = op("SOFTMAX along each row", "each row of scores becomes shares adding to 100%", tag({ group: "att" }), true);
    join(sc, sm);
    const S = rowH;
    const att = add(tag({ key: "att", title: "Attention map (after softmax)", x: -S / 2, y, w: S, h: S, kind: "att", data: A, T, shape: [T, T],
      rows: "token that is looking", cols: "token looked at", tokenRows: true, tokenCols: true, group: "att" }));
    join(sm, att); y += S + 50;
    const mx = op("matrix multiply, then join heads", `mixed = shares·V   (${T} × ${dh} per head → ${T} × ${w})`, tag({ group: "att" }));
    join(att, mx);
    const z = act("z", "Mixed values", W, A && A.z, [T, w], "one per token", `${M.heads} heads × ${dh} features`, tag({ group: "att" }));
    join(mx, z); y += rowH + 80;
    const wo = mat("wo", "W_O (projection)", -W / 2, W, W, L && L.wo, [w, w], `${feat(w)} from the heads`, `${feat(w)} out`, tag({ group: "proj" }));
    join(z, wo); y += W + 50;
    const s1 = op("matrix multiply, add the layer's input", "X + mixed·W_O", tag({ group: "proj" }));
    join(wo, s1); join(prev, s1);
    const o1 = op("LayerNorm", "rescale each token's numbers", tag({ group: "proj" }), true);
    join(s1, o1);
    const a = act("a", "a: after attention", W, A && A.a, [T, w], "one per token", feat(w), tag({ group: "proj" }));
    join(o1, a); y += rowH + 100;
    const w1 = mat("w1", "W_1 (widen)", -F / 2, F, W, L && L.w1, [w, M.ffn], `${feat(w)} in`, `${num(M.ffn)} wider features out`, tag({ group: "ffn" }));
    join(a, w1); y += W + 50;
    const o2 = op("matrix multiply, add bias", `a·W_1 + b   (${T} × ${num(M.ffn)})`, tag({ group: "ffn" }));
    join(w1, o2);
    const o3 = op("GELU on every number", "a function: small or negative → near 0, large → kept", tag({ group: "ffn" }), true);
    join(o2, o3);
    const h = act("h", "h: wide vectors", F, A && A.h, [T, M.ffn], "one per token", `${num(M.ffn)} wider features`, tag({ group: "ffn" }));
    join(o3, h); y += rowH + 80;
    const w2 = mat("w2", "W_2 (narrow)", -W / 2, W, F, L && L.w2, [M.ffn, w], `${num(M.ffn)} wider features in`, `${feat(w)} out`, tag({ group: "ffn" }));
    join(h, w2); y += F + 50;
    const s4 = op("matrix multiply, add bias, add a", "a + h·W_2 + b", tag({ group: "ffn" }));
    join(w2, s4); join(a, s4);
    const o4 = op("LayerNorm", "rescale each token's numbers", tag({ group: "ffn" }), true);
    join(s4, o4);
    const o = act("o", "Layer output", W, A && A.o, [T, w], "one per token", feat(w), tag({ group: "ffn" }));
    join(o4, o);
    prev = o;
    y += rowH + 170;
    tall = y - start; spans.push([first, blocks.length]);
  }
  const tailStart = blocks.length;
  const av = op("average down the rows", `summary = mean of the ${T} token rows`, { group: "pool" });
  join(prev, av);
  const mean = add({ key: "pooled", title: "Summary", x: -W / 2, y, w: W, h: 22, kind: "act", data: N && N.pooled, shape: [1, w],
    rows: "one: the whole note", cols: feat(w), group: "pool" });
  join(av, mean); y += 130;
  const wa = Math.max(M.nbin * 2, 300), wb = Math.max(M.nlevel * 4, 300);
  const ha = mat("ha", "Head A weights", -wa - 40, wa, W, P && P.ha, [w, M.nbin], `${feat(w)} of the summary`, `${M.nbin} descriptors`, { group: "headA" });
  const hb = mat("hb", "Head B weights", 40, wb, W, P && P.hb, [w, M.nlevel], `${feat(w)} of the summary`, `${M.nlevel} level options`, { group: "headB" });
  join(mean, ha); join(mean, hb); y += W + 50;
  const yo = y;
  const fa = op("SIGMOID on each number", "p = 1 ÷ (1 + e^−(summary·W_A + b)); each stands alone", { group: "headA", x: -wa / 2 - 190 }, true);
  y = yo;
  const fb = op("SOFTMAX within each question", "summary·W_B + b, then each question's options add to 100%", { group: "headB", x: wb / 2 - 110 }, true);
  join(ha, fa); join(hb, fb); y += 20;
  const out = (key, title, x, wide, values, group, cols_) => add({ key, title, x, y, w: wide, h: 30, kind: "prob", data: values,
    shape: [1, group === "headA" ? M.nbin : M.nlevel], rows: "this note", cols: cols_, group, marks: key });
  join(fa, out("pa", "Descriptor probabilities", -wa - 40, wa, N && N.pa, "headA", "descriptors"));
  join(fb, out("pb", "Level probabilities", 40, wb, N && N.pb, "headB", "level options, grouped by question"));

  const move = (from, to, col) => {
    for (const b of blocks.slice(from, to)) {
      b.x += col * colW; b.y -= col * per * tall;
      if (b.heading) { b.heading.x = col * colW; b.heading.y -= col * per * tall; }
    }
  };
  spans.forEach(([a, b], l) => move(a, b, Math.floor(l / per)));
  move(tailStart, blocks.length, cols - 1);

  for (const b of blocks) {
    if (b.kind === "weight" || b.kind === "act") b.img = b.data ? fromShrunk(b.data) : null;
    if (b.kind === "prob" && b.data) b.img = texture(1, b.data.length, i => b.data[i]);
  }
  attention();
}

function attention() {                                   // repaint the attention maps for the chosen head
  for (const b of blocks) if (b.kind === "att" && b.data) {
    const all = b.data.bytes || (b.data.bytes = bytes(b.data.att)), n = b.T * b.T, off = headSel * n;
    b.img = texture(b.T, b.T, i => all[off + i] / 255);
  }
}

/* ---------- camera ---------- */
function project(x, y, z) {                              // orthographic, turned by yaw then tilted by pitch
  const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  const X = x * cy + z * sy, Z = -x * sy + z * cy, Y = (y - cam.y) * cp - Z * sp;
  return [cv.clientWidth / 2 + (X - cam.x) * cam.z, cv.clientHeight / 2 + Y * cam.z, Z * cp + (y - cam.y) * sp];
}
const corners = b => [[b.x, b.y], [b.x + b.w, b.y], [b.x + b.w, b.y + b.h], [b.x, b.y + b.h]].map(p => project(p[0], p[1], b.z));

function frame(list, instant) {                          // move the camera so these blocks fill the view
  const x0 = Math.min(...list.map(b => b.x)), x1 = Math.max(...list.map(b => b.x + b.w));
  const y0 = Math.min(...list.map(b => b.y)), y1 = Math.max(...list.map(b => b.y + b.h));
  const W = cv.clientWidth || 600, H = cv.clientHeight || 600;
  const fit = Math.min((W - 60) / ((x1 - x0) * 1.15), (H - 110) / ((y1 - y0) * 1.06), 3.5);
  // a single step stays large enough to read the words; drag to see the rest
  const z = list.length === blocks.length ? fit : Math.max(fit, Math.min(0.72, (W - 40) / 760));
  const to = { x: (x0 + x1) / 2, y: (y1 - y0) * z > H - 110 ? y0 + (H / 2 - 90) / z : (y0 + y1) / 2, z };
  cancelAnimationFrame(anim);
  if (instant || matchMedia("(prefers-reduced-motion:reduce)").matches) { Object.assign(cam, to); return draw(); }
  const from = { x: cam.x, y: cam.y, z: cam.z }, t0 = performance.now();
  const step = now => {
    const t = Math.min(1, (now - t0) / 600), e = t < 0.5 ? 2 * t * t : 1 - (2 - 2 * t) ** 2 / 2;
    for (const k in to) cam[k] = from[k] + (to[k] - from[k]) * e;
    draw();
    if (t < 1) anim = requestAnimationFrame(step);
  };
  anim = requestAnimationFrame(step);
}

/* ---------- drawing ---------- */
function draw() {
  const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const css = getComputedStyle(document.documentElement), ink = css.getPropertyValue("--ink"), muted = css.getPropertyValue("--muted"),
    line = css.getPropertyValue("--line"), accent = css.getPropertyValue("--accent");
  const lit = b => !focus || (focus.groups.includes(b.group) && (b.layer === undefined || focus.layer === undefined || b.layer === focus.layer));

  g.lineWidth = 1;
  for (const [a, b] of links) {
    const p = project(a.x + a.w / 2, a.y + a.h, a.z), q = project(b.x + b.w / 2, b.y, b.z);
    if (Math.max(p[1], q[1]) < -50 || Math.min(p[1], q[1]) > H + 50) continue;
    g.globalAlpha = lit(a) && lit(b) ? 0.8 : 0.2; g.strokeStyle = accent;
    g.beginPath(); g.moveTo(p[0], p[1]); g.bezierCurveTo(p[0], (p[1] + q[1]) / 2, q[0], (p[1] + q[1]) / 2, q[0], q[1]); g.stroke();
  }
  for (const b of blocks) {
    const c = corners(b); b.screen = c;
    if (Math.max(...c.map(p => p[1])) < -20 || Math.min(...c.map(p => p[1])) > H + 20) continue;
    g.globalAlpha = lit(b) ? 1 : 0.22;
    if (b.kind === "op") { operation(b, c, ink, muted, accent); continue; }
    const [o, r, , d] = c;                                // top-left, top-right, bottom-left: enough for an affine sheet
    g.save();
    g.transform((r[0] - o[0]) / b.w, (r[1] - o[1]) / b.w, (d[0] - o[0]) / b.h, (d[1] - o[1]) / b.h, o[0], o[1]);
    g.fillStyle = "rgba(0,0,0,.14)"; g.fillRect(4, 4, b.w, b.h);          // a little thickness
    if (b.img) { g.imageSmoothingEnabled = false; g.drawImage(b.img, 0, 0, b.w, b.h); }
    else { g.fillStyle = line; g.fillRect(0, 0, b.w, b.h); }
    if (b.strips && b.layer === layerSel && focus && focus.groups.includes("qkv")) {
      g.strokeStyle = ink; g.lineWidth = 0.7;
      for (let i = 1; i < b.strips; i++) { g.beginPath(); g.moveTo(i * b.w / b.strips, 0); g.lineTo(i * b.w / b.strips, b.h); g.stroke(); }
      if (headSel) { g.strokeStyle = "#e0245e"; g.lineWidth = 2; g.strokeRect((headSel - 1) * b.w / b.strips, 0, b.w / b.strips, b.h); }
    }
    if (b.cut) { g.strokeStyle = ink; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(0, b.h * 0.55); g.lineTo(b.w, b.h * 0.55); g.stroke(); g.setLineDash([]); }
    g.strokeStyle = focus && lit(b) ? accent : muted; g.lineWidth = (focus && lit(b) ? 1.6 : 0.6) / cam.z; g.strokeRect(0, 0, b.w, b.h);
    g.restore();
    if (b.w * cam.z > 60) axes(b, o, r, d, ink, muted, lit(b));
  }
  g.globalAlpha = 1; g.fillStyle = muted; g.font = "bold 13px 'PT Sans',system-ui,sans-serif"; g.textAlign = "right";
  for (const b of blocks) if (b.heading) {
    const p = project(b.heading.x - Math.max(M.ffn / 8, M.width * 0.4) - 20, b.heading.y, 0);
    if (p[1] > 45 && p[1] < H && p[0] > 0) g.fillText(b.heading.label, Math.max(62, p[0]), p[1]);
  }
}

const FONT = "'PT Sans',system-ui,sans-serif", FN = "#c2255c";          // functions (softmax, GELU, sigmoid) in raspberry
function operation(b, c, ink, muted, accent) {
  const [o, , far] = c, wide = far[0] - o[0], tall = far[1] - o[1];
  g.fillStyle = b.fn ? FN : getComputedStyle(document.documentElement).getPropertyValue("--bg");
  g.strokeStyle = b.fn ? FN : accent; g.lineWidth = 1.4;
  g.beginPath(); g.roundRect(o[0], o[1], wide, tall, tall / 2); g.fill(); g.stroke();
  const size = Math.min(13, tall * 0.6);
  if (size < 6) return;
  g.fillStyle = b.fn ? "#fff" : ink; g.font = `bold ${size}px ${FONT}`; g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText(b.title, o[0] + wide / 2, o[1] + tall / 2, wide - 10);
  if (cam.z > 0.55) { g.fillStyle = muted; g.font = `12px ${FONT}`; g.fillText(b.math, o[0] + wide / 2, far[1] + 13 * Math.min(1, cam.z)); }
  g.textBaseline = "alphabetic";
}

const word = i => { const t = N.tokens[i]; return t === "<s>" ? "start" : t === "</s>" ? "end" : t; };
function axes(b, o, r, d, ink, muted, lit) {              // what runs down, what runs across, and where the words sit
  const wide = r[0] - o[0], tall = d[1] - o[1];
  g.textBaseline = "alphabetic"; g.textAlign = "left"; g.fillStyle = ink; g.font = `bold 12px ${FONT}`;
  const roomy = wide > 90 && lit, space = wide + 40 * cam.z;
  g.fillText(b.title, o[0], o[1] - (roomy ? 20 : 5), roomy ? space : undefined);
  if (!roomy) return;
  g.font = `12px ${FONT}`; g.fillStyle = muted;
  g.fillText(`columns → ${b.cols}`, o[0], o[1] - 5, space);
  g.save(); g.translate(r[0] + 13, o[1]); g.rotate(Math.PI / 2); g.fillText(`rows ↓ ${b.rows}`, 0, 0, Math.max(tall, 90)); g.restore();
  if (!N) return;
  const n = N.tokens.length, size = Math.min(12, tall / n * 0.95);
  g.fillStyle = ink; g.textBaseline = "middle";
  if (b.tokenRows && size >= 7) {
    g.textAlign = "right"; g.font = `${size}px ${FONT}`;
    N.tokens.forEach((_, i) => g.fillText(word(i), o[0] - 5, o[1] + (i + 0.5) * tall / n));
  }
  if (b.tokenCols && size >= 7) {
    g.textAlign = "left"; g.font = `${size}px ${FONT}`;
    N.tokens.forEach((_, i) => { g.save(); g.translate(o[0] + (i + 0.5) * wide / n, d[1] + 5); g.rotate(Math.PI / 2); g.fillText(word(i), 0, 0); g.restore(); });
  }
  if (b.marks === "word" || b.marks === "pos") {          // arrows to the rows this note actually uses
    const total = b.marks === "word" ? M.vocab : M.positions;
    const list = N.ids.map((id, i) => ({ row: b.marks === "word" ? id : (N.follow.tokens[i].position), i }))
      .slice(1, b.marks === "word" ? 9 : 5).sort((a, z) => a.row - z.row);
    let last = -1e9;
    g.font = `12px ${FONT}`; g.textAlign = "right"; g.strokeStyle = FN; g.lineWidth = 1;
    for (const m of list) {
      const exact = o[1] + (m.row / total) * tall, at = Math.max(exact, last + 14); last = at;
      g.fillText(`“${word(m.i)}” → row ${num(m.row)}`, o[0] - 18, at);
      g.beginPath(); g.moveTo(o[0] - 15, at); g.lineTo(o[0], exact); g.lineTo(o[0] + wide, exact); g.stroke();
    }
  }
  if ((b.marks === "pa" || b.marks === "pb") && b.data) {   // name the strongest answers under their columns
    let names = M.binary;
    if (b.marks === "pb") names = Object.entries(M.levelq).flatMap(([q, opts]) => opts.map(x => q + "__" + x));
    const best = b.data.map((p, j) => [p, j]).sort((a, z) => z[0] - a[0]).slice(0, 4);
    g.textAlign = "left"; g.font = `12px ${FONT}`;
    best.forEach(([p, j], k) => {
      const x = o[0] + (j + 0.5) * wide / b.data.length, yy = d[1] + 16 + k * 15;
      g.strokeStyle = FN; g.beginPath(); g.moveTo(x, d[1]); g.lineTo(x, yy - 4); g.stroke();
      g.fillText(`${names[j].split("__").slice(-2).join(" ").replace(/_/g, " ")} ${Math.round(p * 100)}%`, x + 3, yy);
    });
  }
  g.textBaseline = "alphabetic";
}

/* ---------- pointer ---------- */
const inside = (pt, poly) => poly.reduce((hit, a, i) => {
  const b = poly[(i + 1) % poly.length];
  return (a[1] > pt[1]) !== (b[1] > pt[1]) && pt[0] < (b[0] - a[0]) * (pt[1] - a[1]) / (b[1] - a[1]) + a[0] ? !hit : hit;
}, false);
const at = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };

function zoom(f, p) {
  p = p || [cv.clientWidth / 2, cv.clientHeight / 2];
  const z = Math.min(8, Math.max(0.02, cam.z * f)), dx = p[0] - cv.clientWidth / 2, dy = p[1] - cv.clientHeight / 2;
  cam.x += dx / cam.z - dx / z; cam.y += (dy / cam.z - dy / z) / Math.cos(cam.pitch); cam.z = z;
  draw();
}
cv.addEventListener("wheel", e => { e.preventDefault(); cancelAnimationFrame(anim); zoom(Math.exp(-e.deltaY * 0.0015), at(e)); }, { passive: false });
const down = new Map(); let span = 0;
cv.onpointerdown = e => { cv.setPointerCapture(e.pointerId); down.set(e.pointerId, at(e)); cancelAnimationFrame(anim); $("tip").style.display = "none"; };
cv.onpointerup = cv.onpointercancel = e => { down.delete(e.pointerId); span = 0; };
cv.onpointerleave = () => { $("tip").style.display = "none"; };
cv.onpointermove = e => {
  const p = at(e), old = down.get(e.pointerId);
  if (!old) return tip(p);
  down.set(e.pointerId, p);
  if (down.size === 2) {
    const [a, b] = [...down.values()], s = Math.hypot(a[0] - b[0], a[1] - b[1]);
    if (span) zoom(s / span, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]);
    span = s; return;
  }
  cam.x -= (p[0] - old[0]) / cam.z; cam.y -= (p[1] - old[1]) / cam.z; draw();
};
function tip(p) {
  const el = $("tip"), b = blocks.slice().reverse().find(b => b.screen && inside(p, b.screen));
  if (!b) { el.style.display = "none"; return; }
  let more = "";
  if (b.kind === "op") {
    el.innerHTML = `<b>${esc(b.title)}</b>${b.layer !== undefined ? ` · layer ${b.layer + 1}` : ""}<br><code>${esc(b.math)}</code>`;
    return place(el, p);
  }
  const [o, r, , d] = b.screen, ax = r[0] - o[0], ay = r[1] - o[1], bx = d[0] - o[0], by = d[1] - o[1], det = ax * by - bx * ay;
  const u = ((p[0] - o[0]) * by - (p[1] - o[1]) * bx) / det, v = ((p[1] - o[1]) * ax - (p[0] - o[0]) * ay) / det;
  const clamp = (x, n) => Math.min(n - 1, Math.max(0, Math.floor(x * n)));
  if (N && b.kind === "att" && b.data && b.data.bytes) {
    const i = clamp(v, b.T), j = clamp(u, b.T), x = b.data.bytes[headSel * b.T * b.T + i * b.T + j];
    more = `<br><b>“${esc(N.tokens[i])}”</b> looks at <b>“${esc(N.tokens[j])}”</b>: ${Math.round(x / 2.55)}%`;
  } else if (N && b.kind === "act" && b.shape[0] > 1) more = `<br>Row: token <b>“${esc(N.tokens[clamp(v, N.tokens.length)])}”</b>`;
  else if (b.kind === "prob" && b.data) {
    const j = clamp(u, b.data.length);
    let name = M.binary[j];
    if (b.key === "pb") { let k = j; for (const [q, opts] of Object.entries(M.levelq)) { if (k < opts.length) { name = q + "__" + opts[k]; break; } k -= opts.length; } }
    more = `<br><b>${esc(name.split("__").join(" › ").replace(/_/g, " "))}</b>: ${Math.round(b.data[j] * 100)}%`;
  }
  el.innerHTML = `<b>${esc(b.title)}</b>${b.layer !== undefined ? ` · layer ${b.layer + 1}` : ""}<br>${num(b.shape[0])} × ${num(b.shape[1])}${b.count ? ` = ${num(b.count)} weights` : ""}<br><b>Rows ↓</b> ${esc(b.rows)}<br><b>Columns →</b> ${esc(b.cols)}${more}${b.img ? "" : '<br><span class="dim">No picture: not trained yet.</span>'}`;
  place(el, p);
}
function place(el, p) {
  el.style.display = "block";
  el.style.left = Math.min(p[0] + 14, cv.clientWidth - el.offsetWidth - 6) + "px";
  el.style.top = Math.min(p[1] + 14, cv.clientHeight - el.offsetHeight - 6) + "px";
}

/* ---------- the walk-through ---------- */
const params = () => M.params || (M.vocab + M.positions) * M.width + M.layers * (4 * M.width * M.width + 2 * M.width * M.ffn) + M.width * (M.nbin + M.nlevel);
const toks = () => N ? `<p class="toks">${N.tokens.map(t => `<span>${esc(t)}</span>`).join("")}</p>` : "";
function top5() {
  if (!N) return "";
  return `<table>${N.pa.map((p, j) => [p, j]).sort((a, b) => b[0] - a[0]).slice(0, 5)
    .map(([p, j]) => `<tr><td>${esc(M.binary[j].split("__").join(" › ").replace(/_/g, " "))}</td><td>${Math.round(p * 100)}%</td></tr>`).join("")}</table>`;
}
function levels5() {
  if (!N) return "";
  let k = 0;
  return `<table>${Object.entries(M.levelq).slice(0, 6).map(([q, opts]) => {
    const p = N.pb.slice(k, k += opts.length), i = p.indexOf(Math.max(...p));
    return `<tr><td>${esc(q.split("__").pop().replace(/_/g, " "))}</td><td>${esc(opts[i].replace(/_/g, " "))} (${Math.round(p[i] * 100)}%)</td></tr>`;
  }).join("")}</table>`;
}
const table = (head, rows) => `<table class="ax"><tr>${head.map(h => `<th>${h}</th>`).join("")}</tr>${rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join("")}</tr>`).join("")}</table>`;
const axesTable = rows => `<h3>What the axes mean</h3>${table(["Matrix", "Rows ↓", "Columns →"], rows)}`;
const ops = list => `<h3>Operations, in order</h3><ol class="ops">${list.map(([text, fn]) => `<li${fn ? ' class="fn"' : ""}>${text}</li>`).join("")}</ol>`;
const T_ = () => N ? N.tokens.length : "T";
const eg = () => N ? Math.min(3, N.tokens.length - 2) : 0;                   // an example token of this note
const egw = () => N ? `“${esc(word(eg()))}”` : "a token";
function strongest() {                                    // where the example token looks most in layer 1
  if (!N) return "";
  const L = N.layers[layerSel], all = L.bytes || (L.bytes = bytes(L.att)), n = N.tokens.length;
  const row = [...all.slice((headSel * n + eg()) * n, (headSel * n + eg() + 1) * n)];
  const j = row.indexOf(Math.max(...row));
  return `<p class="eg">Row ${egw()}, column “${esc(word(j))}”: ${Math.round(row[j] / 2.55)}% (layer ${layerSel + 1}).</p>`;
}
const EXTRA = {
  1: () => ops([["cut the text into tokens (fixed merge list)"], ["replace each token by its number in the list"]]),
  2: () => ops([["copy row <i>token number</i> of the word table"], ["copy row <i>position</i> of the position table"], ["add them (plus a small segment row)"], ["LayerNorm: rescale each token's numbers", true]])
    + axesTable([["Word table", `one per token in the list (${num(M.vocab)})`, `${M.width} features`], ["Position table", `one per place (${num(M.positions)})`, `${M.width} features`], ["X", `this note's ${T_()} tokens`, `${M.width} features`]])
    + (N ? `<p class="eg">${egw()} is token number ${num(N.ids[eg()])}: row ${num(N.ids[eg()])} of the word table becomes row ${eg() + 1} of X.</p>` : "")
    + `<p class="dim">A “feature” is one of ${M.width} learned numbers. Single features usually have no name we can give them.</p>`,
  3: () => ops([[`Q = X · W_Q &nbsp;[${T_()} × ${M.width}] · [${M.width} × ${M.width}]`], ["K = X · W_K"], ["V = X · W_V"], [`cut each into ${M.heads} heads of ${M.width / M.heads} columns`]])
    + axesTable([["X (going in)", "tokens", "features"], ["W_Q, W_K, W_V", "features coming in", "query / key / value features"], ["Q, K, V (coming out)", "tokens", `${M.heads} heads × ${M.width / M.heads}`]])
    + `<p class="eg">${egw()} is a <b>row</b> of X, and comes out as a row of Q, of K and of V. The weight matrices have no words on either axis: they are the same for every word.</p>`,
  4: () => ops([[`scores = Q · Kᵀ &nbsp;(${T_()} × ${T_()})`], [`divide by √${M.width / M.heads}`], ["<b>SOFTMAX</b> along each row", true], ["mixed = shares · V"], ["join the heads side by side"]])
    + axesTable([["Attention map", "token that is looking", "token looked at"], ["Mixed values", "tokens", "features, head by head"]]) + strongest()
    + `<p><b>Softmax</b> turns a row of any scores into positive shares adding to 100%: <code>e^score ÷ sum of e^scores</code>.</p>`,
  5: () => ops([["mixed · W_O"], ["add what came into the layer (X)"], ["LayerNorm", true]]) + axesTable([["W_O", "features from the heads", "features out"], ["a", "tokens", "features"]]),
  6: () => ops([[`a · W_1 + b &nbsp;(widen to ${num(M.ffn)})`], ["<b>GELU</b> on every number", true], [`· W_2 + b &nbsp;(back to ${M.width})`], ["add a, then LayerNorm", true]])
    + axesTable([["W_1", "features in", "wider features out"], ["h", "tokens", "wider features"], ["W_2", "wider features in", "features out"], ["Layer output", "tokens", "features"]])
    + `<p class="dim">No softmax here. Each token's row is calculated on its own.</p>`,
  7: () => `<p>Softmax is used <b>inside the attention of every layer</b>, once per head (${M.layers} × ${M.heads} = ${M.layers * M.heads} times per note), and once more at the very end in head B.</p>`,
  8: () => ops([["average down each column, over all token rows"]]) + axesTable([["Layer output", "tokens", "features"], ["Summary", "one: the whole note", "features"]]) + `<p class="dim">After this, there are no word rows any more.</p>`,
  9: () => ops([["summary · W_A + b: one score per descriptor"], ["<b>SIGMOID</b> on each score on its own (not softmax)", true]])
    + axesTable([["Head A weights", "summary features", "descriptors"], ["Probabilities", "this note", "descriptors"]])
    + `<p class="dim">Several descriptors can be true at once, so their percentages need not add to 100%.</p>`,
  10: () => ops([["summary · W_B + b: one score per option"], ["<b>SOFTMAX</b> separately within each question", true]])
    + axesTable([["Head B weights", "summary features", "level options"], ["Probabilities", "this note", "options, grouped by question"]])
    + `<p class="dim">A wine has one body level, so the options of a question share 100%.</p>`,
};
const CHAPTERS = [
  ["The whole model", [], () => `<p>This is our <b>student</b> as a flat map of its vectors and matrices. A tasting note enters at the top and answers leave at the bottom. Square sheets are <b>matrices</b>. Rounded boxes are <b>operations</b>: white ones are plain arithmetic (multiply, add), <b class="fnc">raspberry</b> ones are functions (softmax, GELU, sigmoid, LayerNorm).</p>
    <p>The layers run <b>down each column</b>, then continue at the top of the next.</p>
    <p><b>${(params() / 1e6).toFixed(0)} million</b> weights · <b>${M.layers}</b> layers · <b>${M.width}</b> numbers per token · <b>${M.heads}</b> attention heads.</p>
    <p>Every matrix is drawn rows down, columns across. <b style="color:var(--accent)">Teal</b> cells are positive and <b style="color:#c47d14">amber</b> negative. Each cell is the <b>average</b> of a patch of numbers: the real sheets are far finer.</p>
    <p class="dim">Unlike a chatbot, it does not predict the next word. It reads the whole note at once and answers fixed questions.</p>`],
  ["Tokens", ["embed"], () => `<p>The note is cut into pieces from a fixed list of ${num(M.vocab)}. Each piece is a row number.</p>${toks()}<p class="dim">“${esc(notes[+$("note").value].text)}”</p>`],
  ["Embedding", ["embed"], () => `<p>Each token's row is copied out of the <b>word table</b>, a row from the <b>position table</b> is added, and the result is rescaled.</p>
    <p>The result is the matrix <b>X</b>: ${N ? N.tokens.length + " rows" : "one row per token"} × ${M.width} columns.</p>`],
  ["Queries, keys, values", ["qkv"], () => `<p>X is multiplied by three weight matrices, giving each token a <b>query</b> (what it seeks), a <b>key</b> (what it offers) and a <b>value</b> (what it passes on).</p>
    <p><code>Q = X · W_Q</code> <code>K = X · W_K</code> <code>V = X · W_V</code></p>
    <p>The lines mark the ${M.heads} heads. Each works with its own ${M.width / M.heads} columns.</p>`],
  ["Attention map", ["att"], () => `<p>Every query is compared with every key. The scores are turned into percentages, and each token takes that share of the others' values.</p>
    <p><code>softmax(Q · Kᵀ / √${M.width / M.heads}) · V</code></p>
    <p>Point at a cell to read who looks at whom. Change the <b>attention head</b> and <b>layer</b> above the picture. Darker means a larger share.</p>
    <p class="dim">Every token may look both left and right. A chatbot may only look left.</p>`],
  ["Projection and add", ["proj"], () => `<p><b>W_O</b> blends the heads' findings. The result is <b>added</b> to what came into the layer, then rescaled (layer normalisation).</p>
    <p class="dim">The normalisation has a few weights of its own, too small to draw.</p>`],
  ["Feed forward", ["ffn"], () => `<p>Each token is now treated alone: <b>widen</b> to ${num(M.ffn)} numbers, bend each one, <b>narrow</b> back to ${M.width}. Add and normalise again.</p>
    <p><code>out = GELU(a · W_1) · W_2 + a</code></p><p>These two matrices hold most of a layer's weights.</p>`],
  [() => `All ${M.layers} layers`, ["qkv", "att", "proj", "ffn"], () => `<p>The same plan repeats ${M.layers} times, each layer with its <b>own</b> weights. Like plates in a column, each works on the result of the one below it, though a layer re-mixes rather than concentrates.</p>`, "all"],
  ["One summary", ["pool"], () => `<p>The final token rows are <b>averaged</b> into a single row of ${M.width} numbers. Everything the heads know about the note is in this row.</p>`],
  ["Head A: descriptors", ["headA"], () => `<p>The summary is multiplied by one column per descriptor. A squashing function turns each result into a probability.</p><p class="dim">Highest for this note:</p>${top5()}`],
  ["Head B: levels", ["headB"], () => `<p>A second head answers the level questions. Within each question the options share 100%.</p>${levels5()}
    <p class="dim">The teacher, Jev, answered these same questions; training nudged every sheet until the student's answers came close to Jev's.</p>`],
  ["A smaller bottle", [], () => M.planned
    ? `<p>The planned <b>MiniLM</b> student: the same plan with half the layers and half the width, about ${(params() / 1e6).toFixed(0)} million weights.</p><p>It has not been trained, so its sheets are blank and its accuracy unknown.</p><button class="b pri" id="swap">Back to the trained model</button>`
    : `<p>Distillation can train a <b>smaller</b> student to copy the same teacher. Compare the shapes.</p><button class="b pri" id="swap">Show the planned MiniLM shapes</button>
       <p><a href="distill.html#m-dist">How the learning step works →</a></p>`],
];

function show(i, move) {
  chapter = Math.max(0, Math.min(CHAPTERS.length - 1, i));
  const [title, groups, body, all] = CHAPTERS[chapter];
  const name = t => typeof t === "function" ? t() : t;
  focus = groups.length ? { groups, layer: all ? undefined : layerSel } : null;
  $("count").textContent = `${chapter + 1} / ${CHAPTERS.length}`;
  $("prev").disabled = chapter === 0; $("next").disabled = chapter === CHAPTERS.length - 1;
  $("text").innerHTML = `<h2>${esc(name(title))}</h2>${body()}${EXTRA[chapter] ? EXTRA[chapter]() : ""}<div id="toc">${CHAPTERS.map((c, j) => `<button class="${j === chapter ? "on" : ""}" data-c="${j}">${j + 1}. ${esc(name(c[0]))}</button>`).join("")}</div>`;
  $("text").scrollTop = 0;
  if (move !== false) go(); else draw();
}
function go() {
  const list = focus ? blocks.filter(b => focus.groups.includes(b.group) && (b.layer === undefined || focus.layer === undefined || b.layer === focus.layer)) : blocks;
  frame(list.length ? list : blocks);
}
$("text").onclick = e => {
  if (e.target.dataset.c) show(+e.target.dataset.c);
  if (e.target.id === "swap") { $("model").value = M.planned ? 0 : $("model").options.length - 1; load(); }
};
$("prev").onclick = () => show(chapter - 1);
$("next").onclick = () => show(chapter + 1);
$("zin").onclick = () => zoom(1.35);
$("zout").onclick = () => zoom(1 / 1.35);
$("fit").onclick = () => frame(blocks);
$("theme").onclick = () => { const d = document.documentElement.dataset; d.theme = d.theme === "dark" ? "light" : "dark"; build(); draw(); };
$("layer").onchange = () => { layerSel = +$("layer").value; show(chapter < 3 || chapter > 6 ? 3 : chapter); };
$("head").onchange = () => { headSel = +$("head").value; attention(); show(chapter === 3 ? 3 : 4, chapter !== 3 && chapter !== 4); };
$("model").onchange = () => load();
$("note").onchange = () => load(true);
document.addEventListener("keydown", e => {
  if (/SELECT|INPUT/.test(e.target.tagName)) return;
  if (e.key === "ArrowRight") show(chapter + 1);
  if (e.key === "ArrowLeft") show(chapter - 1);
});
new ResizeObserver(() => M && draw()).observe($("stage"));

/* ---------- data ---------- */
async function getJSON(u) {
  if (cache[u]) return cache[u];
  const r = await fetch(u, { cache: "no-cache" });
  if (!r.ok) throw new Error(u + ": " + r.status);
  return (cache[u] = await r.json());
}
let REG = [];
async function load(keepView) {
  try {
    const entry = REG[+$("model").value];
    M = entry.planned ? Object.assign({}, entry) : Object.assign({ id: entry.id }, await getJSON(`data/model/${entry.id}/model.json`));
    if (M.notes) notes = M.notes;
    N = M.planned ? null : await getJSON(`data/model/${M.id}/note${+$("note").value}.json`);
    layerSel = Math.min(layerSel, M.layers - 1);
    $("layer").innerHTML = Array.from({ length: M.layers }, (_, i) => `<option value="${i}">${i + 1}</option>`).join("");
    $("layer").value = layerSel;
    $("head").innerHTML = `<option value="0">average of all</option>` + Array.from({ length: M.heads }, (_, i) => `<option value="${i + 1}">${i + 1}</option>`).join("");
    $("head").value = headSel;
    $("note").disabled = !!M.planned;
    build();
    show(chapter, !keepView);
    journey();
  } catch (e) {
    $("text").textContent = "The model data could not be loaded (" + e.message + "). Serve this folder over HTTP and build the data with src/build_model_view.py.";
  }
}
(async () => {
  try {
    REG = (await getJSON("data/model/models.json")).models.concat([PLANNED]);
    $("model").innerHTML = REG.map((m, i) => `<option value="${i}">${esc(m.name)}</option>`).join("");
    const first = await getJSON(`data/model/${REG[0].id}/model.json`);
    $("note").innerHTML = $("jnote").innerHTML = first.notes.map((n, i) => `<option value="${i}">${esc(n.title)}</option>`).join("");
    await load(true);
    frame(blocks, true);
  } catch (e) {
    $("text").textContent = "The model data could not be loaded (" + e.message + ").";
  }
})();
