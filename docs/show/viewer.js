"use strict";
// The strip is one very wide picture cut into square tiles at several sizes. No outside code, nothing is sent anywhere.
const $ = id => document.getElementById(id);
const view = $("view"), map = $("map");
let M, W, H, scale, cx, cy, showSure = false, dpr = 1, vw = 0, vh = 0, mark = null, pending = false;
const tiles = new Map(), turnData = new Map();

fetch("index.json").then(r => r.json()).then(start).catch(e => { document.body.textContent = "Could not load the strip (" + e + "). Open it through a web server, not as a file."; });

function start(index) {
  M = index; W = M.levels[0].w; H = M.levels[0].h;
  $("credit").textContent = M.credit;
  for (const [w] of M.turns) $("turn").add(new Option("turn " + w, w));
  $("turn").insertBefore(new Option("go to turn", ""), $("turn").firstChild); $("turn").value = "";
  const present = k => M.area_cm2[M.names[k]] > 0 || k == "6";
  $("legend").innerHTML = ["1", "4", "5", "3", "6"].filter(present).map(k => `<div><i style="background:rgb(${M.rgb[k]})"></i>${M.names[k]}${k == "6" ? " (bare background)" : ""}</div>`).join("") +
    "<div style='font-size:11px;margin-top:4px'>Colours are the marks of the released sheets: how sure the turn number is. Turns 15 to 57 rest on sure crossings only and carry no mark.</div>";
  resize(); home(); bind(); $("sure").onclick();                 // the marks are on from the start
}

function home() { scale = Math.max(vh / (H * 1.08), minScale()); cy = H / 2; cx = vw / 2 / scale; if (M.band) toBand(); draw(); }
function toBand() {                                         // a trial that shows only a band: go to where it has something
  const L = M.levels.length - 1, l = M.levels[L], nx = Math.ceil(l.w / M.tile), k = l.have.indexOf("1");
  if (k >= 0) cx = (k % nx + .5) * M.tile * 2 ** L;
}
const minScale = () => vw / W;
function clamp() {
  scale = Math.min(Math.max(scale, minScale()), 6);
  const hw = vw / 2 / scale;
  cx = W * scale <= vw ? W / 2 : Math.min(Math.max(cx, hw), W - hw);
  cy = Math.min(Math.max(cy, 0), H);
}
function resize() {
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  for (const c of [view, map]) { c.width = Math.round(c.clientWidth * dpr); c.height = Math.round(c.clientHeight * dpr); }
  vw = view.clientWidth; vh = view.clientHeight;
}
function tile(kind, L, x, y) {
  const key = kind + "/" + L + "/" + x + "_" + y;
  let t = tiles.get(key);
  if (!t) {
    t = new Image(); t.onload = draw; t.src = key + (kind == "t" ? ".webp" : ".png"); tiles.set(key, t);
    if (tiles.size > 500) for (const [k, v] of tiles) { if (tiles.size <= 400) break; if (!k.includes("/" + (M.levels.length - 1) + "/")) tiles.delete(k); }
  } else { tiles.delete(key); tiles.set(key, t); }
  return t.complete && t.naturalWidth ? t : null;
}
function draw() { if (!pending) { pending = true; requestAnimationFrame(paint); } }

function level(ctx, kind, L, s, ox, oy, cw, ch) {
  const l = M.levels[L], k = 2 ** L, T = M.tile, nx = Math.ceil(l.w / T), ny = Math.ceil(l.h / T), span = T * k * s;
  for (let y = Math.max(0, Math.floor(-oy / span)); y < ny && y * span + oy < ch; y++)
    for (let x = Math.max(0, Math.floor(-ox / span)); x < nx && x * span + ox < cw; x++) {
      if (l.have[y * nx + x] != "1") continue;
      const t = tile(kind, L, x, y);
      if (!t) continue;
      const snap = v => Math.round(v * dpr) / dpr;              // neighbouring tiles share their edge: no seam, no overlap
      const a = snap(x * span + ox), b = snap(y * span + oy);
      ctx.drawImage(t, a, b, snap(x * span + ox + t.naturalWidth * k * s) - a, snap(y * span + oy + t.naturalHeight * k * s) - b);
    }
}
function paint() {
  pending = false; clamp();
  const ctx = view.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, vw, vh);
  const L = Math.min(M.levels.length - 1, Math.max(0, Math.floor(Math.log2(1 / (scale * Math.min(dpr, 1.5)))))) ;
  const ox = vw / 2 - cx * scale, oy = vh / 2 - cy * scale;
  ctx.imageSmoothingEnabled = scale < 2;
  level(ctx, "t", L, scale, ox, oy, vw, vh);
  if (showSure) level(ctx, "c", L, scale, ox, oy, vw, vh);
  // turns
  ctx.font = "12px system-ui,sans-serif"; ctx.textBaseline = "top";
  let last = -1e9;
  for (const [w, x0, n] of M.turns) {
    const a = x0 * M.cell * scale + ox, b = a + n * M.cell * scale;
    if (b < 0 || a > vw) continue;
    ctx.fillStyle = "rgba(28,26,23,.45)"; ctx.fillRect(a, 0, 1, vh);
    const x = Math.max(a, 0) + 3, text = "turn " + w;
    if (x > last && b - x > ctx.measureText(text).width + 4) { const t = ctx.measureText(text).width; ctx.fillStyle = "rgba(255,255,255,.85)"; ctx.fillRect(x - 2, vh - 36, t + 4, 15); ctx.fillStyle = "#1c1a17"; ctx.fillText(text, x, vh - 35); last = x + t + 8; }
  }
  if (mark) { const x = mark[0] * scale + ox, y = mark[1] * scale + oy; ctx.strokeStyle = "#d5323c"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, 7, 0, 7); ctx.stroke(); }
  // scale bar
  const mm = M.px_um / 1000 / scale;                         // millimetres in one screen pixel
  let bar = 1; for (const v of [.1, .2, .5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]) if (v / mm <= Math.min(160, vw * .4)) bar = v;
  const len = bar / mm, label = bar >= 10 ? bar / 10 + " cm" : bar + " mm";
  ctx.fillStyle = "rgba(255,255,255,.9)"; ctx.fillRect(vw - len - 20, vh - 20, len + 14, 18);
  ctx.fillStyle = "#1c1a17"; ctx.fillRect(vw - len - 13, vh - 6, len, 3); ctx.textAlign = "center"; ctx.fillText(label, vw - len / 2 - 13, vh - 19); ctx.textAlign = "left";
  drawMap();
}
function drawMap() {
  const ctx = map.getContext("2d"), w = map.clientWidth, h = map.clientHeight;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  const L = M.levels.length - 1, l = M.levels[L], T = M.tile, k = 2 ** L, nx = Math.ceil(l.w / T), s = w / W;
  for (let i = 0; i < l.have.length; i++) {
    if (l.have[i] != "1") continue;
    const x = i % nx, y = Math.floor(i / nx), t = tile("t", L, x, y);
    if (t) ctx.drawImage(t, x * T * k * s, y * T * k * h / H, t.naturalWidth * k * s + .5, t.naturalHeight * k * h / H + .5);
    if (t && showSure) { const c = tile("c", L, x, y); if (c) ctx.drawImage(c, x * T * k * s, y * T * k * h / H, c.naturalWidth * k * s + .5, c.naturalHeight * k * h / H + .5); }
  }
  ctx.strokeStyle = "#d5323c"; ctx.lineWidth = 2;
  ctx.strokeRect((cx - vw / 2 / scale) * s, 1, Math.max(3, vw / scale * s), h - 2);
}

function zoom(f, x, y) {
  const px = cx + (x - vw / 2) / scale, py = cy + (y - vh / 2) / scale;
  scale = Math.min(Math.max(scale * f, minScale()), 6);
  cx = px - (x - vw / 2) / scale; cy = py - (y - vh / 2) / scale;
  draw();
}

async function turnFile(w, n) {
  if (!turnData.has(w)) turnData.set(w, (async () => {
    const r = await fetch("g/w" + String(w).padStart(3, "0") + ".bin");
    const buf = await new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
    const cls = new Uint8Array(buf, 0, M.rows * n);
    const gr = Math.floor((M.rows - 1) / M.every) + 2, gc = Math.floor((n - 1) / M.every) + 2;
    const xyz = new Uint16Array(buf.slice(M.rows * n, M.rows * n + gr * gc * 6));
    const turn = new Int8Array(buf, M.rows * n + gr * gc * 6, M.rows * n);
    const cert = M.certainty ? new Uint8Array(buf, 2 * M.rows * n + gr * gc * 6) : null;
    return { cls, xyz, turn, cert, gr, gc };
  })());
  return turnData.get(w);
}
async function pick(x, y) {
  const px = cx + (x - vw / 2) / scale, py = cy + (y - vh / 2) / scale;
  const t = M.turns.find(([w, x0, n]) => px >= x0 * M.cell && px < (x0 + n) * M.cell);
  if (!t || py < 0 || py >= H) return close_();
  const [w, x0, n] = t, col = Math.floor(px / M.cell) - x0, row = Math.floor(py / M.cell);
  mark = [px, py]; draw();
  const d = await turnFile(w, n);
  const k = d.cls[row * n + col];
  let rows = `<tr><td>turn</td><td>${w + d.turn[row * n + col]}</td></tr><tr><td>mark</td><td>${k == 3 ? "none: sure crossings only" : k && k != 6 ? M.names[k] : "empty: no sheet given"}</td></tr>`;
  if (M.words.show_certainty && M.certainty && k && k != 6 && d.cert[row * n + col] != 255) rows += `<tr><td>certainty</td><td>${d.cert[row * n + col]} of 100</td></tr>`;
  if (k && k != 6) {
    const fr = (py / M.cell) / M.every, fc = (px / M.cell - x0) / M.every, r0 = Math.min(Math.floor(fr), d.gr - 2), c0 = Math.min(Math.floor(fc), d.gc - 2);
    const sum = [0, 0, 0]; let total = 0;
    for (const [dr, dc] of [[0, 0], [0, 1], [1, 0], [1, 1]]) {
      const i = ((r0 + dr) * d.gc + c0 + dc) * 3, wt = (1 - Math.abs(fr - r0 - dr)) * (1 - Math.abs(fc - c0 - dc)) + 1e-6;
      if (!d.xyz[i]) continue;
      for (let a = 0; a < 3; a++) sum[a] += d.xyz[i + a] * wt;
      total += wt;
    }
    if (total) {
      const [X, Y, Z] = sum.map(v => Math.round(v / total));
      rows += `<tr><td>height</td><td>${(Z * M.vox_um / 1e4).toFixed(2)} cm above the foot of the scan</td></tr><tr><td>x y z</td><td>about ${X}, ${Y}, ${Z} <small>(voxels of ${M.vox_um} &micro;m)</small><br><small>${X * 4}, ${Y * 4}, ${Z * 4} at 2.4 &micro;m</small></td></tr>`;
    }
  }
  $("info").innerHTML = `<table>${rows}</table><button onclick="close_()">close</button>`;
  $("info").style.display = "block";
}
function close_() { $("info").style.display = "none"; mark = null; draw(); }

function bind() {
  const at = e => { const r = view.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  const down = new Map(); let moved = 0;
  view.addEventListener("pointerdown", e => { view.setPointerCapture(e.pointerId); down.set(e.pointerId, at(e)); if (down.size == 1) moved = 0; else moved = 99; });
  view.addEventListener("pointermove", e => {
    const a = down.get(e.pointerId); if (!a) return;
    const b = at(e);
    if (down.size == 1) { cx -= (b[0] - a[0]) / scale; cy -= (b[1] - a[1]) / scale; moved += Math.hypot(b[0] - a[0], b[1] - a[1]); down.set(e.pointerId, b); draw(); return; }
    const o = [...down].find(([id]) => id != e.pointerId)[1];
    const d0 = Math.hypot(a[0] - o[0], a[1] - o[1]), d1 = Math.hypot(b[0] - o[0], b[1] - o[1]);
    cx -= (b[0] - a[0]) / 2 / scale; cy -= (b[1] - a[1]) / 2 / scale; down.set(e.pointerId, b);
    if (d0 > 5) zoom(d1 / d0, (b[0] + o[0]) / 2, (b[1] + o[1]) / 2); else draw();
  });
  const up = e => { if (down.delete(e.pointerId) && e.type == "pointerup" && moved < 6 && !down.size) pick(...at(e)); };
  view.addEventListener("pointerup", up); view.addEventListener("pointercancel", up);
  view.addEventListener("wheel", e => { e.preventDefault(); zoom(Math.exp(-e.deltaY * (e.deltaMode ? .05 : .0015)), ...at(e)); }, { passive: false });
  view.addEventListener("dblclick", e => zoom(2, ...at(e)));
  const jump = e => { const r = map.getBoundingClientRect(); cx = (e.clientX - r.left) / r.width * W; draw(); };
  map.addEventListener("pointerdown", e => { map.setPointerCapture(e.pointerId); jump(e); });
  map.addEventListener("pointermove", e => { if (e.buttons) jump(e); });
  $("plus").onclick = () => zoom(1.6, vw / 2, vh / 2);
  $("minus").onclick = () => zoom(1 / 1.6, vw / 2, vh / 2);
  $("fit").onclick = () => { scale = minScale(); cx = W / 2; cy = H / 2; draw(); };
  $("sure").onclick = () => { showSure = !showSure; $("sure").setAttribute("aria-pressed", showSure); $("legend").style.display = showSure ? "block" : "none"; draw(); };
  $("turn").onchange = e => {
    const t = M.turns.find(([w]) => w == e.target.value); if (!t) return;
    scale = Math.max(vh / (H * 1.08), Math.min(scale, 1)); cx = t[1] * M.cell + vw / 2 / scale; cy = H / 2; draw(); e.target.value = "";
  };
  window.addEventListener("keydown", e => {
    const step = vw / 4 / scale;
    if (e.key == "ArrowLeft") cx -= step; else if (e.key == "ArrowRight") cx += step; else if (e.key == "ArrowUp") cy -= step; else if (e.key == "ArrowDown") cy += step;
    else if (e.key == "+" || e.key == "=") return zoom(1.6, vw / 2, vh / 2); else if (e.key == "-") return zoom(1 / 1.6, vw / 2, vh / 2); else return;
    draw();
  });
  window.addEventListener("resize", () => { resize(); draw(); });
  const q = new URLSearchParams(location.hash.slice(1));      // #turn=100&zoom=1&sure=1 opens a given place
  const first = q.get("turn") || "118"; $("turn").value = first; $("turn").onchange({ target: $("turn") });     // opens where the turns are well filled
  if (q.has("zoom")) { scale = +q.get("zoom"); const t = M.turns.find(([w]) => w == q.get("turn")); if (t) cx = t[1] * M.cell + vw / 2 / scale; }
  if (q.has("x")) cx = +q.get("x");
  if (q.has("y")) cy = +q.get("y");
  if (q.get("sure") === "0") $("sure").onclick();
  if (q.has("pick")) setTimeout(() => pick(...q.get("pick").split(",").map((v, i) => v * [vw, vh][i])), 600);
  draw();
}
