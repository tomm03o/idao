/* Libreria minima di grafici SVG/HTML senza dipendenze. Tutto il testo dei dati passa da textContent. */
"use strict";
const SVGNS = "http://www.w3.org/2000/svg";

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  setAttrs(el, attrs);
  addKids(el, kids);
  return el;
}
function s(tag, attrs, ...kids) {
  const el = document.createElementNS(SVGNS, tag);
  setAttrs(el, attrs);
  addKids(el, kids);
  return el;
}
function setAttrs(el, attrs) {
  if (!attrs) return;
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k === "class") el.setAttribute("class", v);
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (k === "text") el.textContent = v;
    else el.setAttribute(k, v === true ? "" : String(v));
  }
}
function addKids(el, kids) {
  for (const k of kids.flat(Infinity)) {
    if (k === null || k === undefined || k === false) continue;
    el.append(k instanceof Node ? k : document.createTextNode(String(k)));
  }
}

/* ---------------------------------------------------------------- formati */
const fmt = {
  num(v, d) {
    if (v === null || v === undefined || Number.isNaN(v)) return "–";
    if (!Number.isFinite(v)) return v > 0 ? "∞" : "−∞";
    const a = Math.abs(v);
    if (a >= 1e9) return (v / 1e9).toFixed(2) + " G";
    if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e8 ? 0 : 2) + " M";
    if (a >= 1e4) return (v / 1e3).toFixed(a >= 1e5 ? 0 : 1) + " k";
    if (Number.isInteger(v) && d === undefined) return String(v);
    if (d !== undefined) return v.toFixed(d);
    if (a >= 100) return v.toFixed(0);
    if (a >= 10) return v.toFixed(1);
    if (a >= 1) return v.toFixed(2);
    if (a === 0) return "0";
    if (a >= 0.01) return v.toFixed(3);
    return v.toExponential(1);
  },
  int(v) { return v === null || v === undefined ? "–" : Math.round(v).toLocaleString("it-IT"); },
  pct(v, d = 0) { return v === null || v === undefined ? "–" : (v * 100).toFixed(d) + "%"; },
  dur(sec) {
    if (sec === null || sec === undefined || !Number.isFinite(sec)) return "–";
    sec = Math.max(0, sec);
    if (sec < 90) return Math.round(sec) + " s";
    if (sec < 5400) return Math.round(sec / 60) + " min";
    if (sec < 172800) { const hh = Math.floor(sec / 3600); return hh + " h " + String(Math.round((sec % 3600) / 60)).padStart(2, "0") + " min"; }
    return (sec / 86400).toFixed(1) + " g";
  },
  ago(unix) { return unix ? fmt.dur(Date.now() / 1000 - unix) + " fa" : "–"; },
  bytes(b) {
    if (b === null || b === undefined) return "–";
    const u = ["B", "kB", "MB", "GB", "TB"]; let i = 0;
    while (b >= 1000 && i < u.length - 1) { b /= 1000; i++; }
    return (i ? b.toFixed(b >= 100 ? 0 : 1) : b) + " " + u[i];
  },
  time(unix) { return unix ? new Date(unix * 1000).toLocaleString("it-IT", { dateStyle: "short", timeStyle: "medium" }) : "–"; },
  clock(unix) { return new Date(unix * 1000).toLocaleTimeString("it-IT"); },
};

/* ---------------------------------------------------------------- colori */
const _scopes = new Map();
/* Colore per entita': le chiavi hanno la forma "ambito:nome"; ogni ambito assegna le 8 tinte categoriali
   nell'ordine di prima comparsa e poi non le cambia (il colore segue l'entita', mai la sua posizione).
   Oltre l'ottava: grigio neutro (le serie in piu' vanno raggruppate in "altri", non ricolorate). */
function catColor(key) {
  key = String(key);
  const i = key.indexOf(":");
  const scope = i > 0 ? key.slice(0, i) : "";
  let m = _scopes.get(scope);
  if (!m) { m = new Map(); _scopes.set(scope, m); }
  if (!m.has(key)) m.set(key, m.size);
  const n = m.get(key);
  return n < 8 ? `var(--c${n + 1})` : "var(--neutral)";
}
const CAUSE_ORDER = ["starvation", "salt", "cold", "predator", "disease", "age", "violence", "other"];

/* ---------------------------------------------------------------- tooltip */
const tipEl = () => document.getElementById("tip");
function showTip(ev, title, rows) {
  const t = tipEl();
  t.replaceChildren();
  if (title) t.append(h("div", { class: "t" }, title));
  for (const r of rows) {
    t.append(h("div", { class: "r" },
      r.color ? h("i", { class: "k", style: { borderTopColor: r.color } }) : null,
      h("b", null, r.value), h("span", null, r.name || "")));
  }
  t.style.display = "block";
  const pad = 14, W = window.innerWidth, H = window.innerHeight;
  let x = ev.clientX + pad, y = ev.clientY + pad;
  const w = t.offsetWidth, hh = t.offsetHeight;
  if (x + w > W - 8) x = ev.clientX - w - pad;
  if (y + hh > H - 8) y = ev.clientY - hh - pad;
  t.style.left = Math.max(4, x) + "px";
  t.style.top = Math.max(4, y) + "px";
}
function hideTip() { tipEl().style.display = "none"; }

/* ---------------------------------------------------------------- scale */
function niceScale(min, max, n = 5) {
  if (!Number.isFinite(min) || !Number.isFinite(max)) { min = 0; max = 1; }
  if (min === max) { if (min === 0) max = 1; else { min -= Math.abs(min) * 0.1; max += Math.abs(max) * 0.1; } }
  const span = max - min, step0 = span / Math.max(1, n);
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const norm = step0 / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const lo = Math.floor(min / step + 1e-9) * step, hi = Math.ceil(max / step - 1e-9) * step;
  const ticks = [];
  for (let v = lo; v <= hi + step * 1e-6; v += step) ticks.push(Math.abs(v) < step * 1e-9 ? 0 : +v.toPrecision(12));
  return { lo, hi, step, ticks };
}
function bisect(arr, x) { // indice del valore piu' vicino in un array crescente
  let lo = 0, hi = arr.length - 1;
  if (hi < 0) return -1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (arr[m] < x) lo = m; else hi = m; }
  return Math.abs(arr[lo] - x) <= Math.abs(arr[hi] - x) ? lo : hi;
}

/* ---------------------------------------------------------------- legenda */
function legend(items, hidden, onToggle, shape = "key") {
  return h("div", { class: "legend" }, items.map((it) =>
    h("button", { class: hidden.has(it.key) ? "off" : "", type: "button", "aria-pressed": String(!hidden.has(it.key)),
        title: "mostra / nascondi", onclick: () => onToggle(it.key) },
      h("span", { class: shape === "box" ? "box" : "key", style: shape === "box" ? { background: it.color } : { borderTopColor: it.color,
        borderTopStyle: it.dash ? "dashed" : "solid" } }), it.name)));
}

/* ---------------------------------------------------------------- grafico a linee / aree impilate */
/* opts: {series:[{key,name,color,x,y,lo,hi,dash}], height, xFmt, yFmt, yMin, yMax, refs:[{y,label}], stack, area, xTitle,
          legend:true|false, hiddenInit:[keys]} */
function lineChart(opts) {
  const wrap = h("div");
  const hidden = new Set(opts.hiddenInit || []);
  const host = h("div", { class: "chart" });
  const series = opts.series.filter((x) => x.x && x.x.length);
  const showLegend = opts.legend !== false && series.length >= 2;
  const leg = h("div");
  wrap.append(leg, host);
  const draw = () => {
    if (showLegend) leg.replaceChildren(legend(series.map((x) => ({ key: x.key, name: x.name, color: x.color, dash: x.dash })), hidden, (k) => { hidden.has(k) ? hidden.delete(k) : hidden.add(k); draw(); }, opts.stack ? "box" : "key"));
    paint(host, wrap.clientWidth || host.clientWidth);
  };
  let lastW = 0;
  const ro = new ResizeObserver(() => { const w = Math.floor(host.clientWidth); if (w > 40 && w !== lastW) { lastW = w; paint(host, w); } });
  ro.observe(host);
  const vis = () => series.filter((x) => !hidden.has(x.key));
  function paint(el, W) {
    if (!(W > 40)) return;
    const H = opts.height || 210;
    const V = vis();
    const yFmt = opts.yFmt || ((v) => fmt.num(v));
    const xFmt = opts.xFmt || ((v) => fmt.num(v));
    let stackY = null;
    if (opts.stack && V.length) {
      const n = V[0].x.length;
      if (V.every((v) => v.x.length === n)) {
        stackY = []; let acc = new Array(n).fill(0);
        for (const v of V) { const base = acc.slice(); acc = acc.map((a, i) => a + (v.y[i] || 0)); stackY.push({ base, top: acc.slice() }); }
      }
    }
    let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
    V.forEach((v, si) => {
      for (let i = 0; i < v.x.length; i++) {
        xmin = Math.min(xmin, v.x[i]); xmax = Math.max(xmax, v.x[i]);
        const yy = stackY ? stackY[si].top[i] : v.y[i];
        if (yy !== null && yy !== undefined) { ymin = Math.min(ymin, yy); ymax = Math.max(ymax, yy); }
        if (v.lo && v.lo[i] != null) ymin = Math.min(ymin, v.lo[i]);
        if (v.hi && v.hi[i] != null) ymax = Math.max(ymax, v.hi[i]);
      }
    });
    for (const r of opts.refs || []) { ymin = Math.min(ymin, r.y); ymax = Math.max(ymax, r.y); }
    if (!Number.isFinite(xmin)) { el.replaceChildren(h("div", { class: "empty" }, "nessun dato")); return; }
    if (opts.yMin !== undefined) ymin = opts.yMin; else if (ymin >= 0 && opts.zero !== false) ymin = 0;
    if (opts.yMax !== undefined) ymax = opts.yMax;
    const ys = niceScale(ymin, ymax, Math.max(3, Math.floor(H / 48)));
    const xs = niceScale(xmin, xmax === xmin ? xmin + 1 : xmax, Math.max(3, Math.floor(W / 95)));
    const ylab = ys.ticks.map(yFmt);
    const L = Math.max(34, Math.max(...ylab.map((t) => t.length)) * 6.4 + 12), R = 14, T = 8, B = 26;
    const pw = W - L - R, ph = H - T - B;
    const X = (v) => L + ((v - xmin) / ((xmax - xmin) || 1)) * pw;
    const Y = (v) => T + ph - ((v - ys.lo) / ((ys.hi - ys.lo) || 1)) * ph;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": opts.title || "grafico" });
    const g = s("g", { class: "grid" });
    ys.ticks.forEach((t, i) => { g.append(s("line", { x1: L, x2: W - R, y1: Y(t), y2: Y(t) })); svg.append(s("text", { x: L - 6, y: Y(t) + 3.5, "text-anchor": "end" }, ylab[i])); });
    svg.append(g);
    svg.append(s("line", { class: "axis", x1: L, x2: W - R, y1: Y(ys.lo), y2: Y(ys.lo) }));
    xs.ticks.filter((t) => t >= xmin - 1e-9 && t <= xmax + 1e-9).forEach((t) => svg.append(s("text", { x: X(t), y: H - 8, "text-anchor": "middle" }, xFmt(t))));
    V.forEach((v, si) => {
      const col = v.color;
      if (stackY) {
        const { base, top } = stackY[si];
        let d = "";
        v.x.forEach((x, i) => { d += (i ? "L" : "M") + X(x) + " " + Y(top[i]); });
        for (let i = v.x.length - 1; i >= 0; i--) d += "L" + X(v.x[i]) + " " + Y(base[i]);
        svg.append(s("path", { d: d + "Z", style: { fill: col, opacity: 0.9, stroke: "var(--surface)", strokeWidth: "1.5px" } }));
        return;
      }
      if (v.lo && v.hi) {
        let top = "", bot = "";
        const idx = v.x.map((_, i) => i).filter((i) => v.lo[i] != null && v.hi[i] != null);
        idx.forEach((i, k) => { top += (k ? "L" : "M") + X(v.x[i]) + " " + Y(v.hi[i]); });
        for (let k = idx.length - 1; k >= 0; k--) bot += "L" + X(v.x[idx[k]]) + " " + Y(v.lo[idx[k]]);
        if (idx.length) svg.append(s("path", { d: top + bot + "Z", style: { fill: col, opacity: 0.14 } }));
      }
      let d = "", pen = false, lastI = -1;
      v.x.forEach((x, i) => {
        const y = v.y[i];
        if (y === null || y === undefined) { pen = false; return; }
        d += (pen ? "L" : "M") + X(x).toFixed(1) + " " + Y(y).toFixed(1); pen = true; lastI = i;
      });
      if (opts.area && V.length === 1 && d) {
        svg.append(s("path", { d: d + `L${X(v.x[lastI])} ${Y(ys.lo)}L${X(v.x[0])} ${Y(ys.lo)}Z`, style: { fill: col, opacity: 0.1 } }));
      }
      svg.append(s("path", { d, style: { fill: "none", stroke: col, strokeWidth: "2px", strokeLinecap: "round", strokeLinejoin: "round", strokeDasharray: v.dash ? "6 4" : "none" } }));
      if (lastI >= 0) svg.append(s("circle", { cx: X(v.x[lastI]), cy: Y(v.y[lastI]), r: 4, style: { fill: col, stroke: "var(--surface)", strokeWidth: "2px" } }));
    });
    for (const r of opts.refs || []) {
      svg.append(s("line", { x1: L, x2: W - R, y1: Y(r.y), y2: Y(r.y), style: { stroke: "var(--ink2)", strokeWidth: "1.5px", strokeDasharray: "6 4" } }));
      svg.append(s("text", { x: W - R - 2, y: Y(r.y) - 4, "text-anchor": "end" }, `${r.label} ${yFmt(r.y)}`));
    }
    // hover
    const cross = s("line", { y1: T, y2: T + ph, style: { stroke: "var(--ink2)", strokeWidth: "1px", display: "none" } });
    const dots = V.map((v) => s("circle", { r: 4.5, style: { fill: v.color, stroke: "var(--surface)", strokeWidth: "2px", display: "none" } }));
    svg.append(cross, ...dots);
    const hit = s("rect", { x: L, y: T, width: pw, height: ph, style: { fill: "transparent", cursor: "crosshair" }, tabindex: 0 });
    const move = (ev) => {
      const r = svg.getBoundingClientRect();
      const px = (ev.clientX - r.left) * (W / r.width);
      const dx = xmin + ((px - L) / pw) * (xmax - xmin);
      let best = null;
      V.forEach((v) => { const i = bisect(v.x, dx); if (i >= 0) { const d = Math.abs(v.x[i] - dx); if (!best || d < best.d) best = { d, x: v.x[i] }; } });
      if (!best) return;
      const rows = [];
      V.forEach((v, si) => {
        const i = bisect(v.x, best.x);
        const near = i >= 0 && Math.abs(v.x[i] - best.x) <= ((xmax - xmin) / Math.max(1, v.x.length)) * 1.5 + 1e-9;
        const y = near ? (stackY ? v.y[i] : v.y[i]) : null;
        if (near && y != null) {
          const yy = stackY ? stackY[si].top[i] : y;
          dots[si].setAttribute("cx", X(v.x[i])); dots[si].setAttribute("cy", Y(yy)); dots[si].style.display = "";
          let txt = yFmt(y);
          if (v.lo && v.hi && v.lo[i] != null) txt += `  [${yFmt(v.lo[i])} – ${yFmt(v.hi[i])}]`;
          rows.push({ color: v.color, value: txt, name: v.name });
        } else dots[si].style.display = "none";
      });
      cross.setAttribute("x1", X(best.x)); cross.setAttribute("x2", X(best.x)); cross.style.display = "";
      showTip(ev, xFmt(best.x), rows.reverse());
    };
    const leave = () => { cross.style.display = "none"; dots.forEach((d) => (d.style.display = "none")); hideTip(); };
    hit.addEventListener("pointermove", move); hit.addEventListener("pointerleave", leave);
    svg.append(hit);
    el.replaceChildren(svg);
  }
  wrap.redraw = draw;
  wrap.toTable = () => {
    const names = series.map((x) => x.name);
    const xs = [...new Set(series.flatMap((x) => x.x))].sort((a, b) => a - b);
    const idx = series.map((x) => new Map(x.x.map((v, i) => [v, i])));
    const step = Math.max(1, Math.floor(xs.length / 400));
    return { head: [opts.xName || "x", ...names], rows: xs.filter((_, i) => i % step === 0).map((x) => [(opts.xFmt || fmt.num)(x), ...series.map((sr, k) => { const i = idx[k].get(x); return i === undefined || sr.y[i] == null ? "–" : (opts.yFmt || fmt.num)(sr.y[i]); })]) };
  };
  draw();
  return wrap;
}

/* ---------------------------------------------------------------- barre orizzontali (HTML) */
/* items: [{label, value, value2, color, color2, tip, text}] — value2 = barra gemella (es. livello di caso) */
function hbars(items, opts = {}) {
  const vf = opts.fmt || ((v) => fmt.num(v));
  const max = opts.max ?? Math.max(1e-12, ...items.flatMap((i) => [i.value || 0, i.value2 || 0]));
  const pair = items.some((i) => i.value2 !== undefined && i.value2 !== null);
  const box = h("div");
  if (!items.length) return h("div", { class: "empty" }, opts.empty || "nessun dato");
  for (const it of items) {
    const row = h("div", { class: "hbar" },
      h("div", { class: "l", title: it.label }, it.label),
      h("div", { class: "tr" + (pair ? " pair" : "") },
        h("div", { style: { width: Math.max(0, Math.min(100, ((it.value || 0) / max) * 100)) + "%", background: it.color || "var(--c1)" } }),
        pair && it.value2 != null ? h("div", { class: "b2", style: { width: Math.max(0, Math.min(100, (it.value2 / max) * 100)) + "%", background: it.color2 || "var(--neutral)" } }) : null),
      h("div", { class: "v" }, it.text ?? vf(it.value)));
    row.addEventListener("pointermove", (ev) => showTip(ev, it.label, it.tip || [{ value: vf(it.value), name: opts.name || "" }, ...(it.value2 != null ? [{ value: vf(it.value2), name: opts.name2 || "" }] : [])]));
    row.addEventListener("pointerleave", hideTip);
    box.append(row);
  }
  box.toTable = () => ({ head: ["voce", opts.name || "valore", ...(pair ? [opts.name2 || "confronto"] : [])], rows: items.map((i) => [i.label, i.text ?? vf(i.value), ...(pair ? [i.value2 == null ? "–" : vf(i.value2)] : [])]) });
  return box;
}

/* ---------------------------------------------------------------- istogramma */
function histogram(counts, lo, hi, opts = {}) {
  const W = opts.width || 300, H = opts.height || 90, n = counts.length, mx = Math.max(1, ...counts);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H + 18}`, width: "100%", role: "img", "aria-label": opts.title || "istogramma" });
  const bw = (W - 8) / n;
  counts.forEach((c, i) => {
    const hh = (c / mx) * (H - 4);
    const r = s("rect", { x: 4 + i * bw + 1, y: H - hh, width: Math.max(1, bw - 2), height: hh, rx: 3, style: { fill: opts.color || "var(--c1)" } });
    r.addEventListener("pointermove", (ev) => showTip(ev, `${fmt.num(lo + ((hi - lo) * i) / n)} – ${fmt.num(lo + ((hi - lo) * (i + 1)) / n)}`, [{ value: fmt.int(c), name: "agenti" }]));
    r.addEventListener("pointerleave", hideTip);
    svg.append(r);
  });
  svg.append(s("line", { class: "axis", x1: 4, x2: W - 4, y1: H, y2: H }));
  svg.append(s("text", { x: 4, y: H + 13 }, fmt.num(lo)), s("text", { x: W - 4, y: H + 13, "text-anchor": "end" }, fmt.num(hi)));
  return svg;
}

/* ---------------------------------------------------------------- sparkline */
function spark(values, opts = {}) {
  const W = opts.width || 120, H = opts.height || 26;
  const v = values.filter((x) => x != null);
  if (v.length < 2) return h("span", { class: "tiny" }, "–");
  const mn = opts.min ?? Math.min(...v), mx = opts.max ?? Math.max(...v);
  const pts = values.map((y, i) => (y == null ? null : [(i / (values.length - 1)) * (W - 4) + 2, H - 3 - ((y - mn) / (mx - mn || 1)) * (H - 6)])).filter(Boolean);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, "aria-hidden": "true" });
  svg.append(s("path", { d: pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(""), style: { fill: "none", stroke: opts.color || "var(--c1)", strokeWidth: "1.6px", strokeLinejoin: "round" } }));
  return svg;
}

/* ---------------------------------------------------------------- strip plot per seed */
/* groups: [{label,color,points:[{v,seed,seedIndex,nullMean,nullSd,z,p}],nullMean,nullSd}] */
function stripChart(groups, opts = {}) {
  const wrap = h("div", { class: "chart" });
  const draw = (W) => {
    const H = opts.height || 230, vf = opts.fmt || ((v) => fmt.num(v));
    const vals = groups.flatMap((g) => [...g.points.map((p) => p.v), ...(g.nullMean != null ? [g.nullMean - (g.nullSd || 0), g.nullMean + (g.nullSd || 0)] : [])]);
    if (!vals.length) { wrap.replaceChildren(h("div", { class: "empty" }, "nessun valore")); return; }
    const pad = (Math.max(...vals) - Math.min(...vals)) * 0.08 || 0.5;
    const ys = niceScale(Math.min(...vals) - pad, Math.max(...vals) + pad, 5);
    const lab = ys.ticks.map(vf);
    const L = Math.max(36, Math.max(...lab.map((t) => t.length)) * 6.4 + 12), R = 10, T = 8, B = 40;
    const pw = W - L - R, ph = H - T - B, n = groups.length, slot = pw / n;
    const Y = (v) => T + ph - ((v - ys.lo) / (ys.hi - ys.lo)) * ph;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": opts.title || "valori per seed" });
    const gg = s("g", { class: "grid" });
    ys.ticks.forEach((t, i) => { gg.append(s("line", { x1: L, x2: W - R, y1: Y(t), y2: Y(t) })); svg.append(s("text", { x: L - 6, y: Y(t) + 3.5, "text-anchor": "end" }, lab[i])); });
    svg.prepend(gg);
    const links = s("g");
    svg.append(links);
    const dotsBySeed = new Map();
    groups.forEach((g, gi) => {
      const cx = L + slot * (gi + 0.5);
      if (g.nullMean != null) {
        const sd = g.nullSd || 0;
        if (sd > 0) svg.append(s("rect", { x: cx - slot * 0.36, width: slot * 0.72, y: Y(g.nullMean + sd), height: Math.max(1, Y(g.nullMean - sd) - Y(g.nullMean + sd)), style: { fill: "var(--ink2)", opacity: 0.13 } }));
        svg.append(s("line", { x1: cx - slot * 0.36, x2: cx + slot * 0.36, y1: Y(g.nullMean), y2: Y(g.nullMean), style: { stroke: "var(--ink2)", strokeWidth: "1.5px", strokeDasharray: "6 4" } }));
      }
      const m = g.points.reduce((a, p) => a + p.v, 0) / (g.points.length || 1);
      g.points.forEach((p, i) => {
        const jit = ((i % 7) - 3) * Math.min(7, slot * 0.05);
        const c = s("circle", { cx: cx + jit, cy: Y(p.v), r: 4.5, tabindex: 0, style: { fill: g.color, stroke: "var(--surface)", strokeWidth: "2px", cursor: "pointer" } });
        const key = p.seedIndex ?? p.seed;
        if (!dotsBySeed.has(key)) dotsBySeed.set(key, []);
        dotsBySeed.get(key).push({ x: cx + jit, y: Y(p.v), c });
        const tipRows = [{ value: vf(p.v), name: `seed ${p.seedIndex ?? "?"}${p.seed != null ? " (" + p.seed + ")" : ""}` }];
        if (p.nullMean != null) tipRows.push({ value: vf(p.nullMean), name: "livello di caso" + (p.nullSd != null ? ` ± ${vf(p.nullSd)}` : "") });
        if (p.z != null) tipRows.push({ value: fmt.num(p.z, 2), name: "z rispetto al caso" });
        if (p.p != null) tipRows.push({ value: fmt.num(p.p, 3), name: "p" });
        c.addEventListener("pointermove", (ev) => {
          showTip(ev, g.label, tipRows);
          links.replaceChildren();
          const pts = (dotsBySeed.get(key) || []).sort((a, b) => a.x - b.x);
          if (pts.length > 1) links.append(s("path", { d: pts.map((q, k) => (k ? "L" : "M") + q.x + " " + q.y).join(""), style: { fill: "none", stroke: "var(--ink2)", strokeWidth: "1px", opacity: 0.6 } }));
        });
        c.addEventListener("pointerleave", () => { hideTip(); links.replaceChildren(); });
        svg.append(c);
      });
      if (g.points.length) svg.append(s("line", { x1: cx - slot * 0.3, x2: cx + slot * 0.3, y1: Y(m), y2: Y(m), style: { stroke: g.color, strokeWidth: "2.5px" }, "pointer-events": "none" }));
      svg.append(s("text", { x: cx, y: H - 24, "text-anchor": "middle", style: { fill: "var(--ink)" } }, g.label.length > 16 ? g.label.slice(0, 15) + "…" : g.label));
      svg.append(s("text", { x: cx, y: H - 10, "text-anchor": "middle" }, `n=${g.points.length}`));
    });
    svg.append(s("line", { class: "axis", x1: L, x2: W - R, y1: Y(ys.lo), y2: Y(ys.lo) }));
    wrap.replaceChildren(svg);
  };
  let lastW = 0;
  new ResizeObserver(() => { const w = Math.floor(wrap.clientWidth); if (w > 60 && w !== lastW) { lastW = w; draw(w); } }).observe(wrap);
  wrap.toTable = () => ({ head: ["condizione", "seed", "valore", "caso", "z", "p"], rows: groups.flatMap((g) => g.points.map((p) => [g.label, p.seedIndex ?? "", fmt.num(p.v), p.nullMean == null ? "–" : fmt.num(p.nullMean), p.z == null ? "–" : fmt.num(p.z, 2), p.p == null ? "–" : fmt.num(p.p, 3)])) });
  return wrap;
}

/* ---------------------------------------------------------------- tabella */
function table(head, rows, opts = {}) {
  const t = h("table", null,
    h("thead", null, h("tr", null, head.map((c, i) => h("th", { class: opts.num && opts.num.includes(i) ? "num" : "" }, c)))),
    h("tbody", null, rows.map((r) => { const tr = h("tr", { class: opts.onrow ? "click" : "" }, r.map((c, i) => h("td", { class: opts.num && opts.num.includes(i) ? "num" : "" }, c))); if (opts.onrow) tr.addEventListener("click", () => opts.onrow(r, tr)); return tr; })));
  return t;
}

/* scheda con titolo e (se il corpo la espone) vista a tabella */
function card(title, body, opts = {}) {
  const c = h("section", { class: "card" + (opts.flat ? " flat" : "") });
  const head = h("div", { class: "card-h" }, h("h2", null, title), opts.sub ? h("span", { class: "tiny" }, opts.sub) : null, h("span", { class: "sp" }));
  if (opts.actions) head.append(...[].concat(opts.actions));
  const holder = h("div");
  holder.append(body);
  let tableMode = false;
  if (body && typeof body.toTable === "function" && opts.table !== false) {
    const b = h("button", { class: "btn sm", type: "button", title: "vista a tabella (accessibile)", onclick: () => {
      tableMode = !tableMode; b.classList.toggle("on", tableMode);
      if (tableMode) { const t = body.toTable(); holder.replaceChildren(h("div", { class: "scroll", style: { maxHeight: "300px" } }, table(t.head, t.rows))); }
      else holder.replaceChildren(body);
      if (!tableMode && body.redraw) body.redraw();
    } }, "tabella");
    head.append(b);
  }
  c.append(head, holder);
  if (opts.note) c.append(h("div", { class: "tiny", style: { marginTop: "6px" } }, opts.note));
  return c;
}

/* ---------------------------------------------------------------- mappa (canvas) */
function drawMap(canvas, m, layers, causeColor) {
  const size = m.size || Math.max(64, ...(m.alive || []).flatMap((a) => [a[0], a[1]]), 1) + 1;
  const px = Math.min(canvas.parentElement.clientWidth || 600, 720);
  const dpr = window.devicePixelRatio || 1;
  canvas.width = px * dpr; canvas.height = px * dpr; canvas.style.width = px + "px"; canvas.style.height = px + "px";
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const cs = getComputedStyle(document.documentElement);
  const sc = px / size;
  ctx.clearRect(0, 0, px, px);
  if (layers.occ && m.occ.length) {
    const mx = Math.max(...m.occ.map((o) => o[2]));
    const ramp = [1, 2, 3, 4, 5, 6, 7].map((i) => cs.getPropertyValue("--seq" + i).trim());
    for (const [cx, cy, n] of m.occ) {
      const lvl = Math.min(6, Math.floor((Math.log1p(n) / Math.log1p(mx)) * 7));
      ctx.fillStyle = ramp[lvl]; ctx.globalAlpha = 0.9;
      ctx.fillRect(cx * m.cell * sc, cy * m.cell * sc, m.cell * sc + 0.5, m.cell * sc + 0.5);
    }
    ctx.globalAlpha = 1;
  }
  if (layers.deaths) {
    for (const [x, y, cause] of m.death_marks || []) {
      ctx.strokeStyle = causeColor(cause); ctx.lineWidth = 2;
      const X = x * sc, Y = y * sc, r = 3.5;
      ctx.beginPath(); ctx.moveTo(X - r, Y - r); ctx.lineTo(X + r, Y + r); ctx.moveTo(X + r, Y - r); ctx.lineTo(X - r, Y + r); ctx.stroke();
    }
  }
  if (layers.alive) {
    for (const [x, y, lin] of m.alive || []) {
      ctx.fillStyle = lin == null ? cs.getPropertyValue("--ink").trim() : linColor(lin);
      ctx.strokeStyle = cs.getPropertyValue("--surface").trim(); ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(x * sc, y * sc, 4.5, 0, 6.2832); ctx.stroke(); ctx.fill();
    }
  }
  function linColor(lin) {
    const v = catColor("lin:" + lin);
    const mm = /var\((--[^)]+)\)/.exec(v);
    return mm ? cs.getPropertyValue(mm[1]).trim() : cs.getPropertyValue("--neutral").trim();
  }
}

/* ---------------------------------------------------------------- albero JSON */
function jsonTree(v, depth = 0, key = null) {
  const lab = key === null ? null : h("span", { class: "k" }, key + ": ");
  if (v === null) return h("div", { class: "leaf" }, lab, h("span", { class: "b" }, "null"));
  if (typeof v === "string") return h("div", { class: "leaf" }, lab, h("span", { class: "s" }, JSON.stringify(v.length > 600 ? v.slice(0, 600) + "…" : v)));
  if (typeof v === "number") return h("div", { class: "leaf" }, lab, h("span", { class: "n" }, String(v)));
  if (typeof v === "boolean") return h("div", { class: "leaf" }, lab, h("span", { class: "b" }, String(v)));
  const isArr = Array.isArray(v);
  const entries = isArr ? v.map((x, i) => [i, x]) : Object.entries(v);
  if (isArr && entries.length && entries.every(([, x]) => typeof x === "number") && entries.length <= 24)
    return h("div", { class: "leaf" }, lab, h("span", { class: "n" }, "[" + entries.map(([, x]) => x).join(", ") + "]"));
  const d = h("details", { open: depth < 1 });
  d.append(h("summary", null, lab, h("span", { class: "tiny" }, isArr ? `[${entries.length}]` : `{${entries.length}}`)));
  let shown = 0;
  d.addEventListener("toggle", () => { if (d.open && !d.dataset.f) { d.dataset.f = "1"; fill(); } });
  const fill = () => { for (const [k, x] of entries.slice(0, 300)) { d.append(jsonTree(x, depth + 1, String(k))); shown++; } if (entries.length > 300) d.append(h("div", { class: "leaf tiny" }, `… altre ${entries.length - 300} voci`)); };
  if (depth < 1) { d.dataset.f = "1"; fill(); }
  return d;
}
