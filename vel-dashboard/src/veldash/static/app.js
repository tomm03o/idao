"use strict";
/* Dashboard Vel: router, viste, polling. Sola lettura: solo fetch GET verso /api. */

const NAV = [["overview", "Panoramica"], ["experiments", "Esperimenti"], ["pretrain", "Pre-addestramento"], ["kaggle", "Kaggle"], ["machine", "Macchina"], ["files", "File e log"]];
const STATUS_IT = { running: "in corso", complete: "concluso", stale: "fermo?", failed: "fallito", invalid: "non valido", stopped: "arrestato", idle: "inattivo", unknown: "?", queued: "in coda", error: "errore", errore: "errore", cancelacknowledged: "annullato", cancelrequested: "annullamento" };
const VERDICT_IT = { confirmed: "confermato", suggestive: "indicativo", no_evidence: "nessuna evidenza", underpowered: "pochi seed" };
const CAUSE_IT = { starvation: "fame", salt: "sale", cold: "freddo", predator: "predatori", disease: "malattia", age: "età", violence: "violenza", other: "altro" };

let view = null;      // vista corrente {stop()}
let metaCache = null;
const UI = { exp: {}, files: { follow: true, tail: 65536, filter: "" }, pretrain: { sel: new Set(), col: "agent_days", smooth: 1 }, mapLayers: { occ: true, alive: true, deaths: true } };

/* ---------------------------------------------------------------- rete */
async function api(path, signal) {
  const r = await fetch(path, { signal, cache: "no-store", headers: { Accept: "application/json" } });
  if (!r.ok) { let m = r.status + ""; try { m = (await r.json()).error || m; } catch (e) { /* corpo non JSON */ } throw new Error(m); }
  return r.json();
}
const q = (o) => new URLSearchParams(o).toString();

/* ---------------------------------------------------------------- elementi comuni */
const pill = (st, text) => h("span", { class: "pill " + st }, h("i"), text || STATUS_IT[st] || st);
const link = (href, text) => h("a", { href: "#/" + href }, text);
const tile = (k, v, sub, extra) => h("div", { class: "tile" }, h("div", { class: "k" }, k), h("div", { class: "v" }, v), sub ? h("div", { class: "s" }, sub) : null, extra || null);
const progressBar = (p) => h("div", { class: "bar", title: p == null ? "" : fmt.pct(p, 0) }, h("b", { style: { width: Math.round((p || 0) * 100) + "%" } }));
const empty = (t) => h("div", { class: "empty" }, t);
const kv = (obj) => h("div", { class: "kv" }, Object.entries(obj).flatMap(([k, v]) => [h("div", { class: "k" }, k), h("div", null, v === null || v === undefined ? "–" : v)]));
const grid = (cls, ...kids) => h("div", { class: "grid " + cls }, kids.filter(Boolean));
const condColor = (c) => catColor("cond:" + c);
const causeColor = (c) => { const i = CAUSE_ORDER.indexOf(c); return i >= 0 ? `var(--c${i + 1})` : catColor("cause:" + c); };
function runName(r) { return `${r.condition ?? r.name}${r.seed_index != null ? " · seed " + r.seed_index : ""}`; }

function errBox(e) { return h("div", { class: "alert crit" }, h("span", { class: "ic" }, "!"), h("div", null, h("b", null, "Errore: "), String(e && e.message || e))); }

/* ---------------------------------------------------------------- ciclo di vita delle viste */
function startView(fn, ...args) {
  if (view) view.stop();
  const ctl = { dead: false, timers: new Set(), abort: new AbortController() };
  ctl.stop = () => { ctl.dead = true; ctl.abort.abort(); ctl.timers.forEach(clearTimeout); hideTip(); };
  ctl.poll = (work, msFn) => { // work() ripetuto senza sovrapposizioni; ms puo' essere una funzione
    const loop = async () => {
      if (ctl.dead) return;
      if (!document.hidden) { try { await work(); } catch (e) { if (!ctl.dead && e.name !== "AbortError") console.warn(e); } }
      if (ctl.dead) return;
      const t = setTimeout(loop, typeof msFn === "function" ? msFn() : msFn);
      ctl.timers.add(t);
    };
    loop();
  };
  view = ctl;
  Promise.resolve(fn(ctl, ...args)).catch((e) => { if (e.name !== "AbortError") document.getElementById("main").replaceChildren(errBox(e)); });
}
function swap(el, ...kids) { // sostituisce il contenuto mantenendo lo scroll
  const y = window.scrollY;
  el.replaceChildren(...kids.flat(Infinity).filter(Boolean));
  window.scrollTo(0, y);
}

/* ---------------------------------------------------------------- router */
function parseHash() {
  const raw = location.hash.replace(/^#\/?/, "");
  const [path, qs] = raw.split("?");
  return { parts: path.split("/").filter(Boolean).map(decodeURIComponent), params: Object.fromEntries(new URLSearchParams(qs || "")) };
}
function route() {
  const { parts, params } = parseHash();
  const name = parts[0] || "overview";
  const nav = document.getElementById("nav");
  [...nav.children].forEach((a) => a.classList.toggle("on", a.dataset.k === name || (name === "experiment" && a.dataset.k === "experiments") || (name === "run" && a.dataset.k === "experiments")));
  const main = document.getElementById("main");
  window.scrollTo(0, 0);
  const views = { overview: vOverview, experiments: vExperiments, experiment: vExperiment, run: vRun, pretrain: vPretrain, kaggle: vKaggle, machine: vMachine, files: vFiles };
  const fn = views[name] || vOverview;
  main.replaceChildren(empty("Caricamento…"));
  startView(fn, main, parts.slice(1), params);
}

/* ---------------------------------------------------------------- intestazione */
async function headerLoop() {
  const pills = document.getElementById("pills");
  const tick = async () => {
    if (document.hidden) return;
    try {
      const o = await api("/api/overview");
      const gpu = (o.machine.latest.gpus || [])[0];
      const nLive = o.live.length, nAl = o.alerts.filter((a) => a.level !== "info").length;
      const kn = (o.kaggle.kernels || []).filter((k) => k.status === "running").length;
      pills.replaceChildren(...[
        pill(nLive ? "running" : "idle", `${nLive} run attivi`),
        gpu ? h("span", { class: "pill" }, h("i"), `GPU ${gpu.util ?? "–"}% · ${gpu.mem_used_mb != null ? (gpu.mem_used_mb / 1024).toFixed(1) : "–"}/${gpu.mem_total_mb != null ? (gpu.mem_total_mb / 1024).toFixed(0) : "–"} GB`) : null,
        o.kaggle.enabled ? h("span", { class: "pill " + (kn ? "running" : "") }, h("i"), `Kaggle: ${kn ? kn + " in corso" : (o.kaggle.kernels || []).length + " kernel"}`) : null,
        nAl ? h("a", { class: "pill warn", href: "#/overview", title: "vedi avvisi" }, h("i"), `${nAl} avvisi`) : null].filter(Boolean));
    } catch (e) { pills.replaceChildren(pill("error", "server non raggiungibile")); }
  };
  await tick();
  setInterval(tick, 6000);
}

/* ================================================================= PANORAMICA */
async function vOverview(ctl, main) {
  const render = (o) => {
    const lat = o.machine.latest, gpu = (lat.gpus || [])[0];
    const kg = o.kaggle;
    const lock = o.machine.lock;
    const alerts = o.alerts.length ? h("div", null, o.alerts.slice(0, 12).map((a) => h("div", { class: "alert " + a.level },
      h("span", { class: "ic" }, a.level === "crit" ? "✕" : a.level === "warn" ? "▲" : "i"),
      h("div", null, h("b", null, a.title + " "), a.link ? link(a.link, a.detail) : h("span", { class: "sub" }, a.detail))))) : null;
    const tiles = grid("g4",
      tile("Run in corso", String(o.live.length), `${o.counters.n_runs} run totali · ${o.counters.by_status.complete || 0} conclusi`),
      tile("GPU", gpu ? `${gpu.util ?? "–"}%` : "–", gpu ? `${gpu.name} · VRAM ${gpu.mem_used_mb != null ? (gpu.mem_used_mb / 1024).toFixed(1) : "–"}/${(gpu.mem_total_mb / 1024).toFixed(0)} GB · ${gpu.temp_c ?? "–"} °C` : (o.machine.gpu_ok === false ? "nvidia-smi non disponibile" : "nessuna GPU")),
      tile("CPU / RAM", lat.cpu != null ? `${lat.cpu.toFixed(0)}%` : "–", lat.mem ? `RAM ${lat.mem.used_gb.toFixed(1)}/${lat.mem.total_gb.toFixed(0)} GB (${lat.mem.percent.toFixed(0)}%)` : (o.machine.psutil ? "" : "installa psutil per i dati della macchina")),
      tile("GPU_LOCK", lock.locks.length ? (lock.held ? "occupata" : "orfano") : "libera", lock.locks.length ? lock.locks.map((l) => `${l.path.split(/[\\/]/).slice(-2).join("/")} · ${fmt.dur(l.age_s)} fa`).join("; ") : "file assente: nessun job tiene la GPU"),
      tile("Kaggle", kg.enabled ? String((kg.kernels || []).filter((k) => k.status === "running").length) + " in corso" : "off", kg.enabled ? ((kg.kernels || []).map((k) => `${k.ref.split("/")[1]}: ${STATUS_IT[k.status] || k.status}`).join(" · ") || (kg.cli ? "nessun kernel vel-*" : "CLI kaggle non trovata")) : "disattivato"));
    const liveCard = card("Run in corso", o.live.length ? table(["run", "esperimento", "avanzamento", "tick", "eventi/s", "ultima scrittura"],
      o.live.map((r) => [link("run/" + r.id, runName(r)), r.experiment || h("span", { class: "sub" }, "—"), h("div", { class: "row" }, progressBar(r.progress), h("span", { class: "tiny" }, r.progress != null ? fmt.pct(r.progress) : "")),
        fmt.num(r.last_t), fmt.num(r.rate_events_s, 0), fmt.dur(r.write_age_s) + " fa"]), { num: [3, 4] }) : empty("Nessun run in corso."));
    const expCard = card("Esperimenti", o.experiments.length ? table(["esperimento", "run", "stato", "condizioni", "ultima attività"],
      o.experiments.map((e) => [link("experiment/" + e.id, e.name), `${e.n_done}/${e.n_runs}`, h("div", { class: "row" }, Object.entries(e.by_status).map(([k, v]) => pill(k, `${v} ${STATUS_IT[k] || k}`))), e.conditions.join(", ") || "—", fmt.ago(e.last_activity_unix)])) : empty("Nessun run trovato nelle cartelle configurate. Controlla le radici con --root."));
    const hist = o.machine.history;
    const hx = hist.map((p) => p.t - hist[hist.length - 1].t);
    const gser = [];
    if (hist.length && hist[0].gpu && hist[0].gpu.length) {
      gser.push({ key: "gu", name: "GPU uso %", color: "var(--c1)", x: hx, y: hist.map((p) => p.gpu[0] && p.gpu[0].util) });
      gser.push({ key: "gm", name: "VRAM %", color: "var(--c2)", x: hx, y: hist.map((p) => p.gpu[0] && p.gpu[0].mem) });
    }
    gser.push({ key: "cu", name: "CPU %", color: "var(--c3)", x: hx, y: hist.map((p) => p.cpu) });
    gser.push({ key: "rm", name: "RAM %", color: "var(--c4)", x: hx, y: hist.map((p) => p.mem) });
    const mach = card("Macchina (ultimi minuti)", lineChart({ series: gser, height: 190, yMin: 0, yMax: 100, yFmt: (v) => v + "%", xFmt: (v) => (v === 0 ? "ora" : fmt.dur(-v)), title: "uso risorse" }));
    const procs = card("Processi dei job", o.machine.procs.length ? table(["pid", "comando", "CPU", "RAM"], o.machine.procs.map((p) => [p.pid, h("span", { class: "mono", title: p.cmd }, p.cmd.length > 70 ? p.cmd.slice(0, 68) + "…" : p.cmd), p.cpu != null ? p.cpu.toFixed(0) + "%" : "–", p.rss_mb.toFixed(0) + " MB"]), { num: [2, 3] }) : empty(o.machine.psutil ? "Nessun processo di job riconosciuto." : "psutil non installato."), { flat: true });
    const recent = card("Conclusi di recente", o.recent.length ? table(["run", "esperimento", "stato", "eventi", "quando"], o.recent.map((r) => [link("run/" + r.id, runName(r)), r.experiment || "—", pill(r.status), fmt.num(r.n_events), fmt.ago(r.finished_unix)]), { num: [3] }) : empty("—"), { flat: true });
    swap(main, h("h1", null, "Panoramica"), h("div", { class: "sub", style: { marginBottom: "12px" } }, "Aggiornata " + fmt.clock(o.now) + " · sola lettura"), alerts, tiles, h("div", { style: { height: "14px" } }), liveCard, h("div", { style: { height: "14px" } }), grid("g2", expCard, mach), h("div", { style: { height: "14px" } }), grid("g2", procs, recent));
  };
  ctl.poll(async () => render(await api("/api/overview", ctl.abort.signal)), 5000);
}

/* ================================================================= ESPERIMENTI */
async function vExperiments(ctl, main) {
  ctl.poll(async () => {
    const d = await api("/api/experiments", ctl.abort.signal);
    const rows = d.experiments.map((e) => [link("experiment/" + e.id, e.name), e.kind === "folder" ? h("span", { class: "sub" }, "cartella") : "esperimento",
      h("div", { class: "row" }, progressBar(e.n_runs ? e.n_done / e.n_runs : 0), h("span", { class: "tiny" }, `${e.n_done}/${e.n_runs}`)),
      h("div", { class: "row" }, Object.entries(e.by_status).map(([k, v]) => pill(k, `${v} ${STATUS_IT[k] || k}`))),
      e.conditions.join(", ") || "—", e.seeds.length ? e.seeds.length + " seed" : "—", fmt.num(e.events_total), fmt.dur(e.wall_s_total), e.has_report ? "sì" : "no", fmt.ago(e.last_activity_unix)]);
    swap(main, h("h1", null, "Esperimenti"), h("div", { class: "sub", style: { marginBottom: "10px" } }, `${d.counters.n_runs} run trovati · indicizzati ${d.counters.index_done}/${d.counters.n_runs}`),
      rows.length ? card("Tutti", h("div", { class: "scroll", style: { maxHeight: "none" } }, table(["nome", "tipo", "completamento", "stati", "condizioni", "seed", "eventi", "tempo di calcolo", "report", "ultima attività"], rows, { num: [6, 7] }))) : empty("Nessun run trovato."));
  }, 8000);
}

const VERDICT_CLS = { confirmed: "confirmed", suggestive: "suggestive", no_evidence: "stopped", underpowered: "underpowered" };

async function vExperiment(ctl, main, [id]) {
  const st = (UI.exp[id] = UI.exp[id] || { metric: null, filter: "", series: null, n: 14 });
  const draw = async () => {
    const [d, mt] = await Promise.all([api(`/api/experiments/${id}`, ctl.abort.signal), api(`/api/experiments/${id}/metrics`, ctl.abort.signal)]);
    const live = d.n_live > 0;
    const head = h("div", null, h("h1", null, d.name), h("div", { class: "sub mono" }, d.path),
      h("div", { class: "row", style: { margin: "8px 0 14px" } }, Object.entries(d.by_status).map(([k, v]) => pill(k, `${v} ${STATUS_IT[k] || k}`)),
        h("span", { class: "tiny" }, `${d.n_runs} run · ${d.conditions.length} condizioni · ${d.seeds.length} seed · ${fmt.num(d.events_total)} eventi · ${fmt.dur(d.wall_s_total)} di calcolo`)));
    // matrice condizioni x seed
    const cols = d.seeds.length ? d.seeds : [0];
    const byKey = new Map(d.runs.map((r) => [`${r.condition}|${r.seed_index}`, r]));
    const matrix = h("div", { class: "matrix", style: { gridTemplateColumns: `max-content repeat(${cols.length}, 26px)` } },
      h("div"), cols.map((c) => h("div", { class: "tiny", style: { textAlign: "center" } }, String(c))),
      d.conditions.flatMap((c) => [h("div", { class: "mlabel", style: { display: "flex", alignItems: "center", gap: "6px" } }, h("span", { style: { background: condColor(c), width: "10px", height: "10px", borderRadius: "2px", display: "inline-block" } }), String(c)),
        ...cols.map((sd) => { const r = byKey.get(`${c}|${sd}`); if (!r) return h("div", { class: "cell", title: "non presente" }, ""); const icon = { running: "▶", complete: "✓", failed: "✕", invalid: "!", stale: "?", stopped: "■", idle: "·" }[r.status] || "·";
          const el = h("div", { class: "cell " + r.status, title: `${runName(r)} · ${STATUS_IT[r.status] || r.status}` }, icon); el.addEventListener("click", () => (location.hash = "#/run/" + r.id)); return el; })]));
    const matrixCard = card("Condizioni × seed", d.runs.length ? matrix : empty("nessun run"), { table: false, note: "Ogni casella è un run (stesso seed = stesso mondo tra condizioni, disegno appaiato). Clic per aprire." });
    // verdetti e gate
    const a = d.analysis;
    let verdicts = null;
    if (a && a.claims && a.claims.length) {
      verdicts = card("Verdetti sulle ipotesi", h("div", { class: "scroll", style: { maxHeight: "none" } }, table(["ipotesi", "metrica", "verdetto", "seed", "sopra il caso", "ablazioni"], a.claims.map((c) => [h("div", null, c.name, (c.reasons || []).length ? h("div", { class: "tiny" }, c.reasons.join(" · ")) : null), h("a", { href: "javascript:void 0", onclick: () => { st.metric = c.metric; draw(); document.getElementById("metric-detail")?.scrollIntoView({ behavior: "smooth" }); } }, c.metric),
        pill(VERDICT_CLS[c.verdict] || "idle", VERDICT_IT[c.verdict] || c.verdict), String(c.n_seeds), c.null_support == null ? "–" : fmt.pct(c.null_support), (c.ablations || []).map((x) => `${x.condition || x.name || "?"}: ${x.verdict || x.status || (x.ok === false ? "no" : "")}`).join("; ") || "—"]))), { table: false, note: "“sopra il caso” = frazione di seed in cui il valore supera il null (p<0.05)." });
    }
    let gates = null;
    if (a && a.gates && a.gates.length) gates = card("Criteri di uscita della fase", h("div", { class: "scroll", style: { maxHeight: "none" } }, table(["criterio", "esito", "obbligatorio", "dettaglio"], a.gates.map((g) => [g.name, pill(g.passed ? "ok" : "failed", g.passed ? "superato" : "non superato"), g.required ? "sì" : "no", h("span", { class: "tiny" }, g.detail)]))), { table: false });
    // metriche tra i run
    const fams = [...new Set(mt.metrics.map((m) => m.family))].sort();
    const flt = st.filter.toLowerCase();
    const shown = mt.metrics.filter((m) => !flt || m.name.toLowerCase().includes(flt));
    const npts = (m) => Object.values(m.conditions).reduce((acc, g) => acc + g.n, 0);
    if (!st.metric || !mt.metrics.some((m) => m.name === st.metric)) st.metric = ([...(shown.length ? shown : mt.metrics)].sort((x, y) => npts(y) - npts(x))[0] || {}).name || null;
    const conds = d.conditions.length ? d.conditions : [];
    const listEl = h("div", { class: "list scroll", style: { maxHeight: "540px" } }, fams.flatMap((f) => {
      const ms = shown.filter((m) => m.family === f);
      if (!ms.length) return [];
      return [h("div", { class: "tiny", style: { padding: "6px 8px 2px", textTransform: "uppercase", letterSpacing: ".5px" } }, f), ...ms.map((m) => h("div", { class: "item" + (m.name === st.metric ? " on" : ""), onclick: () => { st.metric = m.name; draw(); } }, m.name.slice(f.length + 1) || m.name))];
    }));
    const search = h("input", { type: "search", placeholder: "cerca metrica…", value: st.filter, style: { width: "100%", marginBottom: "8px" } });
    search.addEventListener("input", () => { st.filter = search.value; clearTimeout(search._t); search._t = setTimeout(() => { draw().then(() => { const i = document.querySelector("#metric-list input"); if (i) { i.focus(); i.setSelectionRange(i.value.length, i.value.length); } }); }, 250); });
    const cur = mt.metrics.find((m) => m.name === st.metric);
    let detail;
    if (!mt.metrics.length) detail = empty(mt.n_runs ? "Nessun metrics.json: lancia `emergence metrics` (o `emergence all`) sull'esperimento." : "Nessun run.");
    else if (!cur) detail = empty("Nessuna metrica corrisponde.");
    else {
      const names = Object.keys(cur.conditions);
      const order = [a && a.reference, ...conds].filter((x, i, arr) => x && arr.indexOf(x) === i && names.includes(x));
      for (const n of names) if (!order.includes(n)) order.push(n);
      const groups = order.map((c) => { const g = cur.conditions[c]; return { label: c, color: condColor(c), points: g.points.map((p) => ({ v: p.value, seed: p.seed, seedIndex: p.seed_index, nullMean: p.null_mean, nullSd: p.null_sd, z: p.z, p: p.p })), nullMean: g.null_mean, nullSd: g.points.length ? (g.points.reduce((s_, p) => s_ + (p.null_sd || 0), 0) / g.points.length) : null }; });
      const strip = stripChart(groups, { height: 250, title: cur.name });
      const rows = order.map((c) => { const g = cur.conditions[c]; return [h("span", null, h("span", { class: "legend", style: { display: "inline-flex", marginRight: "6px" } }, h("span", { class: "box", style: { background: condColor(c) } })), c), g.n, fmt.num(g.mean), g.sd == null ? "–" : fmt.num(g.sd), g.null_mean == null ? "–" : fmt.num(g.null_mean), g.frac_p05 == null ? "–" : fmt.pct(g.frac_p05)]; });
      const cons = (a && a.contrasts || []).filter((c) => c.metric === cur.name);
      detail = h("div", { id: "metric-detail" },
        h("div", { class: "card-h" }, h("h2", null, cur.name), h("span", { class: "sp" })),
        cur.note ? h("div", { class: "note", style: { marginBottom: "8px" } }, cur.note) : null,
        strip,
        h("div", { class: "tiny", style: { margin: "4px 0 10px" } }, "Ogni punto è un seed; il tratto pieno è la media; la linea tratteggiata è il livello atteso per puro caso (null) con banda ±1 sd. Passa sul punto per vedere seed, z e p; la linea collega lo stesso seed tra condizioni."),
        table(["condizione", "seed", "media", "sd", "caso (null)", "seed con p<0.05"], rows, { num: [1, 2, 3, 4, 5] }),
        cons.length ? h("div", null, h("h3", { style: { marginTop: "12px" } }, "Contrasti (analysis.json)"), table(["condizione", "vs", "diff", "IC 95%", "g di Hedges", "p", "p Holm", "test"], cons.map((c) => [c.condition, c.reference, fmt.num(c.diff), `${fmt.num(c.ci_lo)} … ${fmt.num(c.ci_hi)}`, fmt.num(c.hedges_g, 2), fmt.num(c.p, 3), fmt.num(c.p_holm, 3), c.test + (c.paired ? " appaiato" : "")]))) : null);
    }
    const metrics = card(`Metriche tra i run (${mt.runs_with_metrics}/${mt.n_runs} con metrics.json)`, mt.metrics.length ? h("div", { class: "split" }, h("div", { id: "metric-list" }, search, listEl), detail) : detail, { table: false });
    // serie temporali per condizione
    let seriesCard = null;
    const names = (await api(`/api/experiments/${id}/series`, ctl.abort.signal)).names;
    if (names.length) {
      if (!st.series || !names.includes(st.series)) st.series = names.includes("pop.alive") ? "pop.alive" : names[0];
      const sd = await api(`/api/experiments/${id}/series?${q({ name: st.series })}`, ctl.abort.signal);
      const ser = Object.entries(sd.conditions).map(([c, v]) => ({ key: c, name: `${c} (${v.seeds} seed)`, color: condColor(c), x: sd.t, y: v.mean, lo: v.min, hi: v.max }));
      const sel = h("select", { onchange: () => { st.series = sel.value; draw(); } }, names.map((n) => h("option", { value: n, selected: n === st.series }, n)));
      seriesCard = card("Andamento nel tempo per condizione", h("div", null, h("div", { class: "row", style: { marginBottom: "6px" } }, sel, sd.pending_runs ? h("span", { class: "tiny" }, `${sd.pending_runs} run ancora in indicizzazione`) : null), lineChart({ series: ser, height: 260, yFmt: (v) => fmt.num(v), xFmt: (v) => fmt.num(v), xName: "tick", title: st.series })), { table: false, note: "Linea = media tra i seed della condizione; banda = minimo e massimo tra i seed. Asse x in tick del mondo." });
    }
    const report = d.report ? h("details", null, h("summary", null, "report.md"), h("pre", { class: "log", style: { marginTop: "8px" } }, d.report)) : null;
    const plots = d.plots.length ? h("details", null, h("summary", null, `Grafici dell'harness (${d.plots.length})`), h("div", { class: "grid g3", style: { marginTop: "8px" } }, d.plots.map((p) => h("img", { class: "plot", loading: "lazy", alt: p, src: `/api/experiments/${id}/plot?${q({ name: p })}` })))) : null;
    swap(main, head, matrixCard, h("div", { style: { height: "14px" } }), verdicts, verdicts ? h("div", { style: { height: "14px" } }) : null, gates, gates ? h("div", { style: { height: "14px" } }) : null, metrics, h("div", { style: { height: "14px" } }), seriesCard, h("div", { style: { height: "14px" } }), report, plots);
    return live;
  };
  let live = true;
  ctl.poll(async () => { live = await draw(); }, () => (live ? 6000 : 30000));
}

/* ================================================================= RUN */
function binSeries(bins, name, mode, unitTicks) {
  const s_ = bins.series[name];
  if (!s_) return null;
  const x = [], y = [];
  const sparse = mode === "mean" || mode === "max"; // serie campionate: i bin vuoti non vanno disegnati come zeri
  for (let i = 0; i < bins.len; i++) {
    if (!s_.n[i] && sparse) continue;
    x.push(bins.t0 + (i + 0.5) * bins.w);
    y.push(!s_.n[i] ? 0 : mode === "mean" ? s_.sum[i] / s_.n[i] : mode === "max" ? s_.max[i] : s_.sum[i] / (bins.w / unitTicks));
  }
  return { x, y };
}

async function vRun(ctl, main, [id]) {
  let lastSig = "";
  const draw = async () => {
    const d = await api(`/api/runs/${id}`, ctl.abort.signal);
    const sm = d.summary, sn = d.snapshot;
    const sig = JSON.stringify([sm.status, sn && sn.n_events, sm.n_events, sm.index_done]);
    if (sig === lastSig) return sm.status === "running";
    lastSig = sig;
    const header = h("div", null,
      h("div", { class: "row" }, h("h1", null, runName(sm)), pill(sm.status)),
      h("div", { class: "sub" }, sm.experiment ? link("experiment/" + sm.exp_id, sm.experiment) : h("span", null, link("experiment/" + sm.exp_id, "cartella")), " · ", h("span", { class: "mono" }, sm.path)),
      h("div", { class: "tiny", style: { margin: "4px 0 12px" } }, `schema ${sm.schema_version ?? "?"} · seed ${sm.seed ?? "?"} · git ${sm.git_sha ? String(sm.git_sha).slice(0, 8) : "?"} · creato ${fmt.time(sm.created_unix)}${sm.finished_unix ? " · finito " + fmt.time(sm.finished_unix) : ""}`));
    const banners = [];
    if (sm.error) banners.push(h("div", { class: "alert crit" }, h("span", { class: "ic" }, "✕"), h("div", null, h("b", null, "Errore del run: "), sm.error)));
    if (sm.validation_errors) banners.push(h("div", { class: "alert crit" }, h("span", { class: "ic" }, "✕"), h("div", null, `${sm.validation_errors} errori di validazione dello schema (emergence validate)`)));
    if (sm.stop || sm.stop_violation || (sn && sn.stop)) banners.push(h("div", { class: "alert crit" }, h("span", { class: "ic" }, "■"), h("div", null, h("b", null, "Arresto: "), JSON.stringify(sm.stop || sm.stop_violation || sn.stop))));
    if (sm.status === "stale") banners.push(h("div", { class: "alert warn" }, h("span", { class: "ic" }, "▲"), h("div", null, `Il manifest dice “running” ma non si scrive da ${fmt.dur(sm.write_age_s)}: il processo potrebbe essere morto.`)));
    if (!sn) { swap(main, header, banners, empty(sm.indexed ? "Nessun evento ancora." : "Indicizzazione in corso… (i run vengono letti in sottofondo)"), card("Manifest", jsonTree(d.manifest))); return true; }
    const bins = sn.bins, tpd = sn.ticks_per_day, unit = tpd || 1000, unitName = tpd ? "al giorno" : "per 1000 tick";
    const xf = tpd ? (v) => fmt.num(v / tpd, v / tpd < 10 ? 1 : 0) : (v) => fmt.num(v);
    const xNote = tpd ? "asse x: giorni del mondo" : "asse x: tick";
    const S = (name, mode) => binSeries(bins, name, mode || "mean", unit);
    const L = (key, name, color, mode, extra) => { const b = S(key, mode); return b ? { key, name, color, x: b.x, y: b.y, ...(extra || {}) } : null; };
    const lc = (series, o) => lineChart({ series: series.filter(Boolean), height: 200, xFmt: xf, ...o });
    const pop = sn.population, now = sn.now;
    const tiles = grid("g4",
      tile("Vivi ora", fmt.int(pop.alive), `picco ${fmt.int(pop.peak)} · fondatori ${fmt.int(pop.founders)}`),
      tile("Nascite / morti", `${fmt.int(pop.births)} / ${fmt.int(pop.deaths)}`, `generazione max ${sn.gen_max}`),
      tile("Tempo", tpd ? `giorno ${fmt.num(sn.t_max / tpd, 0)}` : `tick ${fmt.int(sn.t_max)}`, sm.planned_ticks ? `${fmt.pct(sm.progress)} di ${fmt.int(sm.planned_ticks)} tick` : `${fmt.int(sn.t_max)} tick`, sm.planned_ticks ? progressBar(sm.progress) : null),
      tile("Eventi", fmt.num(sn.n_events), sm.status === "running" ? `${fmt.num(sm.rate_events_s, 0)}/s · ultima scrittura ${fmt.dur(sm.write_age_s)} fa` : `${fmt.bytes(sm.events_bytes)} su disco · calcolo ${fmt.dur(sm.wall_s)}`),
      now.pain ? tile("Dolore medio", fmt.num(now.pain.mean, 2), `max ${fmt.num(now.pain.max, 2)} su ${now.pain.n} agenti`) : null,
      now.energy ? tile("Energia media", fmt.num(now.energy.mean, 2), `min ${fmt.num(now.energy.min, 2)} · max ${fmt.num(now.energy.max, 2)}`) : null,
      now.pleasure ? tile("Piacere medio", fmt.num(now.pleasure.mean, 2), `max ${fmt.num(now.pleasure.max, 2)}`) : null,
      sn.age_quantiles.length ? tile("Età alla morte (mediana)", fmt.num(sn.age_quantiles[2], 0) + " tick", tpd ? `≈ ${fmt.num(sn.age_quantiles[2] / tpd, 1)} giorni · p10 ${fmt.num(sn.age_quantiles[0], 0)} · p90 ${fmt.num(sn.age_quantiles[4], 0)}` : `p10 ${fmt.num(sn.age_quantiles[0], 0)} · p90 ${fmt.num(sn.age_quantiles[4], 0)}`) : null);
    const cards = [];
    // popolazione
    const popS = [L("pop.alive", "vivi (censimento)", "var(--c1)", "mean")];
    if (popS[0]) cards.push(card("Popolazione", lc(popS, { yFmt: (v) => fmt.num(v), area: true, title: "popolazione" }), { sub: xNote }));
    const flow = [L("pop.births", "nascite", "var(--c3)", "rate"), L("pop.deaths", "morti", "var(--c8)", "rate")];
    if (flow[0] || flow[1]) cards.push(card(`Nascite e morti ${unitName}`, lc(flow, { title: "nascite e morti" }), { sub: xNote }));
    // morti per causa
    const causes = Object.keys(sn.deaths).sort((a, b) => (CAUSE_ORDER.indexOf(a) + 1 || 99) - (CAUSE_ORDER.indexOf(b) + 1 || 99));
    if (causes.length) {
      const stack = causes.map((c) => L("death." + c, CAUSE_IT[c] || c, causeColor(c), "rate"));
      cards.push(card(`Morti per causa ${unitName}`, lc(stack, { stack: true, title: "morti per causa" }), { sub: xNote }));
      cards.push(card("Totale morti per causa", hbars(causes.map((c) => ({ label: CAUSE_IT[c] || c, value: sn.deaths[c], color: causeColor(c), tip: [{ value: fmt.int(sn.deaths[c]), name: "morti" }, { value: sn.death_age[c] == null ? "–" : fmt.num(sn.death_age[c], 0) + " tick", name: "età media alla morte" }] })), { fmt: fmt.int }), { note: "Passa sulla barra per l'età media alla morte." }));
    }
    // stato interno
    const st1 = [L("state.energy", "energia", "var(--c1)"), L("state.integrity", "integrità", "var(--c3)")];
    if (st1[0] || st1[1]) cards.push(card("Energia e integrità (media sugli agenti)", lc(st1, { title: "energia e integrità" }), { sub: xNote }));
    const st2 = [L("state.pain", "dolore", "var(--c8)"), L("state.pleasure", "piacere", "var(--c4)")];
    if (st2[0] || st2[1]) { const pmax = L("state.pain", "dolore (picco nell'intervallo)", "var(--c5)", "max", { key: "pain_max", dash: true }); cards.push(card("Dolore e piacere", lc([...st2, pmax], { title: "dolore e piacere" }), { sub: xNote, note: "Il dolore tratteggiato è il massimo osservato in ogni intervallo, non la media." })); }
    const rw = L("state.reward", "ricompensa omeostatica", "var(--c7)");
    if (rw) cards.push(card("Ricompensa omeostatica media", lc([rw], { title: "ricompensa", zero: false, area: true }), { sub: xNote }));
    // distribuzioni attuali
    const hs = ["energy", "integrity", "pain", "pleasure"].filter((k) => now[k] && now[k].hist);
    if (hs.length) cards.push(card("Distribuzione attuale tra gli agenti", h("div", { class: "grid g4" }, hs.map((k, i) => h("div", null, h("div", { class: "tiny" }, { energy: "energia", integrity: "integrità", pain: "dolore", pleasure: "piacere" }[k]), histogram(now[k].hist, now[k].min, now[k].max, { color: ["var(--c1)", "var(--c3)", "var(--c8)", "var(--c4)"][["energy", "integrity", "pain", "pleasure"].indexOf(k)] })))), { table: false }));
    // lignaggi
    if (sn.lineages.length) {
      const top = sn.lineages.slice(0, 8);
      const linS = top.map((l) => L("lin." + l.id, "lignaggio " + l.id, catColor("lin:" + l.id), "mean")).filter(Boolean);
      const rest = sn.lineages.slice(8);
      cards.push(card("Lignaggi", h("div", null, linS.length ? lc(linS, { stack: false, title: "vivi per lignaggio" }) : null, table(["lignaggio", "vivi", "nati", "morti"], sn.lineages.map((l) => [h("span", null, h("span", { class: "legend", style: { display: "inline-flex", marginRight: "6px" } }, h("span", { class: "box", style: { background: catColor("lin:" + l.id) } })), String(l.id)), l.alive, l.births, l.deaths]), { num: [1, 2, 3] })), { sub: rest.length ? `mostrati i primi 8 di ${sn.lineages.length}` : "", table: false }));
    }
    // comportamento
    const acts = Object.entries(sn.actions).sort((a, b) => b[1].dur - a[1].dur);
    if (acts.length) {
      const tot = acts.reduce((a, [, v]) => a + v.dur, 0) || 1;
      const stack = acts.slice(0, 8).map(([k]) => L("action." + k, k, catColor("act:" + k), "rate"));
      cards.push(card("Tempo speso per azione", h("div", null, hbars(acts.map(([k, v]) => ({ label: k, value: v.dur / tot, color: "var(--c1)", tip: [{ value: fmt.pct(v.dur / tot, 1), name: "del tempo" }, { value: fmt.int(v.n), name: "segmenti" }] })), { fmt: (v) => fmt.pct(v, 1) }), h("div", { style: { height: "8px" } }), lc(stack, { stack: true, title: "azioni nel tempo" })), { sub: xNote, table: false }));
    }
    // sociale
    const inter = Object.entries(sn.interactions).sort((a, b) => b[1] - a[1]);
    if (inter.length) {
      const hostile = new Set(["theft", "attack", "exclude", "sanction"]);
      cards.push(card("Interazioni", hbars(inter.map(([k, v]) => ({ label: k + (hostile.has(k) ? "  (ostile)" : ""), value: v, color: hostile.has(k) ? "var(--c8)" : "var(--c1)" })), { fmt: fmt.int }), { note: "In rosso le interazioni ostili (furto, attacco, esclusione, sanzione)." }));
      const hos = L("inter.hostile", "ostili", "var(--c8)", "rate");
      const coop = ["gift", "care", "trade", "teach", "imitate"].map((k) => L("inter." + k, k, catColor("int:" + k), "rate"));
      if (hos || coop.some(Boolean)) cards.push(card(`Cooperazione e ostilità ${unitName}`, lc([hos, ...coop], { title: "interazioni" }), { sub: xNote }));
    }
    const tasks = Object.entries(sn.tasks);
    if (tasks.length) cards.push(card("Compiti: tasso di successo", hbars(tasks.map(([k, v]) => ({ label: `${k}  (n=${v.n})`, value: v.success, color: "var(--c1)", tip: [{ value: fmt.pct(v.success, 1), name: "successo" }, { value: fmt.num(v.payoff), name: "payoff medio" }, { value: fmt.int(v.n), name: "compiti" }] })), { fmt: (v) => fmt.pct(v, 0), max: 1 }), { note: "I compiti joint richiedono più partecipanti: il confronto con solo è il segnale di coordinamento." }));
    // comunicazione
    const U = sn.utterances;
    if (U.n) {
      const lis = Object.entries(sn.listen).filter(([k, v]) => k !== "factual" && v.tv != null);
      const comm = [];
      const ut = L("utt.n", "emissioni", "var(--c1)", "rate");
      if (ut) comm.push(lc([ut], { title: "emissioni", area: true }));
      if (lis.length) comm.push(h("div", { style: { marginTop: "8px" } }, h("h3", null, "Effetto causale del messaggio sull'ascoltatore"), hbars(lis.map(([k, v]) => ({ label: `messaggio ${k}`, value: v.tv, color: "var(--c1)", tip: [{ value: fmt.num(v.tv, 3), name: "distanza TV dal fattuale" }, { value: fmt.int(v.n), name: "prove" }, { value: fmt.num(v.reward), name: "ricompensa media" }] })), { fmt: (v) => fmt.num(v, 3), max: 1 }),
        h("div", { class: "tiny" }, "Distanza di variazione totale tra la distribuzione d'azione con il messaggio vero e con quello mescolato/azzerato/sostituito, a parità di contesto. ≈0 = l'ascoltatore ignora il canale.")));
      cards.push(card("Comunicazione", h("div", null, kv({ "emissioni": fmt.int(U.n), "costo medio": fmt.num(U.mean_cost, 3), "ascoltatori medi": U.n ? fmt.num(U.listeners / U.n, 2) : "–", "modalità": Object.entries(U.modes).map(([k, v]) => `${k} ${v}`).join(", ") }), comm), { sub: xNote, table: false }));
    }
    // cultura
    if (sn.items.n) {
      const it = [L("item.created", "creati", "var(--c1)", "rate"), L("item.used", "usati", "var(--c2)", "rate")];
      cards.push(card("Cultura materiale", h("div", null, kv({ "oggetti creati": fmt.int(sn.items.n), "senza antenati": fmt.int(sn.items.roots), "valutazione media (esterna)": fmt.num(sn.items.eval_mean) }), lc(it, { title: "oggetti" }), hbars(Object.entries(sn.items.kinds).map(([k, v]) => ({ label: "tipo " + k, value: v, color: "var(--c1)" })), { fmt: fmt.int }), Object.keys(sn.items.uses).length ? hbars(Object.entries(sn.items.uses).map(([k, v]) => ({ label: "uso " + k, value: v, color: "var(--c2)" })), { fmt: fmt.int }) : null), { sub: xNote, table: false }));
    }
    // leggi nascoste
    const laws = Object.entries(sn.laws);
    if (laws.length) cards.push(card("Leggi nascoste: sfruttamento contro il caso", hbars(laws.map(([k, v]) => ({ label: `${k}  (n=${v.opportunities})`, value: v.exploited_rate, value2: v.chance_rate, tip: [{ value: fmt.pct(v.exploited_rate, 1), name: "sfruttata dagli agenti" }, { value: fmt.pct(v.chance_rate, 1), name: "attesa per puro caso" }, { value: fmt.int(v.myth_acted), name: "azioni secondo il mito falso" }] })), { fmt: (v) => fmt.pct(v, 0), max: 1, name: "agenti", name2: "caso" }), { note: "Barra colorata = tasso osservato; barra grigia = tasso atteso da una politica casuale (p_chance). Il merito è solo la distanza tra le due." }));
    // danni
    const harm = Object.entries(sn.harm);
    if (harm.length) cards.push(card("Danni subiti (dose = intensità × durata)", hbars(harm.sort((a, b) => b[1].dose - a[1].dose).map(([k, v]) => ({ label: k, value: v.dose, color: "var(--c8)", tip: [{ value: fmt.num(v.dose), name: "dose totale" }, { value: fmt.int(v.n), name: "esposizioni" }, { value: fmt.int(v.first), name: "prime esposizioni" }] })), { fmt: (v) => fmt.num(v) })));
    // auto-modello
    const sp = Object.entries(sn.self_prediction);
    if (sp.length) cards.push(card("Auto-previsione contro la baseline", hbars(sp.map(([k, v]) => ({ label: `${k} (n=${v.n})`, value: v.err, value2: v.base_err, tip: [{ value: fmt.num(v.err, 3), name: "errore del modello" }, { value: fmt.num(v.base_err, 3), name: "errore della persistenza" }] })), { fmt: (v) => fmt.num(v, 3), name: "modello", name2: "baseline (persistenza)" }), { note: "Errore assoluto medio: serve che la barra colorata sia più corta di quella grigia." }));
    // sonde
    const cr = [L("concept.real", "popolazione", "var(--c1)"), L("concept.control", "controllo (da zero)", "var(--c2)")];
    if (cr[0] || cr[1]) cards.push(card("Allineamento ai concetti umani (sonde)", lc(cr, { title: "concept alignment", zero: false }), { sub: xNote, note: "La fuga di concetti si legge solo come differenza rispetto al controllo." }));
    // mappa
    if (sn.map && (sn.map.alive.length || sn.map.occ.length)) cards.push(mapCard(sn.map));
    // eventi
    const evs = Object.entries(sn.counts).sort((a, b) => b[1] - a[1]);
    cards.push(card("Eventi per tipo", table(["tipo", "eventi"], evs.map(([k, v]) => [k, fmt.int(v)]), { num: [1] }) , { table: false, note: sn.bad_events ? `${sn.bad_events} eventi malformati ignorati` : "" }));
    cards.push(card("Manifest", jsonTree(d.manifest), { table: false }));
    swap(main, header, banners, tiles, h("div", { style: { height: "14px" } }), h("div", { class: "grid g2" }, cards.filter(Boolean)));
    return sm.status === "running";
  };
  let live = true;
  ctl.poll(async () => { live = await draw(); }, () => (live ? 3000 : 15000));
}

function mapCard(m) {
  const cv = h("canvas", { "aria-label": "mappa del mondo" });
  const box = h("div", { class: "mapwrap" }, cv);
  const redraw = () => drawMap(cv, m, UI.mapLayers, causeColor);
  const toggles = h("div", { class: "row" }, [["occ", "presenza cumulata"], ["alive", "agenti vivi"], ["deaths", "morti recenti (×)"]].map(([k, t]) => {
    const b = h("button", { class: "btn sm" + (UI.mapLayers[k] ? " on" : ""), type: "button", onclick: () => { UI.mapLayers[k] = !UI.mapLayers[k]; b.classList.toggle("on", UI.mapLayers[k]); redraw(); } }, t); return b;
  }));
  cv.addEventListener("pointermove", (ev) => {
    const r = cv.getBoundingClientRect(), size = m.size || 256, x = ((ev.clientX - r.left) / r.width) * size, y = ((ev.clientY - r.top) / r.height) * size;
    const near = m.alive.map((a) => ({ a, d: Math.hypot(a[0] - x, a[1] - y) })).sort((p, q_) => p.d - q_.d)[0];
    if (near && near.d < size * 0.02) showTip(ev, `agente a (${near.a[0]}, ${near.a[1]})`, [{ value: String(near.a[2] ?? "–"), name: "lignaggio" }, { value: fmt.num(near.a[3], 2), name: "energia" }, { value: fmt.num(near.a[4], 2), name: "dolore" }]);
    else showTip(ev, `(${Math.round(x)}, ${Math.round(y)})`, []);
  });
  cv.addEventListener("pointerleave", hideTip);
  const c = card("Mappa", h("div", null, toggles, box, h("div", { class: "legend", style: { marginTop: "6px" } }, CAUSE_ORDER.filter((c_) => (m.death_marks || []).some((d) => d[2] === c_)).map((c_) => h("span", { style: { display: "inline-flex", gap: "5px", alignItems: "center" } }, h("span", { class: "box", style: { background: causeColor(c_) } }), CAUSE_IT[c_] || c_)))), { table: false, note: "Le morti sono disegnate dove l'agente è stato visto l'ultima volta. Presenza = campioni di stato per cella (scala logaritmica)." });
  requestAnimationFrame(redraw);
  new ResizeObserver(() => redraw()).observe(box);
  return c;
}

/* ================================================================= PRE-ADDESTRAMENTO */
async function vPretrain(ctl, main) {
  let lastFiles = "";
  const draw = async () => {
    const { curves } = await api("/api/curves", ctl.abort.signal);
    if (!curves.length) { swap(main, h("h1", null, "Pre-addestramento filogenetico"), empty("Nessun curve.jsonl trovato. Lo scrive `velmind.phylo` (e il notebook Kaggle nella cartella `phylo/`). Aggiungi la cartella con --root o --kaggle-out.")); return; }
    const key = (c) => c.source + ":" + c.path;
    if (!UI.pretrain.sel.size) curves.slice(0, 2).forEach((c) => UI.pretrain.sel.add(key(c)));
    const datas = [];
    for (const c of curves) if (UI.pretrain.sel.has(key(c))) datas.push({ c, d: await api(`/api/files/read?${q({ s: c.source, p: c.path })}`, ctl.abort.signal) });
    const allCols = [...new Set(datas.flatMap((x) => x.d.columns || []))];
    const pref = ["agent_days", "births", "alive_end", "generation_max", "agent_steps", "entropy_mean", "wall_s", "deaths", "trains"];
    const cols = [...pref.filter((p) => allCols.includes(p)), ...allCols.filter((x) => !pref.includes(x)).sort()];
    if (!cols.includes(UI.pretrain.col)) UI.pretrain.col = cols[0];
    const col = UI.pretrain.col, sm = UI.pretrain.smooth;
    const smooth = (arr) => (sm <= 1 ? arr : arr.map((_, i) => { let a = 0, n = 0; for (let j = Math.max(0, i - sm + 1); j <= i; j++) if (arr[j] != null) { a += arr[j]; n++; } return n ? a / n : null; }));
    const series = datas.map(({ c, d }) => {
      const xc = (d.x_candidates || []).find((x) => x === "episode") || (d.x_candidates || [])[0];
      const y = d.series[col];
      if (!y) return null;
      const x = xc && d.series[xc] ? d.series[xc].map((v, i) => v ?? i) : d.x_index;
      return { key: key(c), name: c.dir || c.name, color: catColor("curve:" + key(c)), x, y: smooth(y) };
    }).filter(Boolean);
    const list = h("div", { class: "list" }, curves.map((c) => { const on = UI.pretrain.sel.has(key(c)); return h("div", { class: "item" + (on ? " on" : ""), onclick: () => { on ? UI.pretrain.sel.delete(key(c)) : UI.pretrain.sel.add(key(c)); lastFiles = ""; draw(); } },
      h("div", null, h("b", null, c.dir || c.name)), h("div", { class: "tiny" }, `${c.source_label} · ${fmt.ago(c.mtime)} · ${fmt.bytes(c.size)}`)); }));
    const sel = h("select", { onchange: () => { UI.pretrain.col = sel.value; draw(); } }, cols.map((n) => h("option", { value: n, selected: n === col }, n)));
    const sms = h("input", { type: "range", min: 1, max: 20, value: sm, onchange: () => { UI.pretrain.smooth = +sms.value; draw(); } });
    const ctrl = h("div", { class: "row", style: { marginBottom: "8px" } }, h("label", null, "grandezza ", sel), h("label", null, `media mobile (${sm}) `, sms));
    const main_ = card(`Curva di apprendimento: ${col}`, h("div", null, ctrl, series.length ? lineChart({ series, height: 300, xFmt: (v) => fmt.num(v), yFmt: (v) => fmt.num(v), zero: false, title: col }) : empty("Colonna assente nei file selezionati.")), { sub: "asse x: episodio", note: "Confronta il pre-addestramento con la sua linea nulla (`--no-learn`: stessi mondi, pesi fermi): senza il confronto un andamento non è un'evidenza." });
    // ultimo file selezionato: dettaglio morti e unità
    const first = datas[0];
    const extra = [];
    if (first) {
      const d = first.d;
      const dc = d.columns.filter((c) => c.startsWith("death_causes.")), dr = d.columns.filter((c) => c.startsWith("drives."));
      if (dc.length) extra.push(card("Cause di morte per episodio (primo file)", lineChart({ series: dc.map((c) => ({ key: c, name: CAUSE_IT[c.split(".")[1]] || c.split(".")[1], color: causeColor(c.split(".")[1]), x: d.x_index, y: d.series[c].map((v) => v ?? 0) })), stack: true, height: 220, xFmt: (v) => fmt.num(v), title: "cause di morte" }), { sub: "asse x: episodio" }));
      if (dr.length) extra.push(card("Pulsioni innate (primo file)", lineChart({ series: dr.map((c) => ({ key: c, name: c.slice(7), color: catColor("drv:" + c), x: d.x_index, y: d.series[c] })), height: 220, xFmt: (v) => fmt.num(v), title: "pulsioni" }), { sub: "asse x: episodio" }));
      const ab = d.lists && d.lists.alive_by_day;
      if (ab) extra.push(card("Vivi per giorno negli ultimi episodi", lineChart({ series: ab.map((arr, i) => ({ key: "e" + i, name: `ultimo −${ab.length - 1 - i}`, color: catColor("ab:" + i), x: arr.map((_, j) => j), y: arr })), height: 220, xFmt: (v) => fmt.num(v), title: "vivi per giorno" }), { sub: "asse x: giorno dell'episodio" }));
      extra.push(card("Ultimi episodi", d.last && d.last.length ? h("div", { class: "scroll" }, table(Object.keys(d.last[d.last.length - 1]).slice(0, 12), d.last.map((r) => Object.keys(d.last[d.last.length - 1]).slice(0, 12).map((k) => (typeof r[k] === "number" ? fmt.num(r[k]) : String(r[k] ?? "–")))))) : empty("—"), { table: false, sub: `${first.d.n_rows} righe` }));
    }
    swap(main, h("h1", null, "Pre-addestramento filogenetico"), h("div", { class: "sub", style: { marginBottom: "10px" } }, "Un episodio = un mondo intero; i pesi (FedAvg) passano di episodio in episodio. Seleziona più curve per sovrapporle."), h("div", { class: "split" }, card("File curve.jsonl", list, { table: false, flat: true }), h("div", { class: "grid" }, main_, ...extra)));
  };
  ctl.poll(draw, 15000);
}

/* ================================================================= KAGGLE */
async function vKaggle(ctl, main) {
  const meta = await api("/api/meta");
  const draw = async () => {
    const k = await api("/api/kaggle", ctl.abort.signal);
    const head = h("div", null, h("h1", null, "Kaggle"), h("div", { class: "row", style: { margin: "4px 0 12px" } },
      h("span", { class: "sub" }, k.enabled ? (k.cli ? `CLI: ${k.cli}` : "CLI kaggle non trovata (pip install kaggle)") : "disattivato (--no-kaggle)"),
      k.last_poll ? h("span", { class: "tiny" }, `ultimo controllo ${fmt.ago(k.last_poll)} · ogni ${fmt.dur(k.interval_s)} · scarico output: ${k.pull_mode}`) : null,
      k.polling ? pill("running", "controllo in corso") : null, k.pulling ? pill("running", "scarico " + k.pulling) : null,
      h("button", { class: "btn sm", type: "button", onclick: async () => { await api("/api/kaggle?refresh=1"); setTimeout(draw, 1500); } }, "controlla ora")));
    const err = k.last_error ? h("div", { class: "alert warn" }, h("span", { class: "ic" }, "▲"), h("div", null, h("b", null, "Kaggle: "), k.last_error)) : null;
    const note = h("div", { class: "note", style: { marginBottom: "12px" } }, "Lo stato arriva dalla CLI kaggle (kernels list/status) lanciata da questo computer: il token resta in ~/.kaggle e non passa mai dalla dashboard. Un kernel in corso non espone log né risultati parziali: compaiono quando termina e l'output viene scaricato in ", h("span", { class: "mono" }, (k.kaggle_out[0] || "—")), ".");
    const kern = k.kernels.length ? grid("g3", k.kernels.map((kn) => card(kn.ref, h("div", null,
      h("div", { class: "row" }, pill(kn.status), kn.running_since ? h("span", { class: "tiny" }, "in corso da " + fmt.dur(Date.now() / 1000 - kn.running_since) + " (da quando lo vediamo)") : null),
      kn.failure ? h("div", { class: "alert crit", style: { marginTop: "8px" } }, h("span", { class: "ic" }, "✕"), h("div", null, kn.failure)) : null, kn.error ? h("div", { class: "alert warn", style: { marginTop: "8px" } }, h("span", { class: "ic" }, "▲"), h("div", null, kn.error)) : null,
      h("div", { style: { marginTop: "8px" } }, kv({ "ultima esecuzione": kn.last_run || "–", "titolo": kn.title || "–", "controllato": fmt.ago(kn.checked), "output scaricato": k.pulled[kn.ref] ? (k.pulled[kn.ref].rc === 0 ? "sì, " + fmt.ago(k.pulled[kn.ref].t) : "fallito: " + (k.pulled[kn.ref].message || "")) : "no" })),
      kn.history && kn.history.length ? h("div", { class: "tiny", style: { marginTop: "8px" } }, "Cronologia: " + kn.history.slice(-6).map((e) => `${STATUS_IT[e.status] || e.status} ${fmt.clock(e.t)}`).join(" → ")) : null), { table: false }))) : empty(k.cli ? "Nessun kernel che inizia con “" + k.filter + "”. Dopo il primo `kaggle_run.py push/all` comparirà qui." : "—");
    const outs = k.outputs.map((o) => outputCard(o, meta));
    swap(main, head, err, note, kern, h("div", { style: { height: "14px" } }), outs.length ? h("div", null, h("h2", null, "Output scaricati"), outs) : card("Output scaricati", empty("Nessun summary.json in " + (k.kaggle_out.join(", ") || "nessuna cartella --kaggle-out") + ". Si crea con `kaggle_run.py pull` o dallo scarico automatico."), { table: false }));
  };
  ctl.poll(draw, 20000);
}

function outputCard(o, meta) {
  const sm = o.summary || {}, sc = o.selfcheck || sm.selfcheck || {};
  const src = meta.sources.find((s_) => s_.path === o.root);
  const secs = [];
  const claimsTable = (cl) => Array.isArray(cl) && cl.length && typeof cl[0] === "object" ? table(["ipotesi", "metrica", "verdetto", "seed"], cl.map((c) => [c.name || "–", c.metric || "–", c.verdict ? pill(VERDICT_CLS[c.verdict] || "idle", VERDICT_IT[c.verdict] || c.verdict) : "–", c.n_seeds ?? "–"])) : cl ? jsonTree(cl) : null;
  secs.push(card("Autoverifica", h("div", null, pill(sc.ok ? "ok" : "failed", sc.ok ? "superata" : "con problemi"), (sc.problems || []).length ? h("ul", null, sc.problems.map((p) => h("li", null, p))) : null, (sc.warnings || []).length ? h("ul", null, sc.warnings.map((p) => h("li", null, h("span", { class: "sub" }, "avviso: " + p)))) : null,
    sc.hardware ? kv({ CPU: sc.hardware.cpus, "RAM libera": sc.hardware.mem_avail_gb + " GB", GPU: (sc.hardware.gpus || []).map((g) => typeof g === "string" ? g : g.name || JSON.stringify(g)).join(", ") || "–", TPU: sc.hardware.tpu ? JSON.stringify(sc.hardware.tpu) : "–", Python: sc.hardware.python }) : null,
    sc.s_per_world_day ? h("div", { style: { marginTop: "8px" } }, h("h3", null, "Secondi per giorno di mondo"), hbars(Object.entries(sc.s_per_world_day).map(([k, v]) => ({ label: k, value: v, color: "var(--c1)" })), { fmt: (v) => fmt.num(v, 2) + " s" })) : null), { table: false, flat: true }));
  if (sm.phylo) secs.push(card("Pre-addestramento", h("div", null, kv({ episodi: sm.phylo.episodes, "decisioni (passi agente)": fmt.num(sm.phylo.agent_steps), rc: sm.phylo.rc }), sm.phylo.eval ? h("div", { style: { marginTop: "8px" } }, h("h3", null, "Test pulito (priore contro pesi casuali, semi mai visti)"), jsonTree(sm.phylo.eval)) : null), { table: false, flat: true }));
  for (const [k, t] of [["ablation", "Ablazioni del nucleo"], ["system2", "Sistema 2 (LLM)"]]) if (sm[k]) secs.push(card(t, h("div", null, kv({ giorni: sm[k].days, semi: sm[k].seeds, rc: sm[k].rc }), claimsTable(sm[k].claims)), { table: false, flat: true }));
  if (sm.bench) secs.push(card("Banco di prova LLM", jsonTree(sm.bench), { table: false, flat: true }));
  if (sm.serve) secs.push(card("Server LLM", jsonTree(sm.serve), { table: false, flat: true }));
  const logs = o.logs.length ? card("Log del kernel", table(["file", "dimensione", "modificato", ""], o.logs.map((l) => [l.name, fmt.bytes(l.size), fmt.ago(l.mtime), src ? link(`files?${q({ s: src.id, p: l.rel })}`, "apri") : ""]), { num: [1] }), { table: false, flat: true }) : null;
  const curves = o.curves.length ? h("div", { class: "tiny" }, "Curve di apprendimento: ", link("pretrain", `${o.curves.length} file nella vista Pre-addestramento`)) : null;
  const st = o.state || sm.state;
  return card(`${o.target} · ${o.dir}`, h("div", null,
    st ? h("div", { class: "tiny", style: { marginBottom: "8px" } }, `avviato ${fmt.time(st.start)} · budget ${st.budget_h ?? "?"} h · scadenza ${fmt.time(st.deadline)}${sm.finished ? " · finito " + fmt.time(sm.finished) : ""}`) : null,
    h("div", { class: "grid g2" }, secs), logs, curves), { sub: "scaricato " + fmt.ago(o.mtime), table: false });
}

/* ================================================================= MACCHINA */
async function vMachine(ctl, main) {
  const draw = async () => {
    const m = await api("/api/machine?points=360", ctl.abort.signal);
    const lat = m.latest, hist = m.history, t1 = hist.length ? hist[hist.length - 1].t : 0;
    const x = hist.map((p) => p.t - t1), xf = (v) => (v === 0 ? "ora" : fmt.dur(-v));
    const cards = [];
    (lat.gpus || []).forEach((g, i) => {
      cards.push(card(`GPU ${g.index}: ${g.name}`, h("div", null,
        grid("g4", tile("Uso", (g.util ?? "–") + "%", g.mem_util != null ? `memoria ${g.mem_util}%` : ""), tile("VRAM", g.mem_used_mb != null ? (g.mem_used_mb / 1024).toFixed(2) + " GB" : "–", `su ${(g.mem_total_mb / 1024).toFixed(1)} GB`), tile("Temperatura", (g.temp_c ?? "–") + " °C", g.fan != null ? `ventola ${g.fan}%` : ""), tile("Potenza", g.power_w != null ? g.power_w.toFixed(0) + " W" : "–", g.power_limit_w != null ? `limite ${g.power_limit_w.toFixed(0)} W` : "")),
        h("div", { style: { height: "10px" } }),
        lineChart({ series: [{ key: "u", name: "uso %", color: "var(--c1)", x, y: hist.map((p) => p.gpu[i] && p.gpu[i].util) }, { key: "m", name: "VRAM %", color: "var(--c2)", x, y: hist.map((p) => p.gpu[i] && p.gpu[i].mem) }], height: 190, yMin: 0, yMax: 100, yFmt: (v) => v + "%", xFmt: xf, title: "GPU" }),
        lineChart({ series: [{ key: "t", name: "temperatura °C", color: "var(--c8)", x, y: hist.map((p) => p.gpu[i] && p.gpu[i].temp) }], height: 150, zero: false, yFmt: (v) => v + "°", xFmt: xf, title: "temperatura" }),
        lineChart({ series: [{ key: "w", name: "potenza W", color: "var(--c4)", x, y: hist.map((p) => p.gpu[i] && p.gpu[i].power) }], height: 150, yFmt: (v) => v + " W", xFmt: xf, title: "potenza" })), { table: false }));
    });
    if (!(lat.gpus || []).length) cards.push(card("GPU", empty(m.gpu_error ? "nvidia-smi: " + m.gpu_error : "Nessuna GPU rilevata."), { table: false }));
    cards.push(card("CPU e RAM", h("div", null, lat.cpu_count ? h("div", { class: "tiny" }, `${lat.cpu_phys ?? "?"} core fisici · ${lat.cpu_count} logici${lat.load ? " · carico " + lat.load.map((v) => v.toFixed(2)).join(" / ") : ""}`) : null,
      lineChart({ series: [{ key: "c", name: "CPU %", color: "var(--c1)", x, y: hist.map((p) => p.cpu) }, { key: "r", name: "RAM %", color: "var(--c3)", x, y: hist.map((p) => p.mem) }], height: 210, yMin: 0, yMax: 100, yFmt: (v) => v + "%", xFmt: xf, title: "CPU e RAM" }),
      lat.mem ? kv({ RAM: `${lat.mem.used_gb.toFixed(1)} / ${lat.mem.total_gb.toFixed(1)} GB (${lat.mem.percent.toFixed(0)}%)`, Swap: lat.swap ? `${lat.swap.used_gb.toFixed(1)} / ${lat.swap.total_gb.toFixed(1)} GB` : "–", "Acceso da": lat.uptime_s ? fmt.dur(lat.uptime_s) : "–" }) : h("div", { class: "empty" }, "psutil non installato: `pip install psutil`"),
      (lat.cpu_cores || []).length ? h("div", { style: { marginTop: "8px" } }, h("h3", null, "Per core"), h("div", { style: { display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(70px, 1fr))", gap: "6px" } }, lat.cpu_cores.map((c, i) => h("div", { title: `core ${i}: ${c}%` }, h("div", { class: "tiny" }, "c" + i), progressBar(c / 100))))) : null), { table: false }));
    if ((lat.disks || []).length) cards.push(card("Dischi", hbars(lat.disks.map((d) => ({ label: d.path, value: 1 - d.free_gb / d.total_gb, text: `${d.free_gb.toFixed(0)} GB liberi di ${d.total_gb.toFixed(0)}`, color: d.free_gb < 5 ? "var(--crit)" : "var(--c1)" })), { fmt: (v) => fmt.pct(v), max: 1 }), { table: false, flat: true }));
    // lock
    const lk = m.lock;
    cards.push(card("GPU_LOCK", lk.locks.length ? h("div", null, lk.locks.map((l) => h("div", { style: { marginBottom: "8px" } }, h("div", { class: "row" }, pill(l.stale ? "warn" : "running", l.stale ? "orfano" : "occupata"), h("span", { class: "mono" }, l.path)),
      kv({ "modificato": fmt.dur(l.age_s) + " fa", "processo": l.holder_pid != null ? `${l.holder_pid} (${l.holder_alive === null ? "?" : l.holder_alive ? "vivo" : "non esiste"})` : "–" }), l.content ? h("pre", { class: "log", style: { maxHeight: "120px", marginTop: "6px" } }, l.content) : null))) : h("div", null, h("div", { class: "row" }, pill("ok", "libera (file assente)")), h("div", { class: "tiny", style: { marginTop: "6px" } }, lk.explicit.length ? "Controllato: " + lk.explicit.join(", ") : "Nessun GPU_LOCK nelle radici e nella cartella superiore (" + lk.searched.slice(0, 3).join(", ") + "…). Se il file sta altrove, indica il percorso con --gpu-lock.")), { table: false, flat: true }));
    cards.push(card("Processi dei job e della GPU", m.procs.length ? h("div", { class: "scroll" }, table(["pid", "comando", "CPU", "RAM", "VRAM", "thread", "da"], m.procs.map((p) => [p.pid, h("span", { class: "mono", title: p.cmd }, p.cmd.length > 120 ? p.cmd.slice(0, 118) + "…" : p.cmd), p.cpu != null ? p.cpu.toFixed(0) + "%" : "–", p.rss_mb.toFixed(0) + " MB", p.gpu_mem_mb == null ? "–" : p.gpu_mem_mb < 0 ? "?" : p.gpu_mem_mb.toFixed(0) + " MB", p.threads, fmt.ago(p.since)]), { num: [2, 3, 4, 5] })) : empty("Nessun processo di job riconosciuto: si elencano i processi Python che contengono emergence, velmind, vel_kaggle, kaggle, vllm, phylo… (aggiungi altri testi con --proc-pattern, o tutti i processi GPU con --all-gpu-procs)."), { table: false, flat: true }));
    swap(main, h("h1", null, "Macchina"), h("div", { class: "sub", style: { marginBottom: "10px" } }, `campionata ogni ${m.interval_s} s · finestra ${fmt.dur(hist.length * m.interval_s)}`), h("div", { class: "grid g2" }, cards));
  };
  ctl.poll(draw, 2500);
}

/* ================================================================= FILE E LOG */
async function vFiles(ctl, main, _, params) {
  const meta = await api("/api/meta");
  const logs = (await api("/api/logs")).logs;
  const sid = params.s, rel = params.p || "";
  const nav = (s_, p_) => { location.hash = "#/files?" + q({ s: s_, ...(p_ ? { p: p_ } : {}) }); };
  const left = h("div", { class: "grid" });
  left.append(card("Sorgenti", h("div", { class: "list" }, meta.sources.map((s_) => h("div", { class: "item" + (s_.id === sid && !rel ? " on" : ""), onclick: () => nav(s_.id, "") }, h("div", null, h("b", null, s_.label)), h("div", { class: "tiny mono", style: { wordBreak: "break-all" } }, s_.path), !s_.exists ? h("div", { class: "tiny" }, "non esiste") : null))), { table: false, flat: true }));
  left.append(card("Log più recenti", h("div", { class: "list scroll", style: { maxHeight: "320px" } }, logs.slice(0, 60).map((l) => h("div", { class: "item" + (l.source === sid && l.path === rel ? " on" : ""), onclick: () => nav(l.source, l.path), title: l.path }, h("div", null, l.name), h("div", { class: "tiny" }, `${l.source_label} · ${fmt.ago(l.mtime)} · ${fmt.bytes(l.size)}`)))), { table: false, flat: true }));
  const right = h("div");
  swap(main, h("h1", null, "File e log"), h("div", { class: "split" }, left, right));
  if (!sid) { right.append(card("Scegli un file", empty("Seleziona una sorgente o un log a sinistra. Si leggono solo file di testo, JSON, JSONL, CSV e immagini; i file con nomi da credenziali sono nascosti."), { table: false })); return; }
  let l = null;
  try {
    const info = rel ? await api(`/api/files/info?${q({ s: sid, p: rel })}`) : { dir: true };
    if (info.dir) l = await api(`/api/files/list?${q({ s: sid, p: rel })}`);
  } catch (e) { right.append(errBox(e)); return; }
  if (l) {
    const parts = rel.split("/").filter(Boolean);
    const crumbs = h("div", { class: "row", style: { marginBottom: "8px" } }, h("a", { href: "#/files?" + q({ s: sid }) }, meta.sources.find((x) => x.id === sid)?.label || sid), parts.map((p_, i) => [h("span", { class: "sub" }, "/"), h("a", { href: "#/files?" + q({ s: sid, p: parts.slice(0, i + 1).join("/") }) }, p_)]));
    right.append(card("Cartella", h("div", null, crumbs, l.entries.length ? table(["nome", "tipo", "dimensione", "modificato"], l.entries.map((e) => [h("a", { href: "#/files?" + q({ s: sid, p: [rel, e.name].filter(Boolean).join("/") }) }, (e.dir ? "▸ " : "") + e.name), e.kind, e.size == null ? "" : fmt.bytes(e.size), fmt.ago(e.mtime)]), { num: [2] }) : empty("cartella vuota"), l.truncated ? h("div", { class: "tiny" }, "elenco troncato") : null), { table: false }));
    return;
  }
  const holder = h("div");
  right.append(holder);
  let first = true;
  const draw = async () => {
    const f = await api(`/api/files/read?${q({ s: sid, p: rel, tail: UI.files.tail })}`, ctl.abort.signal);
    const bar = h("div", { class: "row", style: { marginBottom: "8px" } }, h("b", null, f.name), h("span", { class: "tiny" }, `${fmt.bytes(f.size)} · modificato ${fmt.ago(f.mtime)}`));
    if (f.raw) { swap(holder, card(f.name, h("img", { class: "plot", src: `/api/files/raw?${q({ s: sid, p: rel })}`, alt: f.name }), { table: false })); return; }
    if (f.json !== undefined) { swap(holder, card(f.name, h("div", { class: "tree" }, jsonTree(f.json)), { table: false, sub: fmt.bytes(f.size) })); return; }
    if (f.csv) { swap(holder, card(f.name, h("div", { class: "scroll" }, table(f.header, f.rows)), { table: false, sub: f.truncated ? "prime 5000 righe" : "" })); return; }
    if (f.jsonl) {
      const cols = f.columns.filter((c_) => !f.x_candidates.includes(c_));
      UI.files.cols = (UI.files.cols || []).filter((c_) => cols.includes(c_));
      if (!UI.files.cols.length) UI.files.cols = cols.slice(0, 2);
      const x = f.x_candidates[0] ? f.series[f.x_candidates[0]] : f.x_index;
      const sel = h("div", { class: "row" }, cols.slice(0, 60).map((c_) => { const on = UI.files.cols.includes(c_); return h("button", { class: "btn sm" + (on ? " on" : ""), type: "button", onclick: () => { on ? UI.files.cols.splice(UI.files.cols.indexOf(c_), 1) : UI.files.cols.length < 8 && UI.files.cols.push(c_); draw(); } }, c_); }));
      swap(holder, card(f.name, h("div", null, sel, h("div", { style: { height: "8px" } }), lineChart({ series: UI.files.cols.map((c_) => ({ key: c_, name: c_, color: catColor("col:" + c_), x: x.map((v, i) => v ?? i), y: f.series[c_] })), height: 280, zero: false, xFmt: (v) => fmt.num(v), title: f.name }), f.last.length ? h("div", { style: { marginTop: "10px" } }, h("h3", null, "Ultime righe"), h("pre", { class: "log", style: { maxHeight: "260px" } }, f.last.map((r) => JSON.stringify(r)).join("\n"))) : null), { table: false, sub: `${f.n_rows} righe${f.truncated ? " (prime 60000)" : ""}${f.bad_rows ? " · " + f.bad_rows + " illeggibili" : ""}` }));
      return;
    }
    // testo con coda
    const pre = h("pre", { class: "log", id: "logpre" });
    const wasBottom = first || (() => { const p0 = document.getElementById("logpre"); return !p0 || p0.scrollTop + p0.clientHeight >= p0.scrollHeight - 30; })();
    const flt = UI.files.filter.toLowerCase();
    const lines = f.text.split("\n").filter((ln) => !flt || ln.toLowerCase().includes(flt)).slice(-5000);
    for (const ln of lines) pre.append(h("span", { class: /traceback|error|errore|exception|failed|fatal|\bfail/i.test(ln) ? "err" : /warn|avviso/i.test(ln) ? "wrn" : "" }, ln + "\n"));
    const filter = h("input", { type: "search", placeholder: "filtra righe…", value: UI.files.filter });
    filter.addEventListener("input", () => { UI.files.filter = filter.value; clearTimeout(filter._t); filter._t = setTimeout(draw, 200); });
    const tailSel = h("select", { onchange: () => { UI.files.tail = +tailSel.value; draw(); } }, [[16384, "16 kB"], [65536, "64 kB"], [262144, "256 kB"], [1048576, "1 MB"]].map(([v, t]) => h("option", { value: v, selected: v === UI.files.tail }, "ultimi " + t)));
    const follow = h("label", null, h("input", { type: "checkbox", checked: UI.files.follow, onchange: (e) => { UI.files.follow = e.target.checked; } }), " segui");
    swap(holder, card(f.name, h("div", null, h("div", { class: "row", style: { marginBottom: "8px" } }, filter, tailSel, follow, h("span", { class: "tiny" }, `${fmt.bytes(f.size)} · modificato ${fmt.ago(f.mtime)}${f.truncated ? " · inizio troncato" : ""}`)), pre), { table: false }));
    const p1 = document.getElementById("logpre");
    if (p1 && UI.files.follow && wasBottom) p1.scrollTop = p1.scrollHeight;
    first = false;
  };
  ctl.poll(async () => { if (UI.files.follow || first) await draw(); }, 3000);
}

/* ---------------------------------------------------------------- avvio */
(async function init() {
  const nav = document.getElementById("nav");
  NAV.forEach(([k, t]) => nav.append(h("a", { href: "#/" + k, "data-k": k }, t)));
  try { metaCache = await api("/api/meta"); document.getElementById("ver").textContent = "v" + metaCache.version; } catch (e) { /* mostrato nell'intestazione */ }
  const th = localStorage.getItem("veldash-theme");
  if (th) document.documentElement.dataset.theme = th;
  document.getElementById("pills").before(h("button", { class: "btn sm", type: "button", title: "tema chiaro/scuro", onclick: () => { const cur = document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"); const nx = cur === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = nx; localStorage.setItem("veldash-theme", nx); route(); } }, "◐ tema"));
  window.addEventListener("hashchange", route);
  headerLoop();
  route();
})();
