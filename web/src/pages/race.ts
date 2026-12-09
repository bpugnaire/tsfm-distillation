// The race: the same fresh-data windows, each model's forecast revealed at that model's measured CPU latency.
// Every frame is a pure function of the time t (frame(t)), so a recording is exact whatever the screenshot speed.
// Views: "wall" = all windows in real time; "slow" = a few windows drawn large, slowed down.
import { scaleLinear } from "d3-scale";
import { select, type Selection } from "d3-selection";
import { area, line } from "d3-shape";
import { cssVar, loadJSON, type Explore } from "../lib/data";
import { header } from "../lib/nav";

header();
interface Race { latency_ms: Record<string, number>; hardware: string; setting: { threads: number; batch: number }; fresh_average: Record<string, number>; source: string[] }
const [EX, R, MF] = await Promise.all([loadJSON<Explore>("explore.json"), loadJSON<Race>("race.json"), loadJSON<{ n_params: number }>("models.json")]);
const SP = `${(MF.n_params / 1e6).toFixed(2)}M`; // the published student's parameter count, from models.json
const $ = (id: string) => document.getElementById(id)!;
const qs = new URLSearchParams(location.search);
let mode: "wall" | "slow" = qs.get("mode") === "slow" ? "slow" : "wall";
const SLOW = Number(qs.get("slow") ?? 30), K = Number(qs.get("k") ?? 3), HOLD = Number(qs.get("hold") ?? 1800), INTRO = Number(qs.get("intro") ?? 1000), SEED = Number(qs.get("seed") ?? 1);

// ---------------------------------------------------------------- the 4 racers (the student: fine-tuned where that arm exists; rivers zero-shot)
interface Racer { key: string; lat: string; name: string; sub: string; color: string; avg: number }
const RACERS: Racer[] = [
  { key: "fine_tuned", lat: "student-site-onnx-fp32", name: "Our student", sub: `${SP} params · fine-tuned`, color: cssVar("--student"), avg: R.fresh_average.fine_tuned },
  { key: "timestral-5m", lat: "timestral-5m", name: "Timestral-5M", sub: "5.2M params · Mistral AI · our teacher", color: cssVar("--co-mistral"), avg: R.fresh_average["timestral-5m"] },
  { key: "toto-2.0-22m", lat: "toto-2.0-22m", name: "Toto-2.0-22m", sub: "21.9M params · Datadog", color: cssVar("--co-datadog"), avg: R.fresh_average["toto-2.0-22m"] },
  { key: "t0-gamma", lat: "t0-gamma", name: "t0-gamma", sub: "256M params · The Forecasting Company", color: cssVar("--co-tfc"), avg: R.fresh_average["t0-gamma"] },
];
const lat = (r: Racer) => R.latency_ms[r.lat];

// ---------------------------------------------------------------- windows: every explorer window (random sample, seed 0), shuffled with a fixed seed
interface Win { ds: string; suite: string; series: string; start: string; ft: boolean; ctx: (number | null)[]; fut: (number | null)[]; fc: Record<string, { q: number[][]; score: number | null }> }
const WINS: Win[] = [];
for (const d of EX.datasets) {
  const by = Object.fromEntries(d.models.map((m) => [m.model, m]));
  d.windows.forEach((w, i) => {
    const fc: Win["fc"] = {};
    for (const r of RACERS) {
      const m = by[r.key] ?? (r.key === "fine_tuned" ? by.student : undefined);
      if (m) fc[r.key] = { q: m.q[i], score: m.score[i] };
    }
    WINS.push({ ds: d.label, suite: d.suite, series: w.series, start: w.start, ft: "fine_tuned" in by, ctx: w.context, fut: w.future, fc });
  });
}
function shuffle<T>(a: T[], seed: number): T[] { // mulberry32 + Fisher-Yates: the order depends on the seed only, never on scores
  let s = seed >>> 0;
  const rnd = () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const b = [...a];
  for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; }
  return b;
}
const ORDER = shuffle(WINS, SEED);
// close-up picks (?pick=wins, the default): windows where the student beats all three others, the clearest win of each
// dataset (margin = best other score / student score), datasets ordered by margin. ?pick=random keeps the seeded order.
const margin = (w: Win) => {
  const s = w.fc.fine_tuned?.score, o = RACERS.slice(1).map((r) => w.fc[r.key]?.score);
  return s == null || o.some((v) => v == null) ? 0 : Math.min(...(o as number[])) / s;
};
const N_WINS = WINS.filter((w) => margin(w) > 1).length;
const PICK = qs.get("pick") === "random" ? "random" : "wins";
// ?ds=wiki,solar,power: the datasets to show, in that order (suite suffixes); default as chosen by the owner for the launch post
const DS = (qs.get("ds") ?? "fr_power,wiki,fr_solar").split(",");
const BEST = DS.map((k) => WINS.filter((w) => w.suite === `fresh_${k}`))
  .filter((ws) => ws.length).map((ws) => ws.reduce((a, b) => (margin(b) > margin(a) ? b : a)))
  .filter((w) => margin(w) > 1);

// ---------------------------------------------------------------- helpers
const gmean = (v: number[]) => (v.length ? Math.exp(v.reduce((a, b) => a + Math.log(b), 0) / v.length) : NaN);
const fmtT = (ms: number) => (ms < 1000 ? `${ms < 10 ? ms.toFixed(1) : ms.toFixed(0)} ms` : `${(ms / 1000).toFixed(1)} s`);
const num = (v: number | null): number => (v === null ? NaN : v);
const S = 1080, PAD = 28, GAP = 18, SQ_W = (S - 2 * PAD - GAP) / 2;
let TOP = 150, SQ_H = 400; // the close-up view makes room for the dataset banner
const sqX = (i: number) => PAD + (i % 2) * (SQ_W + GAP), sqY = (i: number) => TOP + Math.floor(i / 2) * (SQ_H + GAP);
const BODY_T = 96; // square header height
type G = Selection<SVGGElement, unknown, HTMLElement, unknown>;

const svg = select<SVGSVGElement, unknown>("#stage").attr("viewBox", `0 0 ${S} ${S}`);
let frame: (t: number) => void = () => {};
let duration = 0;

function chrome(title: string, subtitle: string, note: string): G[] {
  svg.selectAll("*").remove();
  svg.append("rect").attr("width", S).attr("height", S).attr("fill", cssVar("--surface"));
  const y0 = TOP > 150 ? -4 : 0; // the close-up's header is a little tighter
  svg.append("text").attr("x", PAD).attr("y", 62 + y0).style("font-size", "38px").style("font-weight", "700").attr("fill", cssVar("--ink")).text(title);
  svg.append("text").attr("x", PAD).attr("y", 100 + y0).style("font-size", "19px").attr("fill", cssVar("--ink-2")).text(subtitle);
  svg.append("text").attr("x", PAD).attr("y", 128 + y0).style("font-size", "19px").attr("fill", cssVar("--ink-2")).text(note);
  const foot = svg.append("text").attr("x", PAD).attr("y", S - 44).style("font-size", "14px").attr("fill", cssVar("--muted"));
  foot.append("tspan").text("Error: quantile loss relative to a seasonal-naive forecast, geometric mean over the windows done so far (lower is better).");
  foot.append("tspan").attr("x", PAD).attr("dy", 19).text(`Timings: one 64-step forecast, ${R.setting.threads} thread, ${R.hardware} CPU. Student fine-tuned on each dataset's previous year (rivers: zero-shot).`);
  svg.append("text").attr("x", S - PAD).attr("y", S - 6).attr("text-anchor", "end").style("font-size", "14px").style("font-weight", "600").attr("fill", cssVar("--ink-2")).text("tinycast · bpugnaire.github.io/tsfm-distillation");
  return RACERS.map((r, i) => {
    const g = svg.append("g").attr("transform", `translate(${sqX(i)},${sqY(i)})`);
    g.append("rect").attr("width", SQ_W).attr("height", SQ_H).attr("rx", 12).attr("fill", cssVar("--page")).attr("stroke", cssVar("--border"));
    g.append("rect").attr("width", 6).attr("height", SQ_H - 24).attr("y", 12).attr("rx", 3).attr("fill", r.color);
    g.append("text").attr("x", 20).attr("y", 36).style("font-size", "24px").style("font-weight", "700").attr("fill", r.color).text(r.name);
    g.append("text").attr("class", "sub").attr("x", 20).attr("y", 60).style("font-size", "14px").attr("fill", cssVar("--muted")).text(r.sub);
    g.append("text").attr("class", "timer").attr("x", 20).attr("y", 84).style("font-size", "15px").style("font-weight", "600").attr("fill", cssVar("--ink-2"));
    g.append("text").attr("x", SQ_W - 16).attr("y", 26).attr("text-anchor", "end").style("font-size", "12px").attr("fill", cssVar("--muted")).text("error");
    g.append("text").attr("class", "err").attr("x", SQ_W - 16).attr("y", 62).attr("text-anchor", "end").style("font-size", "36px").style("font-weight", "700").attr("fill", cssVar("--ink"));
    g.append("text").attr("class", "errsub").attr("x", SQ_W - 16).attr("y", 84).attr("text-anchor", "end").style("font-size", "12px").attr("fill", cssVar("--muted"));
    return g;
  });
}

// ---------------------------------------------------------------- view 1: the wall, real time
function wall(): void {
  TOP = 150; SQ_H = 400;
  const N = ORDER.length, COLS = 10, ROWS = Math.ceil(N / COLS), bw = SQ_W - 36, bh = SQ_H - BODY_T - 14;
  const cw = bw / COLS, ch = bh / ROWS, TAIL = 48;
  const end = Math.max(...RACERS.map((r) => N * lat(r)));
  duration = end + 2500;
  const gs = chrome(`${N} forecasts, in real time`, `Each model forecasts the next 64 steps of the same ${N} real series, published after every model's release.`,
    `Played at each model's measured speed on a laptop CPU.`);
  const cells = gs.map((g, gi) => {
    const r = RACERS[gi], body = g.append("g").attr("transform", `translate(20,${BODY_T})`);
    return ORDER.map((w, i) => {
      const cg = body.append("g").attr("transform", `translate(${(i % COLS) * cw},${Math.floor(i / COLS) * ch})`);
      const ctx = w.ctx.slice(-TAIL).map(num), fut = w.fut.map(num), med = w.fc[r.key]?.q[1] ?? [];
      const vals = [...ctx, ...fut].filter(Number.isFinite);
      const lo = Math.min(...vals), hi = Math.max(...vals);
      const x = scaleLinear().domain([0, TAIL + 64]).range([2, cw - 2]), y = scaleLinear().domain([lo, hi === lo ? lo + 1 : hi]).range([ch - 3, 3]);
      const ln = line<number>().defined(Number.isFinite).x((_, k) => x(k)).y((v) => y(Math.max(lo - (hi - lo) * 0.3, Math.min(hi + (hi - lo) * 0.3, v))));
      cg.append("rect").attr("width", cw - 2).attr("height", ch - 2).attr("rx", 3).attr("fill", cssVar("--surface"));
      cg.append("path").attr("d", ln(ctx)).attr("fill", "none").attr("stroke", cssVar("--axis")).attr("stroke-width", 1);
      cg.append("path").attr("d", ln([...new Array(TAIL).fill(NaN), ...fut])).attr("fill", "none").attr("stroke", cssVar("--muted")).attr("stroke-width", 1).attr("opacity", 0.8);
      return cg.append("path").attr("d", ln([...new Array(TAIL).fill(NaN), ...med])).attr("fill", "none").attr("stroke", r.color).attr("stroke-width", 1.6).attr("opacity", 0);
    });
  });
  frame = (t: number) => {
    gs.forEach((g, gi) => {
      const r = RACERS[gi], L = lat(r), done = Math.min(N, Math.floor(t / L));
      cells[gi].forEach((p, i) => p.attr("opacity", i < done ? 1 : 0));
      const sc = ORDER.slice(0, done).map((w) => w.fc[r.key]?.score).filter((s): s is number => s != null);
      g.select(".err").text(sc.length ? gmean(sc).toFixed(2) : "–");
      g.select(".errsub").text(`${done} / ${N} windows`);
      g.select(".timer").text(done >= N ? `✓ all ${N} done in ${fmtT(N * L)}` : `${fmtT(t)} · ${fmtT(L)} per forecast`);
    });
  };
}

// ---------------------------------------------------------------- the dataset banner (close-up): icon, name, provider, date
const DSINFO: Record<string, { icon: "bolt" | "sun" | "wiki" | "wave" | "wind"; who: string }> = {
  fresh_fr_power: { icon: "bolt", who: "RTE éCO2mix open data" }, fresh_fr_solar: { icon: "sun", who: "RTE éCO2mix open data" },
  fresh_fr_wind: { icon: "wind", who: "RTE éCO2mix open data" }, fresh_wiki: { icon: "wiki", who: "Wikimedia pageviews API" },
  fresh_fr_river: { icon: "wave", who: "Hub'Eau hydrometry" }, fresh_paris_bike: { icon: "wave", who: "Ville de Paris open data" },
  fresh_paris_traffic: { icon: "wave", who: "Ville de Paris open data" }, fresh_mel_ped: { icon: "wave", who: "City of Melbourne open data" },
};
const LANG: Record<string, string> = { bn: "Bengali", en: "English", fr: "French", de: "German", es: "Spanish", it: "Italian", ja: "Japanese", ru: "Russian", zh: "Chinese", pt: "Portuguese", ar: "Arabic", hi: "Hindi", el: "Greek", nl: "Dutch", pl: "Polish", sv: "Swedish", tr: "Turkish", ko: "Korean", fa: "Persian", uk: "Ukrainian", id: "Indonesian", vi: "Vietnamese", he: "Hebrew", hu: "Hungarian", th: "Thai" };
function seriesName(w: Win): string {
  const m = /^wiki:([a-z-]+):(.+)$/.exec(w.series);
  if (m) return `${LANG[m[1]] ?? m[1]} Wikipedia, ${m[2].replace("-", " ")}`;
  return w.series.replace(/^[a-z]+:/, "");
}
function drawBanner(b: G, w: Win, j: number, n: number): void {
  b.selectAll("*").remove();
  const H = 66, info = DSINFO[w.suite] ?? { icon: "wave", who: "" }, ink = cssVar("--ink"), bg = cssVar("--page");
  b.append("rect").attr("width", S - 2 * PAD).attr("height", H).attr("rx", 12).attr("fill", bg).attr("stroke", cssVar("--border"));
  const ic = b.append("g").attr("transform", `translate(${H / 2 + 4},${H / 2})`);
  ic.append("circle").attr("r", 24).attr("fill", cssVar("--surface")).attr("stroke", cssVar("--axis"));
  const st = { fill: "none", stroke: ink, "stroke-width": 2.4, "stroke-linecap": "round", "stroke-linejoin": "round" };
  const P = (d: string, fill = false) => { const p = ic.append("path").attr("d", d); Object.entries(st).forEach(([k, v]) => p.attr(k, v)); if (fill) p.attr("fill", ink); };
  if (info.icon === "bolt") P("M3,-15 L-8,2 L0,2 L-3,15 L8,-2 L0,-2 Z", true);
  else if (info.icon === "sun") { ic.append("circle").attr("r", 6.5).attr("fill", ink); for (let a = 0; a < 8; a++) { const c = Math.cos(a * Math.PI / 4), s2 = Math.sin(a * Math.PI / 4); P(`M${11 * c},${11 * s2} L${16 * c},${16 * s2}`); } }
  else if (info.icon === "wiki") ic.append("text").attr("text-anchor", "middle").attr("y", 9).style("font-family", "Georgia, 'Times New Roman', serif").style("font-size", "26px").attr("fill", ink).text("W");
  else if (info.icon === "wind") { P("M-14,-6 H6 a5,5 0 1 0 -5,-5"); P("M-14,1 H11 a5,5 0 1 1 -5,5"); P("M-14,8 H0"); }
  else P("M-15,3 q4,-8 8,0 t8,0 t8,0 t6,-2");
  const day = new Date(w.start + ":00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
  b.append("text").attr("x", H + 16).attr("y", 29).style("font-size", "23px").style("font-weight", "700").attr("fill", ink).text(w.ds);
  b.append("text").attr("x", H + 16).attr("y", 52).style("font-size", "15px").attr("fill", cssVar("--ink-2"))
    .text(`${seriesName(w)} · hourly · forecast from ${day}${info.who ? ` · ${info.who}` : ""}`);
  b.append("text").attr("x", S - 2 * PAD - 18).attr("y", 41).attr("text-anchor", "end").style("font-size", "19px").style("font-weight", "600").attr("fill", cssVar("--muted")).text(`${j + 1} / ${n}`);
}

// ---------------------------------------------------------------- view 2: a few windows, large, slowed down
function slow(): void {
  TOP = 226; SQ_H = 386;
  const W = (PICK === "wins" ? BEST : ORDER).slice(0, K), TAIL = 128, bw = SQ_W - 36, bh = SQ_H - BODY_T - 40;
  const seg = INTRO + Math.max(...RACERS.map(lat)) * SLOW + HOLD; // per window: history drawn, then the race, then a pause
  duration = K * seg + 1500;
  const gs = chrome(`${SP} parameters: faster, and closer to reality`, PICK === "wins"
    ? `Real data published after every model's release. Shown: series where our student wins (${N_WINS} of ${WINS.length}).`
    : `Real data published after every model's release. All four start together.`,
    `Lines drawn at each model's measured speed, slowed ${SLOW}×. Dashed: what actually happened.`);
  svg.selectAll<SVGTextElement, unknown>("text").filter(function () { return (this.textContent ?? "").startsWith("Error: quantile"); })
    .select("tspan").text("Error: quantile loss relative to a seasonal-naive forecast, on the window shown (lower is better).");
  const banner = svg.append("g").attr("transform", `translate(${PAD},144)`);
  const parts = gs.map((g, gi) => {
    const r = RACERS[gi], body = g.append("g").attr("transform", `translate(20,${BODY_T + 8})`);
    body.append("rect").attr("width", bw).attr("height", bh).attr("rx", 6).attr("fill", cssVar("--surface"));
    const ctx = body.append("path").attr("fill", "none").attr("stroke", cssVar("--muted")).attr("stroke-width", 1.6);
    const fut = body.append("path").attr("fill", "none").attr("stroke", cssVar("--ink")).attr("stroke-width", 2).attr("stroke-dasharray", "6 4");
    const band = body.append("path").attr("fill", r.color).attr("opacity", 0.22);
    const med = body.append("path").attr("fill", "none").attr("stroke", r.color).attr("stroke-width", 3);
    const now = body.append("line").attr("stroke", cssVar("--axis")).attr("y1", 0).attr("y2", bh);
    const dots = g.append("g").attr("transform", `translate(20,${SQ_H - 18})`);
    return { r, ctx, fut, band, med, now, dots };
  });
  const scales = W.map((w) => {
    const vals = [...w.ctx.slice(-TAIL), ...w.fut].map(num).filter(Number.isFinite);
    const lo = Math.min(...vals), hi = Math.max(...vals), m = (hi - lo) * 0.12 || 1;
    return { x: scaleLinear().domain([0, TAIL + 64]).range([4, bw - 4]), y: scaleLinear().domain([lo - m, hi + m]).range([bh - 4, 4]).clamp(true) };
  });
  frame = (t: number) => {
    const j = Math.min(K - 1, Math.floor(t / seg)), ti = t - j * seg, tw = ti - INTRO, w = W[j], { x, y } = scales[j];
    const hist = w.ctx.slice(-TAIL).map(num), shown = Math.ceil(Math.min(1, ti / INTRO) * TAIL); // history drawn left to right
    if (banner.attr("data-j") !== String(j)) drawBanner(banner.attr("data-j", j), w, j, W.length);
    const ln = line<number>().defined(Number.isFinite).x((_, k) => x(k)).y((v) => y(v));
    for (const p of parts) {
      const L = lat(p.r), f = Math.max(0, Math.min(1, tw / (L * SLOW))), n = Math.floor(f * 64), q = w.fc[p.r.key]?.q;
      p.ctx.attr("d", ln(hist.map((v, k) => (k < shown ? v : NaN))));
      // the real future appears in a square only once its model has answered
      p.fut.attr("d", f >= 1 ? ln([...new Array(TAIL - 1).fill(NaN), hist[TAIL - 1], ...w.fut.map(num)]) : null);
      p.now.attr("x1", x(TAIL - 0.5)).attr("x2", x(TAIL - 0.5)).attr("opacity", tw >= 0 ? 1 : 0);
      const idx = Array.from({ length: n }, (_, k) => k);
      p.med.attr("d", q && n > 1 ? line<number>().x((k) => x(TAIL + k)).y((k) => y(q[1][k]))(idx) : null);
      p.band.attr("d", q && n > 1 ? area<number>().x((k) => x(TAIL + k)).y0((k) => y(q[0][k])).y1((k) => y(q[2][k]))(idx) : null);
      const finished = W.map((_, i) => i < j || (i === j && f >= 1));
      const sc = finished[j] ? w.fc[p.r.key]?.score : null; // this window's error only: it resets with each new series
      const g = select(p.dots.node()!.parentNode as SVGGElement);
      g.select(".err").text(sc != null ? sc.toFixed(2) : "–");
      if (p.r.key === "fine_tuned") g.select(".sub").text(`${SP} params · ${w.ft ? "fine-tuned" : "zero-shot (no fine-tuned run here)"}`);
      g.select(".errsub").text(`this series · ${p.r.avg.toFixed(2)} on all fresh data`);
      g.select(".timer").text(tw < 0 ? "reading the history…" : f >= 1 ? `✓ done in ${fmtT(L)}` : `forecasting… ${fmtT(tw / SLOW)}`);
      p.dots.selectAll("*").remove();
      W.forEach((_, i) => p.dots.append("circle").attr("cx", i * 16 + 5).attr("cy", 0).attr("r", 5).attr("fill", finished[i] ? p.r.color : "none").attr("stroke", p.r.color));
    }
  };
}

// ---------------------------------------------------------------- run: live with requestAnimationFrame, or driven by a recorder via window.race
let raf = 0;
function start(): void {
  cancelAnimationFrame(raf);
  (mode === "wall" ? wall : slow)();
  const t0 = performance.now();
  const tick = () => { const t = performance.now() - t0; frame(Math.min(t, duration)); if (t < duration) raf = requestAnimationFrame(tick); };
  if (!qs.has("record")) raf = requestAnimationFrame(tick); else frame(0);
}
(window as unknown as { race: object }).race = { frame: (t: number) => frame(t), get duration() { return duration; } };
function seg(): void {
  $("mode").innerHTML = ([["wall", "All windows, real time"], ["slow", "Close-up, slowed down"]] as const)
    .map(([k, l]) => `<button type="button" data-k="${k}" aria-pressed="${k === mode}">${l}</button>`).join("");
  $("mode").querySelectorAll<HTMLButtonElement>("button").forEach((b) => (b.onclick = () => { mode = b.dataset.k as typeof mode; seg(); start(); }));
}
$("replay").onclick = start;
$("lede").innerHTML = `The same ${ORDER.length} fresh-data forecasts, each replayed at its model's measured CPU speed.`;
$("cap").innerHTML = `Wall: all ${WINS.length} random windows. Close-up: the clearest student win of each dataset (it beats all three on ${N_WINS} of ${WINS.length}; <code>?pick=random</code> for random ones). Latency: one 64-step forecast, ${R.setting.threads} thread, ${R.hardware}. Sources: ${R.source.map((x) => `<code>${x}</code>`).join(", ")}.`;
seg();
start();
