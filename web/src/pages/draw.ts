// Demo page: the student runs in this tab (onnxruntime-web): the draw pad.
import { scaleLinear } from "d3-scale";
import { select } from "d3-selection";
import { area, line } from "d3-shape";
import { cssVar, loadJSON, type Manifest, type Shape, type Shapes } from "../lib/data";
import { header } from "../lib/nav";
import { CONTEXT, LEVELS, Student } from "../lib/ort";
import { rollout, rolloutMedian } from "../lib/rollout";

header();
const $ = (id: string) => document.getElementById(id)!;
const L = LEVELS.map((v) => Math.round(v * 100));
const BANDS: [number, number, number][] = [[1, 99, 0.14], [10, 90, 0.26], [30, 70, 0.42]];
const [mf, sh] = await Promise.all([loadJSON<Manifest>("models.json"), loadJSON<Shapes>("shapes.json")]);

// ---------------------------------------------------------------- the model
const model = await Student.load(`${mf.onnx}.fp32.onnx`);
const lat: number[] = [];
function timed(ms: number, total: number, passes: number, h: number): void {
  lat.push(ms); if (lat.length > 50) lat.shift();
  const med = [...lat].sort((a, b) => a - b)[Math.floor(lat.length / 2)];
  $("readout").innerHTML = `<b>${med.toFixed(1)} ms</b> per ${mf.horizon}-step forecast, in this tab` + (passes > 1 ? ` · ${h} steps: ${total.toFixed(0)} ms` : "");
}

// ---------------------------------------------------------------- draw pad
const DRAWABLE = 576, H = mf.horizon, LONG = 256, MAX_H = 512, PATHS = 32, IDLE_MS = 300, W = 960, Hpx = 340;
const horizonEl = $("horizon") as HTMLSelectElement;
let long = true, STEPS = DRAWABLE + LONG;
const pad = $("pad") as unknown as SVGSVGElement;
const presetEl = $("preset") as HTMLSelectElement, teacherBtn = $("teacher") as HTMLButtonElement;
const x = scaleLinear().domain([0, STEPS]).range([0, W]);
const y = scaleLinear().domain([0, 100]).range([Hpx - 6, 6]);
let values: number[] = new Array(DRAWABLE).fill(NaN);
const history: number[][] = [];
let tip = -1, origin = -1, truth: number[] | null = null, truthLong: number[] | null = null, teacher: number[] | null = null, showTeacher = false;
let forecast: { origin: number; q: number[][] } | null = null, busy = false, dirty = false;
let gen = 0, idleTimer = 0; // gen: bumped on every new input, so a running path rollout knows it is stale

function render(): void {
  const svg = select(pad).attr("viewBox", `0 0 ${W} ${Hpx}`).attr("width", "100%");
  svg.selectAll("*").remove();
  const tr = long && truthLong ? truthLong : truth;
  for (const t of [20, 40, 60, 80]) svg.append("line").attr("x1", 0).attr("x2", W).attr("y1", y(t)).attr("y2", y(t)).attr("stroke", cssVar("--grid"));
  svg.append("rect").attr("x", x(DRAWABLE)).attr("width", x(STEPS) - x(DRAWABLE)).attr("height", Hpx).attr("fill", cssVar("--wash"));
  const ln = line<number>().defined(Number.isFinite).x((_, i) => x(i)).y((d) => y(d));
  if (tr) svg.append("path").attr("d", line<number>().x((_, i) => x(tip + 1 + i)).y((d) => y(d))(tr.slice(0, STEPS - tip - 1)))
    .attr("fill", "none").attr("stroke", cssVar("--ink")).attr("stroke-width", 1.4).attr("stroke-dasharray", "4 3");
  svg.append("path").attr("d", ln(values.map((v, i) => (i > origin ? v : NaN)))).attr("fill", "none").attr("stroke", cssVar("--ink")).attr("stroke-width", 1.4).attr("stroke-dasharray", "4 3");
  svg.append("path").attr("d", ln(values.map((v, i) => (i <= origin ? v : NaN)))).attr("fill", "none").attr("stroke", cssVar("--ink-2")).attr("stroke-width", 1.8);
  if (origin >= 0 && origin - CONTEXT + 1 > 0)
    svg.append("rect").attr("x", 0).attr("width", x(origin - CONTEXT + 1)).attr("height", Hpx).attr("fill", cssVar("--page")).attr("opacity", 0.6);
  if (forecast) {
    const s = forecast.origin + 1, c = cssVar("--student");
    for (const [a, b, op] of BANDS)
      svg.append("path").attr("d", area<number>().defined((d, i) => Number.isFinite(d) && Number.isFinite(forecast!.q[L.indexOf(b)][i])).x((_, i) => x(s + i)).y0((d) => y(d)).y1((_, i) => y(forecast!.q[L.indexOf(b)][i]))(forecast.q[L.indexOf(a)])).attr("fill", c).attr("opacity", op);
    svg.append("path").attr("d", line<number>().x((_, i) => x(s + i)).y((d) => y(d))(forecast.q[L.indexOf(50)])).attr("fill", "none").attr("stroke", c).attr("stroke-width", 2.4);
    if (showTeacher && teacher && forecast.origin === tip) { // on top of the student, so it shows where the two agree
      const tl = line<number>().x((_, i) => x(s + i)).y((d) => y(d))(teacher);
      svg.append("path").attr("d", tl).attr("fill", "none").attr("stroke", cssVar("--surface")).attr("stroke-width", 5).attr("opacity", 0.8);
      svg.append("path").attr("d", tl).attr("fill", "none").attr("stroke", cssVar("--teacher")).attr("stroke-width", 2.6).attr("stroke-dasharray", "7 4");
      const te = teacher[teacher.length - 1];
      svg.append("text").attr("x", x(s + teacher.length - 1) + 6).attr("y", y(te) - 8).attr("class", "lbl halo").style("fill", cssVar("--teacher")).style("font-weight", "600").text(mf.teacher.label);
    }
    svg.append("line").attr("x1", x(forecast.origin + 0.5)).attr("x2", x(forecast.origin + 0.5)).attr("y1", 0).attr("y2", Hpx).attr("stroke", cssVar("--axis"));
    if (forecast.q[0].length > H) {
      svg.append("line").attr("x1", x(s + H - 0.5)).attr("x2", x(s + H - 0.5)).attr("y1", 0).attr("y2", Hpx).attr("stroke", cssVar("--axis")).attr("stroke-dasharray", "2 4");
      svg.append("text").attr("x", x(s + H - 0.5) + 6).attr("y", 16).attr("class", "lbl").text("rolled out →");
    }
  }
  if (tip < 0) svg.append("text").attr("x", W / 2).attr("y", Hpx / 2).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", "16px").text("draw here, left to right");
  const items = [
    `<span><i style="border-color:var(--student)"></i>forecast (median)</span>`,
    `<span><i class="band" style="background:color-mix(in srgb, var(--student) 30%, transparent)"></i>40%, 80% and 98% intervals</span>`,
  ];
  if (forecast && forecast.q[0].length > H) items.push(`<span class="muted">after ${H} steps: rolled out</span>`);
  if (tr || values.some((v, i) => i > origin && Number.isFinite(v))) items.push(`<span><i class="dash" style="border-color:var(--ink)"></i>what actually happened</span>`);
  if (showTeacher && teacher) items.push(`<span><i class="dash" style="border-color:var(--teacher)"></i>teacher (${mf.teacher.label}), median, first ${teacher.length} steps</span>`);
  if (origin - CONTEXT + 1 > 0) items.push(`<span class="muted">faded: older than the ${CONTEXT} points the model reads</span>`);
  $("legend").innerHTML = items.join("");
}

async function pump(): Promise<void> {
  if (busy || !dirty) return;
  dirty = false;
  const o = origin, ctx = values.slice(0, o + 1);
  if (o < 0 || ctx.filter(Number.isFinite).length < 16) { forecast = null; render(); return; }
  busy = true;
  try {
    const h = long ? Math.min(MAX_H, STEPS - 1 - o) : H;
    const { q, ms, msFirst, passes } = await rolloutMedian(model, ctx, h);
    forecast = { origin: o, q };
    timed(msFirst, ms, passes, h);
    const my = ++gen;
    clearTimeout(idleTimer);
    if (h > H) idleTimer = window.setTimeout(() => void bands(my, o, ctx, h), IDLE_MS);
  } finally { busy = false; }
  render();
  if (dirty) requestAnimationFrame(() => void pump());
}
const request = () => { dirty = true; gen++; requestAnimationFrame(() => void pump()); };
async function bands(my: number, o: number, ctx: number[], h: number): Promise<void> {
  // Pen at rest: sampled paths for honest bands past step 64, in small chunks, abandoned as soon as the input changes.
  if (busy || my !== gen) return;
  busy = true;
  try {
    const r = await rollout(model, ctx, h, PATHS, 0.9, () => my !== gen || drawing);
    if (r && my === gen) { forecast = { origin: o, q: r.q }; render(); }
  } finally { busy = false; }
  if (dirty) requestAnimationFrame(() => void pump());
}

const idxAt = (cx: number) => { const r = pad.getBoundingClientRect(); return Math.round(x.invert(((cx - r.left) / r.width) * W)); };
const valAt = (cy: number) => { const r = pad.getBoundingClientRect(); return Math.max(0, Math.min(100, y.invert(((cy - r.top) / r.height) * Hpx))); };
let drawing = false, prev: [number, number] | null = null;
pad.addEventListener("pointerdown", (e) => {
  if (idxAt(e.clientX) >= DRAWABLE) return;
  drawing = true; prev = null; pad.setPointerCapture(e.pointerId);
  history.push([...values]); truth = truthLong = null; setTeacher(null);
  stroke(e);
});
pad.addEventListener("pointermove", (e) => {
  if (drawing) return stroke(e);
  if (tip < 0) return;
  const i = Math.min(Math.max(idxAt(e.clientX), 0), tip);
  if (Number.isFinite(values[i]) && i !== origin) { origin = i; request(); }
});
pad.addEventListener("pointerup", () => { drawing = false; prev = null; request(); });
pad.addEventListener("pointerleave", () => { if (!drawing && origin !== tip) { origin = tip; request(); } });
function stroke(e: PointerEvent): void {
  const i = Math.max(0, Math.min(DRAWABLE - 1, idxAt(e.clientX))), v = valAt(e.clientY);
  if (prev) { // fill every step between two pointer events by linear interpolation
    const [i0, v0] = prev;
    for (let k = Math.min(i0, i); k <= Math.max(i0, i); k++) values[k] = i === i0 ? v : v0 + ((v - v0) * (k - i0)) / (i - i0);
  } else values[i] = v;
  for (let k = i + 1; k < DRAWABLE; k++) values[k] = NaN; // the pen tip is "now": erase what was ahead of it
  prev = [i, v]; tip = origin = i; presetEl.value = "";
  render(); request();
}
function setTeacher(t: number[] | null): void { // the teacher's forecasts are precomputed, so only the preset shapes have one
  teacher = t; teacherBtn.disabled = !t;
  teacherBtn.textContent = t ? "Show teacher" : "Teacher: pick a shape";
  teacherBtn.title = t ? "" : "The teacher cannot run in your browser: its forecasts are precomputed for the preset shapes";
}
function lastFinite(v: number[]): number { for (let k = v.length - 1; k >= 0; k--) if (Number.isFinite(v[k])) return k; return -1; }
function restore(v: number[]): void { values = v; tip = origin = lastFinite(v); truth = truthLong = null; setTeacher(null); presetEl.value = ""; if (tip < 0) forecast = null; render(); request(); }
$("clear").onclick = () => { history.push([...values]); restore(new Array(DRAWABLE).fill(NaN)); };
$("undo").onclick = () => { if (history.length) restore(history.pop()!); };
teacherBtn.onclick = () => { showTeacher = !showTeacher; teacherBtn.setAttribute("aria-pressed", String(showTeacher)); render(); };

function scaled(s: Shape): (v: number) => number {
  const all = [...s.context, ...s.future].filter((v): v is number => v !== null);
  const lo = Math.min(...all), hi = Math.max(...all);
  return (v: number) => 10 + (80 * (v - lo)) / (hi - lo || 1);
}
function loadShape(name: string): void {
  const s = sh.shapes.find((z) => z.name === name);
  if (!s) return;
  const f = scaled(s);
  history.push([...values]);
  values = new Array(DRAWABLE).fill(NaN);
  s.context.forEach((c, i) => { values[i] = c === null ? NaN : f(c); });
  tip = origin = s.context.length - 1;
  truth = s.future.map(f);
  truthLong = s.future_long ? s.future_long.map(f) : null;
  setTeacher(s.teacher_median.map(f));
  presetEl.value = name;
  render(); request();
}
presetEl.onchange = () => loadShape(presetEl.value);
horizonEl.onchange = () => {
  long = horizonEl.value === "long"; STEPS = DRAWABLE + (long ? LONG : H); x.domain([0, STEPS]);
  forecast = null; render(); request();
};
for (const s of sh.shapes) presetEl.add(new Option(s.label, s.name));
loadShape(new URLSearchParams(location.search).get("shape") ?? "two_seasonalities");
