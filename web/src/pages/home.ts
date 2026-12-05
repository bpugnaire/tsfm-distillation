import { scaleLinear } from "d3-scale";
import { select } from "d3-selection";
import { area, line } from "d3-shape";
import { cssVar, fmtParams, hideTip, loadJSON, showTip, type Manifest, type Ratio, type Results, type Shape, type Shapes, type TermRow } from "../lib/data";
import { header } from "../lib/nav";
import { CONTEXT, LEVELS, Student } from "../lib/ort";
import { rollout, rolloutMedian } from "../lib/rollout";

header();
const $ = (id: string) => document.getElementById(id)!;
const L = LEVELS.map((v) => Math.round(v * 100));
const BANDS: [number, number, number][] = [[1, 99, 0.14], [10, 90, 0.26], [30, 70, 0.42]];

const [mf, res, sh] = await Promise.all([loadJSON<Manifest>("models.json"), loadJSON<Results>("results.json"), loadJSON<Shapes>("shapes.json")]);
const ratio = Math.round(mf.teacher.n_params / mf.n_params);
const find = (title: string) => res.findings.find((f) => f.title.startsWith(title))!;
const fam = res.family;
const pct = (r: number) => `${r < 1 ? "−" : "+"}${Math.abs(Math.round((r - 1) * 100))}%`;
const ci = (r: Ratio) => `${r[0].toFixed(3)} [${r[1].toFixed(3)}, ${r[2].toFixed(3)}]`;
const verdict = (r: Ratio): "win" | "loss" | "tie" => (r[2] < 1 ? "win" : r[1] > 1 ? "loss" : "tie");

// ---------------------------------------------------------------- claim + key numbers
const kdGt = find("Teacher forecasts are better labels").contrasts.find((c) => c.name.includes("3M"))!.ratio;
const FOCUS = fam.models.filter((m) => m.company !== "AWS");
const tally = (mode: "ft" | "zs") => {
  const t = { win: 0, tie: 0, loss: 0 };
  for (const d of fam.datasets) for (const m of FOCUS) {
    const r = mode === "ft" ? d.fine_tuned?.vs[m.model] : d.zero_shot[m.model];
    if (r) t[verdict(r)]++;
  }
  return t;
};
const ftT = tally("ft");
$("lede").innerHTML = `We distilled <b>${mf.teacher.label}</b> (Mistral AI) into a ${fmtParams(mf.n_params)}-parameter probabilistic forecaster
  that runs in your browser. On ${fam.datasets.filter((d) => d.fine_tuned).length} datasets published after every model's release, fine-tuned on one year of
  each dataset's history, it beats Timestral, Toto 2.0 or t0 in <b>${ftT.win} of ${ftT.win + ftT.tie + ftT.loss}</b> paired comparisons and ties ${ftT.tie}.
  On the public GIFT-Eval benchmark, the larger models stay clearly ahead. Both results are below.`;
const numbers = (ms: string) => {
  $("numbers").innerHTML = [
    [fmtParams(mf.n_params), `parameters (teacher: ${fmtParams(mf.teacher.n_params)}, ${ratio}× more)`],
    [`${mf.size_mb.int8.toFixed(1)} MB`, `int8 model download (${mf.size_mb.fp32.toFixed(1)} MB fp32)`],
    [ms, "per 64-step forecast, measured in this tab"],
    [pct(kdGt[0]), "error from training on teacher forecasts instead of the real future (3 seeds)"],
  ].map(([v, l]) => `<div><b>${v}</b><span>${l}</span></div>`).join("");
};
numbers("…");

// ---------------------------------------------------------------- 01 families on fresh data
{
  let mode = "ft" as "ft" | "zs";
  const MODES: [typeof mode, string][] = [["ft", "Fine-tuned on 1 year of history"], ["zs", "Untouched (zero-shot)"]];
  const ROWS = fam.models.filter((m) => m.company !== "AWS" || m.model === "chronos-2");
  const first = fam.datasets[0];
  $("fam-lede").innerHTML = `${fam.datasets.length} test sets whose forecast targets start after every model's release (from ${first.target_start}), so no model can have
    trained on them. Each cell compares our student with one model on the same windows: <b>−12%</b> means our error is 12% lower.
    The other models are used as released. The fine-tuned student starts from the distilled weights and trains on the year before the test period,
    replaying distillation windows to avoid forgetting (3 seeds; the setup was fixed before seeing any result).`;
  const draw = () => {
    $("fam-mode").innerHTML = MODES.map(([k, l]) => `<button type="button" data-k="${k}" aria-pressed="${k === mode}">${l}</button>`).join("");
    $("fam-mode").querySelectorAll<HTMLButtonElement>("button").forEach((b) => (b.onclick = () => { mode = b.dataset.k as typeof mode; draw(); }));
    const t = tally(mode);
    $("fam-score").innerHTML = `Against Timestral, Toto and t0: <b class="win">${t.win} wins</b> · ${t.tie} ties · <b class="loss">${t.loss} losses</b>`;
    const head = `<thead><tr><th class="mh">model</th>${fam.datasets.map((d) => `<th class="num"><a href="results.html?tab=${d.suite}#boards">${d.label.replace(/ \(.*\)/, "")}</a><span>${d.label.match(/\((.*)\)/)?.[1] ?? ""} · ${d.n_series} series</span></th>`).join("")}</tr>
      <tr class="ours"><td>Our student, score</td>${fam.datasets.map((d) => {
        const v = mode === "ft" ? d.fine_tuned?.rel_wql : d.student.rel_wql;
        return `<td class="num">${v != null ? v.toFixed(3) : "–"}</td>`;
      }).join("")}</tr></thead>`;
    let lastCo = "";
    const body = ROWS.map((m) => {
      const co = m.company !== lastCo ? `<tr class="co"><td colspan="${fam.datasets.length + 1}">${m.company}${m.company === "AWS" ? " · for reference" : ""}</td></tr>` : "";
      lastCo = m.company;
      const cells = fam.datasets.map((d) => {
        const r = mode === "ft" ? d.fine_tuned?.vs[m.model] : d.zero_shot[m.model];
        const own = d.rows.find((x) => x.model === m.model)!;
        if (!r) return `<td class="num cell na" title="No history before the archive started: zero-shot only">–</td>`;
        const v = verdict(r), k = Math.min(Math.abs(Math.log(r[0])) / Math.log(1.3), 1);
        const bg = v === "tie" ? "transparent" : `color-mix(in srgb, var(--${v}) ${Math.round(12 + 50 * k)}%, var(--surface))`;
        return `<td class="num cell ${v}" style="background:${bg}" data-tip="<b>${m.label}</b> on ${d.label}<br>ours / theirs ${ci(r)}<br>their score ${own.rel_wql.toFixed(3)}">${v === "tie" ? "tie" : pct(r[0])}</td>`;
      }).join("");
      return `${co}<tr><td class="mh">${m.label}<span>${fmtParams(m.n_params)} params${m.model === mf.teacher.name ? ' · <b class="tag">our teacher</b>' : ""}</span></td>${cells}</tr>`;
    }).join("");
    $("fam").innerHTML = head + `<tbody>${body}</tbody>`;
    $("fam").querySelectorAll<HTMLElement>("td[data-tip]").forEach((td) => {
      td.addEventListener("mousemove", (e) => showTip(e, td.dataset.tip!));
      td.addEventListener("mouseleave", hideTip);
    });
  };
  draw();
  $("fam-legend").innerHTML = `<span><i class="sw" style="background:color-mix(in srgb, var(--win) 55%, var(--surface))"></i>our error lower (95% interval below 1)</span>
    <span><i class="sw" style="background:color-mix(in srgb, var(--loss) 55%, var(--surface))"></i>our error higher</span>
    <span><i class="sw" style="border:1px solid var(--border)"></i>tie: the interval contains 1</span>`;
  $("fam-cap").innerHTML = `Score: weighted quantile loss divided by seasonal naive's on the same window, geometric mean over windows. Cell: paired ratio of our score to theirs, 95% interval from a bootstrap that resamples whole series (hover a cell).
    Rivers: the station archive started a month before the test, so there is no year of history to fine-tune on.
    Wind and national electricity are where fine-tuning does not pay: their future follows weather the history cannot reveal, or is a smooth aggregate the general model already handles.
    <span class="src">${fam.source} (scripts/family_compare.py)</span>`;
}

// ---------------------------------------------------------------- 02 GIFT-Eval by horizon
{
  const gt = res.gift_terms, rows = [...gt.rows].sort((a, b) => a.all - b.all);
  const ch = rows.find((r) => r.model === "ours-chained")!, op = rows.find((r) => r.model === "ours-onepass")!, ro = rows.find((r) => r.model === "ours-routed")!;
  $("terms-lede").innerHTML = `${gt.n_configs.all} public configurations, scored with the leaderboard rule: CRPS divided by seasonal naive's, geometric mean.
    Our best setup scores <b>${ro.all.toFixed(3)}</b>; Toto-2.0-4m ${rows.find((r) => r.model === "Toto-2.0-4m")!.all.toFixed(3)}, Timestral-5M ${rows.find((r) => r.model === "Timestral-5M")!.all.toFixed(3)},
    t0-gamma ${rows.find((r) => r.model === "t0-gamma")!.all.toFixed(3)}. Long horizons were our weak point: chaining 64-step forecasts costs a lot, so we trained a second student
    that forecasts 1,024 steps in one pass. It is ${Math.round((1 - op.medium / ch.medium) * 100)}% better on medium-term and ${Math.round((1 - op.long / ch.long) * 100)}% better on long-term configurations, and ${Math.round((op.short / ch.short - 1) * 100)}% worse on short-term ones, so the two students are routed by horizon.`;
  const TERMS = ["short", "medium", "long"] as const;
  const W = 960, rh = 26, m = { l: 330, r: 12, t: 34, b: 30 }, gap = 22, H = m.t + m.b + rh * rows.length;
  const pw = (W - m.l - m.r - gap * 2) / 3;
  const x = scaleLinear().domain([0.4, 0.72]).range([0, pw]);
  const svg = select("#terms").attr("viewBox", `0 0 ${W} ${H}`).attr("width", "100%");
  const colour = (r: TermRow) => r.ours ? cssVar("--student") : r.model === "Timestral-5M" ? cssVar("--teacher") : cssVar("--comparator");
  rows.forEach((r, i) => {
    const cy = m.t + rh * i + rh / 2;
    if (r.ours) svg.append("rect").attr("x", 0).attr("y", cy - rh / 2).attr("width", W).attr("height", rh).attr("fill", cssVar("--wash"));
    svg.append("text").attr("x", m.l - 14).attr("y", cy + 4).attr("text-anchor", "end").attr("class", r.ours ? "lbl-strong" : "lbl").style("font-size", "13px")
      .text(r.label + (r.n_params ? ` · ${fmtParams(r.n_params)}` : ""));
  });
  TERMS.forEach((t, k) => {
    const g = svg.append("g").attr("transform", `translate(${m.l + k * (pw + gap)},0)`);
    g.append("text").attr("x", 0).attr("y", 14).attr("class", "lbl-strong").style("font-size", "13px").text(`${t[0].toUpperCase() + t.slice(1)}-term · ${gt.n_configs[t]} configs`);
    for (const v of [0.4, 0.5, 0.6, 0.7]) {
      g.append("line").attr("x1", x(v)).attr("x2", x(v)).attr("y1", m.t - 6).attr("y2", H - m.b).attr("stroke", cssVar("--grid"));
      g.append("text").attr("x", x(v)).attr("y", H - m.b + 16).attr("text-anchor", "middle").text(v.toFixed(1));
    }
    rows.forEach((r, i) => {
      const cy = m.t + rh * i + rh / 2, c = colour(r);
      g.append("line").attr("x1", x(0.4)).attr("x2", x(r[t])).attr("y1", cy).attr("y2", cy).attr("stroke", c).attr("stroke-width", 2).attr("opacity", 0.25);
      g.append("circle").attr("cx", x(r[t])).attr("cy", cy).attr("r", r.ours ? 6 : 4.5).attr("fill", c).attr("stroke", cssVar("--surface")).attr("stroke-width", 1.5)
        .on("mousemove", (e: MouseEvent) => showTip(e, `<b>${r.label}</b><br>${t}-term: ${r[t].toFixed(3)}<br>all ${gt.n_configs.all}: ${r.all.toFixed(3)}`)).on("mouseleave", hideTip);
    });
  });
  $("terms-cap").innerHTML = `Lower is better; 1 = seasonal naive. Rows sorted by the score on all ${gt.n_configs.all} configurations. Leaderboard models use their own submissions and context lengths (Toto 2.0 reads up to 4,096 steps; our students 512 and 2,048).
    <b>Caveat:</b> these are public datasets, and the teachers may have seen them in pretraining; we filter our training data against them. raws-labs/tinycast (146k parameters) is the other small model on the leaderboard.
    <span class="src">${gt.source.join(", ")} (scripts/gift_eval_terms.py)</span>`;
}

// ---------------------------------------------------------------- 04 findings tiles
{
  const f = (t: string) => find(t);
  const tsz = f("A smaller teacher").contrasts[0].ratio;
  const ft = f("Fine-tuned on a year").contrasts, wins = ft.filter((c) => verdict(c.ratio) === "win");
  const fg = f("Replaying old windows").contrasts, full = fg.find((c) => c.name === "Synthetic shapes, plain fine-tuning")!.ratio, rep = fg.find((c) => c.name === "Synthetic shapes, with replay")!.ratio;
  const gt = res.gift_terms.rows, ch = gt.find((r) => r.model === "ours-chained")!, op = gt.find((r) => r.model === "ours-onepass")!;
  const river = fam.datasets.find((d) => d.suite === "fresh_fr_river")!, rv = (m: string) => river.rows.find((r) => r.model === m)!.rel_wql;
  const k1m = f("Teacher forecasts are better labels").contrasts[0].ratio;
  const T: [string, string, string, string][] = [
    ["Distillation", pct(kdGt[0]), `error when the student copies the teacher's 13 quantiles instead of learning from the real future. Same network, same 3M windows, 3 seeds each (1M windows: ${pct(k1m[0])}). Interval ${ci(kdGt)}.`, "results/seeds_core_claim.json"],
    ["Teacher size", tsz[2] <= 1.0005 ? "as good" : pct(tsz[0]), `A student taught by Timestral-5M is at least as good as one taught by Timestral-28M, 5× larger: ratio ${ci(tsz)}, 3 seeds each. The small teacher labels several times faster.`, "results/seeds_teacher_size.json"],
    ["Fine-tuning", `${wins.length} of ${ft.length}`, `fresh datasets where the fine-tuned student beats its own teacher, zero-shot: ${wins.map((c) => `${c.name.split(" (")[0].toLowerCase()} ${pct(c.ratio[0])}`).join(", ")}. It loses on wind and electricity.`, "results/fresh_headline.json"],
    ["Forgetting", `${full[0].toFixed(1)}× → ${rep[0].toFixed(2)}×`, `error on other data after fine-tuning on pedestrian counts, without and with replay of distillation windows in half of each batch. Same score on pedestrians either way.`, "results/study/stage_g_fresh_ped/table.json"],
    ["Long horizons", pct(op.long / ch.long), `on GIFT-Eval long-term configurations from forecasting 1,024 steps in one pass instead of chaining 64-step forecasts (medium-term ${pct(op.medium / ch.medium)}, short-term ${pct(op.short / ch.short)}).`, "results/gift_by_term.json"],
    ["Rivers", rv("timestral-5m").toFixed(3), `Timestral-5M, the smallest Mistral model, is the best of all models on fresh French river flow (Timestral-209M ${rv("timestral-209m").toFixed(3)}, Toto-2.0-313m ${rv("toto-2.0-313m").toFixed(3)}, t0-gamma ${rv("t0-gamma").toFixed(3)}). Our untouched student: ${river.student.rel_wql.toFixed(3)}.`, "results/fresh_fr_river/summary.json"],
  ];
  $("tiles").innerHTML = T.map(([k, v, t, s]) => `<div class="tile"><p class="kicker">${k}</p><b>${v}</b><p>${t}</p><span class="src">${s}</span></div>`).join("");
}

// ---------------------------------------------------------------- the model
const model = await Student.load(`${mf.onnx}.fp32.onnx`);
const lat: number[] = [];
function timed(ms: number, total: number, passes: number, h: number): void {
  lat.push(ms); if (lat.length > 50) lat.shift();
  const med = [...lat].sort((a, b) => a - b)[Math.floor(lat.length / 2)];
  numbers(`${med.toFixed(1)} ms`);
  $("readout").innerHTML = `One pass (${mf.horizon} steps, 13 quantiles per step): <b>${med.toFixed(1)} ms</b>, median of the last ${lat.length} (WebAssembly, ${model.threads} thread${model.threads > 1 ? "s" : ""}). Reads the last ${CONTEXT} points.`
    + (passes > 1 ? ` This ${h}-step forecast: ${passes} passes, ${total.toFixed(0)} ms, feeding back the median; bands past step ${mf.horizon} come from ${PATHS} sampled paths once the pen rests.` : "");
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
    if (showTeacher && teacher && forecast.origin === tip)
      svg.append("path").attr("d", line<number>().x((_, i) => x(s + i)).y((d) => y(d))(teacher)).attr("fill", "none").attr("stroke", cssVar("--teacher")).attr("stroke-width", 2).attr("stroke-dasharray", "7 4");
    svg.append("path").attr("d", line<number>().x((_, i) => x(s + i)).y((d) => y(d))(forecast.q[L.indexOf(50)])).attr("fill", "none").attr("stroke", c).attr("stroke-width", 2.4);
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
  if (forecast && forecast.q[0].length > H) items.push(`<span class="muted">after ${H} steps: rolled out, quantiles across ${PATHS} sampled paths</span>`);
  if (tr || values.some((v, i) => i > origin && Number.isFinite(v))) items.push(`<span><i class="dash" style="border-color:var(--ink)"></i>what actually happened</span>`);
  if (showTeacher && teacher) items.push(`<span><i class="dash" style="border-color:var(--teacher)"></i>teacher (${mf.teacher.label}), median</span>`);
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
function setTeacher(t: number[] | null): void { teacher = t; teacherBtn.disabled = !t; teacherBtn.title = t ? "" : "Available for the preset shapes"; }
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

// ---------------------------------------------------------------- where it works / fails (live forecasts)
{
  const sorted = [...sh.shapes].sort((a, b) => a.student_rel_wql - b.student_rel_wql);
  const pick = [...sorted.slice(0, 2), ...sorted.slice(-2)];
  const box = $("multiples");
  for (const [k, s] of pick.entries()) {
    const cell = document.createElement("div");
    cell.innerHTML = `<h4>${s.label} · ${s.student_rel_wql.toFixed(2)}</h4><p>${k < 2 ? "Best" : "Worst"}: ${s.description.toLowerCase()}.</p><svg></svg>`;
    box.append(cell);
    const ctx = s.context.map((v) => (v === null ? NaN : v));
    const { q, ms } = await model.forecast(ctx);
    timed(ms, ms, 1, H);
    const SHOW = 192, w = 300, h = 150, all = [...ctx.slice(-SHOW).filter(Number.isFinite), ...s.future, ...q[L.indexOf(1)], ...q[L.indexOf(99)]];
    const xs = scaleLinear().domain([0, SHOW + H]).range([0, w]), ys = scaleLinear().domain([Math.min(...all), Math.max(...all)]).range([h - 4, 4]);
    const svg = select(cell.querySelector("svg")!).attr("viewBox", `0 0 ${w} ${h}`).attr("width", "100%");
    const fx = (i: number) => xs(SHOW + i);
    for (const [a, b, op] of BANDS) svg.append("path").attr("d", area<number>().x((_, i) => fx(i)).y0((d) => ys(d)).y1((_, i) => ys(q[L.indexOf(b)][i]))(q[L.indexOf(a)])).attr("fill", cssVar("--student")).attr("opacity", op);
    svg.append("path").attr("d", line<number>().defined(Number.isFinite).x((_, i) => xs(i)).y((d) => ys(d))(ctx.slice(-SHOW))).attr("fill", "none").attr("stroke", cssVar("--ink-2")).attr("stroke-width", 1.3);
    svg.append("path").attr("d", line<number>().x((_, i) => fx(i)).y((d) => ys(d))(s.future)).attr("fill", "none").attr("stroke", cssVar("--ink")).attr("stroke-width", 1.2).attr("stroke-dasharray", "3 2");
    svg.append("path").attr("d", line<number>().x((_, i) => fx(i)).y((d) => ys(d))(q[L.indexOf(50)])).attr("fill", "none").attr("stroke", cssVar("--student")).attr("stroke-width", 2);
  }
}
