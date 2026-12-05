import { scaleLinear } from "d3-scale";
import { select } from "d3-selection";
import { area, line } from "d3-shape";
import { cssVar, hideTip, loadJSON, showTip, type ExDataset, type Explore } from "../lib/data";
import { header } from "../lib/nav";

header();
const $ = (id: string) => document.getElementById(id)!;
const EX = await loadJSON<Explore>("explore.json");

// ---------------------------------------------------------------- models: grouped by company, one colour each, a dash per size
const GROUPS: [string, string, string[]][] = [
  ["ours", "Ours (0.87M)", ["fine_tuned", "student"]],
  ["mistral", "Mistral AI · Timestral", ["timestral-5m", "timestral-28m", "timestral-209m"]],
  ["datadog", "Datadog · Toto 2.0", ["toto-2.0-4m", "toto-2.0-22m", "toto-2.0-313m"]],
  ["tfc", "The Forecasting Company · t0", ["t0-gamma"]],
  ["aws", "AWS · Chronos", ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-2-small", "chronos-2"]],
  ["baseline", "Baselines", ["seasonal_naive", "ets"]],
];
const DASH = ["", "7 4", "2 3", "9 3 2 3"];
const style = (m: string) => {
  const g = GROUPS.find(([, , ms]) => ms.includes(m));
  if (!g) return { color: cssVar("--co-other"), dash: "" };
  const color = cssVar(g[0] === "ours" ? "--student" : `--co-${g[0]}`);
  return { color: g[0] === "baseline" ? cssVar("--co-other") : color, dash: DASH[g[2].indexOf(m)] };
};
const DEFAULT = ["fine_tuned", "student", "timestral-5m", "toto-2.0-4m", "t0-gamma"];
const on = new Set(DEFAULT);
const HIST: [number, string][] = [[48, "2 days"], [120, "5 days"], [EX.ctx, `${Math.round(EX.ctx / 24)} days`]];
let hist = 120;

const params = new URLSearchParams(location.search);
let ds: ExDataset = EX.datasets.find((d) => d.suite === params.get("suite")) ?? EX.datasets[0];
let w = 0;
let focus = "";
const has = (m: string) => ds.models.some((x) => x.model === m);
const model = (m: string) => ds.models.find((x) => x.model === m)!;
const resetFocus = () => (focus = has("fine_tuned") ? "fine_tuned" : "student");
resetFocus();

$("lede").innerHTML = `Every model's own forecast on data published after its release, next to what really happened. For each fresh dataset,
  ${EX.datasets[0].windows.length} windows drawn at random (one per series, seed 0), not chosen by how any model did. Each line is a median forecast;
  the band is the 80% interval (quantiles 0.1 to 0.9) of the model you select on the right. A single window is noisy: the leaderboards average thousands.`;

// ---------------------------------------------------------------- controls
const SHORT: Record<string, string> = { fresh_paris_traffic: "Traffic", fresh_wiki: "Wikipedia", fresh_fr_power: "Electricity", fresh_fr_solar: "Solar", fresh_fr_wind: "Wind", fresh_paris_bike: "Bikes", fresh_mel_ped: "Pedestrians", fresh_fr_river: "Rivers" };
function dsTabs(): void {
  $("ds").innerHTML = EX.datasets.map((d) => `<button type="button" data-k="${d.suite}" aria-pressed="${d === ds}">${SHORT[d.suite] ?? d.label}</button>`).join("");
  $("ds").querySelectorAll<HTMLButtonElement>("button").forEach((b) => (b.onclick = () => {
    ds = EX.datasets.find((d) => d.suite === b.dataset.k)!;
    w = 0;
    if (!has(focus)) resetFocus();
    history.replaceState(null, "", `?suite=${ds.suite}`);
    dsTabs();
    draw();
  }));
  $("ds-note").textContent = `${ds.label}.${ds.suite === "fresh_fr_river" ? " No history before the test period, so no fine-tuned student here." : ""}`;
}
function histSeg(): void {
  $("hist").innerHTML = HIST.map(([n, l]) => `<button type="button" data-n="${n}" aria-pressed="${n === hist}">${l}</button>`).join("");
  $("hist").querySelectorAll<HTMLButtonElement>("button").forEach((b) => (b.onclick = () => { hist = +b.dataset.n!; histSeg(); draw(); }));
}
$("prev").onclick = () => { w = (w + ds.windows.length - 1) % ds.windows.length; draw(); };
$("next").onclick = () => { w = (w + 1) % ds.windows.length; draw(); };
document.addEventListener("keydown", (e) => {
  if ((e.target as HTMLElement).closest("input, select, textarea")) return;
  if (e.key === "ArrowLeft") $("prev").click();
  if (e.key === "ArrowRight") $("next").click();
});

const fmtDate = (d: Date, withHour = false) => d.toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", timeZone: "UTC" }) + (withHour ? ` ${String(d.getUTCHours()).padStart(2, "0")}:00 UTC` : "");

function modelList(): void {
  const rows = GROUPS.map(([, title, ms]) => {
    const present = ms.filter(has);
    if (!present.length) return "";
    return `<div class="co">${title}</div>` + present.map((m) => {
      const x = model(m), s = x.score[w], st = style(m);
      const sw = `<svg width="22" height="10" aria-hidden="true"><line x1="1" x2="21" y1="5" y2="5" stroke="${st.color}" stroke-width="2.5" stroke-dasharray="${st.dash}"/></svg>`;
      const sc = s == null ? `<span class="s na">–</span>` : `<span class="s ${m === "seasonal_naive" ? "" : s < 1 ? "good" : "bad"}">${s.toFixed(2)}</span>`;
      return `<label class="${m === focus ? "focus" : ""}" data-m="${m}" title="Click the name to show its 80% band"><input type="checkbox" data-m="${m}" ${on.has(m) ? "checked" : ""} aria-label="Show ${x.label}">${sw}<span class="n">${x.label.replace(", fine-tuned (seed 0)", ", fine-tuned")}</span>${sc}</label>`;
    }).join("");
  }).join("");
  $("models").innerHTML = `<div class="small muted" style="margin-bottom:8px">Score on this window, relative to seasonal naive: below 1 is better.</div>${rows}`;
  $("models").querySelectorAll<HTMLInputElement>("input").forEach((i) => (i.onchange = () => {
    if (i.checked) on.add(i.dataset.m!); else on.delete(i.dataset.m!);
    draw();
  }));
  $("models").querySelectorAll<HTMLLabelElement>("label").forEach((l) => l.querySelector("span.n")!.addEventListener("click", (e) => {
    e.preventDefault();
    focus = l.dataset.m!;
    on.add(focus);
    draw();
  }));
}

// ---------------------------------------------------------------- chart
function draw(): void {
  const win = ds.windows[w], H = win.future.length, ctx = win.context.slice(-hist);
  const start = new Date(win.start + ":00Z"), t0 = start.getTime() - ctx.length * 3600e3;
  const time = (i: number) => new Date(t0 + i * 3600e3); // i: index from the first shown history step
  $("where").innerHTML = `Window ${w + 1} of ${ds.windows.length} · <b>${win.series.replace(/^[a-z]+:/, "")}</b> · forecast from ${fmtDate(start, true)}`;
  const shown = ds.models.filter((x) => on.has(x.model));
  const fx = has(focus) && on.has(focus) ? model(focus) : null;
  const vals: number[] = [];
  for (const v of [...ctx, ...win.future]) if (v != null) vals.push(v);
  for (const x of shown) for (const v of x.q[w][1]) vals.push(v);
  if (fx) for (const v of [...fx.q[w][0], ...fx.q[w][2]]) vals.push(v);
  const W = 720, Hh = 400, m = { l: 52, r: 12, t: 14, b: 34 };
  const x = scaleLinear().domain([0, ctx.length + H - 1]).range([m.l, W - m.r]);
  const y = scaleLinear().domain([Math.min(...vals), Math.max(...vals)]).nice().range([Hh - m.b, m.t]);
  const svg = select("#ex").attr("viewBox", `0 0 ${W} ${Hh}`).attr("width", "100%");
  svg.selectAll("*").remove();
  svg.append("rect").attr("x", x(ctx.length - 0.5)).attr("y", m.t).attr("width", W - m.r - x(ctx.length - 0.5)).attr("height", Hh - m.b - m.t).attr("fill", cssVar("--wash"));
  for (const t of y.ticks(6)) {
    svg.append("line").attr("x1", m.l).attr("x2", W - m.r).attr("y1", y(t)).attr("y2", y(t)).attr("stroke", cssVar("--grid"));
    svg.append("text").attr("x", m.l - 8).attr("y", y(t) + 4).attr("text-anchor", "end").text(Math.abs(t) >= 1e4 ? `${(t / 1e3).toFixed(0)}k` : t.toLocaleString("en"));
  }
  const n = ctx.length + H, every = n > 240 ? 48 : 24;
  for (let i = 0; i < n; i++) {
    const d = time(i);
    if (d.getUTCHours() !== 0 || (every === 48 && d.getUTCDate() % 2) || x(i) < m.l + 30) continue;
    svg.append("line").attr("x1", x(i)).attr("x2", x(i)).attr("y1", m.t).attr("y2", Hh - m.b).attr("stroke", cssVar("--grid"));
    svg.append("text").attr("x", x(i)).attr("y", Hh - m.b + 16).attr("text-anchor", "middle").text(fmtDate(d));
  }
  svg.append("text").attr("x", x(ctx.length) + 6).attr("y", m.t + 14).attr("class", "lbl").style("font-size", "12px").text("forecast →");
  const ln = line<number | null>().defined((v) => v != null).x((_, i) => x(i)).y((v) => y(v!));
  const fl = line<number>().x((_, i) => x(ctx.length + i)).y((v) => y(v));
  if (fx) {
    const st = style(fx.model);
    svg.append("path").attr("d", area<number>().x((_, i) => x(ctx.length + i)).y0((_, i) => y(fx.q[w][0][i])).y1((_, i) => y(fx.q[w][2][i]))(fx.q[w][1]) ?? "").attr("fill", st.color).attr("opacity", 0.16);
  }
  svg.append("path").attr("d", ln(ctx) ?? "").attr("fill", "none").attr("stroke", cssVar("--ink")).attr("stroke-width", 1.6);
  // the true future, drawn under the forecasts in a muted ink so the medians stay readable
  svg.append("path").attr("d", line<number | null>().defined((v) => v != null).x((_, i) => x(ctx.length + i)).y((v) => y(v!))(win.future) ?? "")
    .attr("fill", "none").attr("stroke", cssVar("--ink")).attr("stroke-width", 2.6).attr("opacity", 0.5);
  for (const xm of [...shown].sort((a, b) => (a.model === focus ? 1 : 0) - (b.model === focus ? 1 : 0))) {
    const st = style(xm.model), f = xm.model === focus;
    svg.append("path").attr("d", fl(xm.q[w][1]) ?? "").attr("fill", "none").attr("stroke", st.color).attr("stroke-width", f ? 2.6 : 1.7).attr("stroke-dasharray", st.dash).attr("opacity", f || !fx ? 1 : 0.85);
  }
  // hover readout over the forecast
  const cross = svg.append("line").attr("y1", m.t).attr("y2", Hh - m.b).attr("stroke", cssVar("--axis")).attr("display", "none");
  svg.append("rect").attr("x", x(ctx.length - 0.5)).attr("y", m.t).attr("width", W - m.r - x(ctx.length - 0.5)).attr("height", Hh - m.b - m.t).attr("fill", "transparent")
    .on("mousemove", (e: MouseEvent) => {
      const box = (svg.node() as SVGSVGElement).getBoundingClientRect();
      const i = Math.max(0, Math.min(H - 1, Math.round(x.invert(((e.clientX - box.left) / box.width) * W)) - ctx.length));
      cross.attr("x1", x(ctx.length + i)).attr("x2", x(ctx.length + i)).attr("display", null);
      const fmt = (v: number | null) => (v == null ? "–" : v.toLocaleString("en", { maximumSignificantDigits: 4 }));
      showTip(e, `<b>${fmtDate(time(ctx.length + i), true)}</b> · step ${i + 1} of ${H}<br>actual <b>${fmt(win.future[i])}</b>`
        + [...shown].sort((a, b) => a.q[w][1][i] - b.q[w][1][i]).reverse().map((xm) => `<br><span style="color:${style(xm.model).color}">●</span> ${xm.label.replace(" (seed 0)", "")}: ${fmt(xm.q[w][1][i])}`).join(""));
    })
    .on("mouseleave", () => { cross.attr("display", "none"); hideTip(); });

  $("ex-legend").innerHTML = [
    `<span><i style="border-color:${cssVar("--ink")}"></i>history</span>`,
    `<span><i style="border-color:${cssVar("--ink")};opacity:.5;border-top-width:3px"></i>what happened</span>`,
    fx ? `<span><i class="band" style="background:${style(fx.model).color};opacity:.25"></i>80% interval: ${fx.label.replace(" (seed 0)", "")}</span>` : "",
  ].join("");
  const ranked = ds.models.filter((xm) => xm.score[w] != null && xm.model !== "seasonal_naive").sort((a, b) => a.score[w]! - b.score[w]!);
  const pos = (mm: string) => ranked.findIndex((xm) => xm.model === mm) + 1;
  const best = ranked[0];
  $("cap").innerHTML = `On this window: best <b>${best.label.replace(" (seed 0)", "")}</b> (${best.score[w]!.toFixed(2)}); our student ranks ${pos("student")} of ${ranked.length}`
    + (has("fine_tuned") ? `, fine-tuned ${pos("fine_tuned")} of ${ranked.length}` : "")
    + `. The fine-tuned line is one of its 3 training seeds (seed 0); the leaderboards average the 3. Use ← → to move between windows.`;
  $("src").textContent = `Forecasts as saved by the benchmark runs: ${ds.source.join(", ")}`;
  modelList();
}

dsTabs();
histSeg();
draw();
