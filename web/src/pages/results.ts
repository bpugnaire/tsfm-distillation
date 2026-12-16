import { scaleLinear, scaleLog } from "d3-scale";
import { select, type Selection } from "d3-selection";
import { line, symbol, symbolCircle, symbolDiamond } from "d3-shape";
import { cssVar, fmtParams, hideTip, loadJSON, ratioWords, showTip, type Finding, type HistSuite, type Ratio, type Results } from "../lib/data";
import { header } from "../lib/nav";

header();
const $ = (id: string) => document.getElementById(id)!;
const res = await loadJSON<Results>("results.json");
const S = res.suites;
const F = res.family;
const A = F.average;
const fresh = (suite: string) => F.datasets.find((d) => d.suite === suite)!;

// ---------------------------------------------------------------- companies: one colour each, on every chart of this page
type Co = "ours" | "mistral" | "datadog" | "tfc" | "aws" | "other" | "baseline";
const CO_NAME: Record<Co, string> = { ours: "Ours", mistral: "Mistral AI (Timestral)", datadog: "Datadog (Toto 2.0)", tfc: "The Forecasting Company (t0)", aws: "AWS (Chronos)", other: "Other models", baseline: "Baselines" };
function company(label: string): Co {
  const l = label.toLowerCase();
  if (l.startsWith("timestral")) return "mistral";
  if (l.startsWith("toto")) return "datadog";
  if (l.startsWith("t0")) return "tfc";
  if (l.startsWith("chronos")) return "aws";
  if (l.startsWith("seasonal") || l === "ets" || l.startsWith("same student")) return "baseline";
  return "other";
}
const coColor = (c: Co) => cssVar(c === "ours" ? "--student" : `--co-${c}`);

// ---------------------------------------------------------------- intro
const pct = (r: number) => `${Math.round(Math.abs(1 - r) * 100)}%`;
$("lede").innerHTML = `Every comparison, with 95% intervals. Lower scores are better.`;
$("howto").innerHTML = `<b>Score</b>: forecast error relative to seasonal naive (0.70 = 30% less error). <b>Intervals</b>: 95%, bootstrap over series. A comparison counts only if its interval excludes 1.`;

// ---------------------------------------------------------------- leaderboards: shared tabs, scatter + table
interface BRow { label: string; co: Co; v: number; ci: [number, number] | null; n: number; ours?: "zs" | "ft"; hollow?: boolean; note?: string }
const FRESH_SUITES = ["fresh_paris_traffic", "fresh_wiki", "fresh_fr_power", "fresh_fr_solar", "fresh_fr_wind", "fresh_paris_bike", "fresh_mel_ped", "fresh_fr_river"];
const SHORT: Record<string, string> = { fresh_paris_traffic: "Traffic", fresh_wiki: "Wikipedia", fresh_fr_power: "Electricity", fresh_fr_solar: "Solar", fresh_fr_wind: "Wind", fresh_paris_bike: "Bikes", fresh_mel_ped: "Pedestrians", fresh_fr_river: "Rivers" };
const NOTE: Record<string, string> = {
  fresh_paris_traffic: "Paris road traffic, 120 sensors (Ville de Paris).",
  fresh_wiki: "Wikipedia hourly page views, 30 languages (Wikimedia).",
  fresh_fr_power: "French electricity demand (RTE éCO2mix).",
  fresh_fr_solar: "French regional solar production (RTE éCO2mix).",
  fresh_fr_wind: "French regional wind production (RTE éCO2mix).",
  fresh_paris_bike: "Paris bike counters (Ville de Paris).",
  fresh_mel_ped: "Melbourne pedestrian counts.",
  fresh_fr_river: "French river flow (Hub'Eau); no history, so zero-shot only.",
};
const g = res.gift, gt = res.gift_terms, SZ = res.size_score;
const TABS: [string, string][] = [["fresh_all", "All fresh"], ...FRESH_SUITES.map((s) => [s, SHORT[s]] as [string, string]), ["shapes", "Synthetic shapes"], ["multidomain_test", "Public data"], ["gift", "GIFT-Eval"]];

function rowsFor(tab: string): BRow[] {
  if (tab === "fresh_all" || FRESH_SUITES.includes(tab)) {
    const d = tab === "fresh_all" ? null : fresh(tab);
    const zoo = d ? d.rows : A.rows, st = d ? d.student : A.student;
    const rows: BRow[] = zoo.map((r) => ({ label: r.label, co: company(r.label), v: r.rel_wql, ci: r.ci, n: r.n_params }));
    rows.push({ label: "Our student", co: "ours", v: st.rel_wql, ci: st.ci, n: st.n_params, ours: "zs" });
    const ft = d ? d.fine_tuned : A.fine_tuned;
    if (ft) rows.push({ label: "Our student, fine-tuned", co: "ours", v: ft.rel_wql, ci: ft.ci, n: st.n_params, ours: "ft", note: d ? "1 year of history, 3 seeds" : "rivers: zero-shot" });
    return rows.sort((a, b) => a.v - b.v);
  }
  if (tab === "gift") {
    const seen = new Set<string>();
    const rows: BRow[] = [];
    for (const r of gt.rows) {
      if (r.ours && r.model !== "ours-chained") continue; // the long-horizon variants are on the home page
      const label = r.ours ? "Our student" : r.label;
      rows.push({ label, co: r.ours ? "ours" : company(label), v: r.short, ci: null, n: r.n_params ?? 0, ours: r.ours ? "zs" : undefined });
      seen.add(label.toLowerCase().replace("raws-labs/", "raws-labs "));
    }
    for (const z of SZ.zoo) {
      const sc = z.scores.gift;
      if (!sc) continue;
      if (!seen.has(z.label.toLowerCase())) rows.push({ label: z.label, co: company(z.label), v: sc.score, ci: null, n: z.n_params });
      const s5 = z.scores.gift_512;
      if (s5) rows.push({ label: `${z.label}, 512 history`, co: company(z.label), v: s5.score, ci: null, n: z.n_params, hollow: true, note: "our re-run, same history as ours" });
    }
    return rows.sort((a, b) => a.v - b.v);
  }
  return S[tab].rows.map((r) => ({ label: r.label, co: r.model === "student" ? "ours" : company(r.label), v: r.rel_wql, ci: r.ci, n: r.n_params, ours: r.model === "student" ? "zs" : undefined } as BRow));
}
const STAR = "Chronos-3 was released on 2026-12-04, after these fresh targets: it may have seen them. Shown for reference, not part of the comparison.";
function noteFor(tab: string): string {
  if (tab === "fresh_all") return `Each fresh dataset weighs the same. ${F.datasets.reduce((s, d) => s + d.n_windows, 0).toLocaleString("en")} windows, ${F.datasets.reduce((s, d) => s + d.n_series, 0)} series. * ${STAR}`;
  if (FRESH_SUITES.includes(tab)) { const d = fresh(tab); return `${NOTE[tab]} From ${d.target_start} · ${d.n_windows.toLocaleString("en")} windows, ${d.n_series} series. * ${STAR}`; }
  if (tab === "shapes") return `20 synthetic shapes × 10 draws.`;
  if (tab === "multidomain_test") return `Held-out windows of public datasets; the models may have seen them.`;
  return `${gt.n_configs.short} short-term configurations, leaderboard rule; other models' own submissions. The models may have seen this data.`;
}
function sourceFor(tab: string): string[] {
  if (tab === "fresh_all") return [F.source];
  if (FRESH_SUITES.includes(tab)) return fresh(tab).source;
  if (tab === "gift") return [...gt.source, "results/size_vs_score.json"];
  return S[tab].source;
}

const qs = new URLSearchParams(location.search).get("tab");
let tab = TABS.some(([k]) => k === qs) ? qs! : "fresh_all";
function tabs(): void {
  $("tabs").innerHTML = TABS.map(([k, l], i) => `${i === 0 ? '<span class="tab-group">Fresh</span>' : i === FRESH_SUITES.length + 1 ? '<span class="tab-group">Public</span>' : ""}<button type="button" data-k="${k}" aria-pressed="${k === tab}">${l}</button>`).join("");
  $("tabs").querySelectorAll<HTMLButtonElement>("button").forEach((b) => (b.onclick = () => { tab = b.dataset.k!; history.replaceState(null, "", `?tab=${tab}#boards`); tabs(); board(); }));
}

const sym = (ft: boolean, size: number) => symbol().type(ft ? symbolDiamond : symbolCircle).size(size)() ?? "";

/** What the x axis of a scatter shows (log scale). */
interface XAxis { domain: [number, number]; ticks: number[]; fmt: (v: number) => string; label: string; get: (r: BRow) => number; tip: (r: BRow) => string }
const PARAMS_X: XAxis = { domain: [1e5, 5e8], ticks: [1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8, 3e8], fmt: fmtParams, label: "parameters (log scale) →", get: (r) => r.n, tip: (r) => `${fmtParams(r.n)} parameters` };

/** Size (or another cost, x, log) against score (y, lower error higher up). Labels right of the points, nudged apart. Returns the rows not drawn. */
function scatter(svg: Selection<SVGSVGElement, unknown, HTMLElement, unknown>, rows: BRow[], yLabel: string, tipExtra: (r: BRow) => string = () => "", cap = 1.0, xa: XAxis = PARAMS_X): BRow[] {
  const W = 960, H = 460, m = { l: 56, r: 200, t: 18, b: 44 };
  const ok = (r: BRow) => xa.get(r) > 0 && r.v <= cap;
  const pts = rows.filter(ok), off = rows.filter((r) => !ok(r));
  const x = scaleLog().domain(xa.domain).range([m.l, W - m.r]);
  const lo = Math.min(...pts.map((p) => p.ci?.[0] ?? p.v)), hi = Math.max(...pts.map((p) => p.ci?.[1] ?? p.v)), pad = (hi - lo) * 0.06;
  const y = scaleLinear().domain([hi + pad, lo - pad]).range([H - m.b, m.t]);
  svg.attr("viewBox", `0 0 ${W} ${H}`).attr("width", "100%");
  svg.selectAll("*").remove();
  for (const t of y.ticks(6)) {
    svg.append("line").attr("x1", m.l).attr("x2", W - m.r).attr("y1", y(t)).attr("y2", y(t)).attr("stroke", cssVar("--grid"));
    svg.append("text").attr("x", m.l - 8).attr("y", y(t) + 4).attr("text-anchor", "end").text(t.toFixed(2));
  }
  for (const t of xa.ticks) {
    svg.append("line").attr("x1", x(t)).attr("x2", x(t)).attr("y1", m.t).attr("y2", H - m.b).attr("stroke", cssVar("--grid"));
    svg.append("text").attr("x", x(t)).attr("y", H - m.b + 16).attr("text-anchor", "middle").text(xa.fmt(t));
  }
  svg.append("text").attr("x", (m.l + W - m.r) / 2).attr("y", H - 6).attr("text-anchor", "middle").attr("class", "lbl").text(xa.label);
  svg.append("text").attr("x", m.l + 6).attr("y", m.t + 12).attr("class", "lbl").text(`↑ better · ${yLabel}`);
  // frontier: the best score available at each size (cost) or smaller
  const front: BRow[] = [];
  for (const p of [...pts].filter((p) => !p.hollow).sort((a, b) => xa.get(a) - xa.get(b) || a.v - b.v)) if (!front.length || p.v < front[front.length - 1].v) front.push(p);
  const step: [number, number][] = [];
  front.forEach((p, i) => { step.push([x(xa.get(p)), y(p.v)]); if (i < front.length - 1) step.push([x(xa.get(front[i + 1])), y(p.v)]); });
  if (front.length) step.push([W - m.r, y(front[front.length - 1].v)]);
  svg.append("path").attr("d", line()(step) ?? "").attr("fill", "none").attr("stroke", cssVar("--ink-2")).attr("stroke-width", 1.2).attr("stroke-dasharray", "5 4").attr("opacity", 0.5);
  // label positions: right of the point, pushed apart vertically when two collide (ours placed first)
  const placed: { x0: number; x1: number; y: number }[] = pts.map((p) => ({ x0: x(xa.get(p)) - 6, x1: x(xa.get(p)) + 6, y: y(p.v) + 4 })); // points are obstacles too
  const lab = new Map<BRow, number>();
  for (const p of [...pts].sort((a, b) => (a.ours ? 0 : 1) - (b.ours ? 0 : 1) || y(a.v) - y(b.v))) {
    let ly = y(p.v) + 4;
    const x0 = x(xa.get(p)) + 10, x1 = x0 + p.label.length * 6.6;
    for (let k = 0; k < 30; k++) {
      const hit = placed.find((q) => q.x0 < x1 && x0 < q.x1 && Math.abs(q.y - ly) < 13);
      if (!hit) break;
      ly = hit.y + (ly >= hit.y ? 13 : -13);
    }
    placed.push({ x0, x1, y: ly });
    lab.set(p, ly);
  }
  for (const p of [...pts].sort((a, b) => (a.ours ? 1 : 0) - (b.ours ? 1 : 0))) {
    const c = coColor(p.co), cx = x(xa.get(p)), cy = y(p.v);
    const gg = svg.append("g");
    if (p.ci) gg.append("line").attr("x1", cx).attr("x2", cx).attr("y1", y(p.ci[0])).attr("y2", y(p.ci[1])).attr("stroke", c).attr("stroke-width", 2.5).attr("stroke-linecap", "round").attr("opacity", 0.35);
    gg.append("path").attr("transform", `translate(${cx},${cy})`).attr("d", sym(p.ours === "ft", p.ours ? 150 : 80))
      .attr("fill", p.hollow ? cssVar("--surface") : c).attr("stroke", p.hollow ? c : cssVar("--surface")).attr("stroke-width", p.hollow ? 2 : 1.5);
    const ly = lab.get(p)!;
    if (Math.abs(ly - 4 - cy) > 3) gg.append("line").attr("x1", cx + 5).attr("x2", cx + 9).attr("y1", cy).attr("y2", ly - 4).attr("stroke", cssVar("--axis"));
    gg.append("text").attr("x", cx + 10).attr("y", ly).attr("class", p.ours ? "lbl-strong halo" : "lbl halo").style("font-size", "12px").text(p.label);
    gg.append("rect").attr("x", cx - 9).attr("y", cy - 9).attr("width", 18).attr("height", 18).attr("fill", "transparent")
      .on("mousemove", (e: MouseEvent) => showTip(e, `<b>${p.label}</b>${p.note ? ` · ${p.note}` : ""}<br>${xa.tip(p)} · score <b>${p.v.toFixed(3)}</b>${p.ci ? ` [${p.ci[0].toFixed(3)}, ${p.ci[1].toFixed(3)}]` : ""}${tipExtra(p)}`))
      .on("mouseleave", hideTip);
  }
  return off;
}
function legend(el: HTMLElement, rows: BRow[], frontier = "best score at that size or smaller"): void {
  const cos = new Set(rows.filter((r) => r.n > 0).map((r) => r.co));
  const items = (["ours", "mistral", "datadog", "tfc", "aws", "other"] as Co[]).filter((c) => cos.has(c))
    .map((c) => `<span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="${coColor(c)}"/></svg> ${CO_NAME[c]}</span>`);
  if (rows.some((r) => r.ours === "ft")) items.splice(1, 0, `<span><svg width="14" height="14"><path transform="translate(7,7)" d="${sym(true, 80)}" fill="${coColor("ours")}"/></svg> ours, fine-tuned</span>`);
  if (rows.some((r) => r.hollow)) items.push(`<span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="none" stroke="${cssVar("--ink-2")}" stroke-width="2"/></svg> our re-run with 512 steps of history</span>`);
  items.push(`<span><i class="dash" style="border-color:${cssVar("--ink-2")}"></i> ${frontier}</span>`);
  el.innerHTML = items.join("");
}

function board(): void {
  $("suite-note").textContent = noteFor(tab);
  const rows = rowsFor(tab);
  const off = scatter(select<SVGSVGElement, unknown>("#sz"), rows, tab === "gift" ? "CRPS relative to seasonal naive" : "score relative to seasonal naive", undefined, tab === "gift" ? 0.8 : 1.0);
  legend($("sz-legend"), rows);
  const hidden = off.filter((r) => r.label !== "Seasonal naive");
  $("sz-cap").innerHTML = `${tab === "gift" ? "" : "Vertical bars: 95% intervals. "}Hover a point for its numbers.${hidden.length ? ` Not drawn: ${hidden.map((r) => `${r.label} (${r.v.toFixed(2)}${r.n ? "" : ", statistical baseline"})`).join(", ")}.` : ""}`;
  const head = `<th>model</th><th>by</th><th class="num">params</th><th class="num">score</th>${tab === "gift" ? "" : `<th class="num">95% interval</th>`}`;
  const body = rows.map((r) => `<tr class="${r.ours ? "ours" : ""}"><td><span class="swatch" style="background:${coColor(r.co)}"></span>${r.label}${r.note ? ` <span class="muted small">· ${r.note}</span>` : ""}</td>
    <td class="muted">${r.co === "ours" ? "us" : r.co === "baseline" || r.co === "other" ? "" : CO_NAME[r.co].replace(/ \(.*/, "")}</td><td class="num">${fmtParams(r.n)}</td><td class="num">${r.v.toFixed(3)}</td>
    ${tab === "gift" ? "" : `<td class="num">${r.ci ? `${r.ci[0].toFixed(3)} – ${r.ci[1].toFixed(3)}` : "–"}</td>`}</tr>`).join("");
  $("table").innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
  $("board-src").textContent = `Source: ${sourceFor(tab).join(", ")}`;
}
tabs();
board();

// ---------------------------------------------------------------- findings: history length, the same windows, history cut to L steps
{
  const Hs = Object.entries(res.history).filter((e): e is [string, HistSuite] => typeof e[1] !== "string");
  const HM: [string, string][] = [["student-site-onnx-fp32", "Our student"], ["timestral-5m", "Timestral-5M"], ["toto-2.0-4m", "Toto-2.0-4m"], ["t0-gamma", "t0-gamma"], ["chronos-2", "Chronos-2"]];
  let hm = HM[0][0];
  const short = (s: string) => SHORT[s] ?? s;
  const lc = (s: string) => (s === "Wikipedia" ? s : s.toLowerCase());
  const st = Hs.map(([s, h]) => [s, h.models[HM[0][0]].full_over["64"]] as [string, Ratio]).sort((a, b) => a[1][0] - b[1][0]);
  $("hist-lede").innerHTML = `The same windows with only 64 or 192 steps of history instead of 512. The long history cuts our student's error by
    ${st.slice(0, 2).map(([s, r]) => `${pct(r[0])} on ${lc(short(s))}`).join(" and ")}, but only ${st.slice(-2).map(([s, r]) => `${pct(r[0])} on ${lc(short(s))}`).join(" and ")}.`;
  function seg(): void {
    $("hist-model").innerHTML = HM.map(([k, l]) => `<button type="button" data-k="${k}" aria-pressed="${k === hm}">${l}</button>`).join("");
    $("hist-model").querySelectorAll<HTMLButtonElement>("button").forEach((b) => (b.onclick = () => { hm = b.dataset.k!; seg(); draw(); }));
  }
  function draw(): void {
    const W = 960, H = 420, m = { l: 150, r: 110, t: 20, b: 44 }, Ls = [64, 192, 512];
    const x = scaleLog().domain([64, 512]).range([m.l, W - m.r]);
    const rows = Hs.map(([s, h]) => ({ s, sc: h.models[hm].score, r: h.models[hm].full_over }));
    const rel = (r: (typeof rows)[number], L: number) => r.sc[String(L)][0] / r.sc["512"][0];
    const hi = Math.max(...rows.map((r) => rel(r, 64))), lo = Math.min(0.95, ...rows.flatMap((r) => Ls.map((L) => rel(r, L))));
    const y = scaleLog().domain([lo, hi * 1.05]).range([H - m.b, m.t]);
    const svg = select("#hist").attr("viewBox", `0 0 ${W} ${H}`).attr("width", "100%");
    svg.selectAll("*").remove();
    for (const t of [1, 1.25, 1.5, 2, 2.5, 3]) if (t >= lo && t <= hi * 1.05) {
      svg.append("line").attr("x1", m.l).attr("x2", W - m.r).attr("y1", y(t)).attr("y2", y(t)).attr("stroke", cssVar(t === 1 ? "--axis" : "--grid")).attr("stroke-dasharray", t === 1 ? "4 3" : null);
      svg.append("text").attr("x", W - m.r + 8).attr("y", y(t) + 4).text(t === 1 ? "same as 512" : `×${t}`);
    }
    for (const L of Ls) {
      svg.append("line").attr("x1", x(L)).attr("x2", x(L)).attr("y1", m.t).attr("y2", H - m.b).attr("stroke", cssVar("--grid"));
      svg.append("text").attr("x", x(L)).attr("y", H - m.b + 18).attr("text-anchor", "middle").text(`${L} steps (${L === 512 ? "21" : L === 192 ? "8" : "2.7"} days)`);
    }
    svg.append("text").attr("x", m.l).attr("y", H - 6).attr("class", "lbl").text("history given to the model →");
    const placed: number[] = [];
    for (const r of [...rows].sort((a, b) => rel(b, 64) - rel(a, 64))) {
      const c = r.s === "fresh_wiki" || r.s === "fresh_paris_traffic" ? cssVar("--student") : cssVar("--ink-2");
      const pts: [number, number][] = Ls.map((L) => [x(L), y(rel(r, L))]);
      const g = svg.append("g");
      g.append("path").attr("d", line()(pts) ?? "").attr("fill", "none").attr("stroke", c).attr("stroke-width", 2).attr("opacity", 0.85);
      for (const [px, py] of pts) g.append("circle").attr("cx", px).attr("cy", py).attr("r", 3.5).attr("fill", c);
      let ly = pts[0][1] + 4;
      while (placed.some((p) => Math.abs(p - ly) < 13)) ly += 13;
      placed.push(ly);
      g.append("text").attr("x", m.l - 10).attr("y", ly).attr("text-anchor", "end").attr("class", "lbl halo").style("font-size", "13px").text(short(r.s));
      g.append("path").attr("d", line()(pts) ?? "").attr("fill", "none").attr("stroke", "transparent").attr("stroke-width", 14)
        .on("mousemove", (e: MouseEvent) => showTip(e, `<b>${short(r.s)}</b> · ${HM.find(([k]) => k === hm)![1]}<br>` + Ls.map((L) => `${L} steps: score ${r.sc[String(L)][0].toFixed(3)}`).join("<br>")
          + `<br>512 vs 64: ${r.r["64"][0].toFixed(3)} [${r.r["64"][1].toFixed(3)}, ${r.r["64"][2].toFixed(3)}]<br>512 vs 192: ${r.r["192"][0].toFixed(3)} [${r.r["192"][1].toFixed(3)}, ${r.r["192"][2].toFixed(3)}]`))
        .on("mouseleave", hideTip);
    }
  }
  seg();
  draw();
  $("hist-cap").innerHTML = `Error relative to the same model with 512 steps (×2 = twice the error). Source: <code>results/history_ablation.json</code>.`;
}

// ---------------------------------------------------------------- against other small models (GIFT-Eval), as size against score
{
  const sm = g.small, ours = sm.rows.find((r) => r.ours_over_theirs === null)!;
  $("small-lede").innerHTML = `Models under 15M parameters, ${sm.n_configs} short-term configurations. Ours: <b>${ours.crps_rel.toFixed(3)}</b>, level with raws-labs/tinycast (6× smaller).`;
  const verdict = (q: Ratio | null) => {
    if (!q) return "";
    const tie = q[1] <= 1 && q[2] >= 1;
    return tie ? "tie" : q[0] < 1 ? `ours ${pct(q[0])} better` : `ours ${pct(q[0])} worse`;
  };
  const by = new Map<BRow, (typeof sm.rows)[number]>();
  const rows: BRow[] = sm.rows.map((r) => {
    const b: BRow = {
      label: r.ours_over_theirs === null ? "Our student" : `${r.label} · ${verdict(r.ours_over_theirs)}`,
      co: r.ours_over_theirs === null ? "ours" : company(r.label), v: r.crps_rel, ci: null, n: r.n_params,
      ours: r.ours_over_theirs === null ? "zs" : undefined, hollow: r.label.includes("512"), note: r.note,
    };
    by.set(b, r);
    return b;
  });
  scatter(select<SVGSVGElement, unknown>("#small"), rows, "CRPS relative to seasonal naive", (b) => {
    const r = by.get(b)!, q = r.ours_over_theirs;
    return q ? `<br>ours / theirs: ${q[0].toFixed(3)} [${q[1].toFixed(3)}, ${q[2].toFixed(3)}]<br>ours better on ${r.ours_better_on} of ${sm.n_configs} configs` : "";
  }, 0.8);
  const offSmall = rows.filter((r) => r.v > 0.8);
  $("small-cap").innerHTML = `Hollow: our re-runs with 512 steps of history. "Better / worse": paired over configurations; "tie" if the interval contains 1.${offSmall.length ? ` Off the scale: ${offSmall.map((r) => `${r.label} (${r.v.toFixed(2)})`).join(", ")}.` : ""} Source: <code>results/gift_eval/small_models.json</code>.`;
}

// ---------------------------------------------------------------- findings: the core claim as the data grows (3 seeds per arm and size)
{
  const C = res.data_curve, P = C.points;
  const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
  const wl = (n: number) => (n >= 1e6 ? `${n / 1e6}M` : `${n / 1e3}k`);
  const fp = P.filter((p) => p.fixed === "passes"), fc = P.find((p) => p.fixed === "compute");
  $("curve-lede").innerHTML = `Teacher labels stay ahead at every data size: ${P.map((p) => `${pct(p.ratio[0])} less error at ${wl(p.windows)}`).join(", ")}.`;
  const W = 960, H = 400, m = { l: 64, r: 170, t: 20, b: 48 };
  const x = scaleLog().domain([2.2e5, 1.35e7]).range([m.l, W - m.r]);
  const all = P.flatMap((p) => [...p.kd, ...p.gt]);
  const y = scaleLinear().domain([Math.min(...all) - 0.01, Math.max(...all) + 0.01]).range([H - m.b, m.t]).nice();
  const svg = select("#curve").attr("viewBox", `0 0 ${W} ${H}`).attr("width", "100%");
  for (const t of y.ticks(5)) {
    svg.append("line").attr("x1", m.l).attr("x2", W - m.r).attr("y1", y(t)).attr("y2", y(t)).attr("stroke", cssVar("--grid"));
    svg.append("text").attr("x", m.l - 8).attr("y", y(t) + 4).attr("text-anchor", "end").text(t.toFixed(2));
  }
  for (const p of P) svg.append("text").attr("x", x(p.windows)).attr("y", H - m.b + 18).attr("text-anchor", "middle").text(wl(p.windows) + (p.fixed === "compute" ? "*" : ""));
  svg.append("text").attr("x", m.l).attr("y", H - 6).attr("class", "lbl").text("training windows (log scale) →");
  svg.append("text").attr("x", m.l).attr("y", m.t - 6).attr("class", "lbl").text("GIFT-Eval score (lower is better)");
  const arms: ["kd" | "gt", string, string][] = [["kd", "Teacher labels", cssVar("--student")], ["gt", "Real future", cssVar("--baseline")]];
  for (const [k, name, c] of arms) {
    const pt = (p: (typeof P)[number]): [number, number] => [x(p.windows), y(mean(p[k]))];
    svg.append("path").attr("d", line()(fp.map(pt)) ?? "").attr("fill", "none").attr("stroke", c).attr("stroke-width", 2.5);
    if (fc) svg.append("path").attr("d", line()([pt(fp[fp.length - 1]), pt(fc)]) ?? "").attr("fill", "none").attr("stroke", c).attr("stroke-width", 2).attr("stroke-dasharray", "5 4");
    for (const p of P) {
      for (const v of p[k]) svg.append("circle").attr("cx", x(p.windows)).attr("cy", y(v)).attr("r", 3).attr("fill", c).attr("opacity", 0.35);
      svg.append("circle").attr("cx", x(p.windows)).attr("cy", y(mean(p[k]))).attr("r", 5.5).attr("fill", c).attr("stroke", cssVar("--surface")).attr("stroke-width", 2);
    }
    const last = P[P.length - 1];
    svg.append("text").attr("x", x(last.windows) + 12).attr("y", y(mean(last[k])) + 4).attr("class", "lbl halo").style("fill", c).style("font-weight", "600").text(name);
  }
  for (const p of P) {
    svg.append("rect").attr("x", x(p.windows) - 24).attr("width", 48).attr("y", m.t).attr("height", H - m.t - m.b).attr("fill", "transparent")
      .on("mousemove", (e: MouseEvent) => showTip(e, `<b>${wl(p.windows)} windows</b>${p.fixed === "compute" ? " (same compute as 3M)" : ""}<br>teacher labels: ${p.kd.map((v) => v.toFixed(3)).join(" / ")}<br>real future: ${p.gt.map((v) => v.toFixed(3)).join(" / ")}<br>ratio ${p.ratio[0].toFixed(3)} [${p.ratio[1].toFixed(3)}, ${p.ratio[2].toFixed(3)}]`))
      .on("mouseleave", hideTip);
  }
  $("curve-cap").innerHTML = `Dots: each of 3 seeds and their mean. *10M: same compute as 3M, so fewer passes. Source: <code>${C.source}</code>.`;
}

// ---------------------------------------------------------------- findings, with section toggles
const SECS: [string, string][] = [["how", "Training recipe"], ["labels", "What it learns from"], ["scale", "Data and teacher"], ["fresh", "Fine-tuning"], ["history", "History length"]];
const shown = new Set(SECS.map(([k]) => k));
function secToggle(): void {
  $("sec-toggle").innerHTML = SECS.map(([k, l]) => `<button type="button" data-k="${k}" aria-pressed="${shown.has(k)}">${l}</button>`).join("");
  $("sec-toggle").querySelectorAll<HTMLButtonElement>("button").forEach((b) => (b.onclick = () => {
    const k = b.dataset.k!;
    if (shown.has(k)) shown.delete(k); else shown.add(k);
    secToggle();
  }));
  document.querySelectorAll<HTMLElement>(".fsec").forEach((s) => (s.hidden = !shown.has(s.dataset.sec!)));
}
secToggle();

$("steps").innerHTML = [
  ["Inputs", "3M windows: half synthetic, half from ~40 public datasets."],
  ["Labels", "Timestral-5M's 13 quantiles; the real future is never used."],
  ["Loss", "Pinball loss against the teacher's quantiles."],
  ["Student", "4-layer patch transformer, 0.87M parameters, trained on a laptop."],
  ["Fine-tuning", "Optional: one year of history, half of each batch replayed."],
  ["Shipping", "ONNX with the scaler inside; int8 is 3× smaller."],
].map(([t, x]) => `<li><b>${t}</b><span>${x}</span></li>`).join("");

function needle(r: Ratio): string {
  const W = 260, H = 30, x = scaleLog().domain([0.4, 2.5]).range([8, W - 8]).clamp(true);
  const w = ratioWords(r), c = w.cls === "good" ? cssVar("--good") : w.cls === "bad" ? cssVar("--bad") : cssVar("--baseline");
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px" aria-hidden="true">`;
  s += `<line x1="${x(1)}" x2="${x(1)}" y1="2" y2="${H - 11}" stroke="${cssVar("--axis")}" stroke-dasharray="3 3"/>`;
  for (const t of [0.5, 1, 2]) s += `<text x="${x(t)}" y="${H - 1}" text-anchor="middle" style="font-size:10px">${t === 1 ? "same" : `×${t}`}</text>`;
  s += `<line x1="${x(r[1])}" x2="${x(r[2])}" y1="10" y2="10" stroke="${c}" stroke-width="4" stroke-linecap="round" opacity=".5"/>`;
  s += `<circle cx="${x(r[0])}" cy="10" r="5.5" fill="${c}" stroke="${cssVar("--surface")}" stroke-width="2"/>`;
  if (r[0] > 2.5) s += `<text x="${W - 8}" y="14" text-anchor="end" style="font-size:10px">→ ×${r[0].toFixed(1)}</text>`;
  return s + "</svg>";
}
function card(f: Finding): string {
  const rows = f.contrasts.map((c) => {
    const w = ratioWords(c.ratio);
    return `<div class="contrast"><span>${c.name}</span>${needle(c.ratio)}<span class="w"><b class="${w.cls}">${w.text}</b>
      <span class="ci">ratio ${c.ratio[0].toFixed(3)} [${c.ratio[1].toFixed(3)}, ${c.ratio[2].toFixed(3)}]</span></span></div>`;
  }).join("");
  const src = [...new Set(f.contrasts.map((c) => c.source))].join(", ");
  return `<div class="finding"><h3>${f.title}</h3><p class="vs">${f.versus}</p>${rows}<p>${f.text}</p>
    <div class="do"><b>Do this:</b> ${f.takeaway}</div><div class="src">${src}</div></div>`;
}
for (const el of document.querySelectorAll<HTMLElement>(".findings[data-group]"))
{
  const [lo, hi] = (el.dataset.slice ?? "0:").split(":").map((v) => (v === "" ? undefined : Number(v)));
  el.innerHTML = res.findings.filter((f) => f.group === el.dataset.group).slice(lo, hi).map(card).join("");
}
document.querySelectorAll<SVGElement>(".contrast svg").forEach((s) => {
  s.addEventListener("mousemove", (e) => showTip(e as MouseEvent, "Dot: ratio of the two scores. Bar: 95% confidence interval. Left of the dashed line: the first model is better."));
  s.addEventListener("mouseleave", hideTip);
});

// ---------------------------------------------------------------- method
const rel = Object.entries(res.splits.releases).map(([k, v]) => `${k} ${v}`).join(", ");
$("method").innerHTML = [
  `<b>No leakage</b>: checkpoints chosen on validation data; fresh targets start after every model's release (${res.splits.fresh_start}; ${rel}), except the models marked *.`,
  `<b>*</b> ${STAR}`,
  `<b>Seeds</b>: 3 for the core claims and fine-tuning, 1 elsewhere: treat 1–3% differences with care.`,
  `<b>Selection</b>: the published student has the best GIFT-Eval score of ours under 1M parameters; fresh data is unaffected.`,
  `<b>Public data and GIFT-Eval</b> may overlap with the models' pretraining data.`,
].map((s) => `<li>${s}</li>`).join("");
