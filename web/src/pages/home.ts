import { scaleLinear } from "d3-scale";
import { select } from "d3-selection";
import { cssVar, fmtParams, hideTip, loadJSON, showTip, type Manifest, type Ratio, type Results, type TermRow } from "../lib/data";
import { header } from "../lib/nav";

header();
const $ = (id: string) => document.getElementById(id)!;
interface Race { latency_ms: Record<string, number>; hardware: string }
const [mf, res, race] = await Promise.all([loadJSON<Manifest>("models.json"), loadJSON<Results>("results.json"), loadJSON<Race>("race.json")]);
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
const SP = `${(mf.n_params / 1e6).toFixed(2)}M`;
$("lede").innerHTML = `Mistral's <b>${mf.teacher.label}</b>, distilled into a ${SP}-parameter forecaster that runs in your browser,
  and tested on data published after every model's release.`;
const lms = race.latency_ms, studentMs = lms["student-site-onnx-fp32"];
$("numbers").innerHTML = [
  [SP, `parameters (teacher ${fmtParams(mf.teacher.n_params)}, ${ratio}× more)`],
  [`${mf.size_mb.int8.toFixed(1)} MB`, "download"],
  [`${studentMs.toFixed(1)} ms`, `per forecast on a laptop CPU (teacher ${lms["timestral-5m"].toFixed(1)} ms)`],
  [pct(kdGt[0]), "error vs training on the real future"],
].map(([v, l]) => `<div><b>${v}</b><span>${l}</span></div>`).join("");

// ---------------------------------------------------------------- 01 families on fresh data
{
  let mode = "ft" as "ft" | "zs";
  const MODES: [typeof mode, string][] = [["ft", "Fine-tuned on 1 year of history"], ["zs", "Untouched (zero-shot)"]];
  const ROWS = fam.models.filter((m) => m.company !== "AWS" || m.model === "chronos-2");
  const first = fam.datasets[0];
  $("fam-lede").innerHTML = `Forecast targets start after every model's release (${first.target_start}). Each cell: our error against theirs, on the same windows.`;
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
  $("fam-legend").innerHTML = `<span><i class="sw" style="background:color-mix(in srgb, var(--win) 55%, var(--surface))"></i>ours better</span>
    <span><i class="sw" style="background:color-mix(in srgb, var(--loss) 55%, var(--surface))"></i>ours worse</span>
    <span><i class="sw" style="border:1px solid var(--border)"></i>tie (95% interval contains 1)</span>`;
  $("fam-cap").innerHTML = `Score: quantile loss relative to seasonal naive. Fine-tuned: one year of each dataset's history, 3 seeds (rivers: no history). Hover a cell for details.
    <span class="src">${fam.source}</span>`;
}

// ---------------------------------------------------------------- 02 GIFT-Eval by horizon
{
  const gt = res.gift_terms, rows = [...gt.rows].sort((a, b) => a.all - b.all);
  $("terms-lede").innerHTML = `${gt.n_configs.all} public configurations, leaderboard rule. The larger models may have seen this data in pretraining.`;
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
  $("terms-cap").innerHTML = `Lower is better; 1 = seasonal naive. Our best setup routes by horizon: 64-step student for short-term, a 1,024-step one for the rest.
    <span class="src">${gt.source.join(", ")}</span>`;
}

// ---------------------------------------------------------------- 03 findings tiles
{
  const f = (t: string) => find(t);
  const tsz = f("A smaller teacher").contrasts[0].ratio;
  const ft = f("Fine-tuned on a year").contrasts, wins = ft.filter((c) => verdict(c.ratio) === "win");
  const fg = f("Replaying old windows").contrasts, full = fg.find((c) => c.name === "Synthetic shapes, plain fine-tuning")!.ratio, rep = fg.find((c) => c.name === "Synthetic shapes, with replay")!.ratio;
  const gt = res.gift_terms.rows, ch = gt.find((r) => r.model === "ours-chained")!, op = gt.find((r) => r.model === "ours-onepass")!;
  const T: [string, string, string, string][] = [
    ["Distillation", pct(kdGt[0]), "error vs training on the real future. Same network and data, 3 seeds.", "results/seeds_core_claim.json"],
    ["Teacher size", tsz[2] <= 1.0005 ? "as good" : pct(tsz[0]), "Timestral-5M teaches as well as Timestral-28M, 5× larger.", "results/seeds_teacher_size.json"],
    ["Fine-tuning", `${wins.length} of ${ft.length}`, "fresh datasets where the fine-tuned student beats its teacher.", "results/fresh_headline.json"],
    ["Forgetting", `${full[0].toFixed(1)}× → ${rep[0].toFixed(2)}×`, "error on other data after fine-tuning: without, then with replay.", "results/study/stage_g_fresh_ped/table.json"],
    ["Long horizons", pct(op.long / ch.long), "long-term error: 1,024 steps in one pass instead of chained 64-step forecasts.", "results/gift_by_term.json"],
  ];
  $("tiles").innerHTML = T.map(([k, v, t, s]) => `<div class="tile"><p class="kicker">${k}</p><b>${v}</b><p>${t}</p><span class="src">${s}</span></div>`).join("");
}
