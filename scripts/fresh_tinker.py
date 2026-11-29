"""Evaluation-only improvements on the fresh suites (2026-11-29): seed ensemble, per-domain band recalibration, and
2048-step history, all recomputed in float32 from the ONNX students (stored forecasts are float16 and overflow on large
series). No training; recalibration is fitted on each domain's history before fresh_start, never on the test.

    uv run python scripts/fresh_tinker.py  -> results/fresh_tinker.json

Scores: per-window WQL (core levels 0.1-0.9) divided by seasonal naive's on the same window (from results/<suite>/),
paired ratios with a bootstrap over series.
- ens3: quantile-wise mean of the 3 seed students of C15 kd5m_3m (seed 0 = the site model), re-sorted per step.
- recal: median + s * (q - median), s per domain from a grid [0.5, 1.5] minimising WQL on the validation part of the
  last year of history (tinycast.data.target_domain.history_corpora, warm mode); rivers have no history: not recalibrated.
- ctx2048: c1x_mt_2048_p16 (2048-step history, Timestral-28M labels, 1M windows) vs c1x_kd28m_1m_s1/s2 (512 steps,
  same recipe), on the windows both suites share.
"""

from __future__ import annotations

import json

import numpy as np
import onnxruntime as ort

from tinycast.config import CORE_LEVELS, QUANTILE_LEVELS, BenchConfig
from tinycast.data.target_domain import history_corpora
from tinycast.eval.benchmark import ROOT, load_suite
from tinycast.eval.metrics import paired_ratio_ci, wql

M = ROOT / "web" / "public" / "models"
SUITES = {"fresh_fr_power": "fr_power", "fresh_fr_solar": "fr_solar", "fresh_fr_wind": "fr_wind",
          "fresh_paris_bike": "paris_bike", "fresh_mel_ped": "mel_ped", "fresh_fr_river": None}  # fmt: skip
SEEDS = ["c1x_kd5m_3m", "c1x_kd5m_3m_s1", "c1x_kd5m_3m_s2"]
MED = QUANTILE_LEVELS.index(0.5)
_S: dict[str, ort.InferenceSession] = {}


def run(name: str, ctx: np.ndarray) -> np.ndarray:
    if name not in _S:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 8
        _S[name] = ort.InferenceSession(
            str(M / f"{name}.fp32.onnx"), so, providers=["CPUExecutionProvider"]
        )
    T = _S[name].get_inputs()[0].shape[1]
    x = np.ascontiguousarray(ctx[:, -T:], dtype=np.float32)
    return np.concatenate(
        [_S[name].run(None, {"context": x[i : i + 1024]})[0] for i in range(0, len(x), 1024)]
    )[..., :64]


def score(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    return wql(y, q, QUANTILE_LEVELS, use_levels=CORE_LEVELS)


def rescale(q: np.ndarray, s: float) -> np.ndarray:
    m = q[:, MED : MED + 1, :]
    return np.sort(m + s * (q - m), axis=1)


def per_window(suite: str, model: str, ids: list[str]) -> np.ndarray:
    r = json.loads((ROOT / "results" / suite / f"{model}.json").read_text())
    pos = {w: i for i, w in enumerate(r["ids"])}
    v = np.array([np.nan if x is None else x for x in r["per_series"]["wql"]], dtype=float)
    return v[[pos[w] for w in ids]]


def main() -> None:
    out = {}
    for suite, domain in SUITES.items():
        cfg = BenchConfig(suite=suite, horizon=64, context_length=512, season=24, models=[])
        s5 = load_suite(suite, cfg)
        ids, y = list(s5.ids), s5.future.astype(np.float64)
        groups = [m["series_id"] for m in s5.meta]
        base = per_window(suite, "seasonal_naive", ids)
        teacher = per_window(suite, "timestral-5m", ids)
        Q = [run(n, s5.context) for n in SEEDS]
        ens = np.sort(np.mean(Q, axis=0), axis=1)
        res = {"n_windows": len(ids)}
        s_fit = None
        if domain:
            tr, va = history_corpora(domain, 8760, mode="warm")
            qv, yv = run(SEEDS[0], va.context), va.future.astype(np.float64)
            grid = np.round(np.arange(0.5, 1.51, 0.05), 2)
            losses = [np.nanmean(score(yv, rescale(qv, g))) for g in grid]
            s_fit = float(grid[int(np.argmin(losses))])
        variants = {"site": Q[0], "ens3": ens}
        if s_fit is not None:
            variants["recal"] = rescale(Q[0], s_fit)
            variants["ens3+recal"] = rescale(ens, s_fit)
        w = {k: score(y, q) for k, q in variants.items()}
        res["recal_scale"] = s_fit
        for k, v in w.items():
            res[k] = {"rel_wql": float(np.exp(np.nanmean(np.log(v / base)))),
                      "vs_site": list(paired_ratio_ci(v, w["site"], groups=groups)) if k != "site" else None,
                      "vs_teacher": list(paired_ratio_ci(v, teacher, groups=groups))}  # fmt: skip
        # 2048-step history, same recipe, on the windows both suites share
        try:
            s2 = load_suite(
                suite,
                BenchConfig(suite=suite, horizon=64, context_length=2048, season=24, models=[]),
            )
            common = [i for i, w_ in enumerate(s2.ids) if w_ in set(ids)]
        except ValueError:  # no window has 2048 steps of history (rivers: one month archived)
            common = []
        if common:
            pos5 = {w_: i for i, w_ in enumerate(ids)}
            j5 = [pos5[s2.ids[i]] for i in common]
            y2 = y[j5]
            a = score(y2, run("c1x_mt_2048_p16", s2.context[common]))
            b = np.nanmean(
                [score(y2, run(n, s5.context[j5])) for n in ("c1x_kd28m_1m_s1", "c1x_kd28m_1m_s2")],
                axis=0,
            )
            res["ctx2048_vs_512"] = {"n_windows": len(common),
                                     "ratio": list(paired_ratio_ci(a, b, groups=[groups[j] for j in j5]))}  # fmt: skip
        out[suite] = res
        line = "  ".join(f"{k} {v['rel_wql']:.3f}" + (f" ({v['vs_site'][0]:.3f})" if v["vs_site"] else "")
                         for k, v in res.items() if isinstance(v, dict) and "rel_wql" in v)  # fmt: skip
        c = res.get("ctx2048_vs_512")
        print(
            f"{suite:17s} s={s_fit}  {line}"
            + (
                f"  | 2048/512 {c['ratio'][0]:.3f} [{c['ratio'][1]:.3f}, {c['ratio'][2]:.3f}] n={c['n_windows']}"
                if c
                else ""
            ),
            flush=True,
        )
    (ROOT / "results" / "fresh_tinker.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
