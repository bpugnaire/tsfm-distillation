"""How much does a long history help? The same fresh windows, with each model's history cut to its last L steps.

    uv run python scripts/history_ablation.py [--suites a,b]  -> results/history_ablation.json

For every fresh suite and every model below, the suite's windows (512 steps of history, 64-step horizon) are forecast
again from only the last 64 (2.7 days) and 192 (8 days: a full week) steps, multiples of every model's patch size
(Toto: 32), so no model needs padding; the 512-step scores are the benchmark's own
(results/<suite>/<model>.json). Scores: per-window WQL divided by seasonal naive's on the same window (seasonal naive
needs only the last day, so the reference does not change with L), geometric mean over windows, 95% CI from a bootstrap
over series. Paired ratios 512 / L on the same windows: < 1 means the long history helps.
Windows whose last 64 steps are less than half observed (sensor gaps) cannot be forecast from 64 steps; they are
dropped for every model and every L, so all numbers of a suite share the same windows (n_windows_used).
Expectation (stated 2026-12-04, before any result): clear gains from 64 to 512 on pattern-driven data (traffic, page
views, bikes, pedestrians), little on weather-driven data (wind, rivers).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from tinycast.config import load
from tinycast.eval.benchmark import ROOT, BenchConfig, Suite, per_series_metrics
from tinycast.eval.metrics import bootstrap_ci, paired_ratio_ci
from tinycast.models import build_model

SUITES = ["fresh_paris_traffic", "fresh_wiki", "fresh_paris_bike", "fresh_mel_ped", "fresh_fr_power", "fresh_fr_solar",
          "fresh_fr_wind", "fresh_fr_river"]  # fmt: skip
MODELS = ["student-site-onnx-fp32", "timestral-5m", "toto-2.0-4m", "t0-gamma", "chronos-2"]
LENGTHS = [64, 192]
FULL = 512


def saved(suite: str, model: str) -> np.ndarray:
    r = json.loads((ROOT / "results" / suite / f"{model}.json").read_text())
    return np.array([np.nan if v is None else v for v in r["per_series"]["wql"]], float), r["ids"]


def main(suites: list[str]) -> None:
    out_p = ROOT / "results" / "history_ablation.json"
    out = json.loads(out_p.read_text()) if out_p.exists() else {}
    for s in suites:
        cfg = load(ROOT / "configs" / "eval" / f"{s}.yaml", BenchConfig)
        sj = json.loads(
            (ROOT / "results" / s / "_suite.json").read_text()
        )  # the exact windows the benchmark scored
        arr = lambda xs: np.array([[np.nan if v is None else v for v in x] for x in xs], np.float32)  # noqa: E731
        suite = Suite(
            s,
            sj["ids"],
            arr(sj["context"]),
            arr(sj["future"]),
            sj["season"],
            sj["meta"],
            sj["flag"],
        )
        groups = np.array([m["series_id"] for m in suite.meta])
        naive, ids = saved(s, "seasonal_naive")
        if ids != suite.ids:
            raise ValueError(f"{s}: suite windows differ from results/{s}/ (re-run the benchmark)")
        keep = np.isfinite(suite.context[:, -min(LENGTHS) :]).mean(axis=1) >= 0.5
        suite = suite.__class__(**{**suite.__dict__, "ids": [i for i, k in zip(suite.ids, keep, strict=True) if k],
                                   "context": suite.context[keep], "future": suite.future[keep],
                                   "season": [x for x, k in zip(suite.season, keep, strict=True) if k],
                                   "meta": [x for x, k in zip(suite.meta, keep, strict=True) if k]})  # fmt: skip
        groups, naive = groups[keep], naive[keep]
        entries = {e.name: e for e in cfg.models}
        res = {
            "n_windows": len(ids),
            "n_windows_used": int(keep.sum()),
            "n_series": len(set(groups)),
            "lengths": [*LENGTHS, FULL],
            "models": {},
        }
        for m in MODELS:
            full, mids = saved(s, m)
            if mids != ids:
                raise ValueError(f"{m} on {s}: windows differ")
            full = full[keep]
            model = build_model(entries[m])
            per = {FULL: full}
            for L in LENGTHS:
                short = suite.__class__(**{**suite.__dict__, "context": suite.context[:, -L:]})
                per[L] = per_series_metrics(short, model.forecast(short.context, cfg.horizon))[
                    "wql"
                ]
            res["models"][m] = {
                "score": {
                    str(L): list(bootstrap_ci(per[L] / naive, "geomean", groups=groups))
                    for L in per
                },
                "full_over": {
                    str(L): list(paired_ratio_ci(per[FULL], per[L], groups=groups)) for L in LENGTHS
                },
            }
            sc = res["models"][m]["score"]
            print(
                f"{s:20s} {m:24s} "
                + "  ".join(f"{L}: {sc[str(L)][0]:.3f}" for L in [*LENGTHS, FULL]),
                flush=True,
            )
            del model
        res["source"] = [f"results/{s}/{m}.json" for m in ["seasonal_naive", *MODELS]]
        out[s] = res
        out_p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default=",".join(SUITES))
    np.seterr(all="ignore")
    main(ap.parse_args().suites.split(","))
