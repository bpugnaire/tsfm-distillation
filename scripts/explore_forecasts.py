"""Forecasts for the site's explorer: a random sample of fresh windows, every model, in float32.

    uv run python scripts/explore_forecasts.py  -> results/explore_forecasts.json

Why not the benchmark's stored forecasts: they are float16 (max 65,504), which overflows on large series (national
electricity demand, English Wikipedia page views). Scores are unaffected (computed in float32 before storage); only
the stored lines are. This script re-runs every model of each suite's config on the sampled windows only.

Sampling: per fresh suite, N windows drawn at random (seed 0), one per series; never chosen by any model's score.
Fine-tuned student: seed 0 of the pre-registered replay arm (scripts/fresh_headline.py SETS). Per-window scores are the
benchmark's own (results/<suite>/<model>.json, study files for the fine-tuned arm) divided by seasonal naive's.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from tinycast.config import QUANTILE_LEVELS, ModelEntry, load
from tinycast.eval.benchmark import ROOT, BenchConfig
from tinycast.models import build_model

sys.path.insert(0, str(ROOT / "scripts"))
from family_compare import STUDENT  # noqa: E402
from fresh_headline import SETS as FT_SETS  # noqa: E402

SUITES = ["fresh_paris_traffic", "fresh_wiki", "fresh_paris_bike", "fresh_mel_ped", "fresh_fr_power", "fresh_fr_solar",
          "fresh_fr_wind", "fresh_fr_river"]  # fmt: skip
N = 12
CTX_SHOWN = 256
Q = (0.1, 0.5, 0.9)
SKIP = ("student-site-onnx-int8", "student-preview", "student-toto")


def sig(x: float, n: int = 4):
    if x is None or not np.isfinite(x):
        return None
    return float(f"{x:.{n}g}")


def per_window(path) -> tuple[list, list]:
    r = json.loads(path.read_text())
    return [np.nan if v is None else v for v in r["per_series"]["wql"]], r["ids"]


def main() -> None:
    ft_arm = {suite: (study, arm) for _, study, suite, arm in FT_SETS}
    qi = [QUANTILE_LEVELS.index(q) for q in Q]
    out = {"quantiles": list(Q), "ctx": CTX_SHOWN, "datasets": []}
    for suite in SUITES:
        d = ROOT / "results" / suite
        if not (d / "summary.json").exists():
            print(f"{suite}: not benchmarked yet, skipped")
            continue
        meta = json.loads((d / "_suite.json").read_text())
        series = [m["series_id"] for m in meta["meta"]]
        rng = np.random.default_rng(0)
        first = {}
        for i in rng.permutation(
            len(series)
        ):  # one random window per series, then a random subset of series
            first.setdefault(series[i], int(i))
        pick = sorted(
            rng.choice(sorted(first.values()), size=min(N, len(first)), replace=False).tolist()
        )
        ctx = np.array(
            [[np.nan if v is None else v for v in meta["context"][i]] for i in pick], np.float32
        )
        naive, ids = per_window(d / "seasonal_naive.json")
        cfg = load(ROOT / "configs" / "eval" / f"{suite}.yaml", BenchConfig)
        entries = [
            e for e in cfg.models if not e.name.startswith(SKIP) and (d / f"{e.name}.json").exists()
        ]
        if suite in ft_arm:
            study, arm = ft_arm[suite]
            runs = json.loads((ROOT / "results" / "study" / study / "runs.json").read_text())
            entries.append(
                ModelEntry(
                    kind="student", name="fine_tuned", checkpoint=str(ROOT / runs[f"{arm}_s0"])
                )
            )
        models, sources = [], []
        for e in entries:
            if e.kind in ("seasonal_naive", "ets"):
                e.season = cfg.season
            src = (ROOT / "results" / "study" / ft_arm[suite][0] / suite / f"{ft_arm[suite][1]}_s0.json"
                   if e.name == "fine_tuned" else d / f"{e.name}.json")  # fmt: skip
            w, wids = per_window(src)
            if wids != ids:
                raise ValueError(f"{src}: windows differ from {suite}")
            q = np.asarray(build_model(e).forecast(ctx, cfg.horizon), np.float64)
            models.append({"model": "student" if e.name == STUDENT else e.name,
                           "q": [[[sig(v) for v in q[k, j]] for j in qi] for k in range(len(pick))],
                           "score": [sig(w[i] / naive[i]) for i in pick]})  # fmt: skip
            sources.append(str(src.relative_to(ROOT)))
            print(f"{suite:20s} {e.name}", flush=True)
        out["datasets"].append({
            "suite": suite,
            "windows": [{"series": series[i], "start": meta["meta"][i]["target_start"][:16].replace(" ", "T"),
                         "context": [sig(v) for v in ctx[k, -CTX_SHOWN:]],
                         "future": [None if v is None else sig(v) for v in meta["future"][i]]} for k, i in enumerate(pick)],
            "models": models, "source": sources,
        })  # fmt: skip
    (ROOT / "results" / "explore_forecasts.json").write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
