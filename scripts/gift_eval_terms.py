"""GIFT-Eval by forecast term (short / medium / long / all 97 configs), for the long-horizon question.

    uv run python scripts/gift_eval_terms.py  -> results/gift_by_term.json

Same rule as scripts/gift_eval_table.py: per config, CRPS (mean weighted quantile loss) divided by Seasonal Naive's,
geometric mean over the configs of each term. Leaderboard models from their own submissions
(external/gift-eval/results); ours from results/gift_eval/<run>/all_results.csv (short: 55 configs; -medlong: 42).
- chained: the site student (64 steps per pass), medium/long by sampled-path rollout (journal 2026-11-24).
- one pass: C20, 2048-step history -> 1024 steps in one pass (journal 2026-11-26).
- routed: chained for short-term configs, one pass for medium/long.
"""

from __future__ import annotations

import json
import math

import pandas as pd

from tinycast.eval.benchmark import ROOT

LB = ROOT / "external" / "gift-eval" / "results"
GE = ROOT / "results" / "gift_eval"
COL = "eval_metrics/mean_weighted_sum_quantile_loss"
OURS = {  # name -> (short run, medium/long run, label)
    "ours-chained": ("tinycast-kd5m_3m", "tinycast-kd5m_3m-medlong", "Ours: 64 steps per pass, chained (site)"),
    "ours-onepass": ("tinycast-c20-long_1m", "tinycast-c20-long_1m-medlong", "Ours: 1,024 steps in one pass"),
    "ours-routed": ("tinycast-kd5m_3m", "tinycast-c20-long_1m-medlong", "Ours: both, routed by horizon"),
}  # fmt: skip
LEADER = {
    "Timestral-5M": 5.2e6,
    "Timestral-28M": 27.8e6,
    "Timestral-209M": 209e6,
    "Toto-2.0-4m": 4.1e6,
    "Toto-2.0-22m": 21.9e6,
    "Toto-2.0-313m": 313e6,
    "t0-gamma": 255.6e6,
    "Chronos-2": 119e6,
    "TinyCast": 146e3,
}  # fmt: skip  (t0-gamma: our own measurement, results/fresh_*/t0-gamma.json)


def load(path) -> pd.Series:
    return pd.read_csv(path).drop_duplicates("dataset").set_index("dataset")[COL].astype(float)


def term(cfg: str) -> str:
    return cfg.rsplit("/", 1)[1]


def gmean(x: pd.Series) -> float:
    return float(math.exp(x.map(math.log).mean()))


def main() -> None:
    naive = load(LB / "Seasonal_Naive" / "all_results.csv")
    series = {}
    for name, (s, ml, _) in OURS.items():
        series[name] = pd.concat(
            [load(GE / s / "all_results.csv"), load(GE / ml / "all_results.csv")]
        )
    for m in LEADER:
        series[m] = load(LB / m / "all_results.csv")
    configs = sorted(set.intersection(*(set(v.index) for v in series.values())))
    if len(configs) != 97:
        raise ValueError(
            f"expected the 97 GIFT-Eval configs shared by every model, got {len(configs)}"
        )
    terms = {"short": [c for c in configs if term(c) == "short"], "medium": [c for c in configs if term(c) == "medium"],
             "long": [c for c in configs if term(c) == "long"], "all": configs}  # fmt: skip
    rows = []
    for name, v in series.items():
        rel = v.loc[configs] / naive.loc[configs]
        r = {"model": name, "label": OURS[name][2] if name in OURS else name, "ours": name in OURS,
             "n_params": 0.91e6 if name == "ours-onepass" else 0.87e6 if name in OURS else LEADER[name]}  # fmt: skip
        r.update({t: gmean(rel.loc[cs]) for t, cs in terms.items()})
        rows.append(r)
        print(f"{name:16s} " + " ".join(f"{t} {r[t]:.3f}" for t in terms))
    out = {"n_configs": {t: len(cs) for t, cs in terms.items()}, "rows": rows,
           "source": ["external/gift-eval/results/*/all_results.csv"]
           + [f"results/gift_eval/{p}/all_results.csv" for s, ml, _ in OURS.values() for p in (s, ml)]}  # fmt: skip
    out["source"] = sorted(set(out["source"]))
    (ROOT / "results" / "gift_by_term.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
