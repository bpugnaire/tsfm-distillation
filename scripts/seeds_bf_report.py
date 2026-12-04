"""C25: does fine-output F beat multi-scale B over 3 training seeds each? (seed 0: C22 B, C24 F; seeds 1-2: C25)

    uv run python -m scripts.seeds_bf_report  -> results/seeds_bf.json

GIFT-Eval short (2048 history): per seed, F/B paired over configs; pooled, the ratio of per-config geometric means over
the seeds, with a bootstrap that resamples configs and, within each arm, seeds. Seeds missing (night cut short) are
reported as missing, never filled in.
"""

from __future__ import annotations

import json

import numpy as np

from scripts.gift_eval_pairs import GE, load
from scripts.longhist_report import group
from tinycast.eval.benchmark import ROOT
from tinycast.eval.metrics import paired_ratio_ci

RUNS = {"B": ["tinycast-c22-B_ms_2048", "tinycast-c25-B_s1", "tinycast-c25-B_s2"],
        "F": ["tinycast-c24-F_fineout", "tinycast-c25-F_s1", "tinycast-c25-F_s2"]}  # fmt: skip


def main() -> None:
    naive = load("Seasonal_Naive")
    have = {k: [m for m in v if (GE / m / "all_results.csv").exists()] for k, v in RUNS.items()}
    S = {k: [load(m) for m in v] for k, v in have.items()}
    cfg = sorted(
        set.intersection(*(set(s.index) for v in S.values() for s in v)) & set(naive.index)
    )
    L = {
        k: np.log(np.stack([s.loc[cfg].to_numpy() / naive.loc[cfg].to_numpy() for s in v]))
        for k, v in S.items()
    }
    out = {"seeds_present": have, "n_configs": len(cfg),
           "scores": {k: [float(np.exp(x.mean())) for x in L[k]] for k in L}}  # fmt: skip
    k = min(len(L["B"]), len(L["F"]))
    out["per_seed"] = [
        list(paired_ratio_ci(np.exp(L["F"][i]), np.exp(L["B"][i]))) for i in range(k)
    ]
    rng = np.random.default_rng(0)
    res = {}
    for g in ("all", "sub-hourly", "hourly", "daily+"):
        c = np.array([i for i, x in enumerate(cfg) if g == "all" or group(x) == g])
        p = float(np.exp(L["F"][:, c].mean() - L["B"][:, c].mean()))
        bs = []
        for _ in range(4000):
            cc = rng.choice(c, len(c))
            fi, bi = (
                rng.integers(0, len(L["F"]), len(L["F"])),
                rng.integers(0, len(L["B"]), len(L["B"])),
            )
            bs.append(np.exp(L["F"][fi][:, cc].mean() - L["B"][bi][:, cc].mean()))
        res[g] = [len(c), p, *np.percentile(bs, [2.5, 97.5]).tolist()]
    out["pooled_F_over_B"] = res
    print(
        "seeds:",
        {k: len(v) for k, v in have.items()},
        "| scores:",
        {k: [round(x, 3) for x in v] for k, v in out["scores"].items()},
    )
    print("per seed F/B:", [f"{r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]" for r in out["per_seed"]])
    print(
        "pooled F/B:", {g: f"{v[1]:.3f} [{v[2]:.3f}, {v[3]:.3f}] n={v[0]}" for g, v in res.items()}
    )
    (ROOT / "results" / "seeds_bf.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
