"""Core claim with 3 training seeds: teacher labels (Timestral-5M) vs real future, same windows, as the data grows.

    uv run python -m scripts.seeds_summary  -> results/seeds_core_claim.json

GIFT-Eval short (55 configs). Per scale: per-seed KD/GT paired over configs, and a pooled ratio of the per-config geometric
means over seeds, with a bootstrap that resamples configs and, within each arm, seeds (the interval covers training
randomness). Fixed-pass curve: 300k, 1M, 3M windows, all trained for 12.8 passes (15k / 50k / 150k steps), data v2.
The 10M point is reported apart: 150k steps (the 3M runs' compute, 3.8 passes) and data v4. Widening tests compare
consecutive fixed-pass scales on the same configs. Seeds that have not finished are reported as missing, never filled in.
"""

from __future__ import annotations

import json

import numpy as np

from scripts.gift_eval_pairs import GE, load
from tinycast.eval.benchmark import ROOT
from tinycast.eval.metrics import paired_ratio_ci

RUNS = {
    "300k": {"kd": ["tinycast-kd5m_300k_s0", "tinycast-kd5m_300k_s1", "tinycast-kd5m_300k_s2"],
             "gt": ["tinycast-gt_300k", "tinycast-gt_300k_s1", "tinycast-gt_300k_s2"]},
    "1m": {"kd": ["tinycast-kd5m_1m", "tinycast-kd5m_1m_s1", "tinycast-kd5m_1m_s2"],
           "gt": ["tinycast-gt_1m", "tinycast-gt_1m_s1", "tinycast-gt_1m_s2"]},
    "3m": {"kd": ["tinycast-kd5m_3m", "tinycast-kd5m_3m_s1", "tinycast-kd5m_3m_s2"],
           "gt": ["tinycast-gt_3m", "tinycast-gt_3m_s1", "tinycast-gt_3m_s2"]},
    "10m": {"kd": ["tinycast-kd5m_10m", "tinycast-kd5m_10m_s1", "tinycast-kd5m_10m_s2"],
            "gt": ["tinycast-gt_10m_s0", "tinycast-gt_10m_s1", "tinycast-gt_10m_s2"]},
}  # fmt: skip
FIXED_PASS = ["300k", "1m", "3m"]


def main() -> None:
    naive = load("Seasonal_Naive")
    rng = np.random.default_rng(0)
    raw = {}
    for scale, arms in RUNS.items():
        have = {k: [m for m in v if (GE / m / "all_results.csv").exists()] for k, v in arms.items()}
        if all(have.values()):
            raw[scale] = {k: [load(m) for m in v] for k, v in have.items()}
        else:
            print(
                f"{scale}: not available ({ {k: len(v) for k, v in have.items()} } seeds finished)"
            )
    cfg = sorted(
        set.intersection(*(set(s.index) for d in raw.values() for v in d.values() for s in v))
        & set(naive.index)
    )
    L = {sc: {k: np.log(np.stack([s.loc[cfg].to_numpy() / naive.loc[cfg].to_numpy() for s in v])) for k, v in d.items()}
         for sc, d in raw.items()}  # fmt: skip
    out = {"n_configs": len(cfg)}

    def boot_gap(d, c):
        nk, ng = len(d["kd"]), len(d["gt"])
        return (
            d["kd"][rng.integers(0, nk, nk)][:, c].mean()
            - d["gt"][rng.integers(0, ng, ng)][:, c].mean()
        )

    for sc, d in L.items():
        nk, ng = len(d["kd"]), len(d["gt"])
        pooled = float(np.exp(d["kd"].mean() - d["gt"].mean()))
        bs = [np.exp(boot_gap(d, rng.integers(0, len(cfg), len(cfg)))) for _ in range(4000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out[sc] = {"seeds": [nk, ng], "scores": {k: [float(np.exp(x.mean())) for x in v] for k, v in d.items()},
                   "kd_over_gt_per_seed": [list(paired_ratio_ci(np.exp(d["kd"][i]), np.exp(d["gt"][i]))) for i in range(min(nk, ng))],
                   "kd_over_gt_pooled": [pooled, float(lo), float(hi)]}  # fmt: skip
        print(f"{sc:5s} seeds {nk}/{ng}  KD {[round(x, 3) for x in out[sc]['scores']['kd']]}  GT {[round(x, 3) for x in out[sc]['scores']['gt']]}"
              f"  pooled KD/GT {pooled:.3f} [{lo:.3f}, {hi:.3f}]")  # fmt: skip
    fixed = [s for s in FIXED_PASS if s in L]
    steps = list(zip(fixed, fixed[1:], strict=False))
    if len(fixed) > 2:
        steps.append((fixed[0], fixed[-1]))  # whole fixed-pass range: smallest vs largest corpus
    for a, b in steps:
        w = float(
            np.exp(
                (L[b]["kd"].mean() - L[b]["gt"].mean()) - (L[a]["kd"].mean() - L[a]["gt"].mean())
            )
        )
        bs = []
        for _ in range(4000):
            c = rng.integers(0, len(cfg), len(cfg))
            bs.append(np.exp(boot_gap(L[b], c) - boot_gap(L[a], c)))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out[f"widening_{b}_over_{a}"] = [w, float(lo), float(hi)]
        print(f"widening (KD/GT at {b}) / (KD/GT at {a}) = {w:.3f} [{lo:.3f}, {hi:.3f}]")
    if (
        len(fixed) >= 3
    ):  # trend: slope of log(KD/GT) against log10(windows), configs and seeds resampled
        x = np.log10([{"300k": 3e5, "1m": 1e6, "3m": 3e6}[f] for f in fixed])

        def slope(c, boot):
            y = []
            for f in fixed:
                d = L[f]
                if boot:
                    y.append(boot_gap(d, c))
                else:
                    y.append(d["kd"][:, c].mean() - d["gt"][:, c].mean())
            return np.polyfit(x, y, 1)[0]

        b = slope(slice(None), False)
        bs = [slope(rng.integers(0, len(cfg), len(cfg)), True) for _ in range(4000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out["trend_per_10x_windows"] = [float(np.exp(b)), float(np.exp(lo)), float(np.exp(hi))]
        print(
            f"trend: KD/GT x{np.exp(b):.3f} per 10x windows [{np.exp(lo):.3f}, {np.exp(hi):.3f}] (fixed-pass curve)"
        )
    (ROOT / "results" / "seeds_core_claim.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
