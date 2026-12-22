"""Core claim with a second teacher family: Toto-2.0-313m-taught students vs real-future students vs Timestral-5M-taught
students, same 1M windows and network, 3 seeds each.

    uv run python -m scripts.seeds_toto_report  -> results/seeds_toto.json

GIFT-Eval short: ratio of per-config geometric means over seeds, bootstrap resampling configs and, within each arm, seeds.
Seeds that did not finish are reported as missing, never filled in.
"""

from __future__ import annotations

import json

import numpy as np

from scripts.gift_eval_pairs import GE, load
from tinycast.eval.benchmark import ROOT

ARMS = {
    "chronos3tiny": [
        "tinycast-kdc3tiny_1m_s0",
        "tinycast-kdc3tiny_1m_s1",
        "tinycast-kdc3tiny_1m_s2",
    ],
    "toto": ["tinycast-kdtoto_1m_s0", "tinycast-kdtoto_1m_s1", "tinycast-kdtoto_1m_s2"],
    "timestral5m": ["tinycast-kd5m_1m", "tinycast-kd5m_1m_s1", "tinycast-kd5m_1m_s2"],
    "real_future": ["tinycast-gt_1m", "tinycast-gt_1m_s1", "tinycast-gt_1m_s2"],
}
PAIRS = [("chronos3tiny", "real_future"), ("chronos3tiny", "timestral5m"), ("chronos3tiny", "toto"),
         ("timestral5m", "real_future"), ("toto", "real_future")]  # fmt: skip


def main() -> None:
    naive = load("Seasonal_Naive")
    have = {k: [m for m in v if (GE / m / "all_results.csv").exists()] for k, v in ARMS.items()}
    S = {k: [load(m) for m in v] for k, v in have.items() if v}
    cfg = sorted(
        set.intersection(*(set(s.index) for v in S.values() for s in v)) & set(naive.index)
    )
    L = {
        k: np.log(np.stack([s.loc[cfg].to_numpy() / naive.loc[cfg].to_numpy() for s in v]))
        for k, v in S.items()
    }
    out = {
        "seeds_present": have,
        "n_configs": len(cfg),
        "scores": {k: [float(np.exp(x.mean())) for x in v] for k, v in L.items()},
    }
    rng = np.random.default_rng(0)
    for a, b in PAIRS:
        if a not in L or b not in L:
            continue
        p = float(np.exp(L[a].mean() - L[b].mean()))
        bs = []
        for _ in range(4000):
            c = rng.integers(0, len(cfg), len(cfg))
            ia, ib = rng.integers(0, len(L[a]), len(L[a])), rng.integers(0, len(L[b]), len(L[b]))
            bs.append(np.exp(L[a][ia][:, c].mean() - L[b][ib][:, c].mean()))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out[f"{a}/{b}"] = [p, float(lo), float(hi)]
        print(f"{a}/{b}: {p:.3f} [{lo:.3f}, {hi:.3f}]")
    print(
        "seeds:",
        {k: len(v) for k, v in have.items()},
        "| scores:",
        {k: [round(x, 3) for x in v] for k, v in out["scores"].items()},
    )
    (ROOT / "results" / "seeds_c3.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
