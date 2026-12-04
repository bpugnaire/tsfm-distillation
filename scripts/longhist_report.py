"""Stage C22 report: does reading 2048 steps help? (A: 32-step patches, B: multi-scale) vs C (512 steps), same windows
and labels. Fixed in the config before results: GIFT-Eval short (overall and by frequency group) and the fresh suites.

    uv run python scripts/longhist_report.py  -> results/longhist_report.json

GIFT: paired ratio over configs (bootstrap over configs), CRPS relative to seasonal naive. Frequency groups from the
config name: sub-hourly (S, T: sensors, 5-15 min), hourly (H), daily and slower (D, W, M, Q, A: yearly patterns).
Fresh suites: windows with 2048 steps of history (the 512-step control reads their last 512), per-window WQL, paired
ratio with a bootstrap over series. Also raws-labs/tinycast at 2048 steps on the fresh suites where available.
"""

from __future__ import annotations

import json
import re

import numpy as np
import onnxruntime as ort

from scripts.gift_eval_pairs import load
from tinycast.config import CORE_LEVELS, QUANTILE_LEVELS, BenchConfig
from tinycast.eval.benchmark import ROOT, load_suite
from tinycast.eval.metrics import paired_ratio_ci, wql

ARMS = {"A_p32_2048": 2048, "B_ms_2048": 2048, "C_512": 512}
FRESH = ["fresh_fr_power", "fresh_fr_solar", "fresh_fr_wind", "fresh_paris_bike", "fresh_mel_ped"]


def group(cfg: str) -> str:
    f = cfg.split("/")[1] if cfg.count("/") >= 2 else ""
    f = re.sub(r"^\d+", "", f).upper()
    return "sub-hourly" if f in ("S", "T", "MIN") else "hourly" if f == "H" else "daily+"


def main() -> None:
    out = {"gift": {}, "fresh": {}}
    naive = load("Seasonal_Naive")
    G = {a: load(f"tinycast-c22-{a}") for a in ARMS}
    cfgs = sorted(set.intersection(*(set(s.index) for s in G.values())) & set(naive.index))
    for a in ARMS:
        out["gift"][a] = float(np.exp(np.log(G[a].loc[cfgs] / naive.loc[cfgs]).mean()))
    for name, (x, y) in {
        "A/C": ("A_p32_2048", "C_512"),
        "B/C": ("B_ms_2048", "C_512"),
        "B/A": ("B_ms_2048", "A_p32_2048"),
    }.items():
        res = {}
        for g in ("all", "sub-hourly", "hourly", "daily+"):
            c = [k for k in cfgs if g == "all" or group(k) == g]
            if len(c) >= 3:
                res[g] = [len(c), *paired_ratio_ci(G[x].loc[c].to_numpy(), G[y].loc[c].to_numpy())]
        out["gift"][name] = res
        print(
            "GIFT",
            name,
            {g: f"{v[1]:.3f} [{v[2]:.3f}, {v[3]:.3f}] n={v[0]}" for g, v in res.items()},
        )
    print("GIFT scores:", {a: round(out["gift"][a], 3) for a in ARMS})
    S = {
        a: ort.InferenceSession(
            str(ROOT / f"web/public/models/c22_{a}.fp32.onnx"), providers=["CPUExecutionProvider"]
        )
        for a in ARMS
    }
    for s in FRESH:
        su = load_suite(
            s, BenchConfig(suite=s, horizon=64, context_length=2048, season=24, models=[])
        )
        y = su.future.astype(np.float64)
        groups = [m["series_id"] for m in su.meta]
        sc = {}
        for a, T in ARMS.items():
            x = np.ascontiguousarray(su.context[:, -T:], dtype=np.float32)
            q = np.concatenate(
                [S[a].run(None, {"context": x[i : i + 1024]})[0] for i in range(0, len(x), 1024)]
            )
            sc[a] = wql(y, q, QUANTILE_LEVELS, use_levels=CORE_LEVELS)
        res = {"n_windows": len(y), "A/C": list(paired_ratio_ci(sc["A_p32_2048"], sc["C_512"], groups=groups)),
               "B/C": list(paired_ratio_ci(sc["B_ms_2048"], sc["C_512"], groups=groups))}  # fmt: skip
        out["fresh"][s] = res
        print(f"{s:17s} n={len(y)}  A/C {res['A/C'][0]:.3f} [{res['A/C'][1]:.3f}, {res['A/C'][2]:.3f}]  "
              f"B/C {res['B/C'][0]:.3f} [{res['B/C'][1]:.3f}, {res['B/C'][2]:.3f}]")  # fmt: skip
    (ROOT / "results" / "longhist_report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
