"""Score raws-labs/tinycast on the fresh suites (forecasts from scripts/raws_fresh.py) against our models.

    uv run python scripts/raws_fresh_score.py  -> results/raws_fresh.json

Per-window WQL on levels 0.1-0.9 (their 9 levels = our core levels), divided by seasonal naive's on the same window;
paired ratios vs our site student (recomputed in float32 from its ONNX) and vs the zero-shot teacher, bootstrap over series.
"""

from __future__ import annotations

import json

import numpy as np
import onnxruntime as ort

from tinycast.config import CORE_LEVELS, QUANTILE_LEVELS
from tinycast.eval.benchmark import ROOT
from tinycast.eval.metrics import paired_ratio_ci, wql

SUITES = [
    "fresh_fr_power",
    "fresh_fr_solar",
    "fresh_fr_wind",
    "fresh_paris_bike",
    "fresh_mel_ped",
    "fresh_fr_river",
]
D = ROOT / "runs" / "raws_fresh"


def per_window(suite: str, model: str, ids) -> np.ndarray:
    r = json.loads((ROOT / "results" / suite / f"{model}.json").read_text())
    pos = {w: i for i, w in enumerate(r["ids"])}
    v = np.array([np.nan if x is None else x for x in r["per_series"]["wql"]], dtype=float)
    return v[[pos[w] for w in ids]]


def main() -> None:
    sess = ort.InferenceSession(
        str(ROOT / "web/public/models/c1x_kd5m_3m.fp32.onnx"), providers=["CPUExecutionProvider"]
    )
    out = {}
    for s in SUITES:
        d = np.load(D / f"{s}.npz")
        ids, y = list(d["ids"]), d["future"].astype(np.float64)
        meta = json.loads((ROOT / "results" / s / "_suite.json").read_text())
        gpos = {w: m["series_id"] for w, m in zip(meta["ids"], meta["meta"], strict=True)}
        groups = [gpos[w] for w in ids]
        base, teacher = per_window(s, "seasonal_naive", ids), per_window(s, "timestral-5m", ids)
        qs = np.concatenate(
            [
                sess.run(None, {"context": d["ctx512"][i : i + 1024]})[0]
                for i in range(0, len(ids), 1024)
            ]
        )
        site = wql(y, qs, QUANTILE_LEVELS, use_levels=CORE_LEVELS)
        res = {
            "n_windows": len(ids),
            "site_rel_wql": float(np.exp(np.nanmean(np.log(site / base)))),
        }
        for H in (512, 2048):
            q = np.load(D / f"{s}.raws{H}.npy").astype(np.float64)
            r = wql(y, q, CORE_LEVELS, use_levels=None)
            res[f"raws{H}"] = {"rel_wql": float(np.exp(np.nanmean(np.log(r / base)))),
                               "site_over_raws": list(paired_ratio_ci(site, r, groups=groups)),
                               "raws_over_teacher": list(paired_ratio_ci(r, teacher, groups=groups))}  # fmt: skip
        out[s] = res
        print(f"{s:17s} site {res['site_rel_wql']:.3f} | raws512 {res['raws512']['rel_wql']:.3f} (site/raws "
              f"{res['raws512']['site_over_raws'][0]:.3f}) | raws2048 {res['raws2048']['rel_wql']:.3f} (site/raws "
              f"{res['raws2048']['site_over_raws'][0]:.3f} [{res['raws2048']['site_over_raws'][1]:.3f}, "
              f"{res['raws2048']['site_over_raws'][2]:.3f}])")  # fmt: skip
    (ROOT / "results" / "raws_fresh.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
