"""Paris road traffic, hourly vehicle flow per permanent sensor (Ville de Paris open data, ODbL).

Source: https://opendata.paris.fr/explore/dataset/comptages-routiers-permanents (rolling ~13 months; checked
2026-12-04: 2025-11-01 -> 2026-12-02). Field `q` = vehicles per hour on the arc `iu_ac`. Timestamps UTC from the API;
full hourly grid, missing hours NaN.

The portal has ~3,000 sensors; scoring 13 foundation models on all of them is out of budget, so the suite keeps the
sensors with >= 90% of the grid observed and a non-trivial flow, then N_SERIES of them drawn at random (seed 0), never
chosen by any model's score.

    uv run python -m tinycast.data.sources.paris_traffic   # download (refresh)
"""

from __future__ import annotations

import urllib.request

import numpy as np
import pandas as pd

from tinycast.data.sources.rte_eco2mix import ROOT

URL = ("https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/comptages-routiers-permanents/exports/parquet"
       "?select=iu_ac,t_1h,q&timezone=UTC")  # fmt: skip
RAW = ROOT / "data" / "raw" / "paris_traffic" / "flow_per_hour.parquet"
MIN_COVERAGE = 0.9
MIN_MEAN_FLOW = (
    50.0  # vehicles / hour: drops closed or near-empty arcs, whose WQL is dominated by zeros
)
N_SERIES = 120
SEED = 0


def download() -> None:
    RAW.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "tinycast-research"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        RAW.write_bytes(r.read())


def series_arrays() -> dict[str, tuple[pd.DatetimeIndex, np.ndarray]]:
    d = pd.read_parquet(RAW).dropna(subset=["q"])
    d["t"] = pd.to_datetime(d["t_1h"], utc=True).dt.floor("h")
    d = d.groupby(["iu_ac", "t"], as_index=False)["q"].mean()
    grid = pd.date_range(d["t"].min(), d["t"].max(), freq="h", tz="UTC")
    keep = {}
    for sid, g in d.groupby("iu_ac"):
        v = g.set_index("t")["q"].reindex(grid).to_numpy(dtype=np.float32)
        if np.isfinite(v).mean() >= MIN_COVERAGE and np.nanmean(v) >= MIN_MEAN_FLOW:
            keep[f"traffic:{sid}"] = v
    ids = sorted(keep)
    pick = sorted(
        np.random.default_rng(SEED)
        .choice(ids, size=min(N_SERIES, len(ids)), replace=False)
        .tolist()
    )
    return {sid: (grid, keep[sid]) for sid in pick}


if __name__ == "__main__":
    download()
    s = series_arrays()
    g = next(iter(s.values()))[0]
    print(f"{len(s)} sensors kept, {g[0]} -> {g[-1]}")
