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

import io
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from tinycast.data.sources.rte_eco2mix import ROOT

URL = ("https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/comptages-routiers-permanents/exports/parquet"
       "?select=iu_ac,t_1h,q&timezone=UTC&where=")  # fmt: skip
RAW_DIR = ROOT / "data" / "raw" / "paris_traffic"
FIRST_MONTH = "2025-11"  # the portal keeps ~13 months
MIN_COVERAGE = 0.9
MIN_MEAN_FLOW = (
    50.0  # vehicles / hour: drops closed or near-empty arcs, whose WQL is dominated by zeros
)
N_SERIES = 120
SEED = 0


def download(refresh: bool = False) -> None:
    """One parquet file per month (a single 27M-row export gets cut off); the current month is always refreshed."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC").strftime("%Y-%m")
    for m in pd.period_range(FIRST_MONTH, now, freq="M"):
        f = RAW_DIR / f"{m}.parquet"
        if f.exists() and not refresh and str(m) != now:
            continue
        a, b = m.start_time.strftime("%Y-%m-%d"), (m + 1).start_time.strftime("%Y-%m-%d")
        where = urllib.parse.quote(f"t_1h >= date'{a}' and t_1h < date'{b}'")
        req = urllib.request.Request(URL + where, headers={"User-Agent": "tinycast-research"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=1800) as r:
                    data = r.read()
                pd.read_parquet(io.BytesIO(data))  # raises on a truncated file
                f.write_bytes(data)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(30)
        print(f"{m}: {f.stat().st_size / 1e6:.1f} MB", flush=True)


def series_arrays() -> dict[str, tuple[pd.DatetimeIndex, np.ndarray]]:
    files = sorted(RAW_DIR.glob("*.parquet"))
    if not files:  # same signal as the other sources when the raw data is not downloaded (CI)
        raise FileNotFoundError(f"no Paris traffic parquet files in {RAW_DIR}")
    d = pd.concat([pd.read_parquet(f) for f in files]).dropna(subset=["q"])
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
