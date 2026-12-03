"""Wikipedia hourly page views per language edition and access method (Wikimedia Pageviews API, CC0).

Source: https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/{project}/{access}/user/hourly/{start}/{end}
(agent "user": human traffic as classified by Wikimedia; automated traffic excluded). Timestamps UTC.

Series: the 30 editions below x {desktop, mobile-web} = 60 series. The list (large editions spread over time zones)
was fixed before any model was scored on it. A strong daily and weekly rhythm, peaking at each language's local hours,
with news-driven spikes; almost no weather effect.

    uv run python -m tinycast.data.sources.wikipedia   # download (refresh)
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from tinycast.data.sources.rte_eco2mix import ROOT

EDITIONS = ("en", "de", "fr", "es", "ja", "ru", "it", "zh", "pt", "pl", "nl", "ar", "fa", "id", "ko", "tr", "vi", "uk",
            "he", "sv", "cs", "hu", "fi", "th", "ro", "el", "da", "no", "hi", "bn")  # fmt: skip
ACCESS = ("desktop", "mobile-web")
START = "2025090100"  # a year of history before splits.fresh_start, plus a full 512-step context
API = "https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/{p}.wikipedia/{a}/user/hourly/{s}/{e}"
RAW = ROOT / "data" / "raw" / "wikipedia"


def download(end: str | None = None, refresh: bool = False) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    end = end or pd.Timestamp.now(tz="UTC").floor("D").strftime("%Y%m%d00")
    for p in EDITIONS:
        for a in ACCESS:
            f = RAW / f"{p}_{a}.json"
            if f.exists() and not refresh:
                continue
            req = urllib.request.Request(
                API.format(p=p, a=a, s=START, e=end), headers={"User-Agent": "tinycast-research"}
            )
            for attempt in range(6):
                try:
                    with urllib.request.urlopen(req, timeout=120) as r:
                        f.write_bytes(r.read())
                    break
                except urllib.error.HTTPError as e:
                    if e.code != 429 or attempt == 5:
                        raise
                    time.sleep(10 * 2**attempt)  # rate limited: back off
            time.sleep(2.0)  # be gentle with the public API


def series_arrays() -> dict[str, tuple[pd.DatetimeIndex, np.ndarray]]:
    out = {}
    for p in EDITIONS:
        for a in ACCESS:
            items = json.loads((RAW / f"{p}_{a}.json").read_text())["items"]
            s = pd.Series(
                [float(i["views"]) for i in items],
                index=pd.to_datetime([i["timestamp"] for i in items], format="%Y%m%d%H", utc=True),
            )
            grid = pd.date_range(s.index.min(), s.index.max(), freq="h", tz="UTC")
            out[f"wiki:{p}:{a}"] = (grid, s.reindex(grid).to_numpy(dtype=np.float32))
    return dict(sorted(out.items()))


if __name__ == "__main__":
    download()
    s = series_arrays()
    g = next(iter(s.values()))[0]
    print(
        f"{len(s)} series, {g[0]} -> {g[-1]}, observed {np.mean([np.isfinite(v).mean() for _, v in s.values()]):.3f}"
    )
