"""Chronos-3 (Amazon, Apache-2.0, released 2026-12-04/05) on our suites, as a comparator only.

Step 1, main env: write the exact contexts of each suite
    uv run python scripts/chronos3_forecast.py dump
Step 2, Chronos-3 env (chronos-forecasting==3.0.0 in .venv-chronos3, kept apart from the main env's 2.3.2):
    .venv-chronos3/bin/python scripts/chronos3_forecast.py run
-> results/external/chronos3/chronos-3-<size>/<suite>.npz (context, quantiles (N, 13, 64), ids) + <suite>.json, read by
   tinycast.models.precomputed (benchmark kind "precomputed").

Protocol, as for every other model: 512 steps of history (the suite contexts), one series at a time
(cross_learning=False: the package default shares information across the series of a batch), our 13 levels taken from its
103 native quantile levels (no interpolation). Other inference options as released (symmetric averaging, context
upsampling, clipping, integer snapping). Windows whose history is entirely missing would get the package's zero fallback:
counted in the json, never silent.
CAVEAT: released after our fresh test periods (fresh_start 2026-10-15): its training data may include them. Its scores on
fresh_* suites are flagged accordingly and it is NOT in splits.yaml model_releases (the leakage test would rightly fail).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DUMP = ROOT / "runs" / "suite_dump"
OUT = ROOT / "results" / "external" / "chronos3"
SUITES = ["shapes", "multidomain_test", "fresh_fr_power", "fresh_fr_solar", "fresh_fr_wind", "fresh_paris_bike",
          "fresh_mel_ped", "fresh_paris_traffic", "fresh_wiki", "fresh_fr_river"]  # fmt: skip
SIZES = ["tiny", "mini", "small", "base"]
LEVELS = [
    0.01,
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
    0.99,
]  # tinycast.config.QUANTILE_LEVELS


def dump() -> None:
    from tinycast.config import BenchConfig, load
    from tinycast.eval.benchmark import load_suite

    DUMP.mkdir(parents=True, exist_ok=True)
    for s in SUITES:
        cfg = load(ROOT / "configs" / "eval" / f"{s}.yaml", BenchConfig)
        su = load_suite(cfg.suite, cfg)
        np.savez(DUMP / f"{s}.npz", context=su.context.astype(np.float32), ids=np.array(su.ids))
        print(s, su.context.shape, flush=True)


def run() -> None:
    import importlib.metadata as md

    import torch
    from chronos import Chronos3Pipeline

    for size in SIZES:
        name = f"amazon/chronos-3-{size}"
        p = Chronos3Pipeline.from_pretrained(name, device_map="cpu")
        n_params = sum(x.numel() for x in p.model.parameters())
        native = (
            [float(q) for q in p.model.config.quantiles]
            if hasattr(p.model.config, "quantiles")
            else None
        )
        out = OUT / f"chronos-3-{size}"
        out.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(1)  # latency on one thread, batch 1, as tinycast/eval/latency.py
        x1 = [np.sin(np.arange(512) / 24 * 2 * np.pi).astype(np.float32) + 5]
        p.predict_quantiles(x1, prediction_length=64, quantile_levels=LEVELS, cross_learning=False)
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            p.predict_quantiles(
                x1, prediction_length=64, quantile_levels=LEVELS, cross_learning=False
            )
            ts.append((time.perf_counter() - t0) * 1000)
        torch.set_num_threads(8)
        for s in SUITES:
            d = np.load(DUMP / f"{s}.npz")
            ctx = d["context"]
            empty = int((~np.isfinite(ctx).any(axis=1)).sum())
            inputs = []
            for row in ctx:
                first = int(np.argmax(np.isfinite(row))) if np.isfinite(row).any() else len(row) - 1
                inputs.append(
                    row[first:]
                )  # strip the suite's left NaN padding; inner gaps stay NaN
            t0 = time.time()
            qs = []
            for i in range(0, len(inputs), 256):
                q, _ = p.predict_quantiles(inputs[i : i + 256], prediction_length=64, quantile_levels=LEVELS,
                                           cross_learning=False, batch_size=256)  # fmt: skip
                qs += [
                    qq.squeeze(0).numpy().T if qq.ndim == 3 else qq.numpy().T for qq in q
                ]  # -> (13, 64)
            Q = np.stack(qs).astype(np.float32)
            if not np.isfinite(Q).all():
                raise ValueError(f"{name} {s}: non-finite quantiles")
            np.savez(out / f"{s}.npz", context=ctx, quantiles=Q, ids=d["ids"])
            (out / f"{s}.json").write_text(json.dumps({
                "model": f"chronos-3-{size}", "hf_repo": name, "n_params": int(n_params), "native_levels": LEVELS,
                "native_quantile_grid": native, "package": f"chronos-forecasting=={md.version('chronos-forecasting')}",
                "options": {"cross_learning": False, "context": "suite contexts (512 steps)", "others": "package defaults"},
                "empty_context_rows": empty, "released": "2026-12-04/05 (after fresh_start: may have seen fresh test periods)",
                "latency": {"threads1_batch1": {"p50_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)), "n_runs": 20}},
                "wall_seconds_suite": round(time.time() - t0, 1)}, indent=1))  # fmt: skip
            print(
                f"{name} {s}: {Q.shape} in {time.time() - t0:.0f}s (empty histories: {empty})",
                flush=True,
            )


if __name__ == "__main__":
    {"dump": dump, "run": run}[sys.argv[1]]()
