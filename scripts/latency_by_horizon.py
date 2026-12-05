"""How long does each model take to forecast H steps? CPU latency for H in {64, 128, 256, 512}, context 512.

    uv run python scripts/latency_by_horizon.py [--models a,b] [--horizons 64,128]  -> results/latency_by_horizon.json

Two settings, both on this Mac's CPU (Apple M1 Pro), p50 over timed runs after a warm-up:
* `single`: one series, 1 thread: a single forecast on a modest machine (or the browser, which runs on one thread).
* `batch32`: 32 series at once, 8 threads: server-style throughput.
Each model produces H steps its own way, the way the benchmark calls it: Timestral, Toto, t0 and Chronos use their
own long decoding (in their packages); our student has a 64-step head, so it is rolled out block by block
(tinycast/models/rollout.py): `median` feeds back the median (one pass per block), `paths` feeds back 64 sample paths
per series, as the website does (web/src/lib/rollout.ts). The ONNX student gets the same thread count as torch models
(onnxruntime intra-op threads). Seasonal naive is the floor: copying the last day costs nothing.
Same synthetic input as tinycast/eval/latency.py (a noisy daily sine); latency does not depend on the values.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from tinycast.config import ModelEntry
from tinycast.eval.benchmark import ROOT
from tinycast.eval.latency import hardware
from tinycast.models import build_model
from tinycast.models.rollout import RolloutForecaster

SITE_ONNX = (
    "web/public/models/c1x_kd5m_3m.fp32.onnx"  # the published student (configs/eval/fresh_*.yaml)
)
SITE_INT8 = "web/public/models/c1x_kd5m_3m.int8.onnx"
MODELS = {
    "seasonal_naive": ModelEntry(kind="seasonal_naive", name="seasonal_naive", season=24),
    "student-site-onnx-fp32": ModelEntry(kind="student_onnx", name="student-site-onnx-fp32", checkpoint=SITE_ONNX),
    "student-site-onnx-fp32+paths": ModelEntry(kind="student_onnx", name="student-site-onnx-fp32", checkpoint=SITE_ONNX),
    "student-site-onnx-int8": ModelEntry(kind="student_onnx", name="student-site-onnx-int8", checkpoint=SITE_INT8),
    "timestral-5m": ModelEntry(kind="timestral", name="timestral-5m", checkpoint="mistralai/Timestral-5M"),
    "timestral-28m": ModelEntry(kind="timestral", name="timestral-28m", checkpoint="mistralai/Timestral-28M"),
    "timestral-209m": ModelEntry(kind="timestral", name="timestral-209m", checkpoint="mistralai/Timestral-209M"),
    "toto-2.0-4m": ModelEntry(kind="toto", name="toto-2.0-4m", checkpoint="Datadog/Toto-2.0-4m"),
    "toto-2.0-22m": ModelEntry(kind="toto", name="toto-2.0-22m", checkpoint="Datadog/Toto-2.0-22m"),
    "toto-2.0-313m": ModelEntry(kind="toto", name="toto-2.0-313m", checkpoint="Datadog/Toto-2.0-313m"),
    "t0-gamma": ModelEntry(kind="t0", name="t0-gamma", checkpoint="theforecastingcompany/t0-gamma"),
    "chronos-2-small": ModelEntry(kind="chronos2", name="chronos-2-small", checkpoint="autogluon/chronos-2-small"),
    "chronos-2": ModelEntry(kind="chronos2", name="chronos-2", checkpoint="amazon/chronos-2"),
    "chronos-bolt-tiny": ModelEntry(kind="chronos_bolt", name="chronos-bolt-tiny", checkpoint="amazon/chronos-bolt-tiny"),
}  # fmt: skip
HORIZONS = [64, 128, 256, 512]
SETTINGS = {"single": (1, 1), "batch32": (8, 32)}  # name: (threads, batch)
CONTEXT = 512


def build(key: str, threads: int):
    e = MODELS[key]
    if e.kind == "student_onnx":
        from tinycast.export.onnx import OnnxForecaster

        base = OnnxForecaster(e.checkpoint, name=e.name, threads=threads)
        mode = "paths" if key.endswith("+paths") else "median"
        return RolloutForecaster(base, key, mode=mode, n_paths=64)
    return build_model(e)


def time_it(model, x: np.ndarray, h: int, max_s: float, n_runs: int) -> dict:
    model.forecast(x, h)  # warm-up
    times, t_start = [], time.perf_counter()
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model.forecast(x, h)
        times.append((time.perf_counter() - t0) * 1e3)
        if time.perf_counter() - t_start > max_s and len(times) >= 3:
            break
    return {"p50_ms": float(np.median(times)), "n_runs": len(times)}


def main(keys: list[str], horizons: list[int], max_s: float, n_runs: int) -> None:
    out_p = ROOT / "results" / "latency_by_horizon.json"
    out = json.loads(out_p.read_text()) if out_p.exists() else {}
    out.update({"hardware": hardware(), "context_length": CONTEXT, "settings": {k: {"threads": t, "batch": b}
                for k, (t, b) in SETTINGS.items()}, "source": "scripts/latency_by_horizon.py"})  # fmt: skip
    models = out.setdefault("models", {})
    rng = np.random.default_rng(0)
    base = 10 + np.sin(np.arange(CONTEXT) * 2 * np.pi / 24)
    prev = torch.get_num_threads()
    try:
        for key in keys:
            res = models.setdefault(key, {})
            for sname, (th, bs) in SETTINGS.items():
                torch.set_num_threads(th)
                model = build(key, th)
                x = (base[None] + rng.normal(0, 0.1, (bs, CONTEXT))).astype(np.float32)
                for h in horizons:
                    try:
                        r = time_it(model, x, h, max_s, n_runs)
                    except (
                        Exception
                    ) as err:  # recorded, not hidden: some models may refuse a horizon
                        r = {"error": f"{type(err).__name__}: {err}"[:200]}
                    res.setdefault(sname, {})[str(h)] = r
                    print(
                        f"{key:30s} {sname:8s} H={h:4d} {r.get('p50_ms', r.get('error'))}",
                        flush=True,
                    )
                    out_p.write_text(json.dumps(out, indent=1))
                del model
    finally:
        torch.set_num_threads(prev)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--horizons", default=",".join(map(str, HORIZONS)))
    ap.add_argument("--max-seconds", type=float, default=3.0)
    ap.add_argument("--n-runs", type=int, default=20)
    a = ap.parse_args()
    main(a.models.split(","), [int(h) for h in a.horizons.split(",")], a.max_seconds, a.n_runs)
