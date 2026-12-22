"""Chronos-3 as a TEACHER: label a training corpus, then pack the labels into the standard teacher cache (2026-12-20).

Chronos-3 needs chronos-forecasting==3.0.0, kept in .venv-chronos3 (the main env pins 2.3.2), so the cache is built in
two steps instead of through tinycast.data.cache.cache_teacher_on_corpus:
    .venv-chronos3/bin/python scripts/chronos3_cache.py label <corpus_key> [size]
        -> runs/chronos3_labels/chronos-3-<size>/<corpus_key>/shard_XXXXX.npy  (float32 (n, 13, 64)), resumable
    uv run python scripts/chronos3_cache.py pack <corpus_key> [size]
        -> data/cache/chronos-3-<size>/<corpus_key>/  (same format and checks as every other teacher cache)
Protocol identical to the comparator runs (scripts/chronos3_forecast.py): 512-step contexts with the corpus' left NaN
padding stripped, one series at a time (cross_learning=False), our 13 levels taken from its native grid (0.01 and 0.99
included: full tails, unlike Toto). Windows whose output is non-finite (float32 overflow inside the model on values
~1e18) are re-run divided by a power of 10 and multiplied back, logged in rescaled.jsonl; still non-finite -> raise. Shards of 4096 windows, the cache's shard size, so shard i maps to cache shard i.
Licence: Apache-2.0 (model cards and package), approved as a teacher by the owner on 2026-12-20. Released after
splits.fresh_start: students it teaches carry its * on fresh suites.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHARD = 4096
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


def out_dir(size: str, key: str) -> Path:
    return ROOT / "runs" / "chronos3_labels" / f"chronos-3-{size}" / key


def label(key: str, size: str) -> None:
    import importlib.metadata as md

    import torch
    from chronos import Chronos3Pipeline

    torch.set_num_threads(8)
    ctx = np.load(ROOT / "data" / "processed" / f"corpus_train_{key}.npz", mmap_mode="r")["context"]
    d = out_dir(size, key)
    d.mkdir(parents=True, exist_ok=True)
    p = Chronos3Pipeline.from_pretrained(f"amazon/chronos-3-{size}", device_map="cpu")
    (d / "meta.json").write_text(json.dumps({
        "teacher": f"chronos-3-{size}", "checkpoint": f"amazon/chronos-3-{size}",
        "package": f"chronos-forecasting=={md.version('chronos-forecasting')}", "levels": LEVELS,
        "native_levels": LEVELS, "native_quantile_grid": [float(q) for q in getattr(p.model.config, "quantiles", [])],
        "options": {"cross_learning": False, "context": "corpus contexts (512 steps), left NaN padding stripped"},
        "n_windows": int(len(ctx)), "shard_size": SHARD}, indent=1))  # fmt: skip
    n_shards = int(np.ceil(len(ctx) / SHARD))
    t0, done = time.time(), 0
    for s in range(n_shards):
        f = d / f"shard_{s:05d}.npy"
        if f.exists():
            continue
        rows = np.asarray(ctx[s * SHARD : (s + 1) * SHARD], dtype=np.float32)
        inputs = []
        for r in rows:
            fin = np.isfinite(r)
            if not fin.any():
                raise ValueError(
                    f"shard {s}: a context with no observed value"
                )  # never a silent zero fallback
            inputs.append(r[int(np.argmax(fin)) :])
        qs = []
        for i in range(0, len(inputs), 256):
            q, _ = p.predict_quantiles(inputs[i : i + 256], prediction_length=64, quantile_levels=LEVELS,
                                       cross_learning=False, batch_size=256)  # fmt: skip
            qs += [qq.squeeze(0).numpy().T if qq.ndim == 3 else qq.numpy().T for qq in q]
        Q = np.stack(qs).astype(np.float64)
        # Chronos-3 overflows float32 inside on huge-magnitude windows (~1e18, some multidomain_v2 series; 6 of shard
        # 60's 4096, 2026-12-20). Those rows only: forecast x / 10^k, multiply back by 10^k; every one is logged.
        bad = np.where(~np.isfinite(Q).all(axis=(1, 2)))[0]
        if len(bad):
            k = [int(np.floor(np.log10(np.nanmax(np.abs(inputs[b]))))) for b in bad]
            q2, _ = p.predict_quantiles([inputs[b] / 10.0**kk for b, kk in zip(bad, k, strict=True)], prediction_length=64,
                                        quantile_levels=LEVELS, cross_learning=False, batch_size=256)  # fmt: skip
            for b, kk, qq in zip(bad, k, q2, strict=True):
                Q[b] = (qq.squeeze(0).numpy().T if qq.ndim == 3 else qq.numpy().T).astype(
                    np.float64
                ) * 10.0**kk
            with open(d / "rescaled.jsonl", "a") as fh:
                for b, kk in zip(bad, k, strict=True):
                    fh.write(
                        json.dumps(
                            {
                                "shard": s,
                                "row": int(b),
                                "power10": kk,
                                "finite": bool(np.isfinite(Q[b]).all()),
                            }
                        )
                        + "\n"
                    )
            print(f"shard {s}: {len(bad)} windows rescaled by 10^k (rescaled.jsonl)", flush=True)
        Q = Q.astype(np.float32)
        if Q.shape != (len(rows), len(LEVELS), 64) or not np.isfinite(Q).all():
            raise ValueError(f"shard {s}: bad output {Q.shape}, finite {np.isfinite(Q).all()}")
        np.save(d / f"shard_{s:05d}.tmp.npy", Q)
        (d / f"shard_{s:05d}.tmp.npy").rename(f)  # atomic: a killed run never leaves half a shard
        done += len(rows)
        el = time.time() - t0
        print(f"shard {s + 1}/{n_shards}  {done / el:.1f} windows/s  eta {(len(ctx) - (s + 1) * SHARD) / (done / el) / 3600:.1f} h", flush=True)  # fmt: skip


def pack(key: str, size: str) -> None:
    from tinycast.data.cache import write_cache
    from tinycast.eval.benchmark import git_sha

    d = out_dir(size, key)
    meta = json.loads((d / "meta.json").read_text())
    z = np.load(ROOT / "data" / "processed" / f"corpus_train_{key}.npz", mmap_mode="r")
    ids, ctx = (
        z["ids"],
        z["context"],
    )  # contexts are only sliced for their length: labels come from the shards
    n_shards = int(np.ceil(len(ids) / SHARD))
    missing = [s for s in range(n_shards) if not (d / f"shard_{s:05d}.npy").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} label shards missing (first: {missing[0]})")
    state = {"s": 0}

    def forecast_fn(
        c: np.ndarray,
    ) -> np.ndarray:  # write_cache asks for shards in order, SHARD windows each
        q = np.load(d / f"shard_{state['s']:05d}.npy")
        if len(q) != len(c):
            raise ValueError(f"shard {state['s']}: {len(q)} labels for {len(c)} windows")
        state["s"] += 1
        return q

    man = {
        k: meta[k]
        for k in ("teacher", "checkpoint", "package", "levels", "native_levels", "options")
    }
    write_cache(meta["teacher"], key, ids, ctx, forecast_fn, {**man, "horizon": 64, "context_length": 512,
                "corpus_key": key, "device": "cpu", "git_sha": git_sha()}, shard_size=SHARD)  # fmt: skip
    print(f"packed {len(ids)} windows into data/cache/{meta['teacher']}/{key}")


if __name__ == "__main__":
    mode, key = sys.argv[1], sys.argv[2]
    size = sys.argv[3] if len(sys.argv) > 3 else "tiny"
    {"label": label, "pack": pack}[mode](key, size)
