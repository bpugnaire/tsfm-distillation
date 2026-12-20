"""Teacher-output cache: sharded parquet, resumable, integrity-checked.

Layout: data/cache/<teacher>/<corpus_key>/
    manifest.json                     teacher, checkpoint, package version, levels, config hash, shards
    shard_00000.parquet ...           window_id (str), q (fixed-size binary: float16 (K, H) row-major)

float16 quantiles: 13 x 64 x 2 bytes = 1.66 kB per window -> 300k windows ~ 500 MB per teacher.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tinycast.config import QUANTILE_LEVELS

ROOT = Path(__file__).resolve().parents[2]


def cache_dir(teacher: str, corpus_key: str) -> Path:
    return ROOT / "data" / "cache" / teacher / corpus_key


ENCODING = "scaled_f16_v2"


def _encode(q: np.ndarray) -> list[bytes]:
    """Per window: float32 (loc, scale) + float16 of (q - loc) / scale, which lies in [-1, 1].

    v1 stored raw float16, which overflows above 65504 (FRED-MD, rideshare...): 3-5% of real-data labels became inf
    in Stage A (journal 2026-11-13). Normalising per window keeps float16's size with a range-relative precision.
    """
    q = q.astype(np.float64)
    loc = np.median(q.reshape(len(q), -1), axis=1)
    scale = np.abs(q - loc[:, None, None]).reshape(len(q), -1).max(axis=1)
    scale = np.where(scale > 0, scale, 1.0)
    z = ((q - loc[:, None, None]) / scale[:, None, None]).astype(np.float16)
    head = np.stack([loc, scale], axis=1).astype(np.float32)
    return [head[i].tobytes() + z[i].tobytes() for i in range(len(q))]


def _decode(blobs, K: int, H: int) -> np.ndarray:
    out = np.empty((len(blobs), K, H), dtype=np.float32)
    for i, b in enumerate(blobs):
        loc, scale = np.frombuffer(b[:8], dtype=np.float32)
        out[i] = (
            np.frombuffer(b[8:], dtype=np.float16).reshape(K, H).astype(np.float32) * scale + loc
        )
    return out


def ids_fingerprint(ids: np.ndarray) -> str:
    """Hash of the window ids, in order: a cache is only valid for exactly this corpus content."""
    import hashlib

    return hashlib.sha1("\n".join(map(str, ids)).encode()).hexdigest()[:16]


class GuardedMPS:
    """Teacher on Apple MPS, with any sub-batch whose output is non-finite recomputed on CPU.

    Opt-in (`device: mps_guarded`) after measuring that MPS and CPU agree on the corpus (runs/mps_check.py, journal
    2026-11-16). The number of CPU fallbacks is logged; the agreement check is stored in the cache manifest.
    """

    def __init__(self, entry, sub: int = 64):
        import dataclasses

        from tinycast.models import build_model

        self.mps = build_model(dataclasses.replace(entry, device="mps"))
        self._cpu_entry = dataclasses.replace(entry, device="cpu")
        self._cpu = None
        self.sub = sub
        self.native_levels = self.mps.native_levels
        self.fallback_rows = 0
        self.check = None

    def _cpu_model(self):
        if self._cpu is None:
            from tinycast.models import build_model

            self._cpu = build_model(self._cpu_entry)
        return self._cpu

    @staticmethod
    def low_information(context: np.ndarray, min_distinct: int = 64) -> np.ndarray:
        """Rows with few distinct values (counts, intermittent, near-constant): where MPS and CPU disagree
        (Toto-313m: 3/1024 windows off by > 10%, all with 9-16 distinct values)."""
        return np.array([len(np.unique(r[np.isfinite(r)])) < min_distinct for r in context])

    def forecast(self, context, horizon):
        cpu_rows = self.low_information(context)
        out = np.empty((len(context), len(QUANTILE_LEVELS), horizon), dtype=np.float32)
        if cpu_rows.any():
            out[cpu_rows] = self._cpu_model().forecast(context[cpu_rows], horizon)
            self.fallback_rows += int(cpu_rows.sum())
        rows = np.where(~cpu_rows)[0]
        for i in range(0, len(rows), self.sub):
            r = rows[i : i + self.sub]
            try:
                q = self.mps.forecast(context[r], horizon)
                if not np.isfinite(q).all():
                    raise ValueError("non-finite")
            except ValueError:
                q = self._cpu_model().forecast(context[r], horizon)
                self.fallback_rows += len(r)
            out[r] = q
        if self.check is None and len(rows):  # agreement on MPS rows, stored in the manifest
            r = rows[: self.sub]
            a, b = out[r], self._cpu_model().forecast(context[r], horizon)
            x = context[r]
            rel = np.abs(a - b) / (np.abs(b).mean(axis=(1, 2), keepdims=True) + 1e-6)
            self.check = {
                "n": len(x),
                "median_rel_diff": float(np.median(rel)),
                "max_rel_diff": float(rel.max()),
            }
        return out


def write_cache(
    teacher: str,
    corpus_key: str,
    ids: np.ndarray,
    contexts: np.ndarray,
    forecast_fn: Callable[[np.ndarray], np.ndarray],
    meta: dict,
    shard_size: int = 4096,
    log: Callable[[str], None] = print,
) -> Path:
    """Run `forecast_fn` (contexts -> (n, K, H)) shard by shard, skipping completed shards."""
    d = cache_dir(teacher, corpus_key)
    d.mkdir(parents=True, exist_ok=True)
    man_path = d / "manifest.json"
    meta = {**meta, "ids_sha": ids_fingerprint(ids), "encoding": ENCODING}
    man = json.loads(man_path.read_text()) if man_path.exists() else {**meta, "shards": {}}
    if man_path.exists():
        for k in ("checkpoint", "levels", "horizon", "ids_sha", "encoding"):
            if man.get(k) != meta.get(k):
                raise ValueError(
                    f"cache {d} was built with a different {k}: {man.get(k)} != {meta.get(k)}"
                )
    n_shards = int(np.ceil(len(ids) / shard_size))
    t_start = time.time()
    done_now = 0
    for s in range(n_shards):
        name = f"shard_{s:05d}.parquet"
        if name in man["shards"] and (d / name).exists():
            continue
        sl = slice(s * shard_size, min((s + 1) * shard_size, len(ids)))
        q = forecast_fn(contexts[sl])
        if not np.isfinite(q).all():
            raise ValueError(f"non-finite teacher output in shard {s}")
        table = pa.table(
            {"window_id": pa.array(ids[sl].tolist()), "q": pa.array(_encode(q), pa.binary())}
        )
        pq.write_table(table, d / name)
        man["shards"][name] = int(sl.stop - sl.start)
        man_path.write_text(json.dumps(man, indent=1))
        done_now += sl.stop - sl.start
        rate = done_now / (time.time() - t_start)
        log(f"[{teacher}] shard {s + 1}/{n_shards}  {rate:.1f} windows/s")
    return d


def ensemble_cache_name(members: list[str]) -> str:
    return "ensemble-" + "+".join(members)


def build_ensemble_cache(
    members: list[str], corpus_key: str, log: Callable[[str], None] = print
) -> Path:
    """Mean of several teachers' caches, written as one cache, shard by shard.

    Reading every member in full and stacking them needs ~4x one cache in RAM (1M windows x 3 teachers: > 20 GB; it
    froze a 16 GB Mac into a watchdog panic on 2026-11-16). Streaming keeps one shard per member in memory.
    """
    name = ensemble_cache_name(members)
    out = cache_dir(name, corpus_key)
    mans = [json.loads((cache_dir(m, corpus_key) / "manifest.json").read_text()) for m in members]
    for k in ("levels", "horizon", "ids_sha", "encoding", "shards"):
        if any(m.get(k) != mans[0].get(k) for m in mans):
            raise ValueError(f"ensemble members differ in {k}: cannot combine {members}")
    man_path = out / "manifest.json"
    if man_path.exists() and json.loads(man_path.read_text()).get("shards") == mans[0]["shards"]:
        log(f"[{name}] cache complete: {out}")
        return out
    out.mkdir(parents=True, exist_ok=True)
    K, H = len(mans[0]["levels"]), mans[0]["horizon"]
    for shard in sorted(mans[0]["shards"]):
        tables = [pq.read_table(cache_dir(m, corpus_key) / shard) for m in members]
        ids = tables[0]["window_id"].to_numpy(zero_copy_only=False)
        if any(
            not np.array_equal(t["window_id"].to_numpy(zero_copy_only=False), ids)
            for t in tables[1:]
        ):
            raise ValueError(f"window ids differ in {shard}")
        q = np.mean([_decode(t["q"].to_pylist(), K, H).astype(np.float32) for t in tables], axis=0)
        pq.write_table(
            pa.table({"window_id": pa.array(ids.tolist()), "q": pa.array(_encode(q), pa.binary())}),
            out / shard,
        )
    man = {
        "teacher": name, "members": members, "combination": "mean of quantiles", "checkpoint": "+".join(m.get("checkpoint", "") for m in mans),
        "levels": mans[0]["levels"], "horizon": H, "ids_sha": mans[0]["ids_sha"], "encoding": mans[0]["encoding"],
        "native_levels": sorted(set.intersection(*(set(m["native_levels"]) for m in mans))), "shards": mans[0]["shards"],
    }  # fmt: skip
    man_path.write_text(json.dumps(man, indent=1))
    log(f"[{name}] built from {len(members)} caches: {out}")
    return out


def read_cache(
    teacher: str, corpus_key: str, ids: np.ndarray | None = None
) -> tuple[np.ndarray, dict]:
    """Return (q float32 aligned to `ids`, manifest). Raises if any id is missing."""
    d = cache_dir(teacher, corpus_key)
    man = json.loads((d / "manifest.json").read_text())
    K, H = len(man["levels"]), man["horizon"]
    tables = [pq.read_table(d / name) for name in sorted(man["shards"])]
    wid = np.concatenate([t["window_id"].to_numpy(zero_copy_only=False) for t in tables])
    q = np.concatenate([_decode(t["q"].to_pylist(), K, H) for t in tables]).astype(np.float32)
    if ids is None:
        return q, man
    pos = {w: i for i, w in enumerate(wid)}
    missing = [w for w in ids if w not in pos]
    if missing:
        raise KeyError(f"{len(missing)} windows missing from cache {d} (e.g. {missing[0]})")
    return q[[pos[w] for w in ids]], man


def check_cache(teacher: str, corpus_key: str, expected_n: int) -> dict:
    """Integrity check, shard by shard (a 3M-window cache is ~10 GB as float32: never load it whole)."""
    d = cache_dir(teacher, corpus_key)
    man = json.loads((d / "manifest.json").read_text())
    K, H = len(man["levels"]), man["horizon"]
    n = nan = 0
    nonmono = 0.0
    for name in sorted(man["shards"]):
        q = _decode(pq.read_table(d / name)["q"].to_pylist(), K, H)
        n += len(q)
        nan += int(
            (~np.isfinite(q)).sum()
        )  # NaN *and* inf (v1 only checked NaN and missed overflows)
        nonmono += float((np.diff(q, axis=1) < -1e-3).sum())
    report = {
        "n": n,
        "expected": expected_n,
        "nan": nan,
        "non_monotone_frac": nonmono / max(1, n * (K - 1) * H),
    }
    if report["n"] != expected_n or report["nan"]:
        raise ValueError(f"cache integrity failed: {report}")
    return report


def read_cache_mmap(teacher: str, corpus_key: str, ids: np.ndarray) -> tuple[np.ndarray, dict]:
    """Teacher quantiles aligned to `ids`, as a read-only float32 memmap built once next to the cache (decoded shard
    by shard). For corpora whose labels do not fit in RAM; same values as read_cache."""
    d = cache_dir(teacher, corpus_key)
    man = json.loads((d / "manifest.json").read_text())
    K, H = len(man["levels"]), man["horizon"]
    out = d / f"aligned_{ids_fingerprint(ids)}.npy"
    if not out.exists():
        tmp = out.with_suffix(".partial.npy")
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(ids), K, H))
        pos = {w: i for i, w in enumerate(ids)}
        seen = 0
        for name in sorted(man["shards"]):
            t = pq.read_table(d / name)
            wid = t["window_id"].to_numpy(zero_copy_only=False)
            rows = np.array([pos[w] for w in wid])
            mm[rows] = _decode(t["q"].to_pylist(), K, H).astype(np.float32)
            seen += len(wid)
        if seen != len(ids):
            raise KeyError(f"{len(ids) - seen} windows missing from cache {d}")
        mm.flush()
        del mm
        tmp.rename(out)
    return np.load(out, mmap_mode="r"), man


def cache_teacher_on_corpus(entry, spec, corpus, log: Callable[[str], None] = print) -> Path:
    """Run teacher `entry` (a ModelEntry) over `corpus` (built from CorpusSpec `spec`); resumable."""
    import importlib.metadata as md

    from tinycast.config import QUANTILE_LEVELS
    from tinycast.eval.benchmark import git_sha
    from tinycast.models import build_model

    pkg = {
        "toto": "toto-2",
        "t0": "tfc-t0",
        "chronos2": "chronos-forecasting",
        "timestral": "timestral",
        "chronos3": "chronos-forecasting",  # labels built by scripts/chronos3_cache.py (own env); cache must be complete
    }[entry.kind]
    d = cache_dir(entry.name, spec.key())
    man = d / "manifest.json"
    if (
        man.exists()
        and json.loads(man.read_text()).get("encoding") == ENCODING
        and json.loads(man.read_text()).get("ids_sha") == ids_fingerprint(corpus.ids)
        and sum(json.loads(man.read_text())["shards"].values()) == len(corpus.ids)
    ):
        log(f"[{entry.name}] cache complete: {d}")
        return d
    import os

    import torch

    if entry.device == "auto" and os.environ.get("TINYCAST_CACHE_DEVICE") == "mps_guarded":
        entry.device = "mps_guarded"  # opt-in per run (Stage C3): MPS + CPU for low-information / non-finite rows
    if entry.device == "auto":
        # CPU (or CUDA), never Apple MPS: Toto-2.0-313m returns non-finite quantiles on MPS for a constant context
        # (CPU is fine; Stage B, 2026-11-13), and the benchmarks ran every teacher on CPU: labels = the measured teacher.
        entry.device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GuardedMPS(entry) if entry.device == "mps_guarded" else build_model(entry)
    meta = {
        "teacher": entry.name,
        "checkpoint": entry.checkpoint,
        "package": f"{pkg}=={md.version(pkg)}",
        "levels": list(QUANTILE_LEVELS),
        "native_levels": list(model.native_levels),
        "horizon": spec.horizon,
        "context_length": spec.context_length,
        "corpus_key": spec.key(),
        "device": entry.device,
        "git_sha": git_sha(),
    }
    out = write_cache(
        entry.name,
        spec.key(),
        corpus.ids,
        corpus.context,
        lambda c: model.forecast(c, spec.horizon),
        meta,
        log=log,
    )
    if isinstance(model, GuardedMPS):  # record how the labels were produced
        man_path = out / "manifest.json"
        man = json.loads(man_path.read_text())
        man["mps_guard"] = {
            "check_first_batch": model.check,
            "cpu_rows_this_run": model.fallback_rows,
        }
        man_path.write_text(json.dumps(man, indent=1))
        log(f"[{entry.name}] MPS guard: {model.fallback_rows} rows on CPU, check {model.check}")
    log(str(check_cache(entry.name, spec.key(), len(corpus.ids))))
    return out
