"""Typed configs loaded from YAML.

No Hydra: a config is a plain (frozen-ish) dataclass tree, and `load(path, Cls)` builds it
recursively from YAML, *failing on unknown keys* so a typo never silently falls back to a
default.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")

# Project-wide quantile grid (CLAUDE.md section 7).
QUANTILE_LEVELS: tuple[float, ...] = (
    0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99,
)  # fmt: skip
# Levels shared by every model (Toto 2.0 only emits these). Headline WQL uses them (ADR 0002).
CORE_LEVELS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


class ConfigError(ValueError):
    pass


def _build(tp: Any, value: Any, where: str) -> Any:
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise ConfigError(
                f"{where}: expected a mapping for {tp.__name__}, got {type(value).__name__}"
            )
        hints = typing.get_type_hints(tp)
        fields = {f.name: f for f in dataclasses.fields(tp)}
        unknown = set(value) - set(fields)
        if unknown:
            raise ConfigError(f"{where}: unknown keys {sorted(unknown)} for {tp.__name__}")
        kwargs = {k: _build(hints[k], v, f"{where}.{k}") for k, v in value.items()}
        missing = [
            n
            for n, f in fields.items()
            if n not in kwargs
            and f.default is dataclasses.MISSING
            and f.default_factory is dataclasses.MISSING
        ]
        if missing:
            raise ConfigError(f"{where}: missing required keys {missing} for {tp.__name__}")
        return tp(**kwargs)
    if origin in (types.UnionType, typing.Union):
        args = typing.get_args(tp)
        if value is None and type(None) in args:
            return None
        errors = []
        for a in (a for a in args if a is not type(None)):  # first type that accepts the value wins
            try:
                return _build(a, value, where)
            except ConfigError as e:
                errors.append(str(e))
        raise ConfigError(f"{where}: {value!r} matches none of {args}: {errors}")
    if origin in (list, tuple):
        args = typing.get_args(tp)
        inner = args[0] if args else Any
        items = [_build(inner, v, f"{where}[{i}]") for i, v in enumerate(value)]
        return tuple(items) if origin is tuple else items
    if origin is dict:
        _, vt = typing.get_args(tp)
        return {k: _build(vt, v, f"{where}.{k}") for k, v in value.items()}
    if tp is float and isinstance(value, int):
        return float(value)
    if tp in (int, float, str, bool) and not isinstance(value, tp):
        raise ConfigError(f"{where}: expected {tp.__name__}, got {value!r}")
    return value


def from_dict(cls: type[T], data: dict[str, Any], where: str = "config") -> T:
    return _build(cls, data, where)


def load(path: str | Path, cls: type[T]) -> T:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    return from_dict(cls, data, where=str(path))


def to_dict(cfg: Any) -> dict[str, Any]:
    return dataclasses.asdict(cfg)


# ---------------------------------------------------------------------------
# Config schemas
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class StudentConfig:
    arch: str = "patch_transformer"  # or "patch_transformer_mt" (one query token per output block, ADR 0008), "mlp"
    context_length: int = 512
    horizon: int = 64
    patch_size: int = 16
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    ff_mult: int = 4
    dropout: float = 0.1
    use_asinh: bool = True
    quantile_levels: tuple[float, ...] = QUANTILE_LEVELS
    out_patch_size: int = 16  # patch_transformer_mt: forecast steps decoded by each query token
    # patch_transformer_mt: a linear path from the last `recent` scaled values (and their mask) to a per-step offset
    # added to every quantile (keeps them ordered); zero-initialised, so 0 and a fresh model are the same. 2026-11-29:
    # the student trails its teacher most in the first forecast hours (results/fresh_tinker.json diagnostics).
    recent: int = 0
    # patch_transformer_ms (2026-12-04): the last `fine_len` steps in patches of `patch_size`, the older history in
    # patches of `coarse_patch`; 2048 = 512 fine (32 tokens) + 1536 coarse (24 tokens) instead of 128 tokens.
    fine_len: int = 512
    coarse_patch: int = 64
    # patch_transformer_mr (2026-12-04): any number of history segments, oldest first, as [length, patch] pairs summing
    # to context_length, e.g. [[1536, 64], [448, 16], [64, 4]]: finer patches near the end of the series.
    segments: list[list[int]] = dataclasses.field(default_factory=list)
    # Output segments (2026-12-04, C24), [length, block] pairs from the forecast start, e.g. [[16, 4], [48, 16]]: the first
    # 16 steps decoded by 4 query tokens of 4 steps, the rest by 3 of 16, each resolution with its own head. Empty = one
    # resolution (horizon / out_patch_size tokens), as before.
    out_segments: list[list[int]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class LossConfig:
    alpha: float = 0.0  # L = (1-alpha) L_gt + alpha L_kd
    kd: str = "pinball_teacher"  # pinball_teacher | quantile_huber
    horizon_weighting: str = "uniform"  # uniform | linear
    kd_levels: str = (
        "native"  # native: KD only on teacher's native levels; all: also extrapolated tails
    )


@dataclasses.dataclass
class DataConfig:
    suite: str = "synthetic"  # synthetic | fr_power | mix
    n_train_windows: int = 20000
    n_val_windows: int = 2000
    synthetic_share: float = 1.0
    seed: int = 0
    teacher: str | None = None  # name of a teacher cache, required when alpha > 0
    # Explicit input-source mix (overrides n_*_windows / synthetic_share when non-empty), e.g.
    # {multidomain: 30000}. val_mix: a validation set shared by all arms of a study (comparable selection).
    mix: dict[str, int] = dataclasses.field(default_factory=dict)
    val_mix: dict[str, int] = dataclasses.field(default_factory=dict)
    rollout_max_blocks: int = 3
    # Share of training samples whose history is randomly shortened: keep the last L steps, L log-uniform in
    # [64, context_length], the rest set to missing. Teaches a long-context student to cope with short series.
    random_truncate: float = 0.0
    # Share of TRAINING windows stored with a shorter history (cut before teacher labelling: consistent labels).
    var_context: float = 0.0
    # Corpus sources trained on the real future instead of teacher labels (e.g. [synth]: the generator's continuation is the
    # exact truth there). Implemented by replacing those windows' teacher quantiles with the future repeated on every level:
    # the teacher pinball loss then equals the ground-truth pinball loss for them (losses.kd_pinball_teacher).
    gt_sources: list[str] = dataclasses.field(default_factory=list)
    # Long-history study (2026-12-04): real windows need this share of the corpus context observed (0 = off), and
    # corpus_context (0 = the student's) lets a shorter-context student train on a longer corpus: it reads the last
    # context_length steps of the same windows, with the same teacher labels (a clean context-length control).
    min_history: float = 0.0
    corpus_context: int = 0


@dataclasses.dataclass
class OptimConfig:
    lr: float = 1e-3
    weight_decay: float = 0.05
    batch_size: int = 256
    max_steps: int = 2000
    warmup_steps: int = 100
    grad_clip: float = 1.0
    grad_accum: int = 1
    eval_every: int = 200
    patience: int = 5  # evals without val improvement before early stopping
    amp: bool = True  # only used on CUDA
    # Fine-tuning controls (Stage F). trainable: "all" | "head" (output head only) | "last" (head + last encoder layer +
    # final norm). l2sp: weight of sum((theta - theta_init)^2), the L2-SP anchor to the starting weights (Li et al. 2018).
    trainable: str = "all"
    l2sp: float = 0.0


@dataclasses.dataclass
class TrainConfig:
    name: str
    seed: int = 0
    device: str = "auto"
    student: StudentConfig = dataclasses.field(default_factory=StudentConfig)
    loss: LossConfig = dataclasses.field(default_factory=LossConfig)
    data: DataConfig = dataclasses.field(default_factory=DataConfig)
    optim: OptimConfig = dataclasses.field(default_factory=OptimConfig)
    wandb: bool = False


@dataclasses.dataclass
class ModelEntry:
    kind: str  # seasonal_naive | ets | toto | t0 | chronos2 | chronos3 | student | timestral
    name: str
    checkpoint: str | None = None
    batch_size: int = 32
    device: str = "cpu"
    season: int | str | list[int] = (
        "auto"  # baselines only; from the suite's sampling frequency when known
    )


@dataclasses.dataclass
class BenchConfig:
    suite: str
    horizon: int = 64
    context_length: int = 512
    seed: int = (
        1_000_000  # gallery seeds are disjoint from training seeds (< 1e6), see test_leakage
    )
    n_seeds: int = 1  # instances per shape (shapes suite); gallery shows the first
    # Baseline season from the data's sampling frequency (GIFT-Eval convention: hourly -> 24, daily -> 7...).
    # None = auto-detect from the context (used for synthetic shapes, which have no time unit).
    season: int | str | None = (
        None  # int, "freq" (per-series from the dataset's frequency), or None (auto)
    )
    models: list[ModelEntry] = dataclasses.field(default_factory=list)
    latency: bool = True
