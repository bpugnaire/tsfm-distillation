# Teacher / comparator APIs (verified against installed sources, 2026-11-12)

All installed together in one Python 3.12 env (`uv sync --extra teachers`).

## Toto 2.0 — `toto-2==2.0.0`
- Install: `toto-2` (the HF card says `pip install toto-models`, a meta-package that requires `toto-2`).
  **Not** `toto-ts` — that is Toto 1.0 (pins numpy 1.26.4 / huggingface-hub<1).
- Import: `from toto2 import Toto2Model`; `Toto2Model.from_pretrained("Datadog/Toto-2.0-{4m,22m,313m,1B,2.5B}")`.
- Call: `model.forecast({"target": (B,V,T), "target_mask": bool (B,V,T), "series_ids": long (B,V)}, horizon, has_missing_values=...)`.
- Output: `(9, B, V, H)` quantiles at fixed knots **0.1…0.9**. `QuantileKnotsOutputHead.forward(x, q=None)` ignores `q`:
  no arbitrary levels, **no samples**. Quantiles are sorted internally (`.sort(dim=0)`).
- Internal scaler: causal patched std scaler + `asinh`. Decoding: next-patch, block decoding with median feedback for long horizons.
- **Our conversion:** 0.1…0.9 native; 0.01/0.05/0.95/0.99 by IQF exponential tails (Park et al. 2021), the same rule t0 uses
  (`tinycast/models/base.py::extend_tails_exponential`). Flagged via `native_levels`; KD can mask these levels.
- Deps gotchas: imports gluonts → lightning → `pkg_resources` ⇒ pin `setuptools<81`.

## t0 — `tfc-t0[torch]==0.6.1`
- Import name is **`t0`**: `from t0 import T0Forecaster`; `T0Forecaster.from_pretrained("theforecastingcompany/t0-gamma")`.
- Checkpoints: t0-alpha (102M, 2026-06-09), t0-beta (256M, 2026-09-16), **t0-gamma** (256M, 2026-10-12). Not gated.
- Call: `model.predict(np.ndarray (B,T), horizon, quantile_levels=...)` → `Forecast` with `.quantiles` `(B, H, Q)`; NaN = missing.
- Native: 21 levels 0.01, 0.05, 0.1, 0.15 … 0.95, 0.99 → **our 13 levels are all native**. Off-grid levels are interpolated;
  beyond 0.01/0.99 IQF exponential tails.
- Post-processing heuristics (`symmetric_averaging`, `clip_nonnegative`, `snap_integers`, `trim_leading_missing`) are OFF by default;
  the authors recommend enabling them. **We keep them off** (raw model, comparable with the others). Worth an ablation.
- Deps gotcha: annotations like `Float[ArrayT, ...]` with a TypeVar need **jaxtyping ≥ 0.3** (0.2.29 raises at import).

## Chronos-2 — `chronos-forecasting==2.3.2` (comparator only)
- `from chronos import Chronos2Pipeline`; `Chronos2Pipeline.from_pretrained("amazon/chronos-2" | "autogluon/chronos-2-small")`.
- `predict_quantiles(tensor (B,1,T), prediction_length, quantile_levels)` → list of `(V, H, Q)`.
- Trained levels: small = our 13 levels exactly; base = 21 levels (0.01…0.99). **Requests outside the trained range are
  clamped to the edge with only a log warning** — we only request trained levels.
- **Raw quantiles cross** on 0.4% (small) / 1.6% (base) of gallery cells (worst: 3.3% of the quantile span). We sort them
  (monotone rearrangement; never increases pinball loss) and record the rate in each result's `fallbacks`.

## Timestral (comparator) — `timestral` from GitHub, pinned commit a534bdb
- Install: `git+https://github.com/mistralai/timestral.git@<sha>` (not on PyPI). Code Apache-2.0; weights Modified MIT (revenue clause;
  owner confirmed eligibility 2026-11-13).
- `from timestral import TimestralForecaster`; `TimestralForecaster.from_pretrained("mistralai/Timestral-{5M,28M,123M,209M}", device=...)`.
- `forecast(context (B,T) with NaN, prediction_length)` → `Forecast.quantiles` `(B, V, H, Q)`; 21 native levels → our 13 all native.
- **Defaults differ from t0:** `symmetric_averaging=True` (also forecasts −context and averages; 2× cost) and `clip_nonnegative=True`.
  We pass both `False` (raw-model policy, like t0). Ablation candidate.
- Block-autoregressive decoding with median feedback beyond 32 patches (1024 steps); horizon 64 is one shot.
- **Does not run on Apple MPS** (uses float64 internally; MPS has no float64). CPU throughput (M1 Pro, batch 128):
  209M ≈ 124 windows/s, 28M ≈ 524 windows/s; faster than Toto-313m (54) and t0-gamma (83) on CPU.

## Chronos-Bolt (tiny 9M, mini 21M) — comparator, checked 2026-11-16 on chronos-forecasting 2.3.2
- `ChronosBoltPipeline.from_pretrained("amazon/chronos-bolt-tiny")`; `predict_quantiles(x, prediction_length, quantile_levels)`.
- Trained levels 0.1..0.9. Requested levels outside that range are **clamped with only a log warning** (same trap as
  Chronos-2): we request the 9 native levels and extend 1/5/95/99% with our IQF exponential tails (`ChronosBoltAdapter`).
- Horizon 64 is native (no autoregression). NaN context values are treated as missing by the pipeline.

## IBM Granite TTM-r2 — comparator, checked 2026-11-16 on granite-tsfm 0.3.12 (separate env `.venv-ttm`)
- Dependency clash: granite-tsfm 0.3.12 pins torch 2.11 and pandas 3; runs in `.venv-ttm`, writes forecasts that our env
  scores (`scripts/ttm_forecast.py` -> `results/external/ttm/`, `kind: precomputed`).
- `tsfm_public.toolkit.get_model.get_model(repo, context_length=512, prediction_length=64)` -> checkpoint `512-96-r2`
  (805,280 params), output cut to 64 via `prediction_filter_length`. `prefer_l1_loss=True` -> `512-96-ft-l1-r2.1`
  (855,100 params), which is frequency-prefix tuned and **raises without `freq_token`** (map: oov 0, 30min 6, h 7, d 8;
  monthly is not in the map -> oov).
- Point forecasts only (loss mse / l1; the `student_t` distribution head in the config is unused). Internal std scaler
  honours `past_observed_mask`; NaN inputs propagate, so we interpolate gaps and pass the mask.
- Scored as a degenerate distribution (all quantiles = the point), recorded in `fallbacks`. Sanity: clean 24-period sine,
  MAE 0.19 for amplitude 10.

## Chronos-3 (comparator, 2026-12-09)
- Package `chronos-forecasting==3.0.0` (PyPI), installed in its own env `.venv-chronos3` (the main env keeps 2.3.2 for
  Chronos-2 / Chronos-Bolt and the Stage F fine-tuning). Class `chronos.Chronos3Pipeline`, `from_pretrained(repo,
  device_map="cpu")`; CPU loads in float32. Weights Apache-2.0 (model cards amazon/chronos-3-{tiny,mini,small,base,large}).
- Sizes counted from the loaded weights: tiny 24.7M, mini 46.4M, small 155.6M, base 473.4M (large ~2B not run: too slow
  on CPU for all suites).
- `predict_quantiles(inputs, prediction_length, quantile_levels, cross_learning=..., batch_size=...)` returns
  (quantiles, mean) lists; inputs: list of 1-d arrays (different lengths allowed, left-padded; NaN = missing).
  Native quantile grid: 103 levels (0.001 ... 0.999) containing all 13 of ours -> no interpolation.
- Defaults that matter: `cross_learning=True` shares information across the series of a batch -> we pass False (one
  series at a time, like every other model). `nan_context_fallback="zero"` forecasts zeros for an all-missing history ->
  counted per suite (`empty_context_rows` in each json). Inference tricks on by default and kept "as released":
  `symmetric_averaging`, `context_upsampling`, `clip_nonnegative`, `snap_integers`; `trend_differencing` off.
- Text conditioning (`predict_df` with notes) and covariates exist; not used (univariate protocol).
- Released 2026-12-04/05, AFTER splits.fresh_start (2026-10-15): it may have been trained on data covering our fresh test
  periods. Not added to `model_releases` in configs/data/splits.yaml (tests/test_leakage.py would rightly fail); its
  fresh-suite scores are flagged in every table. A leakage-free comparison needs targets after 2026-12-05.

### Chronos-3 as a teacher (2026-12-20)
- Licence: Apache-2.0 on all four model cards (`license:apache-2.0` tag on the Hub) and in the `chronos-forecasting` 3.0.0 package. Owner approved it as a teacher on 2026-12-20.
- Datasets listed on the cards: autogluon/chronos_datasets, Salesforce/GiftEvalPretrain, Datadog/BOOM, Dingdong-Inc/FreshRetailNet-50K, hq-bench/quito-corpus (a card's list, not proof of what it did not see).
- Labelling: `scripts/chronos3_cache.py label <corpus_key>` in `.venv-chronos3`, then `pack` in the main env, writes the standard cache (`data/cache/chronos-3-tiny/<key>/`). Same protocol as the comparator runs: 512-step context with left NaN padding stripped, `cross_learning=False`, our 13 levels taken from the native grid (1% and 99% included). A context with no observed value raises (no zero fallback).
- `configs/teachers/chronos-3-tiny.yaml` has `kind: chronos3`: tinycast cannot load the model itself (`build_model` raises); training reads only the prebuilt cache.
- Throughput on the Mac CPU (8 threads, batch 256): about 90 windows/s, so 1M windows ≈ 3 h.
