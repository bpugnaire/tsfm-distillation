"""Two checks on WHEN fine-tuning the student beats its zero-shot teacher (2026-12-08), predictions written before running.

    uv run python -m scripts.finetune_checks  -> results/finetune_checks.json

A. Outside-driver proxy. Per dataset, each series' last year of history before splits.fresh_start minus its own
   hour-of-week profile (168 slots), scaled by its own MAD: the residual. Over the timestamps the series share, the share
   of residual variance on the first principal component (common to all series: weather hits every region / counter at
   once) and the mean pairwise residual correlation. Also R2 of the own profile (how much a series' repeatable week
   explains). PREDICTION: the two datasets where fine-tuning loses (wind, electricity) have the highest common share.
B. Validation-history rule. On the validation windows of each dataset's last year of history (the last 20% of origins,
   tinycast.data.target_domain.history_corpora, warm mode), score the fine-tuned students (replay 1 year, 3 seeds, the
   pre-registered arm) and the zero-shot teacher (Timestral-5M). RULE: fine-tune if the pooled WQL ratio student/teacher
   is below 1 there. PREDICTION: the rule picks the same datasets the fresh test does (5 of 7). Known bias: those windows
   also served for the fine-tuning runs' early stopping, which flatters the student a little.
Fresh-test outcome per dataset: results/finetune_taxonomy.json (median per-series ratio and win share).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from tinycast.config import CORE_LEVELS, QUANTILE_LEVELS, ModelEntry, load
from tinycast.data.splits import load_splits
from tinycast.data.target_domain import history_corpora
from tinycast.eval.benchmark import ROOT
from tinycast.eval.metrics import wql
from tinycast.models import build_model
from tinycast.models.student import StudentForecaster

SETS = {  # suite: (study, arm prefix, domain)
    "fresh_fr_power": ("stage_f_finetune", "replay_fr_1y", "fr_power"),
    "fresh_fr_solar": ("stage_h_fresh_multi", "replay_solar_1y", "fr_solar"),
    "fresh_fr_wind": ("stage_h_fresh_multi", "replay_wind_1y", "fr_wind"),
    "fresh_paris_bike": ("stage_h_fresh_multi", "replay_bike_1y", "paris_bike"),
    "fresh_mel_ped": ("stage_g_fresh_ped", "replay_mel_1y", "mel_ped"),
    "fresh_paris_traffic": ("stage_i_fresh_patterns", "replay_traffic_1y", "paris_traffic"),
    "fresh_wiki": ("stage_i_fresh_patterns", "replay_wiki_1y", "wiki"),
}


def series_with_time(domain: str) -> dict[str, tuple[pd.DatetimeIndex, np.ndarray]]:
    if domain == "fr_power":
        from tinycast.data.sources.rte_eco2mix import series_arrays

        return series_arrays()
    from tinycast.data.fresh_sources import DOMAIN_LOADERS

    return DOMAIN_LOADERS[domain]()


def common_share(domain: str) -> dict:
    fresh = load_splits().fresh_start
    cols, r2s = {}, []
    for sid, (ts, v) in series_with_time(domain).items():
        end = int(np.searchsorted(ts, fresh))
        t, x = ts[max(0, end - 8760) : end], v[max(0, end - 8760) : end].astype(float)
        s = pd.Series(x, index=t)
        how = s.index.dayofweek * 24 + s.index.hour
        prof = s.groupby(how).transform("mean")
        mad = np.nanmedian(np.abs(x - np.nanmedian(x))) or np.nanstd(x) or 1.0
        res = (s - prof) / mad
        tot = np.nanvar(s / mad)
        if tot > 0:
            r2s.append(1 - np.nanvar(res) / tot)
        cols[sid] = res
    R = pd.DataFrame(cols)
    R = R.loc[R.notna().mean(axis=1) >= 0.9].apply(lambda c: c.fillna(c.median()))
    Z = (R - R.mean()) / R.std().replace(0, 1)
    ev = np.linalg.eigvalsh(np.cov(Z.to_numpy().T))[::-1]
    C = np.corrcoef(Z.to_numpy().T)
    off = C[~np.eye(len(C), dtype=bool)]
    return {"n_series": int(R.shape[1]), "n_hours": int(R.shape[0]), "pc1_share": float(ev[0] / ev.sum()),
            "mean_residual_corr": float(np.nanmean(off)), "own_profile_r2_median": float(np.median(r2s))}  # fmt: skip


def validation_rule(study: str, prefix: str, domain: str, teacher) -> dict:
    runs = json.loads((ROOT / "results" / "study" / study / "runs.json").read_text())
    _, va = history_corpora(domain, 8760, mode="warm")
    y = va.future.astype(np.float64)
    ok = np.isfinite(y).mean(axis=1) >= 0.9
    ctx, y = va.context[ok], y[ok]
    qt = teacher.forecast(ctx, 64)
    wt = wql(y, qt, QUANTILE_LEVELS, use_levels=CORE_LEVELS)
    ws = np.nanmean([wql(y, StudentForecaster.from_run(str(ROOT / runs[f"{prefix}_s{k}"])).forecast(ctx, 64),
                         QUANTILE_LEVELS, use_levels=CORE_LEVELS) for k in range(3)], axis=0)  # fmt: skip
    m = np.isfinite(wt) & np.isfinite(ws) & (wt > 0) & (ws > 0)
    return {
        "n_windows": int(m.sum()),
        "ratio_student_over_teacher": float(np.exp(np.mean(np.log(ws[m] / wt[m])))),
    }


def main() -> None:
    tax = json.loads((ROOT / "results" / "finetune_taxonomy.json").read_text())["per_dataset"]
    teacher = build_model(load(ROOT / "configs" / "teachers" / "timestral-5m.yaml", ModelEntry))
    out = {}
    print(
        f"{'dataset':20s} {'test: median ratio / wins':>26s} | {'A: PC1 share':>12s} {'resid corr':>10s} {'own R2':>7s} | B: val ratio -> rule"
    )
    for suite, (study, prefix, domain) in SETS.items():
        a = common_share(domain)
        b = validation_rule(study, prefix, domain, teacher)
        t = tax[suite]
        rule = b["ratio_student_over_teacher"] < 1
        out[suite] = {"test": t, "A": a, "B": {**b, "rule_says_finetune": bool(rule),
                                                "test_says_finetune": bool(t["median_ratio"] < 1)}}  # fmt: skip
        print(f"{suite:20s} {t['median_ratio']:>11.3f} / {t['win_share']:4.0%}        | {a['pc1_share']:12.2f} {a['mean_residual_corr']:10.2f} "
              f"{a['own_profile_r2_median']:7.2f} | {b['ratio_student_over_teacher']:.3f} -> {'fine-tune' if rule else 'keep teacher'}"
              f"{'' if rule == (t['median_ratio'] < 1) else '   (WRONG)'}", flush=True)  # fmt: skip
    agree = sum(v["B"]["rule_says_finetune"] == v["B"]["test_says_finetune"] for v in out.values())
    print(f"B: the validation rule agrees with the fresh test on {agree} of {len(out)} datasets")
    out["B_agreement"] = [agree, len(SETS)]
    (ROOT / "results" / "finetune_checks.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
