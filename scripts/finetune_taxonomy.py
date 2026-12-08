"""Which series does fine-tuning help beat the teacher on? A per-series analysis, designed before computing results
(2026-12-08), to test whether "fine-tuning beats the teacher" can be predicted from the history alone.

    uv run python -m scripts.finetune_taxonomy  -> results/finetune_taxonomy.json

Design, fixed in advance:
- Arm: the pre-registered one, replay with 1 year of history (Stages F/G/H/I), seeds averaged per window. Every fresh
  dataset that ran it is included; none is dropped after seeing results: electricity, solar, wind (RTE), Paris bikes,
  Melbourne pedestrians, Paris road traffic, Wikipedia page views.
- Outcome per series: log of the geometric mean over its test windows of WQL(fine-tuned) / WQL(Timestral-5M zero-shot).
  "Win" = below 0 (the fine-tuned student beats its teacher on that series).
- Six features per series, from the last year of history before splits.fresh_start ONLY (usable before fine-tuning):
    acf24        autocorrelation at lag 24 (daily cycle strength)
    acf168       autocorrelation at lag 168 (weekly cycle strength)
    week_stab    mean correlation between consecutive weekly profiles (how repeatable a week is)
    spec_entropy normalised spectral entropy (0 = one pure frequency, 1 = white noise)
    zero_share   share of observed values equal to zero
    noise24      MAD of x_t - x_{t-24} divided by MAD of x around its median (what the daily cycle leaves unexplained)
- Tests: (1) Spearman correlation of each feature with the outcome, pooled and within dataset (ranks inside each dataset),
  bootstrap over series; (2) leave-one-dataset-out: an L2 logistic regression on the standardised features, trained on 6
  datasets, predicts wins on the 7th; AUC per held-out dataset and pooled; (3) a depth-2 decision tree on all series, for
  a readable taxonomy (descriptive only; its rules are checked with the same leave-one-dataset-out loop).
"""

from __future__ import annotations

import json
import sys

import numpy as np
from scipy.signal import welch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from tinycast.data.target_domain import _domain_series
from tinycast.eval.benchmark import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from study import per_series  # noqa: E402

SETS = {  # suite: (study, arm, fine-tuning domain)
    "fresh_fr_power": ("stage_f_finetune", "replay_fr_1y", "fr_power"),
    "fresh_fr_solar": ("stage_h_fresh_multi", "replay_solar_1y", "fr_solar"),
    "fresh_fr_wind": ("stage_h_fresh_multi", "replay_wind_1y", "fr_wind"),
    "fresh_paris_bike": ("stage_h_fresh_multi", "replay_bike_1y", "paris_bike"),
    "fresh_mel_ped": ("stage_g_fresh_ped", "replay_mel_1y", "mel_ped"),
    "fresh_paris_traffic": ("stage_i_fresh_patterns", "replay_traffic_1y", "paris_traffic"),
    "fresh_wiki": ("stage_i_fresh_patterns", "replay_wiki_1y", "wiki"),
}
FEATURES = ["acf24", "acf168", "week_stab", "spec_entropy", "zero_share", "noise24"]


def acf(x: np.ndarray, lag: int) -> float:
    a, b = x[lag:], x[:-lag]
    ok = np.isfinite(a) & np.isfinite(b)
    return (
        float(np.corrcoef(a[ok], b[ok])[0, 1])
        if ok.sum() > 50 and a[ok].std() > 0 and b[ok].std() > 0
        else np.nan
    )


def features(x: np.ndarray) -> dict:
    x = x[-8760:].astype(float)
    fin = np.isfinite(x)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) or np.nanstd(x) or 1.0
    weeks = [x[i : i + 168] for i in range(len(x) % 168, len(x) - 167, 168)]
    cors = [np.corrcoef(a[m], b[m])[0, 1] for a, b in zip(weeks, weeks[1:], strict=False)
            if (m := np.isfinite(a) & np.isfinite(b)).sum() > 84 and a[m].std() > 0 and b[m].std() > 0]  # fmt: skip
    z = np.where(fin, x, med)
    z = (z - z.mean()) / (z.std() or 1.0)
    _, p = welch(z, nperseg=min(1024, len(z)))
    p = p[1:] / p[1:].sum()
    d24 = x[24:] - x[:-24]
    return {"acf24": acf(x, 24), "acf168": acf(x, 168), "week_stab": float(np.mean(cors)) if cors else np.nan,
            "spec_entropy": float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p))),
            "zero_share": float(np.mean(x[fin] == 0)), "noise24": float(np.nanmedian(np.abs(d24 - np.nanmedian(d24))) / mad)}  # fmt: skip


def rows() -> list[dict]:
    out = []
    for suite, (study, arm, domain) in SETS.items():
        sdir = ROOT / "results" / "study" / study / suite
        meta = json.loads((sdir / "_suite.json").read_text())
        ft = per_series(sdir, arm)
        t = json.loads((ROOT / "results" / suite / "timestral-5m.json").read_text())
        pos = {w: i for i, w in enumerate(t["ids"])}
        tw = np.array([np.nan if v is None else v for v in t["per_series"]["wql"]], dtype=float)
        teacher = tw[[pos[w] for w in meta["ids"]]]
        hist = {sid: v[:end] for sid, v, end in _domain_series(domain)}
        sids = np.array([m["series_id"] for m in meta["meta"]])
        for sid in sorted(set(sids)):
            k = (sids == sid) & np.isfinite(ft) & np.isfinite(teacher) & (ft > 0) & (teacher > 0)
            if k.sum() == 0 or sid not in hist:
                continue
            out.append({"dataset": suite, "series": sid, "n_windows": int(k.sum()),
                        "log_ratio": float(np.mean(np.log(ft[k] / teacher[k]))), **features(hist[sid])})  # fmt: skip
    return out


def main() -> None:
    R = rows()
    ds = np.array([r["dataset"] for r in R])
    y = np.array([r["log_ratio"] for r in R])
    X = np.array([[r[f] for f in FEATURES] for r in R], dtype=float)
    X = np.where(np.isfinite(X), X, np.nanmedian(X, axis=0))
    win = (y < 0).astype(int)
    res = {"n_series": len(R), "per_dataset": {}, "spearman": {}, "lodo": {}}
    for d in SETS:
        m = ds == d
        res["per_dataset"][d] = {"n_series": int(m.sum()), "win_share": float(win[m].mean()),
                                 "median_ratio": float(np.exp(np.median(y[m])))}  # fmt: skip
        print(
            f"{d:20s} series {m.sum():4d}  fine-tuned beats teacher on {win[m].mean():5.0%}  median ratio {np.exp(np.median(y[m])):.3f}"
        )
    rng = np.random.default_rng(0)
    within = np.zeros_like(X)
    yw = np.zeros_like(y)
    for d in SETS:  # within-dataset ranks: removes "which dataset" from the correlation
        m = ds == d
        within[m] = np.argsort(np.argsort(X[m], axis=0), axis=0) / max(1, m.sum() - 1)
        yw[m] = np.argsort(np.argsort(y[m])) / max(1, m.sum() - 1)
    for j, f in enumerate(FEATURES):
        rp, rw = spearmanr(X[:, j], y)[0], spearmanr(within[:, j], yw)[0]
        bs = [
            spearmanr(within[i, j], yw[i])[0]
            for i in (rng.integers(0, len(y), len(y)) for _ in range(1000))
        ]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res["spearman"][f] = {
            "pooled": float(rp),
            "within_dataset": float(rw),
            "within_ci": [float(lo), float(hi)],
        }
        print(
            f"  {f:12s} Spearman with log ratio: pooled {rp:+.2f}, within dataset {rw:+.2f} [{lo:+.2f}, {hi:+.2f}]"
        )
    probs = np.full(len(y), np.nan)
    for d in SETS:
        tr, te = ds != d, ds == d
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X[tr]), win[tr])
        probs[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        auc = roc_auc_score(win[te], probs[te]) if 0 < win[te].sum() < te.sum() else np.nan
        acc = float(np.mean((probs[te] > 0.5) == win[te]))
        res["lodo"][d] = {"auc_within": None if np.isnan(auc) else float(auc), "accuracy": acc,
                          "predicted_win_share": float(np.mean(probs[te] > 0.5)), "actual_win_share": float(win[te].mean())}  # fmt: skip
        print(
            f"  held out {d:20s} predicted win share {np.mean(probs[te] > 0.5):4.0%}  actual {win[te].mean():4.0%}  accuracy {acc:.2f}  AUC within {auc:.2f}"
        )
    res["lodo_pooled_auc"] = float(roc_auc_score(win, probs))
    print(
        f"leave-one-dataset-out pooled AUC {res['lodo_pooled_auc']:.3f} (0.5 = no better than chance)"
    )
    full = LogisticRegression(C=1.0, max_iter=1000).fit(StandardScaler().fit_transform(X), win)
    res["logistic_coef_standardised"] = dict(zip(FEATURES, map(float, full.coef_[0]), strict=True))
    print(
        "logistic coefficients (standardised, + = more likely to win):",
        {k: round(v, 2) for k, v in res["logistic_coef_standardised"].items()},
    )
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=20, random_state=0).fit(X, win)
    res["tree"] = export_text(tree, feature_names=FEATURES)
    print(res["tree"])
    tp = np.full(len(y), np.nan)
    for d in SETS:
        tr, te = ds != d, ds == d
        tp[te] = (
            DecisionTreeClassifier(max_depth=2, min_samples_leaf=20, random_state=0)
            .fit(X[tr], win[tr])
            .predict_proba(X[te])[:, 1]
        )
    res["tree_lodo_pooled_auc"] = float(roc_auc_score(win, tp))
    print(f"depth-2 tree, leave-one-dataset-out pooled AUC {res['tree_lodo_pooled_auc']:.3f}")
    res["series"] = R
    (ROOT / "results" / "finetune_taxonomy.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
