"""Our student against each model family (Mistral Timestral, Datadog Toto, The Forecasting Company t0, AWS Chronos) on
every fresh dataset: targets published after every model's release, so none of them can have trained on it.

    uv run python scripts/family_compare.py  -> results/family_compare.json

Per dataset:
- rows: every model's score as in results/<suite>/summary.json (WQL relative to seasonal naive, geometric mean over
  windows, 95% CI by a bootstrap over series), zero-shot.
- zero_shot: the site student (ONNX fp32, untouched) vs every model, paired ratio with a cluster bootstrap.
- fine_tuned: the same student fine-tuned with replay on 1 year of the dataset's history (the pre-registered arm of
  Stages F/G/H, 3 seeds, per-window mean over seeds), read from results/fresh_headline.json (scripts/fresh_headline.py).
  Rivers have no history before the archive started: zero-shot only.
- average ("All fresh"): each model's score averaged over the 6 datasets, each dataset weighing the same (geometric mean
  of the per-dataset geometric means), 95% CI from a bootstrap that resamples series within every dataset. The
  fine-tuned student counts its zero-shot score on rivers, where there is nothing to fine-tune on.
No new forecasts: everything is recomputed from per-window scores already in results/.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from tinycast.eval.benchmark import ROOT
from tinycast.eval.metrics import bootstrap_ci, paired_ratio_ci

sys.path.insert(0, str(ROOT / "scripts"))
from fresh_headline import SETS as FT_SETS  # noqa: E402  (suite -> study and pre-registered arm)
from study import per_series  # noqa: E402

SUITES = [  # (suite, label, label in fresh_headline.json or None)
    ("fresh_paris_traffic", "Road traffic (Paris)", "Road traffic (Paris)"),
    ("fresh_wiki", "Wikipedia page views", "Wikipedia page views"),
    ("fresh_fr_power", "Electricity consumption (France)", "Electricity consumption (FR)"),
    ("fresh_fr_solar", "Solar production (France)", "Solar production (FR)"),
    ("fresh_fr_wind", "Wind production (France)", "Wind production (FR)"),
    ("fresh_paris_bike", "Bike counters (Paris)", "Bike counters (Paris)"),
    ("fresh_mel_ped", "Pedestrian counts (Melbourne)", "Pedestrian counts (Melbourne)"),
    ("fresh_fr_river", "River flow (France)", None),
]
FAMILIES = {  # model -> (company, family)
    "timestral-5m": ("Mistral AI", "Timestral"), "timestral-28m": ("Mistral AI", "Timestral"),
    "timestral-209m": ("Mistral AI", "Timestral"),
    "toto-2.0-4m": ("Datadog", "Toto 2.0"), "toto-2.0-22m": ("Datadog", "Toto 2.0"),
    "toto-2.0-313m": ("Datadog", "Toto 2.0"),
    "t0-gamma": ("The Forecasting Company", "t0"),
    "chronos-bolt-tiny": ("AWS", "Chronos"), "chronos-bolt-mini": ("AWS", "Chronos"),
    "chronos-2-small": ("AWS", "Chronos"), "chronos-2": ("AWS", "Chronos"),
    # * released 2026-12-04/05, after the fresh test period started: may have seen it (special case, not the norm)
    "chronos-3-tiny": ("AWS", "Chronos-3*"), "chronos-3-mini": ("AWS", "Chronos-3*"),
    "chronos-3-small": ("AWS", "Chronos-3*"), "chronos-3-base": ("AWS", "Chronos-3*"),
}  # fmt: skip
STUDENT = "student-site-onnx-fp32"


def scores(path) -> np.ndarray:
    return np.array(
        [np.nan if v is None else v for v in json.loads(path.read_text())["per_series"]["wql"]],
        float,
    )


def average(
    logs: dict[str, dict[str, np.ndarray]], groups: dict[str, np.ndarray], n_boot=2000
) -> dict:
    """logs[model][suite]: log(score / seasonal naive) per window. Equal weight per dataset, cluster bootstrap."""
    rng = np.random.default_rng(0)
    suites = list(groups)
    # per dataset: sum of finite logs and their count, per series, for every model
    sums, cnts = {}, {}
    for s in suites:
        ids, inv = np.unique(groups[s], return_inverse=True)
        for m, by in logs.items():
            x = by[s]
            ok = np.isfinite(x)
            sums[m, s] = np.bincount(inv, np.where(ok, x, 0), len(ids))
            cnts[m, s] = np.bincount(inv, ok.astype(float), len(ids))
    draws = {s: [rng.integers(0, len(sums[next(iter(logs)), s]), len(sums[next(iter(logs)), s])) for _ in range(n_boot)]
             for s in suites}  # fmt: skip
    out = {}
    for m in logs:
        point = np.mean([sums[m, s].sum() / cnts[m, s].sum() for s in suites])
        boot = np.mean(
            [[sums[m, s][i].sum() / cnts[m, s][i].sum() for i in draws[s]] for s in suites], axis=0
        )
        out[m] = [float(np.exp(point)), *np.exp(np.percentile(boot, [2.5, 97.5])).tolist()]
    return out


def main() -> None:
    head = json.loads((ROOT / "results" / "fresh_headline.json").read_text())
    out = {"families": FAMILIES, "datasets": []}
    ft_arm = {suite: (study, arm) for _, study, suite, arm in FT_SETS}
    logs: dict[str, dict[str, np.ndarray]] = {}
    groups_by: dict[str, np.ndarray] = {}
    for suite, label, hlabel in SUITES:
        d = ROOT / "results" / suite
        meta = json.loads((d / "_suite.json").read_text())
        groups = np.array([m["series_id"] for m in meta["meta"]])
        summ = json.loads((d / "summary.json").read_text())
        st = json.loads((d / f"{STUDENT}.json").read_text())
        if st["ids"] != meta["ids"]:
            raise ValueError(f"{suite}: student windows differ from the suite's")
        a = scores(d / f"{STUDENT}.json")
        naive = scores(d / "seasonal_naive.json")
        groups_by[suite] = groups
        logs.setdefault("student", {})[suite] = np.log(a / naive)
        if (
            suite in ft_arm
        ):  # fine-tuned: 3 seeds averaged per window, same windows (checked by fresh_headline.py)
            sdir = ROOT / "results" / "study" / ft_arm[suite][0] / suite
            if json.loads((sdir / "_suite.json").read_text())["ids"] != meta["ids"]:
                raise ValueError(f"{suite}: fine-tuned windows differ from the suite's")
            ft = per_series(sdir, ft_arm[suite][1])
        else:
            ft = a  # rivers: nothing to fine-tune on, the deployed model is the zero-shot one
        logs.setdefault("fine_tuned", {})[suite] = np.log(ft / naive)
        rows, zs = [], {}
        for r in summ["rows"]:
            m = r["model"]
            if m.startswith("student"):
                continue
            rows.append(
                {
                    "model": m,
                    "rel_wql": r["rel_wql"],
                    "ci": r["rel_wql_ci"],
                    "n_params": r["n_params"],
                }
            )
            logs.setdefault(m, {})[suite] = np.log(scores(d / f"{m}.json") / naive)
            if m in FAMILIES:
                f = json.loads((d / f"{m}.json").read_text())
                if f["ids"] != meta["ids"]:
                    raise ValueError(f"{m} on {suite}: windows differ")
                zs[m] = list(paired_ratio_ci(a, scores(d / f"{m}.json"), groups=groups))
        s_row = next(r for r in summ["rows"] if r["model"] == STUDENT)
        entry = {
            "suite": suite, "label": label, "n_windows": len(meta["ids"]), "n_series": len(set(groups)),
            "target_start": min(m["target_start"] for m in meta["meta"])[:10],
            "rows": sorted(rows, key=lambda r: r["rel_wql"]),
            "student": {"rel_wql": s_row["rel_wql"], "ci": s_row["rel_wql_ci"], "n_params": s_row["n_params"]},
            "zero_shot": zs, "fine_tuned": None,
            "source": [f"results/{suite}/summary.json", f"results/{suite}/{STUDENT}.json"],
        }  # fmt: skip
        if hlabel:
            h = head[hlabel]
            if h["n_windows"] != entry["n_windows"]:
                raise ValueError(
                    f"{suite}: fine-tuned windows {h['n_windows']} vs suite {entry['n_windows']}"
                )
            ci = bootstrap_ci(np.exp(logs["fine_tuned"][suite]), "geomean", groups=groups)[1:]
            entry["fine_tuned"] = {"rel_wql": h["rel_wql"], "ci": list(ci), "vs_zero_shot_student": h["vs_zero_shot_student"],
                                   "vs": {m: h[m] for m in FAMILIES if m in h}}  # fmt: skip
            entry["source"].append("results/fresh_headline.json")
        out["datasets"].append(entry)
        print(
            f"{label}: student {s_row['rel_wql']:.3f}"
            + (f", fine-tuned {h['rel_wql']:.3f}" if hlabel else "")
        )
    logs = {
        m: by for m, by in logs.items() if len(by) == len(SUITES)
    }  # models scored on every dataset
    avg = average(logs, groups_by)
    n_params = {r["model"]: r["n_params"] for e in out["datasets"] for r in e["rows"]}
    st = out["datasets"][0]["student"]["n_params"]
    out["average"] = {
        "suites": [s for s, _, _ in SUITES],
        "rows": sorted(
            [{"model": m, "rel_wql": v[0], "ci": v[1:], "n_params": n_params[m]} for m, v in avg.items()
             if m not in ("student", "fine_tuned")], key=lambda r: r["rel_wql"]),
        "student": {"rel_wql": avg["student"][0], "ci": avg["student"][1:], "n_params": st},
        "fine_tuned": {"rel_wql": avg["fine_tuned"][0], "ci": avg["fine_tuned"][1:], "n_params": st,
                       "zero_shot_on": [s for s, _, h in SUITES if not h]},
    }  # fmt: skip
    print(
        "All fresh: student {:.3f}, fine-tuned {:.3f}".format(
            avg["student"][0], avg["fine_tuned"][0]
        )
    )
    for r in out["average"]["rows"]:
        print(f"  {r['model']:18s} {r['rel_wql']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]")
    (ROOT / "results" / "family_compare.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
