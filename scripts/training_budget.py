"""What did each student cost to make, and what did it buy? Laptop hours against GIFT-Eval score.

    uv run python scripts/training_budget.py   -> results/training_budget.json (read by scripts/build_web_data.py)

Students: every general-purpose run with a 512-step history in results/size_vs_score.json that has a GIFT-Eval score
(leaderboard rule: geometric mean over the 55 short-term configs of CRPS / seasonal naive; lower is better).
Cost of one student, made from scratch on this Mac (Apple M1 Pro):
* training (measured): seconds per step from the run's own log (runs/<run>/metrics.json: elapsed time at each
  evaluation), as the LOWER QUARTILE over evaluation intervals x the number of steps: the speed of the run when it had
  the GPU to itself. Intervals where the Mac slept or another job shared the GPU are slower; one run (C2, 300k) was
  slowed 150x for most of its intervals, so a median would not drop them. Raw wall clock kept too (`train_wall_h`).
* teacher labels (estimated): windows that need labels (the run's data mix, minus the sources trained on the real
  future, none for ground-truth-only runs) / the teacher's CPU throughput on this Mac (32 windows on 8 threads,
  results/latency_by_horizon.json, the setting labels were made in). Every run is charged its full labels, as if
  made alone, though in practice runs shared label caches. An ensemble pays for each of its teachers.
Foundation models: their GIFT-Eval score only. None of Mistral (Timestral), Datadog (Toto 2.0), The Forecasting
Company (t0) or Amazon (Chronos-2) publishes its pretraining compute (checked 2026-12-04, technical reports), so
they are reference lines, not points.
Fine-tuning: one fresh-data fine-tune of the student (Stage I replay arm, measured from its runs) against
Chronos-2's official fit() on this Mac (results/compute/chronos2_finetune_timing.txt, vendor defaults, 1000 steps).
"""

from __future__ import annotations

import json
import re

import numpy as np
import yaml

from tinycast.eval.benchmark import ROOT

TEACHERS = {"Timestral-5M": "timestral-5m", "Timestral-28M": "timestral-28m", "Timestral-209M": "timestral-209m",
            "Toto-2.0-313m": "toto-2.0-313m", "t0-gamma": "t0-gamma"}  # fmt: skip
ZOO = ["timestral-5m", "timestral-28m", "timestral-209m", "toto-2.0-4m", "toto-2.0-22m", "toto-2.0-313m",
       "chronos-2"]  # fmt: skip


def train_hours(run: str) -> tuple[float, float, int]:
    m = json.loads((ROOT / "runs" / run / "metrics.json").read_text())
    h = m["history"]
    steps = np.array([0] + [e["step"] for e in h], float)
    t = np.array([0.0] + [e["elapsed_s"] for e in h])
    rate = np.percentile(np.diff(t) / np.diff(steps), 25)  # s / step when uncontended
    return float(rate * m["steps"] / 3600), float(m["wall_seconds"] / 3600), int(m["steps"])


def label_windows(run: str) -> tuple[int, list[str]]:
    c = yaml.safe_load((ROOT / "runs" / run / "config.yaml").read_text())
    d, loss = c["data"], c["loss"]
    teacher = d.get("teacher")
    if not teacher or loss.get("alpha", 1.0) == 0:
        return 0, []
    mix = d.get("mix") or {"synth": d["n_train_windows"]}
    n = sum(v for k, v in mix.items() if k not in (d.get("gt_sources") or []))
    names = teacher.removeprefix("ensemble:").split("+")
    return int(n), names


def main() -> None:
    lat = json.loads((ROOT / "results" / "latency_by_horizon.json").read_text())["models"]
    wps = {k: 32 / (v["batch32"]["64"]["p50_ms"] / 1e3) for k, v in lat.items() if "batch32" in v}
    svs = json.loads((ROOT / "results" / "size_vs_score.json").read_text())
    rows = []
    for st in svs["students"]:
        g = st["scores"].get("gift")
        if st["context"] != 512 or not g:
            continue
        tr, wall, steps = train_hours(st["run"])
        n_lab, teachers = label_windows(st["run"])
        lab = sum(n_lab / wps[t] for t in teachers) / 3600
        rows.append({"run": st["run"], "label": st["label"], "n_params": st["n_params"], "windows": st["windows"],
                     "teacher": st["teacher"], "distilled": st["distilled"], "published": st["published"],
                     "steps": steps, "train_h": tr, "train_wall_h": wall, "label_windows": n_lab,
                     "label_h": lab, "total_h": tr + lab, "gift": g["score"]})  # fmt: skip
        print(
            f"{st['label'][:58]:58s} train {tr:5.2f} h  labels {lab:5.2f} h  gift {g['score']:.3f}"
        )
    zoo = [{"model": z["model"], "label": z["label"], "n_params": z["n_params"], "gift": z["scores"]["gift"]["score"]}
           for z in svs["zoo"] if z["model"] in ZOO and "gift" in z["scores"]]  # fmt: skip

    # fine-tuning on fresh data: the Stage I replay arm (3 seeds x 2 datasets), measured
    ft = []
    for p in sorted((ROOT / "runs").glob("*stage_i_fresh_patterns*replay*/metrics.json")):
        m = json.loads(p.read_text())
        ft.append(m["wall_seconds"])
    txt = (ROOT / "results" / "compute" / "chronos2_finetune_timing.txt").read_text()
    c2 = {f"{mdl} {dev} {kind}": float(s) * 1000 / 60  # minutes for the vendor's 1000 steps
          for mdl, dev, kind, s in re.findall(r"(\S+) (mps|cpu) (full|lora): ([\d.]+) s/step", txt)}  # fmt: skip
    out = {
        "students": rows,
        "zoo": zoo,
        "teacher_windows_per_s": wps,
        "fine_tune": {
            "student_minutes": [s / 60 for s in ft],
            "student_source": "runs/*stage_i_fresh_patterns*replay*/metrics.json",
            "chronos2_minutes": c2,
            "chronos2_source": "results/compute/chronos2_finetune_timing.txt",
        },
        "hardware": "Apple M1 Pro (16 GB): students trained on its GPU (MPS), teacher labels on its CPU",
        "source": "scripts/training_budget.py",
    }
    (ROOT / "results" / "training_budget.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
