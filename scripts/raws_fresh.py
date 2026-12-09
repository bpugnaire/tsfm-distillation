"""raws-labs/tinycast (146k, Apache-2.0) on our fresh suites, same windows as our models.

    .venv-raws/bin/python -P scripts/raws_fresh.py   (reads runs/raws_fresh/<suite>.npz, written by the main env)
-> runs/raws_fresh/<suite>.raws<H>.npy  quantiles (N, 9, 64) at levels 0.1..0.9, history cut to H = 512 or 2048 steps

Their deployed predictor with flip invariance (their default); no period-alignment downsampling; freq "H" and a GIFT-Eval
domain per suite for their seasonal scale factor. Their package is also called `tinycast`: run with `python -P`.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOMAIN = {"fresh_fr_power": "Energy", "fresh_fr_solar": "Energy", "fresh_fr_wind": "Energy",
          "fresh_paris_bike": "Transport", "fresh_mel_ped": "Transport", "fresh_fr_river": "Nature"}  # fmt: skip


def main() -> None:
    from huggingface_hub import snapshot_download

    from tinycast import eval as E  # theirs

    assert "raws-tinycast" in E.__file__, f"wrong tinycast imported: {E.__file__}"
    from tinycast.predictor import TinyCastPredictor

    ckpt = str(
        Path(
            snapshot_download(
                "raws-labs/tinycast", revision="9635a27b66a73fedd6e88120c72c7f91427d216e"
            )
        )
        / "model.safetensors"
    )
    for suite, dom in DOMAIN.items():
        d = np.load(ROOT / "runs" / "raws_fresh" / f"{suite}.npz")
        for H in (512, 2048):
            pred = TinyCastPredictor(prediction_length=64, checkpoint_path=ckpt, freq="H", domain=dom,
                                     force_flip_invariance=True, device="cpu")  # fmt: skip
            entries = []
            for row in d[f"ctx{H}"]:
                first = int(np.argmax(np.isfinite(row)))  # strip the left NaN padding
                entries.append(
                    {
                        "target": row[first:].astype(np.float32),
                        "start": pd.Period("2026-01-01", freq="h"),
                    }
                )
            fc = list(pred.predict(entries))
            keys = [str(q) for q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
            q = np.stack([np.stack([f.quantile(k) for k in keys]) for f in fc]).astype(np.float32)
            np.save(ROOT / "runs" / "raws_fresh" / f"{suite}.raws{H}.npy", q)
            print(suite, H, q.shape, flush=True)


if __name__ == "__main__":
    sys.exit(main())
