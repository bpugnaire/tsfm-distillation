"""Record the race page (web/race.html) as a GIF and an MP4, frame by frame.

    (cd web && npm run dev -- --port 5199) &   # or any server of web/
    uv run --with playwright --with pillow --with imageio --with imageio-ffmpeg \
        python scripts/record_race.py --mode wall|slow [--theme light|dark] [--fps 25] [--query "&slow=40&k=3"]
    -> docs/articles/race/race_<mode>[_dark].gif (720 px) and .mp4 (1080 px)

The page draws every frame as a pure function of time (window.race.frame(t)), so frames are exact whatever the
screenshot speed: frame i shows t = i / fps seconds. Needs a Chromium for Playwright (CHROMIUM env var, or the default).
"""

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHROMIUM = (
    "~/Library/Caches/ms-playwright/chromium-1140/chrome-mac/Chromium.app/Contents/MacOS/Chromium"
)


def main(mode: str, fps: int, query: str, url: str, gif_px: int, theme: str) -> None:
    import imageio.v2 as iio
    import numpy as np
    from PIL import Image
    from playwright.sync_api import sync_playwright

    out = ROOT / "docs" / "articles" / "race"
    out.mkdir(parents=True, exist_ok=True)
    sfx = "" if theme == "light" else f"_{theme}"
    exe = os.path.expanduser(os.environ.get("CHROMIUM", DEFAULT_CHROMIUM))
    frames: list[Image.Image] = []
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=exe)
        pg = b.new_page(
            viewport={"width": 1100, "height": 1300}, device_scale_factor=1.5, color_scheme=theme
        )  # the stage is ~760 css px wide; the site follows the system theme (prefers-color-scheme)
        pg.goto(f"{url}/race.html?mode={mode}&record=1{query}")
        pg.wait_for_function("window.race && window.race.duration > 0", timeout=20000)
        dur = pg.evaluate("window.race.duration")
        n = int(dur / 1000 * fps) + 1
        stage = pg.locator("#stage")
        for i in range(n):
            pg.evaluate(f"window.race.frame({i * 1000 / fps})")
            frames.append(Image.open(io.BytesIO(stage.screenshot())).convert("RGB"))
        b.close()
    side = min(frames[0].size)
    frames = [f.crop((0, 0, side, side)).resize((1080, 1080), Image.LANCZOS) for f in frames]
    # Colour: convert RGB -> YUV with the BT.709 matrix and tag the file as BT.709. Untagged, ffmpeg converts with BT.601
    # and players (QuickTime, LinkedIn) decode HD video as BT.709: the colours shift and wash out. CRF 16: thin lines stay crisp.
    w = iio.get_writer(
        out / f"race_{mode}{sfx}.mp4",
        fps=fps,
        codec="libx264",
        quality=None,
        macro_block_size=8,
        pixelformat="yuv420p",
        ffmpeg_params=[
            "-crf", "16",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        ],
    )  # fmt: skip
    for f in frames:
        w.append_data(np.asarray(f))
    w.close()
    small = [
        f.resize((gif_px, gif_px), Image.LANCZOS).quantize(
            colors=128, method=Image.Quantize.MEDIANCUT
        )
        for f in frames
    ]
    small[0].save(
        out / f"race_{mode}{sfx}.gif",
        save_all=True,
        append_images=small[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=True,
    )
    for ext in ("gif", "mp4"):
        f = out / f"race_{mode}{sfx}.{ext}"
        print(
            f"{f.relative_to(ROOT)}: {f.stat().st_size / 1e6:.1f} MB, {len(frames)} frames, {dur / 1000:.1f} s"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["wall", "slow"], default="wall")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--query", default="")
    ap.add_argument("--url", default="http://localhost:5199")
    ap.add_argument("--gif-px", type=int, default=720)
    ap.add_argument("--theme", choices=["light", "dark"], default="light")
    a = ap.parse_args()
    main(a.mode, a.fps, a.query, a.url, a.gif_px, a.theme)
