"""Sophia のネオンステージを240コマ描画し、単独フレームと性能予算を照合する。"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from render import save_png
from scene import open_project

SCENE = ROOT / "examples/sophia-neon.json"
OUT = ROOT / "output/p0-neon-stage"


def cli(*args):
    return json.loads(
        subprocess.check_output([sys.executable, str(ROOT / "cli.py"), *map(str, args)])
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bakes = OUT / "bakes"
    cli("bake", SCENE, "--bakes", bakes)
    movie, manifest = OUT / "neon.mp4", OUT / "manifest.json"
    cli("render", SCENE, "--bakes", bakes, "--out", movie, "--manifest", manifest)
    project = open_project(SCENE, bakes)
    hashes = json.loads(manifest.read_bytes())["rgb_sha256"]
    if len(hashes) != project.frames or project.frames != 240:
        raise ValueError("240コマのフレームハッシュが必要です")
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=width,height,r_frame_rate,nb_read_frames",
                "-of",
                "json",
                str(movie),
            ]
        )
    )["streams"][0]
    if (
        probe["width"],
        probe["height"],
        probe["r_frame_rate"],
        probe["nb_read_frames"],
    ) != (960, 540, "24/1", "240"):
        raise ValueError(f"動画の解像度・尺・FPSが異なります: {probe}")
    frames = (0, 24, 99, 100, 102, 109, 155, 156, 239)
    for i in frames:
        path = OUT / f"frame-{i:03}.png"
        cli("frame", SCENE, "--bakes", bakes, "--frame", i, "--out", path)
        with Image.open(path) as im:
            if hashlib.sha256(im.convert("RGB").tobytes()).hexdigest() != hashes[i]:
                raise ValueError(f"単独レンダーと連続レンダーのRGB不一致: frame {i}")
    times = []
    for repeat in range(4):
        for i in frames:
            start = perf_counter_ns()
            save_png(OUT / "timing.png", project.frame(i))
            if repeat:
                times.append((perf_counter_ns() - start) / 1e6)
    ms = median(times)
    print(
        json.dumps(
            {
                "frames": len(hashes),
                "matched": list(frames),
                "median_draw_png_ms": ms,
                "limit_ms": 60,
                "movie": str(movie),
            },
            ensure_ascii=False,
        )
    )
    return int(ms > 60)


if __name__ == "__main__":
    sys.exit(main())
