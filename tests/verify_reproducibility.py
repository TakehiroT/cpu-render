"""既存のRGBゴールデンと性能予算を、手元のSophiaステージで検証する。"""

import argparse
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from render import save_png
from scene import open_project

BUDGET_MS = {"stage": 24.2, "stage-volume": 30.0, "stage-volume-shadow": 35.1}
# 全身・バストアップ・顔アップの各カットから3コマずつ。
FRAMES = (0, 12, 23, 24, 90, 157, 158, 200, 239)


def verify_pixels(path, workers):
    expected = (ROOT / "tests/goldens" / (path.stem + ".sha256")).read_text().splitlines()
    for count in (1, 1, workers):
        scene = open_project(path)
        if len(expected) != scene.frames:
            raise ValueError(f"{path.name}: ゴールデンの長さがシーンと異なります")
        if count > 1:
            scene.prepare_parallel()

        def digest(index):
            return hashlib.sha256(scene.frame(index)).hexdigest()

        with ThreadPoolExecutor(max_workers=count) as pool:
            for index, actual in enumerate(pool.map(digest, range(scene.frames))):
                if actual != expected[index]:
                    raise ValueError(f"{path.name}: {count} worker, frame {index} のRGB不一致")
    for index in FRAMES:
        if hashlib.sha256(open_project(path).frame(index)).hexdigest() != expected[index]:
            raise ValueError(f"{path.name}: 単独描画 frame {index} のRGB不一致")
    print(f"{path.stem}: {len(expected)} コマ × 3回と単独9コマが一致", flush=True)


def benchmark(path, png):
    scene = open_project(path)
    if (scene.w, scene.h, scene.samples) != (960, 540, 2):
        raise ValueError("性能基準は960×540・4sppです")
    # Scene.frame は毎回 draw_scene を実行する。SQLite の FrameCache.fetch を経由しない。
    for index in FRAMES:
        save_png(png, scene.frame(index))
    elapsed = []
    for _ in range(3):
        for index in FRAMES:
            start = perf_counter_ns()
            save_png(png, scene.frame(index))
            elapsed.append((perf_counter_ns() - start) / 1e6)
    return median(elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", "pixels", "timing"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 2:
        parser.error("--workers は2以上を指定してください")
    failed = False
    with TemporaryDirectory() as tmp:
        for name, baseline in BUDGET_MS.items():
            path = ROOT / "examples" / (name + ".json")
            if args.mode != "timing":
                verify_pixels(path, args.workers)
            if args.mode != "pixels":
                ms = benchmark(path, Path(tmp) / "frame.png")
                print(f"{name}: {ms:.2f} ms、上限 {baseline * 1.10:.2f} ms", flush=True)
                failed |= ms > baseline * 1.10
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
