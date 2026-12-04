"""ポストの時間を同じ入力コマの対測定で比較し、ブルームの解像度依存性を検査する。"""

import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from post import PostStack
from render import get_lib
from scene import open_project


def bloom_test(height):
    y, x = np.ogrid[:height, : height * 16 // 9]
    mask = (abs(x / height - 0.8) < 0.06) & (abs(y / height - 0.5) < 0.3)
    rgb = np.repeat(np.where(mask, 4.0, 0.01).astype("f4")[:, :, None], 3, axis=2)
    h, w, _ = rgb.shape
    if get_lib().post_bloom(rgb.ctypes.data, w, h, 0.035, 0.45, 0.15):
        raise MemoryError
    return np.clip(rgb, 0, 1)


def main():
    low = bloom_test(540)
    high = bloom_test(1080).reshape(540, 2, 960, 2, 3).mean(axis=(1, 3))
    mse = np.mean((low - high) ** 2)
    psnr = -10 * np.log10(mse) if mse else np.inf
    print(f"解像度間 PSNR: {psnr:.2f} dB (下限 40 dB)", flush=True)
    scene = open_project(ROOT / "examples/stage-volume-shadow.json")
    hdr = PostStack([], scene)
    effects = PostStack(
        [
            {"op": "bloom", "radius": 0.035, "strength": 0.25, "streak": 0.1},
            {
                "op": "grade",
                "lift": [0.01, 0, 0.005],
                "gamma": [1.03, 1.02, 1.04],
                "gain": [1.05, 1, 1.05],
                "saturation": 1.08,
            },
            {"op": "lut", "file": "neon.cube"},
            {"op": "lens", "vignette": 0.15, "grain": 0.002, "aberration": 0.01},
        ],
        scene,
    )
    stacks = (None, hdr, effects)
    elapsed = [[] for _ in stacks]
    for repeat in range(7):
        for index in (0, 12, 23, 24, 90, 157, 158, 200, 239):
            # 順序を巡回し、同じコマでの差分を集計する。
            sample = {}
            for n in range(3):
                k = (n + repeat) % 3
                scene.post = stacks[k]
                start = perf_counter_ns()
                scene.frame(index)
                sample[k] = (perf_counter_ns() - start) / 1e6
            if repeat:
                for k in range(3):
                    elapsed[k].append(sample[k] - sample[max(0, k - 1)])
    hdr_ms, post_ms = median(elapsed[1]), median(elapsed[2])
    print(
        f"HDR追加 {hdr_ms:.3f} ms、ブルーム・ストリーク・グレード・LUT・レンズ効果追加 {post_ms:.3f} ms"
    )
    return int(psnr < 40 or hdr_ms > 1.5 or post_ms > 3)


if __name__ == "__main__":
    sys.exit(main())
