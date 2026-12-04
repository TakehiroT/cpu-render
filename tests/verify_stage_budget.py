"""Sophia の同じコマで機能を有効化したときの追加描画時間を交互に測定する。"""

import copy
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scene import Scene

SOURCE = ROOT / "examples/stage.json"
FRAMES = (1, 12, 23, 24, 90, 157, 158, 200, 239)


def scene(doc):
    return Scene(SOURCE, json.dumps(doc).encode())


def paired(base, enabled):
    scenes = (scene(base), scene(enabled))
    times = []
    for repeat in range(5):
        for f in FRAMES:
            elapsed = [0.0, 0.0]
            for i in (0, 1) if repeat % 2 else (1, 0):
                start = perf_counter_ns()
                scenes[i].frame(f)
                elapsed[i] = (perf_counter_ns() - start) / 1e6
            if repeat:
                times.append(elapsed[1] - elapsed[0])
    return median(times)


def light_rig():
    rig = json.loads((ROOT / "examples/lights.json").read_text())["lights"][:2]
    for j in range(30):
        x, z = (j % 10 - 4.5) * 0.65, (-2.9, -0.6, 1.3)[j // 10]
        local = (
            dict(type="tube", start=[x, 0.4, z], end=[x, 0.95, z], radius=0.025)
            if j % 3 == 0
            else dict(type="point", position=[x, 1.15, z])
        )
        rig.append(
            dict(
                id=f"fixture-{j:02}",
                intensity=0.4,
                range=1.25,
                color=([0.05, 0.6, 1.0], [1.0, 0.03, 0.25])[j % 2],
                **local,
            )
        )
    return rig


def mirror_shot(doc):
    doc = copy.deepcopy(doc)
    doc["nodes"] = {k: v for k, v in doc["nodes"].items() if k in ("sophia", "floor")}
    floor = doc["nodes"]["floor"]
    floor.update(translation=[0, 0, 0], scale=[180, 1, 180])
    doc["cameras"] = {
        "wide": {
            "eye": [0, 1.4, 4.2],
            "target": [0, 1.17, 0],
            "near": 0.05,
            "far": 100,
            "fov": 40,
        }
    }
    doc["shots"] = [{"start": 0, "camera": "wide"}]
    mask = copy.deepcopy(doc)
    mask["nodes"]["floor"]["color"] = [0, 0, 0]
    mask["nodes"]["floor"]["emission"] = [1, 1, 1]
    mask["background"] = [0, 0, 0]
    # 被写体が床を隠す画素を除き、床そのものの被覆率を数える。
    bright = scene(mask)
    mask["nodes"]["floor"]["emission"] = [0, 0, 0]
    dark = scene(mask)
    fraction = min(np.any(bright.frame(f) != dark.frame(f), axis=2).mean() for f in FRAMES)
    if fraction < 0.5:
        raise ValueError(f"反射床の面積が不足しています: {fraction:.1%}")
    reflector = {
        "position": [0, 0, 0],
        "normal": [0, 1, 0],
        "size": [180, 180],
        "reflectivity": 0.3,
        "roughness": 0.18,
        "wetness": 0.85,
    }
    return doc, doc | {"reflectors": [reflector]}, float(fraction)


def main():
    doc = json.loads(SOURCE.read_text())
    dry, wet, coverage = mirror_shot(doc)
    measurements = [
        ("32灯（影付き2灯）", paired(doc, doc | {"lights": light_rig()}), 5),
        (f"反射床 最小 {coverage:.1%}", paired(dry, wet), 10),
        ("MToon（輪郭線込み）", paired(doc, doc | {"mtoon": True}), 4),
    ]
    for name, ms, limit in measurements:
        print(f"{name}: 中央値 +{ms:.3f} ms（上限 {limit} ms）")
    return int(any(ms > limit for _, ms, limit in measurements))


if __name__ == "__main__":
    sys.exit(main())
