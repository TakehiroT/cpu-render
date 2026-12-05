"""実Sophia3体と観客800人の1080p描画・順逆並列再現・速度を検証する。"""
import argparse
import copy
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blink import rebase_scene
from render import save_png
from scene import Scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=ROOT / "examples/stage.json")
    parser.add_argument("--out", type=Path, default=ROOT / "output/phase6/formation")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    source = args.scene.resolve()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    base = json.loads(source.read_text())
    doc = {"version": 1, "frames": 120, "fps": 24, "resolution": [1920, 1080],
           "samples": 2, "mtoon": True, "background": [.007, .01, .025],
           "light": {"direction": [.4, .7, 1], "color": [.8, .9, 1], "ambient": .4, "diffuse": .6,
                     "shadowMap": 512},
           "post": [{"op": "bloom", "radius": .01, "strength": .25}, {"op": "tone", "curve": "neutral"}],
           "nodes": {"floor": {"shape": "plane", "scale": [30, 1, 30], "color": [.02, .028, .045]}},
           "cameras": {"front": {"eye": [0, 1.9, 5.1], "target": [0, 1, -.6], "fov": 38},
                       "side": {"eye": [2.8, 2.0, 5.8], "target": [0, 1, -.6], "fov": 40}},
           "shots": [{"start": 0, "camera": "front", "subjects": ["lead", "left", "right"]},
                     {"start": 60, "camera": "side", "subjects": ["lead", "left", "right"]}],
           "formation": {"members": {}},
           "audience": {"rows": 20, "columns": 40, "count": 800, "seed": 24,
                        "origin": [0, 0, -4], "spacing": [.42, .4], "height": 1.1,
                        "palette": [[.1, .7, 1], [1, .1, .4], [.6, .15, 1]], "strength": 4}}
    for index, name in enumerate(("lead", "left", "right")):
        node = copy.deepcopy(base["nodes"]["sophia"])
        node.pop("lookAt", None)
        for clip in node["clips"]:
            clip["end"] = min(doc["frames"], clip["end"])
            if "firstFrame" in clip:
                clip["firstFrame"] += index * 20
        doc["nodes"][name] = node
    for name, a, b, target in (("lead", [0, 0, 0], [0, 0, -.4], "camera"),
                               ("left", [-1.3, 0, -.7], [-.28, 0, -.5], {"node": "lead", "bone": "head"}),
                               ("right", [1.3, 0, -.7], [.28, 0, -.5], {"node": "lead", "bone": "head"})):
        doc["formation"]["members"][name] = {"position": {"keys": [{"frame": 0, "value": a},
                                                                                {"frame": 119, "value": b}]},
                                            "radius": .52, "lookAt": target}
    rebase_scene(doc, source.parent, root)
    path = root / "stage.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    scene = Scene(path)
    scene.prepare_parallel()
    hashes = {}
    process = None
    if args.video:
        process = subprocess.Popen(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                    "-s", "1920x1080", "-r", "24", "-i", "pipe:0", "-c:v", "libx264", "-crf", "18",
                                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(root / "formation.mp4")], stdin=subprocess.PIPE)
    minimum = float("inf")
    try:
        for frame in range(scene.frames):
            rgb = scene.frame(frame)
            hashes[frame] = hashlib.sha256(rgb).hexdigest()
            if frame in (0, 30, 59, 60, 90, 119):
                save_png(root / f"frame-{frame:04d}.png", rgb)
            if process is not None:
                process.stdin.write(rgb.tobytes())
            transforms = scene.frame_inputs(frame)[3]
            positions = [transforms[name][:3, 3] for name in ("lead", "left", "right")]
            for i in range(3):
                for j in range(i + 1, 3):
                    minimum = min(minimum, float(np.linalg.norm((positions[i]-positions[j])[[0, 2]])))
    finally:
        if process is not None:
            process.stdin.close()
            if process.wait():
                raise RuntimeError("フォーメーション動画の書き出し失敗")
    for frame in reversed(range(scene.frames)):
        assert hashlib.sha256(scene.frame(frame)).hexdigest() == hashes[frame]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for frame, digest in pool.map(lambda f: (f, hashlib.sha256(scene.frame(f)).hexdigest()),
                                      list(range(0, scene.frames, 2)) + list(range(1, scene.frames, 2))):
            assert digest == hashes[frame]
    empty_doc = copy.deepcopy(doc)
    empty_doc["audience"] = False
    no_audience = Scene(path, source=json.dumps(empty_doc).encode())
    no_audience.prepare_parallel()
    solo_doc = copy.deepcopy(empty_doc)
    solo_doc["nodes"] = {k:v for k,v in solo_doc["nodes"].items() if k not in ("left", "right")}
    solo_doc["formation"]["members"] = {"lead": solo_doc["formation"]["members"]["lead"]}
    for shot in solo_doc["shots"]:
        shot["subjects"] = ["lead"]
    solo = Scene(path, source=json.dumps(solo_doc).encode())
    solo.prepare_parallel()
    scenes = {"ソロ": solo, "3体": no_audience, "3体と観客800人": scene}
    times = {name: [] for name in scenes}
    for repeat in range(32):
        for name in list(scenes)[::(-1 if repeat % 2 else 1)]:
            start = perf_counter()
            scenes[name].frame(repeat % 24)
            times[name].append((perf_counter()-start)*1000)
    medians = {name: median(values) for name, values in times.items()}
    report = {"解像度": [1920, 1080], "サンプル数": scene.samples**2, "VRM体数": 3, "観客人数": 800,
              "観客バッチ数": 3, "順逆3並列で完全一致したコマ数": scene.frames, "人物最小水平距離": minimum,
              "指定した半径の合計": 1.04, "フレーム中央値ms": medians, "観客の追加ms": medians["3体と観客800人"]-medians["3体"],
              "測定条件": "同一プロセスで32コマ交互・1080p4サンプル・ウォーム後・PNG/動画保存なし", "RGB": hashes}
    (root / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k != "RGB"}, ensure_ascii=False), flush=True)
    assert minimum >= 1.04 - 1e-5
    assert medians["3体と観客800人"] < 100


if __name__ == "__main__":
    main()
