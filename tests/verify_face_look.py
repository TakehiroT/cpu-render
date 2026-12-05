"""手元のSophiaで顔ルックのA/B、任意順・並列再現、追加時間を計測する。"""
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
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blink import rebase_scene
from scene import Scene
from render import save_png


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=ROOT / "examples/stage.json")
    parser.add_argument("--out", type=Path, default=ROOT / "output/phase5/face")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.scene.resolve()
    doc = json.loads(source.read_text())
    # 計測専用台本：Sophiaと既存BVH・カメラを残し、他の人物や演出と分離する。
    doc["nodes"] = {"sophia": doc["nodes"]["sophia"]}
    doc["mtoon"] = True
    for shot in doc["shots"]:
        shot["subjects"] = ["sophia"]
    for key in ("mastering", "profiles", "captions", "lyrics", "stageEffects", "motionBlur", "post", "timeline", "audio"):
        doc.pop(key, None)
    doc["light"] = {"direction": [.55, .65, 1], "color": [1, .95, .9],
                    "ambient": .3, "diffuse": .7, "shadowMap": 0}
    rebase_scene(doc, source.parent, args.out)
    scenes = {}
    settings = {"off": False, "look": {"hairShadow": {"opacity": 0}}, "on": {},
                "normal": {"catchlight": {"strength": 0}, "hairShadow": {"opacity": 0}},
                "eye": {"normal": {"strength": 0}, "hairShadow": {"opacity": 0}},
                "hair": {"normal": {"strength": 0}, "catchlight": {"strength": 0}}}
    for name, spec in settings.items():
        d = copy.deepcopy(doc)
        if spec is not False:
            d["faceLook"] = spec
        else:
            d.pop("faceLook", None)
        path = args.out / (name + ".json")
        path.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n")
        scenes[name] = Scene(path)
    off, on = scenes["off"], scenes["on"]
    selected = sorted({0, off.frames // 2, off.frames - 1, *[s["start"] for s in off.shots]})
    hashes = {}
    process = None
    if args.video:
        process = subprocess.Popen(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "rawvideo",
                                    "-pix_fmt", "rgb24", "-s", f"{off.w * 2}x{off.h}", "-r", str(off.fps),
                                    "-i", "pipe:0", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                                    "-movflags", "+faststart", str(args.out / "ab.mp4")], stdin=subprocess.PIPE)
    indices = list(range(off.frames)) if args.video else selected
    try:
        for i in indices:
            a, b = off.frame(i), on.frame(i)
            hashes[i] = hashlib.sha256(b).hexdigest()
            if i in selected:
                save_png(args.out / f"off-{i:04d}.png", a)
                save_png(args.out / f"on-{i:04d}.png", b)
                Image.fromarray(np.concatenate([a, b], axis=1)).save(args.out / f"ab-{i:04d}.png")
            if process is not None:
                process.stdin.write(np.concatenate([a, b], axis=1).tobytes())
    finally:
        if process is not None:
            process.stdin.close()
            if process.wait():
                raise RuntimeError("A/B動画の書き出し失敗")
    on.prepare_parallel()
    for i in reversed(indices):
        assert hashlib.sha256(on.frame(i)).hexdigest() == hashes[i]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, value in pool.map(lambda i: (i, hashlib.sha256(on.frame(i)).hexdigest()), indices[::2] + indices[1::2]):
            assert value == hashes[i]
    differences = {}
    baseline = off.frame(0).astype(int)
    for name in ("normal", "eye", "hair"):
        rgb = scenes[name].frame(0)
        save_png(args.out / (name + ".png"), rgb)
        differences[name] = int(np.count_nonzero(np.any(rgb != baseline, axis=2)))
        assert differences[name] > 0
    for scene in scenes.values():
        scene.frame(0)
    timings = {name: [] for name in ("off", "look", "on")}
    for repeat in range(32):
        for name in list(timings)[::(-1 if repeat % 2 else 1)]:
            start = perf_counter()
            scenes[name].frame(repeat % 24)
            timings[name].append((perf_counter() - start) * 1000)
    times = {name: median(samples) for name, samples in timings.items()}
    report = {"台本": str(source), "解像度": [off.w, off.h], "サンプル数": off.samples ** 2,
              "各効果の変更画素数": differences, "順逆並列完全一致コマ数": len(indices),
              "中央値ms": times, "法線と瞳の追加ms": times["look"] - times["off"],
              "髪影込み追加ms": times["on"] - times["off"],
              "性能条件": "同一プロセス・ウォームアップ後・無効/顔のみ/髪影込みを交互に各32コマ。PNG保存を含まない。",
              "順再生RGB": hashes}
    (args.out / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k:v for k,v in report.items() if k != "順再生RGB"}, ensure_ascii=False), flush=True)
    if times["look"] - times["off"] > 1:
        raise RuntimeError("顔法線と瞳の追加時間が1msを超過")


if __name__ == "__main__":
    main()
