"""Sophiaの同一舞台・同一カメラをv3、v4、v4.1で描き、比較用の素材を保存する。"""

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOVING_LIGHTS = ("v41-base", "v41", "v41-fast")


def comparison_scene(version="v3"):
    examples = ROOT / "examples"
    doc = json.loads((examples / "stage.json").read_text())
    doc.pop("$schema")
    doc.pop("audio")
    doc.update(
        frames=96, resolution=[1920, 1080], mtoon=True, faceLook={}, pbr={}, background=[0.009, 0.012, 0.042]
    )
    nodes = doc["nodes"]
    for name in list(nodes)[list(nodes).index("sophia") + 1 :]:
        del nodes[name]
    actor = nodes["sophia"]
    actor["model"] = str((examples / actor["model"]).resolve())
    clip = actor["clips"][0]
    clip.update(bvh=str((examples / clip["bvh"]).resolve()), end=doc["frames"])
    actor.update(
        springBone=True,
        lookAt={"target": "camera"},
        expressions={
            "happy": 0.22,
            "aa": {
                "keys": [
                    {"frame": i, "value": v}
                    for i, v in [(0, 0.16), (13, 0.45), (26, 0.1), (45, 0.3), (74, 0.08)]
                ]
            },
        },
    )
    doc["cameras"] = {
        "portrait": doc["cameras"]["portrait"],
        "bust": {
            "eye": [0.22, 1.40, 2.05],
            "targetNode": "sophia",
            "targetBone": "head",
            "target": [0, -0.13, 0],
            "fov": 32,
        },
        "wide": {
            "eye": [-0.1, 1.06, 3.92],
            "targetNode": "sophia",
            "targetBone": "hips",
            "target": [0, -0.04, 0],
            "fov": 35,
        },
    }
    doc["shots"] = [
        {"start": start, "camera": cam, "subjects": ["sophia"]}
        for start, cam in zip((0, 28, 60), doc["cameras"])
    ]
    for name, node in nodes.items():
        if name.startswith(("tube", "diagonal")):
            node["emission"] = [c * 6 for c in node["emission"]]
    nodes["deck"]["material"] = {
        "preset": "obsidian_marble",
        "size": 128,
        "seed": 17,
        "roughness": 0.39,
        "aoReceive": 1,
    }
    doc["lights"] = [
        {
            "id": "cyan",
            "type": "point",
            "position": [-1.9, 1.9, -1.3],
            "color": [0.05, 0.62, 1],
            "intensity": 2.1,
            "range": 5,
        },
        {
            "id": "rose",
            "type": "point",
            "position": [1.75, 1.25, -1.1],
            "color": [1.0, 0.055, 0.32],
            "intensity": 1.65,
            "range": 5,
        },
    ]
    doc["light"].update(ambient=0.29, diffuse=0.64, direction=[-0.6, 0.64, 0.57])
    doc["giProbe"] = {"position": [0, 1.3, 0.7], "intensity": 0.65, "faceSize": 32}
    doc["post"] = [
        {"op": "resolve", "mode": "karis"},
        {"op": "dof", "focusNode": "sophia", "focusBone": "leftEye", "fStop": 6.3, "maxRadius": 9},
        {"op": "bloom", "strength": 0.12, "radius": 0.045},
        {"op": "tone", "curve": "neutral", "ev": -0.12},
        {"op": "lens", "vignette": 0.12},
        {"op": "dither", "seed": 42},
    ]
    if version in ("v4", "v4-stage", *MOVING_LIGHTS):
        doc["v4"] = json.loads((ROOT / "examples/v4.json").read_text())["v4"]
        doc["v4"]["character"]["materials"] = {
            "Material_head.001": {"role": "skin"},
            "Sophia Cyber Arm Metal": {"role": "metal", "specular": 0.95, "roughness": 0.21},
            "Sophia Jacket Strap Finish": {"role": "leather"},
            "Sophia Pocket Flap Finish": {"role": "enamel"},
            "Sophia Chest Cross Webbing": {"role": "cloth"},
        }
        doc["v4"]["finish"]["bloomSources"].update(
            {name: 0.42 for name in doc["nodes"] if name.startswith("tube")}
        )
    if version == "v4-stage":
        # 円柱デッキの上面に合わせる。通常の v4 と Unity 比較の設定は変えない。
        x, y, z = nodes["deck"]["translation"]
        width, height, depth = nodes["deck"]["scale"]
        doc["reflectors"] = [
            {
                "position": [x, y + height / 2, z],
                "normal": [0, 1, 0],
                "size": [width, depth],
                "reflectivity": 0.22,
                "roughness": 0.24,
                "wetness": 0.66,
            }
        ]
        doc["gtao"] = {"enabled": True, "radiusSmall": 0.065, "radiusLarge": 0.29, "strength": 0.44}
    if version in MOVING_LIGHTS:
        # 比較の両側で同じライトを前後に動かす。固定灯はベイク、移動灯は直接光の対象。
        for lamp, side in zip(doc["lights"], (-1, 1), strict=True):
            path = [
                (0, 1.7, 1.65, -1.05),
                (16, 1.35, 1.92, 0.52),
                (36, 1.65, 1.18, -0.28),
                (52, 1.33, 1.65, -1.28),
                (76, 1.58, 1.28, 0.72),
                (95, 1.7, 1.65, -1.05),
            ]
            lamp["position"] = {
                "keys": [
                    {"frame": frame, "value": [side * x, y, -z if side > 0 else z]} for frame, x, y, z in path
                ]
            }
    if version in ("v41", "v41-fast"):
        doc["v4"]["character"].update(hairReflection=0.9, skinTransmission=0.85)
        doc["v4"]["lighting"]["dynamicBounce"] = 3.0
    if version == "v41-fast":
        doc["shading"] = "pixel"
        doc["v4"]["sampling"]["singleSampleHistory"] = True
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", choices=["v3", "v4", "v4-stage", *MOVING_LIGHTS], required=True)
    parser.add_argument("--stills", nargs="+", type=int, default=[0, 16, 45, 64, 76, 95])
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--height", default=1080, type=int, choices=[540, 720, 1080, 2160])
    args = parser.parse_args()
    sys.path.insert(0, str(args.engine.resolve()))
    from render import save_png
    from scene import Scene, frame_digest

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    doc = comparison_scene(args.version)
    doc["resolution"] = [args.height * 16 // 9, args.height]
    path = out / (args.version + ".json")
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    subprocess.run([sys.executable, str(args.engine / "cli.py"), "--no-build", "bake", str(path)], check=True)
    check = subprocess.check_output(
        [sys.executable, str(args.engine / "cli.py"), "--no-build", "check", str(path)]
    )
    verified = json.loads(check)["frames_sha256"]
    sc = Scene(path)
    output = None
    if args.video:
        output = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{sc.w}x{sc.h}",
                "-r",
                str(sc.fps),
                "-i",
                "pipe:0",
                "-c:v",
                "libx264",
                "-crf",
                "14",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out / (args.version + ".mp4")),
            ],
            stdin=subprocess.PIPE,
        )
    times, hashes = [], {}
    try:
        for i in range(sc.frames) if args.video else args.stills:
            start = time.perf_counter()
            rgb = sc.frame(i)
            times.append(time.perf_counter() - start)
            hashes[i] = hashlib.sha256(rgb).hexdigest()
            if i in args.stills:
                save_png(out / f"{args.version}-{i:03}.png", rgb)
            if output:
                output.stdin.write(rgb)
    finally:
        if output:
            output.stdin.close()
            if output.wait():
                raise RuntimeError("比較動画のエンコードに失敗しました")
    if args.video and frame_digest(hashes.values()) != verified:
        raise RuntimeError("check と動画のRGBが一致しません")
    for i in reversed(args.stills):
        if hashlib.sha256(sc.frame(i)).hexdigest() != hashes[i]:
            raise RuntimeError(f"{i}コマ目の再描画が一致しません")
    stats = {
        "coldSeconds": times[0],
        "medianSeconds": statistics.median(times[1:] or times),
        "verifiedFrames": args.stills,
        "frames_sha256": verified,
    }
    print(stats)
    (out / (args.version + "-metrics.json")).write_text(
        json.dumps({**stats, "rgb_sha256": hashes}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
