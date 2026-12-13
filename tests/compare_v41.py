"""同じ移動照明で出力した Sophia の3本から、機能別の比較と実測値をまとめる。"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from verify_v4 import MOVING_LIGHTS, ROOT, comparison_scene

FEATURES = {
    "hairReflection": "character",
    "skinTransmission": "character",
    "dynamicBounce": "lighting",
}


def difference(reference, candidate):
    delta = np.abs(reference.astype(np.float32) - candidate)
    mse = float(np.mean(delta * delta, dtype=np.float64))
    return {
        "pixels": int(np.count_nonzero(delta.max(axis=2))),
        "max": int(delta.max()),
        "psnr": round(10 * math.log10(255**2 / mse), 2) if mse else None,
    }


def panel_scene(doc):
    """人物の外側を向くスポットを、左右の白い反射板に当てる独立した比較シーン。"""
    doc["v4"]["finish"].pop("bloomLights")
    doc["lights"] = []
    for side, name, power, first, last in (
        (-1, "cyan", 32, [0.03, 0.28, 1], [0.02, 0.86, 1]),
        (1, "rose", 26, [1, 0.02, 0.35], [1, 0.06, 0.05]),
    ):
        doc["nodes"][f"board-{name}"] = {
            "shape": "box",
            "translation": [side * 2.05, 1.46, 0.15],
            "scale": [0.05, 2.85, 2.85],
            "color": [0.82] * 3,
        }
        doc["lights"].append(
            {
                "id": name,
                "type": "spot",
                "position": [side * 0.95, 1.45, 0.45],
                "target": [side * 2, 1.46, 0.15],
                "innerConeAngle": 32,
                "outerConeAngle": 51,
                "intensity": power,
                "color": {"keys": [{"frame": 0, "value": first}, {"frame": 27, "value": last}]},
            }
        )
    return doc


def compare(folder):
    from aov_export import _ensure_project_bakes
    from motion_blur import flicker_report
    from render import save_png
    from scene import Scene

    report = {}
    images = {}
    for version in MOVING_LIGHTS:
        scene = json.loads((folder / f"{version}.json").read_text())
        stats = json.loads((folder / f"{version}-metrics.json").read_text())
        if not report:
            report.update(
                resolution=scene["resolution"],
                frames=scene["frames"],
                fps=scene["fps"],
                stills=stats["verifiedFrames"],
            )
        expected = comparison_scene(version)
        expected["resolution"] = report["resolution"]
        if scene != expected or stats["verifiedFrames"] != report["stills"]:
            raise ValueError(f"{version} の比較条件が一致しません")
        images[version] = {}
        for i in report["stills"]:
            with Image.open(folder / f"{version}-{i:03}.png") as image:
                rgb = np.asarray(image.convert("RGB"))
            if hashlib.sha256(rgb).hexdigest() != stats["rgb_sha256"][str(i)]:
                raise ValueError(f"{version} の {i} コマ目の画像が計測時と異なります")
            images[version][i] = rgb
        cuts = [s["start"] for s in scene["shots"]]
        flicker = flicker_report(folder / f"{version}.mp4", cuts=cuts)
        if flicker["frames"] != scene["frames"]:
            raise ValueError(f"{version} の動画の長さが一致しません")
        report[version] = {"medianMs": round(stats["medianSeconds"] * 1000, 2), "flicker": flicker}

    report["fastDifference"] = {i: difference(rgb, images["v41-fast"][i]) for i, rgb in images["v41"].items()}
    for feature, section in FEATURES.items():
        # 画質版の設定から一つだけ外す。比較のためのベイクは本番と分ける。
        path = folder / "v41.json"
        doc = json.loads(path.read_text())
        del doc["v4"][section][feature]
        report[feature] = {}
        with TemporaryDirectory() as work:
            sc = Scene(path, json.dumps(doc).encode(), bakes=Path(work))
            _ensure_project_bakes(sc)
            for i, rgb in images["v41"].items():
                without = sc.frame(i)
                save_png(folder / f"off-{feature}-{i:03}.png", without)
                report[feature][i] = difference(rgb, without)

    # 通常の黒い床では照り返しが小さいため、反射板を置いた別のカットでも間接光を比較する。
    panel = panel_scene(json.loads((folder / "v41.json").read_text()))
    panels = []
    for label in ("on", "off"):
        if label == "off":
            del panel["v4"]["lighting"]["dynamicBounce"]
        with TemporaryDirectory() as work:
            sc = Scene(folder / "panel.json", json.dumps(panel).encode(), bakes=Path(work))
            _ensure_project_bakes(sc)
            panels.append(sc.frame(16))
            save_png(folder / f"panel-{label}.png", panels[-1])
    report["panel"] = {"frame": 16, **difference(*panels)}

    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            "v41-base.mp4",
            "-i",
            "v41.mp4",
            "-filter_complex",
            "hstack=inputs=2",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "comparison.mp4",
        ],
        check=True,
        cwd=folder,
    )
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    template = Path(__file__).with_name("v41_comparison.html").read_text()
    (folder / "index.html").write_text(template.replace("__REPORT__", json.dumps(report)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    sys.path.insert(0, str(ROOT))
    compare(parser.parse_args().out.resolve())
