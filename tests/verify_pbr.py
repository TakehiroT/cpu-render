"""Khronos GLBを自作コアとThree.jsで描き、照明別の誤差と輪郭IoUを測る。"""

import argparse
import json
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from render import Material, save_png
from scene import Scene


class MaskScene(Scene):
    def geometry(self, *args, **kwargs):
        for batch in super().geometry(*args, **kwargs):
            white = Material()
            white.base_factor[:] = (1, 1, 1, 1)
            white.mode, white.cutoff, white.double_sided = 1, -1, batch.mat.double_sided
            batch.mat = white
            batch.color = np.ones_like(batch.color)
            yield batch


def linear(rgb):
    c = rgb / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def metrics(rgb, reference, a, b):
    mask = a | b
    diff = (rgb.astype(float) - reference) / 255
    ldiff = linear(rgb) - linear(reference)
    # 4x4の線形光量を平均し、シルエットを含むブロックを比較する。
    low = ldiff.reshape(128, 4, 128, 4, 3).mean(axis=(1, 3))
    coverage = mask.reshape(128, 4, 128, 4).any(axis=(1, 3))

    def psnr(data):
        return float(-10 * np.log10(np.mean(data**2)))

    return {
        "iou": (a & b).sum().item() / mask.sum().item(),
        "srgbPSNR": psnr(diff[mask]),
        "linearPSNR4x": psnr(low[coverage]),
        "linearBias": float(np.max(abs(ldiff[mask].mean(axis=0)))),
    }


def run(assets, modules, out):
    out.mkdir(exist_ok=True, parents=True)
    reports = {}
    baked = set()
    hdr = assets / "studio_small_09_1k.hdr"
    for name in ("MetalRoughSpheres", "DamagedHelmet"):
        model = assets / (name + ".glb")
        for mode in ("direct", "ibl", "combined"):
            stem = name + "-" + mode
            path = out / (stem + ".json")
            pbr = (
                {}
                if mode == "direct"
                else {
                    "intensity": 0.75,
                    "environment": {
                        "file": str(hdr),
                        "resolution": 128,
                        "samples": 128,
                    },
                }
            )
            direct = 0 if mode == "ibl" else 2.2
            doc = {
                "version": 1,
                "frames": 1,
                "fps": 24,
                "samples": 1,
                "resolution": [512, 512],
                "background": [0.012, 0.018, 0.028],
                "pbr": pbr,
                "nodes": {"subject": {"model": str(model)}},
                "light": {
                    "direction": [-0.45, 0.7, 1],
                    "color": [1] * 3,
                    "ambient": 0,
                    "diffuse": direct,
                },
                "cameras": {
                    "main": {
                        "eye": [0, 0, 4.2 if name == "DamagedHelmet" else 18],
                        "target": [0, 0, 0],
                        "fov": 34,
                        "near": 0.1,
                        "far": 100,
                    }
                },
                "shots": [{"start": 0, "camera": "main", "subjects": ["subject"]}],
            }
            path.write_text(json.dumps(doc))
            scene = Scene(path)
            if scene.ibl and scene.ibl.identity not in baked:
                first = scene.ibl.bake()
                blob = scene.ibl.path.read_bytes()
                second = scene.ibl.bake()
                assert (
                    blob == scene.ibl.path.read_bytes()
                    and first["sha256"] == second["sha256"]
                )
                print(
                    "IBLベイク2回一致",
                    hashlib.sha256(blob).hexdigest(),
                    len(blob),
                    flush=True,
                )
                baked.add(scene.ibl.identity)
            render = scene.frame(0)
            mask = (
                MaskScene(path, json.dumps(doc | {"background": [0, 0, 0]}).encode())
                .frame(0)
                .any(axis=2)
            )
            save_png(out / (stem + ".png"), render)
            ref = out / (stem + "-ref.png")
            subprocess.run(
                [
                    "node",
                    ROOT / "tests/pbr_reference.mjs",
                    model,
                    ref,
                    modules,
                    hdr if pbr else "-",
                    str(direct),
                ],
                check=True,
            )
            other = np.asarray(Image.open(ref).convert("RGB"))
            reference_mask = (
                np.asarray(Image.open(str(ref) + ".mask.png").convert("L")) > 127
            )
            result = metrics(render, other, mask, reference_mask)
            reports[stem] = result
            print(stem, json.dumps(result), flush=True)
    # 独立レンダラーとの比較と物理量の試験は別々に評価する。
    (out / "comparison.json").write_text(json.dumps(reports, indent=2) + "\n")
    for name, result in reports.items():
        floor = (
            29
            if name == "MetalRoughSpheres-direct"
            else 24
            if name.startswith("MetalRoughSpheres")
            else 18
        )
        assert (
            result["iou"] >= 0.99
            and result["srgbPSNR"] >= floor
            and result["linearPSNR4x"] >= 25
            and result["linearBias"] < 0.015
        ), (name, result)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("assets", "modules", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.assets.resolve(), args.modules.resolve(), args.out.resolve())
