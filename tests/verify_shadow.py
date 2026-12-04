"""固定カメラの舞台で踊るSophiaと静止物の影を同条件で比較する。"""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scene import Scene


def main():
    stage = json.loads((ROOT / "examples/stage.json").read_text())
    sophia = stage["nodes"]["sophia"]
    sophia["translation"] = [2.8, 0, 0]
    sophia["model"] = str((ROOT / "examples" / sophia["model"]).resolve())
    clip = sophia["clips"][0]
    clip["bvh"] = str((ROOT / "examples" / clip["bvh"]).resolve())
    count = 24
    clip["end"] = count
    config = {
        "version": 1,
        "frames": count,
        "fps": 12,
        "samples": 1,
        "resolution": [480, 320],
        "light": {
            "direction": [-0.52, 0.84, 0.47],
            "shadowMap": 256,
            "ambient": 0.35,
            "diffuse": 0.8,
        },
        "nodes": {
            "floor": {"shape": "plane", "scale": [5, 1, 4], "color": [0.8] * 3},
            "post": {
                "shape": "box",
                "scale": [0.30, 0.9, 0.35],
                "translation": [-0.65, 0.45, 0],
                "color": [0.8, 0.1, 0.1],
            },
            "sophia": sophia,
        },
        "cameras": {
            "main": {"eye": [0.4, 2.6, 4.8], "target": [0.4, 0.25, 0], "fov": 40}
        },
        "shots": [{"start": 0, "camera": "main"}],
    }
    out = ROOT / "output/dance-studio"
    out.mkdir(exist_ok=True, parents=True)
    bounds = [[-2.6, -0.3, -2.1], [4.7, 2.5, 2.1]]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.json"

        def load():
            path.write_text(json.dumps(config))
            return Scene(path)

        dynamic = load()
        config["shots"][0]["shadowBounds"] = bounds
        fixed = load()
        config["light"]["shadowMap"] = 512
        fixed512 = load()
        config["light"]["shadowMap"] = 256
        del config["nodes"]["post"]
        control = load()
        clean = control.frame(0)
        sample = fixed.frame(0)
        # 静止物を取り除いた対照との差のうち、床と同じ無彩色の領域が投影された影。
        mask = ((clean.astype(float) - sample).mean(2) > 16) & (
            np.ptp(sample, axis=2) < 3
        )
        mask = (
            np.asarray(
                Image.fromarray(mask).convert("L").filter(ImageFilter.MaxFilter(9))
            )
            > 0
        )
        assert mask.sum() > 50
        regions = {}
        for name, scene in [
            ("auto_fit", dynamic),
            ("fixed", fixed),
            ("fixed_512", fixed512),
            ("no_post", control),
        ]:
            stack = np.stack(
                [
                    scene.frame(f)[mask].astype(np.float32).mean(axis=1)
                    for f in range(count)
                ]
            )
            regions[name] = stack

        # 対照の同領域でSophiaの体や投影影が動いていないことを確認する。
        def metrics(stack):
            return {
                "changed_pixels": int((np.ptp(stack, axis=0) > 2).sum()),
                "mean_temporal_std": round(float(stack.std(axis=0).mean()), 4),
                "mean_dark_pixels": round(
                    float((stack < (clean[mask].mean(1) - 16)).sum(1).mean()), 2
                ),
            }

        stats = {k: metrics(v) for k, v in regions.items()}
        stats.update(frames=count, roi_pixels=int(mask.sum()))
        assert stats["no_post"]["changed_pixels"] == 0, stats
        assert (
            stats["fixed"]["changed_pixels"] == 0 < stats["auto_fit"]["changed_pixels"]
        ), stats
        # 影が消えて数値だけが改善していないことを輪郭の位置・濃度でも確認する。
        reference = clean[mask].mean(1)
        a = regions["auto_fit"] < reference - 16
        b = regions["fixed"] < reference - 16
        iou = np.count_nonzero(a & b) / np.count_nonzero(a | b)
        stats["shadow_silhouette_iou"] = round(iou, 4)
        assert iou > 0.85, stats
        floor = mask & (np.ptp(sample, axis=2) < 3)
        for name in ("auto_fit", "fixed", "fixed_512"):
            contrasts = []
            for patch in regions[name]:
                image = np.zeros(mask.shape, np.float32)
                image[mask] = patch
                shadow = image < clean.mean(axis=2) - 16
                for axis in (0, 1):
                    adjacent = floor & np.roll(floor, 1, axis=axis)
                    edge = adjacent & (shadow != np.roll(shadow, 1, axis=axis))
                    contrasts.extend(abs(image - np.roll(image, 1, axis=axis))[edge])
            assert contrasts
            stats[name]["edge_contrast_8bit"] = round(float(np.mean(contrasts)), 2)
        assert (
            stats["fixed_512"]["changed_pixels"] == 0
            and stats["fixed_512"]["edge_contrast_8bit"]
            >= 0.9 * stats["auto_fit"]["edge_contrast_8bit"]
        ), stats
        (out / "shadow-test.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(stats)


if __name__ == "__main__":
    main()
