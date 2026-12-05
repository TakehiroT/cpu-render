"""実人物の基準ショットと意図的な白飛び・顔見切れをCLIと出力スキーマで照合する。"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from jsonschema import Draft202012Validator
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blink import rebase_scene


def verify(source, output):
    output.mkdir(parents=True, exist_ok=True)
    schema = Draft202012Validator(
        json.loads((ROOT / "diagnostics.schema.json").read_bytes())
    )

    def cli(argv, code=0, seed=None):
        cp = subprocess.run(
            [sys.executable, str(ROOT / "cli.py"), *map(str, argv)],
            capture_output=True,
            text=True,
            env=os.environ
            | ({"PYTHONHASHSEED": str(seed)} if seed is not None else {}),
        )
        assert cp.returncode == code, (argv, cp.returncode, cp.stderr, cp.stdout[:150])
        report = json.loads(cp.stdout)
        schema.validate(report)
        return report

    with TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        doc = json.loads(source.read_bytes())
        rebase_scene(doc, source.parent, root)
        scene = root / "stage.json"
        scene.write_text(json.dumps(doc))
        f = 12

        def quality(name, code):
            return cli(
                ["review", scene, "--frame", f, "--out", output / (name + ".json")],
                code,
            )["frames"][0]

        good = quality("normal", 0)
        assert good["faces"] and good["faces"][0]["pixels"] > 100
        png = output / "sophia.png"
        first = cli(
            ["frame", scene, "--frame", f, "--out", png, "--aov", "all"], seed=1
        )
        other = cli(
            ["frame", scene, "--frame", f, "--out", root / "other.png", "--aov", "all"],
            seed=578,
        )
        for k, art in first["channels"].items():
            assert art["sha256"] == other["channels"][k]["sha256"], k
        ids = np.load(output / first["channels"]["objectId"]["file"])
        y, x = np.array(ids.shape) // 2
        pixel = cli(["inspect", scene, "--frame", f, "--pixel", f"{x},{y}"])
        assert pixel["hit"]["node"] == "sophia" and pixel["hit"]["objectId"] == int(
            ids[y, x]
        )
        with Image.open(png) as img:
            assert list(img.getpixel((int(x), int(y)))) == pixel["rgb"]
        (output / "pixel.json").write_text(
            json.dumps(pixel, ensure_ascii=False, indent=2)
        )
        p = doc["cameras"][doc["shots"][0]["camera"]]
        # 人物の配置はそのままに、注視点だけを画面右へ動かして顔の端を切る。
        p["target"] = [p["target"][0] + 0.50, *p["target"][1:]]
        scene.write_text(json.dumps(doc))
        cropped = quality("cropped", 1)
        assert any(f["code"] == "faceClipped" for f in cropped["findings"]), cropped
        assert 0 < cropped["faces"][0]["insideFraction"] < 0.95, cropped
        cli(
            [
                "frame",
                scene,
                "--frame",
                f,
                "--out",
                output / "cropped.png",
                "--aov",
                "objectId",
            ]
        )
        p["target"][0] -= 0.50
        doc["post"] = [{"op": "tone", "curve": "clamp", "ev": 7}]
        scene.write_text(json.dumps(doc))
        white = quality("overexposed", 1)
        assert {"highlightClipping", "faceOverexposed"} <= {
            s["code"] for s in white["findings"]
        }, white
        cli(
            [
                "frame",
                scene,
                "--frame",
                f,
                "--out",
                output / "overexposed.png",
                "--aov",
                "objectId",
            ]
        )
        print(
            json.dumps(
                {
                    "aovRepeat": 5,
                    "normalFindings": good["findings"],
                    "cropped": cropped,
                    "overexposed": white,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.scene.resolve(), args.output.resolve())
