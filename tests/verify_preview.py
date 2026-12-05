"""Sophiaステージを一時コピーし、本番書き出しと実ブラウザの画素・再生・編集反映を測る。"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blink import rebase_scene
from scene import open_project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "modules", "screenshot"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cli = [sys.executable, str(ROOT / "cli.py")]
    with TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        scene = args.scene.resolve()
        doc = json.loads(scene.read_bytes())
        rebase_scene(doc, scene.parent, root)
        # 30fps素材を用い、24fps表示の閾値で丸め誤差の合否を判定しない。
        doc["fps"] = 30
        source = root / "stage.json"
        source.write_text(json.dumps(doc))
        report = root / "render.json"
        subprocess.run(
            [
                *cli,
                "render",
                str(source),
                "--out",
                str(root / "stage.mp4"),
                "--manifest",
                str(report),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        g = json.loads(report.read_bytes())
        indices = {
            0,
            doc["frames"] - 1,
            *(s["start"] for s in doc["shots"]),
            *(s["start"] - 1 for s in doc["shots"][1:]),
        }
        expected = {i: g["rgb_sha256"][i] for i in sorted(indices)}
        for i, hash_ in expected.items():
            png = root / "frame.png"
            subprocess.run(
                [*cli, "frame", str(source), "--frame", str(i), "--out", str(png)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            with Image.open(png) as img:
                assert hashlib.sha256(img.convert("RGB").tobytes()).hexdigest() == hash_
        w, h = doc["resolution"]
        draft = root / "draft.json"
        draft.write_text(
            json.dumps(
                doc
                | {
                    "resolution": [max(2, 2 * round(v / 4)) for v in (w, h)],
                    "samples": 1,
                }
            )
        )
        low = open_project(draft)
        golden = root / "golden.json"
        golden.write_text(
            json.dumps(
                {
                    "frames": expected,
                    "draftWidth": low.w,
                    "width": w,
                    "draft": hashlib.sha256(low.frame(0)).hexdigest(),
                }
            )
        )
        with subprocess.Popen(
            [*cli, "preview", str(source), "--no-open"],
            stdout=subprocess.PIPE,
            text=True,
        ) as server:
            try:
                url = json.loads(server.stdout.readline())["url"]
                subprocess.run(
                    [
                        "node",
                        str(ROOT / "tests/verify_preview.mjs"),
                        url,
                        str(source),
                        str(golden),
                        str(args.modules.resolve()),
                        str(args.screenshot.resolve()),
                    ],
                    check=True,
                )
            finally:
                server.terminate()
                server.wait(timeout=15)


if __name__ == "__main__":
    main()
