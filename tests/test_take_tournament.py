"""演出候補の仮描画、人の選択ログ、1080p採用台本、完全再生成をCLIで確認する。"""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg が必要です")
class TakeTournamentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        # 並行実装中の別系列の編集から分離し、同一のエンジン指紋で再生成を試す。
        self.engine = self.root / "engine"
        self.engine.mkdir()
        for path in ROOT.iterdir():
            if path.suffix in (".py", ".so", ".json"):
                shutil.copy2(path, self.engine / path.name)
        self.scene = self.root / "scene.json"
        doc = {
            "version": 1,
            "frames": 4,
            "fps": 24,
            "samples": 1,
            "resolution": [96, 64],
            "background": [0.02, 0.03, 0.08],
            "light": {"direction": [-0.5, 0.8, 0.6], "ambient": 0.45, "diffuse": 0.55},
            "nodes": {
                "performer": {
                    "shape": "sphere",
                    "translation": [0, 0.6, 0],
                    "scale": [0.6, 1.2, 0.6],
                    "color": [0.3, 0.55, 0.9],
                }
            },
            "cameras": {"main": {"eye": [0, 0.8, 3], "target": [0, 0.6, 0], "fov": 40}},
            "shots": [{"start": 0, "camera": "main", "subjects": ["performer"]}],
        }
        self.scene.write_text(json.dumps(doc))

    def cli(self, *args):
        proc = subprocess.run(
            [sys.executable, str(self.engine / "cli.py"), "direct", *map(str, args)],
            capture_output=True,
            text=True,
        )
        result = json.loads(proc.stdout or proc.stderr)
        return proc, result

    def proposed(self, count=4):
        folder = self.root / "takes"
        proc, result = self.cli(
            "propose", self.scene, "--count", count, "--out-dir", folder, "--seed", 7
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        manifest = json.loads((folder / "manifest.json").read_bytes())
        self.assertEqual(len(manifest["topFour"]), 4)
        self.assertEqual(result["candidates"], count)
        return folder, manifest

    def test_propose_choose_reproduce_and_render_1080p(self):
        folder, manifest = self.proposed(24)
        self.assertEqual(manifest["productionResolution"], [1920, 1080])
        page = (folder / "comparison.html").read_text()
        self.assertEqual(page.count("<video "), 4)
        self.assertFalse((self.root / "preferences.json").exists())
        identifier = manifest["topFour"][0]
        chosen = next(c for c in manifest["candidates"] if c["id"] == identifier)
        self.assertEqual(len(chosen["frameSha256"]), 4)
        self.assertTrue((folder / chosen["previewVideo"]).is_file())
        target, preferences = (
            self.root / "accepted.json",
            self.root / "preferences.json",
        )
        proc, _ = self.cli(
            "choose",
            folder / "manifest.json",
            "--candidate",
            identifier,
            "--selected-by",
            "test-human",
            "--preferences",
            preferences,
            "--out",
            target,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        log = json.loads(preferences.read_bytes())
        self.assertEqual(log["selections"][0]["source"], "human")
        self.assertEqual(log["selections"][0]["selectedBy"], "test-human")
        self.assertEqual(json.loads(target.read_bytes())["resolution"], [1920, 1080])
        proc, _ = self.cli(
            "choose",
            folder / "manifest.json",
            "--candidate",
            identifier,
            "--selected-by",
            "test-human",
            "--preferences",
            preferences,
            "--out",
            target,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertEqual(len(json.loads(preferences.read_bytes())["selections"]), 1)
        reproduced = self.root / "reproduced"
        proc, result = self.cli(
            "reproduce",
            folder / "manifest.json",
            "--candidate",
            identifier,
            "--out-dir",
            reproduced,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertTrue(result["ok"])
        self.assertEqual(result["frames"], 4)
        output = self.root / "production.png"
        proc = subprocess.run(
            [
                sys.executable,
                str(self.engine / "scene.py"),
                "frame",
                str(target),
                "--frame",
                "2",
                "--out",
                str(output),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        from PIL import Image

        with Image.open(output) as image:
            self.assertEqual(image.size, (1920, 1080))
        next_folder = self.root / "next-song"
        proc, _ = self.cli(
            "propose",
            self.scene,
            "--count",
            4,
            "--seed",
            8,
            "--preferences",
            preferences,
            "--out-dir",
            next_folder,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        prior = json.loads((next_folder / "manifest.json").read_bytes())[
            "parameterPrior"
        ]
        self.assertNotEqual(
            prior,
            {
                "yawDegrees": 0.0,
                "distance": 1.0,
                "elevation": 0.0,
                "lightGain": 1.0,
                "lightYawDegrees": 0.0,
                "motionOffsetFrames": 0,
            },
        )

    def test_choreo_motion_offsets_are_applied_and_regenerate(self):
        from test_master_check import humanoid

        self.scene = humanoid(self.root)
        path = self.root / "choreo.json"
        doc = json.loads(path.read_bytes())
        doc["sources"]["slide"].update(firstFrame=7, lastFrame=38)
        path.write_text(json.dumps(doc))
        folder, manifest = self.proposed(8)
        self.assertTrue(any(c["motionOffsetApplied"] for c in manifest["candidates"]))
        candidate = next(
            c
            for c in manifest["candidates"]
            if c["id"] in manifest["topFour"] and c["motionOffsetApplied"]
        )
        proc, result = self.cli(
            "reproduce",
            folder / "manifest.json",
            "--candidate",
            candidate["id"],
            "--out-dir",
            self.root / "motion-repeat",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertEqual(result["frames"], 48)

    def test_changed_candidate_and_engine_are_rejected(self):
        folder, manifest = self.proposed()
        identifier = manifest["topFour"][0]
        chosen = next(c for c in manifest["candidates"] if c["id"] == identifier)
        path = folder / chosen["productionScene"]
        data = path.read_bytes()
        path.write_bytes(data + b"\n")
        proc, result = self.cli(
            "reproduce",
            folder / "manifest.json",
            "--candidate",
            identifier,
            "--out-dir",
            self.root / "changed",
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("ハッシュ", result["error"])
        path.write_bytes(data)
        with (self.engine / "director.py").open("a") as stream:
            stream.write("\n# test engine revision\n")
        proc, result = self.cli(
            "reproduce",
            folder / "manifest.json",
            "--candidate",
            identifier,
            "--out-dir",
            self.root / "changed-engine",
        )
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(result["path"], "$.renderer")
