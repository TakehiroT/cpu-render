"""遮蔽・光源・材質・キャッシュと診断スキーマを、数値のわかるシーンで検査する。"""

import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from jsonschema import Draft202012Validator
from PIL import Image

from diagnostics import Frame, aovs, contact_sheet, explain
from frame_cache import FrameCache, collect
from scene import open_project
from shot_quality import measure
from test_scene import fixture


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.path = self.root / "scene.json"
        self.db = self.root / "frames.sqlite"
        self.schema = Draft202012Validator(
            json.loads(
                Path(__file__)
                .resolve()
                .parents[1]
                .joinpath("diagnostics.schema.json")
                .read_bytes()
            )
        )
        self.doc = fixture()
        self.doc.update(
            nodes={
                "panel": {
                    "shape": "box",
                    "scale": [2, 2, 0.2],
                    "color": [0.4, 0.6, 0.8],
                }
            },
            shots=[{"start": 0, "camera": "front"}],
            samples=2,
            cameras={"front": {"eye": [0, 0, 3], "target": [0, 0, 0], "fov": 40}},
        )
        self.doc["light"] = {"direction": [0, 0, 1], "ambient": 0.1, "diffuse": 0.2}
        self.doc["lights"] = [
            {
                "id": "near",
                "type": "point",
                "position": [0, 0, 2],
                "intensity": 1,
                "range": 4,
                "color": [1, 0, 0],
            },
            {
                "id": "far",
                "type": "point",
                "position": [0, 0, 12],
                "intensity": 2,
                "range": 1,
                "color": [0, 1, 0],
            },
        ]
        self.args = SimpleNamespace(
            input=self.path,
            frame=0,
            cache=self.db,
            bakes=None,
            out=self.root / "image.png",
            aov=["all"],
            columns=3,
        )

    def scene(self):
        self.path.write_text(json.dumps(self.doc))
        return open_project(self.path)

    def command(self, fn):
        with contextlib.redirect_stdout(io.StringIO()) as text:
            fn(self.args)
        result = json.loads(text.getvalue())
        self.schema.validate(result)
        return result

    def test_surface_depth_normal_albedo_and_zero_light(self):
        scene = self.scene()
        frame = Frame(scene, 0)
        report = frame.inspect(48, 48)
        self.schema.validate(report)
        hit = report["hit"]
        self.assertEqual(hit["node"], "panel")
        self.assertAlmostEqual(hit["depth"], 2.9, places=5)
        np.testing.assert_allclose(hit["normal"], [0, 0, 1], atol=1e-6)
        np.testing.assert_allclose(hit["albedo"], [0.4, 0.6, 0.8], atol=1e-6)
        values = {s["id"]: s["linearRGBDelta"] for s in report["lights"]}
        self.assertNotIn("far", values)
        self.assertGreater(values["near"][0], 0)
        np.testing.assert_array_equal(values["near"][1:], [0, 0])
        np.testing.assert_allclose(report["interactionResidual"], 0, atol=1e-6)
        np.testing.assert_array_equal(frame.rgb, scene.frame(0))

    def test_blend_cutout_and_stable_ids(self):
        base = Frame(self.scene(), 0).inspect(48, 48)["hit"]
        self.doc["nodes"] = {
            "glass": {
                "shape": "box",
                "translation": [0, 0, 0.5],
                "scale": [1, 1, 0.1],
                "alpha": 0.3,
            },
            **self.doc["nodes"],
        }
        front = Frame(self.scene(), 0).inspect(48, 48)["hit"]
        self.assertEqual(front["node"], "glass")
        self.assertAlmostEqual(front["depth"], 2.45, places=5)
        self.doc["nodes"]["glass"]["alpha"] = 0
        later = Frame(self.scene(), 0)
        self.assertEqual(later.inspect(48, 48)["hit"], base)
        self.doc["nodes"]["panel"]["scale"] = [0.2, 0.2, 0.2]
        self.assertIsNone(Frame(self.scene(), 0).inspect(0, 0)["hit"])

    def test_explain_cache_matches_actual_reuse_and_damage(self):
        scene = self.scene()
        self.assertEqual(self.command(explain)["reason"], "noHistory")
        with FrameCache(self.db, scene) as store:
            store.fetch(0)
        self.assertTrue(self.command(explain)["hit"])
        self.doc["light"]["ambient"] = 0.35
        self.scene()
        miss = self.command(explain)
        self.assertEqual(miss["reason"], "inputsChanged")
        self.assertEqual(miss["changed"], ["/light/ambient"])
        self.doc["light"]["ambient"] = 0.1
        self.scene()
        self.assertTrue(self.command(explain)["hit"])
        with sqlite3.connect(self.db) as db:
            db.execute("update frames set rgb=x'00'")
        self.assertEqual(self.command(explain)["reason"], "corrupt")
        collect(self.db, [])
        self.assertEqual(self.command(explain)["reason"], "evicted")

    def test_files_match_real_beauty_and_schema(self):
        self.doc["shots"].append({"start": 2, "camera": "front"})
        self.scene()
        self.args.cache = None
        report = self.command(aovs)
        for name, art in report["channels"].items():
            data = np.load(self.root / art["file"])
            self.assertEqual(list(data.shape), art["shape"], name)
        self.args.out = self.root / "sheet.png"
        sheet = self.command(contact_sheet)
        self.assertEqual([s["frame"] for s in sheet["shots"]], [0, 2])
        with Image.open(self.args.out) as img:
            self.assertEqual(img.size, (640, 348))
        self.args.out = self.path
        self.assertRaisesRegex(ValueError, "重複", self.command, contact_sheet)

    def test_look_overrides_and_quality(self):
        self.doc["look"] = "look.json"
        look = self.root / "look.json"
        look.write_text(
            json.dumps(
                {
                    "light": {"ambient": 0.5, "shadowMap": 256},
                    "background": [0.8, 0.8, 0.8],
                }
            )
        )
        scene = self.scene()
        self.assertEqual(scene.doc["light"]["ambient"], 0.1)
        self.assertEqual(scene.doc["light"]["shadowMap"], 256)
        self.assertEqual(scene.doc["background"], [0, 0, 0])
        first = scene.hashes["look.json"]
        look.write_text(json.dumps({"nodes": {}}))
        self.assertRaisesRegex(ValueError, "使えない", self.scene)
        look.write_text(
            json.dumps({"post": [{"op": "tone", "ev": 8, "curve": "clamp"}]})
        )
        scene = self.scene()
        self.assertNotEqual(scene.hashes["look.json"], first)
        self.assertIn(
            "highlightClipping", [x["code"] for x in measure(scene, 0)["findings"]]
        )
