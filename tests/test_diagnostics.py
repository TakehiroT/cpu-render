"""遮蔽・光源・材質・キャッシュと診断スキーマを、数値のわかるシーンで検査する。"""

import contextlib
import io
import json
import sqlite3
import struct
import subprocess
import sys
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

    def test_parse_and_coordinate_errors_match_the_published_schema(self):
        self.scene()
        root = Path(__file__).resolve().parents[1]
        for command in [
            ["cli.py", "inspect", str(self.path), "--frame", "0", "--pixel"],
            ["cli.py", "inspect", str(self.path), "--frame", "0", "--pixel=100,0"],
            ["review.py", "quality", str(self.path), "--out"],
        ]:
            process = subprocess.run(
                [sys.executable, *command], cwd=root, capture_output=True, text=True
            )
            self.assertEqual(process.returncode, 2)
            self.schema.validate(json.loads(process.stderr))

    def test_rebased_extensionless_look_keeps_original_file(self):
        from blink import rebase_scene
        from look_presets import look_path

        folder = self.root / "looks"
        folder.mkdir()
        for name, destination in [
            ("暖色", folder),
            ("./looks/studio", folder),
            ("studio", folder),
        ]:
            doc = dict(self.doc, look=name)
            original = look_path(self.root, name)
            rebase_scene(doc, self.root, destination)
            self.assertEqual(look_path(destination, doc["look"]), original)
            if name == "./looks/studio":
                self.assertEqual(doc["look"], "./studio")

    def test_review_refuses_source_and_symlink_destination(self):
        self.scene()
        alias = self.root / "alias.json"
        alias.symlink_to(self.path)
        source = self.path.read_bytes()
        root = Path(__file__).resolve().parents[1]
        for dest in (self.path, alias):
            res = subprocess.run(
                [
                    sys.executable,
                    "review.py",
                    "quality",
                    str(self.path),
                    "--out",
                    str(dest),
                ],
                cwd=root,
                text=True,
                capture_output=True,
            )
            self.assertEqual(res.returncode, 2)
            self.schema.validate(json.loads(res.stderr))
            self.assertEqual(self.path.read_bytes(), source)

    def test_face_clips_at_near_and_far_planes(self):
        from scene_draw import camera_matrix
        from shot_quality import face_stats

        f = Frame(self.scene(), 0)
        f.mvp = camera_matrix([0, 0, 3], [0, 0, 0], 40, 1, 1, 4)
        quad = np.array(
            [[-0.05, 0.05, 0], [0.05, 0.05, 0], [0.05, -0.05, 0], [-0.05, -0.05, 0]]
        )
        for z, expected in [(0, 1), (2.5, 0), (-2, 0), (3.5, 0)]:
            self.assertAlmostEqual(
                face_stats(f, "panel", quad + [0, 0, z])["insideFraction"], expected
            )
        quad[[0, 3], 2] = 2.5
        partial = face_stats(f, "panel", quad)["insideFraction"]
        self.assertGreater(partial, 0)
        self.assertLess(partial, 1)

    def test_aov_color_matches_profile_and_sequence_global_mastering_with_cache(self):
        for kind in ("profile","sequence"):
            for blurred in (False,True):
                with self.subTest(kind=kind,blurred=blurred):
                    self.path=self.root/"scene.json";self.args.input=self.path
                    child=fixture()
                    if blurred:child["motionBlur"]={"samples":4,"shutter":.5}
                    if kind=="profile":
                        child["profiles"]={"short":{"resolution":[54,96],"excerpt":[1,4],
                                                      "mastering":{"fadeInFrames":2,"fadeOutFrames":2}}}
                    (self.root/"child.json").write_text(json.dumps(child))
                    if kind=="sequence":
                        self.path.write_text(json.dumps({"version":1,"sequence":[{"scene":"child.json"}]*2,
                                                         "mastering":{"fadeOutFrames":3}}))
                        self.args.profile=None
                    else:
                        self.path=self.root/"child.json";self.args.input=self.path;self.args.profile="short"
                    project=open_project(self.path,profile=self.args.profile)
                    self.args.input=self.path
                    for frame in (0,1,project.frames-1):
                        self.args.frame=frame
                        self.command(aovs)
                        with Image.open(self.args.out) as image:
                            np.testing.assert_array_equal(np.asarray(image.convert("RGB")),project.frame(frame))
                    self.path=self.root/"scene.json";self.args.input=self.path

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

    def test_failed_provenance_write_rolls_back_frame(self):
        with FrameCache(self.db, self.scene()) as cache:
            cache.db.execute(
                "create trigger reject_note before insert on provenance begin select raise(abort,'test'); end"
            )
            with self.assertRaises(sqlite3.IntegrityError):
                cache.fetch(0)
            self.assertEqual(
                cache.db.execute("select count(*) from frames").fetchone()[0], 0
            )

    def test_materialless_gltf_matches_production_and_inspect(self):
        positions = np.array(
            [[-1, -1, 0], [1, -1, 0], [0, 1, 0]], dtype="<f4"
        ).tobytes()
        doc = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": len(positions)}],
            "bufferViews": [{"buffer": 0, "byteLength": len(positions)}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "nodes": [{"mesh": 0}],
            "scenes": [{"nodes": [0]}],
            "scene": 0,
        }
        raw = json.dumps(doc).encode()
        raw += b" " * (-len(raw) % 4)
        data = struct.pack(
            "<4sIII4s", b"glTF", 2, 28 + len(raw) + len(positions), len(raw), b"JSON"
        )
        (self.root / "bare.glb").write_bytes(
            data + raw + struct.pack("<I4s", len(positions), b"BIN\0") + positions
        )
        self.doc["nodes"] = {"mesh": {"model": "bare.glb"}}
        scene = self.scene()
        frame = Frame(scene, 0)
        np.testing.assert_array_equal(frame.rgb, scene.frame(0))
        hit = frame.inspect(48, 48)["hit"]
        self.assertEqual(hit["material"], {"node": "mesh", "slot": None, "name": None})

    def test_contact_sheet_uses_global_sequence_shot_boundaries(self):
        self.doc["shots"].append({"start": 2, "camera": "front"})
        self.scene()
        (self.root / "second.json").write_text(json.dumps(self.doc))
        self.args.input = self.root / "sequence.json"
        self.args.input.write_text(
            json.dumps(
                {
                    "version": 1,
                    "sequence": [
                        {"scene": "scene.json", "in": 1, "out": 4},
                        {"scene": "second.json", "in": 0, "out": 4},
                    ],
                }
            )
        )
        result = self.command(contact_sheet)
        self.assertEqual(
            [(s["start"], s["end"], s["frame"]) for s in result["shots"]],
            [(0, 1, 0), (1, 3, 1), (3, 5, 3), (5, 7, 5)],
        )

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
