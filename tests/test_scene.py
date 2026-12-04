"""シーン入力の契約と、画素までの評価順・ショットの境界を検査する。"""

import copy
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from animation import Track
from scene import Scene, SceneError


def fixture():
    return {
        "version": 1,
        "frames": 4,
        "fps": 24,
        "resolution": [96, 96],
        "background": [0, 0, 0],
        "light": {"ambient": 1, "diffuse": 0},
        "nodes": {
            "root": {
                "translation": {
                    "keys": [
                        {"frame": 0, "value": [-0.55, 0, 0]},
                        {"frame": 3, "value": [0.55, 0, 0]},
                    ]
                }
            },
            "red": {
                "parent": "root",
                "shape": "sphere",
                "scale": [0.5, 0.5, 0.5],
                "color": [1, 0, 0],
            },
        },
        "cameras": {
            "front": {"eye": [0, 0, 3], "target": [0, 0, 0]},
            "back": {"eye": [0, 0, -3], "target": [0, 0, 0]},
        },
        "shots": [
            {"start": 0, "camera": "front", "subjects": ["red"]},
            {"start": 2, "camera": "back", "subjects": ["red"]},
        ],
    }


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "scene.json"

    def load(self, doc):
        self.path.write_text(json.dumps(doc))
        return Scene(self.path)

    def test_invalid_scenes(self):
        base = fixture()
        cases = [
            (["version"], 2),
            (["fps"], 0),
            (["resolution"], [95, 96]),
            (["nodes", "red", "parent"], "absent"),
            (["nodes", "root", "parent"], "red"),
            (["shots", 0, "start"], 1),
            (["shots", 0, "camera"], "absent"),
            (["nodes", "red", "visible"], [0, 5]),
            (["shots", 0, "subjects"], ["absent"]),
            (["nodes", "red", "colour"], [1, 0, 0]),
            (["cameras", "front", "near"], 500),
            (["nodes", "root", "translation", "keys", 1, "frame"], 0),
            (["background"], [float("nan"), 0, 0]),
            (["nodes", "red", "rotation"], [0, 0, 0, 0]),
            (["nodes", "red", "model"], "missing.glb"),
            (["nodes", "root", "model"], "missing.glb"),
        ]
        for path, value in cases:
            with self.subTest(path=path):
                doc = copy.deepcopy(base)
                cur = doc
                for k in path[:-1]:
                    cur = cur[k]
                cur[path[-1]] = value
                with self.assertRaises(SceneError) as err:
                    self.load(doc)
                self.assertTrue(err.exception.path.startswith("$"))
        doc = fixture()
        doc["nodes"]["red"]["visible"] = [2, 4]
        with self.assertRaisesRegex(SceneError, "画面に見えない"):
            self.load(doc).frame(0)

    def test_cut_parent_transform_seek(self):
        scene = self.load(fixture())

        def center(f):
            image = scene.frame(f)
            return np.where(image[:, :, 0] > 200)[1].mean()

        self.assertLess(center(0), center(1))
        self.assertAlmostEqual(center(2), center(1))
        self.assertLess(center(2), 48)
        self.assertLess(center(3), center(2))
        a = scene.frame(2)
        scene.frame(0)
        np.testing.assert_array_equal(scene.frame(2), a)

    def test_linear_space_transparency_across_instances(self):
        doc = fixture()
        doc["nodes"] = {
            name: {
                "shape": "box",
                "translation": [0, 0, z],
                "scale": [1, 1, 0.05],
                "color": color,
                "alpha": alpha,
            }
            for name, z, color, alpha in [
                ("green", 0.4, [0, 1, 0], 0.5),
                ("red", 0, [1, 0, 0], 0.5),
                ("blue", -0.4, [0, 0, 1], 1),
            ]
        }
        doc["shots"] = [
            {"start": 0, "camera": "front", "subjects": ["red", "blue", "green"]}
        ]
        frame = self.load(doc).frame(0)
        np.testing.assert_allclose(frame[48, 48], [137, 188, 137], atol=1)
        for alpha in (1, 0.999):
            doc["nodes"]["green"]["alpha"] = alpha
            with self.assertRaisesRegex(SceneError, "blue"):
                self.load(doc).frame(0)
        doc["nodes"]["green"]["alpha"] = 0.0001
        with self.assertRaisesRegex(SceneError, "green"):
            self.load(doc).frame(0)

    def test_lookup_target_default_and_subject_group(self):
        doc = fixture()
        doc["cameras"]["front"] = {"eye": [0, 0, 3], "targetNode": "root"}
        doc["shots"] = [{"start": 0, "camera": "front", "subjects": ["root"]}]
        rgb = self.load(doc).frame(0)
        self.assertGreater(int(rgb[48, 48, 0]), 200)

    def test_numeric_overflow_schema_width_and_corrupt_glb(self):
        bad = fixture()
        bad["cameras"]["front"]["eye"] = [10**400, 0, 3]
        with self.assertRaisesRegex(SceneError, "有限"):
            self.load(bad)
        self.path.write_text('{"fps":1e999}')
        with self.assertRaisesRegex(SceneError, "有限"):
            Scene(self.path)
        for value in (
            [1, 2],
            {
                "keys": [{"frame": 0, "value": [0, 0, 0]}],
                "interpolation": "CUBICSPLINE",
            },
        ):
            doc = fixture()
            doc["nodes"]["root"]["translation"] = value
            with self.assertRaises(SceneError):
                self.load(doc)
        for value in ([0, 1, 1], {"keys": [{"frame": 0, "value": [1, 0, 1]}]}):
            doc = fixture()
            doc["nodes"]["root"]["scale"] = value
            with self.assertRaises(SceneError):
                self.load(doc)
        doc = fixture()
        doc["shots"] = []
        with self.assertRaises(SceneError):
            self.load(doc)
        (self.path.parent / "broken.glb").write_bytes(b"glTF")
        doc = fixture()
        doc["nodes"]["root"]["model"] = "broken.glb"
        with self.assertRaises(SceneError) as err:
            self.load(doc)
        self.assertEqual(err.exception.path, "$.nodes.root.model")

    def test_invalid_embedded_length_and_scene_node_index(self):
        doc = fixture()
        doc["nodes"]["root"]["model"] = "bad.glb"
        glb = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 4}],
            "nodes": [{}],
            "scenes": [{"nodes": [0]}],
        }
        for bad in [
            glb | {"buffers": [{"byteLength": 8}]},
            glb | {"scenes": [{"nodes": [-1]}]},
        ]:
            blob = json.dumps(bad).encode()
            blob += b" " * ((-len(blob)) % 4)
            payload = (
                struct.pack("<4sIII4s", b"glTF", 2, 32 + len(blob), len(blob), b"JSON")
                + blob
                + struct.pack("<I4s", 4, b"BIN\0")
                + bytes(4)
            )
            (self.path.parent / "bad.glb").write_bytes(payload)
            with self.assertRaises(SceneError) as err:
                self.load(doc)
            self.assertEqual(err.exception.path, "$.nodes.root.model")

    def test_tangents_and_quaternion_interpolation(self):
        track = Track([0, 2], [[0], [0], [1], [0], [1], [0]], "CUBICSPLINE")
        self.assertAlmostEqual(track.at(1)[0], 0.75)
        rot = Track([0, 2], [[0, 0, 0, 1], [0, 1, 0, 0]], rotation=True)
        np.testing.assert_allclose(rot.at(1), [0, 2**-0.5, 0, 2**-0.5], atol=1e-7)
        step = Track([0, 2], [[0], [4]], "STEP")
        self.assertEqual(step.at(1)[0], 0)
        self.assertEqual(step.at(2)[0], 4)


class PublicationTests(unittest.TestCase):
    def test_unfinished_pair_preserves_previous_outputs(self):
        from scene_output import staged_outputs

        with tempfile.TemporaryDirectory() as tmp:
            movie = Path(tmp) / "movie.mp4"
            report = Path(tmp) / "movie.json"
            movie.write_bytes(b"existing movie")
            report.write_bytes(b"existing report")
            with (
                self.assertRaises(FileNotFoundError),
                staged_outputs([movie, report]) as paths,
            ):
                paths[0].write_bytes(b"incomplete replacement")
            self.assertEqual(movie.read_bytes(), b"existing movie")
            self.assertEqual(report.read_bytes(), b"existing report")
