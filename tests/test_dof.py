"""物理カメラのNDC、合焦面、手前のにじみ、ボーン・タイムラインの評価を検査する。"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from expression_fixture import build, scene as face_scene

from post import PostStack
from render import get_lib
from scene import Scene
from scene_draw import camera_matrix


def filter_patch(w=128, h=80, fstop=1.2):
    mvp = camera_matrix(
        np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), 45, w / h, 0.02, 100
    )
    distances = np.full((h, w), 3.0)
    distances[:, : w // 3] = 0.8
    distances[:, 2 * w // 3 :] = 15
    yy, xx = np.indices((h, w))
    checker = ((xx + yy) % 2).astype(np.float32)
    hdr = np.repeat(checker[:, :, None], 3, axis=2)
    hdr[:, : w // 3, 1:] = 0
    hdr[:, 2 * w // 3 :, :2] = 0
    depths = np.ascontiguousarray(-mvp[2, 2] + mvp[2, 3] / distances, dtype=np.float32)
    stack = PostStack(
        [
            {
                "op": "dof",
                "focalLengthMm": 110,
                "sensorWidthMm": 36,
                "fStop": fstop,
                "focusDistance": 3,
            }
        ],
        None,
    )
    original = hdr.copy()
    stack.apply(get_lib(), hdr, np.empty_like(hdr, dtype=np.uint8), 0, depths, mvp)
    return original, hdr


class DofTests(unittest.TestCase):
    def test_focus_and_layer_separation(self):
        sharp, blurred = filter_patch()
        np.testing.assert_array_equal(sharp[:, 60:70], blurred[:, 60:70])
        self.assertLess(blurred[8:-8, -28:-8, 2].std(), 0.18)
        self.assertLess(blurred[8:-8, 8:28, 0].std(), 0.18)
        self.assertEqual(blurred[:, 8:28, 2].max(), 0)
        self.assertEqual(blurred[:, -28:-8, 0].max(), 0)
        np.testing.assert_array_equal(filter_patch()[1], blurred)

    def test_bone_and_numeric_rack_focus_independent_of_seek(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = face_scene("face.vrm", build(root / "face.vrm"), 12)
            d["post"] = [
                {
                    "op": "dof",
                    "focusNode": "face",
                    "focusBone": "head",
                    "focalLengthMm": 90,
                    "fStop": 1,
                }
            ]
            d["nodes"]["face"]["clips"] = [{"gltf": "nod", "start": 0, "end": 12}]
            scene = Scene(root / "f.json", json.dumps(d).encode())
            for f in (7, 0, 11):
                point = scene.post_at(f).stages[0]["_focusPoint"]
                axes = scene.frame_geometry(f)[5]
                distance = axes[3, :3] @ point + axes[3, 3]
                spec = d["post"][0]
                numeric = dict(spec, focusDistance=float(distance))
                del numeric["focusNode"], numeric["focusBone"]
                other = Scene(
                    root / "n.json", json.dumps(d | {"post": [numeric]}).encode()
                )
                np.testing.assert_array_equal(scene.frame(f), other.frame(f))
            numeric["focusDistance"] = 1
            rack = d | {
                "post": [numeric],
                "timeline": {
                    "tracks": [
                        {
                            "target": "/post/0/focusDistance",
                            "keys": [{"t": 0, "v": 1}, {"t": 10, "v": 5}],
                        }
                    ]
                },
            }
            moving = Scene(root / "r.json", json.dumps(rack).encode())
            self.assertEqual(moving.post_at(5).stages[0]["focusDistance"], 3.0)
            np.testing.assert_array_equal(moving.frame(0), moving.frame(0))

    def test_rasterized_focus_plane_matches_hdr_at_two_sample_rates(self):
        doc = {
            "version": 1,
            "fps": 24,
            "frames": 1,
            "resolution": [96, 64],
            "nodes": {
                "plane": {
                    "shape": "plane",
                    "scale": [12, 1, 12],
                    "color": [0.9, 0.4, 0.2],
                }
            },
            "light": {"ambient": 0.03, "diffuse": 0},
            "lights": [
                {
                    "id": "spot",
                    "type": "point",
                    "position": [0.8, 0.5, -1.2],
                    "color": [1, 1, 1],
                    "intensity": 1,
                }
            ],
            "cameras": {"c": {"eye": [0, 3, 0], "target": [0, 0, 0], "fov": 45}},
            "shots": [{"start": 0, "camera": "c", "subjects": ["plane"]}],
        }
        for samples in (1, 3):
            doc["samples"] = samples

            def rgb(stages):
                return Scene(
                    Path("plane.json"), json.dumps(doc | {"post": stages}).encode()
                ).frame(0)

            baseline = rgb([])
            self.assertGreater(baseline.std(), 10)
            np.testing.assert_array_equal(
                baseline,
                rgb(
                    [
                        {
                            "op": "dof",
                            "focusDistance": 3,
                            "fStop": 1,
                            "focalLengthMm": 100,
                        }
                    ]
                ),
            )

    def test_point_spread_matches_lens_and_conserves_hdr_energy(self):
        mvp = camera_matrix(
            np.zeros(3), np.array([0.0, 0.0, -1.0]), 45, 16 / 9, 0.1, 100
        )
        stack = PostStack(
            [
                {
                    "op": "dof",
                    "focusDistance": 3,
                    "focalLengthMm": 80,
                    "fStop": 1.8,
                    "maxRadius": 64,
                }
            ],
            None,
        )
        sizes = {}
        for w, h in ((960, 540), (1920, 1080)):
            for distance in (1.4, 9.0):
                depths = np.full((h, w), -mvp[2, 2] + mvp[2, 3] / distance, np.float32)
                hdr = np.zeros((h, w, 3), np.float32)
                hdr[h // 2, w // 2] = 8.0
                stack.apply(
                    get_lib(), hdr, np.empty_like(hdr, dtype=np.uint8), 0, depths, mvp
                )
                patch = hdr[h // 2 - 64 : h // 2 + 65, w // 2 - 64 : w // 2 + 65, 0]
                yy, xx = np.mgrid[-64:65, -64:65]
                energy = patch.sum()
                self.assertLess(abs(energy / 8 - 1), 0.01)
                # 一様な円盤の半径二乗は中心周りの二次モーメントの2倍。
                radius = np.sqrt(2 * (patch * (xx * xx + yy * yy)).sum() / energy)
                expected = (
                    80**2 * w / (2 * 36 * 1.8 * (3000 - 80)) * abs(1 - 3 / distance)
                )
                self.assertLess(abs(radius / expected - 1), 0.1)
                sizes[w, distance] = radius
        for distance in (1.4, 9.0):
            self.assertLess(abs(sizes[1920, distance] / sizes[960, distance] - 2), 0.15)
