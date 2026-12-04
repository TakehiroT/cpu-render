"""同じタイルに追加ライトと反射があるときの、主パスと鏡像パスの接続を検証する。"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scene import open_project
from scene_draw import camera_matrix


class StageEffectsTests(unittest.TestCase):
    def test_lit_mirror_preserves_hdr_highlights(self):
        eye = [0, 1.35, 3.5]
        target = [0, 0.25, 0]
        resolution = [192, 144]
        scene = {
            "version": 1,
            "fps": 24,
            "frames": 1,
            "resolution": resolution,
            "samples": 2,
            "background": [0, 0, 0],
            "post": [{"op": "tone", "ev": -2}],
            "light": {"ambient": 0, "diffuse": 0},
            "lights": [
                {
                    "id": "wash",
                    "type": "point",
                    "position": [0, 2, 0],
                    "color": [0.1, 0.2, 1],
                    "intensity": 1,
                }
            ],
            "nodes": {
                "floor": {"shape": "plane", "scale": [8, 1, 8], "color": [0.1] * 3},
                "lamp": {
                    "shape": "box",
                    "translation": [0, 0.65, 0],
                    "scale": [0.48, 0.36, 0.3],
                    "color": [0] * 3,
                    "emission": [3, 0, 0],
                },
            },
            "cameras": {"wide": {"eye": eye, "target": target, "fov": 40}},
            "shots": [{"start": 0, "camera": "wide"}],
        }
        mvp = camera_matrix(
            np.asarray(eye),
            np.asarray(target),
            40,
            resolution[0] / resolution[1],
            0.02,
            100,
        )
        clip = mvp @ [0, -0.65, 0, 1]
        x, y = (
            np.array(resolution) * (0.5 + [0.5, -0.5] * (clip[:2] / clip[3]))
        ).astype(int)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stage.json"
            path.write_text(json.dumps(scene))
            dry = open_project(path).frame(0)[y, x]
            scene["reflectors"] = [
                {
                    "position": [0, 0, 0],
                    "normal": [0, 1, 0],
                    "size": [8, 8],
                    "reflectivity": 1,
                    "roughness": 0,
                }
            ]
            path.write_text(json.dumps(scene))
            wet = open_project(path).frame(0)[y, x]
        self.assertLess(int(dry[0]), 64)
        # emission 3 × 2^-2 = 0.75、sRGB8 では 225。
        np.testing.assert_array_equal(wet, [225, 0, 0])
