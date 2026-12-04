"""媒質の消散・散乱、透明面の前後とキャッシュ依存を検査する。"""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from test_scene import fixture

from frame_cache import FrameKeys
from scene import Scene
from scene_draw import camera_matrix, draw_scene, place, shape
from volume import ShaftShadow


def display(linear):
    return np.rint(
        255
        * np.where(
            linear <= 0.0031308,
            12.92 * linear,
            1.055 * np.maximum(linear, 0) ** (1 / 2.4) - 0.055,
        )
    ).astype(np.uint8)


class VolumeTests(unittest.TestCase):
    def setUp(self):
        self.fog = {
            "bounds": [[-3, -3, -4], [3, 3, -2]],
            "color": [0.2, 0.35, 0.6],
            "density": 0.4,
        }
        self.light = {
            "direction": [0, 0, 1],
            "color": [1] * 3,
            "ambient": 1,
            "diffuse": 0,
            "shadowMap": 0,
        }
        self.mvp = camera_matrix(
            np.zeros(3), np.array([0.0, 0.0, -1.0]), 30, 1, 0.1, 10
        )
        self.bg = np.array([0.04, 0.02, 0.01])

    def center(self, batches=(), **changes):
        rgb, _ = draw_scene(
            batches,
            self.mvp,
            9,
            9,
            1,
            self.bg,
            self.light | {"volume": self.fog | changes},
        )
        return rgb[4, 4]

    def sheet(self, z, color, alpha):
        sheet = shape("plane", color, [0] * 3, alpha)
        world = np.array(
            [[4, 0, 0, 0], [0, 0, -4, 0], [0, 1, 0, z], [0, 0, 0, 1]], float
        )
        return place(sheet, world, "sheet")

    def test_shadow_grid_validates_dimensions(self):
        for dims in ((12, 8), (10, 10), (4, 4)):
            with self.subTest(shape=dims), self.assertRaises(ValueError):
                ShaftShadow.from_depth(np.eye(3), np.ones(dims), 1.0, 1.0)

    def test_beer_lambert_and_parallel_shaft(self):
        shaft = {
            "start": [0, 0, -2],
            "end": [0, 0, -4],
            "radiance": [0.25, 0.12, 0.04],
            "radius": 0.15,
        }
        trans = np.exp(-2 * self.fog["density"])
        source = np.add(self.fog["color"], shaft["radiance"])
        np.testing.assert_allclose(
            self.center(shafts=[shaft]),
            display(trans * self.bg + (1 - trans) * source),
            atol=1,
        )
        np.testing.assert_equal(self.center(density=0), display(self.bg))
        # 細い横切り光は視線に重なる長さがごく短くても消えない。
        narrow = dict(
            shaft, start=[-1, 0, -3], end=[1, 0, -3], radius=0.01, radiance=[30, 0, 0]
        )
        self.assertGreater(
            int(self.center(shafts=[narrow])[0]), int(self.center()[0]) + 5
        )

    def test_surface_receives_light_only_within_the_beam(self):
        sheet = self.sheet(-3, [0.5, 0.5, 0.5], 1)
        shaft = {
            "start": [0, 0, -2],
            "end": [0, 0, -4],
            "radiance": [0.5, 0, 0],
            "radius": 0.5,
        }
        only_fog = self.center([sheet], shafts=[shaft])
        lit = self.center([sheet], shafts=[shaft | {"surfaceStrength": 1}])
        self.assertGreater(int(lit[0]), int(only_fog[0]))
        np.testing.assert_array_equal(lit[1:], only_fog[1:])
        off_axis = shaft | {
            "start": [1, 0, -2],
            "end": [1, 0, -4],
            "surfaceStrength": 1,
        }
        np.testing.assert_array_equal(
            self.center([sheet], shafts=[off_axis]), self.center([sheet])
        )

    def test_front_occluder_and_translucent_depth(self):
        red = np.array([0.6, 0.1, 0.02])
        np.testing.assert_array_equal(
            self.center([self.sheet(-1, red, 1)]), display(red)
        )
        color = np.array(self.fog["color"])
        for z, front_distance in [(-1, 0), (-3, 1), (-5, 2)]:
            t0, t1 = np.exp(-self.fog["density"] * np.array([front_distance, 2]))
            expected = 0.5 * (t0 * red + (1 - t0) * color) + 0.5 * (
                t1 * self.bg + (1 - t1) * color
            )
            np.testing.assert_allclose(
                self.center([self.sheet(z, red, 0.5)]).astype(float),
                display(expected).astype(float),
                atol=1,
            )

    def test_offscreen_blocker_casts_in_fog_only_downstream(self):
        # カメラは-Z、光は+X。遮蔽板そのものは中央の視線に掛からない。
        shaft = {
            "start": [-1, 0, -3],
            "end": [1, 0, -3],
            "radius": 0.5,
            "radiance": [2.0, 1.0, 0.3],
            "shadowMap": 128,
        }

        def blocker(x, y=0, alpha=1):
            world = np.diag([0.05, 1.2, 1.2, 1.0])
            world[:3, 3] = [x, y, -3]
            return place(shape("box", [0.5] * 3, [0] * 3, alpha), world, "blocker")

        clear = self.center(shafts=[shaft])
        ambient = self.center()
        self.assertGreater(int(clear[0]), int(ambient[0]) + 20)
        np.testing.assert_allclose(
            self.center([blocker(-0.65)], shafts=[shaft]).astype(float),
            ambient.astype(float),
            atol=1,
        )
        for free in [blocker(0.65), blocker(-0.65, 1.8), blocker(-0.65, alpha=0.3)]:
            np.testing.assert_array_equal(self.center([free], shafts=[shaft]), clear)
        cutout = blocker(-0.65)
        cutout.mat.cutoff = 0.5
        cutout.mat.base_factor[3] = 0
        np.testing.assert_array_equal(self.center([cutout], shafts=[shaft]), clear)
        np.testing.assert_array_equal(
            self.center([blocker(-0.65)], shafts=[shaft | {"shadowMap": 0}]), clear
        )

    def test_cache_includes_volume_and_input_rejects_degenerate_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.json"

            def load(spec):
                doc = fixture() | {"volume": spec}
                path.write_text(json.dumps(doc))
                return Scene(path)

            key = FrameKeys(load(self.fog), "version").key(1)
            self.assertNotEqual(
                key, FrameKeys(load(self.fog | {"density": 0.9}), "version").key(1)
            )
            invalid = copy.deepcopy(self.fog)
            invalid["bounds"][1] = invalid["bounds"][0]
            with self.assertRaises(ValueError):
                load(invalid)
            with self.assertRaises(ValueError):
                load(
                    self.fog
                    | {
                        "shafts": [
                            {
                                "start": [0, 0, 0],
                                "end": [0, 0, 0],
                                "radius": 1,
                                "radiance": [1, 1, 1],
                            }
                        ]
                    }
                )
