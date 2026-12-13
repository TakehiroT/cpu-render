"""外部素材を使わずに移動照明、毛流れ、透過光と時間 AA の履歴を検証する。"""

import ctypes as ct
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_scene import fixture
from test_v4 import front_plane, probe, stage
from verify_v4 import comparison_scene

from aov_export import motion_samples
from ibl import IblMap
from mtoon import face_coordinates
from render import material
from scene import Scene, SceneError
from scene_draw import capture_opaque, draw_scene, material_uv_batches, place_many


def moving_stage():
    doc = stage()
    doc["v4"].pop("finish")
    doc["v4"]["lighting"] = {"dynamicBounce": 1, "probes": [[0, 1, 0], [2, 1, 0]]}
    doc["nodes"] = {"deck": {"shape": "plane", "scale": [8, 1, 8], "color": [1] * 3}}
    doc["lights"] = [
        {
            "id": "moving",
            "type": "point",
            "position": [0, 1, 0],
            "intensity": 4.0,
            "color": {"keys": [{"frame": 0, "value": [1, 0, 0]}, {"frame": 1, "value": [0, 0, 1]}]},
        }
    ]
    return doc


def coefficients(env):
    return np.ctypeslib.as_array((ct.c_float * 27).from_address(env.sh)).reshape(9, 3).copy()


def environment(sc, frame):
    _, _, light, _, batches, _, _ = sc.frame_geometry(frame)
    return sc._get_environment(frame, batches, light)[0]


class V41Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "scene.json"

    def scene(self, doc):
        return Scene(self.path, json.dumps(doc).encode())

    def shade(self, role, amount, z=1, color=(1, 1, 1), radius=3, env=None):
        plane = front_plane()
        plane.mat = material(None, {"extensions": {"VRMC_materials_mtoon": {}}}, full_mtoon=True)
        plane.mat_name = role
        character = {
            "hairReflection": amount,
            "skinTransmission": amount,
            "scatter": 0,
            "key": [0] * 3,
            "rim": [0] * 3,
        }
        quality = self.scene(fixture() | {"v4": {"character": character}}).quality
        light = {
            "direction": [0, 0, 1],
            "color": [1] * 3,
            "ambient": 0,
            "diffuse": 0,
            "shadowMap": 0,
            "lights": [
                {
                    "id": "point",
                    "type": "point",
                    "position": [0, 0, z],
                    "color": color,
                    "intensity": 1.0,
                    "range": radius,
                }
            ],
        }
        hdr, _ = draw_scene(
            quality.style([plane]),
            np.eye(4),
            32,
            32,
            1,
            [0] * 3,
            light,
            return_hdr=True,
            environment=env,
            environment_strength=1.0,
        )
        self.assertTrue(np.isfinite(hdr).all())
        return hdr[16, 16]

    def test_hair_reflects_colored_lamps_and_environment(self):
        def green(level):
            return self.shade("hair", level, color=(0, 1, 0))

        delta = green(1) - green(0)
        self.assertGreater(delta[1], 0.1)
        np.testing.assert_array_equal(delta[[0, 2]], 0)
        np.testing.assert_allclose(green(0.5), green(0) + delta * 0.5, atol=1e-6)
        np.testing.assert_array_equal(self.shade("hair", 1, radius=0.3), 0)
        env = probe([0, 0, 1], [0, 0, 1])
        reflection = self.shade("hair", 1, radius=0.3, env=env) - self.shade("hair", 0, radius=0.3, env=env)
        self.assertGreater(reflection[2], 0.001)
        np.testing.assert_array_equal(reflection[:2], 0)

    def test_hair_strands_follow_base_uv_across_texture_sets(self):
        plane = front_plane()
        plane.mat_name = "hair"
        separate = plane.ids
        # 対角線の両端を共有し、隣接面で毛流れが異なるようにする。
        plane.ids = np.array([[0, 1, 2], [0, 2, 5]], np.uint32)
        uv0 = np.ascontiguousarray(plane.pos[:, [1, 0]] + 0.5, np.float32)
        uv0[5] = [0.6, 0.85]
        uv1 = np.ascontiguousarray(uv0[:, ::-1])
        white = np.full((1, 1, 4), 255, np.uint8)
        model = SimpleNamespace(accessor=lambda _: uv1, texture=lambda _: (white, 10497, 10497))
        quality = self.scene(fixture() | {"v4": {"character": {"hairReflection": 1}}}).quality
        light = {
            "direction": [0, 0, 1],
            "color": [1] * 3,
            "ambient": 0,
            "diffuse": 0,
            "shadowMap": 0,
            "lights": [
                {"id": "side", "type": "point", "position": [0.6, 0, 0.8], "color": [1] * 3, "intensity": 1}
            ],
        }

        def render(uv, base, emission):
            source = {
                "extensions": {"VRMC_materials_mtoon": {}},
                "emissiveTexture": {"index": 1, "texCoord": emission},
            }
            if base is not None:
                source["pbrMetallicRoughness"] = {"baseColorTexture": {"index": 0, "texCoord": base}}
            batch = replace(plane, uv=uv, mat=material(model, source, full_mtoon=True))
            faces = face_coordinates(model, vars(batch), {"attributes": {"TEXCOORD_1": 1}}, source)
            parts = list(material_uv_batches(batch, faces))
            batches = quality.style(place_many(parts, np.diag([1.25, 0.75, 1.0, 1.0]), "actor"))
            return draw_scene(batches, np.eye(4), 32, 32, 1, [0] * 3, light, return_hdr=True)[0]

        # 白一色のテクスチャで模様の差を排除し、UVの軸だけを入れ替える。
        horizontal = render(uv0, 0, 0)
        vertical = render(uv1, 0, 0)
        self.assertGreater(np.max(np.abs(horizontal - vertical)), 0.1)
        # UVの補間順が異なるため、リニアHDRの比較では単精度の丸め誤差を許容する。
        expanded = render(uv0, 0, 1)
        np.testing.assert_allclose(expanded, horizontal, rtol=0, atol=1e-6)
        np.testing.assert_allclose(render(uv0, 1, 0), vertical, rtol=0, atol=1e-6)
        np.testing.assert_allclose(render(uv0, None, 1), horizontal, rtol=0, atol=1e-6)
        # 間を面積ゼロの三角形で埋め、2面を別々の描画バッチに分けても平均を維持する。
        split = np.zeros((65537, 3), np.uint32)
        split[[0, -1]] = plane.ids
        plane.ids = split
        np.testing.assert_array_equal(render(uv0, 0, 1), expanded)
        # 同じ座標でも頂点が独立している場合は平均しない。
        plane.ids = separate
        seam = render(uv0, 0, 1)
        self.assertGreater(np.max(np.abs(seam - expanded)), 0.1)
        np.testing.assert_allclose(seam, render(uv0, 0, 0), rtol=0, atol=1e-6)

    def test_skin_only_transmits_backlight(self):
        delta = self.shade("skin", 1, -1) - self.shade("skin", 0, -1)
        self.assertGreater(delta[0], delta[1])
        self.assertGreater(delta[1], delta[2])
        self.assertGreater(delta[2], 0)
        np.testing.assert_array_equal(self.shade("skin", 1), self.shade("skin", 0))
        np.testing.assert_array_equal(self.shade("skin", 1, -1, radius=0.1), 0)
        np.testing.assert_array_equal(self.shade("cloth", 1, -1), self.shade("cloth", 0, -1))

    def test_probe_bounce_is_spatial_and_order_independent(self):
        sc = self.scene(moving_stage())
        sc.prepare_parallel()
        blue = environment(sc, 1)
        static = coefficients(sc.quality.probes)
        red = environment(sc, 0)
        self.assertEqual(red.probe_count, 2)
        left, right = (IblMap * 2).from_address(red.probes)
        self.assertNotEqual(red.probes, blue.probes)
        self.assertNotEqual(red.sh, blue.sh)
        self.assertNotEqual(red.sh, sc.quality.probes.sh)
        np.testing.assert_array_equal(coefficients(left), coefficients(red))
        self.assertGreater(coefficients(left)[0, 0], coefficients(right)[0, 0])
        self.assertGreater(coefficients(red)[0, 0], static[0, 0])
        self.assertGreater(coefficients(blue)[0, 2], static[0, 2])
        np.testing.assert_array_equal(coefficients(red)[:, 1:], static[:, 1:])
        np.testing.assert_array_equal(coefficients(blue)[:, :2], static[:, :2])
        refs = [sc.frame(0), sc.frame(1)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            order = [1, 0, 0, 1]
            for frame, result in zip(order, pool.map(sc.frame, order), strict=True):
                np.testing.assert_array_equal(result, refs[frame])
        np.testing.assert_array_equal(static, coefficients(sc.quality.probes))

    def test_no_opaque_reflector_keeps_the_static_probe(self):
        doc = moving_stage()
        doc["nodes"]["deck"]["alpha"] = 0.3
        sc = self.scene(doc)
        self.assertIs(environment(sc, 1), sc.quality.probes)
        self.assertIsNone(sc.quality.transport)
        self.assertEqual(sc.frame(0).shape, (72, 128, 3))

    def test_motion_preserves_signed_world_coordinates(self):
        for toon in (False, True):
            with self.subTest(toon=toon):
                plane = front_plane()
                if toon:
                    plane.mat = material(None, {"extensions": {"VRMC_materials_mtoon": {}}}, full_mtoon=True)
                plane.mat.base_factor[:] = [0.1, 0.2, 0.3, 1.0]
                shifted = replace(plane, pos=plane.pos + [-3.0, 2.0, 5.0])
                motion, matched, _ = motion_samples([plane], np.eye(4), [shifted], 32, 32, 2, 1, 0.0)
                self.assertTrue(matched[1])
                np.testing.assert_allclose(motion["albedo"][16, 16], [-3 + 1 / 64, 2 - 1 / 64, 5])

    def test_sun_and_static_light_are_not_counted_twice(self):
        doc = moving_stage()
        doc["lights"][0]["color"] = [1, 1, 1]
        sc = self.scene(doc)
        self.assertIs(environment(sc, 1), sc.quality.probes)
        doc["light"].update(
            ambient=0,
            direction=[0, 1, 0],
            diffuse={"keys": [{"frame": 0, "value": 0}, {"frame": 1, "value": 1}]},
        )
        sc = self.scene(doc)
        unlit = coefficients(environment(sc, 0))
        np.testing.assert_array_equal(unlit, coefficients(sc.quality.probes))
        self.assertTrue((coefficients(environment(sc, 1))[0] > unlit[0]).all())

    def test_diffuse_capture_samples_metallic_texture(self):
        pixels = np.full((1, 1, 4), 255, np.uint8)
        plane = front_plane()
        plane.mat = material(
            SimpleNamespace(texture=lambda _: (pixels, 10497, 10497)),
            {"pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 0}, "metallicFactor": 1}},
            physical=True,
        )

        def albedo(diffuse):
            aov, _ = capture_opaque([plane], np.eye(4), 32, 32, 1, diffuse_albedo=diffuse)
            return aov["albedo"][16, 16]

        np.testing.assert_allclose(albedo(False), 1)
        np.testing.assert_allclose(albedo(True), 0)
        pixels[..., 2] = 0
        np.testing.assert_allclose(albedo(True), 1)
        plane.mat.mode = 1
        np.testing.assert_allclose(albedo(True), 0)

    def test_single_sample_history_keeps_current_samples_and_cut(self):
        doc = fixture() | {"samples": 2, "v4": {"sampling": {"temporal": 0.4}}}
        ref = self.scene(doc)
        doc["v4"]["sampling"]["singleSampleHistory"] = True
        fast = self.scene(doc)
        for i in (0, 2):
            np.testing.assert_array_equal(fast.frame(i), ref.frame(i))
        with patch("scene_draw.draw_scene", wraps=draw_scene) as draw:
            first = fast.frame(1)
        self.assertEqual([call.args[4] for call in draw.call_args_list], [2, 1])
        np.testing.assert_array_equal(fast.frame(1), first)
        doc["samples"] = 1
        self.assertFalse(self.scene(doc).quality.single_history)

    def test_invalid_settings(self):
        for spec in (
            {"character": {"hairReflection": 2}},
            {"character": {"skinTransmission": -1}},
            {"lighting": {"dynamicBounce": -1}},
            {"sampling": {"singleSampleHistory": 1}},
        ):
            with self.subTest(spec=spec), self.assertRaises(SceneError):
                self.scene(fixture() | {"v4": spec})

    def test_comparison_changes_only_the_options_under_test(self):
        baseline, quality, fast = map(comparison_scene, ("v41-base", "v41", "v41-fast"))
        self.assertEqual(fast.pop("shading"), "pixel")
        self.assertTrue(fast["v4"]["sampling"].pop("singleSampleHistory"))
        self.assertEqual(fast, quality)
        self.assertGreater(quality["v4"]["lighting"].pop("dynamicBounce"), 0)
        for key in ("hairReflection", "skinTransmission"):
            self.assertGreater(quality["v4"]["character"].pop(key), 0)
        self.assertEqual(baseline, quality)
