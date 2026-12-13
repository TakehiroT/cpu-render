"""外部モデルなしで v4 の画素、時間方向の再現性、ベイクを検証する。"""

import ctypes as ct
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from test_scene import fixture

from frame_cache import FrameKeys
from gi_probe import bake_static_probe, probe_to_ibl_map
from ibl import IblMap
from mipmap import MipCache
from post import PostStack
from render import get_lib, material
from scene import Scene, SceneError
from scene_draw import AOV_DTYPE, camera_matrix, draw_scene, shape
from v4 import STYLES, Quality


def stage():
    spec = json.loads((Path(__file__).parents[1] / "examples/v4.json").read_text())
    spec["resolution"] = [128, 72]
    spec["giProbe"]["faceSize"] = 8
    spec["v4"]["lighting"]["lightmaps"][0]["size"] = 4
    spec["light"]["shadowMap"] = 256
    return spec


def probe(pos, color):
    faces = [np.full((8, 8, 3), color, np.float32) for _ in range(6)]
    return probe_to_ibl_map(
        bake_static_probe([], None, pos, [-2] * 3, [2] * 3, face_size=8, samples=4, faces_override=faces)
    )


class V4Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "scene.json"

    def scene(self, doc):
        return Scene(self.path, json.dumps(doc).encode())

    def test_mtoon_indirect_color_tracks_probe_position(self):
        scene = self.scene(fixture() | {"v4": {"character": {"key": [0] * 3, "rim": [0] * 3}}})
        ball = shape("sphere", [1] * 3, [0] * 3, 1)
        ball.mat = material(None, {"extensions": {"VRMC_materials_mtoon": {}}}, full_mtoon=True)
        ball.mat_name = "test"
        (batch,) = scene.quality.style([ball])
        a = probe([-0.4, 0, 0], [0.5, 0, 0])
        b = probe([0.4, 0, 0], [0, 0, 0.5])
        self.assertEqual(a.has_box, 1)
        np.testing.assert_allclose(b.probe_pos, [0.4, 0, 0])
        maps = (IblMap * 2)(a, b)
        a.probes, a.probe_count = ct.addressof(maps), 2
        mvp = camera_matrix(np.array([0.0, 0.0, 2.0]), np.zeros(3), 36, 1, 0.01, 10.0)
        light = {"direction": [0, 1, 1], "color": [1] * 3, "ambient": 0.0, "diffuse": 0.0, "shadowMap": 0}
        rgb, _ = draw_scene([batch], mvp, 64, 64, 1, [0] * 3, light, environment=a, environment_strength=1.0)
        self.assertGreater(int(rgb[32, 14, 0]), int(rgb[32, 14, 2]) + 25)
        self.assertGreater(int(rgb[32, 49, 2]), int(rgb[32, 49, 0]) + 25)
        self.assertEqual(int(rgb[:, :, 1].max()), 0)

    def test_material_responses_and_outline(self):
        ball = shape("sphere", [1] * 3, [0] * 3, 1)
        ball.mat = material(None, {"extensions": {"VRMC_materials_mtoon": {}}}, full_mtoon=True)
        ball.mat_name = "test"
        sources = {}
        mvp = camera_matrix(np.array([0.0, 0.0, 2.0]), np.zeros(3), 36, 1, 0.01, 10.0)
        light = {"direction": [0.4, 0.6, 1], "color": [1] * 3, "ambient": 0.1, "diffuse": 0.3, "shadowMap": 0}
        for role in STYLES:
            quality = Quality(
                SimpleNamespace(node_models={}, bakes=self.path.parent),
                {"character": {"materials": {"test": {"role": role}}}},
            )
            (batch,) = quality.style([ball])
            self.assertEqual(batch.mat.style.contents.role, STYLES[role][0])
            rgb, _ = draw_scene([batch], mvp, 64, 64, 2, [0] * 3, light)
            sources[role] = rgb.tobytes()
        self.assertEqual(
            len({sources[k] for k in ("toon", "hair", "cloth", "leather", "enamel", "skin", "metal")}), 7
        )
        self.assertFalse(ball.mat.style)
        ball.mat.mode, ball.mat.outline_width = 4, 1
        ball.mat_name = "hair"
        (outline,) = quality.style([ball])
        self.assertLess(outline.mat.outline_width, 1)
        self.assertGreater(outline.mat.style.contents.fade, 0)

    def test_iris_parallax_and_face_sdf(self):
        # 斜めから目を見たときのテクスチャ移動と、顔への横光を別々に検査する。
        pixels = np.full((64, 64, 4), 255, np.uint8)
        pixels[:, :, :3] = np.arange(64)[None, :, None] * 4
        model = SimpleNamespace(texture=lambda _: (pixels, 33071, 33071))
        ball = shape("sphere", [1] * 3, [0] * 3, 1)
        ball.uv = np.ascontiguousarray(ball.pos[:, :2] + 0.5, np.float32)
        ball.mat = material(
            model,
            {
                "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
                "extensions": {"VRMC_materials_mtoon": {}},
            },
            full_mtoon=True,
        )
        ball.mat.face.basis[:] = np.eye(3).ravel()
        ball.mat.face.radius[:] = [0.5] * 3
        ball.mat.face.highlight_size = 0.1
        mvp = camera_matrix(np.array([0.6, 0.0, 2.0]), np.zeros(3), 36, 1, 0.01, 10.0)
        light = {"direction": [1, 0, 0.1], "color": [1] * 3, "ambient": 0.5, "diffuse": 0.5, "shadowMap": 0}

        def frame(face, effect):
            ball.mat.face.role = face
            quality = self.scene(fixture() | {"v4": {"character": effect}}).quality
            return draw_scene(quality.style([ball]), mvp, 96, 96, 2, [0] * 3, light)[0]

        for role, effect in ((2, "irisDepth"), (1, "faceSdf")):
            a, b = frame(role, {effect: 0}), frame(role, {effect: 1})
            self.assertGreater(np.count_nonzero(a != b), 100)
            np.testing.assert_array_equal(a[:6], b[:6])

    def test_bakes_procedural_mips_and_reuse(self):
        doc = stage()
        scene = self.scene(doc)
        frame = scene.frame(23)
        q = scene.quality
        self.assertEqual(q.probes.probe_count, 3)
        self.assertEqual(len(q.bake_ids), 4)
        self.assertGreater(q.maps["deck"].image.max(), 0)
        self.assertTrue(scene.shapes["deck"].mat.base.mips)
        self.assertEqual(scene.shapes["deck"].mat.base.filter_taps, 4)
        paths = list(scene.bakes.iterdir())
        dates = [p.stat().st_mtime_ns for p in paths]
        again = self.scene(doc)
        again.prepare_parallel()
        with ThreadPoolExecutor(max_workers=2) as pool:
            frames = list(pool.map(again.frame, [9, 23, 9]))
        np.testing.assert_array_equal(frames[1], frame)
        np.testing.assert_array_equal(frames[0], frames[2])
        self.assertEqual(dates, [p.stat().st_mtime_ns for p in paths])
        self.assertEqual(q.bake_ids, again.quality.bake_ids)
        bad = next(scene.bakes.glob("*.lightmap"))
        bad.write_bytes(bad.read_bytes()[:-1])
        with self.assertRaisesRegex(SceneError, "破損"):
            self.scene(doc).quality.bake()

    def test_cache_format_and_colorspace(self):
        directory = self.path.parent
        pixels = np.random.default_rng(1).integers(0, 256, (7, 17, 4), dtype=np.uint8)
        raw = MipCache(directory).get(pixels, False)[0]
        color = MipCache(directory).get(pixels, True)[0]
        self.assertFalse(np.array_equal(raw[-1], color[-1]))
        for before, after in zip(raw, MipCache(directory).get(pixels, False)[0]):
            np.testing.assert_array_equal(before, after)
        for file in directory.glob("*.mip"):
            file.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "チェックサム"):
            MipCache(directory).get(pixels, True)

    def test_temporal_occlusion_and_neighborhood(self):
        h = w = 5
        current = np.full((h, w, 3), 0.4, np.float32)
        current[1] = 0.6
        history = np.full_like(current, 30.0)
        dst = np.empty_like(current)
        a = np.zeros((h, w), AOV_DTYPE)
        a["depth"] = a["batch"] = 1
        a["normal"][:, :, 2] = 1.0
        b = a.copy()
        match = np.array([[0, 0], [1, 1]], np.int32)
        matrix = np.eye(4)

        def resolve():
            get_lib().v4_temporal(
                dst.ctypes.data,
                current.ctypes.data,
                history.ctypes.data,
                a.ctypes.data,
                b.ctypes.data,
                a.ctypes.data,
                match.ctypes.data,
                2,
                matrix.ctypes.data,
                w,
                h,
                0.5,
                0.5,
            )
            return float(dst[2, 2, 0])

        self.assertTrue(0.4 < resolve() < 0.51)
        b["depth"] = 0.1
        self.assertAlmostEqual(resolve(), 0.4)
        b["depth"] = 1.0
        b["normal"] *= -1
        self.assertAlmostEqual(resolve(), 0.4)
        b["normal"] *= -1
        b["batch"] = 0
        self.assertAlmostEqual(resolve(), 0.4)

    def test_temporal_cut_and_motion_blur(self):
        doc = stage()
        doc["shots"].append({"start": 20, "camera": "front"})
        doc["motionBlur"] = {"samples": 2, "shutter": 0.6}
        with_aa = self.scene(doc)
        doc["v4"]["sampling"]["temporal"] = 0
        without = self.scene(doc)
        np.testing.assert_array_equal(with_aa.frame(20), without.frame(20))
        frame = with_aa.frame(21)
        self.assertFalse(np.array_equal(frame, without.frame(21)))
        self.assertNotEqual(FrameKeys(with_aa, "test").key(21), FrameKeys(without, "test").key(21))
        np.testing.assert_array_equal(frame, with_aa.frame(21))
        # カットの前は全ての露光サンプルが同一時刻。間接光も静止画と一致する。
        doc.pop("motionBlur")
        np.testing.assert_array_equal(without.frame(19), self.scene(doc).frame(19))

    def test_skin_protection_and_hdr_rolloff(self):
        quality = self.scene(fixture() | {"v4": {}}).quality
        quality.finish = {
            "skinProtection": 1.0,
            "saturation": 0.0,
            "shoulder": 0.55,
            "backgroundEV": -1,
            "characterEV": 1,
        }
        face = shape("sphere", [1] * 3, [0] * 3, 1)
        face.owner = "actor"
        face.mat.mode, face.mat_name = 3, "skin"
        (face,) = quality.style([face])
        quality.actors.add("actor")
        post = PostStack([{"op": "grade", "saturation": 0.0}], quality.scene)
        pixels = np.zeros((1, 3), AOV_DTYPE)
        pixels["batch"][0, 0] = 1
        hdr = np.array([[[0.3, 0.1, 0.05], [0.2, 0.2, 0.2], [8.0, 8.0, 8.0]]], np.float32)
        sample = SimpleNamespace(hdr=hdr, pixels=pixels, post=post, batches=[face], skin=None)
        quality.apply_finish(get_lib(), sample)
        np.testing.assert_allclose(hdr[0, 0], [0.6, 0.2, 0.1], atol=1e-6)
        self.assertAlmostEqual(float(hdr[0, 1, 0]), 0.1)
        self.assertTrue(0.8 < hdr[0, 2, 0] < 4)
        rgb = np.empty(hdr.shape, np.uint8)
        post.apply(get_lib(), hdr, rgb, 0, skin_mask=sample.skin)
        self.assertGreater(int(rgb[0, 0, 0]), int(rgb[0, 0, 1]) + 25)

    def test_bloom_does_not_subtract_source(self):
        doc = stage()
        sc = self.scene(doc)
        sample = sc.quality.sample(15)
        sample.hdr.fill(0)
        sc.quality.finish = {"bloomLights": {"cyan": 5.0}, "bloomRadius": 0.03}
        sc.quality.apply_finish(get_lib(), sample)
        self.assertGreater(sample.hdr.max(), 0.0)
        self.assertGreaterEqual(sample.hdr.min(), 0.0)

    def test_screens_split_and_disabled(self):
        doc = fixture()
        doc["nodes"]["led"] = {"shape": "plane", "translation": [0, -1, 0]}
        doc["stageEffects"] = {"screens": [{"node": "led", "resolution": 32}]}
        doc["shots"][0]["splitScreen"] = {"panels": [{"camera": "front"}, {"camera": "back"}]}
        self.assertIsNone(self.scene(doc).quality)
        doc["v4"] = {"lighting": {"ledBounce": 0.45}, "sampling": {"temporal": 0.4}}
        sc = self.scene(doc)
        lights = sc.frame_inputs(1)[-2]["lights"]
        self.assertEqual(len([v for v in lights if v["id"].startswith("led:")]), 3)
        np.testing.assert_array_equal(sc.frame(1), self.scene(doc).frame(1))

    def test_invalid_configuration(self):
        for spec in [
            {"sampling": {"anisotropy": 3}},
            {"sampling": {"temporal": 2}},
            {"character": {"materials": {"unknown": {"role": "hair"}}}},
            {"lighting": {"lightmaps": [{"node": "red"}]}},
            {"finish": {"bloomLights": {"missing": 1}}},
        ]:
            with self.subTest(spec=spec), self.assertRaises(SceneError):
                self.scene(fixture() | {"v4": spec})
