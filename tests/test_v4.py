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

from aov_export import export_aov_sequence
from diagnostics import Frame
from frame_cache import FrameKeys
from gi_probe import bake_static_probe, probe_to_ibl_map
from ibl import IblMap
from mipmap import MipCache
from post import PostStack
from render import get_lib, material
from scene import Scene, SceneError
from scene_draw import AOV_DTYPE, camera_matrix, capture_opaque, draw_scene, shape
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


def front_plane():
    plane = shape("plane", [1] * 3, [0] * 3, 1)
    plane.pos[:, 1] = -plane.pos[:, 2]
    plane.pos[:, 2] = 0
    plane.normal[:] = [0, 0, 1]
    return plane


def striped_albedo(du, dv, taps, rotation=0):
    # 平行投影で1画素あたりのテクセル変位を指定。4行ごとに白黒が切り替わる。
    pixels = np.full((64, 64, 4), 255, np.uint8)
    pixels[(np.arange(64) + 2) % 8 < 4, :, :3] = 0
    plane = front_plane()
    xy = plane.pos[:, :2] * [16, -16]
    plane.uv = np.ascontiguousarray(0.5 + xy @ np.array([du, dv]).T / 64, np.float32)
    plane.mat = material(
        SimpleNamespace(texture=lambda _: (pixels, 10497, 10497)),
        {
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
            "extensions": {"VRMC_materials_mtoon": {"uvAnimationRotationSpeedFactor": rotation}},
            "doubleSided": True,
        },
        full_mtoon=True,
        mipmapped=True,
        filter_taps=taps,
    )
    light = {
        "direction": [0, 0, 1],
        "color": [1] * 3,
        "ambient": 1,
        "diffuse": 0,
        "shadowMap": 0,
        "uvTime": 1,
    }
    aov = np.zeros((32, 32), AOV_DTYPE)
    draw_scene([plane], np.eye(4), 32, 32, 1, [0] * 3, light, capture={"pixels": aov})
    return aov["albedo"][8:24, 8:24, 0]


class V4Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "scene.json"

    def scene(self, doc):
        return Scene(self.path, json.dumps(doc).encode())

    def test_aov_only_matches_full_pass(self):
        scene = self.scene(fixture() | {"v4": {}})
        _, _, light, bg, batches, mvp, _ = scene.frame_geometry(0)
        for samples in (1, 2, 3):
            full = np.zeros((scene.h, scene.w), AOV_DTYPE)
            draw_scene(batches, mvp, scene.w, scene.h, samples, bg, light, capture={"pixels": full})
            self.assertTrue(full["batch"].any())
            self.assertTrue((full["batch"] == 0).any())
            pixels, depth = capture_opaque(batches, mvp, scene.w, scene.h, samples)
            self.assertIsNone(depth)
            np.testing.assert_array_equal(pixels, full)
            pixels, depth = capture_opaque(batches, mvp, scene.w, scene.h, samples, with_depth=True)
            np.testing.assert_array_equal(pixels, full)
            self.assertTrue((depth < 1).any())

    def test_anisotropy_uses_correlated_uv_gradients(self):
        # dUV/dx=(8,1)、dUV/dy=(8,-1)。両者は等長だが主軸比は8。
        legacy = striped_albedo([8, 8], [1, -1], 1)
        filtered = striped_albedo([8, 8], [1, -1], 8)
        np.testing.assert_allclose(legacy, 0.5, atol=0.01)
        self.assertGreater(np.ptp(filtered), 0.8)

    def test_mtoon_rotates_anisotropic_taps_with_uv(self):
        animated = striped_albedo([8, 0], [0, 1], 8, np.pi / 2)
        baked = striped_albedo([0, 1], [-8, 0], 8)
        np.testing.assert_allclose(animated, baked, atol=1e-5)
        np.testing.assert_allclose(baked, 0.5, atol=1e-5)

    def test_lens_diagnostics_follow_visible_surface(self):
        doc = fixture() | {"v4": {}, "samples": 1}
        base = Frame(self.scene(doc), 0)
        y, x = np.indices(base.pixels.shape) + 0.5
        h, w = x.shape
        radius = ((x - w / 2) ** 2 + (y - h / 2) ** 2) / ((w * w + h * h) / 4)
        for distortion in (0.16, -0.16):
            doc["v4"]["finish"] = {"distortion": distortion}
            view = Frame(self.scene(doc), 0)
            scale = (1 + distortion * radius) / (1 + max(0, distortion))
            ix = ((x - w / 2) * scale + w / 2).astype(int)
            iy = ((y - h / 2) * scale + h / 2).astype(int)
            expected = base.pixels[iy, ix]
            np.testing.assert_array_equal(view.pixels, expected)
            for name in ("objectId", "materialId"):
                np.testing.assert_array_equal(view.channels[name], base.channels[name][iy, ix])
            moved = (expected["batch"] != 0) & (base.pixels["batch"] == 0) & (view.rgb[..., 0] > 245)
            self.assertTrue(moved.any())
            py, px = np.argwhere(moved)[0]
            info = view.inspect(int(px), int(py))
            self.assertEqual(info["hit"]["node"], "red")
            self.assertGreater(info["linearRGB"][0], 0.9)
            np.testing.assert_allclose(info["interactionResidual"], 0, atol=1e-6)

    def test_srgb_callout_uses_distorted_subject_and_named_matte(self):
        h, w = 32, 64
        post = PostStack([], self.scene(fixture()))
        lib = get_lib()
        mask = np.zeros((h, w), np.float32)
        mask[:, :50] = 1
        tile = SimpleNamespace(alpha=np.ones((h, w, 1), np.float32), rgb=np.ones((h, w, 3), np.float32))
        co = {"tile": tile, "x": 0, "y": 0, "hdr_mode": False}
        hdr = np.repeat(mask[..., None], 3, axis=2)
        expected = np.empty_like(hdr)
        lib.v4_lens(expected.ctypes.data, hdr.ctypes.data, w, h, 0.16)
        for named in (False, True):
            rgb = np.empty_like(hdr, np.uint8)
            post.apply(
                lib,
                np.zeros_like(hdr),
                rgb,
                0,
                distortion=0.16,
                subject_mask=np.zeros_like(mask) if named else mask,
                aov_mattes={"actor": mask},
                callouts=[co | {"matte": "actor" if named else None}],
            )
            np.testing.assert_allclose(rgb, (1 - expected) * 255, atol=1)
        np.testing.assert_array_equal(mask[0], np.arange(w) < 50)

    def test_motion_export_uses_visible_surface_and_both_distorted_endpoints(self):
        w, h = 160, 96
        doc = fixture() | {
            "samples": 2,
            "resolution": [w, h],
            "shots": [{"start": 0, "camera": "front"}],
            "nodes": {
                "strip": {
                    "shape": "box",
                    "translation": {
                        "keys": [
                            {"frame": 0, "value": [-1.25, 0, 0]},
                            {"frame": 2, "value": [-0.7, 0.2, 0]},
                        ]
                    },
                    "scale": [0.12, 1, 0.01],
                },
            },
        }

        def export(k, direction):
            doc["v4"] = {"finish": {"distortion": k}}
            self.path.write_text(json.dumps(doc))
            out = self.path.parent / f"{direction}-{k}"
            export_aov_sequence(
                self.path,
                out,
                channels=["objectId", "motionVector"],
                fmt="npy",
                frames_spec="1:2",
                direction=direction,
            )
            ids = np.load(out / "frame_00001.objectId.npy")
            flow = np.load(out / "frame_00001.motionVector.npy")
            np.testing.assert_array_equal(flow[..., 2] == 1, ids != 0)
            self.assertGreater(np.count_nonzero(ids), 50)
            return flow

        half = np.array([w, h]) / 2
        radius2 = half @ half

        def display(point, k):
            # 逆引き式を反復して独立に解く。
            result = point
            for _ in range(16):
                r2 = (result**2).sum(axis=1, keepdims=True) / radius2
                result = point * (1 + max(0, k)) / (1 + k * r2)
            return result

        for direction, sign in (("forward", 1), ("backward", -1)):
            raw = export(0, direction)
            for k in (0.16, -0.16):
                flow = export(k, direction)
                valid = flow[..., 2] > 0
                xy = np.argwhere(valid)[:, ::-1] + 0.5 - half
                scale = (1 + k * (xy**2).sum(axis=1, keepdims=True) / radius2) / (1 + max(0, k))
                source = (half + xy * scale).astype(int)
                current = source + 0.25 - half
                adjacent = current + sign * raw[source[:, 1], source[:, 0], :2]

                expected = sign * (display(adjacent, k) - display(current, k))
                np.testing.assert_allclose(flow[valid, :2], expected, atol=1e-4)

    def test_opaque_edge_exposes_each_sample(self):
        doc = fixture() | {
            "samples": 2,
            "background": [0, 0, 0.4],
            "nodes": {"actor": {"shape": "plane", "translation": [0.029, 0, 0]}},
            "shots": [{"start": 0, "camera": "front"}],
            "v4": {"character": {"nodes": ["actor"]}, "finish": {"characterEV": 1}},
        }
        for mode in ("average", "karis"):
            sc = self.scene(doc | {"post": [{"op": "resolve", "mode": mode}]})
            actor = front_plane()
            actor.mat.base_factor[:] = [0.1, 0, 0, 1]
            sc.shapes["actor"] = actor
            sample = sc.quality.sample(0)
            sc.quality.apply_finish(get_lib(), sample)
            row = sample.hdr[48]
            edge = row[(row[:, 0] > 0) & (row[:, 2] > 0)]
            weights = [1 / 1.2, 1 / 1.4] if mode == "karis" else None
            expected = np.average([[0.2, 0, 0], [0, 0, 0.4]], axis=0, weights=weights)
            np.testing.assert_allclose(edge, [expected, expected], atol=1e-6)

    def test_glass_reflection_uses_its_own_exposure(self):
        for actor, multiplier in (("actor", 1), ("window", 2)):
            sc = self.scene(
                fixture()
                | {
                    "samples": 1,
                    "nodes": {
                        "window": {"shape": "plane", "translation": [0, 0, 1], "scale": [3] * 3},
                        "actor": {"shape": "box", "color": [0] * 3},
                    },
                    "shots": [{"start": 0, "camera": "front"}],
                    "v4": {"character": {"nodes": [actor]}, "finish": {"characterEV": 1}},
                }
            )
            window = front_plane()
            window.glass = {"transmission": 0, "ior": 1.5}
            sc.shapes["window"] = window
            sample = sc.quality.sample(0)
            sc.quality.apply_finish(get_lib(), sample)
            np.testing.assert_allclose(sample.hdr[48, :, 2], 0.04 * multiplier, atol=1e-6)

    def test_specular_aa_is_invariant_to_normal_length(self):
        ball = shape("sphere", [1] * 3, [0] * 3, 1)
        ball.mat = material(None, {"extensions": {"VRMC_materials_mtoon": {}}}, full_mtoon=True)
        ball.mat_name = "leather"
        light = {"direction": [0, 0, 1], "color": [1] * 3, "ambient": 0, "diffuse": 1, "shadowMap": 0}
        for amount in (0, 1):
            q = self.scene(fixture() | {"v4": {"sampling": {"specularAA": amount}}}).quality
            (batch,) = q.style([ball])
            original = draw_scene([batch], np.eye(4), 64, 64, 1, [0] * 3, light, return_hdr=True)[0]
            batch.normal = batch.normal * 0.5
            scaled = draw_scene([batch], np.eye(4), 64, 64, 1, [0] * 3, light, return_hdr=True)[0]
            np.testing.assert_allclose(scaled, original, atol=1e-6)

    def test_nonmetal_highlight_follows_directional_intensity(self):
        plane = front_plane()
        plane.mat = material(None, {"extensions": {"VRMC_materials_mtoon": {}}}, full_mtoon=True)
        plane.mat_name = "leather"
        q = self.scene(fixture() | {"v4": {"character": {"key": [0] * 3, "rim": [0] * 3}}}).quality
        (batch,) = q.style([plane])
        light = {"direction": [0, 0, 1], "color": [1] * 3, "ambient": 0, "shadowMap": 0}

        def highlight(power):
            result = draw_scene(
                [batch], np.eye(4), 32, 32, 1, [0] * 3, light | {"diffuse": power}, return_hdr=True
            )[0]
            return result[16, 16]

        full = highlight(1)
        self.assertGreater(full[0], 0.1)
        np.testing.assert_allclose(highlight(0), 0, atol=1e-6)
        np.testing.assert_allclose(highlight(0.5), full / 2, atol=1e-6)

    def test_alpha_blends_use_each_layers_exposure(self):
        for samples in (1, 2):
            doc = fixture() | {
                "samples": samples,
                "background": [0, 0, 0.4],
                "nodes": {
                    "actor": {"shape": "box", "color": [0.5, 0, 0], "alpha": 0.25},
                    "veil": {"shape": "box", "translation": [0, 0, 1.1], "color": [0, 0.4, 0], "alpha": 0.5},
                },
                "shots": [{"start": 0, "camera": "front"}],
                "v4": {"character": {"nodes": ["actor"]}, "finish": {"characterEV": 1, "backgroundEV": -1}},
            }
            quality = self.scene(doc).quality
            sample = quality.sample(0)
            quality.apply_finish(get_lib(), sample)
            # 奥から背景、人物、ベール。手前のベールには背景のEVを使う。
            np.testing.assert_allclose(sample.hdr[48, 48], [0.125, 0.1, 0.075], atol=1e-6)
            np.testing.assert_allclose(sample.hdr[0, 0], [0, 0, 0.2], atol=1e-6)

    def test_mtoon_exposure_preserves_background_at_partial_coverage(self):
        doc = fixture() | {
            "samples": 2,
            "background": [0, 0, 0.4],
            "nodes": {"actor": {"shape": "plane", "translation": [0.029, 0, 0]}},
            "shots": [{"start": 0, "camera": "front"}],
            "v4": {"character": {"nodes": ["actor"]}, "finish": {"characterEV": 1}},
        }
        plane = front_plane()
        plane.mat = material(
            None,
            {
                "alphaMode": "BLEND",
                "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 0.25]},
                "emissiveFactor": [0.5, 0, 0],
                "extensions": {"VRMC_materials_mtoon": {}},
            },
            allow_blend=True,
            full_mtoon=True,
        )
        for mode in ("average", "karis"):
            sc = self.scene(doc | {"post": [{"op": "resolve", "mode": mode}]})
            sc.shapes["actor"] = plane
            sample = sc.quality.sample(0)
            sc.quality.apply_finish(get_lib(), sample)
            row = sample.hdr[48]
            covered = np.array([0.25, 0, 0.3])
            uncovered = np.array([0, 0, 0.4])
            np.testing.assert_allclose(row[48], covered, atol=1e-6)
            # 4サンプル中2つだけが人物に覆われる左右の境界。代表サンプルの所属は逆になる。
            edge = row[(row[:, 0] > 0.01) & (row[:, 0] < 0.24)]
            self.assertEqual(len(edge), 2)
            weights = [1 / 1.3, 1 / 1.4] if mode == "karis" else None
            expected = np.average([covered, uncovered], axis=0, weights=weights)
            np.testing.assert_allclose(edge, [expected, expected], atol=2e-6)

    def test_glass_preserves_exposure_of_refracted_transparent_layer(self):
        def background(ev):
            sc = self.scene(
                fixture()
                | {
                    "samples": 1,
                    "background": [0, 0, 0.4],
                    "nodes": {
                        "actor": {"shape": "box", "alpha": 0.5, "color": [0] * 3},
                        "window": {"shape": "plane", "translation": [0, 0, 1], "scale": [3] * 3},
                    },
                    "shots": [{"start": 0, "camera": "front"}],
                    "v4": {"character": {"nodes": ["actor"]}, "finish": {"characterEV": ev}},
                }
            )
            window = front_plane()
            window.normal[:] = [0.6, 0, 0.8]
            window.glass = {"ior": 1.5, "thickness": 0.6}
            sc.shapes["window"] = window
            sample = sc.quality.sample(0)
            sc.quality.apply_finish(get_lib(), sample)
            return sample.hdr[48, sample.pixels["batch"][48] == 0, 2]

        # 黒い人物の露出を変えても、ガラスに屈折して届く背景の青は変わらない。
        reference = background(0)
        self.assertGreater(np.ptp(reference), 0.15)
        np.testing.assert_allclose(background(1), reference, atol=1e-6)

    def test_probe_box_exit_on_surface_is_continuous(self):
        env = probe([0, 0, -1], [0] * 3)
        for mip in env._keep[1]:
            mip[:] = np.linspace(0, 1, mip.shape[1])[None, :, None]
        plane = front_plane()
        plane.mat = material(None, {"pbrMetallicRoughness": {"roughnessFactor": 0.05}}, physical=True)
        plane.normal[:] = [np.sin(np.pi / 8), 0, np.cos(np.pi / 8)]
        light = {"direction": [0, 0, 1], "color": [1] * 3, "ambient": 0, "diffuse": 0, "shadowMap": 0}

        def sample(z):
            env.box_max[2] = z
            return draw_scene(
                [plane], np.eye(4), 32, 32, 1, [0] * 3, light, environment=env, return_hdr=True
            )[0][16, 16]

        self.assertGreater(abs(sample(1)[0] - sample(1e-6)[0]), 0.05)
        np.testing.assert_allclose(sample(0), sample(1e-6), atol=1e-5)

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
