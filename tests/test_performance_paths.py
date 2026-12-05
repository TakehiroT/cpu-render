"""高速化経路（ポスト融合・歌詞4Kキャッシュ・プローブ省略・pixel shading・ベイク高速化）の厳密性テスト。"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from test_scene import fixture

from animation import slerp
from body_proxy import _min_clearance_point, _point_segment_vec
from frame_cache import FrameKeys
from gltf import local_matrix
from motion import rotation_basis
from render import PostPixelOp, get_lib, material
from scene import open_project
from scene_draw import Batch, camera_matrix, draw_scene
from text_overlay import FontRaster


class PerformancePathsTests(unittest.TestCase):
    def test_post_pixel_chain_bit_exact_with_individual_passes(self):
        lib = get_lib()
        rng = np.random.default_rng(20261205)
        w, h = 64, 48
        src = rng.uniform(-0.05, 2.5, size=(h, w, 3)).astype(np.float32)

        lift = np.array([0.01, -0.005, 0.02], dtype=np.float32)
        gamma = np.array([1.0, 1.15, 0.92], dtype=np.float32)
        gain = np.array([1.08, 0.97, 1.03], dtype=np.float32)
        sat = 1.12
        scale = 1.25
        lut_n = 5
        lut_table = rng.uniform(0.0, 1.0, size=(lut_n**3, 3)).astype(np.float32)
        lut_low = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        lut_high = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        vig, grain, lseed, frame = 0.18, 0.02, 77, 13
        fade = 0.75

        for dither in (0, 1, 2):
            # Reference: individual C passes
            ref_hdr = src.copy()
            lib.post_grade(ref_hdr.ctypes.data, w, h, lift.ctypes.data, gamma.ctypes.data, gain.ctypes.data, sat)
            lib.post_tone(ref_hdr.ctypes.data, w, h, scale, 1)
            lib.post_lut(ref_hdr.ctypes.data, w, h, lut_table.ctypes.data, lut_n, lut_low.ctypes.data, lut_high.ctypes.data)
            lib.post_lens(ref_hdr.ctypes.data, w, h, 0, 0.0, vig, grain, lseed, frame)
            ref_hdr *= np.float32(fade)
            ref_rgb = np.empty((h, w, 3), np.uint8)
            lib.post_encode(ref_hdr.ctypes.data, ref_rgb.ctypes.data, w, h, dither, 42, frame)

            # Fused: single pass
            fused_hdr = src.copy()
            fused_rgb = np.empty((h, w, 3), np.uint8)
            ops = (PostPixelOp * 5)(
                PostPixelOp(kind=1, f0=sat, p0=lift.ctypes.data, p1=gamma.ctypes.data, p2=gain.ctypes.data),
                PostPixelOp(kind=2, i0=1, f0=scale),
                PostPixelOp(kind=3, i0=lut_n, p0=lut_table.ctypes.data, p1=lut_low.ctypes.data, p2=lut_high.ctypes.data),
                PostPixelOp(kind=4, u0=lseed, u1=frame, f0=vig, f1=grain),
                PostPixelOp(kind=5, f0=fade),
            )
            lib.post_pixel_chain(
                fused_hdr.ctypes.data, fused_rgb.ctypes.data, w, h, ops, 5, 1, dither, 42, frame
            )
            self.assertTrue(
                np.array_equal(fused_rgb, ref_rgb),
                f"dither={dither}: fused post_pixel_chain differed from individual passes",
            )

    def test_probe_skip_matches_full_visibility_semantics(self):
        # 1) Subject partially behind transparent quad (still opaque-visible in other tiles)
        # 2) Subject completely behind fully opaque alpha=1 BLEND quad -> NOT visible
        # 3) Subject completely behind semi-transparent alpha=0.5 BLEND quad -> visible
        mvp = camera_matrix(np.array([0.0, 0.0, 3.0]), np.zeros(3), 50, 1.0, 0.1, 10.0)
        light = {"direction": [0, 0, 1], "color": [1, 1, 1], "ambient": 1.0, "diffuse": 0.0, "shadowMap": 0}

        def make_quad(x0, x1, y0, y1, z, color, alpha, owner):
            pos = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], dtype=np.float64)
            nrm = np.tile([0.0, 0.0, 1.0], (4, 1))
            uv = np.zeros((4, 2), dtype=np.float32)
            col = np.ones((4, 4), dtype=np.float32)
            ids = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
            mat = material(
                None,
                {
                    "pbrMetallicRoughness": {"baseColorFactor": [*color, alpha]},
                    "alphaMode": "BLEND" if alpha < 1.0 else "OPAQUE",
                    "doubleSided": True,
                },
                allow_blend=True,
            )
            if alpha == 1.0 and owner == "blocker":
                mat.cutoff = -2.0  # force BLEND with alpha=1.0
            return Batch(pos, nrm, uv, col, ids, mat, False, owner)

        subj = make_quad(-0.5, 0.5, -0.5, 0.5, 0.0, [1, 0, 0], 1.0, "hero")
        # Small corner decal (hero visible in non-blend tiles -> confirmed without probe)
        decal = make_quad(-0.5, -0.3, -0.5, -0.3, 0.2, [0, 0, 0], 0.5, "decal")
        _, vis1 = draw_scene([subj, decal], mvp, 64, 64, 2, [0, 0, 0], light, subjects=("hero",))
        self.assertIn("hero", vis1)

        # Full semi-transparent curtain covering hero -> probe fallback must detect visibility
        curtain_semi = make_quad(-2.0, 2.0, -2.0, 2.0, 0.5, [0, 0, 1], 0.5, "curtain")
        _, vis2 = draw_scene([subj, curtain_semi], mvp, 64, 64, 2, [0, 0, 0], light, subjects=("hero",))
        self.assertIn("hero", vis2)

        # Full alpha=1.0 BLEND blocker covering hero -> probe fallback must detect occlusion
        blocker = make_quad(-2.0, 2.0, -2.0, 2.0, 0.5, [0, 0, 0], 1.0, "blocker")
        _, vis3 = draw_scene([subj, blocker], mvp, 64, 64, 2, [0, 0, 0], light, subjects=("hero",))
        self.assertNotIn("hero", vis3)

    def test_pixel_shading_mode_quality_determinism_and_cache_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = fixture()
            doc["samples"] = 2
            doc["resolution"] = [128, 128]
            (root / "sample.json").write_text(json.dumps(doc))
            (root / "pixel.json").write_text(json.dumps(doc | {"shading": "pixel"}))

            s_sample = open_project(root / "sample.json")
            s_pixel = open_project(root / "pixel.json")
            self.assertFalse(s_sample.pixel_shading)
            self.assertTrue(s_pixel.pixel_shading)

            # Cache keys must differ between sample and pixel shading
            self.assertNotEqual(
                FrameKeys(s_sample, "v").key(0),
                FrameKeys(s_pixel, "v").key(0),
            )

            rgb_s = s_sample.frame(0)
            rgb_p1 = s_pixel.frame(0)
            rgb_p2 = s_pixel.frame(0)
            # Deterministic
            self.assertTrue(np.array_equal(rgb_p1, rgb_p2))
            # Visually very close (MSAA equivalent)
            mae = float(np.abs(rgb_s.astype(np.float32) - rgb_p1.astype(np.float32)).mean())
            self.assertLess(mae, 1.5)

    def test_fast_math_helpers_exactness(self):
        # rotation_basis: proper rotation, mirrored, and skewed (SVD fallback)
        rng = np.random.default_rng(99)
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        m = local_matrix({"rotation": q, "translation": [1.0, -2.0, 0.5]})
        r = rotation_basis(m)
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
        self.assertGreater(np.linalg.det(r), 0.999999)

        mirrored = m.copy()
        mirrored[:3, 0] *= -2.0
        r_m = rotation_basis(mirrored, preserve_reflection=True)
        self.assertLess(np.linalg.det(r_m), -0.999999)

        # slerp antipodal & near-identical
        q2 = -q
        mid = slerp(q, q2, 0.5)
        np.testing.assert_allclose(np.abs(np.dot(mid, q)), 1.0, atol=1e-12)

        # _min_clearance_point vs _point_segment_vec
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([0.0, 1.0, 0.0])
        p = np.array([0.3, 0.4, 0.4])
        dist, _, _, _ = _point_segment_vec(p, a, b)
        self.assertAlmostEqual(dist, 0.5, places=12)
        clr, name = _min_clearance_point(p, 0.1, [("cap", a, b, 0.15)], [("sph", np.array([5.0, 0.0, 0.0]), 0.1)])
        self.assertEqual(name, "cap")
        self.assertAlmostEqual(clr, 0.25, places=12)

    def test_font_raster_canonical_cache_reuses_across_scales(self):
        font_path = Path("/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc")
        if not font_path.exists():
            self.skipTest("System font unavailable")
        data = font_path.read_bytes()
        fr = FontRaster(data)
        style = {
            "size": 0.04,
            "stroke": 0.0015,
            "padding": 0.008,
            "shadow": [0.001, 0.002],
            "shadowColor": [0, 0, 0, 0.65],
            "strokeColor": [0.015, 0.02, 0.04],
            "color": [1, 1, 1],
        }
        t1 = fr.raster("テスト歌詞", style, 1920, 1080, scale=1.0)
        t2 = fr.raster("テスト歌詞", style, 1920, 1080, scale=1.04)
        self.assertEqual(len(fr._canonical_cache), 1)
        # Fresh uncached instance must produce bit-identical tile
        fr_fresh = FontRaster(data)
        t2_ref = fr_fresh.raster("テスト歌詞", style, 1920, 1080, scale=1.04)
        self.assertTrue(np.array_equal(t2.rgb, t2_ref.rgb))
        self.assertTrue(np.array_equal(t2.alpha, t2_ref.alpha))
        self.assertTrue(np.array_equal(t2.mask, t2_ref.mask))


if __name__ == "__main__":
    unittest.main()
