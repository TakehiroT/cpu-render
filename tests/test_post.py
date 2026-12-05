import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from test_scene import fixture

from render import get_lib
from scene import open_project


class PostTests(unittest.TestCase):
    def scene(self, stages):
        doc = fixture()
        doc["post"] = stages
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.json"
            path.write_text(json.dumps(doc))
            return open_project(path)

    def test_hdr_ev_preserves_emission_above_one(self):
        doc = fixture()
        doc["nodes"]["red"].update(color=[0, 0, 0], emission=[4, 2, 1])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hdr.json"
            doc["post"] = [{"op": "tone", "ev": -2}]
            path.write_text(json.dumps(doc))
            rgb = open_project(path).frame(0)
            self.assertTrue(np.any(np.all(rgb == [255, 188, 137], axis=2)))

    def test_dark_gradient_dither_and_frame_independence(self):
        stack = self.scene([{"op": "dither", "seed": 19}]).post
        hdr = np.broadcast_to(
            np.linspace(0.001, 0.02, 250, dtype=np.float32)[None, :, None],
            (256, 250, 3),
        ).copy()
        rgb = np.empty(hdr.shape, np.uint8)
        stack.apply(get_lib(), hdr, rgb, 2)
        # 各列の平均輝度が8bit最小単位より細かく変化する。
        self.assertGreater(np.unique(rgb[:, :, 0].mean(axis=0)).size, 200)
        scene = self.scene(
            [
                {"op": "bloom"},
                {"op": "grade", "gamma": [1.1, 1.2, 1]},
                {"op": "lens", "grain": 0.002},
                {"op": "tone", "curve": "neutral"},
                {"op": "dither", "seed": 7},
            ]
        )
        scene.prepare_parallel()

        def digest(f):
            return hashlib.sha256(scene.frame(f)).hexdigest()

        frames = [0, 1, 2, 3]
        expected = [digest(f) for f in frames]
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(digest, reversed(frames))), expected[::-1])
        self.assertEqual(digest(2), expected[2])

    def test_native_serial_and_gcd_png_match(self):
        from PIL import Image

        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            hashes = []
            for serial in ("1", "0"):
                path = Path(tmp) / (serial + ".png")
                subprocess.run(
                    [
                        sys.executable,
                        str(root / "scene.py"),
                        "frame",
                        str(root / "examples/neon.json"),
                        "--frame",
                        "24",
                        "--out",
                        str(path),
                    ],
                    env=dict(os.environ, CPU_RENDER_SERIAL=serial),
                    check=True,
                    capture_output=True,
                )
                with Image.open(path) as im:
                    hashes.append(hashlib.sha256(im.convert("RGB").tobytes()).digest())
            self.assertEqual(hashes[0], hashes[1])

    def test_empty_and_average_encode_partial_tiles(self):
        doc = fixture()
        doc["resolution"] = [98, 66]
        doc["samples"] = 2
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.json"
            path.write_text(json.dumps(doc))
            expected = open_project(path).frame(0)
            for stages in ([], [{"op": "resolve", "mode": "average"}]):
                doc["post"] = stages
                path.write_text(json.dumps(doc))
                np.testing.assert_array_equal(open_project(path).frame(0), expected)

    def test_streak_is_continuous_at_level_boundaries(self):
        stripe = np.zeros((8, 8, 3), np.float32)
        stripe[:, 0] = 1
        results = []
        for radius in (0.25, 0.250001):
            out = stripe.copy()
            self.assertEqual(
                get_lib().post_bloom(out.ctypes.data, 8, 8, radius, 1.0, 1.0), 0
            )
            results.append(out)
        np.testing.assert_allclose(*results, atol=1e-5)

    def test_pass_order(self):
        with self.assertRaisesRegex(ValueError, "末尾"):
            self.scene([{"op": "dither"}, {"op": "tone"}])

    def test_resolve_karis_reduces_bright_partial_coverage(self):
        doc = fixture()
        doc["samples"] = 2
        doc["nodes"]["red"]["emission"] = [12, 12, 12]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.json"

            def draw(mode):
                doc["post"] = [
                    {"op": "resolve", "mode": mode},
                    {"op": "tone", "ev": -4},
                ]
                path.write_text(json.dumps(doc))
                return open_project(path).frame(0)

            avg, karis = draw("average"), draw("karis")
            self.assertLess(karis.sum(), avg.sum())
            self.assertEqual(karis.max(), avg.max())

    def test_cube_tetrahedra_domain_and_cache_key(self):
        from frame_cache import FrameKeys

        doc = fixture()
        doc["post"] = [{"op": "lut", "file": "grade.cube"}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.json"
            path.write_text(json.dumps(doc))
            cube = path.with_name("grade.cube")
            # 対角端点だけ白。四面体補間の解析解は min(r,g,b)。
            cube.write_text(
                "LUT_3D_SIZE 2\nDOMAIN_MAX 2 2 2\n" + "0 0 0\n" * 7 + "1 1 1\n"
            )
            scene = open_project(path)
            old_key = FrameKeys(scene, "v1").key(0)
            import itertools

            values = np.array(
                list(itertools.permutations([0.2, 0.5, 0.8])), dtype="f4"
            )[None, :, :]
            rgb = np.empty(values.shape, np.uint8)
            scene.post.apply(get_lib(), values, rgb, 0)
            np.testing.assert_allclose(values, 0.1)
            cube.write_text(cube.read_text().replace("1 1 1\n", "1 0 0\n"))
            self.assertNotEqual(old_key, FrameKeys(open_project(path), "v1").key(0))
            cube.write_text("LUT_3D_SIZE 17\n1 1 1\n")
            with self.assertRaisesRegex(ValueError, "エントリー数"):
                open_project(path)

    def test_extreme_grade_preserves_finite_highlights(self):
        for saturation in (1, 4):
            stack = self.scene([{"op": "grade", "gain": [16] * 3,
                                 "gamma": [0.01] * 3, "saturation": saturation}]).post
            hdr = np.array([[[.5, .5, .5], [.5, .01, .01]]], dtype=np.float32)
            rgb = np.empty(hdr.shape, np.uint8)
            stack.apply(get_lib(), hdr, rgb, 0)
            self.assertTrue(np.isfinite(hdr).all())
            np.testing.assert_array_equal(rgb, [[[255] * 3, [255, 0, 0]]])

    def test_extreme_grade_survives_bloom_and_exposure(self):
        grade = {"op":"grade","gain":[16]*3,"gamma":[.01]*3}
        bloom = {"op":"bloom","strength":.8,"radius":.8,"streak":.9}
        tone = {"op":"tone","ev":1,"curve":"neutral"}
        for stages in ([grade,bloom], [grade,tone], [grade,bloom,tone]):
            hdr = np.full((17, 33, 3), .5, np.float32)
            rgb = np.empty(hdr.shape,np.uint8)
            self.scene(stages).post.apply(get_lib(), hdr, rgb, 0)
            self.assertTrue(np.isfinite(hdr).all())
            np.testing.assert_array_equal(rgb, np.full_like(rgb,255))
        # 飽和した正・負の値が隣接する場合も補間中の差を有限に保つ。
        hdr[:8] = np.finfo(np.float32).max
        hdr[8:] = -np.finfo(np.float32).max
        self.scene([bloom]).post.apply(get_lib(), hdr, rgb, 0)
        self.assertTrue(np.isfinite(hdr).all())

    def test_bloom_energy_grade_and_spatial_effects(self):
        def apply(stages, source):
            stack = self.scene(stages).post
            values = source.copy()
            rgb = np.empty(values.shape, np.uint8)
            stack.apply(get_lib(), values, rgb, 0)
            return values

        uniform = np.full((128, 256, 3), 0.6, np.float32)
        bloom = [{"op": "bloom", "radius": 0.05, "strength": 0.8, "streak": 0.3}]
        np.testing.assert_allclose(apply(bloom, uniform), uniform, atol=1e-6)
        spot = np.zeros_like(uniform)
        spot[60:68, 124:132] = 4
        halo = apply(bloom, spot)
        self.assertGreater(halo[64, 120, 0], 0)
        self.assertAlmostEqual(float(halo.sum() / spot.sum()), 1.0, places=4)
        grade = apply(
            [
                {
                    "op": "grade",
                    "lift": [0.1, 0.1, 0.1],
                    "gamma": [1, 2, 1],
                    "gain": [1, 1, 2],
                }
            ],
            uniform,
        )
        np.testing.assert_allclose(grade[64, 128], [0.7, 0.7**0.5, 1.4], rtol=1e-6)
        lens = apply([{"op": "lens", "vignette": 1}], uniform)
        self.assertLess(lens[0, 0, 0], lens[64, 128, 0])
        spot[16:32, 32:48] = 1
        fringe = apply([{"op": "lens", "aberration": 0.5}], spot)
        self.assertFalse(np.array_equal(fringe[:, :, 0], fringe[:, :, 2]))

    def test_dither_encode_matches_exact_pow(self):
        import re
        from pathlib import Path
        from render import get_lib

        lib = get_lib()
        w, h = 256, 256
        rng = np.random.default_rng(12345)
        # 境界値・極小値・[0,1]全域・非有限値を網羅する HDR 配列
        vals = rng.random((h, w, 3), dtype=np.float32)
        vals[0, :64, :] = np.linspace(0.0, 0.01, 64, dtype=np.float32)[:, None]
        vals[1, 0, :] = [-0.5, 1.5, np.nan]
        vals[1, 1, :] = [np.inf, -np.inf, 0.0031308]
        hdr = np.ascontiguousarray(vals, np.float32)

        # C++ の post::random_centered / post::blue_noise を厳密再現
        ys, xs = np.mgrid[0:h, 0:w].astype(np.uint32)
        seed, frame = np.uint32(7), np.uint32(13)
        with np.errstate(over="ignore"):
            rh = seed ^ (frame * np.uint32(0x9E3779B9)) ^ (xs * np.uint32(0x85EBCA6B)) ^ (ys * np.uint32(0xC2B2AE35))
            rh ^= rh >> np.uint32(16)
            rh *= np.uint32(0x7FEB352D)
            rh ^= rh >> np.uint32(15)
            rh *= np.uint32(0x846CA68B)
            rh ^= rh >> np.uint32(16)
            noise_rand = ((rh >> np.uint32(8)).astype(np.float32) * np.float32(1.0 / 16777216.0) - np.float32(0.5))[:, :, None]

            bn_text = (Path(__file__).resolve().parent.parent / "blue_noise.hpp").read_text()
            body = bn_text[bn_text.index("{") + 1 : bn_text.rindex("}")]
            ranks = np.array([int(x) for x in re.findall(r"\d+", body)], dtype=np.uint16).reshape(64, 64)
            bh = seed ^ (frame * np.uint32(0x9E3779B9))
            bh ^= bh >> np.uint32(16)
            bh *= np.uint32(0x7FEB352D)
            bh ^= bh >> np.uint32(15)
            bxx = (xs + bh) & np.uint32(63)
            byy = (ys + (bh >> np.uint32(6))) & np.uint32(63)
            noise_blue = ((ranks[byy, bxx].astype(np.float32) + np.float32(0.5)) / np.float32(4096.0) - np.float32(0.5))[:, :, None]

        # 変更前の C++ pow 経路と同一の float32 評価（round-half-to-even = np.rint）
        v_clamped = np.where(np.isfinite(hdr), np.clip(hdr, 0.0, 1.0), np.where(hdr > 0.0, 1.0, 0.0)).astype(np.float32)
        s_ref = np.where(
            v_clamped <= np.float32(0.0031308),
            np.float32(12.92) * v_clamped,
            np.float32(1.055) * np.power(v_clamped, np.float32(1.0 / 2.4)) - np.float32(0.055),
        ).astype(np.float32)

        for dither_mode, noise in ((1, noise_rand), (2, noise_blue)):
            out = np.empty((h, w, 3), np.uint8)
            lib.post_encode(hdr.ctypes.data, out.ctypes.data, w, h, dither_mode, int(seed), int(frame))
            out2 = np.empty((h, w, 3), np.uint8)
            lib.post_encode(hdr.ctypes.data, out2.ctypes.data, w, h, dither_mode, int(seed), int(frame))
            self.assertTrue(np.array_equal(out, out2))
            self.assertEqual(int(out[1, 0, 0]), 0)
            self.assertEqual(int(out[1, 0, 1]), 255)
            self.assertEqual(int(out[1, 0, 2]), 0)
            self.assertEqual(int(out[1, 1, 0]), 255)
            self.assertEqual(int(out[1, 1, 1]), 0)
            expected = np.clip(np.rint(s_ref * np.float32(255.0) + noise), 0.0, 255.0).astype(np.uint8)
            self.assertTrue(np.array_equal(out, expected))
