"""gi_probe.py のSH9エネルギー保存・決定論・キャッシュ・視差補正・Toksvig粗さの単体テスト。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from gi_probe import (
    _CUBE_FACES,
    _face_directions,
    bake_static_probe,
    compute_toksvig_roughness,
    evaluate_sh9,
    integrate_cubemap_sh9,
    parallax_correct_direction,
    probe_to_ibl_map,
)
from render import material
from scene_draw import Batch, camera_matrix, draw_scene


def _emissive_quad(center, normal, half_size, emission):
    c = np.asarray(center, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    ref = np.array([0.0, 0.0, 1.0] if abs(n[1]) > 0.99 else [0.0, 1.0, 0.0])
    u = np.cross(ref, n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    pts = np.array(
        [
            c - half_size * u - half_size * v,
            c + half_size * u - half_size * v,
            c + half_size * u + half_size * v,
            c - half_size * u + half_size * v,
        ],
        dtype=np.float64,
    )
    mat = material(
        None,
        {
            "pbrMetallicRoughness": {"baseColorFactor": [0.0, 0.0, 0.0, 1.0]},
            "emissiveFactor": list(emission),
            "doubleSided": True,
        },
        allow_blend=True,
        physical=True,
    )
    return Batch(
        pos=pts,
        normal=np.tile(n, (4, 1)),
        uv=np.zeros((4, 2), dtype=np.float32),
        color=np.ones((4, 4), dtype=np.float32),
        ids=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32),
        mat=mat,
        mirror=False,
        owner="emissive_panel",
    )


class GiProbeTests(unittest.TestCase):
    def test_sh9_energy_conservation_and_linear_field_accuracy(self):
        # 1. 定数放射輝度 L = 1.0 -> 任意の法線で放射照度 = pi
        const_faces = [np.ones((32, 32, 3), dtype=np.float32) for _ in range(6)]
        sh = integrate_cubemap_sh9(const_faces)
        self.assertEqual(sh.shape, (9, 3))
        self.assertEqual(sh.dtype, np.float32)
        np.testing.assert_allclose(sh[0] * 0.2820947918, np.pi, atol=2e-6)
        self.assertLess(float(np.abs(sh[1:]).max()), 1e-5)

        axes = np.array(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            dtype=np.float64,
        )
        np.testing.assert_allclose(evaluate_sh9(sh, axes), np.pi, atol=2e-5)

        # 2. 線形方向場 L(d) = 0.7 + 0.22 * d -> 解析解 pi*0.7 + (2*pi/3)*0.22*n と一致
        lin_faces = [
            (0.7 + 0.22 * _face_directions(32, fwd, up)).astype(np.float32)
            for _, fwd, up in _CUBE_FACES
        ]
        sh_lin = integrate_cubemap_sh9(lin_faces)
        expected = np.pi * 0.7 + (2.0 * np.pi / 3.0) * 0.22 * axes
        np.testing.assert_allclose(evaluate_sh9(sh_lin, axes), expected, atol=1e-3)

    def test_bake_static_probe_emissive_capture_and_cache_determinism(self):
        # +X に暖かい発光パネル、-X に青い低輝度パネルを配置
        bright_panel = _emissive_quad([2.0, 0.0, 0.0], [-1.0, 0.0, 0.0], 2.5, [4.0, 2.0, 0.5])
        cool_panel = _emissive_quad([-2.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.5, [0.1, 0.2, 0.6])
        batches = [bright_panel, cool_panel]

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "bakes"
            probe1 = bake_static_probe(
                batches,
                None,
                probe_pos=(0.0, 0.0, 0.0),
                box_min=(-3.0, -3.0, -3.0),
                box_max=(3.0, 3.0, 3.0),
                face_size=32,
                resolution=16,
                samples=16,
                cache_dir=cache_dir,
            )
            self.assertFalse(probe1["cache_hit"])
            self.assertEqual(probe1["sh"].shape, (9, 3))
            self.assertEqual(probe1["width"], 16)
            self.assertEqual(probe1["levels"], 4)
            self.assertEqual(len(probe1["mips"]), 4)
            self.assertEqual(len(probe1["hash"]), 64)

            # +X 法線は暖かい発光パネルを向き、-X 法線より赤チャンネルが明確に明るい
            irr_px = evaluate_sh9(probe1["sh"], np.array([1.0, 0.0, 0.0]))
            irr_nx = evaluate_sh9(probe1["sh"], np.array([-1.0, 0.0, 0.0]))
            self.assertGreater(float(irr_px[0]), float(irr_nx[0]) * 3.0)

            # キャッシュヒットとビット完全一致を検証
            probe2 = bake_static_probe(
                batches,
                None,
                probe_pos=(0.0, 0.0, 0.0),
                box_min=(-3.0, -3.0, -3.0),
                box_max=(3.0, 3.0, 3.0),
                face_size=32,
                resolution=16,
                samples=16,
                cache_dir=cache_dir,
            )
            self.assertTrue(probe2["cache_hit"])
            self.assertEqual(probe1["hash"], probe2["hash"])
            np.testing.assert_array_equal(probe1["sh"], probe2["sh"])
            for m1, m2 in zip(probe1["mips"], probe2["mips"]):
                np.testing.assert_array_equal(m1, m2)

            # プローブ位置が変わればキャッシュミスし別ハッシュになる
            probe3 = bake_static_probe(
                batches,
                None,
                probe_pos=(0.5, 0.0, 0.0),
                box_min=(-3.0, -3.0, -3.0),
                box_max=(3.0, 3.0, 3.0),
                face_size=32,
                resolution=16,
                samples=16,
                cache_dir=cache_dir,
            )
            self.assertFalse(probe3["cache_hit"])
            self.assertNotEqual(probe1["hash"], probe3["hash"])

            # pbr::Map (IblMap) としてそのまま draw_scene に接続できることを検証
            ibl_map = probe_to_ibl_map(probe1)
            quad_mat = material(
                None,
                {
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "metallicFactor": 0.2,
                        "roughnessFactor": 0.4,
                    }
                },
                allow_blend=True,
                physical=True,
            )
            quad = Batch(
                pos=np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float64),
                normal=np.tile([0.0, 0.0, 1.0], (4, 1)),
                uv=np.zeros((4, 2), dtype=np.float32),
                color=np.ones((4, 4), dtype=np.float32),
                ids=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32),
                mat=quad_mat,
                mirror=False,
                owner="test_quad",
            )
            mvp = camera_matrix([0.0, 0.0, 3.0], [0.0, 0.0, 0.0], 45.0, 1.0, 0.1, 10.0)
            rgb, _ = draw_scene(
                [quad],
                mvp,
                32,
                32,
                1,
                [0.0, 0.0, 0.0],
                {"direction": [0, 1, 0], "color": [1, 1, 1], "ambient": 0, "diffuse": 0, "shadowMap": 0},
                environment=ibl_map,
            )
            self.assertGreater(int(rgb[16, 16].max()), 20)

            # scene_key 指定キャッシュのヒット/ミス検証
            pk1 = bake_static_probe(
                batches,
                [{"id": "p1", "type": "point", "position": [0, 1, 0], "color": [1, 1, 1], "intensity": 1.0}],
                probe_pos=(0.0, 0.0, 0.0),
                box_min=(-3.0, -3.0, -3.0),
                box_max=(3.0, 3.0, 3.0),
                face_size=16,
                resolution=16,
                samples=8,
                cache_dir=cache_dir,
                scene_key="stage-v1",
            )
            pk2 = bake_static_probe(
                batches,
                None,
                probe_pos=(0.0, 0.0, 0.0),
                box_min=(-3.0, -3.0, -3.0),
                box_max=(3.0, 3.0, 3.0),
                face_size=16,
                resolution=16,
                samples=8,
                cache_dir=cache_dir,
                scene_key="stage-v1",
            )
            self.assertFalse(pk1["cache_hit"])
            self.assertTrue(pk2["cache_hit"])
            self.assertEqual(pk1["hash"], pk2["hash"])
            np.testing.assert_array_equal(pk1["sh"], pk2["sh"])

            # キャッシュ破損検知
            cache_file = cache_dir / f"{probe1['hash']}.giprobe"
            raw = cache_file.read_bytes()
            cache_file.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))
            with self.assertRaisesRegex(ValueError, "チェックサム"):
                bake_static_probe(
                    batches,
                    None,
                    probe_pos=(0.0, 0.0, 0.0),
                    box_min=(-3.0, -3.0, -3.0),
                    box_max=(3.0, 3.0, 3.0),
                    face_size=32,
                    resolution=16,
                    samples=16,
                    cache_dir=cache_dir,
                )

    def test_parallax_box_projection(self):
        box_min = np.array([-4.0, 0.0, -4.0])
        box_max = np.array([4.0, 4.0, 4.0])
        probe_pos = np.array([0.0, 2.0, 0.0])

        # プローブ中心からは元の反射方向と一致
        d = np.array([1.0, 0.2, -0.3])
        d /= np.linalg.norm(d)
        np.testing.assert_allclose(
            parallax_correct_direction(probe_pos, d, probe_pos, box_min, box_max),
            d,
            atol=1e-12,
        )

        # オフセンター点 (2, 2, 0) から +Z 方向へ反射すると (2, 2, 4) の壁に当たる -> probe からは (2, 0, 4) 正規化方向
        corr = parallax_correct_direction([2.0, 2.0, 0.0], [0.0, 0.0, 1.0], probe_pos, box_min, box_max)
        expected = np.array([2.0, 0.0, 4.0]) / np.linalg.norm([2.0, 0.0, 4.0])
        np.testing.assert_allclose(corr, expected, atol=1e-12)

    def test_toksvig_roughness_lift(self):
        # 1. 平坦法線マップ (128, 128, 255) -> リフトゼロでベース粗さ厳密維持
        flat = np.zeros((32, 32, 4), dtype=np.uint8)
        flat[..., 0] = 128
        flat[..., 1] = 128
        flat[..., 2] = 255
        flat[..., 3] = 255
        r_flat = compute_toksvig_roughness(flat, 0.22)
        self.assertEqual(r_flat.shape, (32, 32))
        self.assertEqual(r_flat.dtype, np.float32)
        np.testing.assert_allclose(r_flat, 0.22, atol=1e-6)

        # 2. 高周波に傾いた市松法線マップ -> 粗さが確実に上昇し [base, 1.0] に収まる
        noisy = flat.copy()
        yy, xx = np.mgrid[:32, :32]
        checker = ((xx + yy) & 1) == 0
        noisy[checker, 0] = 230
        noisy[checker, 2] = 180
        noisy[~checker, 0] = 26
        noisy[~checker, 2] = 180
        r_noisy_1 = compute_toksvig_roughness(noisy, 0.22)
        r_noisy_2 = compute_toksvig_roughness(noisy, 0.22)
        np.testing.assert_array_equal(r_noisy_1, r_noisy_2)
        self.assertGreater(float(r_noisy_1.min()), 0.30)
        self.assertLessEqual(float(r_noisy_1.max()), 1.0)

        # 3. 2D 粗さ配列入力にも対応
        base_map = np.linspace(0.1, 0.6, 32 * 32, dtype=np.float32).reshape(32, 32)
        r_map = compute_toksvig_roughness(noisy, base_map)
        self.assertTrue(np.all(r_map >= base_map - 1e-6))
        self.assertTrue(np.all(r_map <= 1.0))


if __name__ == "__main__":
    unittest.main()
