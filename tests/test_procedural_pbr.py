"""procedural_pbr.py のベベル建築7種・トライプラナーUV・PBR 5種・デカール・Tripo正規化の単体テスト。"""

import unittest
from collections import Counter

import numpy as np

from procedural_pbr import (
    VALID_DECAL_KINDS,
    VALID_PRESETS,
    VALID_PRIMITIVES,
    analytical_bevel_normals,
    apply_decal_spec,
    build_decal_quad,
    build_primitive,
    generate_pbr_preset,
    material_from_preset,
    normalize_glb_batches,
    render_contact_sheet,
)
from render import material
from scene_draw import camera_matrix, draw_scene


def _check_closed_manifold(pos: np.ndarray, ids: np.ndarray, quant: float = 1e-5):
    """量子化頂点座標上で全無向エッジがちょうど2枚の三角形に共有される2多様体かを検査する。"""
    qverts = [tuple(np.round(p / quant).astype(np.int64).tolist()) for p in pos]
    edge_counts: Counter[tuple[tuple[int, int, int], tuple[int, int, int]]] = Counter()
    for a, b, c in ids:
        va, vb, vc = qverts[a], qverts[b], qverts[c]
        for u, v in ((va, vb), (vb, vc), (vc, va)):
            if u == v:
                continue
            edge = (u, v) if u < v else (v, u)
            edge_counts[edge] += 1
    non_manifold = [e for e, cnt in edge_counts.items() if cnt != 2]
    return len(non_manifold), len(edge_counts)


class ProceduralPbrTests(unittest.TestCase):
    def test_all_seven_primitives_normals_indices_manifold_and_curvature(self):
        closed_shapes = {"box", "cylinder", "sphere", "arch", "ring", "frame"}
        for kind in VALID_PRIMITIVES:
            for bevel in (0.0, 0.04):
                mesh = build_primitive(
                    kind,
                    scale=(2.0, 1.5, 1.0),
                    bevel=bevel,
                    bevel_segments=2,
                    inner_radius=0.65,
                    arch_ratio=0.5,
                    triplanar_scale=1.0,
                )
                self.assertGreater(len(mesh.pos), 0, f"{kind} bevel={bevel}")
                self.assertGreater(len(mesh.ids), 0, f"{kind} bevel={bevel}")
                self.assertTrue(np.isfinite(mesh.pos).all())
                self.assertTrue(np.isfinite(mesh.normal).all())
                self.assertTrue(np.isfinite(mesh.uv).all())
                self.assertTrue(np.isfinite(mesh.color).all())
                self.assertTrue(np.isfinite(mesh.tangent).all())
                self.assertLess(int(mesh.ids.max()), len(mesh.pos))

                # 法線はすべて単位長
                n_lens = np.linalg.norm(mesh.normal, axis=-1)
                np.testing.assert_allclose(n_lens, 1.0, atol=1e-6)

                # 三角形面積 > 0 かつ幾何法線と頂点法線平均が同方向（外向き巻き順）
                tri_p = mesh.pos[mesh.ids]
                face_n = np.cross(tri_p[:, 1] - tri_p[:, 0], tri_p[:, 2] - tri_p[:, 0])
                areas = 0.5 * np.linalg.norm(face_n, axis=-1)
                self.assertGreater(float(areas.min()), 1e-10, f"{kind} bevel={bevel} degenerate tri")
                avg_n = mesh.normal[mesh.ids].mean(axis=1)
                dots = np.einsum("ij,ij->i", face_n, avg_n)
                self.assertTrue(np.all(dots > 0.0), f"{kind} bevel={bevel} inverted winding")

                # 頂点曲率/入隅マスクは [0, 1] 範囲
                self.assertGreaterEqual(float(mesh.color.min()), 0.0)
                self.assertLessEqual(float(mesh.color.max()), 1.0)

                # 閉じた立体6種は完全水密2多様体
                if kind in closed_shapes:
                    bad_edges, total_edges = _check_closed_manifold(mesh.pos, mesh.ids)
                    self.assertEqual(
                        bad_edges,
                        0,
                        f"{kind} bevel={bevel} has {bad_edges}/{total_edges} non-manifold edges",
                    )

        # ベベル付き box は平らな面(wear=0)と角/辺(wear>0)の両方を持つ
        beveled_box = build_primitive("box", scale=(2.0, 2.0, 2.0), bevel=0.1, bevel_segments=2)
        self.assertGreater(float(beveled_box.color[:, 0].max()), 0.8)
        self.assertEqual(float(beveled_box.color[:, 0].min()), 0.0)

        # arch / frame / ring は内側に入隅汚れマスク (G > 0) を持つ
        for concave in ("arch", "frame", "ring"):
            m = build_primitive(concave, scale=(2.0, 2.0, 0.5), bevel=0.03)
            self.assertGreater(float(m.color[:, 1].max()), 0.5, concave)

    def test_world_scale_triplanar_uv_texel_density_consistency(self):
        # 4m壁と1m柱で triplanar_scale=1.0 なら UV スパンが実寸メートルと完全一致する
        wall = build_primitive("box", scale=(4.0, 2.0, 0.5), bevel=0.0, triplanar_scale=1.0)
        pillar = build_primitive("box", scale=(1.0, 2.0, 0.5), bevel=0.0, triplanar_scale=1.0)

        # +Z 面（法線 Z > 0.9）の U スパンは X 幅に一致、V スパンは Y 高さに一致
        wall_z = wall.normal[:, 2] > 0.9
        pillar_z = pillar.normal[:, 2] > 0.9
        wall_u_span = float(wall.uv[wall_z, 0].max() - wall.uv[wall_z, 0].min())
        pillar_u_span = float(pillar.uv[pillar_z, 0].max() - pillar.uv[pillar_z, 0].min())
        self.assertAlmostEqual(wall_u_span, 4.0, places=5)
        self.assertAlmostEqual(pillar_u_span, 1.0, places=5)

        # 同じ 1m あたり UV 密度 = 1.0 (引き伸ばしゼロ)
        self.assertAlmostEqual(wall_u_span / 4.0, pillar_u_span / 1.0, places=5)

    def test_analytical_bevel_normals_zero_extra_triangles(self):
        he = (1.0, 2.0, 0.5)
        pts = np.array(
            [
                [1.0, 0.0, 0.0],    # +X 面中央
                [1.0, 2.0, 0.0],    # +X,+Y 稜線
                [1.0, 2.0, 0.5],    # +X,+Y,+Z 隅
            ],
            dtype=np.float64,
        )
        flat_n = np.array([[1.0, 0.0, 0.0]] * 3, dtype=np.float64)
        out_n = analytical_bevel_normals(pts, flat_n, he, radius=0.1)
        np.testing.assert_allclose(np.linalg.norm(out_n, axis=-1), 1.0, atol=1e-12)
        np.testing.assert_allclose(out_n[0], [1.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(out_n[1], [1.0 / np.sqrt(2), 1.0 / np.sqrt(2), 0.0], atol=1e-12)
        np.testing.assert_allclose(out_n[2], [1.0 / np.sqrt(3)] * 3, atol=1e-12)

    def test_all_five_pbr_presets_determinism_bounds_and_rendering(self):
        for preset in VALID_PRESETS:
            p1 = generate_pbr_preset(preset, size=64, seed=42)
            p2 = generate_pbr_preset(preset, size=64, seed=42)
            p3 = generate_pbr_preset(preset, size=64, seed=99)

            for key in ("albedo", "metallic_roughness", "normal", "occlusion"):
                self.assertEqual(p1[key].shape, (64, 64, 4))
                self.assertEqual(p1[key].dtype, np.uint8)
                np.testing.assert_array_equal(p1[key], p2[key])

            # 法線マップの Z 成分は常に上向き (> 127)
            self.assertGreater(int(p1["normal"][..., 2].min()), 127)

            # 別シードでテクスチャが変わる（glass は微細フロスト法線が変化）
            if preset != "glass":
                self.assertFalse(np.array_equal(p1["albedo"], p3["albedo"]))

        # obsidian_marble: 暗いオブシディアン基底＋金脈の高輝度/金属ピクセルが存在
        marble = generate_pbr_preset("obsidian_marble", size=128, seed=7)
        self.assertLess(float(np.median(marble["albedo"][..., 0])), 45.0)
        self.assertGreater(int(marble["albedo"][..., 0].max()), 150)
        self.assertGreater(int(marble["metallic_roughness"][..., 2].max()), 120)

        # brushed_metal: 高メタリック
        metal = generate_pbr_preset("brushed_metal", size=64, seed=3)
        self.assertGreater(float(metal["metallic_roughness"][..., 2].mean()), 200.0)

        # glass: 物理透過パラメータを保持
        glass = generate_pbr_preset("glass", size=64, seed=0, roughness=0.12)
        for k in ("ior", "thickness", "roughness", "tint", "transmission"):
            self.assertIn(k, glass["material"])
        self.assertAlmostEqual(glass["material"]["ior"], 1.52, places=3)

        # material_from_preset + build_primitive を draw_scene で描画できることを検証
        mesh = build_primitive("box", scale=(1.2, 1.2, 1.2), bevel=0.08, bevel_segments=2)
        mat = material_from_preset(marble)
        batch = mesh.to_batch(mat=mat, owner="marble_box")
        mvp = camera_matrix([2.2, 1.6, 2.5], [0.0, 0.0, 0.0], 40.0, 1.0, 0.1, 20.0)
        rgb, vis = draw_scene(
            [batch],
            mvp,
            64,
            64,
            1,
            [0.02, 0.02, 0.03],
            {"direction": [0.4, 0.8, 0.5], "color": [1, 1, 1], "ambient": 0.25, "diffuse": 0.75, "shadowMap": 0},
        )
        self.assertEqual(rgb.shape, (64, 64, 3))
        self.assertIn("marble_box", vis)

    def test_projected_decals_offset_and_kinds(self):
        center = np.array([1.0, 0.0, -2.0])
        normal = np.array([0.0, 1.0, 0.0])
        for kind in VALID_DECAL_KINDS:
            mesh, tex = build_decal_quad(center, normal, size=(0.8, 0.6), offset=0.003, kind=kind, texture_size=64, seed=5)
            self.assertEqual(tex.shape, (64, 64, 4))
            self.assertEqual(tex.dtype, np.uint8)
            self.assertGreater(int(tex[..., 3].max()), 100)
            # 全頂点が Z ファイト防止のため法線方向へ厳密に offset だけ浮いている
            offsets = (mesh.pos - center) @ normal
            np.testing.assert_allclose(offsets, 0.003, atol=1e-12)

        with self.assertRaises(ValueError):
            build_decal_quad(center, normal, offset=0.0)

        built = apply_decal_spec(
            {"id": "stage_mark", "center": [0.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0], "size": [0.5, 0.5], "kind": "gaffer_x"}
        )
        self.assertEqual(built["batch"].owner, "stage_mark")

    def test_tripo_glb_normalizer_and_contact_sheet(self):
        # オフセンター・未スケーリング・粗さ0.0/アルベド1.0の疑似 Tripo プロップ
        mesh1 = build_primitive("box", scale=(2.0, 4.0, 2.0), bevel=0.05)
        mesh1.pos += np.array([10.0, 5.0, -7.0])
        mat1 = material(
            None,
            {
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 0.0, 0.5, 1.0],
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.0,
                }
            },
            allow_blend=True,
            physical=True,
        )
        b1 = mesh1.to_batch(mat=mat1, owner="tripo_prop")
        orig_pos = b1.pos.copy()

        norm = normalize_glb_batches(
            [b1],
            height_meters=1.15,
            ground_pivot=True,
            roughness_range=(0.18, 0.65),
            albedo_clamp=(0.05, 0.85),
        )
        # 入力は破壊されない
        np.testing.assert_array_equal(b1.pos, orig_pos)

        p = norm[0].pos
        self.assertAlmostEqual(float(p[:, 1].min()), 0.0, places=6)
        self.assertAlmostEqual(float(p[:, 1].max()), 1.15, places=6)
        self.assertAlmostEqual(0.5 * float(p[:, 0].min() + p[:, 0].max()), 0.0, places=6)
        self.assertAlmostEqual(0.5 * float(p[:, 2].min() + p[:, 2].max()), 0.0, places=6)

        # 粗さとアルベドが指定範囲へ正規化されている
        self.assertAlmostEqual(float(norm[0].mat.roughness), 0.18, places=5)
        self.assertAlmostEqual(float(norm[0].mat.base_factor[0]), 0.85, places=5)
        self.assertAlmostEqual(float(norm[0].mat.base_factor[1]), 0.05, places=5)

        # テクスチャ付きバッチでも roughness_range / albedo_clamp が画素単位で適用される
        marble = generate_pbr_preset("obsidian_marble", size=32, seed=1)
        b_tex = build_primitive("box", scale=(1.0, 2.0, 1.0)).to_batch(
            mat=material_from_preset(marble), owner="textured_tripo"
        )
        norm_tex = normalize_glb_batches(
            [b_tex],
            height_meters=1.0,
            ground_pivot=True,
            roughness_range=(0.25, 0.55),
            albedo_clamp=(0.10, 0.80),
        )
        mr_out = norm_tex[0].mat.images[-2]
        base_out = norm_tex[0].mat.images[-1]
        self.assertGreaterEqual(int(mr_out[..., 1].min()), int(round(0.25 * 255)) - 1)
        self.assertLessEqual(int(mr_out[..., 1].max()), int(round(0.55 * 255)) + 1)
        self.assertGreaterEqual(int(base_out[..., :3].min()), int(round(0.10 * 255)) - 1)
        self.assertLessEqual(int(base_out[..., :3].max()), int(round(0.80 * 255)) + 1)

        # コンタクトシート検査ヘルパーが決定論的に描画できる
        sheet1 = render_contact_sheet(norm, tile_size=48)
        sheet2 = render_contact_sheet(norm, tile_size=48)
        self.assertEqual(sheet1.shape, (96, 96, 3))
        self.assertEqual(sheet1.dtype, np.uint8)
        np.testing.assert_array_equal(sheet1, sheet2)
        self.assertGreater(int(sheet1.max()), 30)


if __name__ == "__main__":
    unittest.main()
