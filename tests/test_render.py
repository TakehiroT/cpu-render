"""画素の所有権を、画面の辺関数とは独立な3Dのレイ交差とも照合する。"""

import unittest

import numpy as np

from render import Material, Raster, Texture


def unlit(texture=None):
    m = Material()
    m.base_factor[:] = (1, 1, 1, 1)
    m.double_sided = 1
    m.mode = 1
    if texture is not None:
        h, w = texture.shape[:2]
        m.base = Texture(texture.ctypes.data, w, h, 33071, 33071)
    return m


def draw(r, clip, ids, base_id=0, mat=None, uv=None):
    n = len(clip)
    r.draw(
        clip,
        np.tile([0, 0, 1], (n, 1)),
        np.zeros((n, 2)) if uv is None else uv,
        np.ones((n, 4)),
        ids,
        unlit() if mat is None else mat,
        base_id,
    )


def project(points, near=0.5, far=6):
    # 視線-Z、垂直画角90度、正方形ビューポート。
    x, y, z = points.T
    return np.stack(
        [x, y, -(far + near) * z / (far - near) - 2 * far * near / (far - near), -z],
        axis=1,
    )


def rays(size):
    y, x = np.mgrid[:size, :size]
    return np.stack(
        [2 * (x + 0.5) / size - 1, 1 - 2 * (y + 0.5) / size, -np.ones_like(x)], axis=-1
    )


def intersect(directions, tri):
    # 視点から平面へレイを飛ばし、3D上で辺ベクトルを基底に重心座標を計算する。
    a, b, c = tri
    e1, e2 = b - a, c - a
    normal = np.cross(e1, e2)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (a @ normal) / (directions @ normal)
        p = directions * t[..., None] - a
        u, v = np.moveaxis(p @ np.linalg.pinv(np.stack([e1, e2])), -1, 0)
    return t, np.stack([1 - u - v, u, v], axis=-1)


class RasterTest(unittest.TestCase):
    def test_shared_edge_exactly_once(self):
        clip = np.array([[-1, -1, 0, 1], [1, -1, 0, 1], [1, 1, 0, 1], [-1, 1, 0, 1]])
        layers = []
        for tri in ([[0, 1, 2]], [[0, 2, 3]]):
            r = Raster(32, 32)
            draw(r, clip, tri)
            layers.append((r.ids >= 0).astype(int))
        np.testing.assert_array_equal(layers[0] + layers[1], np.ones((32, 32)))

    def test_crossing_depth_and_clipping_against_world_rays(self):
        # 一つ目は視点の後方まで伸び、二つ目と手前/奥が入れ替わる。三つ目は遠平面をまたぐ。
        geometry = np.array(
            [
                [[-1.55, -0.78, -1.6], [1.4, -1.1, -3.2], [0.35, 0.92, 0.45]],
                [[-2.5, -1.7, -3.4], [1.08, -0.65, -1.3], [0.23, 1.2, -2.2]],
                [[-3.5, -2.6, -4.0], [-0.3, 4.5, -8.0], [1.0, 2.8, -4.8]],
            ]
        )
        size = 72
        expected = np.full((size, size), -1)
        nearest = np.full((size, size), np.inf)
        reliable = np.ones((size, size), bool)
        for i, tri in enumerate(geometry):
            distance, weights = intersect(rays(size), tri)
            edge = weights.min(axis=-1)
            reliable &= (
                (np.abs(edge) > 2e-4)
                & (np.abs(distance - 0.5) > 2e-4)
                & (np.abs(distance - 6) > 2e-4)
            )
            hit = (
                (edge >= 0) & (distance >= 0.5) & (distance <= 6) & (distance < nearest)
            )
            nearest[hit] = distance[hit]
            expected[hit] = i
        for order in ([0, 1, 2], [2, 1, 0]):
            r = Raster(size, size)
            for i in order:
                draw(r, project(geometry[i]), [[0, 1, 2]], i)
            np.testing.assert_array_equal(r.ids[reliable], expected[reliable])
            hit = (expected >= 0) & reliable
            self.assertEqual(set(expected[hit]), {0, 1, 2})
            np.testing.assert_allclose(
                r.depth[hit], (6.5 - 6 / nearest[hit]) / 5.5, atol=1e-4
            )

    def test_perspective_uv_against_world_rays(self):
        # 奥が4倍遠い三角形。2×2テクスチャの赤/緑をUVの解析値と比較する。
        pos = np.array([[-0.75, -0.7, -1], [2.8, -2.4, -4], [0, 1.6, -2.0]])
        uv = np.array([[0.25, 0.25], [0.75, 0.25], [0.25, 0.75]])
        tex = np.array(
            [
                [[0, 0, 0, 255], [255, 0, 0, 255]],
                [[0, 255, 0, 255], [255, 255, 0, 255]],
            ],
            np.uint8,
        )
        r = Raster(80, 80)
        draw(r, project(pos), [[0, 1, 2]], mat=unlit(tex), uv=uv)
        _, weights = intersect(rays(80), pos)
        hits = weights.min(axis=-1) > 0.01
        self.assertGreater(hits.sum(), 1000)
        np.testing.assert_allclose(
            r.rgb[hits, :2], (weights[hits] @ uv) * 2 - 0.5, atol=1e-4
        )

    def test_shadow_depth_matches_color_pass(self):
        clip = np.array([[-1.4, -1, 0, 1], [1, -1, 0.3, 1], [0, 1, 0.1, 1]])
        uv = np.array([[0, 0], [1, 0], [0.5, 1]])
        tex = np.array([[[255, 255, 255, 0], [255, 255, 255, 255]]], np.uint8)
        mat = unlit(tex)
        colors = np.ones((3, 4))
        colors[1, 3] = 0.7
        coverage = {}
        for cutoff in (-1, 0, 0.4, -2):
            with self.subTest(cutoff=cutoff):
                mat.cutoff = cutoff
                full = Raster(32, 32)
                shadow = Raster(32, 32, depth_only=True)
                for target in (full, shadow):
                    target.draw(clip, np.ones((3, 3)), uv, colors, [[0, 1, 2]], mat)
                np.testing.assert_array_equal(shadow.depth, full.depth)
                coverage[cutoff] = np.isfinite(shadow.depth).sum()
        self.assertEqual(coverage[0], coverage[-1])
        self.assertGreater(coverage[0.4], 0)
        self.assertLess(coverage[0.4], coverage[-1])
        self.assertEqual(coverage[-2], 0)

    def test_mask_discards_depth_and_backface_culling(self):
        clip = np.array([[-1, -1, 0, 1], [1, -1, 0, 1], [0, 1, 0, 1]])
        r = Raster(12, 12)
        mat = unlit()
        mat.double_sided = 0
        draw(r, clip, [[0, 2, 1]], mat=mat)
        self.assertTrue((r.ids == -1).all())
        mat.cutoff = 0.5
        mat.base_factor[3] = 0.25
        draw(r, clip, [[0, 1, 2]], mat=mat)
        self.assertTrue(np.isinf(r.depth).all())
        mat.base_factor[3] = 1
        draw(r, clip, [[0, 1, 2]], mat=mat)
        self.assertGreater((r.ids == 0).sum(), 0)


if __name__ == "__main__":
    unittest.main()
