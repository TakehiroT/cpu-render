"""平面鏡像反射の位置・クリップ・範囲・線形HDR・ぼけと、入力からキャッシュまでの接続を検査する。"""

import copy
import json
import re
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from test_scene import fixture

import cli
from frame_cache import FrameKeys
from reflection import frame as reflector_frame
from reflection import mirror_matrix
from scene import Scene, SceneError
from scene_draw import camera_matrix, draw_scene, place, shape

ROOT = Path(__file__).resolve().parents[1]
BLACK = [0.0, 0.0, 0.0]
# 環境光だけにして、面の色を向きに依存させない。
FLAT = {
    "direction": [0, 1, 0],
    "color": [1, 1, 1],
    "ambient": 1,
    "diffuse": 0,
    "shadowMap": 0,
}


def linear(srgb):
    v = np.asarray(srgb, dtype=float) / 255
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def node(kind, color, emission, translation, scale, owner="n"):
    world = np.eye(4)
    world[:3, :3] = np.diag(scale)
    world[:3, 3] = translation
    return place(shape(kind, color, emission, 1), world, owner)


def surface(spec, color=BLACK):
    """反射面と同じ位置・向き・大きさの板。"""
    normal, tangent, bitangent = reflector_frame(spec)
    world = np.eye(4)
    world[:3, 0] = tangent * spec["size"][0]
    world[:3, 1] = normal
    world[:3, 2] = -bitangent * spec["size"][1]
    world[:3, 3] = spec["position"]
    return place(shape("plane", color, BLACK, 1), world, "floor")


def project(mvp, point, w, h):
    clip = mvp @ np.append(point, 1.0)
    return np.array(
        [(clip[0] / clip[3] + 1) * w / 2 - 0.5, (1 - clip[1] / clip[3]) * h / 2 - 0.5]
    )


def blobs(mask):
    """連結成分ごとの画素座標(x, y)を返す。"""
    todo = mask.copy()
    result = []
    for y, x in zip(*np.nonzero(mask)):
        if not todo[y, x]:
            continue
        stack, pixels = [(y, x)], []
        todo[y, x] = False
        while stack:
            cy, cx = stack.pop()
            pixels.append((cx, cy))
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if (
                    0 <= ny < mask.shape[0]
                    and 0 <= nx < mask.shape[1]
                    and todo[ny, nx]
                ):
                    todo[ny, nx] = False
                    stack.append((ny, nx))
        result.append(np.array(pixels, dtype=float))
    return result


MIRROR = {
    "position": [0, 0, 0],
    "normal": [0, 1, 0],
    "size": [30, 30],
    "reflectivity": 1,
    "roughness": 0,
}


class MirrorImageTests(unittest.TestCase):
    def render(self, batches, mvp, reflectors, w=320, h=240, samples=1, light=FLAT):
        spec = dict(light)
        if reflectors is not None:
            spec["reflectors"] = reflectors
        rgb, _ = draw_scene(batches, mvp, w, h, samples, BLACK, spec)
        return rgb

    def test_perfect_mirror_image_position_matches_analytic_reflection(self):
        # 完全鏡面では、点Qの像は「Qを平面で鏡映した点」を主カメラで投影した位置に見える。
        w, h = 320, 240
        cases = [
            (MIRROR, [0.0, 1.6, 5.0], [0.0, 0.3, 0.0], [0.4, 0.9, -0.3]),
            (MIRROR, [2.5, 0.7, 4.0], [0.0, 0.2, 0.0], [-0.6, 0.5, 0.4]),
            (MIRROR, [-1.0, 3.5, 2.5], [0.2, 0.0, 0.0], [0.5, 1.2, -0.8]),
            # 傾いた面。法線も位置も座標軸に沿わない。
            (
                MIRROR | {"position": [0.2, -0.3, 0.1], "normal": [0.25, 1.0, -0.15]},
                [0.3, 1.8, 4.5],
                [0.0, 0.2, 0.0],
                [-0.3, 0.8, 0.2],
            ),
            # 壁の鏡。
            (
                MIRROR | {"position": [0, 1, -2], "normal": [0.2, 0.1, 1.0]},
                [1.2, 1.3, 3.0],
                [0.0, 1.0, -2.0],
                [-0.5, 1.1, -0.9],
            ),
        ]
        for samples in (1, 2):
            for i, (spec, eye, target, center) in enumerate(cases):
                with self.subTest(case=i, samples=samples):
                    mvp = camera_matrix(
                        np.array(eye), np.array(target), 40, w / h, 0.05, 60
                    )
                    batches = [
                        surface(spec),
                        node("sphere", [1, 0, 0], BLACK, center, [0.16] * 3),
                    ]
                    image = self.render(batches, mvp, [spec], w, h, samples)
                    found = blobs(linear(image[:, :, 0]) > 0.5)
                    self.assertEqual(len(found), 2)
                    normal, _, _ = reflector_frame(spec)
                    mirrored = (
                        mirror_matrix(spec["position"], normal) @ np.append(center, 1.0)
                    )[:3]
                    direct = project(mvp, np.array(center), w, h)
                    expected = project(mvp, mirrored, w, h)
                    self.assertGreater(np.linalg.norm(direct - expected), 2 * 0.08 * (h / 2 / np.tan(np.deg2rad(20))) / np.linalg.norm(mirrored - eye))
                    found.sort(key=lambda p: np.linalg.norm(p.mean(axis=0) - direct))
                    # 鏡像は半解像度から双線形で戻すため、1画素までのずれを許す。
                    np.testing.assert_allclose(found[0].mean(axis=0), direct, atol=0.6)
                    np.testing.assert_allclose(
                        found[1].mean(axis=0), expected, atol=1.0
                    )
                    # 像の大きさも実像と同じ距離の球として合う。
                    path = (mvp @ np.append(mirrored, 1))[3]
                    focal = h / 2 / np.tan(np.deg2rad(20))
                    radius = np.sqrt(len(found[1]) / np.pi)
                    self.assertAlmostEqual(radius, 0.08 * focal / path, delta=1.2)

    def test_mirror_matches_scene_built_from_mirrored_geometry(self):
        # 床を外し、鏡映した形状を実際に置いた場面と床の領域で比べる。
        w, h = 320, 240
        eye, target = np.array([0.8, 1.5, 4.5]), np.array([0.0, 0.3, 0.0])
        mvp = camera_matrix(eye, target, 42, w / h, 0.05, 60)
        placements = [
            ("box", [0.9, 0.1, 0.1], [-0.9, 0.5, 0.2], [0.5, 1.0, 0.5]),
            ("sphere", [0.1, 0.8, 0.2], [0.6, 0.9, -0.6], [0.7, 0.7, 0.7]),
            ("cylinder", [0.1, 0.2, 0.9], [1.4, 0.35, 0.9], [0.3, 0.7, 0.3]),
        ]
        objects = [node(k, c, BLACK, t, s) for k, c, t, s in placements]
        reflect = mirror_matrix(MIRROR["position"], np.array([0.0, 1.0, 0.0]))
        virtual = []
        for kind, color, translation, scale in placements:
            world = np.eye(4)
            world[:3, :3] = np.diag(scale)
            world[:3, 3] = translation
            virtual.append(place(shape(kind, color, BLACK, 1), reflect @ world, "v"))
        mirror = self.render([surface(MIRROR), *objects], mvp, [MIRROR], w, h)
        reference = self.render([*objects, *virtual], mvp, None, w, h)
        floor = self.render([surface(MIRROR, [1, 1, 1])], mvp, None, w, h)[:, :, 0] > 0
        direct = self.render(objects, mvp, None, w, h).any(axis=2)
        region = floor & ~direct
        self.assertGreater(region.sum(), 20000)
        self.assertGreater(reference[region].any(axis=1).sum(), 3000)
        diff = np.abs(mirror.astype(int) - reference.astype(int)).max(axis=2)[region]
        # 差は半解像度になる輪郭だけに残る。
        self.assertLess((diff > 24).mean(), 0.025)
        # 色階調は平坦な領域の内側で比較する。半解像度の境界は上の面積テストで検査する。
        interior = region.copy()
        for dy, dx in ((0, 2), (0, -2), (2, 0), (-2, 0)):
            interior &= (reference == np.roll(reference, (dy, dx), axis=(0, 1))).all(axis=2)
        self.assertLess(np.abs(mirror.astype(int) - reference.astype(int))[interior].mean(), 1.5)

    def test_geometry_behind_the_plane_is_clipped(self):
        w, h = 320, 240
        mvp = camera_matrix(
            np.array([0.0, 1.6, 5.0]), np.array([0.0, 0.3, 0.0]), 40, w / h, 0.05, 60
        )
        floor = surface(MIRROR)
        above = node("box", [1, 0, 0], [1, 0, 0], [0.5, 0.5, 0], [0.4, 1.0, 0.4])
        hidden = node("sphere", [0, 1, 0], [0, 1, 0], [-0.7, -0.6, 0.3], [0.5] * 3)
        expected = self.render([floor, above], mvp, [MIRROR], w, h)
        np.testing.assert_array_equal(
            self.render([floor, above, hidden], mvp, [MIRROR], w, h), expected
        )
        self.assertGreater(len(blobs(expected[:, :, 0] > 128)[0]), 500)
        # 面をまたぐ形状は表側だけが映る。床下へ伸ばしても像は変わらない。
        through = node("box", [1, 0, 0], [1, 0, 0], [0.5, 0.0, 0], [0.4, 2.0, 0.4])
        crossing = self.render([floor, through], mvp, [MIRROR], w, h)
        self.assertLess((crossing != expected).any(axis=2).sum(), 12)

    def test_reflection_is_limited_to_the_range(self):
        w, h = 320, 240
        mvp = camera_matrix(
            np.array([0.0, 2.5, 5.0]), np.array([0.0, 0.0, 0.0]), 40, w / h, 0.05, 60
        )
        floor = surface(MIRROR, [0.2, 0.2, 0.2])
        wall = node("box", [1, 1, 1], [1, 1, 1], [0, 3, -6], [40, 6, 0.2])
        small = MIRROR | {"size": [2.0, 1.0], "tangent": [1, 0, 0]}
        plain = self.render([floor, wall], mvp, None, w, h)
        ranged = self.render([floor, wall], mvp, [small], w, h)
        changed = (plain != ranged).any(axis=2)
        self.assertGreater(changed.sum(), 500)
        ys, xs = np.nonzero(changed)
        corners = [
            project(mvp, np.array([sx, 0.0, sz]), w, h)
            for sx in (-1, 1)
            for sz in (-0.5, 0.5)
        ]
        low, high = np.min(corners, axis=0), np.max(corners, axis=0)
        self.assertGreaterEqual(xs.min(), low[0] - 1)
        self.assertLessEqual(xs.max(), high[0] + 1)
        self.assertGreaterEqual(ys.min(), low[1] - 1)
        self.assertLessEqual(ys.max(), high[1] + 1)
        self.assertAlmostEqual(ys.min(), low[1], delta=1.5)
        self.assertAlmostEqual(ys.max(), high[1], delta=1.5)
        # 裏側から見た面と、面に乗っていない板には映さない。
        below = camera_matrix(
            np.array([0.0, -2.5, 5.0]), np.array([0.0, 0.0, 0.0]), 40, w / h, 0.05, 60
        )
        np.testing.assert_array_equal(
            self.render([floor, wall], below, [MIRROR], w, h),
            self.render([floor, wall], below, None, w, h),
        )
        raised = MIRROR | {"position": [0, 0.05, 0]}
        np.testing.assert_array_equal(
            self.render([floor, wall], mvp, [raised], w, h), plain
        )

    def test_fresnel_weight_uses_unclamped_linear_radiance(self):
        # 発光8の板は表示上は白飛びするが、鏡像は線形のまま持つ。反射率を掛けた値で確かめる。
        w, h = 160, 120
        floor = surface(MIRROR)
        for eye, emission in (
            ([0.0, 4.0, 1.5], 8.0),
            ([0.0, 4.0, 1.5], 4.0),
            ([0.0, 0.5, 6.0], 1.1),
        ):
            with self.subTest(eye=eye, emission=emission):
                eye = np.array(eye)
                mvp = camera_matrix(eye, np.zeros(3), 30, w / h, 0.05, 80)
                sky = node(
                    "box", [0, 0, 0], [emission] * 3, [0, 4, 0], [200, 0.2, 200]
                )
                spec = MIRROR | {"reflectivity": 0.05}
                image = self.render([floor, sky], mvp, [spec], w, h)
                cosine = eye[1] / np.linalg.norm(eye)
                fresnel = 0.05 + 0.95 * (1 - cosine) ** 5
                self.assertLess(fresnel * emission, 0.9)
                np.testing.assert_allclose(
                    linear(image[h // 2, w // 2]), fresnel * emission, rtol=0.03
                )

    def test_wetness_scales_reflection_and_puddles_restore_it(self):
        w, h = 160, 120
        mvp = camera_matrix(
            np.array([0.0, 4.0, 1.5]), np.zeros(3), 30, w / h, 0.05, 80
        )
        floor = surface(MIRROR)
        sky = node("box", [0, 0, 0], [1, 1, 1], [0, 4, 0], [200, 0.2, 200])
        spec = MIRROR | {"reflectivity": 0.5}

        def mean(**changes):
            image = self.render([floor, sky], mvp, [spec | changes], w, h)
            return linear(image[:, :, 0])

        full = mean().mean()
        self.assertAlmostEqual(mean(wetness=0.5).mean() / full, 0.5, delta=0.02)
        for samples in (1, 4):
            np.testing.assert_array_equal(
                self.render([floor, sky], mvp, [spec | {"wetness": 0}], w, h, samples),
                self.render([floor, sky], mvp, None, w, h, samples),
            )
        # 水たまりの中だけ濡れ度が1へ戻る。覆う割合に応じて面積が増える。
        dry = spec | {"wetness": 0}
        some = mean(**dry, puddles={"coverage": 0.3, "scale": 0.4})
        more = mean(**dry, puddles={"coverage": 0.6, "scale": 0.4})
        self.assertGreater(some.max(), 0.9 * full)
        self.assertLess(some.min(), 0.02)
        self.assertGreater((more > 0.5 * full).mean(), (some > 0.5 * full).mean() + 0.1)
        other = mean(**dry, puddles={"coverage": 0.3, "scale": 0.4, "seed": 5})
        self.assertGreater(np.abs(other - some).mean(), 0.02)

    def test_roughness_blurs_with_reflection_distance(self):
        # 接地した球の像は締まり、離れた球の像は広がる。総量は保たれる。
        w, h = 480, 360
        eye = np.array([0.0, 2.0, 6.0])
        mvp = camera_matrix(eye, np.array([0.0, 0.0, 0.5]), 40, w / h, 0.05, 80)
        floor = surface(MIRROR)

        def reflected(height, roughness):
            ball = node("sphere", [1, 0, 0], BLACK, [0, height, 0], [0.3] * 3)
            spec = MIRROR | {"roughness": roughness}
            image = linear(self.render([floor, ball], mvp, [spec], w, h)[:, :, 0])
            only = linear(self.render([ball], mvp, None, w, h)[:, :, 0])
            image[only > 0] = 0
            return image

        for height in (0.16, 1.6):
            sharp, soft = reflected(height, 0), reflected(height, 0.35)
            with self.subTest(height=height):
                self.assertAlmostEqual(soft.sum() / sharp.sum(), 1, delta=0.12)
            if height < 1:
                near = (soft > 0.02).sum() / (sharp > 0.02).sum()
                self.assertLess(soft.max(), 1.01)
            else:
                far = (soft > 0.02).sum() / (sharp > 0.02).sum()
                peak = soft.max()
        self.assertLess(near, 2.0)
        self.assertGreater(far, 2.5 * near)
        self.assertLess(peak, 0.6)

    def test_blur_does_not_bleed_far_radius_onto_near_objects(self):
        # 遠い背景の広いぼけ半径で手前の小さな発光体を拾うと、像の外へ大きくにじむ。
        w, h = 480, 360
        eye = np.array([0.0, 2.0, 6.0])
        mvp = camera_matrix(eye, np.array([0.0, 0.0, 0.5]), 40, w / h, 0.05, 80)
        ball = node("sphere", [0.9, 0, 0], BLACK, [0, 0.2, 0], [0.3] * 3)
        spec = MIRROR | {"roughness": 0.5}
        image = linear(self.render([surface(MIRROR), ball], mvp, [spec], w, h))
        center = project(mvp, np.array([0.0, -0.2, 0.0]), w, h)
        ys, xs = np.mgrid[:h, :w]
        distance = np.hypot(xs - center[0], ys - center[1])
        radius = 0.15 * (h / 2 / np.tan(np.deg2rad(20))) / np.linalg.norm(
            eye - [0, -0.2, 0]
        )
        self.assertGreater(image[:, :, 0][distance < radius / 2].mean(), 0.5)
        self.assertLess(image[:, :, 0][distance > 4 * radius].max(), 0.02)

    def test_ripple_distorts_and_moves_with_time(self):
        w, h = 240, 180
        mvp = camera_matrix(
            np.array([0.0, 1.5, 5.0]), np.array([0.0, 0.3, 0.0]), 40, w / h, 0.05, 60
        )
        batches = [
            surface(MIRROR),
            node("box", [1, 1, 1], [1, 1, 1], [0, 1.5, -1], [0.1, 3, 0.1]),
        ]

        def draw(time=None, **ripple):
            light = dict(FLAT, reflectors=[MIRROR | {"ripple": ripple}])
            if time is not None:
                light["reflectorTime"] = time
            return draw_scene(batches, mvp, w, h, 1, BLACK, light)[0]

        still = self.render(batches, mvp, [MIRROR], w, h)
        np.testing.assert_array_equal(draw(amplitude=0), still)
        waved = draw(amplitude=0.05, scale=0.3)
        self.assertGreater((waved != still).any(axis=2).sum(), 300)
        # 柱の像は消えずに揺れる。
        self.assertAlmostEqual(
            waved[:, :, 0].astype(float).sum() / still[:, :, 0].astype(float).sum(),
            1,
            delta=0.25,
        )
        np.testing.assert_array_equal(draw(1.0, amplitude=0.05, scale=0.3), waved)
        flowing = {"amplitude": 0.05, "scale": 0.3, "speed": 0.2}
        np.testing.assert_array_equal(draw(0.0, **flowing), waved)
        self.assertGreater((draw(1.0, **flowing) != waved).any(axis=2).sum(), 300)

    def test_shadows_and_translucent_surfaces_appear_in_the_mirror(self):
        w, h = 320, 240
        eye = np.array([1.8, 1.6, 5.0])
        mvp = camera_matrix(eye, np.array([0.0, 0.6, 0.0]), 40, w / h, 0.05, 60)
        light = {
            "direction": [0, 0.3, 1],
            "color": [1, 1, 1],
            "ambient": 0.2,
            "diffuse": 0.8,
            "shadowMap": 512,
        }
        floor = surface(MIRROR)
        wall = node("box", [1, 1, 1], BLACK, [0, 1.5, -2], [6, 3, 0.2])
        post = node("box", [1, 1, 1], BLACK, [0, 0.75, 0], [0.4, 1.5, 0.4])
        lit = self.render([floor, wall], mvp, [MIRROR], w, h, light=light)
        shaded = self.render([floor, wall, post], mvp, [MIRROR], w, h, light=light)
        # 柱が壁に落とす影は、床に映る壁にも出る。
        shadow = project(mvp, np.array([0.0, -0.5, -1.9]), w, h).round().astype(int)
        self.assertGreater(int(lit[shadow[1], shadow[0], 0]), 200)
        self.assertLess(int(shaded[shadow[1], shadow[0], 0]), 150)
        # 半透明の板越しの壁は、鏡像でも同じ色になる。
        world = np.eye(4)
        world[:3, :3] = np.diag([1.5, 1.5, 0.05])
        world[:3, 3] = [-1.5, 0.75, -1]
        glass = place(shape("box", [1, 0, 0], BLACK, 0.5), world, "glass")
        image = self.render([floor, wall, glass], mvp, [MIRROR], w, h)
        up = project(mvp, np.array([-1.5, 0.75, -1.0]), w, h).round().astype(int)
        down = project(mvp, np.array([-1.5, -0.75, -1.0]), w, h).round().astype(int)
        self.assertGreater(int(image[up[1], up[0], 0]), int(image[up[1], up[0], 1]) + 40)
        np.testing.assert_allclose(
            image[down[1], down[0]].astype(int), image[up[1], up[0]].astype(int), atol=3
        )

    def test_fog_below_the_plane_does_not_leak_into_the_mirror(self):
        # 鏡像の視点は面の裏にある。そこから面までの仮想区間にある霧は像へ入れない。
        w, h = 160, 120
        eye = np.array([0.0, 2.0, 5.0])
        mvp = camera_matrix(eye, np.array([0.0, 0.0, 0.0]), 40, w / h, 0.05, 60)
        batches = [
            surface(MIRROR),
            node("box", [1, 1, 1], BLACK, [0, 2, -2], [6, 4, 0.2]),
        ]
        under = {
            "bounds": [[-20, -6, -20], [20, -0.5, 20]],
            "color": [0, 1, 0],
            "density": 0.8,
        }
        clear = self.render(batches, mvp, [MIRROR], w, h)
        fogged = self.render(batches, mvp, [MIRROR], w, h, light=FLAT | {"volume": under})
        # 鏡の外で床より低い位置を直接見る背景画素は、下側の霧が見える。
        covered = self.render([surface(MIRROR, [1, 1, 1])], mvp, None, w, h)[:, :, 0] > 0
        np.testing.assert_allclose(fogged[covered].astype(int), clear[covered].astype(int), atol=2)
        # 面より上の霧は、像までの往復ぶん効く。
        over = under | {"bounds": [[-20, 0, -20], [20, 6, 20]], "density": 0.2}
        hazy = self.render(batches, mvp, [MIRROR], w, h, light=FLAT | {"volume": over})
        direct = project(mvp, np.array([0.0, 1.0, -1.9]), w, h).round().astype(int)
        image = project(mvp, np.array([0.0, -1.0, -1.9]), w, h).round().astype(int)
        seen = linear(hazy[direct[1], direct[0]])
        mirrored = linear(hazy[image[1], image[0]])
        for point, value in (([0.0, 1.0, -1.9], seen), ([0.0, -1.0, -1.9], mirrored)):
            # 実像も鏡像も、視点から（鏡映した）点までの直線距離のうち面より上の部分だけ霧を通る。
            path = np.linalg.norm(eye - point)
            trans = np.exp(-0.2 * path)
            np.testing.assert_allclose(
                value, trans * 1.0 + (1 - trans) * np.array([0, 1, 0]), atol=0.03
            )

    def test_two_reflectors_and_parallel_frames_are_deterministic(self):
        w, h = 320, 240
        mvp = camera_matrix(
            np.array([1.5, 1.6, 5.0]), np.array([0.0, 0.8, 0.0]), 45, w / h, 0.05, 60
        )
        wall_mirror = MIRROR | {
            "position": [0, 1.5, -2],
            "normal": [0, 0, 1],
            "size": [6, 3],
            "roughness": 0.2,
        }
        batches = [
            surface(MIRROR),
            surface(wall_mirror),
            node("sphere", [1, 0, 0], [1, 0, 0], [0.4, 0.8, 0], [0.5] * 3),
        ]
        specs = [MIRROR | {"roughness": 0.3, "reflectivity": 0.4}, wall_mirror]
        first = self.render(batches, mvp, specs, w, h, 2)
        # 床と壁のそれぞれに球の像が出る。鏡像の中の鏡は反射を持たない（入れ子にしない）。
        self.assertGreaterEqual(len(blobs(first[:, :, 0] > 100)), 3)
        with ThreadPoolExecutor(max_workers=4) as pool:
            repeats = list(
                pool.map(lambda _: self.render(batches, mvp, specs, w, h, 2), range(8))
            )
        for image in repeats:
            np.testing.assert_array_equal(image, first)

    def test_supersampled_reflection_agrees_with_single_sample(self):
        w, h = 320, 240
        mvp = camera_matrix(
            np.array([0.0, 1.6, 5.0]), np.array([0.0, 0.3, 0.0]), 40, w / h, 0.05, 60
        )
        batches = [
            surface(MIRROR, [0.1, 0.1, 0.1]),
            node("sphere", [1, 0.5, 0], [1, 0.5, 0], [0.4, 0.9, -0.3], [0.6] * 3),
        ]
        spec = MIRROR | {
            "reflectivity": 0.3,
            "roughness": 0.25,
            "wetness": 0.5,
            "puddles": {"coverage": 0.5, "scale": 0.8},
            "ripple": {"amplitude": 0.03, "scale": 0.3},
        }
        one = self.render(batches, mvp, [spec], w, h, 1).astype(int)
        for samples in (2, 3):
            many = self.render(batches, mvp, [spec], w, h, samples).astype(int)
            self.assertLess(np.abs(one - many).mean(), 0.6)


class ReflectorSceneTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "scene.json"

    def load(self, doc):
        self.path.write_text(json.dumps(doc))
        return Scene(self.path)

    def stage(self):
        doc = fixture()
        doc["nodes"] = {
            "floor": {"shape": "plane", "scale": [8, 1, 8], "color": [0.1, 0.1, 0.1]},
            "red": {
                "shape": "sphere",
                "translation": [0, 0.6, 0],
                "scale": [0.5, 0.5, 0.5],
                "color": [1, 0, 0],
                "emission": [1, 0, 0],
            },
        }
        doc["cameras"] = {"front": {"eye": [0, 1.5, 4], "target": [0, 0.3, 0]}}
        doc["shots"] = [{"start": 0, "camera": "front", "subjects": ["red"]}]
        return doc

    def test_scene_without_reflectors_is_unchanged(self):
        doc = self.stage()
        plain = self.load(doc)
        expected = plain.frame(0)
        empty = self.load(doc | {"reflectors": []})
        np.testing.assert_array_equal(empty.frame(0), expected)
        self.assertNotIn("reflectors", plain.frame_inputs(0)[6])
        self.assertEqual(
            FrameKeys(plain, "v").key(0), FrameKeys(empty, "v").key(0)
        )

    def test_scene_reflector_reaches_pixels_and_cache_key(self):
        doc = self.stage()
        spec = {"position": [0, 0, 0], "normal": [0, 1, 0], "size": [8, 8]}
        plain = self.load(doc)
        expected = plain.frame(0)
        plain_key = FrameKeys(plain, "v").key(0)
        mirror = self.load(doc | {"reflectors": [spec | {"reflectivity": 1, "roughness": 0}]})
        image = mirror.frame(0)
        self.assertEqual(len(blobs(image[:, :, 0] > 128)), 2)
        self.assertEqual(len(blobs(expected[:, :, 0] > 128)), 1)
        keys = FrameKeys(mirror, "v")
        self.assertNotEqual(keys.key(0), plain_key)
        # 静止した反射は時刻に依存しない。同じ入力のフレームは同じキーになる。
        self.assertEqual(keys.key(0), keys.key(1))
        seen = {keys.key(0)}
        for changes in (
            {"roughness": 0.2},
            {"reflectivity": 0.5},
            {"wetness": 0.5},
            {"position": [0, 0.001, 0]},
            {"puddles": {"coverage": 0.4}},
            {"ripple": {"amplitude": 0.05}},
        ):
            scene = self.load(doc | {"reflectors": [spec | changes]})
            key = FrameKeys(scene, "v")
            self.assertEqual(key.key(0), key.key(1))
            self.assertNotIn(key.key(0), seen)
            seen.add(key.key(0))
        # 流れる波紋は時刻を入力に含める。
        flowing = self.load(
            doc | {"reflectors": [spec | {"ripple": {"amplitude": 0.05, "speed": 0.1}}]}
        )
        key = FrameKeys(flowing, "v")
        self.assertNotEqual(key.key(0), key.key(1))
        self.assertFalse(np.array_equal(flowing.frame(0), flowing.frame(1)))

    def test_invalid_reflectors(self):
        spec = {"position": [0, 0, 0], "normal": [0, 1, 0], "size": [8, 8]}
        cases = [
            ({"normal": [0, 0, 0]}, "$.reflectors[0].normal"),
            ({"tangent": [0, 2, 0]}, "$.reflectors[0].tangent"),
            ({"size": [8, 0]}, "$.reflectors[0].size"),
            ({"roughness": 1.5}, "$.reflectors[0].roughness"),
            ({"reflectivity": -0.1}, "$.reflectors[0].reflectivity"),
            ({"gloss": 1}, "$.reflectors[0]"),
            ({"puddles": {}}, "$.reflectors[0].puddles"),
            ({"ripple": {"amplitude": 0.1, "scale": 0}}, "$.reflectors[0].ripple.scale"),
        ]
        for changes, path in cases:
            with self.subTest(changes=changes):
                with self.assertRaises(SceneError) as err:
                    self.load(self.stage() | {"reflectors": [spec | changes]})
                self.assertTrue(err.exception.path.startswith(path), err.exception.path)
        with self.assertRaises(SceneError):
            self.load(self.stage() | {"reflectors": [spec] * 5})

    def test_example_scene_loads(self):
        scene = Scene(ROOT / "examples/wet-floor.json")
        self.assertEqual(len(scene.frame_inputs(0)[6]["reflectors"]), 1)
        self.assertIn("reflectorTime", scene.frame_inputs(0)[6])


class BuildWiringTests(unittest.TestCase):
    def test_native_headers_are_tracked_by_makefile_and_cli(self):
        included = set(re.findall(r'#include "([^"]+)"', (ROOT / "raster.cpp").read_text()))
        self.assertIn("reflection.hpp", included)
        rule = next(
            line
            for line in (ROOT / "Makefile").read_text().splitlines()
            if line.startswith("libraster.so:")
        )
        self.assertLessEqual(included, set(rule.split()))
        self.assertLessEqual(included, {p.name for p in cli.NATIVE_SOURCES})
        self.assertIn("planar_reflection", cli.SUPPORTED_FEATURES)


if __name__ == "__main__":
    unittest.main()
