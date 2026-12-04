"""追加ライトの減衰・影・加算順を、式から直接求めた値と描画結果で照合する。"""

import copy
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from frame_cache import FrameKeys
from render import Material
from scene import Scene, SceneError
from scene_draw import camera_matrix, draw_scene, look_basis, place, shape

W, H = 320, 192
EYE, TARGET, FOV = [0.5, 4.0, 5.0], [0.0, 0.0, 0.0], 44
ALBEDO = np.array([0.8, 0.7, 0.6])


def floor_scene(lights, *, samples=1, extra_nodes=None):
    return {
        "version": 1,
        "frames": 2,
        "fps": 24,
        "samples": samples,
        "resolution": [W, H],
        "background": [0, 0, 0],
        "light": {"ambient": 0, "diffuse": 0},
        "lights": lights,
        "nodes": {
            "floor": {"shape": "plane", "scale": [40, 1, 40], "color": list(ALBEDO)}
        }
        | (extra_nodes or {}),
        "cameras": {"main": {"eye": EYE, "target": TARGET, "fov": FOV}},
        "shots": [{"start": 0, "camera": "main"}],
    }


def mvp():
    return camera_matrix(np.array(EYE, float), np.array(TARGET, float), FOV, W / H, 0.02, 100)


def floor_points(dx=0.5, dy=0.5):
    """各画素の(dx, dy)を通る視線が床（y=0）と交わるワールド座標。既定は画素中心。"""
    inv = np.linalg.inv(mvp())
    x = (np.arange(W) + dx) * 2 / W - 1
    y = 1 - (np.arange(H) + dy) * 2 / H
    nx, ny = np.meshgrid(x, y)

    def unproject(z):
        h = np.stack([nx, ny, np.full_like(nx, z), np.ones_like(nx)], -1) @ inv.T
        return h[..., :3] / h[..., 3:]

    a, b = unproject(-1.0), unproject(1.0)
    t = a[..., 1] / (a[..., 1] - b[..., 1])
    hit = (t > 0) & (t < 1)
    return a + (b - a) * t[..., None], hit


def window(distance, light):
    if "range" not in light:
        return np.ones_like(distance)
    return np.clip(1 - (distance / light["range"]) ** 4, 0, 1)


def irradiance(light, p):
    """床（法線 +Y）が受ける放射照度。tube は解析式を使わず線分を細かく刻んで足す。"""
    n = np.array([0.0, 1.0, 0.0])
    if light["type"] == "tube":
        a, b = np.array(light["start"], float), np.array(light["end"], float)
        steps = 1200
        ds = np.linalg.norm(b - a) / steps
        total = np.zeros(p.shape)
        for i in range(steps):
            r = a + (b - a) * ((i + 0.5) / steps) - p
            total += r / ((r**2).sum(-1) + light["radius"] ** 2)[..., None] ** 1.5 * ds
        rel = p - a
        along = np.clip((rel @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        nearest = np.linalg.norm(rel - along[..., None] * (b - a), axis=-1)
        return np.maximum(0, total @ n) * window(nearest, light)
    to_light = np.array(light["position"], float) - p
    distance = np.linalg.norm(to_light, axis=-1)
    value = np.maximum(0, to_light @ n / distance) / distance**2 * window(distance, light)
    if light["type"] == "spot":
        axis = np.array(light["target"], float) - np.array(light["position"], float)
        axis /= np.linalg.norm(axis)
        inner = math.cos(math.radians(light.get("innerConeAngle", 0)))
        outer = math.cos(math.radians(light.get("outerConeAngle", 45)))
        cone = np.clip((-to_light @ axis / distance - outer) / max(0.001, inner - outer), 0, 1)
        value = value * cone**2
    return value


def radiance(lights, dx=0.5, dy=0.5):
    p, hit = floor_points(dx, dy)
    linear = np.zeros((H, W, 3))
    for light in lights:
        color = np.array(light.get("color", [1, 1, 1])) * light.get("intensity", 1)
        linear += irradiance(light, p)[..., None] * color * ALBEDO
    linear[~hit] = 0
    return linear


def encode(linear):
    linear = np.clip(linear, 0, 1)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return srgb * 255


def expected(lights):
    return encode(radiance(lights))


RIG = [
    {"id": "p-near", "type": "point", "position": [-1.5, 0.7, 0.5], "color": [1, 0.5, 0.2], "intensity": 0.6, "range": 2.2},
    {"id": "p-far", "type": "point", "position": [2.5, 1.2, -6], "color": [0.2, 1, 0.4], "intensity": 3, "range": 5},
    {"id": "p-open", "type": "point", "position": [3.5, 2.5, 1], "color": [0.3, 0.3, 1], "intensity": 1.5},
    {"id": "s-key", "type": "spot", "position": [1.5, 3, 1.5], "target": [0.5, 0, -0.5], "color": [1, 0.9, 0.8], "intensity": 7, "range": 6, "innerConeAngle": 12, "outerConeAngle": 26},
    {"id": "s-wide", "type": "spot", "position": [-3, 2, -3], "target": [-2, 0, -4], "color": [0.9, 0.2, 0.9], "intensity": 4, "outerConeAngle": 60},
    {"id": "t-floor", "type": "tube", "start": [-3, 0.1, -1.5], "end": [1, 0.1, -2.5], "radius": 0.04, "color": [1, 0.1, 0.6], "intensity": 0.35, "range": 2.5},
    {"id": "t-up", "type": "tube", "start": [2.5, 0.3, -1], "end": [2.5, 2.3, -1], "radius": 0.05, "color": [0.1, 0.9, 1], "intensity": 0.5},
]


class LightingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "scene.json"

    def load(self, doc):
        self.path.write_text(json.dumps(doc))
        return Scene(self.path)

    def frame(self, doc, index=0):
        return self.load(doc).frame(index)

    def assert_matches_formula(self, lights, tolerance=1.01):
        got = self.frame(floor_scene(lights)).astype(float)
        want = expected(lights)
        self.assertGreater(want.max(), 40)
        self.assertLessEqual(np.abs(got - want).max(), tolerance)

    def test_each_light_type_matches_khr_attenuation(self):
        # タイルごとのカリングが届くライトを落とせば、ここで画素値がずれる。
        for light in RIG:
            with self.subTest(light=light["id"]):
                self.assert_matches_formula([light])

    def test_all_lights_sum_matches_formula(self):
        self.assert_matches_formula(RIG, tolerance=1.5)

    def test_supersampled_pixels_share_one_evaluation_inside_a_triangle(self):
        # 一枚の三角形に収まる画素は中心で一度だけ評価し、三角形の境や床の縁を
        # またぐ画素だけは2×2サンプルを別々に評価して平均する。
        # 床は画面に収め、クリップで三角形が増えないようにする。
        doc = floor_scene(RIG, samples=2)
        doc["nodes"]["floor"] |= {"translation": [0, 0, -1.5], "scale": [6, 1, 7]}
        got = self.frame(doc).astype(float)

        def sample(dx, dy):
            p, hit = floor_points(dx, dy)
            x, z = p[..., 0], p[..., 2]
            on_floor = hit & (np.abs(x) < 3) & (z > -5) & (z < 2)
            # 二枚の三角形は (-3, -5) と (3, 2) を結ぶ対角線で分かれる。
            side = np.where(on_floor, np.sign((x + 3) * 7 - (z + 5) * 6), 0)
            return radiance(RIG, dx, dy) * on_floor[..., None], side

        center, _ = sample(0.5, 0.5)
        # 縁の画素は背景と混ざる。縁から画素幅より十分に内側だけを照合する。
        p, _ = floor_points()
        interior = (np.abs(p[..., 0]) < 2.8) & (p[..., 2] > -4.7) & (p[..., 2] < 1.8)
        parts = [sample(dx, dy) for dy in (0.25, 0.75) for dx in (0.25, 0.75)]
        sides = [side for _, side in parts]
        whole = np.all([side == sides[0] for side in sides], axis=0) & (sides[0] != 0)
        seam = np.all([side != 0 for side in sides], axis=0) & ~whole
        shared = np.abs(got - encode(center)).max(axis=-1)
        split = np.abs(got - encode(sum(linear for linear, _ in parts) / 4)).max(axis=-1)
        self.assertGreater((whole & interior).mean(), 0.35)
        self.assertGreater((seam & interior).sum(), 50)
        self.assertLessEqual(shared[whole & interior].max(), 1.5)
        self.assertLessEqual(split[seam & interior].max(), 1.5)

    def test_no_lights_is_bit_identical_to_missing_key(self):
        nodes = {"ball": {"shape": "sphere", "translation": [0, 0.5, 0], "color": [0.9, 0.2, 0.2]}}
        doc = floor_scene([], samples=2, extra_nodes=nodes)
        doc["light"] = {"shadowMap": 256}
        empty = self.frame(doc)
        del doc["lights"]
        missing = self.frame(doc)
        np.testing.assert_array_equal(empty, missing)
        doc["lights"] = [RIG[0] | {"intensity": 0}]
        np.testing.assert_array_equal(self.frame(doc), missing)

    def test_declaration_order_does_not_change_pixels_or_cache_key(self):
        rng = random.Random(7)
        lights = []
        for i in range(32):
            kind = ("point", "spot", "tube")[i % 3]
            pos = [rng.uniform(-3, 3), rng.uniform(0.3, 2.5), rng.uniform(-4, 2)]
            light = {
                "id": f"l{rng.randrange(10**6):06d}-{i}",
                "type": kind,
                "color": [rng.random(), rng.random(), rng.random()],
                "intensity": rng.uniform(0.2, 1.5),
                "range": rng.uniform(2, 5),
            }
            if kind == "tube":
                light |= {"start": pos, "end": [pos[0] + 1, pos[1], pos[2] + 0.5], "radius": 0.03}
            elif kind == "spot":
                light |= {"position": pos, "target": [pos[0] * 0.3, 0, pos[2] * 0.3]}
            else:
                light |= {"position": pos}
            lights.append(light)
        lights[1]["shadowMap"] = 256
        lights[4]["shadowMap"] = 256
        nodes = {
            "ball": {"shape": "sphere", "translation": [0, 0.6, 0], "color": [0.9, 0.9, 0.9]},
            "glass": {"shape": "box", "translation": [1.2, 0.5, 0.5], "color": [0.4, 0.8, 1], "alpha": 0.5},
        }
        doc = floor_scene(lights, samples=2, extra_nodes=nodes)
        first = self.load(doc)
        image = first.frame(0)
        key = FrameKeys(first, "v").key(0)
        for order in (lights[::-1], rng.sample(lights, len(lights))):
            other = self.load(doc | {"lights": order})
            np.testing.assert_array_equal(other.frame(0), image)
            self.assertEqual(FrameKeys(other, "v").key(0), key)
        doc["lights"] = copy.deepcopy(lights)
        doc["lights"][0]["intensity"] += 0.25
        changed = self.load(doc)
        self.assertNotEqual(FrameKeys(changed, "v").key(0), key)
        self.assertFalse(np.array_equal(changed.frame(0), image))

    def test_animated_light_changes_cache_key_only_on_its_frames(self):
        light = copy.deepcopy(RIG[0])
        light["position"] = {"keys": [{"frame": 0, "value": [-1.5, 0.7, 0.5]}, {"frame": 1, "value": [1.0, 0.7, 0.5]}]}
        moving = self.load(floor_scene([light]))
        keys = FrameKeys(moving, "v")
        self.assertNotEqual(keys.key(0), keys.key(1))
        still = FrameKeys(self.load(floor_scene([RIG[0]])), "v")
        self.assertEqual(still.key(0), keys.key(0))
        self.assertFalse(np.array_equal(moving.frame(0), moving.frame(1)))

    def test_spot_shadow_darkens_only_the_occluded_floor(self):
        spot = {"id": "s", "type": "spot", "position": [0, 4, 0], "target": [0, 0, 0], "intensity": 12, "range": 8, "innerConeAngle": 20, "outerConeAngle": 32, "shadowMap": 1024}
        nodes = {"block": {"shape": "box", "translation": [0, 1, 0], "color": [0.5, 0.5, 0.5]}}
        lit = self.frame(floor_scene([spot | {"shadowMap": 0}], extra_nodes=nodes)).astype(int)
        shadowed = self.frame(floor_scene([spot], extra_nodes=nodes)).astype(int)
        p, hit = floor_points()
        # 遮蔽物より手前の床だけを比べる。箱の影は床で半幅 0.57〜0.8 に広がる。
        visible = hit & (p[..., 2] > 0.55)
        inside = visible & (np.abs(p[..., 0]) < 0.45) & (p[..., 2] < 0.7)
        outside = visible & (np.hypot(p[..., 0], p[..., 2]) > 1.3) & (np.hypot(p[..., 0], p[..., 2]) < 2.0)
        self.assertGreater(inside.sum(), 20)
        self.assertGreater(outside.sum(), 200)
        self.assertGreater(lit[inside].min(), 100)
        self.assertEqual(shadowed[inside].max(), 0)
        np.testing.assert_array_equal(shadowed[outside], lit[outside])
        # 光が当たる箱の上面は、自分の深度との比較で暗くならない。
        clip = mvp() @ [0, 1.5, 0, 1]
        cx = int((clip[0] / clip[3] + 1) * W / 2)
        cy = int((1 - clip[1] / clip[3]) * H / 2)
        top = (slice(cy - 3, cy + 4), slice(cx - 6, cx + 7))
        self.assertGreater(lit[top].min(), 100)
        np.testing.assert_array_equal(shadowed[top], lit[top])

        # 同じ影をフルMToonの白い床へ落とす。完全遮蔽された部分には赤い影色が残る。
        from render import material
        floor = shape("plane", [1]*3, [0]*3, 1)
        floor.mat = material(None, {"pbrMetallicRoughness": {"baseColorFactor": [1]*4},
                                    "extensions": {"VRMC_materials_mtoon": {"shadeColorFactor": [1,0,0]}}},
                             full_mtoon=True)
        block_world = np.eye(4)
        block_world[1,3] = 1
        batches = [place(floor, np.diag([40,1,40,1]), "floor"),
                   place(shape("box", [.5]*3, [0]*3, 1), block_world, "block")]
        lighting = {"direction":[0,1,0], "color":[0]*3, "ambient":0, "diffuse":0,
                    "shadowMap":0, "lights":[spot | {"color":[1]*3}]}
        full, _ = draw_scene(batches, mvp(), W, H, 1, [0]*3, lighting)
        self.assertGreater(full[inside, 0].min(), 100)
        self.assertEqual(full[inside, 1:].max(), 0)

    def test_mtoon_and_blend_surfaces_receive_lights(self):
        view = mvp()
        light = {"direction": [0, 1, 0], "color": [1, 1, 1], "ambient": 0.1, "diffuse": 0, "shadowMap": 0}
        point = {"id": "p", "type": "point", "position": [0, 1.5, 0.5], "color": [1, 1, 1], "intensity": 1.5, "range": 6}
        world = np.diag([4.0, 1.0, 4.0, 1.0])
        for name, alpha, mode in (("mtoon", 1.0, 2), ("blend", 0.5, 0), ("unlit", 1.0, 1)):
            with self.subTest(surface=name):
                batch = shape("plane", [0.8, 0.8, 0.8], [0, 0, 0], alpha)
                assert isinstance(batch.mat, Material)
                batch.mat.mode = mode
                batches = [place(batch, world, "floor")]
                plain, _ = draw_scene(batches, view, W, H, 2, [0, 0, 0], dict(light))
                bright, _ = draw_scene(batches, view, W, H, 2, [0, 0, 0], light | {"lights": [point]})
                gain = bright.astype(int) - plain.astype(int)
                self.assertGreaterEqual(gain.min(), 0)
                if name == "unlit":
                    self.assertEqual(gain.max(), 0)
                else:
                    self.assertGreater(gain.max(), 60)

    def test_extra_point_light_mixes_textured_shift_and_shade_color(self):
        from render import material
        from types import SimpleNamespace
        light = {"direction": [0, 1, 0], "color": [0, 0, 0], "ambient": 0., "diffuse": 0.,
                 "shadowMap": 0, "lights": [{"id":"p", "type":"point", "position":[1.5, 0, 0],
                                                "color":[1]*3, "intensity":1., "range":8}]}
        model = SimpleNamespace(texture=lambda info: (np.full((1,1,4), 255, np.uint8), 10497, 10497))
        for alpha in ("OPAQUE", "BLEND"):
            batch = shape("plane", [0]*3, [0]*3, 1)
            toon = {"shadeColorFactor": [1,0,0], "shadingToonyFactor": 0.5}
            source = {"pbrMetallicRoughness": {"baseColorFactor":[0,0,0,0.9]}, "alphaMode":alpha,
                      "extensions":{"VRMC_materials_mtoon":toon}, "doubleSided":True}
            def render():
                batch.mat = material(model, source, full_mtoon=True, allow_blend=True)
                return draw_scene([batch], mvp(), W, H, 2, [0]*3, light)[0]
            first = render()
            self.assertGreater(first[:,:,0].max(), 40)
            self.assertEqual(first[:,:,1:].max(), 0)
            toon["shadingShiftTexture"] = {"index":0, "scale":1}
            self.assertEqual(render().max(), 0)

    def test_spot_shadow_projection_covers_the_cone(self):
        from lighting import pack_lights

        spot = {"id": "s", "type": "spot", "position": [1, 3, 2], "target": [0, 0, 0], "color": [1, 1, 1], "intensity": 1, "range": 9, "outerConeAngle": 40, "shadowMap": 256}
        descs, jobs, depths = pack_lights([spot], look_basis)
        self.assertEqual((len(jobs), jobs[0].size, depths[0][2].shape), (1, 256, (256, 256)))
        m = np.array(descs[0].shadow_mvp).reshape(4, 4)
        axis = np.array(descs[0].dir)
        self.assertAlmostEqual(float(np.linalg.norm(axis)), 1.0)
        side = np.cross(axis, [0, 1, 0])
        side /= np.linalg.norm(side)
        edge = np.array(spot["position"]) + 5 * (axis * math.cos(math.radians(40)) + side * math.sin(math.radians(40)))
        clip = m @ [*edge, 1]
        self.assertGreater(clip[3], 0)
        self.assertLess(abs(clip[0] / clip[3]), 1)
        self.assertLess(abs(clip[1] / clip[3]), 1)

    def test_invalid_lights_are_rejected_with_json_paths(self):
        base = {"id": "a", "type": "point", "position": [0, 1, 0]}
        spot = {"id": "s", "type": "spot", "position": [0, 2, 0], "target": [0, 0, 0]}
        cases = [
            ([base, base], "$.lights"),
            ([base | {"extra": 1}], "$.lights[0]"),
            ([base | {"type": "area"}], "$.lights[0]"),
            ([base | {"range": 0}], "$.lights[0]"),
            ([{"id": "t", "type": "tube", "start": [0, 0, 0], "end": [1, 0, 0]}], "$.lights[0]"),
            ([spot | {"innerConeAngle": 30, "outerConeAngle": 20}], "$.lights[0].innerConeAngle"),
            ([spot | {"shadowMap": 512}], "$.lights[0].range"),
            ([spot | {"shadowMap": 512, "range": 5, "outerConeAngle": 85}], "$.lights[0].outerConeAngle"),
            ([spot | {"id": f"s{i}", "shadowMap": 256, "range": 5} for i in range(3)], "$.lights"),
            ([base | {"id": f"p{i}"} for i in range(65)], "$.lights"),
        ]
        for lights, path in cases:
            with self.subTest(path=path, n=len(lights)), self.assertRaises(SceneError) as caught:
                self.load(floor_scene(lights))
            self.assertEqual(caught.exception.path, path)
        with self.assertRaises(SceneError):
            self.frame(floor_scene([spot | {"target": [0, 2, 0]}]))
        with self.assertRaises(SceneError):
            self.frame(floor_scene([{"id": "t", "type": "tube", "start": [0, 1, 0], "end": [0, 1, 0], "radius": 0.1}]))


if __name__ == "__main__":
    unittest.main()
