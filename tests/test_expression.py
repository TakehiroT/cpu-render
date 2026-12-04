"""VRMの表情を、解析値のゴールデン・override規則・視線・単独評価と連続評価の一致で検査する。"""

import copy
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from expression_fixture import (
    BADGE,
    BROW,
    CHEEK,
    CHIN,
    EYE_L,
    FACE,
    HEAD,
    MOUTH,
    PUPIL_L,
    PUPIL_R,
    build,
    pixel,
    scene,
)

import blink
from expression import ExpressionSet, shade
from frame_cache import FrameCache, FrameKeys
from gltf import Model
from scene import Scene, SceneError, open_project

ROOT = Path(__file__).resolve().parent.parent
WHITE, BLACK, RED, GREEN, BLUE = (
    [255, 255, 255],
    [0, 0, 0],
    [255, 0, 0],
    [0, 255, 0],
    [0, 0, 255],
)
CYAN = [0, 255, 255]
# 肌の上で各部品が写る点（頭ローカル座標）。
PUPIL_AT = (0.3, 0.1, 0.5)
MOUTH_AT = (0, -0.325, 0.05)
OPEN_AT = (0, -0.4, 0.05)
SMILE_AT = (0, -0.25, 0.05)
LOW_AT = (0, -0.525, 0.05)
CHEEK_AT = (0.45, -0.15, 0.05)
BROW_AT = (0.3, 0.4, 0.05)
BADGE_AT = (0, 0.45, 0.05)
REST = {
    PUPIL_AT: BLUE,
    (-0.3, 0.1, 0.5): BLUE,
    MOUTH_AT: RED,
    OPEN_AT: WHITE,
    SMILE_AT: WHITE,
    LOW_AT: WHITE,
    CHEEK_AT: WHITE,
    BROW_AT: BLACK,
    BADGE_AT: RED,
}
# 主要プリセットを1にしたとき、静止状態から変わる点と色。値はフィクスチャの寸法から求めた。
GOLDEN = {
    "happy": {SMILE_AT: RED, CHEEK_AT: RED},
    "sad": {MOUTH_AT: WHITE, LOW_AT: RED},
    "angry": {BROW_AT: RED},
    "relaxed": {MOUTH_AT: CYAN},
    "surprised": {BADGE_AT: BLUE},
    "aa": {OPEN_AT: RED, LOW_AT: RED},
    "blink": {PUPIL_AT: GREEN, (-0.3, 0.1, 0.5): GREEN},
    "blinkLeft": {PUPIL_AT: GREEN},
    "blinkRight": {(-0.3, 0.1, 0.5): GREEN},
    "neutral": {},
}
VARIANTS = [(v, k) for v in ("1.0", "0.x") for k in ("bone", "expression")]


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def model(self, version="1.0", look="bone"):
        path = self.root / f"face-{version}-{look}.vrm"
        self.front = build(path, version, look)
        return path

    def load(self, doc, name="scene.json"):
        path = self.root / name
        path.write_text(json.dumps(doc))
        return Scene(path)

    def face(self, version="1.0", look="bone", frames=1, **node):
        doc = scene(self.model(version, look).name, self.front, frames)
        doc["nodes"]["face"].update(node)
        return doc

    def assert_points(self, rgb, expected):
        for point, color in expected.items():
            x, y = pixel(*point)
            self.assertEqual(rgb[y, x].tolist(), color, point)


class ParseTests(Fixture):
    def test_both_versions_expose_the_same_names(self):
        common = {
            "happy",
            "sad",
            "angry",
            "relaxed",
            "surprised",
            "aa",
            "ih",
            "blink",
            "blinkLeft",
            "blinkRight",
            "neutral",
        }
        looks = {"lookLeft", "lookRight", "lookUp", "lookDown"}
        for version, look in VARIANTS:
            with self.subTest(version=version, look=look):
                info = ExpressionSet(Model(self.model(version, look))).describe()
                custom = {"zoom", "squint"} if version == "1.0" else {"Tint"}
                expected = common | custom | (looks if look == "expression" else set())
                self.assertEqual(set(info["expressions"]), expected)
                self.assertEqual((info["vrm"], info["lookAt"]), (version, look))

    def test_zero_width_lookat_map_and_scalar_unknown_property(self):
        model = Model(self.model("1.0", "expression"))
        look = model.doc["extensions"]["VRMC_vrm"]["lookAt"]
        look["rangeMapVerticalUp"] = {"inputMaxValue": 0, "outputScale": 0.75}
        parsed = ExpressionSet(model)
        self.assertIn("happy", parsed.items)
        self.assertEqual([parsed.look_at._map("up", v) for v in (-1, 0, 1)], [0, 0, 0.75])
        look["rangeMapVerticalUp"]["inputMaxValue"] = -1
        with self.assertRaises(ValueError):
            ExpressionSet(model)
        model = Model(self.model("0.x", "expression"))
        groups = model.doc["extensions"]["VRM"]["blendShapeMaster"]["blendShapeGroups"]
        tint = next(g for g in groups if g.get("name") == "Tint")
        tint["materialValues"].append({"propertyName": "_Cutoff", "targetValue": [0.5]})
        item = ExpressionSet(model).items["Tint"]
        self.assertTrue(any("_Cutoff" in note for note in item.ignored))
        self.assertTrue(item.colors)

    def test_rotation_named_expression_is_scalar(self):
        from scene import Values
        self.assertEqual(Values({"rotation": 0.25}, {"rotation": 0.}, "$", 2).at(0)["rotation"], 0.25)
        track = {"keys": [{"frame": 0, "value": 0}, {"frame": 2, "value": 0.8}]}
        self.assertAlmostEqual(Values({"rotation":track}, {"rotation":0.}, "$", 3).at(1)["rotation"], 0.4)

    def test_vrm0_units_gamma_and_texture_origin(self):
        items = ExpressionSet(Model(self.model("0.x", "expression"))).items
        # weightは0〜100、メッシュ番号は同じメッシュを使う全ノードへ展開される。
        self.assertEqual(items["ih"].morphs, [(FACE, 2, 0.5)])
        self.assertEqual(items["lookLeft"].morphs, [(PUPIL_L, 0, 1.0), (PUPIL_R, 0, 1.0)])
        tint = items["Tint"]
        linear = ((0.5 + 0.055) / 1.055) ** 2.4
        (material, kind, delta), = tint.colors
        self.assertEqual((material, kind), (CHEEK, "color"))
        np.testing.assert_allclose(delta, [linear - 1] * 3 + [0])
        (material, scale, offset), = tint.transforms
        self.assertEqual(material, BADGE)
        np.testing.assert_allclose(scale, [-0.5, -0.75])
        np.testing.assert_allclose(offset, [0.1, 1 - 0.2 - 0.25])
        self.assertEqual(len(tint.ignored), 1)
        self.assertIn("_OutlineWidth", tint.ignored[0])

    def test_rim_color_is_bound_and_bad_binds_are_rejected(self):
        path = self.model()
        model = Model(path)
        sad = ExpressionSet(model).items["sad"]
        self.assertEqual([c[1] for c in sad.colors], ["shadeColor", "rimColor"])
        self.assertEqual(sad.ignored, [])
        preset = model.doc["extensions"]["VRMC_vrm"]["expressions"]["preset"]
        custom = model.doc["extensions"]["VRMC_vrm"]["expressions"]["custom"]
        for edit in (
            lambda: preset["aa"]["morphTargetBinds"][0].update(index=5),
            lambda: preset["aa"]["morphTargetBinds"][0].update(node=HEAD),
            lambda: preset["happy"].update(overrideBlink="always"),
            lambda: preset["happy"]["materialColorBinds"][0].update(material=99),
            lambda: preset["happy"]["materialColorBinds"][0].update(type="tint"),
            lambda: preset["surprised"]["textureTransformBinds"][0].update(offset=[1]),
            lambda: custom.update(blink={}),
            lambda: preset.update(wink={}),
        ):
            model = Model(path)
            preset = model.doc["extensions"]["VRMC_vrm"]["expressions"]["preset"]
            custom = model.doc["extensions"]["VRMC_vrm"]["expressions"]["custom"]
            edit()
            with self.assertRaises(ValueError):
                ExpressionSet(model)


class OverrideTests(Fixture):
    def resolved(self, weights, look="bone", edit=None):
        expressions = ExpressionSet(Model(self.model("1.0", look)))
        if edit:
            edit(expressions.items)
        return expressions.resolve(weights)

    def test_block_blend_and_binary(self):
        # happy: blinkとlookAtをblock、mouthをblend。squint: blinkをblend。relaxed: isBinary。
        cases = [
            ({"blink": 1}, {"blink": 1}, {"blink": 1}),
            ({"happy": 1, "blink": 1}, {"happy": 1, "blink": 0}, {"blink": 0}),
            # blockは相手のweightが少しでもあれば全て打ち消す。
            ({"happy": 0.01, "blinkLeft": 1}, {"blinkLeft": 0}, {"blink": 0}),
            ({"happy": 0.5, "aa": 1, "ih": 0.4}, {"aa": 0.5, "ih": 0.2}, {"mouth": 0.5}),
            ({"squint": 0.25, "blink": 0.8}, {"squint": 0.25, "blink": 0.6}, {"blink": 0.75}),
            ({"happy": 1, "squint": 0.25, "blinkRight": 1}, {"blinkRight": 0}, {"blink": 0}),
            ({"relaxed": 0.5}, {"relaxed": 0}, {}),
            ({"relaxed": 0.51}, {"relaxed": 1}, {}),
            ({"aa": 7, "ih": -3}, {"aa": 1, "ih": 0}, {"mouth": 1}),
        ]
        for weights, expected, remaining in cases:
            with self.subTest(weights=weights):
                actual, left = self.resolved(weights)
                for name, value in expected.items():
                    self.assertAlmostEqual(actual[name], value, places=12)
                for name, value in remaining.items():
                    self.assertAlmostEqual(left[name], value, places=12)
        actual, left = self.resolved({"happy": 1, "lookLeft": 1}, "expression")
        self.assertEqual((actual["lookLeft"], left["lookAt"]), (0, 0))

    def test_own_override_spares_itself_and_binary_never_goes_partial(self):
        def blocking_blink(items):
            items["blink"].overrides = ("block", "none", "none")

        actual, left = self.resolved({"blink": 1, "blinkLeft": 1}, edit=blocking_blink)
        self.assertEqual(left["blink"], 1)
        self.assertEqual((actual["blink"], actual["blinkLeft"]), (1, 1))

        def blocking_gaze(items):
            items["lookUp"].overrides = ("none", "block", "none")

        actual, left = self.resolved({"lookUp": 1}, "expression", edit=blocking_gaze)
        self.assertEqual((actual["lookUp"], left["lookAt"]), (1, 1))

        def binary_aa(items):
            items["aa"].binary = True

        actual, _ = self.resolved({"aa": 1, "happy": 0.5}, edit=binary_aa)
        self.assertEqual(actual["aa"], 0)
        actual, _ = self.resolved({"aa": 1}, edit=binary_aa)
        self.assertEqual(actual["aa"], 1)

    def test_result_ignores_input_order_and_rejects_unknown_names(self):
        weights = {"happy": 0.3, "squint": 0.4, "blink": 0.9, "aa": 0.7, "ih": 0.2}
        first = self.resolved(weights)
        self.assertEqual(first, self.resolved(dict(reversed(weights.items()))))
        with self.assertRaisesRegex(ValueError, "wink"):
            self.resolved({"wink": 1})


class StateTests(Fixture):
    def setUp(self):
        super().setUp()
        self.set = ExpressionSet(Model(self.model()))

    def state(self, weights, base=None):
        return self.set.state(self.set.resolve(weights)[0], base)

    def test_mtoon_color_binds_change_independent_shader_values(self):
        from render import material

        model = Model(self.model())
        source = model.doc["materials"][CHIN]
        source["extensions"]["VRMC_materials_mtoon"].update(matcapFactor=[.4]*3,outlineColorFactor=[.2]*3)
        binds = model.doc["extensions"]["VRMC_vrm"]["expressions"]["preset"]["sad"]["materialColorBinds"]
        for kind in ("matcapColor", "outlineColor"):
            binds.append({"material": CHIN,"type":kind,"targetValue":[.8,.6,.4,1]})
        expressions = ExpressionSet(model)
        _, slots = expressions.state(expressions.resolve({"sad":.5})[0], None)
        original = material(model, source, full_mtoon=True)
        updated, _ = shade(original, np.zeros((1,2)), slots[CHIN])
        np.testing.assert_allclose(updated.rim_color, [.5]*3)
        np.testing.assert_allclose(updated.matcap_factor, [.6,.5,.4])
        np.testing.assert_allclose(updated.outline_color, [.5,.4,.3])
        np.testing.assert_allclose(original.outline_color, [.2]*3)

    def test_morph_binds_accumulate_on_base_weights(self):
        morphs, materials = self.state({"happy": 0.5})
        np.testing.assert_allclose(morphs[FACE], [0, 0, 0, 0.5, 0])
        np.testing.assert_allclose(materials[CHEEK]["color"], [1, 0.5, 0.5, 1])
        morphs, _ = self.state({"aa": 1, "ih": 1})
        np.testing.assert_allclose(morphs[FACE], [0, 0, 1.5, 0, 0])
        morphs, _ = self.state({"blinkLeft": 1}, {FACE: [0.1, 0, 0.25, 0, 0], 9: [1]})
        np.testing.assert_allclose(morphs[FACE], [1.1, 0, 0.25, 0, 0])
        self.assertEqual(morphs[9], [1])
        self.assertEqual(self.state({}), ({}, {}))

    def test_color_and_texture_binds(self):
        _, materials = self.state({"sad": 0.5})
        np.testing.assert_allclose(materials[CHIN]["rimColor"], [0.5] * 3)
        np.testing.assert_allclose(materials[CHIN]["shadeColor"], [0.6, 0.7, 0.8])
        _, materials = self.state({"angry": 1})
        np.testing.assert_allclose(materials[BROW]["emissionColor"], [1, 0, 0])
        self.set.materials[BROW]["extensions"]["KHR_materials_emissive_strength"] = {
            "emissiveStrength": 3
        }
        _, materials = self.state({"angry": 0.5})
        np.testing.assert_allclose(materials[BROW]["emissionColor"], [1.5, 0, 0])
        _, materials = self.state({"zoom": 1})
        np.testing.assert_allclose(materials[BADGE]["scale"], [0.5, 1])
        np.testing.assert_allclose(materials[BADGE]["offset"], [0.5, 0])
        _, materials = self.state({"zoom": 0.5, "surprised": 1})
        np.testing.assert_allclose(materials[BADGE]["scale"], [0.75, 1])
        np.testing.assert_allclose(materials[BADGE]["offset"], [0.75, 0])

    def test_shared_material_and_uv_are_not_mutated(self):
        doc = self.face(expressions={"zoom": 1, "relaxed": 1})
        loaded = self.load(doc)
        loaded.frame(0)
        model = loaded.node_models["face"]
        mouth = loaded.mats[model, MOUTH]
        self.assertEqual(list(mouth.base_factor), [1, 0, 0, 1])
        uv = np.array([[0.2, 0.5]], np.float32)
        copied, moved = shade(mouth, uv, {"color": np.array([0, 1, 1, 1.0])})
        self.assertIs(moved, uv)
        self.assertEqual(list(copied.base_factor), [0, 1, 1, 1])
        self.assertEqual(list(mouth.base_factor), [1, 0, 0, 1])
        _, moved = shade(
            mouth, uv, {"scale": np.array([0.5, 1.0]), "offset": np.array([0.5, 0.0])}
        )
        np.testing.assert_allclose(moved, [[0.6, 0.5]])
        np.testing.assert_allclose(uv, [[0.2, 0.5]])


class LookAtTests(Fixture):
    def look(self, model):
        look = ExpressionSet(model).look_at
        assert look is not None
        return look

    def pupils(self, worlds):
        center = np.array([0, 0, 0.5 * self.front, 1])
        return [
            (worlds[node] @ center)[:3] * [self.front, 1, self.front]
            for node in (PUPIL_L, PUPIL_R)
        ]

    def test_bone_range_maps_per_eye(self):
        for version in ("1.0", "0.x"):
            with self.subTest(version=version):
                model = Model(self.model(version))
                look = self.look(model)
                f = self.front
                # 視線の原点は頭の0.1上。左45度は左目が外向き30度、右目が内向き20度。
                yaw, pitch = look.angles(model.world, [4 * f, 1.1, 4 * f])
                self.assertAlmostEqual(yaw, 45)
                self.assertAlmostEqual(pitch, 0)
                left, right = self.pupils(look.rotate(model.world, yaw, pitch))
                s30, c30 = 0.5 * math.sin(math.radians(30)), 0.5 * math.cos(math.radians(30))
                s20, c20 = 0.5 * math.sin(math.radians(20)), 0.5 * math.cos(math.radians(20))
                np.testing.assert_allclose(left, [0.3 + s30, 1.1, c30], atol=1e-12)
                np.testing.assert_allclose(right, [-0.3 + s20, 1.1, c20], atol=1e-12)
                # 右へ22.5度は入力上限の半分。左目は内向き10度、右目は外向き15度。
                yaw, pitch = look.angles(model.world, [-math.tan(math.pi / 8) * 4 * f, 1.1, 4 * f])
                self.assertAlmostEqual(yaw, -22.5)
                left, right = self.pupils(look.rotate(model.world, yaw, pitch))
                self.assertAlmostEqual(left[0], 0.3 - 0.5 * math.sin(math.radians(10)))
                self.assertAlmostEqual(right[0], -0.3 - 0.5 * math.sin(math.radians(15)))
                # 上は入力30度で頭打ちになり15度、下は15度の入力で5度。
                yaw, pitch = look.angles(model.world, [0, 1.1 + 4, 4 * f])
                self.assertAlmostEqual(pitch, 45)
                left, _ = self.pupils(look.rotate(model.world, yaw, pitch))
                self.assertAlmostEqual(left[1], 1.1 + 0.5 * math.sin(math.radians(15)))
                down = math.tan(math.radians(15)) * 4
                yaw, pitch = look.angles(model.world, [0, 1.1 - down, 4 * f])
                left, _ = self.pupils(look.rotate(model.world, yaw, pitch))
                self.assertAlmostEqual(left[1], 1.1 - 0.5 * math.sin(math.radians(5)))
                # overrideLookAtの残存率は回転角に掛かる。
                left, _ = self.pupils(look.rotate(model.world, 45, 0, 0.5))
                self.assertAlmostEqual(left[0], 0.3 + 0.5 * math.sin(math.radians(15)))
                self.assertEqual(look.angles(model.world, [0, 1.1, 0]), (0.0, 0.0))

    def test_expression_weights(self):
        for version in ("1.0", "0.x"):
            with self.subTest(version=version):
                look = self.look(Model(self.model(version, "expression")))
                self.assertEqual(
                    look.weights(22.5, -15),
                    {"lookLeft": 0.5, "lookRight": 0, "lookUp": 0, "lookDown": 0.5},
                )
                self.assertEqual(
                    look.weights(-90, 90),
                    {"lookLeft": 0, "lookRight": 1, "lookUp": 1, "lookDown": 0},
                )

    def test_gaze_follows_head_pose_and_node_placement(self):
        for version in ("1.0", "0.x"):
            with self.subTest(version=version):
                model = Model(self.model(version))
                look = self.look(model)
                f = self.front
                turn = np.eye(4)
                c, s = math.cos(1.1), math.sin(1.1)
                turn[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
                turn[:3, 3] = [0.4, -0.2, 0.7]
                tilt = np.eye(4)
                c, s = math.cos(0.7), math.sin(0.7)
                tilt[:3, :3] = [[1, 0, 0], [0, c, -s], [0, s, c]]
                target = np.array([4 * f, 1.1, 4 * f, 1])
                rest = self.pupils(look.rotate(model.world, 45, 0))
                # 頭ごと傾けて回しても、頭から見た向きが同じなら同じ角度になり、
                # 目は傾いた頭の軸で回る。
                pose = turn @ tilt
                posed = {i: pose @ w for i, w in model.world.items()}
                yaw, pitch = look.angles(posed, (pose @ target)[:3])
                self.assertAlmostEqual(yaw, 45)
                self.assertAlmostEqual(pitch, 0)
                moved = look.rotate(posed, yaw, pitch)
                back = {i: np.linalg.inv(pose) @ w for i, w in moved.items()}
                np.testing.assert_allclose(self.pupils(back), rest, atol=1e-12)
                # シーンのノード配置も同じ。配置後の注視点へ向ければ、モデル内の姿勢は変わらない。
                doc = self.face(version, lookAt={"target": (turn @ target)[:3].tolist()})
                doc["nodes"]["face"]["translation"] = turn[:3, 3].tolist()
                doc["nodes"]["face"]["rotation"] = [0, math.sin(0.55), 0, math.cos(0.55)]
                placed = self.load(doc)
                inputs = placed.frame_inputs(0)
                expr = placed.expression_inputs("face", 0, inputs[2])
                _, pose, _ = placed.actor("face", None, expr, inputs[3]["face"])
                np.testing.assert_allclose(self.pupils(pose), rest, atol=1e-9)

    def test_forward_gaze_overrides_animated_eye_rotation(self):
        model = Model(self.model("1.0", "bone"))
        look = self.look(model)
        worlds = dict(model.world)
        for chain in look.eyes.values():
            eye = chain[0]
            local_turn = np.eye(4)
            angle = math.radians(20)
            local_turn[:3,:3] = [[math.cos(angle),0,math.sin(angle)],[0,1,0],[-math.sin(angle),0,math.cos(angle)]]
            pivot = worlds[eye] @ local_turn @ np.linalg.inv(worlds[eye])
            for node in chain:
                worlds[node] = pivot @ worlds[node]
        # 眼自身の回転に加え、頭ごとワールドで回した場合も、親に対する視線が一致する。
        head = np.eye(4)
        angle = math.radians(37)
        head[:2, :2] = [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
        posed = {i: head @ matrix for i, matrix in worlds.items()}
        for yaw, pitch in ((0, 0), (20, -15)):
            gaze = look.rotate(posed, yaw, pitch)
            neutral = look.rotate(model.world, yaw, pitch)
            for chain in look.eyes.values():
                for node in chain:
                    np.testing.assert_allclose(gaze[node], head @ neutral[node], atol=1e-12)

    def test_scene_targets_camera_or_world_point_and_respects_override(self):
        for version, kind in VARIANTS:
            with self.subTest(version=version, kind=kind):
                doc = self.face(version, kind)
                f = self.front
                doc["cameras"]["side"] = {"eye": [4 * f, 1.1, 4 * f], "target": [0, 1, 0]}
                doc["shots"][0]["camera"] = "side"
                del doc["shots"][0]["subjects"]
                doc["nodes"]["face"]["lookAt"] = {"target": "camera"}
                by_camera = self.load(doc).frame(0)
                doc["nodes"]["face"]["lookAt"] = {"target": [4 * f, 1.1, 4 * f]}
                np.testing.assert_array_equal(self.load(doc).frame(0), by_camera)
                doc["shots"][0]["camera"] = "front"
                looking = self.load(doc).frame(0)
                moved = (
                    (0.3 + 0.25, 0.1, 0.5 * math.cos(math.radians(30)))
                    if kind == "bone"
                    else (0.4 + 0.04, 0.1, 0.5)
                )
                self.assert_points(looking, {moved: BLUE, (0.3 - 0.04, 0.1, 0.5): WHITE})
                # happyはoverrideLookAtがblock。VRM 0.xにはoverrideがないので視線は残る。
                doc["nodes"]["face"]["expressions"] = {"happy": 1}
                blocked = self.load(doc).frame(0)
                if version == "0.x":
                    self.assert_points(blocked, {moved: BLUE})
                else:
                    self.assert_points(blocked, {PUPIL_AT: BLUE})
                    x, y = pixel(*moved)
                    self.assertNotEqual(blocked[y, x].tolist(), BLUE)
                self.assert_points(blocked, GOLDEN["happy"])

    def test_grounded_clip_decides_height_before_gaze(self):
        doc = self.face(lookAt={"target": [4, 1.1 - 0.15, 4]})
        grounded = self.load(doc)
        model = grounded.node_models["face"]
        calls = []

        class Lifted:
            ground = True

            def at(self, time, loop):
                calls.append((time, loop))
                return model.world, 0.25

        grounded.clips["face"] = [({"start": 0, "end": 1}, Lifted())]
        inputs = grounded.frame_inputs(0)
        expr = grounded.expression_inputs("face", 0, inputs[2])
        batches, pose, offset = grounded.actor("face", (0, 0.0), expr, inputs[3]["face"])
        # 肌の下端は高さ0.4。持ち上げ0.25との差で、モデル全体が0.15下がる。
        self.assertAlmostEqual(offset, -0.15)
        self.assertEqual(calls, [(0.0, False)])
        left, _ = self.pupils(pose)
        np.testing.assert_allclose(
            left, [0.3 + 0.25, 1.1, 0.5 * math.cos(math.radians(30))], atol=1e-9
        )
        np.testing.assert_allclose(batches[0].pos[:, 0].mean(), 0.3 + 0.25)


class GoldenTests(Fixture):
    def test_major_presets_match_analytic_pixels(self):
        for version in ("1.0", "0.x"):
            doc = self.face(version)
            rest = self.load(doc).frame(0)
            self.assert_points(rest, REST)
            for name, changed in GOLDEN.items():
                with self.subTest(version=version, name=name):
                    doc["nodes"]["face"]["expressions"] = {name: 1}
                    rgb = self.load(doc).frame(0)
                    self.assert_points(rgb, REST | changed)
                    self.assertEqual(not changed, np.array_equal(rgb, rest))

    def test_partial_weights_binary_threshold_and_mixed_tracks(self):
        half_red = [255, 188, 188]
        for version in ("1.0", "0.x"):
            with self.subTest(version=version):
                doc = self.face(version)
                node = doc["nodes"]["face"]
                # 口の下端は-0.35から-0.45へ、上端は-0.3から-0.25へ動く。
                # 頬は白と赤の中間で、sRGBでは188になる。
                node["expressions"] = {"aa": 0.5, "happy": 0.5, "relaxed": 0.5}
                rgb = self.load(doc).frame(0)
                expected = REST | {
                    OPEN_AT: RED,
                    (0, -0.27, 0.05): RED,
                    (0, -0.22, 0.05): WHITE,
                    CHEEK_AT: half_red,
                }
                del expected[SMILE_AT]
                if version == "1.0":
                    # happyのoverrideMouthがblendなので、aaは0.25まで弱まる。
                    expected[OPEN_AT] = WHITE
                    expected[(0, -0.38, 0.05)] = RED
                self.assert_points(rgb, expected)
                # まぶたは半分の位置でも肌より手前に出るが、瞳には届かない。
                node["expressions"] = {"blink": 0.5, "relaxed": 0.51}
                rgb = self.load(doc).frame(0)
                self.assert_points(
                    rgb, REST | {(0.4, 0.2, 0.25): GREEN, MOUTH_AT: CYAN}
                )
                node["expressions"] = {"happy": 1, "blink": 1, "surprised": 1}
                rgb = self.load(doc).frame(0)
                expected = REST | GOLDEN["happy"] | GOLDEN["surprised"]
                if version == "0.x":
                    expected |= GOLDEN["blink"]
                self.assert_points(rgb, expected)

    def test_custom_texture_scale_and_emission_blend(self):
        doc = self.face(expressions={"zoom": 1, "angry": 0.5, "sad": 1})
        rgb = self.load(doc).frame(0)
        self.assert_points(rgb, {BADGE_AT: BLUE, BROW_AT: [188, 0, 0]} | GOLDEN["sad"])
        # 陰色はMToonの陰側にだけ現れる。裏から照らして顎の色が変わることを見る。
        doc["light"] = {"ambient": 0.2, "diffuse": 1, "direction": [0, 0, -1]}
        chin = pixel(0.45, 0.45, 0.05)
        shaded = self.load(doc).frame(0)[chin[1], chin[0]].tolist()
        doc["nodes"]["face"]["expressions"] = {"zoom": 1, "angry": 0.5}
        plain = self.load(doc).frame(0)[chin[1], chin[0]].tolist()
        self.assertEqual(plain[0], plain[2])
        self.assertLess(shaded[0], shaded[1])
        self.assertLess(shaded[1], shaded[2])

    def test_embedded_animation_weights_are_the_base(self):
        for version in ("1.0", "0.x"):
            with self.subTest(version=version):
                doc = self.face(version, frames=25, expressions={"aa": 0.25, "blinkLeft": 1})
                doc["nodes"]["face"]["clips"] = [{"gltf": "nod", "start": 0, "end": 25}]
                doc["nodes"]["face"]["lookAt"] = {"target": "camera"}
                del doc["shots"][0]["subjects"]
                animated = self.load(doc)
                inputs = animated.frame_inputs(24)
                expr = animated.expression_inputs("face", 24, inputs[2])
                batches, pose, _ = animated.actor(
                    "face", inputs[5]["face"], expr, inputs[3]["face"]
                )
                # 1秒後のアニメは口を0.5開く。aaの0.25が加わり、下端は-0.35-0.2×0.75。
                mouth = batches[4].pos
                self.assertAlmostEqual(mouth[:, 1].min(), 1 - 0.35 - 0.15, places=6)
                lids = batches[3].pos
                turned = np.linalg.inv(pose[HEAD]) @ np.c_[lids, np.ones(8)].T
                np.testing.assert_allclose(
                    np.sort(turned[2] * self.front), [-0.1] * 4 + [0.6] * 4, atol=1e-6
                )
                # 頭が左へ30度回ると、正面のカメラは頭から見て右30度。左目は内向きに20×30/45度。
                eye = np.linalg.inv(pose[HEAD]) @ pose[EYE_L]
                angle = math.degrees(math.atan2(eye[0, 2], eye[2, 2]))
                self.assertAlmostEqual(angle, -20 * 30 / 45, delta=0.5)


class SceneContractTests(Fixture):
    def test_mtoon_opt_in_changes_frame_cache_key(self):
        doc = self.face()
        basic = FrameKeys(self.load(doc), "test").key(0)
        doc["mtoon"] = True
        full = FrameKeys(self.load(doc), "test").key(0)
        self.assertNotEqual(full, basic)

    def test_invalid_tracks_are_reported_with_their_path(self):
        cases = [
            ({"expressions": {"wink": 1}}, "$.nodes.face.expressions.wink"),
            ({"expressions": {"aa": 1.5}}, "$.nodes.face.expressions.aa"),
            ({"expressions": {}}, "$.nodes.face.expressions"),
            (
                {"expressions": {"aa": {"keys": [{"frame": 4, "value": 1}]}}},
                "$.nodes.face.expressions.aa",
            ),
            (
                {
                    "expressions": {
                        "aa": {
                            "keys": [{"frame": 0, "value": 1}],
                            "interpolation": "CUBICSPLINE",
                        }
                    }
                },
                "$.nodes.face.expressions.aa",
            ),
            ({"lookAt": {"target": "left"}}, "$.nodes.face.lookAt.target"),
            ({"lookAt": {}}, "$.nodes.face.lookAt"),
        ]
        for node, path in cases:
            with self.subTest(node=node):
                with self.assertRaises(SceneError) as err:
                    self.load(self.face(frames=4, **node))
                self.assertEqual(err.exception.path, path)
        doc = self.face()
        doc["nodes"]["ball"] = {"shape": "sphere", "expressions": {"aa": 1}}
        with self.assertRaisesRegex(SceneError, "モデルが必要"):
            self.load(doc)
        path = self.model()
        model = Model(path)
        del model.doc["extensions"]
        doc = self.face()
        plain = self.load(doc)
        plain.node_models["face"] = model
        with self.assertRaisesRegex(SceneError, "視線定義"):
            plain.bind_expressions("face", {"lookAt": {"target": "camera"}}, "$.nodes.face")
        with self.assertRaisesRegex(SceneError, "モデルにないExpression"):
            plain.bind_expressions("face", {"expressions": {"aa": 1}}, "$.nodes.face")

    def test_zero_weights_keep_the_existing_path_bit_identical(self):
        plain = self.load(self.face()).frame(0)
        idle = self.load(self.face(expressions={"happy": 0, "blink": 0}))
        np.testing.assert_array_equal(idle.frame(0), plain)
        model = idle.node_models["face"]
        self.assertIn(model, idle.static)
        self.assertIsNone(self.load(self.face()).expression_inputs("face", 0, {}))


def animated(fixture, version, look, frames=12):
    doc = fixture.face(version, look, frames)
    f = fixture.front
    _, track = blink.generate(frames, 24, 3, meanInterval=0.2, minInterval=0.1)
    doc["nodes"]["face"].update(
        translation={
            "keys": [
                {"frame": 0, "value": [-0.1, 0, 0]},
                {"frame": frames - 1, "value": [0.1, 0, 0]},
            ]
        },
        expressions={
            "blink": track,
            "happy": {"keys": [{"frame": 2, "value": 0}, {"frame": 9, "value": 1}]},
            "aa": {
                "keys": [
                    {"frame": 0, "value": 0},
                    {"frame": 3, "value": 1},
                    {"frame": 6, "value": 0.2},
                ],
                "interpolation": "STEP",
            },
            "surprised": 0.4,
        },
        lookAt={"target": "camera"},
    )
    doc["cameras"]["front"]["eye"] = {
        "keys": [
            {"frame": 0, "value": [-2 * f, 1, 4 * f]},
            {"frame": frames - 1, "value": [2 * f, 1.6, 4 * f]},
        ]
    }
    doc["cameras"]["side"] = {"eye": [1.5 * f, 0.8, 4 * f], "target": [0, 1, 0], "fov": 25}
    doc["shots"].append({"start": 7, "camera": "side", "subjects": ["face"]})
    return doc


class PurityTests(Fixture):
    def test_single_frame_and_sequential_rgb_sha256_match(self):
        for version, look in VARIANTS:
            with self.subTest(version=version, look=look):
                doc = animated(self, version, look)
                frames = doc["frames"]
                sequential = self.load(doc)
                expected = [
                    hashlib.sha256(sequential.frame(i)).hexdigest() for i in range(frames)
                ]
                self.assertGreater(len(set(expected)), frames // 2)
                # 1コマごとに読み直し、順序も入れ替える。前のコマの状態には依存しない。
                for i in (7, 0, 11, 3, 8, 5, 1, 10, 2, 9, 4, 6):
                    single = hashlib.sha256(self.load(doc).frame(i)).hexdigest()
                    self.assertEqual(single, expected[i], i)
                parallel = self.load(doc)
                parallel.prepare_parallel()
                with ThreadPoolExecutor(max_workers=4) as pool:
                    threaded = list(
                        pool.map(
                            lambda i: hashlib.sha256(parallel.frame(i)).hexdigest(),
                            reversed(range(frames)),
                        )
                    )
                self.assertEqual(threaded[::-1], expected)
                with FrameCache(self.root / f"{version}-{look}.db", self.load(doc)) as cache:
                    for _ in range(2):
                        cached = [
                            hashlib.sha256(cache.fetch(i)).hexdigest() for i in range(frames)
                        ]
                        self.assertEqual(cached, expected)
                    self.assertEqual(cache.stats()["reusable"], frames)

    def test_sequence_reuses_scene_ranges_out_of_order(self):
        doc = animated(self, "1.0", "bone")
        child = self.load(doc)
        expected = [hashlib.sha256(child.frame(i)).hexdigest() for i in range(12)]
        path = self.root / "sequence.json"
        path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "sequence": [
                        {"scene": "scene.json", "in": 6, "out": 11},
                        {"scene": "scene.json", "in": 0, "out": 8},
                    ],
                }
            )
        )
        joined = open_project(path)
        order = [*range(6, 11), *range(8)]
        with FrameCache(self.root / "sequence.db", joined) as cache:
            for i in reversed(range(joined.frames)):
                digest = hashlib.sha256(cache.fetch(i)).hexdigest()
                self.assertEqual(digest, expected[order[i]], i)
            # 6と7は両方の区間に現れるので、2回目は描かずに使い回す。
            self.assertEqual(cache.stats()["requires_render"], 11)

    def test_cache_rerenders_only_frames_whose_evaluated_value_changed(self):
        doc = self.face(frames=6, expressions={"aa": 0.5})
        # コマごとに位置を変え、同じ内容のコマをキャッシュが使い回さないようにする。
        doc["nodes"]["face"]["translation"] = {
            "keys": [{"frame": 0, "value": [0, 0, 0]}, {"frame": 5, "value": [0.05, 0, 0]}]
        }
        doc["nodes"]["face"]["expressions"]["blink"] = {
            "keys": [
                {"frame": 2, "value": 0},
                {"frame": 3, "value": 1},
                {"frame": 4, "value": 0},
            ]
        }
        db = self.root / "cache.db"

        def ranges(changed, readonly=True):
            with FrameCache(db, self.load(changed), readonly=readonly) as cache:
                for i in range(6):
                    cache.fetch(i)
                return cache.stats()["render_ranges"]

        self.assertEqual(ranges(doc, readonly=False), [[0, 6]])
        self.assertEqual(ranges(doc), [])
        edited = copy.deepcopy(doc)
        edited["nodes"]["face"]["expressions"]["blink"]["keys"][1]["value"] = 0.5
        self.assertEqual(ranges(edited), [[3, 4]])
        # キーを足しても、評価した値が変わらないコマは描き直さない。
        edited = copy.deepcopy(doc)
        edited["nodes"]["face"]["expressions"]["blink"]["keys"].append(
            {"frame": 5, "value": 1}
        )
        self.assertEqual(ranges(edited), [[5, 6]])
        edited = copy.deepcopy(doc)
        edited["nodes"]["face"]["lookAt"] = {
            "target": {
                "keys": [
                    {"frame": 0, "value": [0, 1.1, 4]},
                    {"frame": 1, "value": [0, 1.1, 4]},
                    {"frame": 2, "value": [3, 1.1, 4]},
                ],
                "interpolation": "STEP",
            }
        }
        self.assertEqual(ranges(edited, readonly=False), [[0, 6]])
        edited["nodes"]["face"]["lookAt"]["target"]["keys"][2]["value"] = [-3, 1.1, 4]
        self.assertEqual(ranges(edited), [[2, 6]])
        edited["nodes"]["face"]["lookAt"] = {"target": "camera"}
        edited["cameras"]["front"]["eye"] = [0, 1.1, 4]
        self.assertEqual(ranges(edited), [[0, 6]])


class BlinkTests(Fixture):
    def test_seeded_track_is_reproducible_and_natural(self):
        blinks, track = blink.generate(240, 24, 7)
        # seed 7・240コマ・24fpsの系列。乱数の組み立てを変えるとここが変わる。
        self.assertEqual(blinks, [[28, 34], [89, 95], [98, 104]])
        self.assertEqual(
            track["keys"][:4],
            [
                {"frame": 28, "value": 0},
                {"frame": 30, "value": 1},
                {"frame": 31, "value": 1},
                {"frame": 34, "value": 0},
            ],
        )
        self.assertEqual(blink.generate(240, 24, 7), (blinks, track))
        self.assertNotEqual(blink.generate(240, 24, 8)[0], blinks)
        for seed in range(40):
            for fps in (12, 24, 30, 60):
                frames = 40 * fps
                spans, track = blink.generate(frames, fps, seed)
                keys = track["keys"]
                order = [k["frame"] for k in keys]
                self.assertEqual(order, sorted(set(order)))
                self.assertLess(order[-1], frames)
                self.assertLessEqual({k["value"] for k in keys}, {0, 1})
                self.assertEqual((keys[0]["value"], keys[-1]["value"]), (0, 0))
                # 40秒なら平均3.6秒間隔で数回は瞬く。1回は0.1〜0.4秒程度で終わる。
                self.assertGreater(len(spans), 3)
                for start, end in spans:
                    self.assertGreaterEqual(end - start, 2)
                    self.assertLessEqual((end - start) / fps, 0.45)
                gaps = [b[0] - a[1] for a, b in zip(spans, spans[1:], strict=False)]
                self.assertGreaterEqual(min(gaps), 1)
                self.assertLessEqual(max(gaps) / fps, 9.0 + 1 / fps)
                long_gaps = [g for g in gaps if g / fps > 0.25]
                self.assertGreaterEqual(min(long_gaps) / fps, 1.2 - 1 / fps)
        self.assertEqual(
            blink.generate(3, 24, 1)[1], {"keys": [{"frame": 0, "value": 0}], "interpolation": "LINEAR"}
        )
        for rate in (0, 1):
            spans, _ = blink.generate(480, 24, 5, doubleRate=rate)
            gaps = [b[0] - a[1] for a, b in zip(spans, spans[1:])]
            self.assertTrue(gaps)
            self.assertEqual(any(gap < 24 for gap in gaps), bool(rate))
        for bad in (
            {"frames": 0},
            {"fps": 0},
            {"seed": 1.5},
            {"meanInterval": 0.5},
            {"doubleRate": 2},
            {"speed": 1},
        ):
            args = {"frames": 240, "fps": 24, "seed": 1} | bad
            with self.subTest(bad=bad), self.assertRaises(SceneError):
                blink.generate(**args)

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "cli.py"), *map(str, args)],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_cli_writes_track_into_scene_and_frame_matches_render(self):
        doc = animated(self, "1.0", "bone", frames=48)
        del doc["nodes"]["face"]["expressions"]["blink"]
        source = self.root / "scene.json"
        source.write_text(json.dumps(doc))
        before = source.read_bytes()
        output_dir = self.root / "out"
        output_dir.mkdir()
        out = output_dir / "blinking.json"
        made = self.cli(
            "blink", "--scene", source, "--node", "face", "--seed", 11, "--out", out,
            "--mean-interval", 0.5, "--min-interval", 0.2,
        )
        self.assertEqual(made.returncode, 0, made.stderr)
        info = json.loads(made.stdout)
        self.assertGreater(info["blinks"], 1)
        self.assertEqual(source.read_bytes(), before)
        written = json.loads(out.read_text())
        _, track = blink.generate(48, 24, 11, meanInterval=0.5, minInterval=0.2)
        self.assertEqual(written["nodes"]["face"]["expressions"]["blink"], track)
        self.assertEqual(
            written["nodes"]["face"]["expressions"]["happy"],
            doc["nodes"]["face"]["expressions"]["happy"],
        )
        again = output_dir / "again.json"
        self.cli(
            "blink", "--scene", source, "--node", "face", "--seed", 11, "--out", again,
            "--mean-interval", 0.5, "--min-interval", 0.2,
        )
        self.assertEqual(again.read_bytes(), out.read_bytes())
        manifest = self.root / "movie.json"
        rendered = self.cli(
            "render", out, "--out", self.root / "movie.mp4", "--manifest", manifest
        )
        self.assertEqual(rendered.returncode, 0, rendered.stderr)
        hashes = json.loads(manifest.read_text())["rgb_sha256"]
        self.assertEqual(len(hashes), 48)
        closed = track["keys"][1]["frame"]
        for i in (0, closed, 23, 47):
            single = self.cli("frame", out, "--frame", i, "--out", self.root / "f.png")
            self.assertEqual(single.returncode, 0, single.stderr)
            self.assertEqual(json.loads(single.stdout)["rgb_sha256"], hashes[i], i)
        self.assertNotEqual(hashes[closed], hashes[max(0, track["keys"][0]["frame"] - 1)])

    def test_cli_standalone_track_and_errors(self):
        out = self.root / "blink.json"
        made = self.cli("blink", "--seed", 7, "--frames", 240, "--fps", 24, "--out", out)
        self.assertEqual(made.returncode, 0, made.stderr)
        written = json.loads(out.read_text())
        self.assertEqual(written["blinks"], [[28, 34], [89, 95], [98, 104]])
        self.assertEqual(written["track"], blink.generate(240, 24, 7)[1])
        self.assertEqual((written["seed"], written["expression"]), (7, "blink"))
        source = self.root / "scene.json"
        source.write_text(json.dumps(self.face(frames=48)))
        for args in (
            ["--seed", 1, "--out", out],
            ["--seed", 1, "--frames", 10, "--fps", 24, "--out", self.root / "blink.txt"],
            ["--seed", 1, "--scene", source, "--out", out],
            ["--seed", 1, "--scene", source, "--node", "absent", "--out", out],
            ["--seed", 1, "--scene", source, "--node", "face", "--out", source],
            ["--seed", 1, "--frames", 10, "--fps", 24, "--mean-interval", 0.1, "--out", out],
        ):
            failed = self.cli("blink", *args)
            self.assertEqual(failed.returncode, 2, args)
            self.assertFalse(json.loads(failed.stderr)["ok"])
        ok = self.cli("check", "--require", "vrm_expressions,look_at,auto_blink")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        inspected = self.cli("inspect", self.root / "face-1.0-bone.vrm")
        self.assertEqual(inspected.returncode, 0, inspected.stderr)
        details = json.loads(inspected.stdout)
        self.assertEqual((details["vrm"], details["lookAt"]), ("1.0", "bone"))
        self.assertIn("happy", details["expressions"])


if __name__ == "__main__":
    unittest.main()
