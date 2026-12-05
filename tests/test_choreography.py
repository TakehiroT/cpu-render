"""合成ベイクの検査。小さなバインド骨格とモーションをこのテスト内で生成する。"""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from animation import slerp
from choreography import quaternion, upper_weight
from frame_cache import FrameKeys
from gltf import Model, local_matrix
from motion import HumanoidAnimation, Retarget, axis_rotation, humanoid_mapping, rotation_basis
from scene import Scene

ROOT = Path(__file__).resolve().parents[1]
# 左右の膝は少し前に曲げ、接地したまま骨盤を動かす余地を持たせる。
RIG = [
    ("hips", None, (0, 0.79, 0)),
    ("spine", "hips", (0, 0.1, 0)),
    ("chest", "spine", (0, 0.15, 0)),
    ("head", "chest", (0, 0.2, 0)),
    *[
        (side + part, parent, xyz)
        for side, x in (("left", 0.12), ("right", -0.12))
        for part, parent, xyz in (
            ("UpperLeg", "hips", (x, 0, 0)),
            ("LowerLeg", side + "UpperLeg", (0, -0.37, 0.09)),
            ("Foot", side + "LowerLeg", (0, -0.34, -0.09)),
            ("Toes", side + "Foot", (0, -0.04, 0.12)),
        )
    ],
]


def write_motion_model(path, angle, *, duration=1., root_wrapper=False, hips_name=None, hips_scale=None):
    nodes, bones, blocks, views, accessors = [], {}, [], [], []
    for name, parent, translation in RIG:
        if parent:
            nodes[bones[parent]["node"]].setdefault("children", []).append(len(nodes))
        bones[name] = {"node": len(nodes)}
        nodes.append({"name": name, "translation": translation})
    nodes[bones["head"]["node"]]["mesh"] = 0

    def accessor(data, kind):
        values = np.asarray(data, "<f4")
        views.append(
            {
                "buffer": 0,
                "byteOffset": sum(map(len, blocks)),
                "byteLength": values.nbytes,
            }
        )
        blocks.append(values.tobytes())
        accessors.append(
            {
                "bufferView": len(views) - 1,
                "componentType": 5126,
                "type": kind,
                "count": len(values),
            }
        )
        return len(accessors) - 1

    points = accessor([[-0.1, 0, 0], [0.1, 0, 0], [0, 0.2, 0]], "VEC3")
    times = accessor([0.0, duration], "SCALAR")
    rotations = accessor(
        [[0, 0, 0, 1], [0, 0, np.sin(angle / 2), np.cos(angle / 2)]], "VEC4"
    )
    hips = accessor([[0, 0.79, 0], [0.02, 0.79, 0]], "VEC3")
    doc = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "extensions": {"VRMC_vrm": {"humanoid": {"humanBones": bones}}},
        "animations": [
            {
                "name": "Move",
                "samplers": [
                    {"input": times, "output": rotations},
                    {"input": times, "output": hips},
                ],
                "channels": [
                    {"sampler": 0, "target": {"node": 1, "path": "rotation"}},
                    {"sampler": 1, "target": {"node": 0, "path": "translation"}},
                ],
            }
        ],
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": points}, "material": 0}]}
        ],
        "materials": [{"doubleSided": True}],
        "bufferViews": views,
        "accessors": accessors,
        "buffers": [{"byteLength": sum(map(len, blocks))}],
    }
    if hips_name is not None:
        nodes[0]["name"] = hips_name
    if hips_scale is not None:
        nodes[0]["scale"] = hips_scale
    if root_wrapper:
        doc["scenes"][0]["nodes"] = [len(nodes)]
        nodes.append({"name": "RigRoot", "children": [0]})
    data = b"".join(blocks)
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(
        struct.pack(
            "<4sIII4s", b"glTF", 2, 28 + len(text) + len(data), len(text), b"JSON"
        )
        + text
        + struct.pack("<I4s", len(data), b"BIN\0")
        + data
    )


class ChoreographyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        write_motion_model(self.folder / "actor.glb", 0.6)
        write_motion_model(self.folder / "gesture.glb", -0.8)
        self.path = self.folder / "scene.json"
        scene = {
            "version": 1,
            "frames": 24,
            "fps": 24,
            "resolution": [64, 64],
            "samples": 1,
            "nodes": {"dancer": {"model": "actor.glb", "choreo": "dance.json"}},
            "cameras": {"front": {"eye": [0, 1, 2], "target": [0, 1, 0], "fov": 40}},
            "shots": [{"start": 0, "camera": "front"}],
            "timeline": {"tempo": {"bpm": 120}, "tracks": []},
        }
        self.path.write_text(json.dumps(scene))
        self.doc = {
            "version": 1,
            "sources": {
                n: {"file": n + ".glb", "animation": "Move"}
                for n in ("actor", "gesture")
            },
            "base": [{"source": "actor", "start": "1:1", "end": "1:3"}],
            "upper": [{"source": "gesture", "start": 6, "end": 16}],
            "footLock": {"maxSpeed": 0.3},
        }
        self.write()

    def write(self):
        (self.folder / "dance.json").write_text(json.dumps(self.doc))

    def bake(self, name):
        scene = Scene(self.path, bakes=self.folder / name)
        motion = scene.choreos["dancer"]
        self.assertEqual(motion.bake()["status"], "baked")
        return scene, motion

    def test_subframes_keep_mirrored_rest_pose_and_signed_scale(self):
        self.doc["base"][0].update(start=0, end=4)
        self.doc["upper"] = []
        self.doc.pop("footLock")
        for axis in range(3):
            with self.subTest(axis=axis):
                scale = [2.0, 3.0, 4.0]
                scale[axis] *= -1
                write_motion_model(self.folder / "actor.glb", 0.3, hips_scale=scale)
                self.write()
                scene, motion = self.bake("negative-rest-" + str(axis))
                hips = motion.skeleton.bones["hips"]
                expected = scene.node_models["dancer"].world[hips]
                for frame in (10, 10.25, 10.5, 10.75, 11):
                    actual = motion.pose(frame)[hips]
                    np.testing.assert_allclose(actual, expected, atol=1e-14)
                    self.assertLess(np.linalg.det(actual[:3, :3]), 0)
                    np.testing.assert_allclose(
                        np.linalg.norm(actual[:3, :3], axis=0),
                        np.abs(scale),
                        atol=1e-14,
                    )
                # 同じ鏡映を持つ回転間でも、最短弧と符号付き拡大率を両立する。
                sk = motion.skeleton
                a = motion.pose(10)
                turn = np.eye(4)
                turn[:3, :3] = axis_rotation("Z", np.pi / 2)
                b = {i: turn @ matrix for i, matrix in a.items()}
                midpoint = sk.blend(a, b, lambda name: 0.5)
                expected_rotation = axis_rotation("Z", np.pi / 4) @ expected[:3, :3]
                np.testing.assert_allclose(
                    midpoint[hips][:3, :3], expected_rotation, atol=1e-14
                )

    def test_rotation_basis_can_preserve_reflection_for_axis_conversion(self):
        rotation = axis_rotation("Y", 0.31)
        for axis in range(3):
            scale = [2.0, 3.0, 4.0]
            scale[axis] *= -1
            matrix = np.eye(4)
            matrix[:3, :3] = rotation @ np.diag(scale)
            reflected = rotation_basis(matrix, preserve_reflection=True)
            expected = rotation @ np.diag(np.sign(scale))
            np.testing.assert_allclose(reflected, expected, atol=1e-14)
            np.testing.assert_allclose(reflected.T @ reflected, np.eye(3), atol=1e-14)
            self.assertAlmostEqual(np.linalg.det(reflected), -1.0, places=12)
            self.assertAlmostEqual(
                np.linalg.det(rotation_basis(matrix)), 1.0, places=12
            )

    def test_negative_scale_glb_retarget_keeps_rotation_continuous(self):
        self.doc["upper"] = []
        self.doc.pop("footLock")
        for axis in range(3):
            with self.subTest(axis=axis):
                path = self.folder / "mirrored.glb"
                write_motion_model(path, 0.3, root_wrapper=True)
                raw = path.read_bytes()
                length = struct.unpack_from("<I", raw, 12)[0]
                doc = json.loads(raw[20 : 20 + length])
                binary = raw[28 + length :]
                scale = [1, 1, 1]
                scale[axis] = -1
                doc["nodes"][-1]["scale"] = scale
                text = json.dumps(doc).encode()
                text += b" " * (-len(text) % 4)
                path.write_bytes(
                    struct.pack(
                        "<4sIII4s",
                        b"glTF",
                        2,
                        28 + len(text) + len(binary),
                        len(text),
                        b"JSON",
                    )
                    + text
                    + struct.pack("<I4s", len(binary), b"BIN\0")
                    + binary
                )
                self.doc["sources"]["actor"]["file"] = "mirrored.glb"
                self.write()
                _, motion = self.bake("mirror-" + str(axis))
                node = motion.skeleton.bones["spine"]
                bases = [
                    rotation_basis(motion.skeleton.local(motion.pose(f), node))
                    for f in range(24)
                ]
                turns = [
                    np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))
                    for a, b in zip(bases, bases[1:])
                ]
                np.testing.assert_allclose(turns, np.degrees(0.3 / 24), atol=1e-5)

    def test_positive_scale_and_shear_keep_existing_rotation_result(self):
        rotation = axis_rotation("Z", 0.27)
        for transform in (
            np.diag([1.0, 2.0, 3.0]),
            np.array([[1.0, 0.2, 0], [0, 2.0, 0.1], [0, 0, 3.0]]),
        ):
            matrix = np.eye(4)
            matrix[:3, :3] = rotation @ transform
            normalized = matrix[:3, :3] / np.linalg.norm(matrix[:3, :3], axis=0)
            if np.allclose(normalized.T @ normalized, np.eye(3), atol=1e-12, rtol=0):
                expected = normalized
            else:
                u, _, vt = np.linalg.svd(matrix[:3, :3])
                expected = u @ vt
            np.testing.assert_array_equal(rotation_basis(matrix), expected)

    def test_determinism_mask_and_partial_invalidation(self):
        scene, m = self.bake("one")
        other, second = self.bake("two")
        self.assertEqual(m.path.read_bytes(), second.path.read_bytes())
        for frame in (23, 0, 10):
            np.testing.assert_array_equal(scene.frame(frame), other.frame(frame))
        keys = FrameKeys(scene, "engine")
        self.doc["upper"][0]["end"] = 19
        self.write()
        new, _ = self.bake("one")
        after = FrameKeys(new, "engine")
        changed = [f for f in range(24) if keys.key(f) != after.key(f)]
        self.assertEqual(changed, list(range(7, 19)))
        self.assertEqual(
            [
                upper_weight(k)
                for k in ("hips", "spine", "chest", "upperChest", "leftHand")
            ],
            [0, 0.3, 0.7, 1, 1],
        )
        # マスクの腰・左右脚は元の下半身ベースのまま、胸から上は別ポーズになる。
        self.doc["upper"] = []
        self.write()
        _, base = self.bake("plain")
        for name in ("hips", "leftFoot", "rightToes"):
            node = m.skeleton.bones[name]
            np.testing.assert_allclose(
                m.pose(12)[node], base.pose(12)[node], atol=1e-12
            )
        node = m.skeleton.bones["spine"]
        self.assertFalse(np.allclose(m.pose(12)[node], base.pose(12)[node]))

    def test_foot_contact_and_two_bone_lengths(self):
        _, m = self.bake("ik")
        self.assertTrue(all(m.contacts(f)["left"] for f in range(24)))
        toe = m.skeleton.bones["leftToes"]
        positions = np.array([m.pose(f)[toe][:3, 3] for f in range(24)])
        self.assertLess(np.linalg.norm(positions - positions[0], axis=1).max(), 0.00001)
        self.doc.pop("footLock")
        self.write()
        _, free = self.bake("free")
        self.assertGreater(
            np.linalg.norm(free.pose(23)[toe][:3, 3] - free.pose(0)[toe][:3, 3]), 0.01
        )
        hip, knee, foot = [
            m.skeleton.bones["left" + n] for n in ("UpperLeg", "LowerLeg", "Foot")
        ]
        for a, b in ((hip, knee), (knee, foot)):
            distance = lambda w: np.linalg.norm(w[a][:3, 3] - w[b][:3, 3])
            self.assertAlmostEqual(
                distance(m.pose(23)), distance(free.pose(23)), places=10
            )

    def test_invalid_scripts_report_status_two(self):
        for field, value in (
            ("source", "missing"),
            ("start", "2:9"),
            ("end", 30),
            ("crossfadeBeats", 1),
        ):
            with self.subTest(field=field):
                entry = self.doc["base"][0]
                before = entry.copy()
                entry[field] = value
                self.write()
                p = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "cli.py"),
                        "check",
                        "--no-build",
                        str(self.path),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(p.returncode, 2)
                self.assertIn("base", json.loads(p.stderr)["path"])
                self.doc["base"][0] = before

    def test_duplicate_unmapped_gltf_props_are_allowed(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from motion import HumanoidAnimation

        model = SimpleNamespace(
            doc={"nodes": [{"name": n} for n in ("hips", "Prop", "Prop")]},
            world={i: np.eye(4) for i in range(3)}, source_hash="example")
        with patch("animation.Animation", return_value=SimpleNamespace(duration=1)):
            clip = HumanoidAnimation(model, "Move", 24)
        clip.validate_mapping({"hips": "hips"})
        with self.assertRaisesRegex(ValueError, "Prop"):
            clip.validate_mapping({"hips": "Prop"})

    def test_fps_change_invalidates_pose_bake_at_unchanged_beat_positions(self):
        self.doc.pop("footLock")
        self.doc["upper"] = []
        self.doc["sources"]["actor"]["lastFrame"] = 13
        self.write()
        first, original = self.bake("shared")
        scene = json.loads(self.path.read_bytes())
        scene["fps"] = 48
        scene["timeline"]["tempo"]["bpm"] = 240
        self.path.write_text(json.dumps(scene))
        second, updated = self.bake("shared")
        self.assertEqual(original.beats, updated.beats)
        self.assertNotEqual(original.key, updated.key)
        spine = updated.skeleton.bones["spine"]
        self.assertGreater(np.linalg.norm(original.pose(12)[spine]-updated.pose(12)[spine]), .01)
        reopened = Scene(self.path, bakes=self.folder/"shared").choreos["dancer"]
        self.assertEqual(reopened.bake()["status"], "reused")

    def test_tempo_crossfade_compares_unrounded_music_positions(self):
        self.doc.pop("footLock")
        self.doc["upper"] = []
        self.doc["base"] = [
            {"source":"actor", "start":"1:1", "end":"2:2.12"},
            {"source":"gesture", "start":"1:2", "end":"3:1", "crossfadeBeats":4.12},
        ]
        self.write()
        scene = json.loads(self.path.read_bytes())
        scene["frames"] = 60
        scene["timeline"]["tempo"] = {"bpm":120,"changes":[{"at":"1:3","bpm":360}]}
        self.path.write_text(json.dumps(scene))
        _, motion = self.bake("tempo")
        self.assertEqual(motion.tracks["base"][0][1], 36)
        self.assertEqual(motion.tracks["base"][1][0], 12)

    def test_gltf_clip_uses_exact_trimmed_duration(self):
        write_motion_model(self.folder/"gesture.glb", -.8, duration=.4)
        self.doc.pop("footLock")
        self.doc["upper"] = []
        self.doc["sources"]["gesture"].update(firstFrame=4, lastFrame=11)
        self.doc["base"] = [{"source":"gesture", "start":0, "end":24}]
        self.write()
        scene = Scene(self.path)
        motion = scene.choreos["dancer"]
        clip = motion.sources["gesture"]
        duration = clip.bvh.animation.duration - 3/24
        expected, _ = clip.at(duration/2, False)
        actual = motion.sampled(motion.tracks["base"][0], 12)
        for bone in actual:
            np.testing.assert_allclose(actual[bone], expected[bone], atol=1e-12)

    def test_crossfade_keeps_root_offset_below_nonhumanoid_parent(self):
        write_motion_model(self.folder/"actor.glb", .6, root_wrapper=True)
        self.doc.pop("footLock")
        self.doc["upper"] = []
        self.doc["base"] = [
            {"source":"actor", "start":0, "end":16},
            {"source":"gesture", "start":8, "end":24, "crossfadeBeats":2/3},
        ]
        self.write()
        _, motion = self.bake("crossfade")
        hip = motion.skeleton.bones["hips"]
        positions = np.array([motion.pose(f)[hip][0,3] for f in range(24)])
        np.testing.assert_allclose(positions, np.arange(24)*.02/16, atol=1e-9)
        self.assertLess(abs(positions[16]-positions[15]), .002)

    def test_vrm_aliases_prefer_declared_nodes_and_allow_explicit_raw_names(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        model = SimpleNamespace(
            doc={"nodes":[{"name":"Pelvis_CTRL"},{"name":"hips"},{"name":"Prop"},{"name":"Prop"}],
                 "extensions":{"VRMC_vrm":{"humanoid":{"humanBones":{"hips":{"node":0}}}}}},
            world={i:np.eye(4) for i in range(4)}, source_hash="example")
        animation = SimpleNamespace(duration=1., at=lambda t:(model.world,None))
        with patch("animation.Animation", return_value=animation):
            clip = HumanoidAnimation(model,"Move",24)
        self.assertEqual(humanoid_mapping(clip.mapping_names,["hips"]), {"hips":"hips"})
        for name in ("hips","Pelvis_CTRL"):
            clip.validate_mapping({"hips":name})
            self.assertIs(clip.bind_pose()[name], model.world[0])
            self.assertIs(clip.pose(0)[name], model.world[0])
        with self.assertRaisesRegex(ValueError,"同じノード"):
            clip.validate_mapping({"hips":"hips","spine":"Pelvis_CTRL"})
        with self.assertRaisesRegex(ValueError,"Prop"):
            clip.validate_mapping({"hips":"Prop"})
        write_motion_model(self.folder/"gesture.glb", -.8, hips_name="Pelvis_CTRL")
        self.doc["sources"]["gesture"]["mapping"] = {
            name:("Pelvis_CTRL" if name=="hips" else name) for name,_,_ in RIG
        }
        self.write()
        scene, motion = self.bake("explicit-name")
        self.assertEqual(motion.sources["gesture"].mapping["hips"],"Pelvis_CTRL")
        self.assertTrue(np.isfinite(scene.frame(12)).all())

    def test_auto_mapping_ignores_raw_aliases_of_declared_vrm_bones(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        model = SimpleNamespace(
            doc={"nodes":[{"name":"CC_Base_Spine02"}],
                 "extensions":{"VRMC_vrm":{"humanoid":{"humanBones":{"chest":{"node":0}}}}}},
            world={0:np.eye(4)}, source_hash="example")
        with patch("animation.Animation", return_value=SimpleNamespace(duration=1.)):
            clip = HumanoidAnimation(model,"Move",24)
        self.assertEqual(humanoid_mapping(clip.mapping_names,["chest","upperChest"]),{"chest":"chest"})
        clip.validate_mapping({"upperChest":"CC_Base_Spine02"})
        self.assertIs(clip.bind_pose()["CC_Base_Spine02"],model.world[0])

    def test_nonuniform_parent_scale_extracts_proper_reference_rotation(self):
        model = Model(self.folder/"actor.glb")
        source_transform = np.diag([2.,1.,1.,1.])
        source_transform[:3,:3] = source_transform[:3,:3] @ axis_rotation("Z",np.pi/4)
        mapping = {name:name for name,_,_ in RIG}
        reference = {name:source_transform @ model.world[spec["node"]]
                     for name,spec in Scene.bones(model).items()}
        rig = Retarget(model,reference,mapping,normalized=True)
        actual = rig.pose(reference,reference["hips"][:3,3])
        spine = Scene.bones(model)["spine"]["node"]
        np.testing.assert_allclose(actual[spine][:3,:3], model.world[spine][:3,:3], atol=1e-12)
        for matrix in actual.values():
            np.testing.assert_allclose(matrix[:3,:3].T @ matrix[:3,:3],np.eye(3),atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(matrix[:3,:3]),1.,places=12)
        uniform = np.eye(4)
        uniform[:3,:3] = axis_rotation("Z",.5)*3
        expected = uniform[:3,:3]/np.linalg.norm(uniform[:3,:3],axis=0)
        np.testing.assert_array_equal(rotation_basis(uniform),expected)

    def test_aliases_and_shortest_arc(self):
        names = [
            "ns:CC_Base_Hip",
            "CC_Base_L_Thigh",
            "CC_Base_L_Thumb1",
            "CC_Base_Spine01",
        ]
        got = humanoid_mapping(
            names, ["hips", "leftUpperLeg", "leftThumbMetacarpal", "chest"], "actorcore"
        )
        self.assertEqual(list(got.values()), names)
        a, b = [
            quaternion(axis_rotation("Z", np.deg2rad(theta))) for theta in (179, -179)
        ]
        np.testing.assert_allclose(
            local_matrix({"rotation": slerp(a, b, 0.5)})[:3, :3],
            axis_rotation("Z", np.pi),
            atol=1e-10,
        )
