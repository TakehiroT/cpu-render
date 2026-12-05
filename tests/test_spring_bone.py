"""SpringBoneのベイクが決定論的で、描画がコマ単位の純関数のままであることを検査する。"""

import copy
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from dance_take import Take
from frame_cache import FrameCache, fingerprint, renderer_version
from gltf import Model, local_matrix
from scene import Scene, SceneError
from spring_bone import LEAF_TAIL, Bake, Rig, bake_key, definition, options, unpack

ROOT = Path(__file__).resolve().parents[1]
SWING = [0, 0, -(0.5**0.5), 0.5**0.5]  # ローカル+Xを真下へ向ける
TWIST = [np.sin(0.2), 0, 0, np.cos(0.2)]
JOINT = {
    "stiffness": 0.6,
    "gravityPower": 0.4,
    "gravityDir": [0, -1, 0],
    "dragForce": 0.25,
    "hitRadius": 0.02,
}
SPHERE = {"offset": [0.16, 0.72, 0.0], "radius": 0.08}
CAPSULE = {"offset": [-0.2, 0.78, -0.1], "tail": [-0.2, 0.5, 0.1], "radius": 0.06}


def ribbon_document(legacy=False):
    """body の下に3本の骨が垂れ、リボン状のスキンメッシュが付いたモデル。"""
    nodes = [
        {"name": "body", "children": [1, 5]},
        {"name": "a", "translation": [0, 1, 0], "rotation": SWING, "children": [2]},
        {"name": "b", "translation": [0.2, 0, 0], "rotation": TWIST, "children": [3]},
        {"name": "c", "translation": [0.2, 0, 0], "children": [4]},
        {"name": "end", "translation": [0.2, 0, 0]},
        {"name": "ribbon", "mesh": 0, "skin": 0},
    ]
    doc = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "materials": [
            {
                "doubleSided": True,
                "pbrMetallicRoughness": {"baseColorFactor": [1, 0.3, 0.2, 1]},
            }
        ],
    }
    if legacy:
        doc["extensions"] = {
            "VRM": {
                "secondaryAnimation": {
                    "boneGroups": [
                        {
                            "stiffiness": JOINT["stiffness"],
                            "gravityPower": JOINT["gravityPower"],
                            "gravityDir": {"x": 0, "y": -1, "z": 0.5},
                            "dragForce": JOINT["dragForce"],
                            "hitRadius": JOINT["hitRadius"],
                            "center": -1,
                            "bones": [1],
                            "colliderGroups": [0],
                        }
                    ],
                    "colliderGroups": [
                        {
                            "node": 0,
                            "colliders": [
                                {"offset": {"x": 0.16, "y": 0.72, "z": 0.3}, "radius": 0.08}
                            ],
                        }
                    ],
                }
            }
        }
    else:
        doc["extensions"] = {
            "VRMC_springBone": {
                "specVersion": "1.0",
                "colliders": [
                    {"node": 0, "shape": {"sphere": SPHERE}},
                    {"node": 0, "shape": {"capsule": CAPSULE}},
                ],
                "colliderGroups": [{"colliders": [0, 1]}],
                "springs": [
                    {
                        "joints": [{"node": i, **JOINT} for i in (1, 2, 3, 4)],
                        "colliderGroups": [0],
                    }
                ],
            }
        }
    return doc


def write_glb(path, doc):
    doc = copy.deepcopy(doc)
    worlds = {}

    def visit(i, parent):
        worlds[i] = parent @ local_matrix(doc["nodes"][i])
        for child in doc["nodes"][i].get("children", []):
            visit(child, worlds[i])

    visit(0, np.eye(4))
    joints = [1, 2, 3, 4]
    rows = [worlds[j][:3, 3] for j in joints]
    position = np.array(
        [p + [x, 0, 0] for p in rows for x in (-0.04, 0.04)], np.float32
    )
    index = np.array(
        [v for r in range(3) for v in (2 * r, 2 * r + 1, 2 * r + 2, 2 * r + 1, 2 * r + 3, 2 * r + 2)],
        np.uint16,
    )
    joint = np.array([[r, 0, 0, 0] for r in range(4) for _ in range(2)], np.uint8)
    weight = np.array([[1, 0, 0, 0]] * 8, np.float32)
    inverse = np.array([np.linalg.inv(worlds[j]).T.ravel() for j in joints], np.float32)
    blobs = [position, index, joint, weight, inverse]
    kinds = [
        (5126, "VEC3", 8),
        (5123, "SCALAR", 18),
        (5121, "VEC4", 8),
        (5126, "VEC4", 8),
        (5126, "MAT4", 4),
    ]
    data = b""
    doc["bufferViews"], doc["accessors"] = [], []
    for i, (blob, (component, kind, count)) in enumerate(zip(blobs, kinds)):
        data += b"\0" * (-len(data) % 4)
        raw = blob.tobytes()
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(data), "byteLength": len(raw)})
        doc["accessors"].append(
            {"bufferView": i, "componentType": component, "type": kind, "count": count}
        )
        data += raw
    data += b"\0" * (-len(data) % 4)
    doc["buffers"] = [{"byteLength": len(data)}]
    doc["meshes"] = [
        {
            "primitives": [
                {
                    "attributes": {"POSITION": 0, "JOINTS_0": 2, "WEIGHTS_0": 3},
                    "indices": 1,
                    "material": 0,
                }
            ]
        }
    ]
    doc["skins"] = [{"joints": joints, "inverseBindMatrices": 4}]
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(text) + len(data), len(text), b"JSON")
        + text
        + struct.pack("<I4s", len(data), b"BIN\0")
        + data
    )


def scene_document():
    return {
        "version": 1,
        "frames": 24,
        "fps": 24,
        "resolution": [96, 128],
        "background": [0, 0, 0],
        "light": {"ambient": 1, "diffuse": 0},
        "nodes": {
            "doll": {
                "model": "ribbon.glb",
                "springBone": True,
                "translation": {
                    "keys": [
                        {"frame": 0, "value": [0, 0, 0]},
                        {"frame": 8, "value": [0.35, 0, 0]},
                        {"frame": 23, "value": [-0.25, 0, 0]},
                    ]
                },
            }
        },
        "cameras": {
            "front": {"eye": [0, 0.7, 2.2], "target": [0, 0.7, 0]},
            "side": {"eye": [1.2, 0.9, 1.8], "target": [0, 0.7, 0]},
        },
        "shots": [{"start": 0, "camera": "front"}, {"start": 12, "camera": "side"}],
    }


def quaternion_matrix(q):
    return local_matrix({"rotation": q})[:3, :3]


def shortest_arc(a, b):
    axis = np.cross(a, b)
    q = np.array([*axis, 1 + np.dot(a, b)])
    return q / np.linalg.norm(q)


def multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def reference_bake(doc, roots, dt):
    """VRM 1.0 仕様の更新式を、1コマ1回・配列演算なしでそのまま書いた比較用の実装。"""
    nodes = doc["nodes"]
    chain = [1, 2, 3]
    tails = [np.array(nodes[i + 1]["translation"], float) for i in chain]
    rests = [np.array(nodes[i].get("rotation", [0, 0, 0, 1]), float) for i in chain]
    state = []
    hits = 0
    out = []
    for root in roots:
        body = np.eye(4)
        body[:3, 3] = root
        parent = body
        frame = []
        fresh = not state
        for k, node in enumerate(chain):
            base = parent @ local_matrix(nodes[node])
            origin = base[:3, 3]
            rest_tail = base[:3, :3] @ tails[k] + origin
            length = np.linalg.norm(rest_tail - origin)
            if fresh:
                state.append([rest_tail.copy(), rest_tail.copy()])
            cur, prev = state[k]
            nxt = (
                cur
                + (cur - prev) * (1 - JOINT["dragForce"])
                + (rest_tail - origin) / length * JOINT["stiffness"] * dt
                + np.array(JOINT["gravityDir"]) * JOINT["gravityPower"] * dt
            )
            nxt = origin + (nxt - origin) / np.linalg.norm(nxt - origin) * length
            for shape in (SPHERE, CAPSULE):
                head = root + np.array(shape["offset"])
                delta = nxt - head
                if "tail" in shape:
                    span = root + np.array(shape["tail"]) - head
                    along = delta @ span
                    if along > 0:
                        delta = delta - span * min(1.0, along / (span @ span))
                distance = np.linalg.norm(delta) - shape["radius"] - JOINT["hitRadius"]
                if distance < 0:
                    hits += 1
                    nxt = nxt - delta / np.linalg.norm(delta) * distance
                    nxt = origin + (nxt - origin) / np.linalg.norm(nxt - origin) * length
            state[k] = [nxt, cur]
            local = np.linalg.inv(base[:3, :3]) @ (nxt - origin)
            q = multiply(
                rests[k],
                shortest_arc(
                    tails[k] / np.linalg.norm(tails[k]), local / np.linalg.norm(local)
                ),
            )
            frame.append(q / np.linalg.norm(q))
            parent = parent @ local_matrix(nodes[node] | {"rotation": q})
        out.append(frame)
    return np.array(out), hits


class SpringBoneTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        write_glb(self.root / "ribbon.glb", ribbon_document())
        self.path = self.root / "scene.json"

    def scene(self, doc=None, bakes=None):
        self.path.write_text(json.dumps(scene_document() if doc is None else doc))
        return Scene(self.path, bakes=bakes)

    def bake(self, scene, **limits):
        return scene.springs["doll"].bake(
            lambda frame: scene.spring_sample("doll", frame), **limits
        )

    def test_integration_matches_specification_formulas(self):
        model = Model(self.root / "ribbon.glb")
        frames = 90
        roots = [
            np.array([0.3 * np.sin(f * 0.21), 0.05 * np.sin(f * 0.4), 0.1 * np.sin(f * 0.13)])
            for f in range(frames)
        ]
        spec = options({"substeps": 1, "prerollFrames": 0}, 60)
        spring = Bake(model, "reference", spec, 60, frames, self.root / "ref")
        self.assertEqual([model.doc["nodes"][i]["name"] for i in spring.rig.joints], ["a", "b", "c"])

        def sample(frame):
            placement = np.eye(4)
            placement[:3, 3] = roots[frame]
            return placement, model.world

        self.assertEqual(spring.bake(sample)["status"], "baked")
        expected, hits = reference_bake(model.doc, roots, 1 / 60)
        self.assertGreater(hits, 10)
        actual = spring.rotations().astype(float)
        np.testing.assert_allclose(
            np.abs((actual * expected).sum(axis=2)), 1, atol=1e-9
        )
        self.assertGreater(
            np.degrees(2 * np.arccos(np.abs((expected[30] * expected[0]).sum(axis=1)))).max(),
            5,
        )

    def test_clothing_body_capsules_bake_and_resume_with_position_correction(self):
        doc = ribbon_document()
        spring = doc["extensions"]["VRMC_springBone"]["springs"][0]
        spring["name"] = "belt"
        spring["center"] = 0
        human = {"hips": {"node": 0}}
        for side, x in (("left", 0.17), ("right", -0.17)):
            parent = 0
            for bone, offset in (("UpperLeg", [x, 1, 0]), ("LowerLeg", [0, -0.5, 0]),
                                 ("Foot", [0, -0.5, 0])):
                index = len(doc["nodes"])
                doc["nodes"][parent].setdefault("children", []).append(index)
                doc["nodes"].append({"translation": offset})
                human[side + bone] = {"node": index}
                parent = index
        doc["extensions"]["VRMC_vrm"] = {"humanoid": {"humanBones": human}}
        write_glb(self.root / "ribbon.glb", doc)
        scene_doc = scene_document()
        scene_doc["nodes"]["doll"]["springBone"] = {
            "bodyColliders": {"springs": ["belt"], "legRadiusRatio": 0.6},
            "prerollFrames": 2,
        }
        scene = self.scene(scene_doc, bakes=self.root / "a")
        self.bake(scene)
        spring = scene.springs["doll"]
        self.assertEqual(spring.spec["substeps"], 4)
        self.assertEqual(spring.pose_sample(0).shape, (3, 7))
        self.assertGreater(np.abs(spring.pose_sample(0)[:, 4:]).max(), 1e-5)
        self.assertEqual(spring.pose_sample(0.5).shape, (3, 7))
        other = self.scene(scene_doc, bakes=self.root / "b")
        self.assertEqual(self.bake(other, max_frames=8)["status"], "partial")
        self.assertEqual(self.bake(other)["status"], "resumed")
        self.assertEqual(spring.path.read_bytes(), other.springs["doll"].path.read_bytes())
        for frame in (22, 3, 12, 0):
            np.testing.assert_array_equal(scene.frame(frame), other.frame(frame))

    def test_collider_center_coincides_with_stationary_tail(self):
        cases = [("sphere", None, .05), ("capsule", (.7, .9), .05),
                 ("capsule", (.8, .6), .30), ("capsule", (.6, .8), .30)]
        for index, (kind, ends, radius) in enumerate(cases):
            doc = ribbon_document()
            ext = doc["extensions"]["VRMC_springBone"]
            joint = {"stiffness": 0, "gravityPower": 0, "hitRadius": 0}
            ext["springs"] = [{"joints": [dict(node=i, **joint) for i in (1, 2)], "colliderGroups": [0]}]
            center = np.array([0., .8, 0.])
            shape = {"radius": radius, "offset": center.tolist()}
            if ends is not None:
                shape.update(offset=[0, ends[0], 0], tail=[0, ends[1], 0])
            ext["colliders"] = [{"node": 0, "shape": {kind: shape}}]
            ext["colliderGroups"] = [{"colliders": [0]}]
            write_glb(self.root / "center-hit.glb", doc)
            model = Model(self.root / "center-hit.glb")
            bake = Bake(model, f"contact-{index}", options({"substeps": 1, "prerollFrames": 0}, 24), 24, 2, self.root)
            bake.bake(lambda frame: (np.eye(4), model.world))
            tip = bake.apply(0, model.world)[2][:3, 3]
            self.assertAlmostEqual(np.linalg.norm(tip - [0,1,0]), .2, places=6)
            nearest = center.copy()
            if ends is not None:
                nearest[1] = np.clip(tip[1], *sorted(ends))
            self.assertGreaterEqual(np.linalg.norm(tip - nearest), radius - 1e-7)

    def test_self_center_removes_parent_motion_and_ground_is_applied_once(self):
        doc = ribbon_document()
        spring = doc["extensions"]["VRMC_springBone"]["springs"][0]
        spring.update(center=1, colliderGroups=[])
        write_glb(self.root / "center.glb", doc)
        model = Model(self.root / "center.glb")
        spec = options({"substeps": 2, "prerollFrames": 0}, 24)
        bakes = []
        for moving in (False, True):
            bake = Bake(model, str(moving), spec, 24, 12, self.root)
            def sample(frame):
                placement = np.eye(4)
                placement[1, 3] = 0.5 + (frame / 10 if moving else 0)
                return placement, model.world
            bake.bake(sample)
            bakes.append(bake.rotations())
            actor_pose = bake.apply(0, model.world)
            np.testing.assert_array_equal(actor_pose[0], model.world[0])
            ground, _ = sample(0)
            self.assertEqual((ground @ actor_pose[0])[1, 3], 0.5)
        np.testing.assert_allclose(bakes[0], bakes[1], atol=1e-6)

    def test_animated_collider_uses_current_substep_across_branches(self):
        # 同じコライダを独立ルートと物理関節の子に置き、入力アニメーションを照合する。
        def sample_case(attached, swapped, moves, gravity=0):
            doc = ribbon_document()
            ext = doc["extensions"]["VRMC_springBone"]
            doc["nodes"].extend([{"children": [7, 8]}, {"translation": [0, 1, 0]}, {}])
            doc["scenes"][0]["nodes"].append(6)
            if not attached:
                doc["nodes"][6]["children"].remove(8)
                doc["scenes"][0]["nodes"].append(8)
            if swapped:
                doc["scenes"][0]["nodes"].reverse()
            ext["springs"].append({"joints": [{"node": 6, "gravityPower": gravity, "gravityDir": [1,0,0]}, {"node": 7}]})
            ext["colliders"] = [{"node": 8, "shape": {"sphere": {"offset": [0, 0, 0], "radius": 0.14}}}]
            ext["colliderGroups"] = [{"colliders": [0]}]
            path = self.root / f"{attached}-{swapped}-{moves}-{gravity}.glb"
            write_glb(path, doc)
            model = Model(path)
            spec = options({"substeps": 1 if gravity else 2, "prerollFrames": 0}, 24)
            bake = Bake(model, path.stem, spec, 24, 16, self.root)
            carrier = Bake(model, path.stem+"-carrier", spec, 24, 16, self.root)
            if gravity and not attached:
                carrier.bake(lambda frame: (np.eye(4), model.world))
                self.assertGreater(np.abs(carrier.rotations()[-1,carrier.rig.joints.index(6),:3]).max(), 0.05)
            def sample(frame):
                worlds = dict(model.world)
                worlds[8] = np.eye(4)
                worlds[8][:3, 3] = [0.04 if frame % 2 and moves else 2, 0.8, 0]
                if gravity and not attached:
                    worlds[8] = carrier.apply(frame, worlds)[6] @ worlds[8]
                return np.eye(4), worlds
            bake.bake(sample)
            return bake.rotations()[:, bake.rig.joints.index(1)]
        expected = sample_case(False, False, True)
        self.assertGreater(np.abs(expected - sample_case(False, False, False)).max(), 0.05)
        for attached, swapped in ((False, True), (True, True), (True, False)):
            np.testing.assert_allclose(sample_case(attached, swapped, True), expected, atol=1e-6)

        np.testing.assert_allclose(sample_case(True, True, True, 2.5),
                                   sample_case(False, False, True, 2.5), atol=1e-6)

    def test_nonuniform_parent_keeps_history_on_the_rendered_tail(self):
        import ctypes as ct
        from spring_bone import _api
        model = Model(self.root / "ribbon.glb")
        bake = Bake(model, "scaled", options({"substeps": 3, "prerollFrames": 0}, 24), 24, 1, self.root)
        rig = bake.rig
        sim = rig.simulation(24, 3)
        api = _api()
        state = np.zeros(api.spring_state_size(ct.byref(sim)))
        placement = np.array([[2., 0.3, 0, 0], [0, 1, 0.1, 0], [0, 0, 0.8, 0], [0, 0, 0, 1]])
        drivers = rig.driver_matrices(placement, model.world)
        self.assertEqual(api.spring_init(ct.byref(sim), drivers.ctypes.data, state.ctypes.data), 0)
        rotations = np.empty((1, len(rig.joints), 4), np.float32)
        bake._rotations = rotations
        for _ in range(6):
            status = api.spring_advance(ct.byref(sim), state.ctypes.data, drivers.ctypes.data,
                                        drivers.ctypes.data, 1, 0, rotations.ctypes.data)
            self.assertEqual(status, 0)
            posed = bake.apply(0, model.world)
            for j, node in enumerate(rig.joints):
                tip = placement @ posed[node] @ np.array([*rig._joints[j].tail, 1])
                np.testing.assert_allclose(state[3*j:3*j+3], tip[:3], atol=2e-7)
        self.assertEqual(options(True, 3)["substeps"], 16)
        with self.assertRaises(ValueError):
            options({"substeps": 17}, 3)

    def test_sequence_across_directories_shares_default_bake_store(self):
        from scene import open_project
        doc = scene_document()
        doc["nodes"]["doll"]["model"] = "../ribbon.glb"
        parts = []
        for name in ("a", "b"):
            folder = self.root / name
            folder.mkdir()
            (folder / "cut.json").write_text(json.dumps(doc))
            parts.append({"scene": name + "/cut.json", "in": 3, "out": 4})
        self.path.write_text(json.dumps({"version": 1, "sequence": parts}))
        project = open_project(self.path)
        first, second = project.scenes.values()
        self.assertEqual(first.springs["doll"].path, second.springs["doll"].path)
        self.assertEqual(self.bake(first)["status"], "baked")
        np.testing.assert_array_equal(project.frame(0), project.frame(1))

    def test_repeat_resume_and_chunking_are_byte_identical(self):
        scene = self.scene(bakes=self.root / "a")
        first = self.bake(scene)
        self.assertEqual((first["status"], first["frames_done"]), ("baked", 24))
        data = Path(first["path"]).read_bytes()
        header, payload = unpack(data)
        self.assertEqual(header["key"], scene.springs["doll"].key)
        self.assertEqual(len(payload), 24 * 3 * 16)

        again = self.scene(bakes=self.root / "b")
        self.assertEqual(Path(self.bake(again)["path"]).read_bytes(), data)

        stepped = self.scene(bakes=self.root / "c")
        part = self.bake(stepped, checkpoint_frames=5, max_frames=13)
        self.assertEqual((part["status"], part["frames_done"]), ("partial", 13))
        self.assertFalse(Path(part["path"]).exists())
        with self.assertRaisesRegex(SceneError, "ベイク"):
            stepped.frame(0)
        rest = self.bake(self.scene(bakes=self.root / "c"), checkpoint_frames=7)
        self.assertEqual(rest["status"], "resumed")
        self.assertEqual(Path(rest["path"]).read_bytes(), data)
        self.assertFalse(stepped.springs["doll"].partial.exists())

        crashed = self.scene(bakes=self.root / "d")

        def failing(frame):
            if frame == 17:
                raise RuntimeError("中断")
            return crashed.spring_sample("doll", frame)

        with self.assertRaises(RuntimeError):
            crashed.springs["doll"].bake(failing, checkpoint_frames=4)
        partial = crashed.springs["doll"].partial
        self.assertEqual(unpack(partial.read_bytes())[0]["done"], 16)
        self.assertEqual(self.bake(crashed)["status"], "resumed")
        self.assertEqual(crashed.springs["doll"].path.read_bytes(), data)

        broken = self.scene(bakes=self.root / "e")
        self.bake(broken, max_frames=9)
        raw = bytearray(broken.springs["doll"].partial.read_bytes())
        raw[-40] ^= 1
        broken.springs["doll"].partial.write_bytes(raw)
        self.assertEqual(self.bake(broken)["status"], "baked")
        self.assertEqual(broken.springs["doll"].path.read_bytes(), data)
        self.assertEqual(self.bake(broken)["status"], "reused")

    def test_single_frame_equals_continuous_render(self):
        with self.assertRaisesRegex(SceneError, "ベイク") as err:
            self.scene().frame(3)
        self.assertEqual(err.exception.path, "$.nodes.doll@3")
        scene = self.scene()
        self.bake(scene)
        scene.prepare_parallel()
        with ThreadPoolExecutor(max_workers=4) as pool:
            continuous = [
                hashlib.sha256(rgb).hexdigest()
                for rgb in pool.map(scene.frame, range(scene.frames))
            ]
        for frame in (23, 0, 11, 17):
            alone = self.scene().frame(frame)
            self.assertEqual(hashlib.sha256(alone).hexdigest(), continuous[frame])
        plain = scene_document()
        del plain["nodes"]["doll"]["springBone"]
        still = self.scene(plain)
        self.assertEqual(still.springs, {})
        self.assertNotEqual(hashlib.sha256(still.frame(17)).hexdigest(), continuous[17])
        off = scene_document()
        off["nodes"]["doll"]["springBone"] = False
        np.testing.assert_array_equal(self.scene(off).frame(17), still.frame(17))

    def test_settling_after_motion_uses_distinct_frame_cache_samples(self):
        doc = scene_document()
        doc["nodes"]["doll"]["translation"]["keys"][-1]["frame"] = 14
        scene = self.scene(doc)
        self.bake(scene)
        samples = [scene.frame(i) for i in range(15, 24)]
        self.assertTrue(any(not np.array_equal(samples[0], rgb) for rgb in samples[1:]))
        with FrameCache(self.root / "settling.db", scene) as cache:
            for i, expected in enumerate(samples, start=15):
                np.testing.assert_array_equal(cache.fetch(i), expected)
            self.assertEqual(cache.misses, list(range(15, 24)))

    def test_camera_and_light_edits_keep_the_bake(self):
        scene = self.scene()
        report = self.bake(scene)
        stamp = Path(report["path"]).stat().st_mtime_ns
        with FrameCache(self.root / "cache.db", scene) as cache:
            for f in range(scene.frames):
                cache.fetch(f)
        doc = scene_document()
        doc["cameras"]["side"]["fov"] = 30
        doc["light"] = {"ambient": 0.7, "diffuse": 0.3, "direction": [0, 1, 1]}
        doc["shots"][1]["start"] = 14
        doc["resolution"] = [120, 160]
        doc["background"] = [0.1, 0, 0]
        edited = self.scene(doc)
        self.assertEqual(edited.springs["doll"].key, report["key"])
        self.assertEqual(self.bake(edited)["status"], "reused")
        self.assertEqual(Path(report["path"]).stat().st_mtime_ns, stamp)
        self.assertEqual(sorted(p.name for p in Path(report["path"]).parent.iterdir()), [report["key"] + ".sbake"])
        edited.frame(20)

        # 末尾のキーだけ動かすと 0〜8 コマの変換は同じだが、揺れの履歴は別テイクになる。
        moved = scene_document()
        moved["nodes"]["doll"]["translation"]["keys"][2]["value"] = [-0.3, 0, 0]
        other = self.scene(moved)
        self.assertNotEqual(other.springs["doll"].key, report["key"])
        with FrameCache(self.root / "cache.db", other, readonly=True) as cache:
            for f in range(other.frames):
                cache.fetch(f)
            self.assertEqual(cache.stats()["render_ranges"], [[0, 24]])
        for change in ({"substeps": 5}, {"prerollFrames": 0}):
            tuned = scene_document()
            tuned["nodes"]["doll"]["springBone"] = change
            self.assertNotEqual(self.scene(tuned).springs["doll"].key, report["key"])
        camera_only = scene_document()
        camera_only["cameras"]["side"]["fov"] = 30
        with FrameCache(
            self.root / "cache.db", self.scene(camera_only), readonly=True
        ) as cache:
            for f in range(24):
                cache.fetch(f)
            self.assertEqual(cache.stats()["render_ranges"], [[12, 24]])

    def test_cut_reset_matches_independent_settled_pose_through_resume(self):
        doc = scene_document()
        cut = 12
        doc["nodes"]["doll"]["translation"] = {"keys": [
            {"frame": 0, "value": [0, 0, 0]},
            {"frame": cut - 1, "value": [0, 0, 0]},
            {"frame": cut, "value": [4, 0, 0]},
        ]}
        doc["nodes"]["doll"]["springBone"] = {"resetFrames": [cut], "prerollFrames": 30}
        scene = self.scene(doc)
        first = self.bake(scene, checkpoint_frames=5, max_frames=cut)
        self.assertEqual(first["status"], "partial")
        self.bake(scene, checkpoint_frames=7)
        rotations = scene.springs["doll"].rotations()
        doc["nodes"]["doll"]["translation"] = [4, 0, 0]
        doc["nodes"]["doll"]["springBone"].pop("resetFrames")
        still = self.scene(doc)
        self.bake(still)
        np.testing.assert_allclose(rotations[cut:], still.springs["doll"].rotations()[:cut], atol=1e-6)
        cosine = np.abs(np.sum(rotations[cut-1] * rotations[cut], axis=1))
        self.assertLess(np.max(2 * np.arccos(np.clip(cosine, 0, 1))), 0.1)

    def test_preroll_settles_the_start_pose(self):
        doc = scene_document()
        doc["nodes"]["doll"]["translation"] = [0, 0, 0]
        doc["nodes"]["doll"]["rotation"] = [0, 0, 0.3826834, 0.9238795]
        motion = {}
        for preroll in (0, 600):
            doc["nodes"]["doll"]["springBone"] = {"prerollFrames": preroll}
            scene = self.scene(doc, self.root / str(preroll))
            self.bake(scene)
            r = scene.springs["doll"].rotations().astype(float)
            motion[preroll] = np.degrees(
                2 * np.arccos(np.clip(np.abs((r[1:] * r[:-1]).sum(axis=2)), 0, 1))
            ).max()
        self.assertGreater(motion[0], 1)
        self.assertLess(motion[600], 0.05)

    def test_legacy_definition_and_invalid_models(self):
        doc = ribbon_document(legacy=True)
        links, colliders = definition(doc)
        self.assertEqual([link["node"] for link in links], [1, 2, 3, 4])
        self.assertEqual(links[0]["tail"], ("node", 2))
        kind, leaf = links[3]["tail"]
        self.assertEqual(kind, "local")
        np.testing.assert_allclose(leaf, [LEAF_TAIL, 0, 0])
        np.testing.assert_allclose(colliders[0]["offset"], [0.16, 0.72, -0.3])
        np.testing.assert_allclose(
            links[0]["gravityDir"], np.array([0, -1, -0.5]) / np.linalg.norm([1, 0.5])
        )
        self.assertEqual(links[0]["stiffness"], JOINT["stiffness"])
        write_glb(self.root / "legacy.glb", doc)
        model = Model(self.root / "legacy.glb")
        spring = Bake(model, "legacy", options(True, 30), 30, 40, self.root / "legacy")
        self.assertEqual(len(spring.rig.joints), 4)
        spring.bake(lambda frame: (np.eye(4), model.world))
        self.assertTrue(np.isfinite(spring.rotations()).all())
        posed = spring.apply(39, model.world)
        self.assertEqual(list(posed), list(model.world))
        np.testing.assert_allclose(posed[1][:3, 3], model.world[1][:3, 3])

        bare = ribbon_document()
        del bare["extensions"]
        write_glb(self.root / "bare.glb", bare)
        with self.assertRaisesRegex(ValueError, "関節がありません"):
            Rig(Model(self.root / "bare.glb"))
        scene = scene_document()
        scene["nodes"]["doll"]["model"] = "bare.glb"
        with self.assertRaises(SceneError) as err:
            self.scene(scene)
        self.assertEqual(err.exception.path, "$.nodes.doll.springBone")
        for bad in ({"substeps": 0}, {"prerollFrames": 601}, {"gravity": 1}):
            scene = scene_document()
            scene["nodes"]["doll"]["springBone"] = bad
            with self.assertRaises(SceneError):
                self.scene(scene)
        self.assertEqual(options(True, 30)["substeps"], 2)
        self.assertEqual(options(True, 60)["substeps"], 1)
        self.assertEqual(options({"substeps": 8}, 24), {"substeps": 8, "prerollFrames": 60})

    def test_take_key_ignores_camera(self):
        camera = np.tile(np.eye(4), (2, 1, 1)).tolist()
        doc = {
            "version": 1,
            "resolution": [8, 8],
            "samples": 1,
            "source_start_frame": 1,
            "frames": 2,
            "fps": 30,
            "assets": {
                "model": {"path": "m.vrm", "sha256": "aa"},
                "bvh": {"path": "m.bvh", "sha256": "bb"},
            },
            "shots": [{"start": 0, "end": 2, "size": "全身"}],
            "camera": camera,
            "ground": [0.0, 0.01],
        }
        plain = Take(doc, self.root)
        self.assertIsNone(plain.spring_key)
        self.assertEqual(
            plain.base,
            fingerprint(["dance-v1", renderer_version(), 8, 8, 1, 1, ["aa", "bb"]]),
        )
        self.assertEqual(plain.bake(), [])
        swung = Take(doc | {"spring_bone": {"substeps": 2, "prerollFrames": 60}}, self.root)
        self.assertEqual(
            swung.spring_key,
            bake_key("aa", options(True, 30), 30, 2, ["take", "bb", 1, [0.0, 0.01]]),
        )
        self.assertNotEqual(swung.base, plain.base)
        zoomed = copy.deepcopy(doc) | {"spring_bone": {}}
        zoomed["camera"][1][0][0] = 2.0
        zoomed["resolution"] = [16, 16]
        self.assertEqual(Take(zoomed, self.root).spring_key, swung.spring_key)
        lifted = doc | {"spring_bone": {}, "ground": [0.0, 0.02]}
        self.assertNotEqual(Take(lifted, self.root).spring_key, swung.spring_key)

    def test_cli_bake_resume_frame_and_render(self):
        self.path.write_text(json.dumps(scene_document()))

        def cli(*args):
            proc = subprocess.run(
                [sys.executable, str(ROOT / "cli.py"), *map(str, args)],
                capture_output=True,
                text=True,
                check=False,
            )
            return proc.returncode, json.loads(proc.stdout or proc.stderr)

        code, missing = cli("frame", self.path, "--frame", 5, "--out", self.root / "f.png")
        self.assertEqual(code, 2)
        self.assertIn("cpu-render bake", missing["error"])
        code, part = cli("bake", self.path, "--max-frames", 10, "--checkpoint-frames", 4)
        self.assertEqual(code, 0, part)
        self.assertFalse(part["complete"])
        self.assertEqual(
            [(b["node"], b["status"], b["frames_done"]) for b in part["bakes"]],
            [("doll", "partial", 10)],
        )
        code, done = cli("bake", self.path)
        self.assertTrue(done["complete"])
        self.assertEqual(done["bakes"][0]["status"], "resumed")
        code, once = cli("bake", self.path, "--bakes", self.root / "once")
        self.assertEqual(once["bakes"][0]["status"], "baked")
        self.assertEqual(
            Path(once["bakes"][0]["path"]).read_bytes(),
            Path(done["bakes"][0]["path"]).read_bytes(),
        )
        self.assertEqual(
            Path(done["bakes"][0]["path"]).parent,
            self.root.resolve() / ".cpu-render" / "bakes",
        )
        code, reused = cli("bake", self.path)
        self.assertEqual(reused["bakes"][0]["status"], "reused")
        code, movie = cli(
            "render", self.path, "--out", self.root / "m.mp4", "--manifest", self.root / "m.json"
        )
        self.assertEqual(code, 0, movie)
        hashes = json.loads((self.root / "m.json").read_text())["rgb_sha256"]
        for frame in (0, 13, 23):
            code, single = cli(
                "frame", self.path, "--frame", frame, "--out", self.root / "f.png",
                "--bakes", self.root / "once",
            )
            self.assertEqual(code, 0, single)
            self.assertEqual(single["rgb_sha256"], hashes[frame])
        code, check = cli("check", "--require", "spring_bone_bake")
        self.assertEqual(code, 0)
        cut = self.root / "cut.json"
        cut.write_text(
            json.dumps({"version": 1, "sequence": [{"scene": "scene.json", "in": 4, "out": 9}]})
        )
        code, joined = cli("bake", cut)
        self.assertEqual(
            [(b["node"], b["status"]) for b in joined["bakes"]], [("doll", "reused")]
        )
        code, part = cli("frame", cut, "--frame", 1, "--out", self.root / "f.png")
        self.assertEqual(part["rgb_sha256"], hashes[5])


if __name__ == "__main__":
    unittest.main()
