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
from gltf import local_matrix
from motion import axis_rotation, humanoid_mapping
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


def write_motion_model(path, angle):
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
    times = accessor([0.0, 1.0], "SCALAR")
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
