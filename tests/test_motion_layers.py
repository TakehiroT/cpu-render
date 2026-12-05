"""歌唱トラックの局所性・短弧補間・接地の維持を、生成GLBで検証する。"""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from choreography import quaternion
from motion import rotation_basis
import test_choreography as fixture
from test_choreography import RIG, write_motion_model


class LayerTests(unittest.TestCase):
    def setUp(self):

        self.scene = fixture.ChoreographyTests()
        self.scene.setUp()
        self.addCleanup(self.scene.doCleanups)
        fingers = [
            ("leftHand", "chest", (0.25, 0.1, 0)),
            ("leftIndexProximal", "leftHand", (0.06, 0, 0)),
            ("leftIndexIntermediate", "leftIndexProximal", (0.03, 0, 0)),
            ("leftIndexDistal", "leftIndexIntermediate", (0.02, 0, 0)),
        ]
        with patch.object(fixture, "RIG", RIG + fingers):
            write_motion_model(self.scene.folder / "actor.glb", 0.6)

    def test_bvh_equivalent_euler_keys_hold_the_same_pose(self):
        from motion import BVH
        file = self.scene.folder / "gimbal.bvh"
        file.write_text("HIERARCHY\nROOT hips { OFFSET 0 0 0 CHANNELS 3 "
                        "Xrotation Yrotation Zrotation }\nMOTION\nFrames: 2\n"
                        "Frame Time: 0.0333333\n0 0 0\n180 180 180\n")
        clip = BVH(file, spherical=True)
        np.testing.assert_allclose(clip.pose(0)["hips"], clip.pose(1)["hips"], atol=1e-14)
        for t in (0.1, 0.5, 0.9):
            np.testing.assert_allclose(clip.pose(t)["hips"], clip.pose(0)["hips"], atol=1e-14)

    def test_gesture_fades_between_the_current_base_and_upper_pose(self):
        case = self.scene
        segment = case.doc["upper"][0]
        case.doc["upper"] = []
        case.write()
        _, base = case.bake("base")
        case.doc["upper"] = [segment]
        case.write()
        _, full = case.bake("full")
        segment["fadeFrames"] = 4
        case.write()
        _, faded = case.bake("faded")
        bone = faded.skeleton.bones["chest"]
        def at(motion, f):
            return motion.pose(f)[bone]
        np.testing.assert_allclose(at(faded, 6), at(base, 6), atol=1e-12)
        np.testing.assert_allclose(at(faded, 10), at(full, 10), atol=1e-12)
        self.assertLess(np.linalg.norm(at(faded, 15) - at(base, 15)),
                        np.linalg.norm(at(full, 15) - at(base, 15)))
        np.testing.assert_allclose(at(faded, 16), at(base, 16), atol=1e-12)

    def test_all_tracks_repeat_and_preserve_feet(self):
        case = self.scene
        case.doc["layers"] = [
            {
                "type": "bounce",
                "start": 0,
                "end": 24,
                "wave": "pulse",
                "intensity": [{"at": 0, "value": 0.1}, {"at": 23, "value": 0.18}],
            },
            {"type": "breath", "start": 0, "end": 24, "periodSeconds": 1},
            {"type": "gaze", "mode": "camera", "start": 0, "end": 8},
            {"type": "gaze", "mode": "scan", "start": 8, "end": 16},
            {"type": "gaze", "mode": "side", "start": 16, "end": 24},
            {
                "type": "fingers",
                "side": "left",
                "pose": "fist",
                "start": 6,
                "end": 20,
                "fadeFrames": 3,
            },
        ]
        case.write()
        _, m = case.bake("layers1")
        _, repeat = case.bake("layers2")
        self.assertEqual(m.path.read_bytes(), repeat.path.read_bytes())
        del case.doc["layers"]
        case.write()
        _, reference = case.bake("off")
        poses = m.pose(9)
        base = reference.pose(9)
        for bone in ["head", "leftIndexProximal", "chest"]:
            self.assertFalse(
                np.allclose(poses[m.skeleton.bones[bone]], base[m.skeleton.bones[bone]])
            )
        toe = m.skeleton.bones["leftToes"]
        self.assertTrue(all(m.contacts(f)["left"] for f in range(24)))
        self.assertLess(
            max(
                np.linalg.norm(m.pose(f)[toe][:3, 3] - m.pose(0)[toe][:3, 3])
                for f in range(24)
            ),
            1e-5,
        )
        case.doc["layers"] = []
        case.write()
        _, empty = case.bake("empty")
        np.testing.assert_array_equal(reference.data, empty.data)

    def test_sparse_pose_releases_bone_to_the_moving_base_at_next_key(self):
        case = self.scene
        case.write()
        _, base = case.bake("sparse-base")
        case.doc["poseFiles"] = {"chest": "chest.json", "head": "head.json"}
        for name in ("chest", "head"):
            (case.folder / (name + ".json")).write_text(json.dumps({name: [0.5, 0, 0, 0.8660254]}))
        case.doc["layers"] = [{"type": "poses", "start": 0, "end": 24, "keys": [
            {"at": 0, "pose": "chest"}, {"at": 12, "pose": "head"}, {"at": 23, "pose": "head"}
        ]}]
        case.write()
        _, posed = case.bake("sparse-composite")
        chest = posed.skeleton.bones["chest"]
        errors = [np.linalg.norm(posed.pose(f)[chest] - base.pose(f)[chest]) for f in (0, 11, 12)]
        self.assertGreater(errors[0], 0.1)
        self.assertLess(errors[1], errors[0] * 0.25)
        self.assertLess(errors[2], 1e-12)

    def test_pose_library_and_near_antipodal_keys(self):
        case = self.scene
        folder = Path(__file__).resolve().parents[1] / "poses"
        self.assertTrue(8 <= len(list(folder.glob("*.json"))) <= 12)
        for name, deg in [("a", 179), ("b", -179)]:
            a = np.radians(deg) * 0.5
            (case.folder / (name + ".json")).write_text(
                json.dumps({"head": [0, np.sin(a), 0, np.cos(a)]})
            )
        case.doc["poseFiles"] = {"a": "a.json", "b": "b.json"}
        case.doc["layers"] = [
            {
                "type": "poses",
                "start": 0,
                "end": 24,
                "keys": [
                    {"at": 0, "pose": "a", "ease": "easeInOut"},
                    {"at": 23, "pose": "b"},
                ],
            }
        ]
        case.write()
        _, motion = case.bake("poses")
        head = motion.skeleton.bones["head"]
        turns = [
            quaternion(rotation_basis(motion.skeleton.local(motion.pose(f), head)))
            for f in range(24)
        ]
        speeds = [
            2 * np.degrees(np.arccos(np.clip(abs(np.dot(a, b)), 0, 1)))
            for a, b in zip(turns, turns[1:])
        ]
        self.assertLess(max(speeds), 0.2)
        self.assertGreater(abs(turns[11][1]), 0.9999)
