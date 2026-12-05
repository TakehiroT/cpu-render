"""保存後の構図確定を、境界変更・固定カメラ・余白保持で回帰検査する。"""
import copy
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from expression_fixture import build, scene as fixture_scene
from profiles import humanoid_points
from scene import Scene
from verify_phase5_package import FRAMING_MARGIN, finalize, framing_boxes, verify_finalization


class Phase5FramingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "face.vrm"
        front = build(self.model, "1.0", "bone")
        raw = self.model.read_bytes()
        size = struct.unpack_from("<I", raw, 12)[0]
        model = json.loads(raw[20:20 + size])
        bones = model["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]
        for name, position in [("chest", [0, .45, 0]), ("leftUpperArm", [.4, .8, 0]),
                               ("rightUpperArm", [-.4, .8, 0]),
                               ("leftFoot", [.2, -.2, 0]), ("rightFoot", [-.2, -.2, 0])]:
            index = len(model["nodes"])
            model["nodes"].append({"name": name, "translation": position})
            model["nodes"][0]["children"].append(index)
            bones[name] = {"node": index}
        text = json.dumps(model).encode()
        text += b" " * (-len(text) % 4)
        binary = raw[20 + size:]
        self.model.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 20 + len(text) + len(binary), len(text), b"JSON") + text + binary)
        self.doc = fixture_scene(self.model.name, front, frames=6)
        self.doc["shots"][0]["intent"] = "face"
        self.path = self.root / "stage.json"

    def write(self):
        self.path.write_text(json.dumps(self.doc, ensure_ascii=False, indent=2) + "\n")

    def run_finalize(self):
        return finalize(SimpleNamespace(scene=self.path, node="face", bakes=None))

    def expected(self, intent, space="world"):
        scene = Scene(self.path)
        _, _, cam, transforms, _, active, _, _ = scene.frame_inputs(0)
        placement = transforms["face"].copy()
        _, pose, lift = scene.actor("face", active["face"], scene.expression_inputs("face", 0, cam), placement, frame=0)
        placement[:3, 3] += placement[:3, 1] * lift
        points = humanoid_points(scene.node_models["face"], placement, pose, intent)
        if space == "target":
            points -= (placement @ pose[scene.bones(scene.node_models["face"])["head"]["node"]])[:3, 3]
        return np.array([points.min(axis=0) - FRAMING_MARGIN, points.max(axis=0) + FRAMING_MARGIN])

    def test_fixed_camera_selects_face_and_bust_points_without_a_target_bone(self):
        self.doc["nodes"]["face"]["translation"] = [.25, .1, -.2]
        for intent in ("face", "bust"):
            self.doc["shots"][0]["intent"] = intent
            self.write()
            expected = self.expected(intent)
            box = framing_boxes(Scene(self.path), "face")[0]
            self.assertEqual(box["space"], "world")
            np.testing.assert_allclose(box["bounds"], expected, atol=1e-12)
        self.assertLess(expected[0, 1], self.expected("face")[0, 1])

    def test_motion_camera_still_selects_face_after_target_keys_are_removed(self):
        self.doc["cameras"]["front"].update(targetNode="face", targetBone="head", target=[0, 0, 0],
                                                   motion={"type": "orbit", "degrees": 6})
        self.write()
        scene = Scene(self.path)
        self.assertNotIn("targetBone", scene.frame_inputs(0)[2])
        box = framing_boxes(scene, "face")[0]
        self.assertEqual(box["space"], "world")
        np.testing.assert_allclose(box["bounds"], self.expected("face"), atol=1e-12)

    def test_bone_relative_coordinates_are_chosen_after_the_anatomical_points(self):
        self.doc["cameras"]["front"].update(targetNode="face", targetBone="head", target=[0, 0, 0])
        self.write()
        box = framing_boxes(Scene(self.path), "face")[0]
        self.assertEqual(box["space"], "target")
        np.testing.assert_allclose(box["bounds"], self.expected("face", "target"), atol=1e-12)

    def test_explicit_correct_world_box_is_kept_even_with_a_bone_target(self):
        self.doc["nodes"]["face"]["translation"] = [.25, .1, -.2]
        self.doc["cameras"]["front"].update(targetNode="face", targetBone="head", target=[0, 0, 0])
        self.write()
        self.doc["shots"][0].update(framingBounds=self.expected("face").tolist(), framingSpace="world")
        self.write()
        raw = self.path.read_bytes()
        self.assertTrue(self.run_finalize()["unchanged"])
        self.assertEqual(self.path.read_bytes(), raw)

    def test_existing_box_defaults_to_world_without_changing_user_margin(self):
        self.doc["nodes"]["face"]["translation"] = [.25, .1, -.2]
        self.doc["cameras"]["front"].update(targetNode="face", targetBone="head", target=[0, 0, 0])
        self.write()
        bounds = self.expected("face") + [[-.02, -.02, -.02], [.02, .02, .02]]
        self.doc["shots"][0]["framingBounds"] = bounds.tolist()
        self.write()
        raw = self.path.read_bytes()
        self.assertTrue(self.run_finalize()["unchanged"])
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertNotIn("framingSpace", json.loads(raw)["shots"][0])

    def test_correct_user_margin_preserves_original_bytes_sha_and_mtime(self):
        self.write()
        bounds = self.expected("face") + [[-.02, -.02, -.02], [.02, .02, .02]]
        self.doc["shots"][0].update(framingBounds=bounds.tolist(), framingSpace="world")
        raw = b"\xef\xbb\xbf" + json.dumps(self.doc, indent=4).replace("\n", "\r\n").encode() + b"\r\n"
        self.path.write_bytes(raw)
        stamp = self.path.stat().st_mtime_ns
        result = self.run_finalize()
        self.assertTrue(result["unchanged"])
        self.assertEqual(result["updatedShots"], [])
        self.assertEqual(result["sceneSha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertEqual(self.path.stat().st_mtime_ns, stamp)
        report = verify_finalization(self.path.with_suffix(".framing.json"), result["sceneSha256"], self.doc)
        self.assertEqual(report["checkedFrames"], 6)

    def test_moving_boundary_expands_the_previous_cut_and_drops_excluded_face_extremes(self):
        self.doc["nodes"]["face"]["translation"] = {"keys": [
            {"frame": 0, "value": [0, 0, 0]}, {"frame": 2, "value": [3, 0, 0]},
            {"frame": 3, "value": [0, 0, 0]}], "interpolation": "STEP"}
        self.doc["shots"] = [{"start": 0, "camera": "front", "intent": "full_body"},
                              {"start": 2, "camera": "front", "intent": "face"}]
        self.write()
        self.run_finalize()
        self.doc = json.loads(self.path.read_bytes())
        before = copy.deepcopy(self.doc["shots"])
        self.doc["shots"][1]["start"] = 3
        self.write()
        result = self.run_finalize()
        after = json.loads(self.path.read_bytes())["shots"]
        self.assertEqual(result["updatedShots"], [0, 1])
        self.assertGreater(after[0]["framingBounds"][1][0], before[0]["framingBounds"][1][0] + 2)
        self.assertLess(after[1]["framingBounds"][1][0], before[1]["framingBounds"][1][0] - 2)
        report = json.loads(self.path.with_suffix(".framing.json").read_bytes())
        self.assertEqual([(s["start"], s["end"]) for s in report["shots"]], [(0, 3), (3, 6)])
        self.assertEqual(report["shots"][1]["reason"], "shot-range")

    def test_user_expanded_face_box_survives_a_boundary_change_if_it_is_still_correct(self):
        self.doc["shots"] = [{"start": 0, "camera": "front", "intent": "face"},
                              {"start": 2, "camera": "front", "intent": "face"}]
        self.write()
        bounds = self.expected("face") + [[-.01, -.01, -.01], [.01, .01, .01]]
        for shot in self.doc["shots"]:
            shot.update(framingBounds=bounds.tolist(), framingSpace="world")
        self.write()
        self.run_finalize()
        self.doc["shots"][1]["start"] = 3
        self.write()
        raw = self.path.read_bytes()
        self.assertTrue(self.run_finalize()["unchanged"])
        self.assertEqual(self.path.read_bytes(), raw)

    def test_report_without_calculated_bounds_does_not_prove_a_box_is_automatic(self):
        self.doc["shots"][0]["intent"] = "bust"
        self.write()
        self.run_finalize()
        report_path = self.path.with_suffix(".framing.json")
        report = json.loads(report_path.read_bytes())
        del report["shots"][0]["calculatedBounds"]
        report_path.write_text(json.dumps(report))
        self.doc = json.loads(self.path.read_bytes())
        self.doc["shots"][0]["intent"] = "face"
        self.write()
        raw = self.path.read_bytes()
        self.assertTrue(self.run_finalize()["unchanged"])
        self.assertEqual(self.path.read_bytes(), raw)

    def test_stale_full_body_box_on_a_face_shot_is_replaced_with_the_face_box(self):
        self.doc["shots"][0].update(framingBounds=[[-10, -10, -10], [10, 10, 10]], framingSpace="world")
        self.write()
        expected = self.expected("face")
        result = self.run_finalize()
        self.assertEqual(result["updatedShots"], [0])
        np.testing.assert_allclose(json.loads(self.path.read_bytes())["shots"][0]["framingBounds"], expected)
        report = json.loads(self.path.with_suffix(".framing.json").read_bytes())
        self.assertEqual(report["shots"][0]["reason"], "lower-body-in-closeup")

    def test_previous_automatic_bust_box_is_recomputed_when_intent_changes_to_face(self):
        self.doc["shots"][0]["intent"] = "bust"
        self.write()
        self.run_finalize()
        self.doc = json.loads(self.path.read_bytes())
        before = copy.deepcopy(self.doc["shots"][0]["framingBounds"])
        self.doc["shots"][0]["intent"] = "face"
        self.write()
        expected = self.expected("face")
        self.assertEqual(self.run_finalize()["updatedShots"], [0])
        after = json.loads(self.path.read_bytes())["shots"][0]["framingBounds"]
        np.testing.assert_allclose(after, expected)
        self.assertGreater(after[0][1], before[0][1])
        report = json.loads(self.path.with_suffix(".framing.json").read_bytes())
        self.assertEqual(report["shots"][0]["reason"], "shot-intent")

    def test_previous_automatic_box_follows_changed_poses_without_a_boundary_change(self):
        self.doc["nodes"]["face"]["translation"] = {"keys": [
            {"frame": 0, "value": [0, 0, 0]}, {"frame": 2, "value": [3, 0, 0]},
            {"frame": 3, "value": [0, 0, 0]}], "interpolation": "STEP"}
        self.write()
        self.run_finalize()
        self.doc = json.loads(self.path.read_bytes())
        self.doc["nodes"]["face"]["translation"] = [0, 0, 0]
        self.write()
        self.assertEqual(self.run_finalize()["updatedShots"], [0])
        report = json.loads(self.path.with_suffix(".framing.json").read_bytes())
        self.assertEqual(report["shots"][0]["reason"], "pose-envelope")
        np.testing.assert_allclose(report["shots"][0]["bounds"], self.expected("face"))

    def test_finalize_cli_does_not_recompile_and_edited_stage_invalidates_the_record(self):
        self.write()
        process = subprocess.run([sys.executable, str(Path(__file__).with_name("verify_phase5_package.py")),
                                  "finalize", "--scene", str(self.path), "--node", "face"], capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        result = json.loads(process.stdout)
        self.assertFalse((self.root / "dance.json").exists())
        self.assertFalse((self.root / "score.json").exists())
        doc = json.loads(self.path.read_bytes())
        verify_finalization(self.path.with_suffix(".framing.json"), result["sceneSha256"], doc)
        doc["light"]["ambient"] = .9
        changed = json.dumps(doc).encode()
        with self.assertRaisesRegex(ValueError, "確定後"):
            verify_finalization(self.path.with_suffix(".framing.json"), hashlib.sha256(changed).hexdigest(), doc)
