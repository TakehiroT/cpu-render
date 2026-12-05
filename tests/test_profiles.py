import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from profiles import humanoid_points, reframe
from scene import open_project
from scene_draw import camera_matrix
from test_spring_bone import ribbon_document, write_glb, scene_document


class ProfileTests(unittest.TestCase):
    def test_face_and_bust_follow_performing_anatomy(self):
        positions = {"head": [0, 1.6, 0], "leftEye": [0.04, 1.68, 0.08],
                     "rightEye": [-0.04, 1.68, 0.08], "chest": [0, 1.2, 0],
                     "hips": [0, 0.85, 0], "leftUpperArm": [0.23, 1.4, 0],
                     "rightUpperArm": [-0.23, 1.4, 0], "leftHand": [1.2, 2.4, 0]}
        bones = {name: {"node": i} for i, name in enumerate(positions)}
        model = SimpleNamespace(doc={"extensions": {"VRMC_vrm": {"humanoid": {"humanBones": bones}}}})
        pose = [np.eye(4) for _ in bones]
        for matrix, position in zip(pose, positions.values()):
            matrix[:3, 3] = position
        face = humanoid_points(model, np.eye(4), pose, "face")
        bust = humanoid_points(model, np.eye(4), pose, "bust")
        self.assertTrue(np.all(face[:, 1] > 1.5))
        self.assertLess(bust[:, 1].min(), 1.1)
        self.assertLess(bust[:, 0].max(), 0.3)
        pose[bones["leftHand"]["node"]][:3, 3] += 1
        np.testing.assert_array_equal(face, humanoid_points(model, np.eye(4), pose, "face"))

    def test_off_center_safe_area_perspective(self):
        cam = {"eye": [2, 1, 3], "fov": 40}
        points = np.random.default_rng(41).normal(size=(300, 3))
        eye, target = reframe(
            cam, np.zeros(3), points, 9 / 16, [0.12, 0.07, 0.81, 0.72]
        )
        m = camera_matrix(eye, target, 40, 9 / 16, 0.02, 100.0)
        v = points @ m[:, :3].T + m[:, 3]
        screen = v[:, :2] / v[:, 3, None] * [0.5, -0.5] + 0.5
        self.assertTrue(
            (
                (screen >= [0.12 - 1e-8, 0.07 - 1e-8])
                & (screen <= [0.81 + 1e-8, 0.72 + 1e-8])
            ).all()
        )

    def test_reframing_extends_a_short_far_plane(self):
        from itertools import product

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_glb(root / "ribbon.glb", ribbon_document())
            doc = scene_document()
            doc["nodes"]["doll"].pop("springBone", None)
            doc["profiles"] = {"vertical": {"resolution": [90, 160]}}
            low, high = [-1, 0, -0.1], [1, 2, 0.1]
            doc["shots"][0]["framingBounds"] = [low, high]
            doc["cameras"][doc["shots"][0]["camera"]] = {
                "eye": [0, 1, 2], "target": [0, 1, 0], "fov": 40, "far": 3}
            path = root / "stage.json"
            path.write_text(json.dumps(doc))
            scene = open_project(path, profile="vertical").locate(0)[1]
            mvp = scene.frame_geometry(0)[5]
            corners = np.array(list(product(*zip(low, high))))
            clip = corners @ mvp[:, :3].T + mvp[:, 3]
            self.assertTrue((clip[:, 3] > 3).all())
            self.assertTrue((np.abs(clip[:, :3]) < clip[:, 3, None]).all())

    def test_shot_volume_holds_the_camera_across_subject_motion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_glb(root / "ribbon.glb", ribbon_document())
            doc = scene_document()
            doc["nodes"]["doll"].pop("springBone", None)
            doc["profiles"] = {"short": {"resolution": [90, 160]}}
            doc["shots"][0]["framingBounds"] = [[-2, -0.2, -1], [2, 3, 1]]
            path = root / "stage.json"
            path.write_text(json.dumps(doc))
            view = open_project(path, profile="short")
            scene = view.locate(0)[1]
            np.testing.assert_array_equal(scene.frame_geometry(0)[5], scene.frame_geometry(8)[5])
            keys = scene.frame_dependencies(0)["framing"]
            doc["shots"][0]["framingBounds"][1][0] = 3
            path.write_text(json.dumps(doc))
            other = open_project(path, profile="short").locate(0)[1]
            self.assertNotEqual(keys, other.frame_dependencies(0)["framing"])

    def test_same_bake_independent_vertical_render_and_excerpt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_glb(root / "ribbon.glb", ribbon_document())
            d = scene_document()
            d["profiles"] = {
                "wide": {"resolution": [160, 90]},
                "short": {"resolution": [90, 160], "excerpt": ["1:2", "1:3"]},
            }
            d["timeline"] = {"tempo": {"bpm": 120}, "tracks": []}
            p = root / "scene.json"
            p.write_text(json.dumps(d))
            wide, short = [open_project(p, profile=n) for n in ("wide", "short")]
            a, b = [next(iter(view.scenes.values())) for view in (wide, short)]
            self.assertEqual(a.springs["doll"].key, b.springs["doll"].key)
            self.assertEqual(
                a.springs["doll"].bake(lambda f: a.spring_sample("doll", f))["status"],
                "baked",
            )
            self.assertEqual(
                b.springs["doll"].bake(lambda f: b.spring_sample("doll", f))["status"],
                "reused",
            )
            self.assertEqual(short.frames, 12)
            self.assertEqual(short.locate(0)[2], 12)
            self.assertEqual(short.frame(0).shape, (160, 90, 3))
            self.assertTrue(short.bounds(0, ["doll"])["doll"]["inside"])
            np.testing.assert_array_equal(short.frame(0), b.frame(12))
            self.assertNotEqual(
                a.frame_geometry(12)[5][0, 0], b.frame_geometry(12)[5][0, 0]
            )
