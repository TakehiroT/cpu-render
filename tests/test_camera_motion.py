"""実描画に使う軌道の等速性、シーク、フレーミング、骨追従を検査する。"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from expression_fixture import build, scene as face_scene
from test_scene import fixture

from camera_motion import Rail, follow, move, projected_bounds
from scene import Scene
from scene_draw import camera_matrix


class CameraMotionTests(unittest.TestCase):
    def test_equal_speed_and_tangent_through_join(self):
        for kind, points in (
            ("catmullRom", [[0, 1, 0], [0.3, 1.1, 0.2], [2, 1.5, -0.1], [3, 1.2, 1]]),
            (
                "bezier",
                [
                    [0, 0, 0],
                    [0.1, 1, 0],
                    [0.7, 1, 0],
                    [1, 1, 0],
                    [1.3, 1, 0],
                    [3, 0.2, 0],
                    [3.5, 0.5, 0],
                ],
            ),
        ):
            rail = Rail(kind, points)
            distances = np.array([rail.at(t) for t in np.linspace(0, 1, 301)])
            delta = np.diff(distances, axis=0)
            speeds = np.linalg.norm(delta, axis=1)
            self.assertLess(speeds.std() / speeds.mean(), 0.002)
            steps = delta / speeds[:, None]
            self.assertGreater((steps[:-1] * steps[1:]).sum(axis=1).min(), 0.99)
            np.testing.assert_allclose(
                distances[[0, -1]], [points[0], points[-1]], atol=1e-12
            )

    def test_beat_shake_bone_follow_and_independent_render(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            doc = face_scene("face.vrm", build(root / "face.vrm"), frames=16)
            doc["nodes"]["face"]["clips"] = [{"gltf": "nod", "start": 0, "end": 16}]
            cam = doc["cameras"]["front"]
            cam.update(
                targetNode="face",
                targetBone="head",
                target=[0.02, 0, 0],
                followRadius=3,
                shake={"seed": 17, "meters": 0.06, "beatDecay": 8},
                motion={"type": "orbit", "degrees": 6},
            )
            p = Scene(root / "scene.json", json.dumps(doc).encode())
            expected = {f: p.frame(f) for f in range(16)}
            q = Scene(root / "scene.json", json.dumps(doc).encode())
            for f in (15, 3, 0, 9, 5):
                np.testing.assert_array_equal(q.frame(f), expected[f])
                cam_at = q.frame_inputs(f)[2]
                target = follow(
                    f, 0, 16, 3, lambda i: q.anchor_at("face", "head", i)
                ) + [0.02, 0, 0]
                np.testing.assert_allclose(cam_at["target"], target)
            static = dict(cam)
            static.pop("shake")
            doc["cameras"]["front"] = static
            plain = Scene(root / "off.json", json.dumps(doc).encode())

            def magnitude(i):
                return np.linalg.norm(
                    p.frame_inputs(i)[2]["eye"] - plain.frame_inputs(i)[2]["eye"]
                )

            self.assertGreater(magnitude(0), magnitude(11) * 50)
            self.assertGreater(magnitude(12), magnitude(11) * 50)

    def test_dolly_zoom_holds_subject_plane_and_changes_background(self):
        target = np.zeros(3)
        eye = np.array([0.0, 0.0, 3.0])
        subject = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, -3.0]])

        def x(eye, target, fov):
            m = camera_matrix(eye, target, fov, 1, 0.01, 30)
            pts = subject @ m[:, :3].T + m[:, 3]
            return pts[:, 0] / pts[:, 3]

        original = x(eye, target, 45)
        changed = x(*move(eye, target, 45, {"type": "dolly_zoom", "meters": 1}, 1))
        self.assertAlmostEqual(original[0], changed[0])
        self.assertGreater(abs(original[1] - changed[1]), 0.05)
        self.assertFalse(
            projected_bounds([[0, 0, 5]], camera_matrix(eye, target, 45, 1, 0.01, 30))[
                "inside"
            ]
        )

    def test_subject_bounds_include_children_and_mark_crop(self):
        doc = fixture()
        project = Scene(Path("fixture.json"), json.dumps(doc).encode())
        self.assertTrue(project.bounds(0, ["root"])["root"]["inside"])
        doc["cameras"]["front"]["fov"] = 4
        cropped = Scene(Path("crop.json"), json.dumps(doc).encode())
        self.assertFalse(cropped.bounds(0, ["root"])["root"]["inside"])

    def test_unused_vertex_does_not_expand_subject_and_invalid_rail_is_rejected(self):
        from unittest.mock import patch

        doc = fixture()
        project = Scene(Path("fixture.json"), json.dumps(doc).encode())
        geometry = project.frame_geometry(0)
        batches = geometry[4]
        for batch in batches:
            batch.pos = np.vstack((batch.pos, [900, 0, 0]))
        with patch.object(project, "frame_geometry", return_value=geometry):
            self.assertTrue(project.bounds(0, ["root"])["root"]["inside"])
        doc["cameras"]["front"]["motion"] = {
            "type": "bezier",
            "points": [[0, 0, 0], [1, 2, 3]],
        }
        with self.assertRaisesRegex(ValueError, "3n"):
            Scene(Path("invalid.json"), json.dumps(doc).encode())
