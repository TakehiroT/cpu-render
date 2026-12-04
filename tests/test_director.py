"""視線の遮蔽判定、追従時の構図、編集表の制約を検査する。"""

import itertools
import unittest
from types import SimpleNamespace

import numpy as np

from director import eye_visibility, full_body_cameras, smooth_target
from shot_editor import validate


class DirectorTests(unittest.TestCase):
    def test_nearer_geometry_can_hide_one_iris(self):
        raster = SimpleNamespace(ids=np.array([[11] * 24, [31] * 24]))
        ranges = [(10, 15), (30, 35)]
        self.assertEqual(eye_visibility(raster, ranges), 1)
        raster.ids[0, :] = 20
        self.assertEqual(eye_visibility(raster, ranges), 0)

    def test_target_tracking_limits_drift_at_cut_and_during_fast_move(self):
        anchors = np.zeros((8, 3))
        anchors[3:, 0] = 1
        centers = np.asarray(smooth_target(anchors, 3, 0.025))
        self.assertLessEqual(np.linalg.norm(centers - anchors, axis=1).max(), 0.025001)
        self.assertTrue(0 < centers[2, 0] < 0.03)
        np.testing.assert_allclose(centers[-1], anchors[-1])

    def test_travelling_full_body_keeps_scale_and_extremities_in_frame(self):
        box = np.array(
            list(itertools.product((-0.32, 0.32), (0.0, 1.65), (-0.14, 0.14)))
        )
        travel = np.linspace(0, 3, 50)
        boxes = box + np.column_stack((travel, travel * 0, travel / 3))[:, None, :]
        cameras = full_body_cameras(boxes, 1 / 30, 0.75, 4)
        for points, mvp in zip(boxes, cameras, strict=True):
            clip = points @ mvp[:, :3].T + mvp[:, 3]
            ndc = clip[:, :3] / clip[:, 3:]
            self.assertLess(abs(ndc).max(), 1)
            self.assertGreater(np.ptp(ndc[:, 1]), 1.5)

    def test_face_shot_needs_one_common_visible_angle(self):
        windows = [
            {"start": 0, "end": 15, "views": {"0": {"visibility": 1, "facing": 1}}},
            {"start": 15, "end": 30, "views": {"35": {"visibility": 1, "facing": 1}}},
        ]
        with self.assertRaisesRegex(ValueError, "共通"):
            validate(
                [{"window": 0, "size": "顔アップ", "reason": "正面"}], windows, 1 / 30
            )
