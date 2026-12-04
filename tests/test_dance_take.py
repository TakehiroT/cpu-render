"""検査条件を切り替えてもキャッシュ済みの黒を誤って本番へ返さない。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from dance_qa import MotionReview
from frame_cache import FrameCache


class DanceTakeTests(unittest.TestCase):
    def test_semantic_cache_repair_and_plan_agree(self):
        image = np.zeros((8, 8, 3), np.uint8)
        scene = SimpleNamespace(w=8, h=8, frames=1, frame=Mock(return_value=image))
        check = MotionReview([{"start": 0}], []).frame_error
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "frames.sqlite"
            kwargs = {"frame_key": str}
            with FrameCache(db, scene, **kwargs) as cache:
                cache.fetch(0, frame_error=MotionReview([], [(0, 1)]).frame_error)
            with FrameCache(db, scene, readonly=True, **kwargs) as cache:
                self.assertIsNone(cache.fetch(0, frame_error=check))
                self.assertEqual(cache.stats()["render_ranges"], [[0, 1]])
            with FrameCache(db, scene, **kwargs) as cache:
                with self.assertRaisesRegex(ValueError, "黒フレーム 0"):
                    cache.fetch(0, frame_error=check)
                scene.frame.return_value = image + 100
                np.testing.assert_array_equal(
                    cache.fetch(0, frame_error=check), image + 100
                )
            with FrameCache(db, scene, readonly=True, **kwargs) as cache:
                np.testing.assert_array_equal(
                    cache.fetch(0, frame_error=check), image + 100
                )
                self.assertEqual(cache.stats()["reuse_ranges"], [[0, 1]])

    def test_motion_review_respects_cuts_and_declared_black(self):
        qa = MotionReview([{"start": 0}, {"start": 2}], [(3, 4)])
        colored = np.full((12, 12, 3), 45, np.uint8)
        for f, rgb in enumerate(
            [colored, colored + 90, colored, colored * 0, colored, colored * 0]
        ):
            qa.inspect(f, rgb)
        self.assertEqual(
            [n["frame"] for n in qa.findings if n["severity"] == "error"], [5]
        )
        self.assertEqual(
            [n["frame"] for n in qa.findings if n["severity"] == "review"], [1, 5]
        )
