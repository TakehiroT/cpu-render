"""ML境界後の固定フレーズをモックで検証。実推定の証跡とは分離する。"""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from phrase_motion import validate
from video_phrase import clean, fill_track, register


def records(count=30):
    points = np.zeros((33, 3))
    points[0] = [0, 1.8, 0.1]
    for side, sign, ids in [
        ("left", 1, [11, 13, 15, 17, 19, 23, 25, 27, 29, 31]),
        ("right", -1, [12, 14, 16, 18, 20, 24, 26, 28, 30, 32]),
    ]:
        for i, v in zip(
            ids,
            [
                [0.2, 1.5, 0],
                [0.4, 1.3, 0.05],
                [0.55, 1.2, 0.1],
                [0.6, 1.2, 0.15],
                [0.6, 1.21, 0.18],
                [0.1, 1, 0],
                [0.1, 0.5, 0],
                [0.1, 0, 0],
                [0.1, 0, -0.05],
                [0.1, 0, 0.12],
            ],
        ):
            points[i] = [v[0] * sign, v[1], v[2]]
    hand = [[i * 0.01, 0, 0.002 * i] for i in range(21)]
    return [
        {
            "body": points.tolist(),
            "confidence": 0.99,
            "hands": {"left": {"world": hand, "confidence": 0.9}},
        }
        for _ in range(count)
    ]


class CaptureBoundaryTests(unittest.TestCase):
    def test_clean_keeps_observed_hand_and_reports_absent_side(self):
        raw = records()
        raw[10]["body"] = None
        raw[11]["hands"] = {}
        doc, report = clean(
            raw, 2, 30, {"videoSha256": "0" * 64}, "LicenseRef-User-Owned"
        )
        validate(doc)
        self.assertTrue(report["hands"]["left"]["included"])
        self.assertFalse(report["hands"]["right"]["included"])
        self.assertIn(10, report["interpolatedBodyFrames"])
        self.assertIn("leftIndexDistal", doc["frames"][15]["bones"])
        self.assertNotIn("rightIndexDistal", doc["frames"][15]["bones"])
        self.assertEqual(
            doc,
            clean(raw, 2, 30, {"videoSha256": "0" * 64}, "LicenseRef-User-Owned")[0],
        )

    def test_long_gaps_and_missing_hands_are_not_fabricated(self):
        raw = records()
        for i in range(10, 15):
            raw[i]["body"] = None
        with self.assertRaisesRegex(ValueError, "欠測"):
            clean(raw, 2, 30, {}, "MIT")
        raw = records()
        for row in raw:
            row["hands"] = {}
        with self.assertRaisesRegex(ValueError, "手指"):
            clean(raw, 2, 30, {}, "MIT")
        doc, report = clean(raw, 2, 30, {}, "MIT", allow_no_hands=True)
        self.assertFalse(report["hands"]["left"]["included"])
        self.assertTrue(doc["frames"])

    def test_unknown_keys_license_and_invalid_vectors_rejected(self):
        doc, _ = clean(records(), 2, 30, {}, "MIT")
        for kind in ("unknown", "license", "vector", "nan"):
            changed = copy.deepcopy(doc)
            if kind == "unknown":
                changed["unknown"] = 1
            elif kind == "license":
                changed["license"]["asset"] = "CC-BY-NC-4.0"
            elif kind == "vector":
                changed["frames"][0]["bones"]["leftHand"] = [0, 0, 0]
            else:
                changed["frames"][0]["rootRotation"] = [float("nan"), 0, 0, 1]
            with self.assertRaises(ValueError):
                validate(changed)

    def test_crop_extends_beyond_wrist_to_include_fingertips(self):
        from video_phrase import hand_roi

        points = [SimpleNamespace(x=0.0, y=0.0) for _ in range(33)]
        points[11] = SimpleNamespace(x=0.4, y=0.4)
        points[12] = SimpleNamespace(x=0.58, y=0.4)
        points[14] = SimpleNamespace(x=350 / 1080, y=380 / 1440)
        points[16] = SimpleNamespace(x=209 / 1080, y=282 / 1440)
        left, top, right, bottom = hand_roi(points, 16, 1080, 1440)
        self.assertTrue(left < 60 < right)
        self.assertTrue(top < 210 < bottom)
        self.assertTrue(left < 209 < right)

    def test_gap_limit_counts_prefix_suffix_and_internal_holes(self):
        self.assertIsNone(fill_track([None] * 4 + [[1, 2, 3]], 3)[0])
        self.assertIsNone(fill_track([[1, 2, 3]] + [None] * 4, 3)[0])
        filled, _ = fill_track([[0, 0, 0], None, [2, 4, 6]], 1)
        np.testing.assert_array_equal(filled[1], [1, 2, 3])


class PhraseCompileTests(unittest.TestCase):
    def test_register_compile_bake_and_exact_repeat(self):
        import test_choreography as fixture
        from score_compile import compile_score, physical_gate
        from scene import Scene

        f = fixture.ChoreographyTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        doc, _ = clean(records(24), 2, 24, {}, "MIT")
        phrase = f.folder / "wave.phrase.json"
        phrase.write_text(json.dumps(doc))
        score = {
            "version": 1,
            "music": {"bpm": 120},
            "durationBeats": 2,
            "sections": [
                {
                    "id": "verse",
                    "kind": "Verse",
                    "startBeat": 0,
                    "endBeat": 2,
                    "moves": [{"move": "step_touch", "startBeat": 0, "endBeat": 2}],
                }
            ],
        }
        original = f.folder / "original-score.json"
        original.write_text(json.dumps(score))
        out = f.folder / "registered.json"
        result = register(
            SimpleNamespace(
                input=phrase,
                score=original,
                name="video_wave",
                replace="step_touch",
                out=out,
            )
        )
        self.assertEqual(result["replaced"], 1)
        info = compile_score(out, f.path, "dancer", f.folder / "compiled", bake=True)
        scene = Scene(Path(info["scene"]))
        motion = scene.choreos["dancer"]
        motion.load()
        first = motion.path.read_bytes()
        expected = {i: motion.digest(i) for i in range(scene.frames)}
        for i in reversed(range(scene.frames)):
            self.assertEqual(motion.digest(i), expected[i])
        motion.path.unlink()
        motion.data = None
        motion.bake()
        self.assertEqual(first, motion.path.read_bytes())
        self.assertTrue(physical_gate(scene)["ok"])
        before = phrase.read_bytes()
        with self.assertRaises(ValueError):
            register(
                SimpleNamespace(
                    input=phrase, score=out, name="video_wave", replace=None, out=phrase
                )
            )
        self.assertEqual(before, phrase.read_bytes())

    def test_verified_model_hash_mismatch_is_rejected(self):
        from phrase_models import models, MODELS

        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            for model in MODELS.values():
                (p / model["file"]).write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "確認済み"):
                models(p)


class HandAssociationTests(unittest.TestCase):
    def points(self, visibility=0, presence=1):
        points = [
            SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=1.0, presence=1.0)
            for _ in range(33)
        ]
        points[11].x = 0.4
        points[12].x = 0.6
        points[13].x = 0.6
        points[14].x = 0.7
        points[15].x = 0.7
        points[15].visibility = visibility
        points[15].presence = presence
        points[16].x = 0.8
        return points

    def candidate(self, x=0.8):
        return {
            "screen": [[x + i * 0.0001, 0.5 + i * 0.0001] for i in range(21)],
            "world": records()[0]["hands"]["left"]["world"],
            "confidence": 0.99,
            "label": "Right",
            "crop": False,
        }

    def test_visibility_presence_and_one_to_one_deduplication(self):
        from video_phrase import associate_hands

        for visibility, presence in [(0, 1), (1, 0), (1, 1)]:
            points = self.points(visibility, presence)
            candidate = self.candidate()
            duplicate = copy.deepcopy(candidate)
            duplicate["crop"] = True
            result = associate_hands([candidate, duplicate], points, 100, 100)
            self.assertEqual(set(result), {"right"})
        points = self.points(1, 1)
        points[15].x = 0.8
        self.assertEqual(
            set(
                associate_hands([self.candidate(), self.candidate()], points, 100, 100)
            ),
            {"right"},
        )

    def test_crop_landmarks_are_transformed_into_original_image(self):
        from video_phrase import hand_candidates

        result = SimpleNamespace(
            hand_landmarks=[[SimpleNamespace(x=0.75, y=0.5) for _ in range(21)]],
            hand_world_landmarks=[
                [SimpleNamespace(x=0.0, y=0.0, z=0.0) for _ in range(21)]
            ],
            handedness=[[SimpleNamespace(score=0.9, category_name="Right")]],
        )
        candidate = hand_candidates(result, 100, 100, (20, 10, 100, 90))[0]
        np.testing.assert_allclose(candidate["screen"][0], [0.8, 0.5])

    def test_fake_mediapipe_does_not_duplicate_visible_right_into_hidden_left(self):
        from unittest.mock import patch
        import sys
        from video_phrase import infer, hand_roi

        for visibility in [0, 1]:
            points = self.points(visibility)
            world = [
                SimpleNamespace(x=v[0], y=v[1], z=v[2]) for v in records()[0]["body"]
            ]
            owner = self

            class Image:
                def __init__(self, **kwargs):
                    self.data = kwargs["data"]

            class BaseOptions:
                Delegate = SimpleNamespace(CPU="CPU")

                def __init__(self, **kwargs):
                    pass

            class Task:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                @classmethod
                def create_from_options(cls, options):
                    return cls()

                def detect_for_video(self, image, timestamp):
                    return SimpleNamespace(
                        pose_landmarks=[points], pose_world_landmarks=[world]
                    )

                def detect(self, image):
                    screen = owner.candidate()["screen"]
                    if image.data.shape[:2] != (100, 100):
                        x0, y0, x1, y1 = hand_roi(points, 15, 100, 100)
                        screen = [
                            [(x * 100 - x0) / (x1 - x0), (y * 100 - y0) / (y1 - y0)]
                            for x, y in screen
                        ]
                    return SimpleNamespace(
                        hand_landmarks=[[SimpleNamespace(x=x, y=y) for x, y in screen]],
                        hand_world_landmarks=[
                            [
                                SimpleNamespace(x=x, y=y, z=z)
                                for x, y, z in owner.candidate()["world"]
                            ]
                        ],
                        handedness=[
                            [SimpleNamespace(score=0.99, category_name="Right")]
                        ],
                    )

            fake = SimpleNamespace(
                __version__="mock",
                Image=Image,
                ImageFormat=SimpleNamespace(SRGB=0),
                tasks=SimpleNamespace(
                    BaseOptions=BaseOptions,
                    vision=SimpleNamespace(
                        PoseLandmarker=Task,
                        HandLandmarker=Task,
                        PoseLandmarkerOptions=lambda **kwargs: kwargs,
                        HandLandmarkerOptions=lambda **kwargs: kwargs,
                        RunningMode=SimpleNamespace(VIDEO=0, IMAGE=1),
                    ),
                ),
            )
            with (
                patch.dict(sys.modules, {"mediapipe": fake}),
                patch(
                    "video_phrase.video_frames",
                    return_value=iter([np.zeros((100, 100, 3), np.uint8)] * 30),
                ),
            ):
                inferred, _ = infer(
                    Path("mock.mp4"),
                    0,
                    1,
                    30,
                    {"pose": {"path": "mock"}, "hand": {"path": "mock"}},
                )
            self.assertTrue(all(set(row["hands"]) == {"right"} for row in inferred))
            doc, report = clean(inferred, 2, 30, {}, "MIT")
            self.assertFalse(report["hands"]["left"]["included"])
            self.assertFalse(
                any(b.startswith("leftIndex") for b in doc["frames"][0]["bones"])
            )


class DecoderTests(unittest.TestCase):
    def test_rotated_mp4_uses_display_dimensions_and_correct_pixels(self):
        import subprocess
        from video_phrase import probe, video_frames

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = root / "base.mp4"
            rotated = root / "rotated.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=64x32:rate=10:duration=1",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(base),
                ],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-display_rotation",
                    "90",
                    "-i",
                    str(base),
                    "-c",
                    "copy",
                    str(rotated),
                ],
                check=True,
                capture_output=True,
            )
            self.assertEqual(probe(rotated)[:2], (32, 64))
            frames = list(video_frames(rotated, 0, 0.5, 10))
            self.assertEqual(len(frames), 5)
            self.assertEqual(frames[0].shape, (64, 32, 3))
            expected = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(rotated),
                    "-frames:v",
                    "1",
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                    "pipe:1",
                ],
                check=True,
                capture_output=True,
            ).stdout
            self.assertEqual(frames[0].tobytes(), expected)

    def test_large_stderr_does_not_deadlock_and_reports_decode_error(self):
        import subprocess, sys, time, threading
        from unittest.mock import patch
        from video_phrase import video_frames

        original = subprocess.Popen
        timers = []

        def process(command, **kwargs):
            self.assertNotEqual(kwargs["stderr"], subprocess.PIPE)
            child = original(
                [
                    sys.executable,
                    "-c",
                    'import sys;sys.stderr.buffer.write(b"x"*2000000);sys.stderr.flush();sys.stdout.buffer.write(bytes(24));sys.stdout.flush()',
                ],
                **kwargs,
            )
            timer = threading.Timer(3, child.kill)
            timer.start()
            timers.append(timer)
            return child

        started = time.monotonic()
        try:
            with (
                patch("video_phrase.probe", return_value=(2, 2, 1)),
                patch("video_phrase.subprocess.Popen", side_effect=process),
            ):
                with self.assertRaisesRegex(ValueError, "デコード"):
                    list(video_frames(Path("mock.mp4"), 0, 1, 2))
        finally:
            for timer in timers:
                timer.cancel()
        self.assertLess(time.monotonic() - started, 2.5)
