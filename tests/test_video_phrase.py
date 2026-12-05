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

    def test_partial_hand_occlusion_retains_observed_span_and_rejects_sparse_noise(self):
        raw = records(30)
        # 右手を先頭18フレーム(60%)観測・末尾12フレームを遮蔽(背中側)にしても破棄せず活かす
        hand = raw[0]["hands"]["left"]["world"]
        for i in range(18):
            raw[i]["hands"]["right"] = {"world": hand, "confidence": 0.9}
        doc, report = clean(raw, 2, 30, {}, "CC-BY-3.0")
        validate(doc)
        self.assertTrue(report["hands"]["right"]["included"])
        self.assertEqual(len(report["hands"]["right"]["interpolatedFrames"]), 12)
        self.assertIn("rightPalmLateral", doc["frames"][0]["bones"])
        self.assertIn("rightIndexDistal", doc["frames"][0]["bones"])
        # 20%未満のまばらな誤検出は採用しない
        sparse = records(30)
        for i in (0, 5, 10, 15, 20):
            sparse[i]["hands"]["right"] = {"world": hand, "confidence": 0.9}
        _, sparse_report = clean(sparse, 2, 30, {}, "CC-BY-3.0")
        self.assertFalse(sparse_report["hands"]["right"]["included"])


class PhraseCompileTests(unittest.TestCase):
    def test_phrase_clip_grounds_wide_stance_and_aligns_palm_roll(self):
        import test_choreography as fixture
        from choreography import Skeleton
        from phrase_motion import PhraseClip, _hand_frame_rotation
        from scene import Scene

        f = fixture.ChoreographyTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        sk = Skeleton(Scene(f.path).node_models["dancer"])
        # 開脚・膝曲げ＋掌を90度ロールさせたフレーズを作成
        raw = records(10)
        for row in raw:
            pts = np.asarray(row["body"], float)
            # 大きく開脚して腰〜足裏の垂直距離を縮める
            pts[25] = [0.45, 0.65, 0.15]
            pts[27] = [0.65, 0.25, 0.05]
            pts[26] = [-0.45, 0.65, 0.15]
            pts[28] = [-0.65, 0.25, 0.05]
            row["body"] = pts.tolist()
            # 左手: 手首→中指が +X、小指→人差し指が +Y（掌が -Z 向き、通常バインドから90度回転）
            h = np.zeros((21, 3))
            h[9] = [0.08, 0.0, 0.0]
            h[5] = [0.08, 0.03, 0.0]
            h[17] = [0.08, -0.03, 0.0]
            for base, y_off in ((1, 0.04), (5, 0.03), (9, 0.0), (13, -0.015), (17, -0.03)):
                for k in range(4):
                    h[base + k] = [0.08 + 0.02 * k, y_off, 0.0]
            row["hands"]["left"] = {"world": h.tolist(), "confidence": 0.95}
        doc, _ = clean(raw, 2, 10, {}, "CC-BY-3.0")
        phrase = f.folder / "wide_palm.phrase.json"
        phrase.write_text(json.dumps(doc))
        for intensity in (1.0, 0.5):
            clip = PhraseClip(sk, phrase, {"intensity": intensity})
            worlds = clip.at(0.5)
            sole_ys = [
                float((worlds[sk.bones[k]] @ sole)[1])
                for k, sole in sk.soles.items()
                if k in sk.bones
            ]
            self.assertAlmostEqual(min(sole_ys), 0.0, places=4)
        # 掌ロール2軸アラインを合成スケルトンで直接検証（ミラー含む左右両手）
        for side, sign in (("left", 1.0), ("right", -1.0)):
            fake_sk = SimpleNamespace(
                bones={
                    side + "Hand": 0,
                    side + "MiddleProximal": 1,
                    side + "IndexProximal": 2,
                    side + "LittleProximal": 3,
                }
            )
            worlds = {i: np.eye(4) for i in range(4)}
            worlds[1][:3, 3] = [sign * 0.08, 0.0, 0.0]
            worlds[2][:3, 3] = [sign * 0.08, 0.0, 0.03]
            worlds[3][:3, 3] = [sign * 0.08, 0.0, -0.03]
            rot = _hand_frame_rotation(
                fake_sk,
                worlds,
                0,
                side,
                np.array([sign, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
            )
            self.assertIsNotNone(rot)
            self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=5)
            new_fwd = rot @ worlds[1][:3, 3]
            new_lat = rot @ (worlds[2][:3, 3] - worlds[3][:3, 3])
            np.testing.assert_allclose(new_fwd / np.linalg.norm(new_fwd), [sign, 0, 0], atol=1e-5)
            np.testing.assert_allclose(new_lat / np.linalg.norm(new_lat), [0, 1, 0], atol=1e-5)

    def test_root_translation_captures_stepping_back_and_horizontal_shift(self):
        import test_choreography as fixture
        from choreography import Skeleton
        from phrase_motion import PhraseClip
        from scene import Scene

        f = fixture.ChoreographyTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        sk = Skeleton(Scene(f.path).node_models["dancer"])
        raw = records(12)
        # f0..3 静止、f4..7 で両足ジャンプして後ろへ下がる＋右へ移動、f8..11 静止
        for idx, row in enumerate(raw):
            pts = np.asarray(row["body"], float)
            u = max(0.0, min(1.0, (idx - 3) / 4.0))
            z_dist = 1.6 + 0.8 * u
            x_shift = -0.15 + 0.30 * u
            # ジャンプ中(f4..7)は足も画面上でしっかり動くように高さを変える
            y_lift = 0.25 * np.sin(np.pi * u)
            focal = 0.85
            aspect = 9.0 / 16.0
            sx = 0.5 + (focal * (pts[:, 0] + x_shift) / z_dist) / aspect
            sy = 0.5 - (focal * (pts[:, 1] + y_lift - 1.0) / z_dist)
            row["screen"] = np.column_stack(
                [sx, sy, np.zeros(33), np.ones(33)]
            ).tolist()
            row["imageSize"] = [1080, 1920]
        doc, _ = clean(raw, 2, 12, {}, "CC-BY-3.0")
        validate(doc)
        self.assertIn("rootTranslation", doc["frames"][0])
        t_front = np.asarray(doc["frames"][0]["rootTranslation"])
        t_back = np.asarray(doc["frames"][-1]["rootTranslation"])
        # 先頭は原点スタート（クリップ間の段差ワープを防ぐ）
        np.testing.assert_allclose(t_front, [0.0, 0.0, 0.0], atol=1e-5)
        # 後ろへ下がると Z が大きく減少（負方向）、右へ動くと X が増加
        self.assertLess(t_back[2] - t_front[2], -0.35)
        self.assertGreater(t_back[0] - t_front[0], 0.12)
        phrase = f.folder / "step_back.phrase.json"
        phrase.write_text(json.dumps(doc))
        clip = PhraseClip(sk, phrase, {"intensity": 1.0})
        hip = sk.bones["hips"]
        w_front = clip.at(0.0)
        w_back = clip.at(1.0)
        self.assertLess(w_back[hip][2, 3] - w_front[hip][2, 3], -0.35)
        # ミラー時は X 反転・Z 保持
        m_clip = PhraseClip(sk, phrase, {"intensity": 1.0, "mirror": True})
        mw_front = m_clip.at(0.0)
        mw_back = m_clip.at(1.0)
        self.assertLess(mw_back[hip][2, 3] - mw_front[hip][2, 3], -0.35)
        self.assertLess(mw_back[hip][0, 3] - mw_front[hip][0, 3], -0.12)
        # 接地は保たれる
        sole_ys = [
            float((w_back[sk.bones[k]] @ sole)[1])
            for k, sole in sk.soles.items()
            if k in sk.bones
        ]
        self.assertAlmostEqual(min(sole_ys), 0.0, places=4)

    def test_tilted_or_turned_frame0_does_not_skew_subsequent_upright_frames(self):
        from gltf import local_matrix

        raw = records(10)
        # frame 0..2 を90度横向き＋30度傾けた状態にしても、後半の直立正面フレームは正面・鉛直のまま保たれる
        rot90 = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        tilt30 = np.array(
            [
                [np.cos(np.radians(30)), -np.sin(np.radians(30)), 0.0],
                [np.sin(np.radians(30)), np.cos(np.radians(30)), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        m0 = rot90 @ tilt30
        for i in range(3):
            pts = np.asarray(raw[i]["body"], float)
            hip_mid = 0.5 * (pts[23] + pts[24])
            raw[i]["body"] = (hip_mid + (pts - hip_mid) @ m0.T).tolist()
        doc, _ = clean(raw, 2, 10, {}, "LicenseRef-User-Owned")
        validate(doc)
        # 後半(直立正面フレーム)の rootRotation は単位回転（正面＋鉛直）に一致する
        q_upright = doc["frames"][-1]["rootRotation"]
        rot_upright = local_matrix({"rotation": q_upright})[:3, :3]
        np.testing.assert_allclose(rot_upright, np.eye(3), atol=1e-4)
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
