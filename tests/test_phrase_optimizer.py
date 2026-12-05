"""フレーズ全体軌跡最適化(phrase_optimizer.py)とラウンドトリップ計測(phrase_bench.py)の単体テスト。"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from animation import quaternion
from phrase_bench import evaluate_roundtrip
from phrase_optimizer import optimize_bone_directions
from video_phrase import clean


def _make_synthetic_records(n=30, *, z_bias=0.0, occlude_frames=(), noise_seed=42):
    """既知の滑らかな3Dダンス姿勢からMediaPipe互換のrecordsと正解フレーム列を生成する。"""
    rng = np.random.default_rng(noise_seed)
    records = []
    gt_frames = []
    for f in range(n):
        t = f / max(n - 1, 1)
        pts = np.zeros((33, 3), dtype=np.float64)
        # 腰と肩と耳と鼻
        pts[23] = [0.10, 0.0, 0.0]
        pts[24] = [-0.10, 0.0, 0.0]
        pts[11] = [0.18, 0.50, 0.0]
        pts[12] = [-0.18, 0.50, 0.0]
        pts[7] = [0.08, 0.72, 0.0]
        pts[8] = [-0.08, 0.72, 0.0]
        pts[0] = [0.0, 0.70, 0.14]  # 鼻は前方+Zへ突出
        # 腕：左腕を滑らかに上下スイング
        ang = 0.6 * math.sin(math.tau * t)
        pts[13] = pts[11] + np.array([0.28 * math.cos(ang), 0.28 * math.sin(ang), 0.02])
        pts[15] = pts[13] + np.array([0.26 * math.cos(ang + 0.3), 0.26 * math.sin(ang + 0.3), 0.03])
        pts[14] = pts[12] + np.array([-0.24, -0.14, 0.05])
        pts[16] = pts[14] + np.array([-0.18, -0.18, 0.08])
        # 脚
        pts[25] = pts[23] + np.array([0.02, -0.42, 0.04])
        pts[27] = pts[25] + np.array([0.01, -0.40, -0.04])
        pts[29] = pts[27] + np.array([0.0, -0.05, -0.03])
        pts[31] = pts[27] + np.array([0.0, -0.05, 0.12])
        pts[26] = pts[24] + np.array([-0.02, -0.42, 0.02])
        pts[28] = pts[26] + np.array([-0.01, -0.40, -0.02])
        pts[30] = pts[28] + np.array([0.0, -0.05, -0.03])
        pts[32] = pts[28] + np.array([0.0, -0.05, 0.12])
        # 手指端（手首→人差し指）
        pts[17] = pts[15] + np.array([0.04, 0.0, 0.0])
        pts[19] = pts[15] + np.array([0.06, 0.02, 0.0])
        pts[18] = pts[16] + np.array([-0.04, 0.0, 0.0])
        pts[20] = pts[16] + np.array([-0.06, 0.02, 0.0])

        # 正解骨格（耳中点ベース）
        sh_mid = 0.5 * (pts[11] + pts[12])
        hip_mid = 0.5 * (pts[23] + pts[24])
        ear_mid = 0.5 * (pts[7] + pts[8])
        gt_bones = {
            "leftUpperArm": (pts[13] - pts[11]).tolist(),
            "leftLowerArm": (pts[15] - pts[13]).tolist(),
            "rightUpperArm": (pts[14] - pts[12]).tolist(),
            "rightLowerArm": (pts[16] - pts[14]).tolist(),
            "leftUpperLeg": (pts[25] - pts[23]).tolist(),
            "leftLowerLeg": (pts[27] - pts[25]).tolist(),
            "rightUpperLeg": (pts[26] - pts[24]).tolist(),
            "rightLowerLeg": (pts[28] - pts[26]).tolist(),
            "spine": (sh_mid - hip_mid).tolist(),
            "chest": (sh_mid - hip_mid).tolist(),
            "neck": (ear_mid - sh_mid).tolist(),
            "head": (ear_mid - sh_mid).tolist(),
        }
        gt_frames.append(
            {
                "bones": gt_bones,
                "rootRotation": quaternion(np.eye(3)).tolist(),
                "rootTranslation": [0.0, 0.0, 0.0],
            }
        )

        # 2D 画面座標は高精度（微小ノイズのみ）、3D Z には単眼誇張バイアス＆遮蔽スパイクを加える
        scr = np.zeros((33, 4), dtype=np.float64)
        scr[:, 0] = 0.5 + pts[:, 0] * 0.45 + rng.normal(0.0, 0.001, 33)
        scr[:, 1] = 0.55 - pts[:, 1] * 0.45 + rng.normal(0.0, 0.001, 33)
        scr[:, 2] = -pts[:, 2]
        scr[:, 3] = 0.96

        noisy_body = pts.copy()
        noisy_body[15, 2] += z_bias + rng.normal(0.0, 0.025)
        noisy_body[13, 2] += 0.5 * z_bias + rng.normal(0.0, 0.02)
        if f in occlude_frames:
            # 遮蔽フレーム：可視性が落ち、3D推定が大きく狂う
            scr[15, 3] = 0.18
            noisy_body[15] += np.array([0.22, -0.18, 0.35])
            scr[15, 0] += 0.09

        records.append(
            {
                "body": noisy_body.tolist(),
                "screen": scr.tolist(),
                "imageSize": [540, 540],
                "hands": {},
            }
        )
    return records, gt_frames


class TestPhraseOptimizerAndBenchmark(unittest.TestCase):
    def test_optimizer_reduces_z_bias_occlusion_and_head_tilt_error(self):
        records, gt_frames = _make_synthetic_records(
            n=30, z_bias=0.22, occlude_frames=(12, 13, 14)
        )
        source = {
            "videoSha256": "0" * 64,
            "startSeconds": 0.0,
            "durationSeconds": 1.0,
            "sdk": "mediapipe",
            "sdkVersion": "0.10.35",
            "pipelineSha256": "1" * 64,
            "models": {
                "pose": {"url": "https://example.com/p", "generation": "1", "sha256": "a" * 64, "license": "Apache-2.0"},
                "hand": {"url": "https://example.com/h", "generation": "1", "sha256": "b" * 64, "license": "Apache-2.0"},
            },
        }
        base_doc, base_rep = clean(
            records, 2.0, 30, source, "LicenseRef-User-Owned",
            window=5, allow_no_hands=True, optimize=False,
        )
        opt_doc, opt_rep = clean(
            records, 2.0, 30, source, "LicenseRef-User-Owned",
            window=5, allow_no_hands=True, optimize=True,
        )
        self.assertFalse(base_rep["trajectoryOptimized"])
        self.assertTrue(opt_rep["trajectoryOptimized"])

        base_eval = evaluate_roundtrip(gt_frames, base_doc)
        opt_eval = evaluate_roundtrip(gt_frames, opt_doc)

        # 全体誤差・上肢誤差・頭部誤差・Z誤差・角加速度のすべてが改善する
        self.assertLess(opt_eval["overallBoneAngleErrorDeg"], base_eval["overallBoneAngleErrorDeg"] - 4.0)
        self.assertLess(opt_eval["upperLimbErrorDeg"], base_eval["upperLimbErrorDeg"] - 3.0)
        self.assertLess(opt_eval["headDirectionErrorDeg"], base_eval["headDirectionErrorDeg"] - 15.0)
        self.assertLess(opt_eval["depthZComponentMae"], base_eval["depthZComponentMae"])
        self.assertLess(opt_eval["predJerkDegPerF2"], base_eval["predJerkDegPerF2"])

    def test_optimizer_is_deterministic_and_preserves_symmetric_bone_lengths(self):
        records, _ = _make_synthetic_records(n=20, z_bias=0.15)
        body = np.array([r["body"] for r in records], dtype=np.float64)
        screen = np.array([r["screen"] for r in records], dtype=np.float64)
        res1 = optimize_bone_directions(body, screen, aspect=1.0)
        res2 = optimize_bone_directions(body, screen, aspect=1.0)
        self.assertEqual(res1["boneLengths"], res2["boneLengths"])
        self.assertEqual(res1["rootRotations"], res2["rootRotations"])
        # 左右対称ペアの骨長が揃っている
        self.assertEqual(res1["boneLengths"]["leftUpperArm"], res1["boneLengths"]["rightUpperArm"])
        self.assertEqual(res1["boneLengths"]["leftUpperLeg"], res1["boneLengths"]["rightUpperLeg"])
        # 出力フレーム間で骨長が一定
        arm_lens = np.linalg.norm(res1["bones"]["leftUpperArm"], axis=1)
        self.assertLess(float(arm_lens.std()), 1e-6)

    def test_pentadiagonal_solver_matches_dense_solution(self):
        from phrase_optimizer import _PentadiagonalSolver

        rng = np.random.default_rng(7)
        for n in (2, 3, 4, 5, 40):
            w = rng.uniform(0.1, 4.0, n)
            target = rng.normal(0.0, 1.0, n)
            lam1, lam2 = 0.65, 3.8
            d1 = np.diff(np.eye(n), n=1, axis=0)
            d2 = np.diff(np.eye(n), n=2, axis=0) if n >= 3 else np.zeros((0, n))
            dense = np.diag(w) + lam1 * (d1.T @ d1) + lam2 * (d2.T @ d2)
            expected = np.linalg.solve(dense, w * target)
            actual = _PentadiagonalSolver(w, lam1, lam2).solve_weighted(target)
            self.assertTrue(np.allclose(actual, expected, atol=1e-10))

    def test_hidden_ears_fallback_uses_nose_for_both_2d_and_3d_head(self):
        records, _ = _make_synthetic_records(n=12, z_bias=0.0)
        for r in records:
            # 耳を低信頼度かつ肩より下・後方(-Z)の誤座標にし、鼻は上向き・前方(+Z)の正常座標にする
            r["screen"][7] = [0.5, 0.85, 0.0, 0.05]
            r["screen"][8] = [0.5, 0.85, 0.0, 0.05]
            r["body"][7] = [0.0, -0.3, -0.25]
            r["body"][8] = [0.0, -0.3, -0.25]
        body = np.array([r["body"] for r in records], dtype=np.float64)
        screen = np.array([r["screen"] for r in records], dtype=np.float64)
        res = optimize_bone_directions(body, screen, aspect=1.0)
        # 2Dも3Dも鼻へ切り替わっているため、Y成分(>0)かつ鼻固有の前方Z成分(>0.02)を保つ
        self.assertGreater(float(np.min(res["bones"]["head"][:, 1])), 0.05)
        self.assertGreater(float(np.min(res["bones"]["neck"][:, 1])), 0.05)
        self.assertGreater(float(np.min(res["bones"]["head"][:, 2])), 0.02)
        self.assertGreater(float(np.min(res["bones"]["neck"][:, 2])), 0.02)

    def test_z_cap_projection_enforces_limit_after_normalization(self):
        from phrase_optimizer import _project_unit_with_z_cap

        # XY打ち消し後に Z が 0.92 へ膨らむケースでも上限 0.80 へ再投影され、上限内の方向は不変
        raw = np.array([[0.20, 0.0, 0.50], [0.80, 0.0, 0.60]], dtype=np.float64)
        projected = _project_unit_with_z_cap(raw, np.array([0.80, 0.80]))
        self.assertAlmostEqual(float(np.linalg.norm(projected[0])), 1.0, places=6)
        self.assertLessEqual(abs(float(projected[0, 2])), 0.80 + 1e-9)
        self.assertTrue(np.allclose(projected[1], np.array([0.80, 0.0, 0.60]), atol=1e-9))

    def test_constant_angular_speed_has_zero_angular_accel(self):
        from phrase_bench import _sequence_jerk_deg

        # 毎コマ45°一定速度で回転する単位ベクトル列の角加速度は厳密に 0.0
        frames = [
            {"bones": {"leftUpperArm": [math.cos(math.radians(45 * i)), math.sin(math.radians(45 * i)), 0.0]}}
            for i in range(6)
        ]
        self.assertAlmostEqual(_sequence_jerk_deg(frames, ("leftUpperArm",)), 0.0, places=6)

    def test_benchmark_validates_phrase_frame_and_fps_limits_before_render(self):
        from phrase_bench import run_roundtrip_benchmark

        with self.assertRaises(ValueError):
            run_roundtrip_benchmark(Path("dummy.vrm"), Path("dummy.bvh"), frames=1500, fps=30)
        with self.assertRaises(ValueError):
            run_roundtrip_benchmark(Path("dummy.vrm"), Path("dummy.bvh"), frames=60, fps=121)
        with self.assertRaises(ValueError):
            run_roundtrip_benchmark(Path("dummy.vrm"), Path("dummy.bvh"), frames=1, fps=30)

    def test_missing_frames_use_observed_mask_without_corrupting_neighbors(self):
        records, _ = _make_synthetic_records(n=15, z_bias=0.0)
        # 2フレーム連続欠測（body=None, screen=None）を挿入
        records[6]["body"] = None
        records[6]["screen"] = None
        records[7]["body"] = None
        records[7]["screen"] = None
        source = {
            "videoSha256": "0" * 64,
            "startSeconds": 0.0,
            "durationSeconds": 0.5,
            "sdk": "mediapipe",
            "sdkVersion": "0.10.35",
            "pipelineSha256": "1" * 64,
            "models": {
                "pose": {"url": "https://example.com/p", "generation": "1", "sha256": "a" * 64, "license": "Apache-2.0"},
                "hand": {"url": "https://example.com/h", "generation": "1", "sha256": "b" * 64, "license": "Apache-2.0"},
            },
        }
        doc, rep = clean(
            records, 2.0, 30, source, "LicenseRef-User-Owned",
            window=5, allow_no_hands=True, optimize=True,
        )
        self.assertTrue(rep["trajectoryOptimized"])
        self.assertEqual(len(doc["frames"]), 15)
        self.assertEqual(rep["interpolatedBodyFrames"], [6, 7])

    def test_camera_view_basis_aligns_front_and_side_cameras(self):
        from phrase_bench import _camera_view_basis

        front = _camera_view_basis({"eye": [0.0, 1.0, 3.0], "target": [0.0, 1.0, 0.0]})
        self.assertTrue(np.allclose(front, np.eye(3), atol=1e-9))
        # +X側から原点を見るカメラでは、ワールドの+Xがカメラ向き(+Z_cam)、ワールドの-Zが画面右(+X_cam)
        side = _camera_view_basis({"eye": [3.0, 1.0, 0.0], "target": [0.0, 1.0, 0.0]})
        self.assertTrue(np.allclose(side @ np.array([1.0, 0.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-9))
        self.assertTrue(np.allclose(side @ np.array([0.0, 0.0, -1.0]), [1.0, 0.0, 0.0], atol=1e-9))


if __name__ == "__main__":
    unittest.main()
