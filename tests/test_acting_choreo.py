"""芝居モーション評価パイプライン (choreography.py) & 表情ダンピング (expression.py) の単体テスト。"""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

import blender_migrate as bm
import choreography as ch
import expression as expr


def _make_pose_seq(n_frames, *, yaw_deg=0.0, flip_sign=False, tx_end=0.5, bounce_amp=0.05):
    poses = []
    q_y = ch.euler_to_quaternion([0.0, yaw_deg, 0.0], order="XYZ")
    if flip_sign:
        q_y = -q_y
    ident = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    for f in range(n_frames):
        u = f / max(1, n_frames - 1)
        poses.append(
            {
                "rotations": {
                    "hips": q_y.copy(),
                    "spine": ident.copy(),
                    "chest": ident.copy(),
                    "head": ident.copy(),
                },
                "hips_translation": np.array(
                    [tx_end * u, 0.90 + bounce_amp * math.sin(2.0 * math.pi * u), -0.3 * u],
                    dtype=np.float64,
                ),
            }
        )
    return poses


class ActingChoreographyTests(unittest.TestCase):
    def test_motion_bank_source_loads_and_interpolates(self):
        n = 10
        bones = ["hips", "spine", "head"]
        rots = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (n, len(bones), 1))
        for f in range(n):
            rots[f, 2] = ch.euler_to_quaternion([0.0, f * 5.0, 0.0], order="XYZ")
        hips = np.column_stack([np.linspace(0.0, 0.9, n), np.full(n, 0.92), np.zeros(n)])

        with tempfile.TemporaryDirectory() as tmp:
            res = bm.save_motion_bank(
                tmp,
                {"idle": {"fps": 30.0, "bones": bones, "rotations": rots, "hips_translation": hips}},
                bank_name="demo.motion_bank",
            )
            src = ch.MotionBankSource(res["json"], clip_name="idle")
            self.assertAlmostEqual(src.step, 1.0 / 30.0, places=6)
            p0 = src.pose(0)
            p_mid = src.pose(4.5)
            self.assertAlmostEqual(float(p0["hips"][0, 3]), 0.0, places=5)
            self.assertAlmostEqual(float(p_mid["hips"][0, 3]), 0.45, places=4)
            self.assertEqual(set(src.bind_pose().keys()), set(bones))

    def test_root_scale_xy_damps_horizontal_and_preserves_bounce(self):
        hips = np.array(
            [
                [0.2, 0.90, -0.1],
                [1.2, 0.96, 0.9],
                [2.2, 0.85, 1.9],
            ],
            dtype=np.float64,
        )
        damped = ch.scale_root_translation_xy(hips, 0.25, up_axis="Y")
        # 水平 (X, Z) は原点 (0.2, -0.1) 周りで 0.25 倍
        np.testing.assert_allclose(damped[:, 0], [0.2, 0.45, 0.70], atol=1e-12)
        np.testing.assert_allclose(damped[:, 2], [-0.1, 0.15, 0.40], atol=1e-12)
        # 垂直バウンス Y は 100% 無傷
        np.testing.assert_allclose(damped[:, 1], hips[:, 1], atol=1e-12)

        # Blender Z-up モードでは (X, Y) が減衰され Z が無傷
        damped_z = ch.scale_root_translation_xy(hips, (0.5, 0.0), up_axis="Z")
        np.testing.assert_allclose(damped_z[:, 0], [0.2, 0.7, 1.2], atol=1e-12)
        np.testing.assert_allclose(damped_z[:, 1], [0.90, 0.90, 0.90], atol=1e-12)
        np.testing.assert_allclose(damped_z[:, 2], hips[:, 2], atol=1e-12)

    def test_nine_frame_quintic_hemisphere_continuous_slerp_crossfade(self):
        # クリップ A (yaw=0°) とクリップ B (yaw=40°, 意図的反転符号 -q) を 9f クロスフェード
        seg_a = _make_pose_seq(15, yaw_deg=0.0, flip_sign=False, tx_end=0.0, bounce_amp=0.0)
        seg_b = _make_pose_seq(15, yaw_deg=40.0, flip_sign=True, tx_end=1.0, bounce_amp=0.0)
        merged = ch.crossfade_clip_sequence([seg_a, seg_b], fade_frames=9)
        self.assertEqual(len(merged), 15 + 15 - 9)

        # クロスフェード区間 [6..14] (長さ 9f): 始点=seg_a[6], 中点=20°, 終点=seg_b[8]
        q_start = merged[6]["rotations"]["hips"]
        q_mid = merged[10]["rotations"]["hips"]
        q_end = merged[14]["rotations"]["hips"]
        q_expected_mid = ch.euler_to_quaternion([0.0, 20.0, 0.0], order="XYZ")
        self.assertGreater(abs(float(np.dot(q_mid, q_expected_mid))), 0.999999)
        self.assertGreater(abs(float(np.dot(q_start, seg_a[6]["rotations"]["hips"]))), 0.999999)
        self.assertGreater(abs(float(np.dot(q_end, seg_b[8]["rotations"]["hips"]))), 0.999999)

        # 半球連続 (最短弧) なので全隣接フレームで 180° ジャンプが起きないこと
        for f in range(6, 14):
            q0 = merged[f]["rotations"]["hips"]
            q1 = merged[f + 1]["rotations"]["hips"]
            dot = abs(float(np.dot(q0, q1)))
            step_deg = math.degrees(2.0 * math.acos(min(1.0, dot)))
            self.assertLess(step_deg, 12.0)

        # 5次補間の両端スロープが中央より十分小さいこと (C2 滑らか接続)
        edge_step = float(np.linalg.norm(merged[7]["hips_translation"] - merged[6]["hips_translation"]))
        mid_step = float(np.linalg.norm(merged[11]["hips_translation"] - merged[10]["hips_translation"]))
        self.assertLess(edge_step, mid_step * 0.25)

    def test_acting_overlays_fixed_euler_order(self):
        poses = _make_pose_seq(20, yaw_deg=0.0)
        ov_xyz = [
            {"bone": "spine", "start": 0, "end": 20, "wave": "constant", "anglesDeg": [20.0, 30.0, 0.0], "order": "XYZ"},
            {"bone": "chest", "start": 5, "end": 15, "wave": "sine", "anglesDeg": [0.0, 15.0, 0.0], "periodFrames": 10},
            {"bone": "head", "start": 0, "end": 20, "wave": "ramp", "anglesDeg": [0.0, -10.0, 0.0], "endAnglesDeg": [0.0, 10.0, 0.0]},
        ]
        ov_yxz = [
            {"bone": "spine", "start": 0, "end": 20, "wave": "constant", "anglesDeg": [20.0, 30.0, 0.0], "order": "YXZ"},
        ]
        out_xyz = ch.apply_acting_overlays(poses, ov_xyz, fps=30.0)
        out_yxz = ch.apply_acting_overlays(poses, ov_yxz, fps=30.0)

        # XYZ と YXZ の固定回転順の違いが正確に反映されること
        q_xyz = out_xyz[10]["rotations"]["spine"]
        q_yxz = out_yxz[10]["rotations"]["spine"]
        self.assertLess(abs(float(np.dot(q_xyz, q_yxz))), 0.999)
        np.testing.assert_allclose(q_xyz, ch.euler_to_quaternion([20.0, 30.0, 0.0], order="XYZ"), atol=1e-6)
        np.testing.assert_allclose(q_yxz, ch.euler_to_quaternion([20.0, 30.0, 0.0], order="YXZ"), atol=1e-6)

        # head ramp の始点・終点確認
        np.testing.assert_allclose(
            out_xyz[0]["rotations"]["head"],
            ch.euler_to_quaternion([0.0, -10.0, 0.0], order="XYZ"),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            out_xyz[19]["rotations"]["head"],
            ch.euler_to_quaternion([0.0, 10.0, 0.0], order="XYZ"),
            atol=1e-6,
        )

    def test_bounce_preserving_grounding_and_anti_sink(self):
        n = 30
        poses = _make_pose_seq(n, bounce_amp=0.06)
        # 全体が +0.10m 浮いており、フレーム 12 だけ -0.04m めり込む異常値を含む足裏高さ
        bounce = 0.06 * np.sin(np.linspace(0.0, 2.0 * math.pi, n))
        foot_y = 0.10 + np.maximum(0.0, bounce)
        foot_y[12] = -0.04
        foot_heights = np.column_stack([foot_y, foot_y + 0.02])

        grounded, offsets = ch.apply_bounce_preserving_grounding(
            poses, foot_heights, floor_y=0.0, percentile=5.0, anti_sink=True
        )
        final_min_y = np.min(foot_heights, axis=1) + offsets
        # 全フレームで床 (0.0) 以下へめり込まないこと (anti-sink)
        self.assertGreaterEqual(float(np.min(final_min_y)), -1e-12)
        # 浮遊していた定数オフセット (~0.10m) が除去され、空中バウンス振幅 (0.06m) が保たれること
        self.assertAlmostEqual(float(np.max(final_min_y) - final_min_y[0]), 0.06, places=3)
        self.assertEqual(len(grounded), n)

    def test_two_bone_foot_lock_ik_and_boundary_blend(self):
        hip = np.array([0.0, 0.90, 0.0])
        knee = np.array([0.0, 0.45, 0.05])
        ankle = np.array([0.0, 0.05, 0.0])
        l1 = float(np.linalg.norm(knee - hip))
        l2 = float(np.linalg.norm(ankle - knee))
        # 到達可能ターゲット (dist ~ 0.784m < l1 + l2 ~ 0.856m)
        target = np.array([0.02, 0.12, -0.08])

        nk, na, _, _ = ch.solve_two_bone_foot_lock_ik(hip, knee, ankle, target)
        np.testing.assert_allclose(na, target, atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(nk - hip)), l1, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(na - nk)), l2, places=6)

        # 到達外ターゲットでも NaN を出さず骨長を厳密に維持すること
        nk_far, na_far, _, _ = ch.solve_two_bone_foot_lock_ik(hip, knee, ankle, np.array([0.0, -0.5, 0.0]))
        self.assertTrue(np.isfinite(nk_far).all() and np.isfinite(na_far).all())
        self.assertAlmostEqual(float(np.linalg.norm(nk_far - hip)), l1, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(na_far - nk_far)), l2, places=5)

        # 時系列 20f: [4..12) が左足接地、元データでは接地中も足がドリフトする
        n = 20
        hips = np.tile(hip, (n, 1))
        knees = np.tile(knee, (n, 1))
        ankles = np.tile(np.array([0.0, 0.08, 0.0]), (n, 1))
        ankles[:, 2] = np.linspace(0.0, 0.12, n)  # ドリフト
        contacts = np.zeros((n, 2), dtype=bool)
        contacts[4:12, 0] = True

        locked = ch.apply_foot_lock_ik(
            {"left": {"hip": hips, "knee": knees, "ankle": ankles}},
            contacts,
            floor_y=0.0,
            blend_frames=4,
        )
        out_a = locked["left"]["ankle"]
        out_k = locked["left"]["knee"]
        # 接地完全ロック区間 [7..11] はアンカー位置にピン留め
        anchor = ankles[4].copy()
        for f in range(7, 12):
            np.testing.assert_allclose(out_a[f], anchor, atol=1e-5)
        # 離地後の 4f ブレンド [12..15] が単調に元軌道へ戻り、ポップしないこと
        d_prev = float(np.linalg.norm(out_a[11] - ankles[11]))
        d_mid = float(np.linalg.norm(out_a[13] - ankles[13]))
        d_after = float(np.linalg.norm(out_a[16] - ankles[16]))
        self.assertGreater(d_prev, d_mid)
        self.assertAlmostEqual(d_after, 0.0, places=6)
        # 全フレームで骨長維持
        for f in range(n):
            l2_f = float(np.linalg.norm(ankles[f] - knees[f]))
            self.assertAlmostEqual(float(np.linalg.norm(out_k[f] - hips[f])), l1, places=5)
            self.assertAlmostEqual(float(np.linalg.norm(out_a[f] - out_k[f])), l2_f, places=5)

    def test_tanh_hair_sway_soft_clamp_and_lock_bones(self):
        n = 40
        # 極端な首振り（毎フレーム 45° 往復）
        head_rots = np.array(
            [
                ch.euler_to_quaternion([0.0, 60.0 * math.sin(f * 0.8), 25.0 * math.cos(f * 0.6)], order="XYZ")
                for f in range(n)
            ],
            dtype=np.float64,
        )
        bones = ("Hair_L_1", "Hair_L_2", "Hair_R_1", "Hair_R_2")
        res1 = ch.apply_tanh_hair_sway(
            head_rots,
            bones,
            fps=30.0,
            max_deg=12.5,
            preroll_frames=32,
            lock_bones=("Hair_L_1", "Hair_R_1"),
        )
        res2 = ch.apply_tanh_hair_sway(
            head_rots,
            bones,
            fps=30.0,
            max_deg=12.5,
            preroll_frames=32,
            lock_bones=("Hair_L_1", "Hair_R_1"),
        )

        # lockBones は完全に 0° / 単位四元数
        for lb in ("Hair_L_1", "Hair_R_1"):
            np.testing.assert_array_equal(res1["angles_deg"][lb], np.zeros((n, 3)))
            np.testing.assert_array_equal(res1["rotations"][lb], np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)))

        # 非ロックボーンは揺れつつ、全軸厳密に |angle| < 12.5° にソフトクランプされること
        for fb in ("Hair_L_2", "Hair_R_2"):
            ang = res1["angles_deg"][fb]
            self.assertGreater(float(np.max(np.abs(ang))), 2.0)
            self.assertLess(float(np.max(np.abs(ang))), 12.5)
            # 決定論再現性
            np.testing.assert_array_equal(ang, res2["angles_deg"][fb])

    def test_evaluate_acting_pipeline_end_to_end_deterministic(self):
        seg_a = _make_pose_seq(15, yaw_deg=0.0, tx_end=0.6, bounce_amp=0.04)
        seg_b = _make_pose_seq(15, yaw_deg=25.0, tx_end=0.6, bounce_amp=0.04)
        total_f = 15 + 15 - 9
        foot_h = np.full((total_f, 2), 0.08, dtype=np.float64)
        foot_h[5, 0] = -0.02

        kwargs = dict(
            fps=30.0,
            fade_frames=9,
            root_scale_xy=0.4,
            acting_overlays=[
                {"bone": "head", "start": 0, "end": total_f, "wave": "sine", "anglesDeg": [0.0, 12.0, 0.0]}
            ],
            foot_heights=foot_h,
            floor_y=0.0,
            hair_sway={
                "bones": ("Hair_L_1", "Hair_L_2"),
                "maxDeg": 12.5,
                "lockBones": ("Hair_L_1",),
            },
        )
        r1 = ch.evaluate_acting_pipeline([seg_a, seg_b], **kwargs)
        r2 = ch.evaluate_acting_pipeline([seg_a, seg_b], **kwargs)
        self.assertEqual(len(r1["poses"]), total_f)
        for f in range(total_f):
            np.testing.assert_array_equal(r1["poses"][f]["hips_translation"], r2["poses"][f]["hips_translation"])
            for b in r1["poses"][f]["rotations"]:
                np.testing.assert_array_equal(r1["poses"][f]["rotations"][b], r2["poses"][f]["rotations"][b])


class AnimeVowelDampingTests(unittest.TestCase):
    def test_scalar_vowel_cap_happy_damp_and_blink_suppress(self):
        raw = {
            "aa": 0.7,
            "oh": 0.6,
            "happy": 1.0,
            "happy_mouth": 0.8,
            "happy_eye": 0.9,
            "blink": 1.0,
            "surprised": 0.3,
        }
        orig_copy = dict(raw)
        out = expr.apply_anime_vowel_damping(
            raw,
            vowel_sum_cap=0.84,
            close_scale=0.86,
            happy_mouth_damp=0.62,
            blink_eye_suppress=True,
        )
        # 入力辞書を破壊していないこと
        self.assertEqual(raw, orig_copy)
        # 母音和 <= 0.84
        self.assertAlmostEqual(out["aa"] + out["oh"], 0.84, places=6)
        # 最大開口時 happy / happy_mouth は (1 - 0.62) = 0.38 倍
        self.assertAlmostEqual(out["happy"], 0.38, places=6)
        self.assertAlmostEqual(out["happy_mouth"], 0.8 * 0.38, places=6)
        # 全瞬き時は happy_eye が 0.0 へ抑制
        self.assertAlmostEqual(out["happy_eye"], 0.0, places=6)
        # 無関係キーはそのまま
        self.assertAlmostEqual(out["surprised"], 0.3, places=6)

    def test_array_curves_closed_mouth_and_suppress_flag(self):
        curves = {
            "aa": np.array([0.0, 0.5, 1.0]),
            "ih": np.array([0.0, 0.0, 0.5]),
            "happy_mouth": np.array([1.0, 1.0, 1.0]),
            "happy_eye": np.array([1.0, 1.0, 1.0]),
            "blink": np.array([0.0, 0.5, 1.0]),
        }
        out = expr.apply_anime_vowel_damping(curves)
        # f=0 (閉口): happy_mouth 減衰ゼロ (1.0), blink=0 なので happy_eye=1.0
        self.assertAlmostEqual(out["happy_mouth"][0], 1.0, places=6)
        self.assertAlmostEqual(out["happy_eye"][0], 1.0, places=6)
        # f=1 (中開口 0.5*0.86=0.43): 減衰が中程度、blink=0.5 なので happy_eye=0.5
        self.assertAlmostEqual(out["aa"][1], 0.43, places=6)
        self.assertAlmostEqual(out["happy_eye"][1], 0.5, places=6)
        self.assertGreater(out["happy_mouth"][1], 0.38)
        self.assertLess(out["happy_mouth"][1], 1.0)
        # f=2 (大開口): 母音和キャップ 0.84、happy_mouth=0.38、happy_eye=0.0
        self.assertAlmostEqual(out["aa"][2] + out["ih"][2], 0.84, places=6)
        self.assertAlmostEqual(out["happy_mouth"][2], 0.38, places=6)
        self.assertAlmostEqual(out["happy_eye"][2], 0.0, places=6)

        # blink_eye_suppress=False のときは happy_eye が維持されること
        out_no_sup = expr.apply_anime_vowel_damping(curves, blink_eye_suppress=False)
        np.testing.assert_allclose(out_no_sup["happy_eye"], [1.0, 1.0, 1.0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
