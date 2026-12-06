"""Audio-Reactive Stage & Lighting Choreographer および PSE 光過敏性監査の単体・E2E テスト。"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import cli  # noqa: E402
from scene import Scene  # noqa: E402
from song_structure import RATE, build_song_structure_from_audio  # noqa: E402
from stage_choreo import (  # noqa: E402
    MOOD_PRESETS,
    PSE_EXIT_VIOLATION,
    _count_opposing_flashes,
    _resolve_audit_resolution,
    apply_pse_safety_clamp,
    arrange_stage_scene,
    audit_frames_dir_pse,
    audit_frames_pse,
    validate_stage_report,
)


def _synth_pop_song(bpm=120.0, duration_sec=8.0):
    n = int(round(duration_sec * RATE))
    t = np.arange(n, dtype=np.float64) / RATE
    period = 60.0 / bpm
    phase = np.mod(t, period)
    kick = np.exp(-phase / 0.045) * np.sin(2.0 * np.pi * 65.0 * phase)
    hihat = np.exp(-np.mod(t, period / 2.0) / 0.015) * np.sin(2.0 * np.pi * 4500.0 * t)
    lead = np.sin(2.0 * np.pi * 660.0 * t)
    env = np.where(t < 4.0, 0.25, 1.0)
    sig = env * (0.7 * kick + 0.35 * lead) + np.where(t < 4.0, 0.05, 0.7) * 0.4 * hihat
    return (0.85 * sig / max(1e-6, float(np.max(np.abs(sig))))).astype(np.float64)


class TestStageChoreo(unittest.TestCase):
    def test_supported_features_and_pse_clamp_suppresses_strobe(self):
        self.assertIn("stage_choreography", cli.SUPPORTED_FEATURES)
        self.assertIn("pse_audit", cli.SUPPORTED_FEATURES)

        # 30fps で 7.5 Hz の激しい明滅ストロボ波形を生成
        fps = 30.0
        n = 60
        strobe = np.array([1.0 if (i // 2) % 2 == 0 else 0.0 for i in range(n)], dtype=np.float64)
        raw_hz, _, _ = _count_opposing_flashes(strobe, fps, min_delta=0.10)
        self.assertGreater(raw_hz, 5.0)

        # PSE 安全クランプ適用後は 1 秒窓 3.0 Hz 以下に確実に抑制される
        clamped, n_clamped = apply_pse_safety_clamp(strobe, fps, lo=0.0, hi=1.0)
        self.assertGreater(n_clamped, 0)
        safe_hz, _, _ = _count_opposing_flashes(clamped, fps, min_delta=0.10)
        self.assertLessEqual(safe_hz, 3.0)

    def test_pse_audit_detects_general_and_saturated_red_flashes(self):
        fps = 30.0
        n = 60
        # 1) 6 Hz 白黒ストロボ -> 一般輝度フラッシュ違反
        bw_frames = [
            np.full((32, 48, 3), 245 if (i // 2) % 2 == 0 else 10, dtype=np.uint8)
            for i in range(n)
        ]
        rep_bw = audit_frames_pse(bw_frames, fps=fps)
        validate_stage_report(rep_bw)
        self.assertFalse(rep_bw["passed"])
        self.assertGreater(rep_bw["maxGeneralFlashesPerSec"], 3.0)
        self.assertTrue(any(v["kind"] == "general_luminance_flash" for v in rep_bw["violations"]))

        # 2) 6 Hz 飽和赤フラッシュ (R=255 <-> R=0) -> 飽和赤違反も検出
        red_frames = [
            np.stack(
                [
                    np.full((32, 48), 255 if (i // 2) % 2 == 0 else 0, dtype=np.uint8),
                    np.zeros((32, 48), dtype=np.uint8),
                    np.zeros((32, 48), dtype=np.uint8),
                ],
                axis=-1,
            )
            for i in range(n)
        ]
        rep_red = audit_frames_pse(red_frames, fps=fps)
        self.assertFalse(rep_red["passed"])
        self.assertGreater(rep_red["maxRedFlashesPerSec"], 3.0)
        self.assertTrue(any(v["kind"] == "saturated_red_flash" for v in rep_red["violations"]))

        # 3) 滑らかな輝度変化 -> 合格
        smooth_frames = [
            np.full((32, 48, 3), int(80 + 40 * np.sin(2.0 * np.pi * i / 60.0)), dtype=np.uint8)
            for i in range(n)
        ]
        rep_ok = audit_frames_pse(smooth_frames, fps=fps)
        self.assertTrue(rep_ok["passed"])
        self.assertEqual(rep_ok["violations"], [])

    def test_all_mood_presets_and_cli_arrange_plus_pse_audit_e2e(self):
        song_ir = build_song_structure_from_audio(
            _synth_pop_song(bpm=120.0, duration_sec=4.0),
            source_name="stage.wav",
            source_sha256="a" * 64,
            fps=24.0,
            bpm_override=120.0,
            offset_override=0.0,
        )
        base_doc = {
            "version": 1,
            "frames": song_ir["frames"],
            "fps": 24,
            "samples": 1,
            "resolution": [96, 64],
            "background": [0.02, 0.03, 0.08],
            "light": {"direction": [-0.5, 0.8, 0.6], "ambient": 0.35, "diffuse": 0.55},
            "nodes": {
                "performer": {
                    "shape": "sphere",
                    "translation": [0.0, 0.8, 0.0],
                    "scale": [0.5, 1.0, 0.5],
                    "color": [0.75, 0.78, 0.90],
                }
            },
            "cameras": {"main": {"eye": [0.0, 1.0, 3.0], "target": [0.0, 0.8, 0.0], "fov": 40}},
            "shots": [{"start": 0, "camera": "main", "subjects": ["performer"]}],
        }

        # 全 4 ムードプリセットが決定論かつスキーマ準拠で生成でき、再実行でもライト重複しない
        for mood in MOOD_PRESETS:
            out1, rep1 = arrange_stage_scene(
                base_doc, song_ir, song_ir_sha256="b" * 64, mood=mood, pse_safe=True
            )
            out2, rep2 = arrange_stage_scene(
                base_doc, song_ir, song_ir_sha256="b" * 64, mood=mood, pse_safe=True
            )
            self.assertEqual(out1, out2)
            self.assertEqual(rep1, rep2)
            self.assertTrue(rep1["pseSafeEnabled"])
            self.assertEqual(len(out1["lights"]), 2)
            # 再 arrange でライトが 4 灯に増殖せず 2 灯のまま
            out_re, _ = arrange_stage_scene(
                out1, song_ir, song_ir_sha256="b" * 64, mood=mood, pse_safe=True
            )
            self.assertEqual(len(out_re["lights"]), 2)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_path = root / "base.json"
            song_path = root / "song_ir.json"
            base_path.write_text(json.dumps(base_doc), encoding="utf-8")
            song_path.write_text(json.dumps(song_ir), encoding="utf-8")

            staged_scene = root / "staged.json"
            stage_rep = root / "stage_report.json"
            p_arr = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "stage", "arrange",
                    str(base_path), "--song-ir", str(song_path),
                    "--mood", "cyber_neon", "--out", str(staged_scene),
                    "--report-out", str(stage_rep),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_arr.returncode, 0, p_arr.stderr or p_arr.stdout)
            res_arr = json.loads(p_arr.stdout)
            self.assertTrue(res_arr["ok"])
            self.assertTrue(res_arr["pseSafeEnabled"])

            # 実エンジン Scene でロード＆実描画＋ポストブルーム後 PSE 監査が exit code 0 で合格
            sc = Scene(staged_scene)
            self.assertEqual(sc.frames, song_ir["frames"])
            pse_out = root / "pse_pass.json"
            p_pse = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "stage", "pse-audit",
                    "--scene", str(staged_scene),
                    "--audit-width", "64", "--audit-height", "48",
                    "--out", str(pse_out), "--no-build",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_pse.returncode, 0, p_pse.stderr or p_pse.stdout)
            rep_pass = json.loads(pse_out.read_bytes())
            self.assertTrue(rep_pass["passed"])

            # 違反 PNG 連番ディレクトリに対する CLI pse-audit は終了コード 3 (PSE_EXIT_VIOLATION) を返す
            strobe_dir = root / "strobe_pngs"
            strobe_dir.mkdir()
            for i in range(48):
                val = 250 if (i // 2) % 2 == 0 else 5
                Image.fromarray(np.full((24, 32, 3), val, dtype=np.uint8), mode="RGB").save(
                    strobe_dir / f"f_{i:04d}.png", format="PNG"
                )
            p_fail = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "stage", "pse-audit",
                    "--frames-dir", str(strobe_dir), "--fps", "30",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_fail.returncode, PSE_EXIT_VIOLATION)
            rep_fail = json.loads(p_fail.stdout)
            self.assertFalse(rep_fail["passed"])

            # 互換性のないフラグ組合せは --no-build でビルド前に終了コード 2 & 該当パスを返して拒否
            p_bad1 = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "stage", "pse-audit",
                    "--scene", str(staged_scene), "--fps", "30", "--no-build",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_bad1.returncode, 2)
            self.assertEqual(json.loads(p_bad1.stderr)["path"], "$.fps")
            p_bad2 = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "stage", "pse-audit",
                    "--frames-dir", str(strobe_dir), "--fps", "30", "--audit-width", "64", "--no-build",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_bad2.returncode, 2)
            self.assertEqual(json.loads(p_bad2.stderr)["path"], "$.auditResolution")
            p_odd = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "stage", "pse-audit",
                    "--scene", str(staged_scene), "--audit-width", "65", "--no-build",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_odd.returncode, 2)
            err_odd = json.loads(p_odd.stderr)
            self.assertEqual(err_odd["path"], "$.auditResolution")
            self.assertIn("--audit-width", err_odd.get("error", err_odd.get("message", "")))

    def test_pse_edge_cases_custom_threshold_dark_cap_center_region_and_narrow_clamp(self):
        fps = 30.0
        # 1) カスタム閾値 max_flashes_per_sec=2.0 で 3.0 Hz ストロボの違反区間を検出（既定 3.0 は合格）
        # 5 フレーム半周期 -> 10 フレーム周期 -> 3.0 Hz (1秒30フレーム窓で6遷移=3組完了)
        n = 60
        strobe_30 = [
            np.full((32, 48, 3), 240 if (i // 5) % 2 == 0 else 10, dtype=np.uint8)
            for i in range(n)
        ]
        rep_default = audit_frames_pse(strobe_30, fps=fps, max_flashes_per_sec=3.0)
        self.assertTrue(rep_default["passed"])
        rep_strict = audit_frames_pse(strobe_30, fps=fps, max_flashes_per_sec=2.0)
        self.assertFalse(rep_strict["passed"])
        self.assertTrue(len(rep_strict["violations"]) > 0)

        # 1b) 対向遷移の完了組カウント: 8フレーム交互(7遷移=3組完了)は合格、9フレーム交互(8遷移=4組完了)は違反
        seq_7 = [np.full((16, 16, 3), 240 if i % 2 == 1 else 10, dtype=np.uint8) for i in range(8)]
        seq_7 += [seq_7[-1]] * 22
        rep_3pairs = audit_frames_pse(seq_7, fps=fps)
        self.assertEqual(rep_3pairs["maxGeneralFlashesPerSec"], 3.0)
        self.assertTrue(rep_3pairs["passed"])
        seq_8 = [np.full((16, 16, 3), 240 if i % 2 == 1 else 10, dtype=np.uint8) for i in range(9)]
        seq_8 += [seq_8[-1]] * 21
        rep_4pairs = audit_frames_pse(seq_8, fps=fps)
        self.assertEqual(rep_4pairs["maxGeneralFlashesPerSec"], 4.0)
        self.assertFalse(rep_4pairs["passed"])

        # 1c) 平均輝度が一定 (0.5) の 64x64 白黒チェッカー反転も画素単位の同時明滅面積で検出
        yy, xx = np.indices((64, 64))
        checker = ((yy // 16 + xx // 16) % 2) == 0
        checker_frames = []
        for i in range(30):
            inv = ((i // 2) % 2) == 1
            mask = ~checker if inv else checker
            img = np.where(mask[..., None], np.uint8(245), np.uint8(10))
            checker_frames.append(np.repeat(img, 3, axis=-1))
        rep_chk = audit_frames_pse(checker_frames, fps=fps)
        self.assertFalse(rep_chk["passed"])
        self.assertGreater(rep_chk["maxGeneralFlashesPerSec"], 3.0)

        # 1d) WCAG 2.1 CIE 1976 UCS 飽和赤色度差: RGB(50,0,0) <-> (0,0,50) を検出
        red_blue = [
            np.full((24, 32, 3), (50, 0, 0) if (i // 2) % 2 == 0 else (0, 0, 50), dtype=np.uint8)
            for i in range(30)
        ]
        rep_rb = audit_frames_pse(red_blue, fps=fps)
        self.assertFalse(rep_rb["passed"])
        self.assertGreater(rep_rb["maxRedFlashesPerSec"], 3.0)
        self.assertEqual(rep_rb["limits"]["standard"], "itu_r_bt_1702")
        self.assertEqual(rep_rb["limits"]["minRedUcsDelta"], 0.20)
        self.assertEqual(rep_rb["limits"]["areaFraction"], 0.25)
        self.assertTrue(any(v["kind"] == "saturated_red_flash" for v in rep_rb["violations"]))

        # 1e) 1/3 領域 A と 1/3 領域 B が 1 秒内で A, B, A, B と交互に 4 回フラッシュ -> 面積条件を満たす 4 回で違反
        ab_frames = []
        for i in range(30):
            img = np.full((30, 30, 3), 10, dtype=np.uint8)
            if i in (1, 5):
                img[:10, :, :] = 245  # 領域 A (1/3) ON
            elif i in (3, 7):
                img[10:20, :, :] = 245  # 領域 B (1/3) ON
            ab_frames.append(img)
        rep_ab = audit_frames_pse(ab_frames, fps=fps)
        self.assertFalse(rep_ab["passed"])
        self.assertEqual(rep_ab["maxGeneralFlashesPerSec"], 4.0)

        # 1f) 赤の同方向遷移を含む多段振動 (0 -> 80 -> 120 -> 80 -> 120 ...) でも極値追跡で検出
        red_steps = [0, 80, 120, 80, 120, 80, 120, 80, 120, 80, 120]
        red_steps += [80] * 19
        red_step_frames = [
            np.full((16, 16, 3), (r, 0, 0), dtype=np.uint8) for r in red_steps
        ]
        rep_rstep = audit_frames_pse(red_step_frames, fps=fps)
        self.assertFalse(rep_rstep["passed"])
        self.assertGreater(rep_rstep["maxRedFlashesPerSec"], 3.0)

        # 1g) tRNS 白透過色付き RGB PNG と不透明白 RGB PNG の交互明滅を黒背景合成で検出
        with tempfile.TemporaryDirectory() as td_trns:
            d_trns = Path(td_trns)
            white_im = Image.fromarray(np.full((16, 16, 3), 255, dtype=np.uint8), mode="RGB")
            for i in range(12):
                p = d_trns / f"f_{i:02d}.png"
                if i % 2 == 0:
                    white_im.save(p, format="PNG", transparency=(255, 255, 255))
                else:
                    white_im.save(p, format="PNG")
            rep_trns = audit_frames_dir_pse(d_trns, fps=fps)
            self.assertFalse(rep_trns["passed"])
            self.assertGreater(rep_trns["maxGeneralFlashesPerSec"], 3.0)

        # 2) 多段 dark_cap 遷移 (0.95 -> 0.82 -> 0.75 -> 0.95 繰り返し) でも取りこぼさない
        # 1 周期 6 フレーム = 5 Hz (3 フレーム降下・3 フレーム上昇ではなく 0.95, 0.82, 0.75, 0.95...)
        seq_pattern = [0.95, 0.82, 0.75, 0.88]
        y_multi = np.array([seq_pattern[i % 4] for i in range(60)], dtype=np.float64)
        hz_multi, _, viol_multi = _count_opposing_flashes(
            y_multi, fps, min_delta=0.10, dark_cap=0.80, max_flashes_per_sec=3.0
        )
        self.assertGreater(hz_multi, 3.0)
        self.assertTrue(len(viol_multi) > 0)

        # 3) 中央 25% ちょうど (32x32 / 64x64) は BT.1702-3 (>25%) で合格、25% 超 (33x32) は違反
        exact25_frames = []
        over25_frames = []
        for i in range(60):
            val = 245 if (i // 2) % 2 == 0 else 10
            img_eq = np.full((64, 64, 3), 60, dtype=np.uint8)
            img_eq[16:48, 16:48, :] = val  # 1024 / 4096 == 25.0%
            exact25_frames.append(img_eq)
            img_gt = np.full((64, 64, 3), 60, dtype=np.uint8)
            img_gt[16:49, 16:48, :] = val  # 1056 / 4096 == 25.78% > 25%
            over25_frames.append(img_gt)
        self.assertTrue(audit_frames_pse(exact25_frames, fps=fps)["passed"])
        rep_center = audit_frames_pse(over25_frames, fps=fps)
        self.assertFalse(rep_center["passed"])
        self.assertGreater(rep_center["maxGeneralFlashesPerSec"], 3.0)
        self.assertTrue(any(v["kind"] == "general_luminance_flash" for v in rep_center["violations"]))

        # 3b) 20% 領域 A と 20% 領域 B: A のみ先行明転後に両領域が同時 8 反転 (同時 40% > 25%) -> 4回で違反
        ab_sync = []
        # 初期: A=暗, B=明
        for t in range(30):
            img = np.full((10, 10, 3), 10, dtype=np.uint8)  # 100px
            if t == 0:
                img[2:4, :, :] = 245  # B (20px) のみ明
            elif t == 1:
                img[0:2, :, :] = 245  # A (20px) 先行明転
                img[2:4, :, :] = 245  # B も明
            elif 2 <= t <= 9:
                # t=2..9 の 8 回、A と B を同時に明暗反転 (40px > 25px)
                v = 10 if (t % 2 == 0) else 245
                img[0:4, :, :] = v
            else:
                img[0:4, :, :] = 245
            ab_sync.append(img)
        rep_ab_sync = audit_frames_pse(ab_sync, fps=fps)
        self.assertFalse(rep_ab_sync["passed"])
        self.assertEqual(rep_ab_sync["maxGeneralFlashesPerSec"], 4.0)

        # 3c) 1秒窓外の先行遷移 (f1) + f60..66 の7反転は窓内3組のみなので合格（f60..67 の8反転は4組で違反）
        win_sep_7 = [np.full((16, 16, 3), 10, dtype=np.uint8)]
        for t in range(1, 90):
            if t < 60:
                v = 245  # f1 で1回だけ上昇遷移
            elif t <= 66:
                v = 10 if (t - 60) % 2 == 0 else 245  # f60..66 の7反転
            else:
                v = 10
            win_sep_7.append(np.full((16, 16, 3), v, dtype=np.uint8))
        rep_win7 = audit_frames_pse(win_sep_7, fps=fps)
        self.assertEqual(rep_win7["maxGeneralFlashesPerSec"], 3.0)
        self.assertTrue(rep_win7["passed"])
        win_sep_8 = list(win_sep_7)
        win_sep_8[67] = np.full((16, 16, 3), 245, dtype=np.uint8)
        for t in range(68, 90):
            win_sep_8[t] = np.full((16, 16, 3), 245, dtype=np.uint8)
        rep_win8 = audit_frames_pse(win_sep_8, fps=fps)
        self.assertEqual(rep_win8["maxGeneralFlashesPerSec"], 4.0)
        self.assertFalse(rep_win8["passed"])

        # 4) 狭い振幅のスポットストロボ (1.4 <-> 1.9, clip=[0.1, 6.0]) も実レンジ基準で平滑化
        narrow = np.array([1.9 if (i // 2) % 2 == 0 else 1.4 for i in range(60)], dtype=np.float64)
        clamped_n, n_mod = apply_pse_safety_clamp(narrow, fps, lo=0.1, hi=6.0)
        self.assertGreater(n_mod, 0)
        self.assertLessEqual(n_mod, len(narrow))
        # 相対 10% (0.05) 基準で 3.0 Hz 以下に抑制
        hz_after, _, _ = _count_opposing_flashes(clamped_n, fps, min_delta=0.05)
        self.assertLessEqual(hz_after, 3.0)

        # 5) 縦 9:16 / 正方形 1:1 / 1920x800 シーンの自動監査解像度が元アスペクト比を維持しつつ必ず偶数
        self.assertEqual(_resolve_audit_resolution([1080, 1920], None, None), (90, 160))
        self.assertEqual(_resolve_audit_resolution([1024, 1024], None, None), (160, 160))
        w_wide, h_wide = _resolve_audit_resolution([1920, 800], None, None)
        self.assertEqual((w_wide % 2, h_wide % 2), (0, 0))
        w_960, h_960 = _resolve_audit_resolution([960, 540], 80, None)
        self.assertEqual((w_960, h_960 % 2), (80, 0))
        with self.assertRaises(ValueError):
            _resolve_audit_resolution([960, 540], 81, None)

        # 6) WCAG 2.1 / BT.1702 の飽和赤基準 (R-G-B > 0.0625) で中輝度飽和赤ストロボ (R=105 -> lin≈0.14) も検出
        mid_red = [
            np.stack(
                [
                    np.full((32, 48), 105 if (i // 2) % 2 == 0 else 0, dtype=np.uint8),
                    np.zeros((32, 48), dtype=np.uint8),
                    np.zeros((32, 48), dtype=np.uint8),
                ],
                axis=-1,
            )
            for i in range(60)
        ]
        rep_mid_red = audit_frames_pse(mid_red, fps=fps)
        self.assertFalse(rep_mid_red["passed"])
        self.assertEqual(rep_mid_red["limits"]["minRedDelta"], 0.0625)
        self.assertTrue(any(v["kind"] == "saturated_red_flash" for v in rep_mid_red["violations"]))

    def test_existing_lights_and_post_tracks_are_remapped_and_dither_stays_last(self):
        song_ir = build_song_structure_from_audio(
            _synth_pop_song(bpm=120.0, duration_sec=3.0),
            source_name="remap.wav",
            source_sha256="c" * 64,
            fps=24.0,
            bpm_override=120.0,
            offset_override=0.0,
        )
        # ユーザーライト 2 灯の間に既存 stage_choreo ライトが挟まり、post に grade + dither がある構成
        doc = {
            "version": 1,
            "frames": song_ir["frames"],
            "fps": 24,
            "samples": 1,
            "resolution": [64, 48],
            "background": [0.05, 0.05, 0.1],
            "light": {
                "direction": [-0.5, 0.8, 0.6],
                "ambient": 0.32,
                "diffuse": 0.55,
            },
            "lights": [
                {"id": "user_key", "type": "point", "position": [1, 2, 1], "intensity": 1.0},
                {"id": "stage_choreo_key_L", "type": "spot", "position": [-2, 3, 2], "target": [0, 1, 0], "intensity": 1.0},
                {"id": "user_rim", "type": "point", "position": [-1, 2, -2], "intensity": 0.8},
            ],
            "post": [
                {"op": "grade", "saturation": 1.0},
                {"op": "dither", "seed": 42},
            ],
            "timeline": {
                "tracks": [
                    {"target": "/lights/2/intensity", "keys": [{"t": 0, "v": 0.8}, {"t": 24, "v": 1.2}]},
                    {"target": "/post/0/saturation", "keys": [{"t": 0, "v": 1.0}, {"t": 24, "v": 1.25}]},
                    {"target": "/lights/1/intensity", "keys": [{"t": 0, "v": 1.0}, {"t": 24, "v": 2.0}]},
                    # 親子競合する /light/color/0 は /light/color へ置換され、非競合 /light/ambient は保持される
                    {"target": "/light/color/0", "keys": [{"t": 0, "v": 0.8}, {"t": 24, "v": 1.0}]},
                    {"target": "/light/ambient", "keys": [{"t": 0, "v": 0.30}, {"t": 24, "v": 0.35}]},
                ],
            },
            "nodes": {
                "p": {"shape": "sphere", "translation": [0, 0.8, 0], "scale": [0.4, 0.8, 0.4], "color": [0.8, 0.8, 0.9]},
            },
            "cameras": {"main": {"eye": [0, 1, 3], "target": [0, 0.8, 0], "fov": 40}},
            "shots": [{"start": 0, "camera": "main"}],
        }
        out, _ = arrange_stage_scene(
            doc, song_ir, song_ir_sha256="d" * 64, mood="idol_pop", pse_safe=True
        )
        # 既存の light.ambient (0.32) はプリセット値で上書きされず維持される
        self.assertEqual(out["light"]["ambient"], 0.32)
        # user_key(0), user_rim(1), stage_choreo_key_L(2), stage_choreo_key_R(3)
        self.assertEqual([l["id"] for l in out["lights"][:2]], ["user_key", "user_rim"])
        # 元 /lights/2/intensity (user_rim) が /lights/1/intensity にリマップされ、旧 stage_choreo の /lights/1/* は置換済み
        tracks = out["timeline"]["tracks"]
        user_rim_tracks = [t for t in tracks if t["target"] == "/lights/1/intensity"]
        self.assertEqual(len(user_rim_tracks), 1)
        self.assertEqual(user_rim_tracks[0]["keys"], [{"t": 0, "v": 0.8}, {"t": 24, "v": 1.2}])
        # bloom が grade・dither の前に挿入され、dither が末尾を維持し、元 /post/0/saturation が /post/1/saturation にリマップ
        self.assertEqual([p["op"] for p in out["post"]], ["bloom", "grade", "dither"])
        grade_tracks = [t for t in tracks if t["target"] == "/post/1/saturation"]
        self.assertEqual(len(grade_tracks), 1)
        self.assertEqual(grade_tracks[0]["keys"], [{"t": 0, "v": 1.0}, {"t": 24, "v": 1.25}])
        # /light/color/0 は除去され /light/ambient は残る
        self.assertFalse(any(t["target"] == "/light/color/0" for t in tracks))
        self.assertTrue(any(t["target"] == "/light/ambient" for t in tracks))
        # 実エンジン Scene でのロードもエラーなし (dither-last・親子ポインタ非重複通過)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "remapped.json"
            p.write_text(json.dumps(out), encoding="utf-8")
            sc = Scene(p)
            self.assertEqual(sc.frames, song_ir["frames"])

            # --sync-frames 短縮でショットが範囲外になる場合は拒否
            shrink_doc = json.loads(json.dumps(doc))
            shrink_doc["frames"] = 240
            shrink_doc["shots"] = [{"start": 0, "camera": "main"}, {"start": 180, "camera": "main"}]
            with self.assertRaises(ValueError):
                arrange_stage_scene(
                    shrink_doc, song_ir, song_ir_sha256="d" * 64, mood="idol_pop", sync_frames=True
                )

            # look から継承した lights と post が欠落せず、/lights/0/intensity トラックも保持される
            look_path = Path(td) / "custom_look.json"
            look_path.write_text(
                json.dumps(
                    {
                        "lights": [
                            {"id": "look_rim", "type": "point", "position": [0, 2, -2], "intensity": 0.9}
                        ],
                        "post": [{"op": "grade", "saturation": 1.1}, {"op": "dither", "seed": 7}],
                    }
                ),
                encoding="utf-8",
            )
            look_doc = json.loads(json.dumps(doc))
            del look_doc["post"]
            del look_doc["lights"]
            look_doc["timeline"] = {
                "tracks": [{"target": "/lights/0/intensity", "keys": [{"t": 0, "v": 0.9}, {"t": 24, "v": 1.3}]}]
            }
            look_doc["look"] = "custom_look.json"
            out_look, _ = arrange_stage_scene(
                look_doc, song_ir, song_ir_sha256="d" * 64, mood="idol_pop", base_dir=Path(td)
            )
            self.assertEqual([op["op"] for op in out_look["post"]], ["bloom", "grade", "dither"])
            self.assertEqual(out_look["lights"][0]["id"], "look_rim")
            self.assertTrue(any(t["target"] == "/lights/0/intensity" for t in out_look["timeline"]["tracks"]))

            # 既生成シーン (240f) を短縮 IR (72f) + --sync-frames で再生成しても置換予定ステージトラックで失敗しない
            long_ir = build_song_structure_from_audio(
                _synth_pop_song(bpm=120.0, duration_sec=6.0),
                source_name="long.wav",
                source_sha256="e" * 64,
                fps=24.0,
                bpm_override=120.0,
                offset_override=0.0,
            )
            long_doc = json.loads(json.dumps(doc))
            long_doc["frames"] = long_ir["frames"]
            long_doc["timeline"] = {"tracks": []}
            arranged_long, _ = arrange_stage_scene(
                long_doc, long_ir, song_ir_sha256="e" * 64, mood="cyber_neon"
            )
            arranged_short, _ = arrange_stage_scene(
                arranged_long, song_ir, song_ir_sha256="d" * 64, mood="cyber_neon", sync_frames=True
            )
            self.assertEqual(arranged_short["frames"], song_ir["frames"])

            # look の light.ambient / light.direction を保持し、look の管理ライトのみ除去時は空 lights:[] を明示
            look_only_stage = Path(td) / "look_stage_only.json"
            look_only_stage.write_text(
                json.dumps(
                    {
                        "light": {"direction": [0.2, 0.9, -0.3], "ambient": 0.12},
                        "lights": [
                            {"id": "stage_choreo_key_L", "type": "spot", "position": [-2, 3, 2], "target": [0, 1, 0], "intensity": 1.5}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            no_light_doc = json.loads(json.dumps(doc))
            del no_light_doc["light"]
            del no_light_doc["lights"]
            del no_light_doc["post"]
            no_light_doc["timeline"] = {"tracks": []}
            no_light_doc["look"] = "look_stage_only.json"
            out_nl, rep_nl = arrange_stage_scene(
                no_light_doc,
                song_ir,
                song_ir_sha256="d" * 64,
                mood="cyber_neon",
                add_lights=False,
                add_bloom=False,
                base_dir=Path(td),
            )
            self.assertEqual(out_nl["light"]["ambient"], 0.12)
            self.assertEqual(out_nl["light"]["direction"], [0.2, 0.9, -0.3])
            self.assertEqual(out_nl["lights"], [])
            # 出力トラックは diffuse + color の 2 本のみなので clampedTracks <= 2
            self.assertLessEqual(rep_nl["pseClampStats"]["clampedTracks"], 2)

            # --sync-frames 短縮: 残存 ad_shot_000 カメラの範囲外キーは拒否、置換される light.diffuse.keys は許可
            ad_bad_doc = json.loads(json.dumps(doc))
            ad_bad_doc["frames"] = 120
            ad_bad_doc["timeline"] = {"tracks": []}
            ad_bad_doc["cameras"]["ad_shot_000"] = {
                "eye": [0, 1, 3],
                "target": [0, 0.8, 0],
                "fov": {"keys": [{"frame": 0, "value": 40}, {"frame": 100, "value": 35}]},
            }
            with self.assertRaises(ValueError):
                arrange_stage_scene(
                    ad_bad_doc, song_ir, song_ir_sha256="d" * 64, mood="cyber_neon", sync_frames=True
                )
            diff_ok_doc = json.loads(json.dumps(doc))
            diff_ok_doc["frames"] = 120
            diff_ok_doc["timeline"] = {"tracks": []}
            diff_ok_doc["light"]["diffuse"] = {"keys": [{"frame": 0, "value": 0.5}, {"frame": 100, "value": 0.9}]}
            out_diff_ok, _ = arrange_stage_scene(
                diff_ok_doc, song_ir, song_ir_sha256="d" * 64, mood="cyber_neon", sync_frames=True
            )
            self.assertEqual(out_diff_ok["frames"], song_ir["frames"])


if __name__ == "__main__":
    unittest.main()
