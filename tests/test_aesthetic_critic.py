"""千テイク監督・Bradley-Terry審美クリティック・リファレンスMVスタイル距離(aesthetic_critic.py)の単体テスト。"""

import hashlib
import json
import shutil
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

import take_advice  # noqa: E402
import take_tournament  # noqa: E402
from aesthetic_critic import (  # noqa: E402
    BASE,
    FEATURE_NAMES,
    HIGH,
    LOW,
    PARAMETERS,
    build_critic_model,
    collect_pairs_from_advice,
    compare_style_profiles,
    extract_style_profile_from_scene,
    extract_style_profile_from_video,
    fit_bradley_terry,
    parameter_features,
    predict_critic_bonus,
    validate_style_profile,
)
from frame_cache import fingerprint  # noqa: E402


def _sample_params(yaw=0.0, dist=1.0, elev=0.0, gain=1.0, lyaw=0.0, offset=0):
    return {
        "yawDegrees": yaw,
        "distance": dist,
        "elevation": elev,
        "lightGain": gain,
        "lightYawDegrees": lyaw,
        "motionOffsetFrames": offset,
    }


def _write_scene(path: Path, shots, cameras, frames=300, fps=30):
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "fps": fps,
                "frames": frames,
                "resolution": [640, 360],
                "cameras": cameras,
                "shots": shots,
                "nodes": {},
            },
            indent=2,
        ),
        encoding="utf-8",
    )


class TestAestheticCritic(unittest.TestCase):
    def test_parameter_constants_match_take_tournament(self):
        self.assertEqual(PARAMETERS, take_tournament.PARAMETERS)
        self.assertTrue(np.array_equal(LOW, take_tournament.LOW))
        self.assertTrue(np.array_equal(HIGH, take_tournament.HIGH))
        self.assertTrue(np.array_equal(BASE, take_tournament.BASE))

    def test_bradley_terry_recovers_ground_truth_preference_deterministically(self):
        rng = np.random.default_rng(123)
        # 真の選好: 寄り(distance小 = 負重み)＆明るめ(lightGain大 = 正重み)＆正面寄り(absYaw小 = 負重み)
        true_w = np.array([0.0, -2.5, 0.2, 2.0, 0.0, 0.0, -1.8, 0.0, 0.0])
        pairs = []
        for _ in range(80):
            pa = _sample_params(
                yaw=float(rng.uniform(-30, 30)),
                dist=float(rng.uniform(0.75, 1.35)),
                elev=float(rng.uniform(-0.14, 0.14)),
                gain=float(rng.uniform(0.7, 1.3)),
                lyaw=float(rng.uniform(-25, 25)),
                offset=int(rng.integers(-5, 6)),
            )
            pb = _sample_params(
                yaw=float(rng.uniform(-30, 30)),
                dist=float(rng.uniform(0.75, 1.35)),
                elev=float(rng.uniform(-0.14, 0.14)),
                gain=float(rng.uniform(0.7, 1.3)),
                lyaw=float(rng.uniform(-25, 25)),
                offset=int(rng.integers(-5, 6)),
            )
            fa, fb = parameter_features(pa), parameter_features(pb)
            diff = float(true_w @ (fa - fb))
            outcome = 0.5 if abs(diff) < 0.08 else (1.0 if diff > 0 else 0.0)
            pairs.append((fa, fb, outcome, 1.0))

        fit1 = fit_bradley_terry(pairs, l2=0.4)
        fit2 = fit_bradley_terry(pairs, l2=0.4)
        self.assertTrue(fit1["converged"])
        self.assertTrue(np.allclose(fit1["weights"], fit2["weights"], atol=1e-12))
        self.assertGreater(fit1["pairwiseAccuracy"], 0.90)
        self.assertLess(fit1["logLoss"], 0.35)
        self.assertLess(fit1["weights"][FEATURE_NAMES.index("distanceNorm")], -0.5)
        self.assertGreater(fit1["weights"][FEATURE_NAMES.index("lightGainNorm")], 0.5)
        self.assertLess(fit1["weights"][FEATURE_NAMES.index("absYawNorm")], -0.4)

    def test_bradley_terry_edge_cases_and_validation(self):
        fa = parameter_features(_sample_params(dist=0.9))
        fb = parameter_features(_sample_params(dist=1.1))
        # 全件タイ時は重みゼロ＆精度0.5
        fit_tie = fit_bradley_terry([(fa, fb, 0.5, 1.0), (fb, fa, 0.5, 1.0)], l2=0.5)
        self.assertTrue(fit_tie["converged"])
        self.assertEqual(fit_tie["pairwiseAccuracy"], 0.5)
        self.assertTrue(np.allclose(fit_tie["weights"], 0.0, atol=1e-12))

        # 特徴差ゼロ(p==0.5)の比較ではA/B順序に依存せず中立の0.5を返す
        fit_zero_diff = fit_bradley_terry([(fa, fa, 1.0, 1.0)], l2=0.5)
        self.assertEqual(fit_zero_diff["pairwiseAccuracy"], 0.5)

        # 不正なハイパーパラメータや重み合計オーバーフローを拒否
        with self.assertRaises(ValueError):
            fit_bradley_terry([(fa, fb, 1.0, 1.0)], l2=0.0)
        with self.assertRaises(ValueError):
            fit_bradley_terry([(fa, fb, 1.0, 1.0)], max_iter=True)
        with self.assertRaises(ValueError):
            fit_bradley_terry([(fa, fa, 0.5, 1e308), (fa, fa, 0.5, 1e308)], l2=0.5)
        with self.assertRaises(ValueError):
            parameter_features(_sample_params(yaw=float("nan")))

    def test_build_critic_from_preferences_and_predict_bonus(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            pref_path = td_path / "prefs.json"
            selections = []
            for i in range(6):
                win = _sample_params(yaw=2.0, dist=0.80, gain=1.25)
                lose1 = _sample_params(yaw=28.0, dist=1.30, gain=0.75)
                lose2 = _sample_params(yaw=-26.0, dist=1.25, gain=0.80)
                selections.append(
                    {
                        "id": f"sel-{i}",
                        "source": "human",
                        "selectedBy": "director",
                        "candidate": "take-001",
                        "selectedParameters": [win[k] for k in PARAMETERS],
                        "comparisonMean": [0.0, 1.12, 0.0, 0.93, 0.0, 0.0],
                        "comparedCandidates": [
                            {"id": "take-001", "parameters": win, "score": 6.5},
                            {"id": "take-002", "parameters": lose1, "score": 6.4},
                            {"id": "take-003", "parameters": lose2, "score": 6.3},
                        ],
                    }
                )
            pref_path.write_text(json.dumps({"version": 1, "selections": selections}), encoding="utf-8")

            critic = build_critic_model(preferences_path=pref_path, l2=0.5)
            self.assertEqual(critic["training"]["humanPairs"], 12)
            self.assertGreater(critic["training"]["pairwiseAccuracy"], 0.95)
            good_bonus = predict_critic_bonus(critic, _sample_params(yaw=0.0, dist=0.80, gain=1.25))
            bad_bonus = predict_critic_bonus(critic, _sample_params(yaw=30.0, dist=1.30, gain=0.70))
            self.assertGreater(good_bonus, bad_bonus + 0.3)

            # featureNames 不一致は必ず拒否
            bad_critic = {**critic, "featureNames": ["x"] * len(FEATURE_NAMES)}
            with self.assertRaises(ValueError):
                predict_critic_bonus(bad_critic, _sample_params())

    def test_advice_real_pipeline_with_4digit_ids_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1001+ テイク時の4桁ID(take-0000, take-1000)を実際の take_advice.make_pairs/evaluate に通す
            img0 = td_path / "take-0000.0.png"
            img1 = td_path / "take-1000.0.png"
            rgb0 = np.full((32, 48, 3), 200, dtype=np.uint8)
            rgb1 = np.full((32, 48, 3), 40, dtype=np.uint8)
            Image.fromarray(rgb0).save(img0)
            Image.fromarray(rgb1).save(img1)
            manifest = {
                "version": 1,
                "previewResolution": [48, 32],
                "topFour": ["take-0000", "take-1000"],
                "candidates": [
                    {
                        "id": "take-0000",
                        "parameters": _sample_params(dist=0.80, gain=1.25),
                        "images": [img0.name],
                        "samples": [{"rgbSha256": hashlib.sha256(rgb0.tobytes()).hexdigest()}],
                    },
                    {
                        "id": "take-1000",
                        "parameters": _sample_params(dist=1.30, gain=0.75),
                        "images": [img1.name],
                        "samples": [{"rgbSha256": hashlib.sha256(rgb1.tobytes()).hexdigest()}],
                    },
                ],
            }
            man_path = td_path / "manifest.json"
            man_path.write_text(json.dumps(manifest), encoding="utf-8")

            pair_dir = td_path / "pairs"
            pair_dir.mkdir()
            packet = take_advice.make_pairs(man_path, pair_dir)
            ballot = {
                "packetSha256": fingerprint(packet),
                "model": "test-vlm",
                "votes": [{"image": packet["pairs"][0]["image"], "choice": "A", "reason": "Aの方が明瞭"}],
            }
            advice_doc = take_advice.evaluate(packet, ballot)
            adv_path = td_path / "advice.json"
            adv_path.write_text(json.dumps(advice_doc), encoding="utf-8")

            pairs, _ = collect_pairs_from_advice(adv_path, man_path, advice_weight=0.4)
            self.assertEqual(len(pairs), 1)
            critic = build_critic_model(advice_pairs_specs=[(adv_path, man_path)], l2=0.5, advice_weight=0.4)
            self.assertEqual(critic["training"]["advicePairs"], 1)

            # 同一 advice の重複指定は拒否
            with self.assertRaises(ValueError):
                build_critic_model(advice_pairs_specs=[(adv_path, man_path), (adv_path, man_path)])

            # manifestSha256 改ざん・packet 内 manifestSha256 改ざん・packetSha256 改ざんをすべて拒否
            other_man = td_path / "other_manifest.json"
            other_man.write_text(json.dumps({"version": 1, "candidates": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                collect_pairs_from_advice(adv_path, other_man)

            tampered_pkt = td_path / "tampered_pkt.json"
            bad_doc = json.loads(adv_path.read_text(encoding="utf-8"))
            bad_doc["packet"]["manifestSha256"] = "0" * 64
            tampered_pkt.write_text(json.dumps(bad_doc), encoding="utf-8")
            with self.assertRaises(ValueError):
                collect_pairs_from_advice(tampered_pkt, man_path)

            tampered_ballot = td_path / "tampered_ballot.json"
            bad_doc2 = json.loads(adv_path.read_text(encoding="utf-8"))
            bad_doc2["ballot"]["packetSha256"] = "f" * 64
            tampered_ballot.write_text(json.dumps(bad_doc2), encoding="utf-8")
            with self.assertRaises(ValueError):
                collect_pairs_from_advice(tampered_ballot, man_path)

    def test_scene_style_profile_orbit_and_per_shot_motion_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 周囲を半径3mで周回するカメラ: 位置平均は原点になるが各フレームの視野高は full を維持すること
            orbit_scene = td_path / "orbit.json"
            _write_scene(
                orbit_scene,
                shots=[
                    {"camera": "orbit_cam", "start": 0},
                    {"camera": "orbit_cam", "start": 30},
                ],
                cameras={
                    "orbit_cam": {
                        "eye": {
                            "keys": [
                                {"frame": 0, "value": [3.0, 1.0, 0.0]},
                                {"frame": 29, "value": [3.0, 1.0, 0.0]},
                                {"frame": 40, "value": [0.0, 1.0, 3.0]},
                                {"frame": 50, "value": [-3.0, 1.0, 0.0]},
                                {"frame": 59, "value": [0.0, 1.0, -3.0]},
                            ]
                        },
                        "target": [0.0, 1.0, 0.0],
                        "fov": 45.0,
                    }
                },
                frames=60,
                fps=30,
            )
            orbit_prof = extract_style_profile_from_scene(orbit_scene)
            self.assertEqual(orbit_prof["shotSizeDistribution"]["full"], 1.0)
            # 前半ショットは静止、後半ショットだけ移動するため std > 0
            self.assertEqual(orbit_prof["motionEnergy"]["unit"], "meters_per_sec")
            self.assertGreater(orbit_prof["motionEnergy"]["std"], 0.1)
            self.assertEqual(orbit_prof["sourceName"], "orbit.json")

            # 高 fps (240fps, 1フレーム) でも durationSeconds が丸められず正確な正値を保つこと
            fast_scene = td_path / "fast.json"
            _write_scene(
                fast_scene,
                shots=[{"camera": "c", "start": 0}],
                cameras={"c": {"eye": [0, 1, 2], "target": [0, 1, 0], "fov": 40}},
                frames=1,
                fps=240,
            )
            fast_prof = extract_style_profile_from_scene(fast_scene)
            self.assertAlmostEqual(fast_prof["durationSeconds"], 1.0 / 240.0, places=9)
            self.assertAlmostEqual(fast_prof["cutDurationSeconds"]["min"], 1.0 / 240.0, places=9)

            # ゼロ合計ヒストグラムおよび NaN を含むスタイルプロファイルは検証で拒否される
            zero_hist = json.loads(json.dumps(orbit_prof))
            zero_hist["cutDurationHistogram"] = {k: 0.0 for k in zero_hist["cutDurationHistogram"]}
            with self.assertRaises(ValueError):
                validate_style_profile(zero_hist)
            nan_prof = json.loads(json.dumps(orbit_prof))
            nan_prof["cutDurationSeconds"]["mean"] = float("nan")
            with self.assertRaises(ValueError):
                validate_style_profile(nan_prof)
            # 巨大整数による OverflowError も ValueError として安全に拒否される
            huge_prof = json.loads(json.dumps(orbit_prof))
            huge_prof["durationSeconds"] = 10**400
            with self.assertRaises(ValueError):
                validate_style_profile(huge_prof)

            # Sequence(複数シーン連結) からのスタイル抽出も正常動作すること
            seq_path = td_path / "seq.json"
            seq_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "sequence": [
                            {"scene": "orbit.json", "in": 0, "out": 30},
                            {"scene": "orbit.json", "in": 30, "out": 60},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            seq_prof = extract_style_profile_from_scene(seq_path)
            self.assertEqual(seq_prof["sourceType"], "scene")
            self.assertEqual(seq_prof["shotCount"], 2)
            self.assertAlmostEqual(seq_prof["durationSeconds"], 2.0, places=6)

            # 固定 eye + orbit カメラモーションと targetNode アンカーが評価されることを検証
            motion_scene = td_path / "orbit_motion.json"
            motion_scene.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "fps": 30,
                        "frames": 60,
                        "resolution": [640, 360],
                        "nodes": {
                            "hero": {
                                "shape": "sphere",
                                "translation": [0.0, 0.0, 2.5],
                                "scale": [0.2, 0.2, 0.2],
                            }
                        },
                        "cameras": {
                            "c_motion": {
                                "eye": [0.0, 1.0, 3.0],
                                "target": [0.0, 1.0, 0.0],
                                "fov": 45.0,
                                "motion": {"type": "orbit", "degrees": 90.0},
                            },
                            "c_anchor": {
                                "eye": [0.0, 1.0, 3.0],
                                "target": [0.0, 1.0, 0.0],
                                "targetNode": "hero",
                                "fov": 45.0,
                            },
                        },
                        "shots": [
                            {"camera": "c_motion", "start": 0},
                            {"camera": "c_anchor", "start": 30},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            motion_prof = extract_style_profile_from_scene(motion_scene)
            self.assertGreater(motion_prof["motionEnergy"]["mean"], 0.1)
            # ショット1は距離3m(full)、ショット2はアンカー[0,0,2.5]により距離0.5m(closeup)
            self.assertEqual(motion_prof["shotSizeDistribution"]["full"], 0.5)
            self.assertEqual(motion_prof["shotSizeDistribution"]["closeup"], 0.5)

    def test_style_profile_distance_and_cli_e2e(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cams = {
                "close": {"eye": [0, 1.4, 0.9], "target": [0, 1.4, 0], "fov": 28},
                "bust": {"eye": [0, 1.3, 1.6], "target": [0, 1.25, 0], "fov": 32},
                "full": {"eye": [0, 1.0, 3.6], "target": [0, 0.95, 0], "fov": 38},
            }
            ref_scene = td_path / "ref.json"
            _write_scene(
                ref_scene,
                shots=[
                    {"camera": "close", "start": 0},
                    {"camera": "bust", "start": 45},
                    {"camera": "close", "start": 90},
                    {"camera": "full", "start": 135},
                    {"camera": "bust", "start": 180},
                    {"camera": "close", "start": 225},
                ],
                cameras=cams,
                frames=270,
            )
            slow_scene = td_path / "slow.json"
            _write_scene(slow_scene, shots=[{"camera": "full", "start": 0}], cameras=cams, frames=270)

            ref_prof = extract_style_profile_from_scene(ref_scene)
            slow_prof = extract_style_profile_from_scene(slow_scene)
            same = compare_style_profiles(ref_prof, ref_prof)
            diff = compare_style_profiles(slow_prof, ref_prof)
            self.assertAlmostEqual(same["styleAlignmentScore"], 100.0, places=2)
            self.assertLess(diff["styleAlignmentScore"], 55.0)
            self.assertTrue(len(diff["suggestions"]) >= 1)

            style_out = td_path / "ref_style.json"
            p1 = subprocess.run(
                [sys.executable, str(REPO / "cli.py"), "direct", "extract-style", str(ref_scene), "--out", str(style_out)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p1.returncode, 0, p1.stderr)
            p2 = subprocess.run(
                [sys.executable, str(REPO / "cli.py"), "direct", "critique", str(slow_scene), "--reference-style", str(style_out)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p2.returncode, 0, p2.stderr)
            crit = json.loads(p2.stdout)
            self.assertTrue(crit["ok"])
            self.assertLess(crit["styleAlignmentScore"], 55.0)

            # --manifest 単独指定（--advice無し）は拒否される
            p_bad = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "direct", "fit-critic",
                    "--manifest", str(style_out), "--out", str(td_path / "bad_critic.json"),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_bad.returncode, 0)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg が必要です")
    def test_video_style_extraction_and_propose_choose_reproduce_with_critic_e2e(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1) 2カット合成動画（黒1.5s + 白1.5s）からカット検出を検証
            vid = td_path / "two_cuts.mp4"
            p_vid = subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=black:s=160x90:r=12:d=1.5",
                    "-f", "lavfi", "-i", "color=c=white:s=160x90:r=12:d=1.5",
                    "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
                    "-map", "[v]", "-pix_fmt", "yuv420p", str(vid),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_vid.returncode, 0, p_vid.stderr)
            vprof = extract_style_profile_from_video(vid, sample_fps=6.0)
            self.assertEqual(vprof["sourceType"], "video")
            self.assertEqual(vprof["shotCount"], 2)
            self.assertEqual(vprof["motionEnergy"]["unit"], "rgb_delta_per_frame")

            # ショット内差分が存在しない2フレーム動画（黒0.5s+白0.5s @ 2fps）は motionEnergy=None
            vid2 = td_path / "two_frames.mp4"
            p_vid2 = subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=black:s=160x90:r=2:d=0.5",
                    "-f", "lavfi", "-i", "color=c=white:s=160x90:r=2:d=0.5",
                    "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
                    "-map", "[v]", "-pix_fmt", "yuv420p", str(vid2),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_vid2.returncode, 0, p_vid2.stderr)
            vprof2 = extract_style_profile_from_video(vid2, sample_fps=2.0)
            self.assertEqual(vprof2["shotCount"], 2)
            self.assertIsNone(vprof2["motionEnergy"])

            # 2) fit-critic -> propose --critic -> choose -> reproduce フルE2E
            pref_path = td_path / "prefs.json"
            win = _sample_params(yaw=0.0, dist=0.80, gain=1.25)
            lose = _sample_params(yaw=30.0, dist=1.30, gain=0.75)
            pref_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "selections": [
                            {
                                "id": "s1",
                                "source": "human",
                                "selectedBy": "tester",
                                "candidate": "take-000",
                                "selectedParameters": [win[k] for k in PARAMETERS],
                                "comparisonMean": [lose[k] for k in PARAMETERS],
                                "comparedCandidates": [
                                    {"id": "take-000", "parameters": win},
                                    {"id": "take-001", "parameters": lose},
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            critic_path = td_path / "critic.json"
            p_fit = subprocess.run(
                [sys.executable, str(REPO / "cli.py"), "direct", "fit-critic", "--preferences", str(pref_path), "--out", str(critic_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_fit.returncode, 0, p_fit.stderr)
            # 既存ファイル上書きは拒否
            p_dup = subprocess.run(
                [sys.executable, str(REPO / "cli.py"), "direct", "fit-critic", "--preferences", str(pref_path), "--out", str(critic_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_dup.returncode, 0)

            scene_path = td_path / "mini.json"
            scene_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "frames": 3,
                        "fps": 24,
                        "samples": 1,
                        "resolution": [96, 64],
                        "background": [0.02, 0.03, 0.08],
                        "light": {"direction": [-0.5, 0.8, 0.6], "ambient": 0.45, "diffuse": 0.55},
                        "nodes": {
                            "performer": {
                                "shape": "sphere",
                                "translation": [0, 0.6, 0],
                                "scale": [0.6, 1.2, 0.6],
                                "color": [0.3, 0.55, 0.9],
                            }
                        },
                        "cameras": {"main": {"eye": [0, 0.8, 3], "target": [0, 0.6, 0], "fov": 40}},
                        "shots": [{"start": 0, "camera": "main", "subjects": ["performer"]}],
                    }
                ),
                encoding="utf-8",
            )
            # 同一 preferences.json 由来の --preferences と --critic 併用は二重適用として拒否
            p_double = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "direct", "propose",
                    str(scene_path), "--count", "4", "--seed", "3",
                    "--preferences", str(pref_path), "--critic", str(critic_path),
                    "--out-dir", str(td_path / "takes_double"),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_double.returncode, 0)

            out_dir = td_path / "takes_critic"
            p_prop = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "direct", "propose",
                    str(scene_path), "--count", "4", "--seed", "3",
                    "--critic", str(critic_path), "--critic-weight", "0.6",
                    "--out-dir", str(out_dir),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_prop.returncode, 0, p_prop.stderr or p_prop.stdout)
            man = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertIn("criticSha256", man)
            self.assertEqual(man["criticWeight"], 0.6)
            for c in man["candidates"]:
                self.assertAlmostEqual(c["score"], c["baseScore"] + c["criticBonus"], places=12)

            # choose と reproduce まで一貫通過することを確認
            top_id = man["topFour"][0]
            p_choose = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "direct", "choose",
                    str(out_dir / "manifest.json"), "--candidate", top_id,
                    "--selected-by", "tester", "--preferences", str(td_path / "new_prefs.json"),
                    "--out", str(td_path / "accepted.json"),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_choose.returncode, 0, p_choose.stderr or p_choose.stdout)
            p_repro = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "direct", "reproduce",
                    str(out_dir / "manifest.json"), "--candidate", top_id,
                    "--out-dir", str(td_path / "reproduced"),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_repro.returncode, 0, p_repro.stderr or p_repro.stdout)
            self.assertTrue(json.loads(p_repro.stdout)["ok"])


if __name__ == "__main__":
    unittest.main()
