"""Full-Song Auto-Director (auto_director.py) の決定論・検証器・冪等修復・CLI E2E テスト。"""

import copy
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import cli  # noqa: E402
from aesthetic_critic import (  # noqa: E402
    build_critic_model,
    extract_style_profile_from_scene,
)
from auto_director import (  # noqa: E402
    compile_scene_with_shot_list,
    plan_shot_list,
    repair_shot_list,
    validate_shot_list,
)
from scene import Scene  # noqa: E402
from song_structure import RATE, build_song_structure_from_audio  # noqa: E402


def _synth_pop_song(bpm=120.0, duration_sec=32.0):
    n = int(round(duration_sec * RATE))
    t = np.arange(n, dtype=np.float64) / RATE
    period = 60.0 / bpm
    phase = np.mod(t, period)
    kick = np.exp(-phase / 0.045) * np.sin(2.0 * np.pi * 65.0 * phase)
    hihat = np.exp(-np.mod(t, period / 2.0) / 0.015) * np.sin(2.0 * np.pi * 4500.0 * t)
    lead = np.sin(2.0 * np.pi * 660.0 * t) + 0.5 * np.sin(2.0 * np.pi * 1320.0 * t)
    env = np.where(t < 16.0, 0.25, 1.0)
    high_env = np.where(t < 16.0, 0.05, 0.75)
    sig = env * (0.75 * kick + 0.35 * lead) + high_env * 0.45 * hihat
    return (0.85 * sig / max(1e-6, float(np.max(np.abs(sig))))).astype(np.float64)


class TestAutoDirector(unittest.TestCase):
    def test_determinism_section_pacing_drop_cut_and_style_critic(self):
        self.assertIn("auto_director", cli.SUPPORTED_FEATURES)
        song_ir = build_song_structure_from_audio(
            _synth_pop_song(bpm=120.0, duration_sec=32.0),
            source_name="pop.wav",
            source_sha256="a" * 64,
            fps=30.0,
            bpm_override=120.0,
            offset_override=0.0,
            phrase_boundaries=[90, 210, 330, 480, 600, 720, 840],
        )
        sl1 = plan_shot_list(
            song_ir,
            song_ir_sha256="b" * 64,
            subject_node="performer",
            seed=42,
            min_shot_seconds=1.2,
        )
        sl2 = plan_shot_list(
            song_ir,
            song_ir_sha256="b" * 64,
            subject_node="performer",
            seed=42,
            min_shot_seconds=1.2,
        )
        self.assertEqual(sl1, sl2)
        validate_shot_list(sl1)

        # コーラスは非コーラスよりテンポが速く（平均ショット尺が短い）、ドロップにカットが入る
        quiet_durs = [
            (s["endFrame"] - s["startFrame"]) / 30.0
            for s in sl1["shots"]
            if s["sectionLabel"] in ("intro", "verse", "pre_chorus")
        ]
        chorus_durs = [
            (s["endFrame"] - s["startFrame"]) / 30.0
            for s in sl1["shots"]
            if s["sectionLabel"] == "chorus"
        ]
        self.assertTrue(len(quiet_durs) >= 1 and len(chorus_durs) >= 1)
        self.assertLess(float(np.mean(chorus_durs)), float(np.mean(quiet_durs)))
        if song_ir["drops"]:
            self.assertGreaterEqual(sl1["summary"]["dropCutsHit"], 1)

        # 公式 extract_style_profile_from_scene (高速カット) + build_critic_model と実連携
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ref_scene = td_p / "ref_fast.json"
            ref_shots = [
                {"start": i * 36, "camera": "c1" if i % 2 == 0 else "c2"}
                for i in range(10)
            ]
            ref_scene.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "frames": 360,
                        "fps": 30,
                        "resolution": [96, 64],
                        "nodes": {},
                        "cameras": {
                            "c1": {
                                "eye": [0, 1.0, 2.5],
                                "target": [0, 1.0, 0],
                                "fov": 40,
                                "motion": {"type": "orbit", "degrees": 25},
                            },
                            "c2": {
                                "eye": [1.5, 1.2, 2.0],
                                "target": [0, 1.0, 0],
                                "fov": 36,
                                "motion": {"type": "dolly", "meters": 0.4},
                            },
                        },
                        "shots": ref_shots,
                    }
                ),
                encoding="utf-8",
            )
            fast_style = extract_style_profile_from_scene(ref_scene)
            pref_path = td_p / "prefs.json"
            pref_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "selections": [
                            {
                                "source": "human",
                                "selectedBy": "tester",
                                "selectedParameters": [0.0, 0.85, 0.05, 1.1, 0.0, 0.0],
                                "comparisonMean": [0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
                                "comparedCandidates": [
                                    {
                                        "id": "take-000",
                                        "parameters": {
                                            "yawDegrees": 0.0,
                                            "distance": 0.85,
                                            "elevation": 0.05,
                                            "lightGain": 1.1,
                                            "lightYawDegrees": 0.0,
                                            "motionOffsetFrames": 0,
                                        },
                                        "score": 6.0,
                                    },
                                    {
                                        "id": "take-001",
                                        "parameters": {
                                            "yawDegrees": 20.0,
                                            "distance": 1.25,
                                            "elevation": -0.05,
                                            "lightGain": 0.9,
                                            "lightYawDegrees": 0.0,
                                            "motionOffsetFrames": 0,
                                        },
                                        "score": 5.0,
                                    },
                                ],
                                "candidate": "take-000",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            critic_doc = build_critic_model(preferences_path=pref_path)
            sl_styled = plan_shot_list(
                song_ir,
                song_ir_sha256="b" * 64,
                subject_node="performer",
                style_profile=fast_style,
                style_profile_sha256="e" * 64,
                critic_doc=critic_doc,
                critic_sha256="f" * 64,
                seed=42,
                min_shot_seconds=1.2,
            )
            validate_shot_list(sl_styled)
            self.assertGreaterEqual(sl_styled["summary"]["shotCount"], sl1["summary"]["shotCount"])

    def test_validator_rejections_and_repair_idempotency(self):
        song_ir = build_song_structure_from_audio(
            _synth_pop_song(bpm=120.0, duration_sec=16.0),
            source_name="short.wav",
            source_sha256="1" * 64,
            fps=30.0,
            bpm_override=120.0,
            offset_override=0.0,
        )
        sl = plan_shot_list(
            song_ir, song_ir_sha256="2" * 64, subject_node="hero", seed=1, min_shot_seconds=1.2
        )

        # 壊れたショットリスト（極短尺 + ジャンプカット + 範囲外 FOV/distance + 隙間）を構築
        broken = copy.deepcopy(sl)
        # 極短尺ショットを挿入
        s0 = broken["shots"][0]
        tiny = copy.deepcopy(s0)
        tiny["startFrame"] = s0["endFrame"] - 5
        s0["endFrame"] = tiny["startFrame"]
        broken["shots"].insert(1, tiny)
        # ジャンプカットを強制注入
        if len(broken["shots"]) >= 3:
            broken["shots"][2]["shotSize"] = broken["shots"][1]["shotSize"]
            broken["shots"][2]["yawDegrees"] = broken["shots"][1]["yawDegrees"] + 3.0
            broken["shots"][2]["fov"] = 95.0
            broken["shots"][2]["distance"] = 0.1

        with self.assertRaises(ValueError):
            validate_shot_list(broken)

        # 1 回修復すると厳格バリデータを通過し、2 回目修復で完全冪等 (repair(repair(x)) == repair(x))
        repaired1 = repair_shot_list(broken)
        validate_shot_list(repaired1)
        repaired2 = repair_shot_list(repaired1)
        self.assertEqual(repaired1, repaired2)

        # 12 件以上の短尺ショット + orbit 終端ジャンプカット + 過大 dolly でも1回で収束し完全冪等
        many_short = copy.deepcopy(sl)
        many_short["shots"] = []
        for k in range(15):
            sf = k * 10
            ef = (k + 1) * 10 if k < 14 else many_short["frames"]
            many_short["shots"].append(
                {
                    "index": k,
                    "cameraName": f"ad_shot_{k:03d}",
                    "startFrame": sf,
                    "endFrame": ef,
                    "sectionLabel": "verse",
                    "shotSize": "medium",
                    "intent": "full_body",
                    "yawDegrees": 0.0,
                    "distance": 0.6,
                    "elevation": 0.0,
                    "fov": 40.0,
                    "motionType": "dolly",
                    "motionAmount": 2.0,  # distance を超える危険な dolly
                    "isDropCut": (k == 5),
                }
            )
        repaired_many = repair_shot_list(many_short)
        validate_shot_list(repaired_many)
        self.assertEqual(repaired_many, repair_shot_list(repaired_many))

        # orbit 終了角を考慮したジャンプカット検出 (yaw=-10 + orbit=+28 -> exit=18, next=12 -> 差6度 -> 拒否)
        if len(repaired1["shots"]) >= 2:
            bad_orbit_jc = copy.deepcopy(repaired1)
            bad_orbit_jc["shots"][0]["shotSize"] = "medium"
            bad_orbit_jc["shots"][0]["intent"] = "full_body"
            bad_orbit_jc["shots"][0]["yawDegrees"] = -10.0
            bad_orbit_jc["shots"][0]["motionType"] = "orbit"
            bad_orbit_jc["shots"][0]["motionAmount"] = 28.0
            bad_orbit_jc["shots"][1]["shotSize"] = "full"  # medium と同一 intent (full_body)
            bad_orbit_jc["shots"][1]["intent"] = "full_body"
            bad_orbit_jc["shots"][1]["yawDegrees"] = 12.0
            with self.assertRaisesRegex(ValueError, "ジャンプカット"):
                validate_shot_list(bad_orbit_jc)

        # targetNode + targetBone 付きベースカメラ: 同一被写体なら継承・オフセット基準、別被写体なら targetBone を持ち越さない
        base_tn = {
            "version": 1,
            "frames": sl["frames"],
            "fps": 30,
            "resolution": [96, 64],
            "nodes": {
                "hero": {"shape": "sphere", "translation": [2.0, 1.0, -1.0]},
                "other": {"shape": "sphere", "translation": [-2.0, 0.5, 0.0]},
            },
            "cameras": {
                "main": {
                    "eye": [2.0, 1.3, 1.5],
                    "target": [0.0, 0.2, 0.0],
                    "targetNode": "hero",
                    "targetBone": "head",
                    "fov": 40,
                }
            },
            "shots": [{"start": 0, "camera": "main", "subjects": ["hero"]}],
        }
        comp_same = compile_scene_with_shot_list(base_tn, sl)
        c0 = comp_same["cameras"][comp_same["shots"][0]["camera"]]
        self.assertEqual(c0["targetNode"], "hero")
        self.assertEqual(c0["targetBone"], "head")
        self.assertEqual(c0["target"], [0.0, 0.2, 0.0])
        # eye は world_target ([2.0, 1.2, -1.0]) まわりに配置される（原点ではない）
        self.assertGreater(c0["eye"][0], 0.0)

        sl_other = copy.deepcopy(sl)
        sl_other["subjectNode"] = "other"
        comp_other = compile_scene_with_shot_list(base_tn, sl_other)
        c0_other = comp_other["cameras"][comp_other["shots"][0]["camera"]]
        self.assertEqual(c0_other["targetNode"], "other")
        self.assertNotIn("targetBone", c0_other)

        # --min-shot-sec 2.01 @ 30fps は math.ceil で 61 フレーム
        sl_ceil = plan_shot_list(
            song_ir, song_ir_sha256="2" * 64, subject_node="hero", seed=1, min_shot_seconds=2.01
        )
        self.assertEqual(sl_ceil["minShotFrames"], 61)

        # 1 フレーム orbit は終了角に移動量を加えない（同 yaw の次ショットはジャンプカット拒否）
        bad_1f = copy.deepcopy(repaired1)
        bad_1f["minShotFrames"] = 1
        bad_1f["shots"][0]["endFrame"] = 1
        bad_1f["shots"][0]["shotSize"] = "medium"
        bad_1f["shots"][0]["intent"] = "full_body"
        bad_1f["shots"][0]["yawDegrees"] = 0.0
        bad_1f["shots"][0]["motionType"] = "orbit"
        bad_1f["shots"][0]["motionAmount"] = 30.0
        bad_1f["shots"][1]["startFrame"] = 1
        bad_1f["shots"][1]["shotSize"] = "medium"
        bad_1f["shots"][1]["intent"] = "full_body"
        bad_1f["shots"][1]["yawDegrees"] = 0.0
        with self.assertRaisesRegex(ValueError, "ジャンプカット"):
            validate_shot_list(bad_1f)

        # 元シーンに subjects がない場合は subjects を強制付加せず、/shots/* トラック除外＋親クォータニオン回転合成＋visible短縮拒否
        base_no_sub = {
            "version": 1,
            "frames": sl["frames"],
            "fps": 30,
            "resolution": [96, 64],
            "nodes": {
                "rig": {
                    "shape": "sphere",
                    "translation": [0.0, 0.0, 0.0],
                    # 非単位 Y軸 +90° クォータニオン [0,1,0,1] -> 正規化されてローカル +Z (0,0,10) がワールド (+10, 0, 0) に移る
                    "rotation": [0.0, 1.0, 0.0, 1.0],
                },
                "child": {
                    "shape": "sphere",
                    "parent": "rig",
                    "translation": [0.0, 0.5, 10.0],
                    "visible": [0, sl["frames"]],
                },
            },
            "timeline": {
                "tracks": [
                    {"target": "/shots/0/shadowBounds", "keys": [{"t": 0, "v": [-1, -1, -1, 1, 1, 1]}]},
                    {"target": "/light/diffuse", "keys": [{"t": 0, "v": 0.5}, {"t": sl["frames"] - 1, "v": 0.8}]},
                ]
            },
            "cameras": {
                "main": {"eye": [10.0, 0.8, 3.0], "target": [0.0, 0.0, 0.0], "targetNode": "child", "fov": 40}
            },
            "shots": [{"start": 0, "camera": "main"}],
        }
        sl_child = copy.deepcopy(sl)
        sl_child["subjectNode"] = "child"
        comp_ns = compile_scene_with_shot_list(base_no_sub, sl_child)
        self.assertNotIn("subjects", comp_ns["shots"][0])
        targets_left = [t["target"] for t in comp_ns["timeline"]["tracks"]]
        self.assertNotIn("/shots/0/shadowBounds", targets_left)
        self.assertIn("/light/diffuse", targets_left)
        # 非単位クォータニオン回転が正規化・合成されて child=(10, 0.5, 0) 周囲に eye が配置される（回転無視なら eye.x は 0 付近・eye.z は 10 付近になる）
        c0_child = comp_ns["cameras"][comp_ns["shots"][0]["camera"]]
        self.assertGreater(c0_child["eye"][0], 6.0)
        self.assertLess(abs(c0_child["eye"][2]), 6.0)

        # --sync-frames で既存キー(t=479)または visible=[0,480] を超える短縮(frames=60)は事前拒否
        short_ir = build_song_structure_from_audio(
            _synth_pop_song(bpm=120.0, duration_sec=2.0),
            source_name="s2.wav",
            source_sha256="9" * 64,
            fps=30.0,
            bpm_override=120.0,
            offset_override=0.0,
        )
        sl_short = plan_shot_list(short_ir, song_ir_sha256="8" * 64, subject_node="child", seed=1)
        with self.assertRaisesRegex(ValueError, "timeline.tracks"):
            compile_scene_with_shot_list(base_no_sub, sl_short, sync_frames=True)
        base_vis_only = copy.deepcopy(base_no_sub)
        base_vis_only["timeline"]["tracks"] = []
        with self.assertRaisesRegex(ValueError, "visible"):
            compile_scene_with_shot_list(base_vis_only, sl_short, sync_frames=True)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg が必要です")
    def test_cli_direct_arrange_and_real_render_e2e(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Song Structure IR を生成（8秒・30fps = 240フレーム）
            song_ir = build_song_structure_from_audio(
                _synth_pop_song(bpm=120.0, duration_sec=8.0),
                source_name="clip.wav",
                source_sha256="3" * 64,
                fps=30.0,
                bpm_override=120.0,
                offset_override=0.0,
            )
            song_ir_path = root / "song_ir.json"
            song_ir_path.write_text(json.dumps(song_ir), encoding="utf-8")

            # 2) ベースシーンを作成
            base_scene = root / "base.json"
            base_doc = {
                "version": 1,
                "frames": 60,  # --sync-frames で 240 に同期されることを検証
                "fps": 30,
                "samples": 1,
                "resolution": [96, 64],
                "background": [0.03, 0.04, 0.1],
                "light": {"direction": [-0.5, 0.8, 0.6], "ambient": 0.45, "diffuse": 0.55},
                "nodes": {
                    "performer": {
                        "shape": "sphere",
                        "translation": [0.0, 0.6, 0.0],
                        "scale": [0.5, 1.0, 0.5],
                        "color": [0.4, 0.65, 0.95],
                    }
                },
                "cameras": {"main": {"eye": [0.0, 0.8, 2.8], "target": [0.0, 0.6, 0.0], "fov": 40}},
                "shots": [{"start": 0, "camera": "main", "subjects": ["performer"]}],
            }
            base_scene.write_text(json.dumps(base_doc), encoding="utf-8")

            # --sync-frames なしだと frames 不一致で拒否
            out_scene = root / "directed.json"
            p_mismatch = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "direct", "arrange",
                    str(base_scene), "--song-ir", str(song_ir_path), "--out", str(out_scene),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_mismatch.returncode, 2)

            # --sync-frames 付きで全曲自動編成 + 中間 Shot List IR 保存
            out_sl = root / "shot_list.json"
            p_ok = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "direct", "arrange",
                    str(base_scene), "--song-ir", str(song_ir_path),
                    "--out", str(out_scene), "--shot-list-out", str(out_sl),
                    "--seed", "9", "--sync-frames",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr or p_ok.stdout)
            res = json.loads(p_ok.stdout)
            self.assertTrue(res["ok"])
            self.assertEqual(res["frames"], 240)
            self.assertGreaterEqual(res["shots"], 2)
            validate_shot_list(json.loads(out_sl.read_bytes()))

            # 既存出力保護
            orig_bytes = out_scene.read_bytes()
            p_dup = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "direct", "arrange",
                    str(base_scene), "--song-ir", str(song_ir_path),
                    "--out", str(out_scene), "--sync-frames",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_dup.returncode, 2)
            self.assertEqual(out_scene.read_bytes(), orig_bytes)

            # 生成された directed.json を実エンジン Scene で読み込み描画できることを検証
            sc = Scene(out_scene)
            self.assertEqual(sc.frames, 240)
            rgb0 = sc.frame(0)
            rgb_mid = sc.frame(120)
            self.assertEqual(rgb0.shape, (64, 96, 3))
            self.assertEqual(rgb_mid.shape, (64, 96, 3))


if __name__ == "__main__":
    unittest.main()
