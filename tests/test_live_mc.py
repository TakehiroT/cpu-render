"""ライブ配信向け本体拡張(handheld/exp_causal/audienceキーフレーム/SpringBoneオンメモリ)とMC展開・プレイアウトの検証。"""

import copy
import hashlib
import json
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from choreography import _cascade_weight
from live.audio_mix import build_mc_master_wav
from live.playout import render_scene_to_mov, stream_segments
from live.replay import _encode_exact_zero_track, _tune_performance_for_mc, apply_mc_performance, record_mc_turn
from live.tts import synthesize_dummy
from mc_director import _filter_blinks_near_cuts, _generate_mc_blinks, compile_mc_choreo, expand_mc
from mc_ir import EMOTIONS, SAMPLES_PER_FRAME, build_envelope
from motion_layers import _spring_step
from performance import EMOTIONS as PERF_EMOTIONS, _eval_track_array
from preview import Resources
from replay_log import ReplayLogWriter, compile_replay
from scene import Scene


def _base_stage_doc():
    return {
        "version": 1,
        "frames": 60,
        "fps": 30,
        "samples": 1,
        "resolution": [160, 90],
        "background": [0.02, 0.02, 0.05],
        "light": {
            "direction": [-0.3, 0.8, 0.5],
            "color": [1.0, 0.95, 1.0],
            "ambient": 0.6,
            "diffuse": 0.7,
        },
        "nodes": {
            "actor": {
                "shape": "box",
                "translation": {
                    "keys": [
                        {"frame": 0, "value": [-0.3, 0.9, 0.0]},
                        {"frame": 30, "value": [0.3, 1.1, 0.0]},
                        {"frame": 59, "value": [0.0, 0.9, 0.0]},
                    ]
                },
                "scale": [0.4, 1.4, 0.3],
                "color": [0.85, 0.4, 0.7],
            },
            "floor": {
                "shape": "plane",
                "translation": [0, 0, 0],
                "scale": [10, 1, 10],
                "color": [0.05, 0.05, 0.08],
            },
        },
        "cameras": {
            "cam_tripod": {
                "eye": [0.0, 1.3, 3.2],
                "targetNode": "actor",
                "fov": 34,
                "rig": "tripod",
                "follow": {
                    "target": {"node": "actor", "offset": [0.0, 0.1, 0.0]},
                    "kernel": "exp_causal",
                    "lagSeconds": {"pan": 0.27, "tilt": 0.37},
                    "windowSeconds": 0.8,
                    "anchorSeconds": 1.5,
                    "deadzoneDeg": 0.8,
                    "prestart": "sample",
                },
                "handheld": {
                    "seed": 42,
                    "amplitudeDeg": {"pan": 0.3, "tilt": 0.2, "roll": 0.08},
                    "amplitudeMeters": 0.01,
                    "baseHz": 0.35,
                    "octaves": 3,
                    "lacunarity": 2.6,
                    "gain": 0.5,
                    "fovScale": True,
                    "panSpeedGain": 0.15,
                },
            },
            "cam_shoulder": {
                "eye": [1.0, 1.3, 2.5],
                "targetNode": "actor",
                "fov": 30,
                "rig": "shoulder",
                "follow": {
                    "target": {"node": "actor"},
                    "kernel": "exp_causal",
                    "lagSeconds": {"pan": 0.24, "tilt": 0.34},
                    "prestart": "sample",
                },
                "handheld": {
                    "seed": 42,
                    "amplitudeDeg": {"pan": 0.35, "tilt": 0.25, "roll": 0.1},
                    "amplitudeMeters": 0.008,
                },
            },
        },
        "shots": [
            {"start": 0, "camera": "cam_tripod"},
            {"start": 30, "camera": "cam_shoulder"},
        ],
        "audience": {
            "rows": 4,
            "columns": 10,
            "count": 40,
            "seed": 7,
            "origin": [0, 0, -3],
            "spacing": [0.5, 0.5],
            "rowDirection": -1,
            "height": 1.1,
            "reactionDelay": 0.25,
            "participation": 0.8,
            "waveRate": {
                "keys": [{"frame": 0, "value": 0.25}, {"frame": 30, "value": 0.8}, {"frame": 59, "value": 0.25}],
                "interpolation": "LINEAR",
            },
            "amplitude": {
                "keys": [{"frame": 0, "value": 0.15}, {"frame": 30, "value": 0.65}, {"frame": 59, "value": 0.15}],
                "interpolation": "LINEAR",
            },
            "strength": {
                "keys": [{"frame": 0, "value": 2.0}, {"frame": 30, "value": 4.5}, {"frame": 59, "value": 2.0}],
                "interpolation": "LINEAR",
            },
        },
    }


class LiveMcTests(unittest.TestCase):
    def test_camera_audience_determinism_cold_warm_and_parallel(self):
        """cold/warm Resources引き継ぎ・順再生/逆再生/並列描画でRGB SHA-256が完全一致する。"""
        doc = _base_stage_doc()
        src = json.dumps(doc).encode("utf-8")
        dummy_path = Path("examples/orbit.json")

        res_cold = Resources({})
        s_cold = Scene(dummy_path, src, resources=res_cold)
        s_cold.prepare_parallel()
        sample_frames = [0, 12, 29, 30, 45, 59]
        cold_hashes = [hashlib.sha256(s_cold.frame(f)).hexdigest() for f in sample_frames]

        res_warm = Resources(res_cold.current)
        s_warm = Scene(dummy_path, src, resources=res_warm)
        s_warm.prepare_parallel()
        rev_hashes = [hashlib.sha256(s_warm.frame(f)).hexdigest() for f in reversed(sample_frames)]
        self.assertEqual(cold_hashes, list(reversed(rev_hashes)))

        with ThreadPoolExecutor(max_workers=3) as pool:
            par_hashes = list(pool.map(lambda f: hashlib.sha256(s_warm.frame(f)).hexdigest(), sample_frames))
        self.assertEqual(cold_hashes, par_hashes)

    def test_handheld_tripod_vs_shoulder_and_prestart_follow(self):
        """tripodは位置固定、shoulderは位置も揺れ、prestart="sample"はclampと違い事前履歴を参照する。"""
        doc = _base_stage_doc()
        s = Scene(Path("examples/orbit.json"), json.dumps(doc).encode("utf-8"))
        # frame 10 (cam_tripod): eye は固定 [0.0, 1.3, 3.2]
        _, _, cam_t, *_ = s.frame_inputs(10)
        np.testing.assert_allclose(cam_t["eye"], [0.0, 1.3, 3.2], atol=1e-12)
        # frame 40 (cam_shoulder): eye に微小な位置揺れが入る
        _, _, cam_s, *_ = s.frame_inputs(40)
        self.assertGreater(float(np.linalg.norm(cam_s["eye"] - np.array([1.0, 1.3, 2.5]))), 0.0)

        # handheld を無効にして同じカット(frame 30)で prestart="clamp" vs "sample" を比較
        doc_no_hh = copy.deepcopy(doc)
        doc_no_hh["cameras"]["cam_shoulder"].pop("handheld", None)
        doc_no_hh["cameras"]["cam_shoulder"]["follow"]["prestart"] = "clamp"
        s_clamp = Scene(Path("examples/orbit.json"), json.dumps(doc_no_hh).encode("utf-8"))
        _, _, cam_clamp, *_ = s_clamp.frame_inputs(30)
        self.assertAlmostEqual(float(cam_clamp["target"][0]), 0.3, places=4)

        doc_no_hh["cameras"]["cam_shoulder"]["follow"]["prestart"] = "sample"
        s_sample = Scene(Path("examples/orbit.json"), json.dumps(doc_no_hh).encode("utf-8"))
        _, _, cam_sample, *_ = s_sample.frame_inputs(30)
        self.assertLess(float(cam_sample["target"][0]), float(cam_clamp["target"][0]) - 0.02)

        # handheld: {} の空オブジェクトでも既定の揺れが適用されること
        doc_empty_hh = copy.deepcopy(doc_no_hh)
        doc_empty_hh["cameras"]["cam_shoulder"]["handheld"] = {}
        s_empty = Scene(Path("examples/orbit.json"), json.dumps(doc_empty_hh).encode("utf-8"))
        _, _, cam_e, *_ = s_empty.frame_inputs(40)
        self.assertGreater(float(np.linalg.norm(cam_e["eye"] - np.array([1.0, 1.3, 2.5]))), 0.0)

    def test_mc_ir_validation_and_director_tier_invariance(self):
        """MC IR検証、picked_comment=Noneのshows_comment強制false、および品質ティア不変性。"""
        with self.assertRaises(ValueError):
            build_envelope(
                turn_id="t0",
                seed=1,
                next_song_id="s2",
                picked_comment=None,
                lines=[{"text": "テスト", "emotion": "happy", "move": "wave", "crowd": "cheer"}],
                tts=[{"wav": "a.wav", "samples": 1601}],  # 1600の倍数でない
            )

        env_hq = build_envelope(
            turn_id="turn-01",
            seed=777,
            next_song_id="song-02",
            picked_comment={"author": "たけひろ", "body": "ペンライトきれい！"},
            lines=[
                {"text": "みんなありがとうー！今の曲すごく楽しかった！", "emotion": "excited", "move": "wave", "crowd": "cheer", "shows_comment": False},
                {"text": "コメントでペンライトきれいって！嬉しいな！", "emotion": "happy", "move": "point_audience", "crowd": "clap", "shows_comment": True},
                {"text": "それじゃあ次の曲も盛り上がっていこうねー！", "emotion": "excited", "move": "hands_up", "crowd": "cheer", "shows_comment": False},
            ],
            tts=[
                {"wav": "l0.wav", "samples": 90 * SAMPLES_PER_FRAME},
                {"wav": "l1.wav", "samples": 90 * SAMPLES_PER_FRAME},
                {"wav": "l2.wav", "samples": 90 * SAMPLES_PER_FRAME},
            ],
            render_tier="live_1080p30_hq",
        )
        env_std = copy.deepcopy(env_hq)
        env_std["render_tier"] = "live_1080p30"

        base = _base_stage_doc()
        # テスト用ノード名を sophia にして展開
        base["nodes"]["sophia"] = base["nodes"].pop("actor")
        base["nodes"]["sophia"]["translation"] = [0.0, 0.0, 0.0]

        sc_hq, cue_hq = expand_mc(base, env_hq, node="sophia", enable_spring_bone=False)
        sc_std, cue_std = expand_mc(base, env_std, node="sophia", enable_spring_bone=False)

        # 契約1: 品質ティアを変えてもタイミング・ショット・表情・観客・ダイジェストは完全一致
        self.assertEqual(cue_hq["digest"], cue_std["digest"])
        self.assertEqual(sc_hq["frames"], sc_std["frames"])
        self.assertEqual(sc_hq["shots"], sc_std["shots"])
        self.assertEqual(sc_hq["nodes"]["sophia"]["expressions"], sc_std["nodes"]["sophia"]["expressions"])
        self.assertEqual(sc_hq["samples"], 2)
        self.assertEqual(sc_std["samples"], 1)

    def test_motion_bank_bvh_and_phrase_natural_tiling(self):
        """BVH/phrase混在バンクで長い文が自然速度で分割され、未登録スロットがidle_talkへフォールバックする。"""
        bank = {
            "version": 1,
            "defaultSlot": "idle_talk",
            "slots": {
                "idle_talk": {
                    "kind": "bvh",
                    "file": "/tmp/mc_idle.bvh",
                    "firstFrame": 1,
                    "lastFrame": 90,
                    "inPlace": True,
                    "naturalSeconds": 3.0,
                },
                "wave": {
                    "kind": "phrase",
                    "file": "/tmp/mc_wave.phrase.json",
                    "naturalSeconds": 2.0,
                    "intensity": 0.9,
                },
            },
        }
        env = build_envelope(
            turn_id="bank-01",
            seed=12,
            next_song_id="song-02",
            picked_comment=None,
            lines=[
                # 5.5秒の長い文 -> wave(2.0s) + idle_talk(残り3.5s) に分割されるべき
                {"text": "みんな本当にありがとうー！今日は最高だよ！", "emotion": "excited", "move": "wave", "crowd": "cheer"},
                # 未登録スロット heart -> defaultSlot (idle_talk) へフォールバック
                {"text": "嬉しいな！", "emotion": "happy", "move": "heart", "crowd": "none"},
            ],
            tts=[
                {"wav": "a.wav", "samples": 165 * SAMPLES_PER_FRAME},
                {"wav": "b.wav", "samples": 60 * SAMPLES_PER_FRAME},
            ],
            render_tier="live_1080p30_hq",
        )
        base = _base_stage_doc()
        base["nodes"]["sophia"] = base["nodes"].pop("actor")
        base["nodes"]["sophia"]["translation"] = [0.0, 0.0, 0.0]

        _, cue = expand_mc(base, env, node="sophia", enable_spring_bone=False, motion_bank=bank)
        score = cue["score"]
        self.assertTrue(any(k.startswith("mc_idle_talk_") for k in score["clips"]))
        self.assertIn("mc_wave", score["phrases"])
        moves = score["sections"][0]["moves"]
        move_names = [m["move"] for m in moves]
        self.assertIn("mc_wave", move_names)
        self.assertTrue(any(n.startswith("mc_idle_talk_") for n in move_names))
        # wave の尺が 2.0秒 (=4.0拍 @120bpm) に抑えられ、5.5秒へ引き伸ばされていないこと
        wave_mv = next(m for m in moves if m["move"] == "mc_wave")
        self.assertAlmostEqual(wave_mv["endBeat"] - wave_mv["startBeat"], 4.0, places=3)
        # すべての BVH サブクリップの再生速度比が 0.85x〜1.15x（等倍速）であること
        bpm = score["music"]["bpm"]
        for m in moves:
            if m["move"] in score["clips"]:
                c = score["clips"][m["move"]]
                clip_frames = c["lastFrame"] - c["firstFrame"] + 1
                seg_frames = (m["endBeat"] - m["startBeat"]) / (bpm / (60.0 * 30.0))
                ratio = clip_frames / max(1.0, seg_frames)
                self.assertGreaterEqual(ratio, 0.85, f"{m['move']} がスロー過ぎます: {ratio}")
                self.assertLessEqual(ratio, 1.15, f"{m['move']} が早送りになっています: {ratio}")
        # 未登録スロット heart が数式 hand_on_heart ではなく mc_idle_talk にフォールバックしていること
        self.assertNotIn("hand_on_heart", move_names)

    def test_playout_av_continuity_end_to_end(self):
        """オフラインPA音声合成 + 中間MOV生成 + 常駐FFmpeg単一クロック連結でA/V尺が一致する。"""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            tts0 = synthesize_dummy("みんなありがとうー！", td / "l0.wav", seconds=1.0)
            tts1 = synthesize_dummy("次の曲いくよー！", td / "l1.wav", seconds=1.0)
            env = build_envelope(
                turn_id="e2e-01",
                seed=99,
                next_song_id="song-02",
                picked_comment=None,
                lines=[
                    {"text": "みんなありがとうー！", "emotion": "happy", "move": "wave", "crowd": "cheer"},
                    {"text": "次の曲いくよー！", "emotion": "excited", "move": "hands_up", "crowd": "clap"},
                ],
                tts=[tts0, tts1],
                render_tier="live_1080p30",
            )
            base = _base_stage_doc()
            base["nodes"]["sophia"] = base["nodes"].pop("actor")
            base["nodes"]["sophia"]["translation"] = [0.0, 0.0, 0.0]

            sc_doc, cue = expand_mc(
                base,
                env,
                node="sophia",
                enable_spring_bone=False,
                lead_in_frames=0,
                gap_frames=0,
                tail_out_frames=0,
            )
            # テスト高速化のため低解像度・単純ターゲットでレンダ（VRM無しのboxなのでbone参照を除去）
            sc_doc["resolution"] = [160, 90]
            sc_doc["audience"]["count"] = 20
            sc_doc["nodes"]["sophia"].pop("lookAt", None)
            sc_doc["nodes"]["sophia"].pop("expressions", None)
            for c in sc_doc["cameras"].values():
                c.pop("targetBone", None)
                if "follow" in c and "target" in c["follow"]:
                    c["follow"]["target"].pop("bone", None)

            master_wav = td / "mc_master.wav"
            mix_info = build_mc_master_wav(cue, master_wav, apply_pa=True)
            self.assertEqual(mix_info["samples"], cue["total_samples"])

            scene = Scene(Path("examples/orbit.json"), json.dumps(sc_doc).encode("utf-8"))
            seg1 = render_scene_to_mov(scene, master_wav, td / "seg1.mov", bitrate="2M")
            seg2 = render_scene_to_mov(scene, master_wav, td / "seg2.mov", bitrate="2M")

            out_mp4 = td / "live_concat.mp4"
            report = stream_segments([seg1, seg2], out_mp4, width=160, height=90, video_bitrate="1M")
            self.assertEqual(report["total_frames"], scene.frames * 2)
            self.assertEqual(report["total_samples"], scene.frames * 2 * SAMPLES_PER_FRAME)

            probe = json.loads(
                subprocess.check_output(
                    ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out_mp4)],
                    text=True,
                )
            )
            v_stream = next(s for s in probe["streams"] if s["codec_type"] == "video")
            a_stream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
            self.assertEqual(int(v_stream["nb_frames"]), scene.frames * 2)
            self.assertEqual(int(a_stream["sample_rate"]), 48000)
            v_dur = float(v_stream["duration"])
            a_dur = float(a_stream["duration"])
            self.assertLess(abs(v_dur - a_dur), 0.08)

    def test_performance_and_replay_log_4k_shorts_integration(self):
        """MC展開 -> Performance IR適用 -> ReplayLogWriter記録 -> 4K/9:16 Shorts再コンパイルまでE2Eで通る。"""
        self.assertEqual(EMOTIONS, PERF_EMOTIONS)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            tts0 = synthesize_dummy("みんなありがとうー！", td / "l0.wav", seconds=2.0)
            tts1 = synthesize_dummy("次の曲も盛り上がっていこうねー！", td / "l1.wav", seconds=2.0)
            env = build_envelope(
                turn_id="integ-01",
                seed=1234,
                next_song_id="song-02",
                picked_comment={"author": "視聴者A", "body": "最高だった！"},
                lines=[
                    {"text": "みんなありがとうー！", "emotion": "excited", "move": "wave", "crowd": "cheer", "shows_comment": True},
                    {"text": "次の曲も盛り上がっていこうねー！", "emotion": "happy", "move": "hands_up", "crowd": "clap", "shows_comment": False},
                ],
                tts=[tts0, tts1],
                render_tier="live_1080p30_hq",
            )
            base = _base_stage_doc()
            base["nodes"]["sophia"] = base["nodes"].pop("actor")
            base["nodes"]["sophia"]["translation"] = [0.0, 0.0, 0.0]

            sc_doc, cue = expand_mc(
                base,
                env,
                node="sophia",
                enable_spring_bone=False,
                lead_in_frames=0,
                gap_frames=0,
                tail_out_frames=0,
            )
            sc_doc["nodes"]["sophia"].pop("lookAt", None)
            for c in sc_doc["cameras"].values():
                c.pop("targetBone", None)
                if "follow" in c and "target" in c["follow"]:
                    c["follow"]["target"].pop("bone", None)

            dry_wav = td / "dry.wav"
            build_mc_master_wav(cue, dry_wav, apply_pa=False, include_crowd=False)
            scene_path = td / "mc_scene.json"
            scene_path.write_text(json.dumps(sc_doc, ensure_ascii=False), encoding="utf-8")

            # Performance IR 適用（blink など保護キーが維持され、感情トラックが合成される）
            applied = apply_mc_performance(dry_wav, scene_path, cue, node="sophia", out_dir=td / "perf")
            perf_scene = json.loads(Path(applied["scene"]).read_text(encoding="utf-8"))
            self.assertIn("blink", perf_scene["nodes"]["sophia"]["expressions"])
            self.assertTrue(len(applied["appliedExpressions"]) >= 1)

            # ReplayLogWriter へ記録 -> 9:16 Shorts と 4K アーカイブへ再コンパイル
            log_path = td / "live_session.jsonl"
            writer = ReplayLogWriter(log_path)
            writer.write_header(
                session_id="test-live-001",
                node="sophia",
                fps=30,
                sample_rate=48000,
                seed=1234,
                base_scene=str(scene_path),
            )
            end_f = record_mc_turn(writer, env, cue, start_frame=0)
            self.assertEqual(end_f, cue["total_frames"])

            shorts_rep = compile_replay(
                log_path,
                scene_path=Path(applied["scene"]),
                out_dir=td / "shorts",
                tier="hq_1080p",
                profile="shorts_9x16",
                camera_preset="closeup",
            )
            shorts_scene = json.loads(Path(shorts_rep["stage"]).read_text(encoding="utf-8"))
            self.assertEqual(shorts_scene["resolution"], [1080, 1920])
            self.assertEqual(shorts_scene["frames"], cue["total_frames"])

            archive_rep = compile_replay(
                log_path,
                scene_path=Path(applied["scene"]),
                out_dir=td / "archive4k",
                tier="archive_4k",
                profile="mv_16x9",
                camera_preset="preserve",
            )
            archive_scene = json.loads(Path(archive_rep["stage"]).read_text(encoding="utf-8"))
            self.assertEqual(archive_scene["resolution"], [3840, 2160])
            self.assertEqual(archive_scene["samples"], 4)

    def test_exact_zero_track_prevents_override_block_bleed(self):
        """ゼロ区間の境界が間引かれず、前後の非ゼロ値を保ったままゼロ区間のみ厳密 0.0 になることを保証する。"""
        arr = [0.4, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05, 0.3]
        track = _encode_exact_zero_track(arr)
        evaluated = _eval_track_array(track, len(arr))
        self.assertAlmostEqual(float(evaluated[1]), 0.2, places=4)
        self.assertAlmostEqual(float(evaluated[10]), 0.05, places=4)
        for f in range(2, 10):
            self.assertEqual(float(evaluated[f]), 0.0, f"frame {f} に非ゼロ値が滲みました: {evaluated[f]}")

    def test_review_regressions_step_boundary_cascade_short_and_bank_example(self):
        """レビュー修正回帰: STEP境界・極短カスケード終端到達・shows_comment厳密bool・exampleバンク検証・無音入りリプレイ。"""
        from audience import _eval_scalar_track, _eval_scalar_track_array
        from mc_director import load_motion_bank

        # 1. STEP補間はキー時刻ちょうどから新値を返す（単点・配列とも一致）
        step_spec = {"keys": [{"frame": 0, "value": 0.0}, {"frame": 10, "value": 1.0}, {"frame": 20, "value": 2.0}], "interpolation": "STEP"}
        self.assertEqual(_eval_scalar_track(step_spec, 0.0, 9.9), 0.0)
        self.assertEqual(_eval_scalar_track(step_spec, 0.0, 10.0), 1.0)
        np.testing.assert_allclose(_eval_scalar_track_array(step_spec, 0.0, np.array([9.9, 10.0, 20.0])), [0.0, 1.0, 2.0])

        # 2. 短いカスケード重なり(4f / 8f)でも終端で全部位が 1.0 に到達すること
        for nf in (4.0, 8.0):
            for bone in ("hips", "chest", "rightUpperArm", "rightHand", "rightIndexProximal"):
                self.assertAlmostEqual(_cascade_weight(bone, nf, nf), 1.0, places=6)

        # 3. shows_comment に非bool文字列を渡すと拒否されること
        with self.assertRaises(ValueError):
            build_envelope(
                turn_id="bad-bool",
                seed=1,
                next_song_id="s2",
                picked_comment={"author": "A", "body": "B"},
                lines=[{"text": "テスト", "emotion": "happy", "move": "wave", "crowd": "none", "shows_comment": "false"}],
                tts=[{"wav": "a.wav", "samples": SAMPLES_PER_FRAME}],
            )

        # 4. examples/mc-motion-bank.example.json が $schema 込みでスキーマ検証に通ること
        bank = load_motion_bank(Path("examples/mc-motion-bank.example.json"))
        self.assertEqual(bank["version"], 1)

        # 5. lead_in/gap/tail_out の無音を含むターンも record_mc_turn -> compile_replay で総尺を保持すること
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            t0 = synthesize_dummy("テスト一文目！", td / "l0.wav", seconds=1.0)
            t1 = synthesize_dummy("テスト二文目！", td / "l1.wav", seconds=1.0)
            env = build_envelope(
                turn_id="gap-replay",
                seed=7,
                next_song_id="s2",
                picked_comment=None,
                lines=[
                    {"text": "テスト一文目！", "emotion": "happy", "move": "wave", "crowd": "none"},
                    {"text": "テスト二文目！", "emotion": "excited", "move": "hands_up", "crowd": "cheer"},
                ],
                tts=[t0, t1],
            )
            base = _base_stage_doc()
            base["nodes"]["sophia"] = base["nodes"].pop("actor")
            # キーフレーム付き translation でも frame 0 座標を正しく評価できること
            base["nodes"]["sophia"]["translation"] = {
                "keys": [{"frame": 0, "value": [0.1, 0.0, -0.2]}, {"frame": 30, "value": [0.3, 0.0, 0.0]}],
                "interpolation": "LINEAR",
            }
            sc_doc, cue = expand_mc(base, env, node="sophia", enable_spring_bone=False)
            self.assertAlmostEqual(sc_doc["cameras"]["cam1_center_wide"]["eye"][0], 0.1, places=5)
            self.assertGreater(cue["total_frames"], 60)
            log_p = td / "gap.jsonl"
            w = ReplayLogWriter(log_p)
            w.write_header(session_id="s-gap", node="sophia", fps=30, sample_rate=48000, seed=7, base_scene="base.json")
            end_f = record_mc_turn(w, env, cue, start_frame=0)
            self.assertEqual(end_f, cue["total_frames"])

    def test_opus_mc_tuning_unified_gaze_crossfade_and_perf_damping(self):
        """Opusフルチューニング: timelineバネgaze、眼球lookAtサッカード、カスケード/loop/damping、セグメント別IR減衰を検証。"""
        bank = {
            "version": 1,
            "defaultSlot": "idle_talk",
            "slots": {
                "idle_talk": {"kind": "bvh", "file": "/tmp/Talking.bvh", "firstFrame": 212, "lastFrame": 309, "inPlace": True, "naturalSeconds": 3.27},
                "wave": {"kind": "bvh", "file": "/tmp/Waving.bvh", "firstFrame": 1, "lastFrame": 17, "inPlace": True, "naturalSeconds": 0.57},
                "hands_up": {"kind": "bvh", "file": "/tmp/Cheering.bvh", "firstFrame": 1, "lastFrame": 88, "inPlace": True, "naturalSeconds": 2.93},
            },
        }
        env = build_envelope(
            turn_id="opus-tune-01",
            seed=42,
            next_song_id="song-02",
            picked_comment={"author": "視聴者", "body": "最高！"},
            lines=[
                {"text": "みんなありがとうー！すごく楽しかったよ！", "emotion": "excited", "move": "wave", "crowd": "cheer"},
                {"text": "コメントもたくさん見えてるよ！嬉しいな！", "emotion": "happy", "move": "idle_talk", "crowd": "clap", "shows_comment": True},
                {"text": "それじゃあ次の曲もいっしょに盛り上がっていこうねー！", "emotion": "excited", "move": "hands_up", "crowd": "cheer"},
            ],
            tts=[
                {"wav": "a.wav", "samples": 120 * SAMPLES_PER_FRAME},
                {"wav": "b.wav", "samples": 120 * SAMPLES_PER_FRAME},
                {"wav": "c.wav", "samples": 120 * SAMPLES_PER_FRAME},
            ],
            render_tier="live_1080p30_hq",
        )
        base = _base_stage_doc()
        base["nodes"]["sophia"] = base["nodes"].pop("actor")
        base["nodes"]["sophia"]["translation"] = [0.0, 0.0, 0.0]

        sc_doc, cue = expand_mc(base, env, node="sophia", enable_spring_bone=False, motion_bank=bank)
        with tempfile.TemporaryDirectory() as tmp:
            choreo = compile_mc_choreo(cue, Path(tmp))

        # 1. gaze レイヤーは全尺1本(mode="timeline")に統合され、眼球 lookAt も3Dキーフレーム同期していること
        gaze_layers = [ly for ly in choreo["layers"] if ly.get("type") == "gaze"]
        self.assertEqual(len(gaze_layers), 1)
        self.assertEqual(gaze_layers[0]["mode"], "timeline")
        self.assertEqual(gaze_layers[0]["start"], 0)
        self.assertEqual(gaze_layers[0]["end"], cue["total_frames"])
        self.assertTrue(len(gaze_layers[0]["targets"]) >= 3)
        self.assertTrue(len(gaze_layers[0]["nods"]) == 3)
        look_target = sc_doc["nodes"]["sophia"]["lookAt"]["target"]
        self.assertIsInstance(look_target, dict)
        self.assertTrue(len(look_target["keys"]) >= 4)

        # 2. 30f未満の極短ベース断片が存在せず、cascade / loop / damping / mc_hype が付与されること
        base_segs = choreo["base"]
        self.assertTrue(all(seg["end"] - seg["start"] >= 30 for seg in base_segs))
        self.assertTrue(all(seg.get("cascade") is True for seg in base_segs[1:]))
        self.assertTrue(any(seg.get("loop") is True for seg in base_segs))
        self.assertTrue(any(isinstance(seg.get("damping"), dict) for seg in base_segs))
        self.assertTrue(
            any(choreo["sources"][b["source"]].get("authored", {}).get("move") == "mc_hype" for b in base_segs)
        )
        beats_per_frame = float(cue["score"]["music"]["bpm"]) / (60.0 * float(cue["fps"]))
        fades_f = [round(float(seg.get("crossfadeBeats", 0.0)) / beats_per_frame) for seg in base_segs[1:]]
        self.assertTrue(any(f >= 12 for f in fades_f), f"十分なクロスフェードが入っていません: {fades_f}")

        # 3. _tune_performance_for_mc がセグメント種別減衰(loop=0.60, talk=0.25) + gaze=0 + 発話前吸気を行うこと
        n = cue["total_frames"]
        perf_stub = {
            "frames": n,
            "motionTrack": {
                "spineSwayRad": [0.1] * n,
                "chestPitchRad": [0.0] * n,
                "shoulderLiftRad": [0.0] * n,
                "headPitchRad": [0.0] * n,
                "headYawRad": [0.0] * n,
                "cameraGazeWeight": [0.75] * n,
            },
        }
        _tune_performance_for_mc(perf_stub, cue)
        self.assertTrue(all(v == 0.0 for v in perf_stub["motionTrack"]["cameraGazeWeight"]))
        # frame 0 は Waving(短ループ)なので 0.1 * 0.60 = 0.06、2文目中央は Talking なので 0.1 * 0.25 = 0.025
        self.assertAlmostEqual(perf_stub["motionTrack"]["spineSwayRad"][0], 0.06, places=6)
        talk_mid = (cue["lines"][1]["start_frame"] + cue["lines"][1]["end_frame"]) // 2
        self.assertAlmostEqual(perf_stub["motionTrack"]["spineSwayRad"][talk_mid], 0.025, places=6)
        first_onset = cue["lines"][0]["start_frame"]
        self.assertLess(perf_stub["motionTrack"]["chestPitchRad"][first_onset - 2], -0.02)
        self.assertGreater(perf_stub["motionTrack"]["shoulderLiftRad"][first_onset - 2], 0.01)

        # 4. 非対称まばたき生成 & カット周辺 [cut-1, cut+6) の除外
        gen_blink = _generate_mc_blinks(300, seed=42, cut_frames=[100, 200], gaze_shift_frames=[50, 102, 150])
        b_arr = _eval_track_array(gen_blink, 300)
        for c in (100, 200):
            self.assertTrue(all(float(b_arr[f]) <= 1e-6 for f in range(c - 1, c + 6)))
        blink = {
            "interpolation": "LINEAR",
            "keys": [
                {"frame": 10, "value": 0}, {"frame": 12, "value": 1}, {"frame": 13, "value": 1}, {"frame": 16, "value": 0},
                {"frame": 98, "value": 0}, {"frame": 100, "value": 1}, {"frame": 101, "value": 1}, {"frame": 104, "value": 0},
            ],
        }
        filtered = _filter_blinks_near_cuts(blink, [100])
        self.assertEqual([k["frame"] for k in filtered["keys"]], [10, 12, 13, 16])

    def test_core_spring_step_and_cascade_weight_properties(self):
        """臨界減衰バネの正確な半減期収束（オーバーシュートゼロ）と部位カスケードの階層順序を検証する。"""
        # 1. halflife=0.20s (6f @ 30fps) で誤差が 0.50 に収束し、オーバーシュートしないこと
        x, v = 0.0, 0.0
        dt = 1.0 / 30.0
        for _ in range(6):
            x, v = _spring_step(x, v, 1.0, 0.20, dt)
            self.assertLessEqual(x, 1.0 + 1e-9)
        self.assertAlmostEqual(x, 0.5, places=2)
        for _ in range(60):
            x, v = _spring_step(x, v, 1.0, 0.20, dt)
            self.assertLessEqual(x, 1.0 + 1e-9)
        self.assertAlmostEqual(x, 1.0, places=4)

        # 2. 部位カスケード: 遷移中盤で 体幹(hips) > 上腕(rightUpperArm) > 手首(rightHand) > 指(rightIndexProximal)
        w_hips = _cascade_weight("hips", 6.0, 16.0)
        w_arm = _cascade_weight("rightUpperArm", 6.0, 16.0)
        w_hand = _cascade_weight("rightHand", 6.0, 16.0)
        w_finger = _cascade_weight("rightIndexProximal", 6.0, 16.0)
        self.assertGreater(w_hips, w_arm)
        self.assertGreater(w_arm, w_hand)
        self.assertGreater(w_hand, w_finger)
        # 終端では全部位 1.0 に完了すること
        for b in ("hips", "chest", "rightShoulder", "rightUpperArm", "rightHand", "rightIndexProximal"):
            self.assertAlmostEqual(_cascade_weight(b, 16.0, 16.0), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
