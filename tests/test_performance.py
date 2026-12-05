"""歌唱演技レイヤー(Performance IR)・ボーカル解析・ダンス強度減衰・デッドフェイス監査の単体テスト。"""

import json
import math
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import performance
from performance import (
    apply_to_scene,
    build_cut_gaze_envelope,
    build_performance,
    extract_vocal_features,
    measure_performance_expressiveness,
    validate_performance,
)


def _write_test_vocal_wav(path: Path, sr: int = 16000, duration: float = 4.0):
    """無音→フレーズ1(低音220Hz)→休符(ブレス)→フレーズ2(高音440Hz+6Hzビブラート・ロングトーン)の合成WAV。"""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros(n, dtype=np.float64)
    # フレーズ1: 0.6s .. 1.6s (220Hz)
    m1 = (t >= 0.6) & (t < 1.6)
    env1 = np.sin(math.pi * np.clip((t[m1] - 0.6) / 1.0, 0, 1)) ** 0.4
    sig[m1] = 0.55 * env1 * (np.sin(2 * math.pi * 220.0 * t[m1]) + 0.3 * np.sin(2 * math.pi * 440.0 * t[m1]))
    # 1.6s .. 2.2s は休符（ブレス区間）
    # フレーズ2: 2.2s .. 3.7s (440Hz + 6Hz ±0.5半音ビブラート・ロングトーン)
    m2 = (t >= 2.2) & (t < 3.7)
    t2 = t[m2] - 2.2
    freq = 440.0 * (2.0 ** ((0.45 * np.sin(2 * math.pi * 6.0 * t2)) / 12.0))
    phase = 2 * math.pi * np.cumsum(freq) / sr
    env2 = np.sin(math.pi * np.clip(t2 / 1.5, 0, 1)) ** 0.25
    sig[m2] = 0.85 * env2 * (np.sin(phase) + 0.25 * np.sin(2 * phase))

    pcm = np.clip(sig * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class TestPerformanceIR(unittest.TestCase):
    def test_vocal_feature_extraction_detects_pitch_breath_sustain_vibrato(self):
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "vocal.wav"
            _write_test_vocal_wav(wav)
            doc1 = build_performance(audio_path=wav, fps=30.0, frames=120)
            doc2 = build_performance(audio_path=wav, fps=30.0, frames=120)
            # 完全決定論一致
            self.assertEqual(doc1, doc2)
            validate_performance(doc1)

            feats = doc1["features"]
            # フレーズ2(高音440Hz: f75..105)はフレーズ1(低音220Hz: f22..44)より pitchNorm が高い
            p_low = float(np.mean(feats["pitchNorm"][22:44]))
            p_high = float(np.mean(feats["pitchNorm"][75:105]))
            self.assertGreater(p_high, p_low + 0.5)

            # フレーズ2の直前(1.75s..2.18s -> f52..65)にブレス吸気ピークが立つ
            breath_pre = float(np.max(feats["breath"][52:66]))
            self.assertGreater(breath_pre, 0.35)

            # フレーズ2後半(ロングトーン f85..105)で sustain と vibrato が立つ
            self.assertGreater(float(np.max(feats["sustain"][85:108])), 0.5)
            self.assertGreater(float(np.max(feats["vibrato"][75:108])), 0.2)

            # モーション演技：吸気時に胸開き(-X)・肩上がり(+)、高音で顎上げ(-X)
            mt = doc1["motionTrack"]
            self.assertLess(float(np.min(mt["chestPitchRad"][52:66])), -0.01)
            self.assertGreater(float(np.max(mt["shoulderLiftRad"][52:66])), 0.01)
            self.assertLess(float(np.mean(mt["headPitchRad"][78:102])), -0.01)
            # 感情トラックが非空で口パク/まばたきを含まない
            self.assertIn("happy", doc1["expressionTracks"])
            self.assertNotIn("aa", doc1["expressionTracks"])
            self.assertNotIn("blink", doc1["expressionTracks"])

    def test_cut_gaze_envelope_leads_cut_frames(self):
        env = build_cut_gaze_envelope([60, 120], fps=30.0, frames=150)
        # カット直前(f58)から立ち上がり、カット点(f60)でピーク1.0、離れると0
        self.assertGreater(env[58], 0.1)
        self.assertAlmostEqual(env[60], 1.0, places=4)
        self.assertEqual(env[10], 0.0)

    def test_apply_to_scene_preserves_lipsync_and_reduces_dead_face(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            wav = td_path / "vocal.wav"
            _write_test_vocal_wav(wav, duration=3.0)
            perf_path = td_path / "perf.json"
            doc = build_performance(
                audio_path=wav,
                fps=30.0,
                frames=90,
                annotations=[
                    {"start": 0.0, "end": 1.6, "emotion": "gentle", "intensity": 0.7},
                    {"start": 1.6, "end": 3.0, "emotion": "excited", "intensity": 0.9, "emphasis": [2.4]},
                ],
            )
            perf_path.write_text(json.dumps(doc), encoding="utf-8")

            # 既存の口パク付き簡易シーンへ適用し、口パクが保持されることを確認
            scene_in = td_path / "stage.json"
            scene_in.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "fps": 30,
                        "frames": 90,
                        "resolution": [320, 180],
                        "cameras": {"main": {"eye": [0, 1.3, 2.5], "target": [0, 1.2, 0], "fov": 40}},
                        "shots": [{"camera": "main", "start": 0, "end": 90}],
                        "nodes": {
                            "sophia": {
                                "model": "dummy.vrm",
                                "expressions": {
                                    "aa": {"interpolation": "LINEAR", "keys": [{"frame": 0, "value": 0.0}, {"frame": 30, "value": 0.7}]},
                                    "blink": {"interpolation": "LINEAR", "keys": [{"frame": 0, "value": 0.0}, {"frame": 45, "value": 1.0}]},
                                },
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            scene_out = td_path / "stage_perf.json"
            res = apply_to_scene(
                perf_path,
                scene_in,
                node_name="sophia",
                out_scene_path=scene_out,
            )
            self.assertIn("happy", res["appliedExpressions"])
            out_doc = json.loads(scene_out.read_text(encoding="utf-8"))
            exprs = out_doc["nodes"]["sophia"]["expressions"]
            # 口パクとまばたきは完全温存
            self.assertEqual(exprs["aa"]["keys"][1]["value"], 0.7)
            self.assertEqual(exprs["blink"]["keys"][1]["value"], 1.0)
            self.assertIn("happy", exprs)
            self.assertIn("surprised", exprs)

    def test_dance_attenuation_scales_down_on_high_velocity(self):
        # MotionLayers.performance のダンス強度減衰ロジックを直接検証
        from motion_layers import MotionLayers

        class _DummySk:
            bones = {"spine": 0, "upperChest": 1, "head": 2, "leftShoulder": 3, "rightShoulder": 4}
            def __init__(self):
                self.calls = []

            def rotate_branch(self, worlds, node, rot):
                self.calls.append((node, float(np.linalg.norm(rot - np.eye(3)))))

        ml = MotionLayers.__new__(MotionLayers)
        ml.sk = _DummySk()
        ml.rotate_local = lambda worlds, bone, rot: ml.sk.rotate_branch(worlds, bone, rot)

        perf_doc = {
            "frames": 4,
            "motionTrack": {
                "chestPitchRad": [-0.08] * 4,
                "shoulderLiftRad": [0.05] * 4,
                "headPitchRad": [-0.08] * 4,
                "headYawRad": [0.05] * 4,
                "spineSwayRad": [0.04] * 4,
                "cameraGazeWeight": [0.0] * 4,
                "danceAttenuation": {
                    "enabled": True,
                    "minScale": 0.25,
                    "velocityThresholdDegPerSec": 180.0,
                },
            },
        }
        worlds = {i: np.eye(4) for i in range(5)}
        ml.performance(worlds, 0, perf_doc, 1.0, after_ik=False, dance_velocity_deg_s=0.0)
        still_mag = sum(m for _, m in ml.sk.calls)
        ml.sk.calls.clear()
        ml.performance(worlds, 0, perf_doc, 1.0, after_ik=False, dance_velocity_deg_s=300.0)
        fast_mag = sum(m for _, m in ml.sk.calls)
        # 高速ダンス時は minScale=0.25 相当まで減衰する
        self.assertLess(fast_mag, still_mag * 0.35)
        self.assertGreater(fast_mag, still_mag * 0.15)

    def test_cli_performance_help_and_analyze(self):
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "vocal.wav"
            out = Path(td) / "perf.json"
            _write_test_vocal_wav(wav, duration=2.0)
            proc = subprocess.run(
                [sys.executable, str(REPO / "cli.py"), "performance", "analyze", str(wav), "--fps", "30", "--frames", "60", "--out", str(out)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["ok"])
            self.assertTrue(out.exists())

    def test_dead_face_audit_distinguishes_static_vs_expressive_scene(self):
        from scene import Values

        class _MockScene:
            def __init__(self, expr_spec):
                self.fps = 30.0
                self.frames = 90
                self.models = {"sophia": object()}
                self.choreos = {}
                self.expressions = {}
                if expr_spec:
                    self.expressions["sophia"] = Values(
                        expr_spec, dict.fromkeys(expr_spec, 0.0), "$.expressions", self.frames
                    )

            def evaluated(self, _tag, vals, _f):
                return vals

        # 無表情シーン（デッドフェイス3.0秒）
        dead_metrics = measure_performance_expressiveness(_MockScene({}))["sophia"]
        self.assertEqual(dead_metrics["maxDeadFaceSeconds"], 3.0)
        self.assertEqual(dead_metrics["expressionScore"], 0.0)

        # Performance IR 由来の表情トラックを載せたシーン
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "vocal.wav"
            _write_test_vocal_wav(wav, duration=3.0)
            doc = build_performance(audio_path=wav, fps=30.0, frames=90)
            live_metrics = measure_performance_expressiveness(
                _MockScene(doc["expressionTracks"])
            )["sophia"]
            self.assertLess(live_metrics["maxDeadFaceSeconds"], 0.5)
            self.assertGreater(live_metrics["activeEmotionRatio"], 0.8)
            self.assertGreater(live_metrics["expressionScore"], 40.0)


if __name__ == "__main__":
    unittest.main()
