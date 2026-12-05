"""リップシンクの公開入力形式、時刻、閉口・速度、監査の符号を検査する。"""

import json
import tempfile
import unittest
import wave
import subprocess
import sys
from pathlib import Path

import numpy as np

from lip_audio import RATE, VOWELS, align_symbols, features
from lip_text import CLOSED, REST, lyric_symbols, phones, timing
from lipsync import audit, labels_for, make_tracks, weights_for


class LipSyncTests(unittest.TestCase):
    def test_phones_and_kana(self):
        self.assertEqual(phones("AY1"), [0, 1])
        self.assertEqual(phones("M"), [CLOSED])
        self.assertEqual(
            lyric_symbols("まっちゃ、ビューティー"),
            [CLOSED, 0, REST, 0, CLOSED, 2, 2, 1, 1],
        )

    def test_srt_suno_and_htk(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "test.srt"
            p.write_bytes("1\r\n00:00:00,000 --> 00:00:00,550\r\nあめ\r\n".encode())
            self.assertEqual(timing(p), [(0, 0.55, "text", "あめ")])
            p = p.with_suffix(".json")
            p.write_text(
                json.dumps(
                    {
                        "data": {
                            "alignedWords": [
                                {"word": "あめ", "startS": 0, "endS": 0.55}
                            ]
                        }
                    }
                )
            )
            self.assertEqual(timing(p), [(0, 0.55, "text", "あめ")])
            p.write_text(
                json.dumps(
                    {
                        "phonemes": [
                            {"phone": "a", "start": 0.3, "end": 0.6},
                            {"phone": "b", "start": 0.5, "end": 0.8},
                        ]
                    }
                )
            )
            with self.assertRaises(ValueError):
                timing(p)
            p = p.with_suffix(".lab")
            p.write_text("0 2500000 a\n2500000 5000000 m\n5000000 10000000 i\n")
            labels, mode = labels_for(p, None, np.ones(100), np.zeros((100, 5)), 1.0)
            self.assertEqual(mode, "alignment")
            result = make_tracks(labels, np.ones(100), 30, 30, 0.035, 0.045, 4.0)
            weights = weights_for(result, 30)
            self.assertEqual(set(result), set(VOWELS))
            self.assertEqual(weights[8:15].max(), 0)
            self.assertGreater(weights[23:, 1].max(), 0.95)
            self.assertLessEqual(
                abs(np.diff(weights.sum(axis=1))).max(), 4 / 30 + 1.0e-6
            )

    def test_static_missing_and_step_weights_match_renderer(self):
        w = weights_for(
            {
                "aa": 0.3,
                "ee": {
                    "interpolation": "STEP",
                    "keys": [{"frame": 0, "value": 0}, {"frame": 3, "value": 1}],
                },
            },
            5,
        )
        np.testing.assert_array_equal(w[:, 0], [0.3] * 5)
        np.testing.assert_array_equal(w[:, 1], [0] * 5)
        np.testing.assert_array_equal(w[:, 3], [0, 0, 0, 1, 1])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.srt"
            path.write_text("  ")
            with self.assertRaisesRegex(ValueError, "空"):
                timing(path)

    def test_alignment_keeps_silence_and_vowel_order(self):
        costs = np.full((90, 5), 3.0)
        costs[10:43, 0] = 0
        costs[50:80, 1] = 0
        level = np.zeros(90)
        level[10:43] = level[50:80] = 1
        labels = align_symbols([0, CLOSED, 1], level, costs)
        self.assertEqual(
            (labels[0], labels[25], labels[65], labels[-1]), (REST, 0, 1, REST)
        )

    def test_scene_with_only_some_vowels_can_be_rendered(self):
        from expression_fixture import build, scene
        from scene import Scene

        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            model = folder / "face.vrm"
            front = build(model)
            doc = scene(model.name, front, 12)
            source = folder / "scene.json"
            source.write_text(json.dumps(doc))
            wav = folder / "voice.wav"
            with wave.open(str(wav), "wb") as f:
                f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                samples = 8000 * np.sin(2 * np.pi * 180 * np.arange(RATE) / RATE)
                f.writeframes(samples.astype("<i2").tobytes())
            data = folder / "phones.lab"
            data.write_text("0 10000000 a")
            out = folder / "with-mouth.json"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve().parents[1] / "cli.py"),
                "lipsync",
                str(wav),
                "--scene",
                str(source),
                "--node",
                "face",
                "--alignment",
                str(data),
                "--out",
                str(out),
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            self.assertNotIn(
                "ou", json.loads(out.read_bytes())["nodes"]["face"]["expressions"]
            )
            self.assertTrue(Scene(out).frame(5).any())
            audit_cmd = [
                cmd[0],
                cmd[1],
                "lipsync-audit",
                str(wav),
                str(source),
                "--node",
                "face",
            ]
            closed = subprocess.run(audit_cmd, check=True, capture_output=True)
            self.assertIsNone(json.loads(closed.stdout)["lagFrames"])
            data.write_text("0 10000000 u")
            previous = out.read_bytes()
            result = subprocess.run(cmd, check=False, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("ou", json.loads(result.stderr)["error"])
            self.assertEqual(previous, out.read_bytes())

    def test_audit_detects_late_mouth(self):
        t = np.arange(RATE * 3) / RATE
        env = ((t > 0.38) & (t < 0.92)) | ((t > 1.47) & (t < 2.28))
        sound = np.sin(2 * np.pi * 190 * t) * env
        level, _ = features(sound)
        weights = make_tracks(np.zeros(len(level), int), level, 90, 30, 0.01, 0.01, 30)
        for track in weights.values():
            for key in track["keys"]:
                key["frame"] = min(89, key["frame"] + 4)
        report = audit(weights, sound, 30, 90)
        self.assertEqual(report["lagFrames"], 4)
        self.assertGreater(report["energyCorrelation"], 0.95)
        self.assertIsNone(audit(weights, np.zeros_like(sound), 30, 90)["lagFrames"])
