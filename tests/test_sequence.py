import json
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from test_scene import fixture

from scene import Scene, SceneError, open_project, render


class SequenceTest(unittest.TestCase):
    def test_two_scenes_trim_picture_and_audio_at_the_same_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            first = fixture()
            first.update(fps=4)
            silent = tmp / "silent.json"
            silent.write_text(json.dumps(first))
            time = np.arange(48000) / 48000
            freq = np.where(time < 0.5, 330, 880)
            with wave.open(str(tmp / "tones.wav"), "wb") as wav:
                wav.setparams((1, 2, 48000, 48000, "NONE", ""))
                wav.writeframes(
                    np.rint(12000 * np.sin(time * 2 * np.pi * freq))
                    .astype("<i2")
                    .tobytes()
                )
            second = first | {
                "audio": {"file": "tones.wav"},
                "background": [0.2, 0.1, 0.15],
            }
            sound = tmp / "sound.json"
            sound.write_text(json.dumps(second))
            manifest = {
                "version": 1,
                "sequence": [
                    {"scene": "silent.json", "in": 1, "out": 3},
                    {"scene": "sound.json", "in": 2, "out": 4},
                ],
            }
            sequence = tmp / "sequence.json"
            sequence.write_text(json.dumps(manifest))
            project = open_project(sequence)
            self.assertEqual(project.frames, 4)
            np.testing.assert_array_equal(project.frame(1), Scene(silent).frame(2))
            np.testing.assert_array_equal(project.frame(2), Scene(sound).frame(2))
            mp4 = tmp / "sequence.mp4"
            render(project, mp4)
            audio = np.frombuffer(
                subprocess.check_output(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-i",
                        str(mp4),
                        "-map",
                        "0:a:0",
                        "-ar",
                        "8000",
                        "-ac",
                        "1",
                        "-f",
                        "f32le",
                        "-",
                    ]
                ),
                "<f4",
            )
            self.assertLess(abs(audio[400:3200]).max(), 0.001)
            segment = audio[4400:7600]
            peak = np.argmax(abs(np.fft.rfft(segment))) * 8000 / len(segment)
            self.assertAlmostEqual(peak, 880, delta=4)
            second["fps"] = 5
            sound.write_text(json.dumps(second))
            with self.assertRaisesRegex(SceneError, "fps"):
                open_project(sequence)
