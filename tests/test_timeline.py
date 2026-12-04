"""音楽時刻、JSONポインタの評価と実際のコマキャッシュの影響範囲を検査する。"""

import json
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

from scene import Scene
from timeline import BeatGrid, Channel, ease

ROOT = Path(__file__).resolve().parents[1]


class TimelineTests(unittest.TestCase):
    def test_music_time_at_long_fractional_frame_rates(self):
        fps = Fraction(30000, 1001)
        before, after = Fraction(127), Fraction(137)
        tempo = {
            "bpm": 127,
            "offsetSeconds": 0.125,
            "changes": [{"at": "65:1", "bpm": 137}],
        }
        grid = BeatGrid(tempo, fps)
        for bar in (2, 64, 65, 66, 203, 1001):
            beat = (bar - 1) * 4 + Fraction(3, 2)
            expected = (
                Fraction(1, 8)
                + min(beat, 256) * 60 / before
                + max(0, beat - 256) * 60 / after
            )
            actual = grid.time(f"{bar}:2+1/2")
            self.assertEqual((actual, grid.beat(actual)), (expected, beat))
            self.assertLessEqual(
                abs(round(actual * fps) - expected * fps), Fraction(1, 2)
            )
        beats = BeatGrid(
            {"offsetSeconds": 0.25}, fps, 0.5, beat_times=[0, 0.39, 0.98, 1.5]
        )
        self.assertEqual(beats.time("1:2+1/2"), Fraction(87, 200))

    def test_eases_and_modulators(self):
        grid = BeatGrid({}, 24)
        self.assertAlmostEqual(ease([0.25, 0.1, 0.25, 1], 0.5), 0.8024034, places=6)
        channel = Channel(
            1, {"keys": [{"t": 0, "v": 2, "ease": "step"}, {"t": "1s", "v": 3}]}, grid
        )
        self.assertEqual([channel.at(f) for f in (0, 23, 24)], [2, 2, 3])
        for fn, at_beat, mid in (
            ("strobe", 1, 0),
            ("pulse", 1, np.exp(-3)),
            ("wave", 0, 0),
        ):
            c = Channel(0, {"mod": {"fn": fn}, "range": [0, 12]}, grid)
            self.assertAlmostEqual(c.at(0), at_beat)
            self.assertAlmostEqual(c.at(6), mid)
            self.assertEqual(c.at(12), 0)

    def test_external_beats_and_subtree_match_static_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "beats.json").write_text('{"beats":[0,0.4,0.8]}')
            doc = json.loads((ROOT / "examples/beat-stage.json").read_bytes())
            doc["resolution"] = [96, 64]
            doc["timeline"]["tempo"] = {"file": "beats.json"}

            def load(data):
                return Scene(root / "scene.json", json.dumps(data).encode())

            project = load(doc)
            plain = json.loads(json.dumps(doc))
            plain.pop("timeline")
            frame = 7
            for spec in doc["timeline"]["tracks"]:
                from timeline import pointer, replace_at

                path, _ = pointer(doc, spec["target"])
                plain = replace_at(
                    plain, path, project.timeline.channels[path].at(frame)
                )
            np.testing.assert_array_equal(
                project.frame(frame), load(plain).frame(frame)
            )
            np.testing.assert_array_equal(project.frame(0), project.frame(0))

    def test_plan_one_key_changes_only_open_neighbor_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "scene.json"
            cache = folder / "frames.db"
            scene = json.loads((ROOT / "examples/beat-stage.json").read_bytes())
            scene.update(resolution=[64, 48], frames=22)
            scene["timeline"] = {
                "tracks": [
                    {
                        "target": "/nodes/performer/color/1",
                        "keys": [
                            {"t": 3, "v": 0.05},
                            {"t": 9, "v": 0.2},
                            {"t": 17, "v": 0.81},
                        ],
                    }
                ]
            }
            path.write_text(json.dumps(scene))
            cmd = [sys.executable, str(ROOT / "cli.py")]
            subprocess.run(
                [
                    *cmd,
                    "render",
                    str(path),
                    "--out",
                    str(folder / "test.mp4"),
                    "--cache",
                    str(cache),
                ],
                check=True,
                capture_output=True,
            )
            scene["timeline"]["tracks"][0]["keys"][1]["v"] = 0.39
            path.write_text(json.dumps(scene))
            report = json.loads(
                subprocess.check_output(
                    [*cmd, "plan", str(path), "--cache", str(cache)]
                )
            )
            self.assertEqual(report["cache"]["render_ranges"], [[4, 17]])

    def test_rotation_stays_rigid_and_node_names_can_be_keys(self):
        doc = json.loads((ROOT / "examples/beat-stage.json").read_bytes())
        doc["nodes"]["keys"] = {"rotation": [0, 0, 0, 1]}
        target = "/nodes/keys/rotation"
        doc["timeline"] = {
            "tracks": [
                {
                    "target": target,
                    "keys": [
                        {"t": 0, "v": [0, 0, 0, 1]},
                        {"t": 4, "v": [0, 0, 1, 0]},
                        {"t": 8, "v": [0, 0, -1, 0]},
                    ],
                }
            ]
        }
        scene = Scene(ROOT / "test.json", json.dumps(doc).encode())
        for f in (7, 2, 1, 6):
            basis = scene.frame_inputs(f)[3]["keys"][:3, :3]
            np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(
            scene.frame_inputs(2)[3]["keys"][:2, 0], [0, 1], atol=1e-12
        )

    def test_speed_step_integrates_previous_frames_on_seek(self):
        from expression_fixture import build, scene

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            doc = scene("face.glb", build(folder / "face.glb"), frames=48)
            doc["nodes"]["face"]["clips"] = [
                {"gltf": "nod", "start": 0, "end": 48, "speed": 1}
            ]
            doc["timeline"] = {
                "tracks": [
                    {
                        "target": "/nodes/face/clips/0/speed",
                        "keys": [{"t": 0, "v": 2, "ease": "step"}, {"t": 24, "v": 1}],
                    }
                ]
            }
            project = Scene(folder / "scene.json", json.dumps(doc).encode())
            for frame, expected in (
                (25, 2 + 1 / 24),
                (1, 2 / 24),
                (24, 2),
                (23, 46 / 24),
            ):
                self.assertAlmostEqual(
                    project.frame_inputs(frame)[5]["face"][1], expected
                )

    def test_eye_and_target_whole_vector_channels_render_together(self):
        doc = json.loads((ROOT / "examples/beat-stage.json").read_bytes())
        doc["resolution"] = [96, 64]
        camera = doc["cameras"]["wide"]
        doc["timeline"] = {
            "tracks": [
                {
                    "target": f"/cameras/wide/{field}",
                    "keys": [{"t": 0, "v": camera[field]}],
                }
                for field in ("eye", "target")
            ]
        }
        scene = Scene(ROOT / "test.json", json.dumps(doc).encode())
        doc.pop("timeline")
        expected = Scene(ROOT / "test.json", json.dumps(doc).encode())
        np.testing.assert_array_equal(scene.frame(1), expected.frame(1))
