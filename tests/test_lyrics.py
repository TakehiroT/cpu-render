"""字幕の時刻、線形合成、フレーム独立性と部分キャッシュ失効を検査する。"""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from lyrics import (
    EFFECTS,
    export_lrc,
    export_srt,
    import_lrc,
    import_srt,
    import_suno,
    validate,
)
from scene_io import SceneError
from text_overlay import TextLayers
from timeline import BeatGrid

ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / "tests/fixtures/text-test.ttf"


class TextScene(SimpleNamespace):
    def asset(self, name, path):
        p = self.path.parent / name
        self.hashes[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        return p


def scene(root, doc, w=960, h=540):
    return TextScene(
        path=root / "scene.json",
        doc=doc,
        w=w,
        h=h,
        fps=24,
        frames=72,
        timeline=None,
        hashes={},
    )


class LyricsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "font.ttf").write_bytes(FONT.read_bytes())

    def captions(self, **style):
        return {
            "captions": {
                "font": "font.ttf",
                "style": style,
                "items": [{"text": "光の中で踊る Sophia 123", "start": 0, "end": 72}],
            }
        }

    def draw(self, layers, frame):
        hdr = np.full((layers.h, layers.w, 3), 0.02, np.float32)
        layers.apply_hdr(hdr, frame)
        return hdr

    def test_srt_and_lrc_round_trips_include_gaps_and_unicode(self):
        grid = BeatGrid({}, 24)
        doc = {
            "version": 1,
            "cues": [
                {"text": "光の中で", "start": "0.125s", "end": "1.25s"},
                {"text": "Sophia 123", "start": "2s", "end": "3.333s"},
            ],
        }
        self.assertEqual(import_srt(export_srt(doc, grid)), doc)
        self.assertEqual(import_lrc(export_lrc(doc, grid)), doc)
        lrc = import_lrc(
            "[ar:Sophia]\n[offset:100]\n[00:01.00][00:03.00]光\n[00:05.00]\n"
        )
        self.assertEqual(
            [(c["start"], c["end"]) for c in lrc["cues"]],
            [("1.1s", "3.1s"), ("3.1s", "5.1s")],
        )

    def test_suno_words_preserve_lyric_text_and_line_boundaries(self):
        doc = import_suno(
            {
                "alignedWords": [
                    {"word": "光の", "startS": 0, "endS": 0.5},
                    {"word": "中で\nSophia ", "startS": 0.5, "endS": 1.5},
                    {"word": "123", "startS": 1.5, "endS": 2},
                ]
            }
        )
        self.assertEqual([c["text"] for c in doc["cues"]], ["光の中で", "Sophia 123"])
        validate(doc, BeatGrid({}, 24))

    def test_bad_nested_times_and_invalid_beats_are_rejected(self):
        for cue in [
            {"text": "光", "start": "1:5", "end": "2:1"},
            {"text": "光", "start": 10, "end": 9},
            {
                "text": "光",
                "start": 0,
                "end": 24,
                "words": [{"text": "光", "start": 0, "end": 25}],
            },
            {"text": "光", "start": 0, "end": 24, "style": {"safe": [0.9, 0, 0.1, 1]}},
        ]:
            with self.subTest(cue=cue), self.assertRaises(SceneError):
                validate({"version": 1, "cues": [cue]}, BeatGrid({}, 24))

    def test_all_effects_are_identical_in_random_serial_and_parallel_order(self):
        for effect in EFFECTS:
            with self.subTest(effect=effect):
                doc = self.captions(effect=effect)
                layers = TextLayers(scene(self.root, doc, 320, 180))
                frames = [0, 1, 3, 9, 23, 40, 70]

                def digest(f):
                    return hashlib.sha256(self.draw(layers, f)).hexdigest()

                expected = {f: digest(f) for f in frames}
                self.assertGreater(len(set(expected.values())), 1)
                with ThreadPoolExecutor(4) as pool:
                    actual = list(pool.map(digest, frames[::-1]))
                self.assertEqual(actual, [expected[f] for f in frames[::-1]])
                independent = TextLayers(scene(self.root, doc, 320, 180))
                self.assertEqual(
                    hashlib.sha256(self.draw(independent, 23)).hexdigest(), expected[23]
                )

    def test_font_content_change_changes_active_dependency_only(self):
        doc = self.captions()
        doc["captions"]["items"][0].update(start=12, end=24)
        layers = TextLayers(scene(self.root, doc))
        before = layers.dependencies(15)
        with (self.root / "font.ttf").open("ab") as f:
            f.write(b"test-font-revision")
        updated = TextLayers(scene(self.root, doc))
        self.assertNotEqual(before, updated.dependencies(15))
        self.assertEqual(layers.dependencies(2), updated.dependencies(2))

    def test_lyrics_one_line_edit_changes_only_its_active_interval(self):
        cues = [
            {"text": "光", "start": 0, "end": 24},
            {"text": "影", "start": 24, "end": 48},
            {"text": "Sophia", "start": 48, "end": 72},
        ]
        path = self.root / "lyrics.json"
        path.write_text(json.dumps({"version": 1, "cues": cues}))
        doc = {"lyrics": {"font": "font.ttf", "file": "lyrics.json"}}
        before = TextLayers(scene(self.root, doc))
        cues[1]["text"] = "世界"
        path.write_text(json.dumps({"version": 1, "cues": cues}))
        after = TextLayers(scene(self.root, doc))
        self.assertEqual(
            [f for f in range(72) if before.dependencies(f) != after.dependencies(f)],
            list(range(24, 48)),
        )

    def test_text_size_and_positions_match_across_three_resolutions(self):
        small = None
        for w, h in [(960, 540), (1920, 1080), (3840, 2160)]:
            layers = TextLayers(scene(self.root, self.captions(), w, h))
            rgb = self.draw(layers, 20)
            # 線形画素で解像度比較し、ディスプレイ符号化による非線形平均を避ける。
            channel = Image.fromarray(rgb[:, :, 0], mode="F").resize(
                (960, 540), Image.Resampling.LANCZOS
            )
            arr = np.asarray(channel)
            if small is None:
                small = arr
            else:
                psnr = -10 * np.log10(np.mean((arr - small) ** 2))
                self.assertGreater(psnr, 35)
            self.assertTrue(
                all(0 <= x <= 1 for x in layers.bounds(20)[0]["normalized"])
            )

    def test_clipped_text_and_alpha_zero_are_safe(self):
        doc = self.captions(position=[0, 0], anchor="bottom_right")
        layers = TextLayers(scene(self.root, doc, 96, 64))
        np.testing.assert_array_equal(
            self.draw(layers, 0), np.full((64, 96, 3), 0.02, np.float32)
        )
        doc = self.captions(opacity=0)
        layers = TextLayers(scene(self.root, doc, 96, 64))
        self.assertEqual(layers.bounds(0), [])

    def test_scene_profile_export_uses_external_beats_audio_offset_and_boundary_clipping(
        self,
    ):
        import wave
        from test_scene import fixture
        from scene import open_project

        audio = self.root / "audio.wav"
        with wave.open(str(audio), "wb") as file:
            file.setnchannels(2)
            file.setsampwidth(2)
            file.setframerate(48000)
            file.writeframes(bytes(48000 * 4 * 8))
        (self.root / "beats.json").write_text(
            '{"beats":[0,0.6,1.25,2,2.8,3.5,4.2,4.9]}'
        )
        doc = fixture()
        doc.update(
            frames=120,
            fps=24,
            audio={"file": "audio.wav", "offsetSeconds": 0.5},
            timeline={
                "tempo": {"file": "beats.json", "offsetSeconds": 0.25},
                "tracks": [],
            },
            profiles={"short": {"resolution": [90, 160], "excerpt": ["1:2", "2:2"]}},
        )
        scene_path = self.root / "scene.json"
        scene_path.write_text(json.dumps(doc))
        lyric = {
            "version": 1,
            "cues": [
                {"text": "光", "start": "1:1+1/2", "end": "1:3"},
                {"text": "世界", "start": "1:3", "end": "2:1"},
                {"text": "Sophia", "start": "2:1", "end": "2:3"},
            ],
        }
        path = self.root / "lyrics.json"
        path.write_text(json.dumps(lyric))
        out = self.root / "short.srt"
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "cli.py"),
                "lyrics",
                "export",
                str(path),
                "--scene",
                str(scene_path),
                "--profile",
                "short",
                "--out",
                str(out),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        exported = import_srt(out.read_text())
        view = open_project(scene_path, profile="short")
        leaf, first, last = view.parts[0]
        grid = leaf.music_grid
        origin = first / 24
        duration = view.frames / 24
        self.assertEqual(exported["cues"][0]["start"], "0s")
        self.assertEqual(
            [c["text"] for c in exported["cues"]], ["光", "世界", "Sophia"]
        )
        expected = float(grid.time("1:3")) - origin
        self.assertAlmostEqual(
            float(grid.time(exported["cues"][1]["start"])), expected, places=3
        )
        # 末尾もクリップされ、抜粋尺を超えるCCを作らない。
        self.assertAlmostEqual(
            float(grid.time(exported["cues"][-1]["end"])), duration, places=3
        )

    def test_scene_export_protects_sequence_child_scene_and_assets(self):
        from test_scene import fixture

        scene_path = self.root / "child.json"
        audio = self.root / "tone.wav"
        with wave.open(str(audio), "wb") as stream:
            stream.setnchannels(2)
            stream.setsampwidth(2)
            stream.setframerate(48000)
            stream.writeframes(bytes(4800 * 4))
        doc = fixture()
        doc["audio"] = {"file": "tone.wav"}
        scene_path.write_text(json.dumps(doc))
        sequence = self.root / "sequence.json"
        sequence.write_text(
            json.dumps({"version": 1, "sequence": [{"scene": "child.json"}]})
        )
        lyric = self.root / "lyrics.json"
        lyric.write_text(
            json.dumps(
                {"version": 1, "cues": [{"text": "光", "start": "0s", "end": "0.1s"}]}
            )
        )
        for target in (scene_path, sequence, lyric, audio):
            before = target.read_bytes()
            process = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "cli.py"),
                    "lyrics",
                    "export",
                    str(lyric),
                    "--scene",
                    str(sequence),
                    "--out",
                    str(target),
                    "--format",
                    "srt",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(process.returncode, 2, process.stdout or process.stderr)
            self.assertEqual(target.read_bytes(), before)
            self.assertFalse(json.loads(process.stderr)["ok"])

    def test_import_export_reject_hardlinks_of_the_input(self):
        for action, name, body, suffix in (
            ("export", "lyrics.json", '{"version":1,"cues":[]}', ".srt"),
            ("import", "lyrics.srt", "1\n00:00:00,000 --> 00:00:01,000\n光\n", ".json"),
        ):
            source = self.root / name
            source.write_text(body)
            target = self.root / (action + suffix)
            target.hardlink_to(source)
            process = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "cli.py"),
                    "lyrics",
                    action,
                    str(source),
                    "--out",
                    str(target),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(process.returncode, 2, process.stdout or process.stderr)
            self.assertEqual(source.read_text(), body)
            self.assertEqual(target.read_text(), body)

    def test_scene_export_rejects_hardlinks_of_child_scene_and_audio(self):
        from test_scene import fixture

        scene_path = self.root / "hardlink-child.json"
        audio = self.root / "hardlink-tone.wav"
        with wave.open(str(audio), "wb") as stream:
            stream.setnchannels(2)
            stream.setsampwidth(2)
            stream.setframerate(48000)
            stream.writeframes(bytes(4800 * 4))
        doc = fixture()
        doc["audio"] = {"file": audio.name}
        scene_path.write_text(json.dumps(doc))
        sequence = self.root / "hardlink-sequence.json"
        sequence.write_text(
            json.dumps({"version": 1, "sequence": [{"scene": scene_path.name}]})
        )
        lyric = self.root / "hardlink-lyrics.json"
        lyric.write_text('{"version":1,"cues":[]}')
        for source in (scene_path, audio):
            target = self.root / (source.name + ".srt")
            target.hardlink_to(source)
            before = source.read_bytes()
            process = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "cli.py"),
                    "lyrics",
                    "export",
                    str(lyric),
                    "--scene",
                    str(sequence),
                    "--out",
                    str(target),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(process.returncode, 2, process.stdout or process.stderr)
            self.assertEqual(source.read_bytes(), before)

    def test_shared_output_protection_rejects_two_output_hardlinks(self):
        from diagnostics import protect

        source = self.root / "project.json"
        source.write_text("{}")
        one = self.root / "one.srt"
        one.write_text("prior output")
        two = self.root / "two.srt"
        two.hardlink_to(one)
        project = SimpleNamespace(path=source, hashes={})
        with self.assertRaisesRegex(ValueError, "ファイル実体"):
            protect(project, [one, two])
        protect(project, [self.root / "new-one.srt", self.root / "new-two.srt"])
        self.assertEqual(one.read_text(), "prior output")

    def test_export_rejects_profile_without_scene_and_protects_the_input(self):
        path = self.root / "lyrics.json"
        source = '{"version":1,"cues":[]}'
        path.write_text(source)
        for tail in (
            ["--profile", "missing", "--out", str(self.root / "out.srt")],
            ["--out", str(path)],
        ):
            process = subprocess.run(
                [sys.executable, str(ROOT / "lyrics.py"), "export", str(path), *tail],
                capture_output=True,
                text=True,
            )
            self.assertEqual(process.returncode, 2)
            self.assertFalse(json.loads(process.stderr)["ok"])
            self.assertEqual(path.read_text(), source)

    def test_cli_import_export_and_bad_input_return_machine_readable_status(self):
        source = self.root / "test.srt"
        source.write_text("1\n00:00:00,000 --> 00:00:01,000\n光の中で\n")
        lyric = self.root / "lyrics.json"

        def run(*args):
            p = subprocess.run(
                [sys.executable, str(ROOT / "lyrics.py"), *map(str, args)],
                capture_output=True,
                text=True,
            )
            return p.returncode, json.loads(p.stdout or p.stderr)

        self.assertEqual(run("import", source, "--out", lyric)[0], 0)
        self.assertEqual(run("export", lyric, "--out", self.root / "out.srt")[0], 0)
        self.assertEqual(
            import_srt((self.root / "out.srt").read_text()),
            import_srt(source.read_text()),
        )
        lyric.write_text(
            '{"version":1,"cues":[{"text":"光","start":"1:5","end":"2:1"}]}'
        )
        code, report = run("check", lyric)
        self.assertEqual(code, 2)
        self.assertFalse(report["ok"])
