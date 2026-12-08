"""Phase 5 バックエンド（studio_face.py / ハレーション / 新規MVルック / AOVコマンド）の単体・結合テスト。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import tempfile
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

_TESTS_DIR = Path(__file__).resolve().parent
_REPO_DIR = _TESTS_DIR.parent
for _p in (str(_REPO_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import aov_export
import expression as expression_mod
import post
import studio_face
from look_presets import builtin_look
from render import get_lib
from scene import open_project
from scene_io import SceneError, read_json, scene_validator
from studio_edit import FORBIDDEN_POST_KEYS, History, SAFE_AUTORIM_KEYS, SAFE_POST_OPS, address
from test_scene import fixture


def _actor_scene_doc(*, frames: int = 120, fps: int = 24) -> dict:
    return {
        "version": 1,
        "frames": frames,
        "fps": fps,
        "samples": 1,
        "resolution": [96, 64],
        "background": [0.02, 0.03, 0.05],
        "light": {
            "direction": [-0.3, 0.7, 0.6],
            "color": [1.0, 0.96, 0.92],
            "ambient": 0.4,
            "diffuse": 0.8,
        },
        "nodes": {
            "hero": {
                "model": "hero.vrm",
                "translation": [0.0, 0.0, 0.0],
            }
        },
        "cameras": {
            "main": {"eye": [0.0, 1.4, 2.4], "target": [0.0, 1.35, 0.0], "fov": 38}
        },
        "shots": [{"start": 0, "camera": "main"}],
    }


def _apply_and_validate(doc: dict, ops: list[dict]) -> dict:
    raw = (json.dumps(doc, ensure_ascii=False) + "\n").encode("utf-8")
    history = History(raw)
    updated = history.candidate(ops, None)
    err = next(scene_validator().iter_errors(updated), None)
    if err is not None:
        raise AssertionError(f"schema validation failed at {err.json_path}: {err.message}")
    return updated


def _write_sine_wav(path: Path, seconds: float = 2.0, rate: int = 16000) -> None:
    n = int(seconds * rate)
    t = np.arange(n, dtype=np.float64) / rate
    # 0.2s〜1.4s に有声区間を作り、残りを無音にする
    env = np.where((t >= 0.2) & (t <= 1.4), 0.6, 0.0)
    sig = env * (0.65 * np.sin(2.0 * math.pi * 690.0 * t) + 0.35 * np.sin(2.0 * math.pi * 1540.0 * t))
    pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())


class TestStudioFacePresetsAndStamp(unittest.TestCase):
    def test_list_expression_presets_contains_required_mv_presets(self):
        presets = studio_face.list_expression_presets()
        ids = {p["id"] for p in presets}
        expected = {
            "smile",
            "wink_left",
            "wink_right",
            "sing_open",
            "surprised",
            "cool_focus",
            "sad_soft",
        }
        self.assertTrue(expected <= ids)
        for p in presets:
            self.assertTrue(p["label"])
            self.assertTrue(p["expressions"])
            for expr_name, weight in p["expressions"].items():
                self.assertIn(expr_name, expression_mod.PRESETS)
                self.assertGreaterEqual(weight, 0.0)
                self.assertLessEqual(weight, 1.0)
        # 返却値の変更が内部定義を汚染しないこと
        presets[0]["expressions"]["happy"] = 0.0
        fresh = studio_face.list_expression_presets()
        self.assertGreater(fresh[0]["expressions"]["happy"], 0.0)

    def test_expression_stamp_adds_and_splices_preserving_outside_keys(self):
        doc = _actor_scene_doc(frames=100, fps=24)
        summary, ops = studio_face.build_expression_stamp_patch(
            doc,
            node="hero",
            start_frame=20,
            end_frame=35,
            preset="wink_left",
            intensity=0.8,
            fade_frames=4,
        )
        self.assertEqual(summary["preset"], "wink_left")
        self.assertEqual(summary["tracks"], ["blinkLeft", "happy"])
        updated = _apply_and_validate(doc, ops)
        happy_track = updated["nodes"]["hero"]["expressions"]["happy"]
        self.assertEqual(studio_face._eval_track(happy_track, 0), 0.0)
        self.assertEqual(studio_face._eval_track(happy_track, 16), 0.0)
        self.assertAlmostEqual(studio_face._eval_track(happy_track, 20), 0.36, places=4)
        self.assertAlmostEqual(studio_face._eval_track(happy_track, 35), 0.36, places=4)
        self.assertEqual(studio_face._eval_track(happy_track, 39), 0.0)

        # 既存キー（フレーム 0, 5, 80, 95）を保持しつつ中間にスタンプを差し込む
        updated["nodes"]["hero"]["expressions"]["happy"] = {
            "interpolation": "LINEAR",
            "keys": [
                {"frame": 0, "value": 0.1},
                {"frame": 5, "value": 0.4},
                {"frame": 10, "value": 0.1},
                {"frame": 80, "value": 0.2},
                {"frame": 95, "value": 0.5},
            ],
        }
        _, ops2 = studio_face.build_expression_stamp_patch(
            updated,
            node="hero",
            start_frame=40,
            end_frame=50,
            preset="smile",
            intensity=1.0,
            fade_frames=5,
        )
        updated2 = _apply_and_validate(updated, ops2)
        keys = updated2["nodes"]["hero"]["expressions"]["happy"]["keys"]
        by_frame = {k["frame"]: k["value"] for k in keys}
        # 区間外キーがそのまま保持されていること
        self.assertEqual(by_frame[0], 0.1)
        self.assertEqual(by_frame[5], 0.4)
        self.assertEqual(by_frame[10], 0.1)
        self.assertEqual(by_frame[80], 0.2)
        self.assertEqual(by_frame[95], 0.5)
        # スタンプ区間は 0.85
        self.assertAlmostEqual(by_frame[40], 0.85, places=4)
        self.assertAlmostEqual(by_frame[50], 0.85, places=4)
        # フレームは厳密昇順
        frames_seq = [k["frame"] for k in keys]
        self.assertEqual(frames_seq, sorted(set(frames_seq)))

    def test_expression_stamp_zero_fade_and_validation_errors(self):
        doc = _actor_scene_doc(frames=30, fps=24)
        doc["nodes"]["hero"]["expressions"] = {"sad": 0.2}
        _, ops = studio_face.build_expression_stamp_patch(
            doc,
            node="hero",
            start_frame=10,
            end_frame=15,
            preset="sad_soft",
            intensity=1.0,
            fade_frames=0,
        )
        updated = _apply_and_validate(doc, ops)
        sad_track = updated["nodes"]["hero"]["expressions"]["sad"]
        self.assertAlmostEqual(studio_face._eval_track(sad_track, 9), 0.2, places=4)
        self.assertAlmostEqual(studio_face._eval_track(sad_track, 10), 0.65, places=4)
        self.assertAlmostEqual(studio_face._eval_track(sad_track, 15), 0.65, places=4)
        self.assertAlmostEqual(studio_face._eval_track(sad_track, 16), 0.2, places=4)

        with self.assertRaises(SceneError):
            studio_face.build_expression_stamp_patch(
                doc, node="hero", start_frame=10, end_frame=15, preset="unknown_preset"
            )
        with self.assertRaises(SceneError):
            studio_face.build_expression_stamp_patch(
                doc, node="hero", start_frame=20, end_frame=10, preset="smile"
            )
        with self.assertRaises(SceneError):
            studio_face.build_expression_stamp_patch(
                doc, node="hero", start_frame=0, end_frame=30, preset="smile"
            )


class TestAutoFacePatch(unittest.TestCase):
    def test_auto_face_with_lyrics_srt_fallback_blink_and_gaze_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt = root / "lyrics.srt"
            srt.write_text(
                "1\n00:00:00,200 --> 00:00:01,500\nあいうえお\n\n"
                "2\n00:00:02,000 --> 00:00:03,500\nまみむめも\n",
                encoding="utf-8",
            )
            doc = _actor_scene_doc(frames=120, fps=24)
            doc["lyrics"] = {"file": "lyrics.srt", "font": "font.ttf"}
            scene_path = root / "scene.json"

            summary1, ops1 = studio_face.build_auto_face_patch(scene_path, doc, seed=42)
            summary2, ops2 = studio_face.build_auto_face_patch(scene_path, doc, seed=42)
            self.assertEqual(summary1, summary2)
            self.assertEqual(ops1, ops2)
            self.assertEqual(summary1["node"], "hero")
            self.assertEqual(summary1["lip"]["mode"], "lyrics_timing")
            self.assertGreater(summary1["blink"]["blinks"], 0)
            self.assertGreater(summary1["look"]["glances"], 0)

            updated = _apply_and_validate(doc, ops1)
            exprs = updated["nodes"]["hero"]["expressions"]
            for name in ("aa", "ih", "ou", "ee", "oh", "blink", "lookLeft", "lookRight", "lookUp", "lookDown"):
                self.assertIn(name, exprs)

            # 視線の左右・上下は同一フレームで同時非ゼロにならないこと
            for f in range(doc["frames"]):
                left = studio_face._eval_track(exprs["lookLeft"], f)
                right = studio_face._eval_track(exprs["lookRight"], f)
                up = studio_face._eval_track(exprs["lookUp"], f)
                down = studio_face._eval_track(exprs["lookDown"], f)
                self.assertFalse(left > 0.0 and right > 0.0, f"frame {f}: {left}, {right}")
                self.assertFalse(up > 0.0 and down > 0.0, f"frame {f}: {up}, {down}")

            # seed を変えるとまばたき/視線が変化すること
            _, ops_other = studio_face.build_auto_face_patch(scene_path, doc, seed=99)
            self.assertNotEqual(ops1, ops_other)

    def test_auto_face_with_captions_fallback_and_audio_when_ffmpeg_available(self):
        doc = _actor_scene_doc(frames=72, fps=24)
        doc["captions"] = {
            "font": "font.ttf",
            "items": [
                {"start": 6, "end": 30, "text": "きらめく ほしぞら"},
                {"start": 36, "end": 60, "text": "hello world"},
            ],
        }
        summary, ops = studio_face.build_auto_face_patch(None, doc, seed=7)
        self.assertEqual(summary["lip"]["mode"], "captions_fallback")
        updated = _apply_and_validate(doc, ops)
        self.assertIn("aa", updated["nodes"]["hero"]["expressions"])

        if shutil.which("ffmpeg"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                wav_path = root / "vocal.wav"
                _write_sine_wav(wav_path, seconds=2.0)
                doc_audio = _actor_scene_doc(frames=48, fps=24)
                doc_audio["audio"] = {"file": "vocal.wav"}
                summary_a, ops_a = studio_face.build_auto_face_patch(
                    root / "scene.json", doc_audio, seed=3
                )
                self.assertEqual(summary_a["lip"]["mode"], "audio")
                updated_a = _apply_and_validate(doc_audio, ops_a)
                aa_vals = [
                    studio_face._eval_track(updated_a["nodes"]["hero"]["expressions"]["aa"], f)
                    for f in range(48)
                ]
                self.assertGreater(max(aa_vals), 0.1)

    def test_auto_face_selective_toggles(self):
        doc = _actor_scene_doc(frames=60, fps=24)
        summary, ops = studio_face.build_auto_face_patch(
            None, doc, enable_lip=False, enable_blink=True, enable_look=False, seed=1
        )
        self.assertEqual(summary["tracks"], ["blink"])
        updated = _apply_and_validate(doc, ops)
        self.assertEqual(list(updated["nodes"]["hero"]["expressions"].keys()), ["blink"])


class TestHalationAndLookPresets(unittest.TestCase):
    def _scene_with_post(self, stages):
        doc = fixture()
        doc["nodes"]["red"].update(color=[0, 0, 0], emission=[5.0, 4.5, 4.0])
        doc["post"] = stages
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.json"
            path.write_text(json.dumps(doc))
            return open_project(path)

    def test_halation_default_off_is_bit_exact(self):
        lib = get_lib()
        base_hdr = np.zeros((48, 64, 3), dtype=np.float32)
        base_hdr[20:28, 28:36, :] = [4.0, 3.5, 3.0]

        s_plain = self._scene_with_post([{"op": "bloom", "radius": 0.2, "strength": 0.25}]).post
        s_zero = self._scene_with_post([{"op": "bloom", "radius": 0.2, "strength": 0.25, "halation": 0.0}]).post

        h1, h2 = base_hdr.copy(), base_hdr.copy()
        r1, r2 = np.empty(h1.shape, np.uint8), np.empty(h2.shape, np.uint8)
        s_plain.apply(lib, h1, r1, 0)
        s_zero.apply(lib, h2, r2, 0)
        np.testing.assert_array_equal(r1, r2)
        np.testing.assert_array_equal(h1, h2)

    def test_halation_adds_warm_bleed_and_is_thread_deterministic(self):
        dark = np.full((32, 32, 3), 0.1, dtype=np.float32)
        dark_copy = dark.copy()
        post.apply_halation(dark_copy, 0.5, threshold=0.85, radius=0.1)
        np.testing.assert_array_equal(dark_copy, dark)

        spot = np.zeros((48, 64, 3), dtype=np.float32)
        spot[22:26, 30:34, :] = 6.0
        post.apply_halation(spot, 0.4, threshold=0.8, radius=0.12, tint=(1.0, 0.3, 0.12))
        # ハイライト近傍の暗部に赤>緑>青の暖色ハレーションが滲むこと
        halo_px = spot[18, 32]
        self.assertGreater(float(halo_px[0]), 0.01)
        self.assertGreater(float(halo_px[0]), float(halo_px[1]))
        self.assertGreater(float(halo_px[1]), float(halo_px[2]))

        # マルチスレッド・任意順レンダリングでビット完全一致
        scene = self._scene_with_post(
            [
                {"op": "bloom", "radius": 0.2, "strength": 0.2, "halation": 0.3, "halationRadius": 0.06},
                {"op": "tone", "curve": "neutral"},
            ]
        )
        scene.prepare_parallel()

        def digest(f):
            return hashlib.sha256(scene.frame(f)).hexdigest()

        frames = [0, 1, 2, 3]
        expected = [digest(f) for f in frames]
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(digest, reversed(frames))), expected[::-1])

    def test_new_mv_look_presets_load_and_pass_studio_edit_rules(self):
        repo = Path(__file__).resolve().parents[1]
        for look_name in ("idol_sparkle", "cinematic_halation"):
            self.assertTrue(builtin_look(look_name))
            preset_path = repo / "looks" / f"{look_name}.json"
            self.assertTrue(preset_path.is_file(), f"missing {preset_path}")
            preset = read_json(preset_path)

            # studio.py _build_look_patch / studio_edit.py との互換性検証
            self.assertTrue(set(preset.get("autoRim", {})) <= SAFE_AUTORIM_KEYS)
            for entry in preset.get("post", []):
                self.assertIn(entry["op"], SAFE_POST_OPS)
                self.assertFalse(set(entry) & FORBIDDEN_POST_KEYS)

            # look_presets.apply_look + open_project + レンダリングが通ること
            doc = fixture()
            doc["look"] = look_name
            with tempfile.TemporaryDirectory() as tmp:
                scene_path = Path(tmp) / f"{look_name}.json"
                scene_path.write_text(json.dumps(doc))
                sc = open_project(scene_path)
                img_a = sc.frame(0)
                img_b = sc.frame(0)
                np.testing.assert_array_equal(img_a, img_b)

            # History.candidate で post + autoRim + light パッチ適用できること
            base_doc = fixture()
            ops = [
                {"op": "replace", "path": "/post", "value": preset["post"]}
                if "post" in base_doc
                else {"op": "add", "path": "/post", "value": preset["post"]},
                {"op": "add", "path": "/autoRim", "value": preset["autoRim"]},
            ]
            for k, v in preset["light"].items():
                ops.append(
                    {
                        "op": "replace" if k in base_doc["light"] else "add",
                        "path": address(["light", k]),
                        "value": v,
                    }
                )
            _apply_and_validate(base_doc, ops)


class TestAovCommandHelpers(unittest.TestCase):
    def test_build_aov_export_command_parses_with_aov_export_cli(self):
        cmd = studio_face.build_aov_export_command(
            "/tmp/mv/scene.json",
            "/tmp/mv/aov_out",
            frames=(0, 24),
            profile="shorts",
            channels=["rgb", "depth", "motionVector"],
            fmt="both",
            direction="forward",
            bakes="/tmp/mv/bakes",
        )
        self.assertEqual(cmd[2:4], ["aov", "export"])
        self.assertIn("--frames", cmd)
        self.assertIn("0:24", cmd)
        self.assertIn("--profile", cmd)
        self.assertIn("shorts", cmd)
        self.assertIn("--channels", cmd)
        self.assertIn("rgb,depth,motionVector", cmd)
        self.assertIn("--bakes", cmd)

        # aov_export.configure_parser でそのままパースできること
        parser = argparse.ArgumentParser()
        aov_export.configure_parser(parser)
        parsed = parser.parse_args(cmd[3:])
        self.assertEqual(parsed.aov_command, "export")
        self.assertEqual(parsed.frames, "0:24")
        self.assertEqual(parsed.profile, "shorts")
        self.assertEqual(parsed.format, "both")
        self.assertEqual(parsed.direction, "forward")

    def test_build_aov_export_command_validation_and_bridge_helper(self):
        with self.assertRaises(SceneError):
            studio_face.build_aov_export_command("/tmp/a.json", "/tmp/out", fmt="exr")
        with self.assertRaises(SceneError):
            studio_face.build_aov_export_command("/tmp/a.json", "/tmp/out", channels=["unknownPass"])
        with self.assertRaises(SceneError):
            studio_face.build_aov_export_command("/tmp/a.json", "/tmp/out", frames=(10, 5))

        bridge_cmd = studio_face.build_aov_bridge_command(
            "/tmp/mv/aov_out/aov_manifest.json",
            "/tmp/mv/fusion_out",
            flow_range=32.0,
            depth_max=10.0,
        )
        parser = argparse.ArgumentParser()
        aov_export.configure_parser(parser)
        parsed = parser.parse_args(bridge_cmd[3:])
        self.assertEqual(parsed.aov_command, "bridge")
        self.assertEqual(parsed.flow_range, 32.0)
        self.assertEqual(parsed.depth_max, 10.0)


if __name__ == "__main__":
    unittest.main()
