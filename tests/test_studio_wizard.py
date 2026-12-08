"""Phase 8 studio_wizard の回帰テスト（Zero-to-MV 生成・TakeTray 永続化・非破壊ウィザード提案）。"""

import json
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from post import PostStack
from scene_io import SceneError, scene_validator
from studio_edit import History
from studio_palette import apply_rfc6902_patch
from studio_qa import TakeTray, build_partial_merge_patch, compute_doc_hash
from studio_wizard import build_wizard_proposal, run_zero_to_mv
from volume import validate_volume


def _write_test_wav(path: Path, *, duration_sec: float = 6.0, sample_rate: int = 16000) -> None:
    """120 BPM の拍エンベロープを持つ決定論的テスト WAV を生成する。"""
    n_samples = int(round(duration_sec * sample_rate))
    frames = bytearray()
    for i in range(n_samples):
        t = i / sample_rate
        # 120 BPM (0.5s 周期) の拍パルス + ボーカル帯域サイン波
        beat_phase = (t * 2.0) % 1.0
        env = math.exp(-5.0 * beat_phase) * (0.45 if t < 2.0 else 0.90)
        sample = env * (0.6 * math.sin(2.0 * math.pi * 220.0 * t) + 0.4 * math.sin(2.0 * math.pi * 440.0 * t))
        val = max(-32767, min(32767, int(round(sample * 32767.0))))
        frames.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))


def _write_stub_vrm(path: Path) -> None:
    path.write_bytes(b"glTF\x02\x00\x00\x00")


def _sample_existing_scene() -> dict:
    return {
        "version": 1,
        "fps": 30,
        "frames": 240,
        "resolution": [1280, 720],
        "nodes": {
            "sophia": {
                "model": "sophia.vrm",
                "expressions": {"happy": 0.1},
            },
            "floor": {
                "shape": "plane",
                "scale": [10, 1, 10],
            },
        },
        "cameras": {
            "wide": {"eye": [0.0, 1.4, 3.5], "target": [0.0, 1.05, 0.0], "fov": 44},
            "hero_locked": {"eye": [0.25, 1.5, 1.5], "target": [0.0, 1.35, 0.0], "fov": 32},
            "side": {"eye": [-1.8, 1.35, 2.5], "target": [0.0, 1.1, 0.0], "fov": 40},
        },
        "shots": [
            {"start": 0, "camera": "wide", "intent": "full_body"},
            {"start": 60, "camera": "hero_locked", "intent": "face"},
            {"start": 150, "camera": "side", "intent": "bust"},
        ],
        "post": [
            {"op": "tone", "ev": 0.0, "curve": "neutral"},
            {"op": "bloom", "radius": 0.35, "strength": 0.18},
            {"op": "dither"},
        ],
        "timeline": {
            "tempo": {"bpm": 120.0, "beatsPerBar": 4},
            "tracks": [],
        },
    }


class ZeroToMvWizardTests(unittest.TestCase):
    def test_run_zero_to_mv_end_to_end_and_take_tray_rebase(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav_path = root / "song.wav"
            vrm_path = root / "sophia.vrm"
            srt_path = root / "lyrics.srt"
            out_dir = root / "project"

            _write_test_wav(wav_path, duration_sec=6.0)
            _write_stub_vrm(vrm_path)
            srt_path.write_text(
                "1\n00:00:00,500 --> 00:00:02,000\nきらめくすてーじへ\n\n"
                "2\n00:00:02,500 --> 00:00:05,000\nきみとうたうよ\n",
                encoding="utf-8",
            )

            res = run_zero_to_mv(
                wav_path,
                vrm_path,
                out_dir,
                lyrics_path=srt_path,
                style="idol",
                look="idol_sparkle",
                fps=30,
                max_seconds=6.0,
                take_count=3,
                seed=7,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["frames"], 180)
            self.assertEqual(res["fps"], 30)
            self.assertGreater(res["bpm"], 0)
            self.assertEqual(res["takeCount"], 3)
            self.assertTrue(res["sections"])

            scene_path = Path(res["scenePath"])
            takes_path = Path(res["takesPath"])
            self.assertTrue(scene_path.is_file())
            self.assertTrue(takes_path.is_file())
            # 原子的書き出しの .tmp が残留していないこと
            self.assertEqual(list(out_dir.glob("*.tmp")), [])

            stage_doc = json.loads(scene_path.read_text(encoding="utf-8"))
            errors = list(scene_validator().iter_errors(stage_doc))
            self.assertEqual(errors, [], f"Schema errors: {errors}")
            if "volume" in stage_doc:
                validate_volume(stage_doc["volume"])
            # PostStack の順序制約 (dither が末尾) を満たすこと
            PostStack(stage_doc["post"], None)
            self.assertEqual(stage_doc["post"][-1]["op"], "dither")

            # Phase 5 顔自動が反映されていること
            exprs = stage_doc["nodes"]["actor"].get("expressions") or {}
            self.assertTrue(any(k in exprs for k in ("blink", "aa", "lookLeft", "lookRight")))
            # Phase 6 FX が反映されていること
            self.assertIn("stageEffects", stage_doc)

            # Phase 7 TakeTray の全テイクが stage.json の最新 baseHash に同期され、
            # 2位以降のテイクも rebase 不要でそのまま試着適用できること
            current_hash = compute_doc_hash(stage_doc)
            tray = TakeTray(takes_path)
            saved_takes = tray.list_takes()
            self.assertEqual(len(saved_takes), 3)
            for t in saved_takes:
                self.assertEqual(t["baseHash"], current_hash)

            runner_up = next(t for t in saved_takes if t["id"] != res["selectedTakeId"])
            merged = build_partial_merge_patch(runner_up, current_hash)
            self.assertTrue(merged["ok"])
            self.assertFalse(merged.get("needsRebase", False))
            if merged["patch"]:
                switched_doc = apply_rfc6902_patch(stage_doc, merged["patch"])
                self.assertEqual(list(scene_validator().iter_errors(switched_doc)), [])

    def test_run_zero_to_mv_styles_and_validation_errors(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav_path = root / "short.wav"
            vrm_path = root / "actor.vrm"
            _write_test_wav(wav_path, duration_sec=3.0)
            _write_stub_vrm(vrm_path)

            for style, expected_fx in [
                ("ballad", "soft_stage_fog"),
                ("cyber", "neon_pulse"),
                ("electro", "strobe_drop"),
            ]:
                with self.subTest(style=style):
                    res = run_zero_to_mv(
                        wav_path,
                        vrm_path,
                        root / f"out_{style}",
                        style=style,
                        look=None,
                        fps=30,
                        max_seconds=2.5,
                        take_count=2,
                        seed=3,
                    )
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["frames"], 75)
                    self.assertEqual(res["stages"]["stageFx"]["presetId"], expected_fx)
                    doc = json.loads(Path(res["scenePath"]).read_text(encoding="utf-8"))
                    self.assertEqual(list(scene_validator().iter_errors(doc)), [])

            with self.assertRaises(SceneError):
                run_zero_to_mv(root / "missing.wav", vrm_path, root / "bad1")
            with self.assertRaises(SceneError):
                run_zero_to_mv(wav_path, root / "missing.vrm", root / "bad2")
            with self.assertRaises(SceneError):
                run_zero_to_mv(wav_path, vrm_path, root / "bad3", look="../evil.json")

    def test_build_wizard_proposal_preserves_locked_shots_and_determinism(self):
        doc = _sample_existing_scene()
        with tempfile.TemporaryDirectory() as td:
            scene_path = Path(td) / "stage.json"
            scene_path.write_text(json.dumps(doc), encoding="utf-8")

            p1 = build_wizard_proposal(
                scene_path,
                doc,
                locked_shots=(1,),
                style="idol",
                look="cinematic_halation",
                seed=11,
                enable_face=True,
                enable_fx=True,
            )
            p2 = build_wizard_proposal(
                scene_path,
                doc,
                locked_shots=(1,),
                style="idol",
                look="cinematic_halation",
                seed=11,
                enable_face=True,
                enable_fx=True,
            )
            self.assertTrue(p1["ok"])
            self.assertEqual(p1["lockedShots"], [1])
            self.assertEqual(p1["look"], "cinematic_halation")
            # 完全決定論
            self.assertEqual(
                json.dumps(p1["patch"], sort_keys=True),
                json.dumps(p2["patch"], sort_keys=True),
            )

            # パッチ適用 + scene_validator() + studio_edit.History 往復
            source_bytes = json.dumps(doc, ensure_ascii=False, indent=2).encode("utf-8")
            history = History(source_bytes)
            patched = apply_rfc6902_patch(history.current, p1["patch"])
            self.assertEqual(list(scene_validator().iter_errors(patched)), [])
            history.accept(patched)
            self.assertEqual(json.loads(history.bytes()), patched)

            # ロックしたショット 1 (start=60, camera="hero_locked") が保持されていること
            self.assertTrue(
                any(
                    s["start"] == 60 and s["camera"] == "hero_locked"
                    for s in patched["shots"]
                ),
                f"Locked shot was not preserved: {patched['shots']}",
            )
            self.assertEqual(
                patched["cameras"]["hero_locked"],
                doc["cameras"]["hero_locked"],
            )

    def test_build_wizard_proposal_selective_toggles(self):
        doc = _sample_existing_scene()
        with tempfile.TemporaryDirectory() as td:
            scene_path = Path(td) / "stage.json"
            scene_path.write_text(json.dumps(doc), encoding="utf-8")

            res = build_wizard_proposal(
                scene_path,
                doc,
                locked_shots=(0,),
                style="ballad",
                look=None,
                seed=2,
                enable_face=False,
                enable_fx=False,
            )
            self.assertTrue(res["ok"])
            self.assertFalse(res["stages"]["autoFace"]["applied"])
            self.assertFalse(res["stages"]["stageFx"]["applied"])
            self.assertFalse(res["stages"]["look"]["applied"])
            self.assertTrue(res["stages"]["direction"]["applied"])
            patched = apply_rfc6902_patch(doc, res["patch"])
            self.assertEqual(list(scene_validator().iter_errors(patched)), [])
            self.assertEqual(patched["shots"][0]["camera"], "wide")


if __name__ == "__main__":
    unittest.main()
