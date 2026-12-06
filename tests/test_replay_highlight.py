"""オフラインライブハイライト抽出 (replay_highlight.py) の単体・CLI E2E テスト。"""

import json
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
from replay_highlight import extract_replay_highlights, validate_highlight_report  # noqa: E402
from replay_log import ReplayLogWriter, load_and_validate_log  # noqa: E402
from song_structure import RATE, build_song_structure_from_audio  # noqa: E402


def _write_multi_peak_log(log_path: Path):
    """合計 40 秒 (1200f @ 30fps) に静かな導入・大盛り上がり MC・静かな間・楽曲パートを持つログを生成。"""
    w = ReplayLogWriter(log_path)
    w.write_header(
        session_id="live-highlight-test",
        node="sophia",
        fps=30,
        sample_rate=48000,
        seed=7,
        base_scene="stage.json",
    )
    # 0..180 (0-6s): 静かな挨拶 MC
    w.append_event(
        {
            "eventId": "mc-quiet",
            "type": "mc_utterance",
            "startFrame": 0,
            "durationFrames": 180,
            "turnId": "t0",
            "seed": 1,
            "pickedComment": None,
            "lines": [
                {"text": "こんばんは、はじめるよ", "emotion": "neutral", "move": "idle_talk", "crowd": "none", "shows_comment": False},
            ],
            "tts": [{"wav": "tts/q0.wav", "samples": 180 * 1600}],
        }
    )
    # 210..390 (7-13s): 最高盛り上がり MC (コメント拾い上げ + excited + 連続 cheer/laugh + カメラ切替)
    w.append_event(
        {
            "eventId": "mc-peak",
            "type": "mc_utterance",
            "startFrame": 210,
            "durationFrames": 180,
            "turnId": "t1",
            "seed": 2,
            "pickedComment": {"author": "fan_01", "body": "最高すぎる！！神曲ありがとう！"},
            "lines": [
                {"text": "うわあコメントありがとう！！", "emotion": "excited", "move": "hands_up", "crowd": "cheer", "shows_comment": True},
                {"text": "みんなと一緒で最高に楽しいよ！", "emotion": "surprised", "move": "wave", "crowd": "laugh", "shows_comment": False},
            ],
            "tts": [
                {"wav": "tts/p0.wav", "samples": 90 * 1600},
                {"wav": "tts/p1.wav", "samples": 90 * 1600},
            ],
        }
    )
    w.append_event(
        {
            "eventId": "crowd-burst-1",
            "type": "crowd_reaction",
            "startFrame": 225,
            "durationFrames": 90,
            "cue": "cheer",
            "intensity": 1.0,
            "comment": {"author": "fan_02", "body": "88888888"},
        }
    )
    w.append_event(
        {
            "eventId": "crowd-burst-2",
            "type": "crowd_reaction",
            "startFrame": 300,
            "durationFrames": 60,
            "cue": "laugh",
            "intensity": 0.9,
            "comment": {"author": "fan_03", "body": "www"},
        }
    )
    w.append_event({"eventId": "cam-p1", "type": "camera_cue", "startFrame": 240, "camera": "closeup"})
    w.append_event({"eventId": "cam-p2", "type": "camera_cue", "startFrame": 300, "camera": "side"})

    # 600..1200 (20-40s): 楽曲パート (20秒) — 後半 30-40s にサビ＋観客歓声
    w.append_event(
        {
            "eventId": "song-main",
            "type": "song_segment",
            "startFrame": 600,
            "durationFrames": 600,
            "songId": "neon_echo",
            "title": "Neon Echo",
            "audio": "audio/neon_echo.wav",
            "audioSha256": "a" * 64,
        }
    )
    w.append_event(
        {
            "eventId": "crowd-song",
            "type": "crowd_reaction",
            "startFrame": 930,
            "durationFrames": 120,
            "cue": "cheer",
            "intensity": 0.95,
            "comment": {"author": "fan_04", "body": "サビきたー！"},
        }
    )


def _synth_song_for_highlight(duration_sec=20.0):
    n = int(round(duration_sec * RATE))
    t = np.arange(n, dtype=np.float64) / RATE
    period = 60.0 / 120.0
    phase = np.mod(t, period)
    kick = np.exp(-phase / 0.045) * np.sin(2.0 * np.pi * 65.0 * phase)
    lead = np.sin(2.0 * np.pi * 660.0 * t)
    # 後半 10-20s を高エネルギーサビにする
    env = np.where(t < 10.0, 0.2, 1.0)
    sig = env * (0.7 * kick + 0.4 * lead)
    return (0.85 * sig / max(1e-6, float(np.max(np.abs(sig))))).astype(np.float64)


def _write_minimal_scene(path: Path):
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "fps": 30,
                "frames": 1200,
                "samples": 1,
                "resolution": [960, 540],
                "light": {"direction": [0, 1, 1], "color": [1, 1, 1], "ambient": 0.6, "diffuse": 0.7},
                "cameras": {
                    "wide": {"eye": [0, 1.3, 3.2], "target": [0, 1.1, 0], "fov": 38},
                    "closeup": {"eye": [0, 1.45, 1.5], "target": [0, 1.38, 0], "fov": 32},
                    "side": {"eye": [1.8, 1.3, 2.2], "target": [0, 1.1, 0], "fov": 36},
                },
                "shots": [{"camera": "wide", "start": 0}],
                "nodes": {
                    "sophia": {"shape": "sphere", "translation": [0, 1.0, 0], "scale": [0.4, 0.8, 0.4]},
                },
            }
        ),
        encoding="utf-8",
    )


class TestReplayHighlight(unittest.TestCase):
    def test_supported_feature_determinism_non_overlap_and_song_ir_boost(self):
        self.assertIn("replay_highlights", cli.SUPPORTED_FEATURES)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log_path = root / "live.jsonl"
            _write_multi_peak_log(log_path)
            parsed = load_and_validate_log(log_path)

            song_ir = build_song_structure_from_audio(
                _synth_song_for_highlight(20.0),
                source_name="neon_echo.wav",
                source_sha256="b" * 64,
                fps=24.0,  # あえてログ 30fps と異なる fps でリサンプリング整合性を検証
                bpm_override=120.0,
                offset_override=0.0,
            )

            rep1 = extract_replay_highlights(
                parsed,
                top_k=2,
                window_sec=6.0,
                min_gap_sec=3.0,
                song_ir=song_ir,
                song_ir_sha256="c" * 64,
            )
            rep2 = extract_replay_highlights(
                parsed,
                top_k=2,
                window_sec=6.0,
                min_gap_sec=3.0,
                song_ir=song_ir,
                song_ir_sha256="c" * 64,
            )
            validate_highlight_report(rep1)
            self.assertEqual(rep1, rep2)
            self.assertEqual(len(rep1["highlights"]), 2)

            # 1位・2位が MC ピーク (210..390) と 楽曲サビ (900..1200) を捕捉し、min_gap=3s (90f) 以上離れている
            h1, h2 = rep1["highlights"]
            self.assertGreaterEqual(h1["score"], h2["score"])
            gap = min(
                abs(h1["startFrame"] - h2["endFrame"]),
                abs(h2["startFrame"] - h1["endFrame"]),
            )
            self.assertTrue(
                h1["endFrame"] + 90 <= h2["startFrame"] or h2["endFrame"] + 90 <= h1["startFrame"],
                f"highlights overlap or violate min_gap: {h1['startFrame']}..{h1['endFrame']} vs {h2['startFrame']}..{h2['endFrame']} (gap={gap})",
            )
            all_ids = set(h1["includedEventIds"]) | set(h2["includedEventIds"])
            self.assertIn("mc-peak", all_ids)
            self.assertIn("song-main", all_ids)
            # 楽曲ハイライト側では music スコア > 0
            song_hl = h1 if "song-main" in h1["includedEventIds"] else h2
            self.assertGreater(song_hl["breakdown"]["music"], 0.0)

    def test_short_log_and_validation_errors(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) 空ログ（ヘッダのみ）は拒否
            empty_log = root / "empty.jsonl"
            w = ReplayLogWriter(empty_log)
            w.write_header(session_id="empty-s", fps=30, sample_rate=48000)
            with self.assertRaises(ValueError):
                extract_replay_highlights(load_and_validate_log(empty_log))

            # 2) window_sec より短いログ (2秒) でも 1 件 [0, 60) を安全に返す
            short_log = root / "short.jsonl"
            ws = ReplayLogWriter(short_log)
            ws.write_header(session_id="short-s", fps=30, sample_rate=48000)
            ws.append_event(
                {
                    "eventId": "mc-1",
                    "type": "mc_utterance",
                    "startFrame": 0,
                    "durationFrames": 60,
                    "turnId": "t0",
                    "seed": 1,
                    "pickedComment": None,
                    "lines": [{"text": "やっほー！", "emotion": "happy", "move": "wave", "crowd": "clap", "shows_comment": False}],
                    "tts": [{"wav": "a.wav", "samples": 60 * 1600}],
                }
            )
            rep_short = extract_replay_highlights(load_and_validate_log(short_log), top_k=3, window_sec=20.0)
            self.assertEqual(len(rep_short["highlights"]), 1)
            self.assertEqual(rep_short["highlights"][0]["startFrame"], 0)
            self.assertEqual(rep_short["highlights"][0]["endFrame"], 60)

            # 3) 複数 song_segment があるのに --song-event-id 無しで song_ir を渡すと拒否
            multi_song = root / "multi_song.jsonl"
            wm = ReplayLogWriter(multi_song)
            wm.write_header(session_id="multi-s", fps=30, sample_rate=48000)
            wm.append_event(
                {"eventId": "s1", "type": "song_segment", "startFrame": 0, "durationFrames": 120, "songId": "a", "audio": "a.wav"}
            )
            wm.append_event(
                {"eventId": "s2", "type": "song_segment", "startFrame": 120, "durationFrames": 120, "songId": "b", "audio": "b.wav"}
            )
            ir = build_song_structure_from_audio(
                _synth_song_for_highlight(4.0),
                source_name="a.wav",
                source_sha256="d" * 64,
                fps=30.0,
                bpm_override=120.0,
                offset_override=0.0,
            )
            with self.assertRaises(ValueError):
                extract_replay_highlights(load_and_validate_log(multi_song), song_ir=ir, song_ir_sha256="e" * 64)
            # --song-event-id 指定時は通る
            rep_ms = extract_replay_highlights(
                load_and_validate_log(multi_song), song_ir=ir, song_ir_sha256="e" * 64, song_event_id="s2", window_sec=3.0
            )
            self.assertGreaterEqual(len(rep_ms["highlights"]), 1)

    def test_cli_highlights_and_batch_compile_shorts_e2e(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log_path = root / "live.jsonl"
            scene_path = root / "stage.json"
            _write_multi_peak_log(log_path)
            _write_minimal_scene(scene_path)

            out_json = root / "highlights.json"
            compile_dir = root / "shorts_clips"
            proc = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "replay", "highlights",
                    str(log_path),
                    "--top-k", "2",
                    "--window-sec", "6",
                    "--min-gap-sec", "3",
                    "--profile", "shorts_9x16",
                    "--tier", "preview_540p",
                    "--out", str(out_json),
                    "--compile-scene", str(scene_path),
                    "--compile-dir", str(compile_dir),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            res = json.loads(proc.stdout)
            self.assertTrue(res["ok"])
            self.assertEqual(len(res["highlights"]), 2)
            self.assertEqual(len(res["compiledClips"]), 2)
            self.assertTrue(out_json.is_file())
            # 各コンパイル済みクリップが 9:16 (540x960) で stage.json & cue_sheet.json を生成している
            for clip in res["compiledClips"]:
                st = json.loads(Path(clip["stage"]).read_text(encoding="utf-8"))
                self.assertEqual(st["resolution"], [540, 960])
                self.assertTrue(Path(clip["cueSheet"]).is_file())

            # --compile-scene 単独指定（--compile-dir 欠落）は終了コード 2 で拒否
            bad = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "replay", "highlights",
                    str(log_path), "--compile-scene", str(scene_path),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(bad.returncode, 2)

    def test_schema_enum_parity_event_order_invariance_long_title_and_snap_cap(self):
        from replay_log import ARCHIVE_TIERS, CAMERA_PRESETS, PROFILES

        schema = json.loads((REPO / "replay_highlight.schema.json").read_text(encoding="utf-8"))
        ca = schema["properties"]["highlights"]["items"]["properties"]["compileArgs"]["properties"]
        self.assertEqual(set(ca["profile"]["enum"]), set(PROFILES))
        self.assertEqual(set(ca["tier"]["enum"]), set(ARCHIVE_TIERS.keys()))
        self.assertEqual(set(ca["cameraPreset"]["enum"]), set(CAMERA_PRESETS))

        # camera_cue と mc_utterance の出現順が逆でも抽出結果・activity スコアが完全一致
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mc_ev = {
                "eventId": "mc-1",
                "type": "mc_utterance",
                "startFrame": 0,
                "durationFrames": 180,
                "turnId": "t0",
                "seed": 1,
                "pickedComment": None,
                "lines": [{"text": "ありがとう！", "emotion": "happy", "move": "wave", "crowd": "none", "shows_comment": False}],
                "tts": [{"wav": "a.wav", "samples": 180 * 1600}],
            }
            cam_ev = {"eventId": "cam-1", "type": "camera_cue", "startFrame": 60, "camera": "closeup"}
            song_long = {
                "eventId": "song-long",
                "type": "song_segment",
                "startFrame": 180,
                "durationFrames": 300,
                "songId": "s_long",
                "title": "長すぎる楽曲タイトル" * 30,
                "audio": "a.wav",
            }
            p_a = root / "order_a.jsonl"
            wa = ReplayLogWriter(p_a)
            wa.write_header(session_id="ord", fps=30, sample_rate=48000)
            for ev in (mc_ev, cam_ev, song_long):
                wa.append_event(ev)

            p_b = root / "order_b.jsonl"
            wb = ReplayLogWriter(p_b)
            wb.write_header(session_id="ord", fps=30, sample_rate=48000)
            for ev in (cam_ev, mc_ev, song_long):
                wb.append_event(ev)

            ra = extract_replay_highlights(load_and_validate_log(p_a), top_k=2, window_sec=5.0, min_gap_sec=1.0)
            rb = extract_replay_highlights(load_and_validate_log(p_b), top_k=2, window_sec=5.0, min_gap_sec=1.0)
            self.assertEqual(ra["highlights"], rb["highlights"])
            # 160文字上限で失敗せず、スナップ後も window_sec (5.0s = 150f) を超えない
            for hl in ra["highlights"]:
                self.assertLessEqual(hl["durationFrames"], 150)
                for r in hl["reasons"]:
                    self.assertLessEqual(len(r), 160)


if __name__ == "__main__":
    unittest.main()
