"""ライブ決定論リプレイログ(replay_log.py)の記録・検証・4Kアーカイブ/縦Shorts再コンパイルの単体テスト。"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from performance import EMOTIONS, EMOTION_WEIGHTS
from replay_log import (
    TIME_DEPENDENT_NODE_KEYS,
    TIME_DEPENDENT_SCENE_KEYS,
    ReplayLogWriter,
    compile_replay,
    load_and_validate_log,
)


def _write_sample_log(log_path: Path):
    writer = ReplayLogWriter(log_path)
    writer.write_header(
        session_id="live-2026-12-06",
        node="sophia",
        fps=30,
        sample_rate=48000,
        seed=42,
        base_scene="stage.json",
    )
    writer.append_event(
        {
            "eventId": "mc-001",
            "type": "mc_utterance",
            "startFrame": 0,
            "durationFrames": 90,
            "turnId": "turn-01",
            "seed": 101,
            "pickedComment": {"author": "listener_a", "body": "最高！\u2028次の曲も\u2029楽しみ！\u0085"},
            "lines": [
                {"text": "みんなありがとう！", "emotion": "excited", "move": "wave", "crowd": "cheer", "shows_comment": True},
                {"text": "次は新曲いくよ！", "emotion": "happy", "move": "point_audience", "crowd": "clap", "shows_comment": False},
                {"text": "一緒に盛り上がろう！", "emotion": "grateful", "move": "hands_up", "crowd": "cheer", "shows_comment": False},
            ],
            "tts": [
                {"wav": "tts/turn01_0.wav", "samples": 48000, "sha256": "a" * 64},
                {"wav": "tts/turn01_1.wav", "samples": 48000},
                {"wav": "tts/turn01_2.wav", "samples": 48000},
            ],
        }
    )
    # 意図的に逆順・同一フレーム後勝ちを含む camera_cue を記録して正規化を検証
    writer.append_event(
        {"eventId": "cam-002", "type": "camera_cue", "startFrame": 60, "camera": "side"}
    )
    writer.append_event(
        {"eventId": "cam-001", "type": "camera_cue", "startFrame": 45, "camera": "wide"}
    )
    writer.append_event(
        {"eventId": "cam-001b", "type": "camera_cue", "startFrame": 45, "camera": "closeup"}
    )
    writer.append_event(
        {
            "eventId": "crowd-001",
            "type": "crowd_reaction",
            "startFrame": 60,
            "durationFrames": 30,
            "cue": "cheer",
            "intensity": 0.9,
            "comment": {"author": "listener_b", "body": "888888"},
        }
    )
    writer.append_event(
        {
            "eventId": "song-001",
            "type": "song_segment",
            "startFrame": 90,
            "durationFrames": 180,
            "songId": "panic_data_leak",
            "title": "Panic Data Leak",
            "audio": "audio/panic_data_leak.wav",
            "audioSha256": "b" * 64,
        }
    )


def _write_sample_scene(scene_path: Path):
    scene_path.write_text(
        json.dumps(
            {
                "version": 1,
                "fps": 30,
                "frames": 270,
                "samples": 2,
                "shading": "pixel",
                "resolution": [960, 540],
                "light": {"direction": [0, 1, 1], "color": [1, 1, 1], "ambient": 0.6, "diffuse": 0.7, "shadowMap": 512},
                "cameras": {
                    "wide": {"eye": [0, 1.3, 3.2], "target": [0, 1.1, 0], "fov": 38},
                    "closeup": {"eye": [0, 1.45, 1.5], "target": [0, 1.38, 0], "fov": 32},
                    "side": {"eye": [1.8, 1.3, 2.2], "target": [0, 1.1, 0], "fov": 36},
                },
                "shots": [{"camera": "wide", "start": 0}],
                "nodes": {
                    "sophia": {
                        "model": "sophia.vrm",
                        "expressions": {
                            "aa": {
                                "interpolation": "LINEAR",
                                "keys": [
                                    {"frame": 0, "value": 0.0},
                                    {"frame": 90, "value": 0.2},
                                    {"frame": 120, "value": 0.8},
                                    {"frame": 269, "value": 0.0},
                                ],
                            },
                        },
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )


class TestReplayLog(unittest.TestCase):
    def test_emotion_schema_enum_matches_weights_table(self):
        schema = json.loads((REPO / "replay_log.schema.json").read_text(encoding="utf-8"))
        mc_branch = next(b for b in schema["oneOf"] if b["properties"]["type"]["const"] == "mc_utterance")
        enum_vals = tuple(mc_branch["properties"]["lines"]["items"]["properties"]["emotion"]["enum"])
        self.assertEqual(set(enum_vals), set(EMOTIONS))
        self.assertEqual(set(enum_vals), set(EMOTION_WEIGHTS.keys()))

    def test_time_dependent_keys_exist_in_scene_schema(self):
        scene_schema = json.loads((REPO / "scene.schema.json").read_text(encoding="utf-8"))
        scene_props = set(scene_schema["properties"].keys())
        node_props = set(scene_schema["$defs"]["node"]["properties"].keys())
        self.assertTrue(set(TIME_DEPENDENT_SCENE_KEYS).issubset(scene_props))
        self.assertTrue(set(TIME_DEPENDENT_NODE_KEYS).issubset(node_props))

    def test_write_validate_and_compile_4k_and_shorts_deterministically(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            log_path = td_path / "live.jsonl"
            scene_path = td_path / "stage.json"
            _write_sample_log(log_path)
            _write_sample_scene(scene_path)

            # U+2028 / U+2029 / U+0085 を含むコメントが1行破損せずにラウンドトリップ復元される
            parsed = load_and_validate_log(log_path)
            self.assertEqual(parsed["totalFrames"], 270)
            self.assertIn("\u2028", parsed["events"][0]["pickedComment"]["body"])
            self.assertIn("\u2029", parsed["events"][0]["pickedComment"]["body"])
            self.assertIn("\u0085", parsed["events"][0]["pickedComment"]["body"])

            # 既存ログへ write_header で上書き追記しようとすると拒否される
            with self.assertRaises(ValueError):
                ReplayLogWriter(log_path).write_header(session_id="overwrite")

            # 同一ログから 4K 横アーカイブを2回生成し、100%バイト一致を確認
            out_a = td_path / "archive_a"
            out_b = td_path / "archive_b"
            res_a = compile_replay(
                log_path, scene_path=scene_path, out_dir=out_a,
                tier="archive_4k", profile="mv_16x9", camera_preset="dynamic",
            )
            compile_replay(
                log_path, scene_path=scene_path, out_dir=out_b,
                tier="archive_4k", profile="mv_16x9", camera_preset="dynamic",
            )
            self.assertEqual((out_a / "stage.json").read_bytes(), (out_b / "stage.json").read_bytes())
            self.assertEqual((out_a / "cue_sheet.json").read_bytes(), (out_b / "cue_sheet.json").read_bytes())

            stage_4k = json.loads((out_a / "stage.json").read_text(encoding="utf-8"))
            self.assertEqual(stage_4k["resolution"], [3840, 2160])
            self.assertEqual(stage_4k["samples"], 4)
            self.assertEqual(stage_4k["shading"], "sample")
            self.assertEqual(stage_4k["frames"], 270)
            self.assertEqual(stage_4k["light"]["shadowMap"], 2048)
            self.assertEqual(res_a["audioCues"], 4)

            # 途中切り抜き(--start-frame=30, --end-frame=120)でソースオフセット・カメラソート・表情シフトを検証
            out_slice = td_path / "slice_30_120"
            compile_replay(
                log_path, scene_path=scene_path, out_dir=out_slice,
                tier="hq_1080p", profile="shorts_9x16", camera_preset="preserve",
                start_frame=30, end_frame=120,
            )
            sl_stage = json.loads((out_slice / "stage.json").read_text(encoding="utf-8"))
            sl_cue = json.loads((out_slice / "cue_sheet.json").read_text(encoding="utf-8"))
            # 逆順 cue(60, 45->wide, 45->closeup) が昇順＆後勝ちで [0:wide, 15:closeup, 30:side] になる
            self.assertEqual(
                sl_stage["shots"],
                [
                    {"camera": "wide", "start": 0},
                    {"camera": "closeup", "start": 15},
                    {"camera": "side", "start": 30},
                ],
            )
            # 1文目(0..30)は除外、2文目(30..60)がローカル 0..30、3文目(60..90)が 30..60、楽曲(90..270)は 60..90(offset=0)
            self.assertEqual(len(sl_cue["audioCues"]), 3)
            self.assertEqual(sl_cue["audioCues"][0]["startFrame"], 0)
            self.assertEqual(sl_cue["audioCues"][0]["sourceOffsetSamples"], 0)
            self.assertEqual(sl_cue["audioCues"][2]["kind"], "song")
            self.assertEqual(sl_cue["audioCues"][2]["audioSha256"], "b" * 64)
            self.assertEqual(len(sl_cue["crowdCues"]), 1)
            self.assertEqual(sl_cue["crowdCues"][0]["cue"], "cheer")
            self.assertEqual(sl_cue["audioCues"][0]["move"], "point_audience")
            # ベース口パク(aa)も slice_start=30 分シフトされて、元の f120(0.8) 付近が末尾 f89 へ来る
            aa_keys = sl_stage["nodes"]["sophia"]["expressions"]["aa"]["keys"]
            self.assertGreater(aa_keys[-1]["value"], 0.7)

            # さらに区間途中(15..45)の切り抜きで sourceOffsetSamples > 0 を検証
            out_mid = td_path / "slice_15_45"
            compile_replay(
                log_path, scene_path=scene_path, out_dir=out_mid,
                tier="preview_540p", profile="shorts_9x16", camera_preset="dynamic",
                start_frame=15, end_frame=45,
            )
            mid_cue = json.loads((out_mid / "cue_sheet.json").read_text(encoding="utf-8"))
            self.assertEqual(mid_cue["audioCues"][0]["sourceOffsetSamples"], 15 * 1600)
            self.assertEqual(mid_cue["audioCues"][0]["samples"], 15 * 1600)

            # 既存出力先への上書きは拒否される
            with self.assertRaises(ValueError):
                compile_replay(log_path, scene_path=scene_path, out_dir=out_slice)

    def test_validation_rejects_bad_writer_and_handcrafted_jsonl_and_unknown_camera(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1) ライター側の境界拒否（サンプル境界・shows_comment・重複ID・区間重複）
            bad1 = td_path / "bad_writer.jsonl"
            w = ReplayLogWriter(bad1)
            w.write_header(session_id="s1")
            with self.assertRaises(ValueError):
                w.append_event(
                    {
                        "eventId": "mc-bad",
                        "type": "mc_utterance",
                        "startFrame": 0,
                        "durationFrames": 30,
                        "turnId": "t1",
                        "seed": 1,
                        "pickedComment": None,
                        "lines": [{"text": "hello", "emotion": "happy", "move": "wave", "crowd": "none", "shows_comment": False}],
                        "tts": [{"wav": "a.wav", "samples": 47999}],
                    }
                )
            with self.assertRaises(ValueError):
                w.append_event(
                    {
                        "eventId": "mc-bad2",
                        "type": "mc_utterance",
                        "startFrame": 0,
                        "durationFrames": 30,
                        "turnId": "t1",
                        "seed": 1,
                        "pickedComment": None,
                        "lines": [{"text": "hello", "emotion": "happy", "move": "wave", "crowd": "none", "shows_comment": True}],
                        "tts": [{"wav": "a.wav", "samples": 48000}],
                    }
                )
            w.append_event(
                {
                    "eventId": "song-1",
                    "type": "song_segment",
                    "startFrame": 0,
                    "durationFrames": 60,
                    "songId": "s1",
                    "audio": "s1.wav",
                }
            )
            # 重複 eventId 拒否
            with self.assertRaises(ValueError):
                w.append_event(
                    {
                        "eventId": "song-1",
                        "type": "song_segment",
                        "startFrame": 60,
                        "durationFrames": 60,
                        "songId": "s2",
                        "audio": "s2.wav",
                    }
                )
            # 主タイムライン重複拒否
            with self.assertRaises(ValueError):
                w.append_event(
                    {
                        "eventId": "song-2",
                        "type": "song_segment",
                        "startFrame": 30,
                        "durationFrames": 60,
                        "songId": "s2",
                        "audio": "s2.wav",
                    }
                )

            # 2) 手書き不正 JSONL（重複 eventId）を load_and_validate_log が拒否し具体的なエラーを出す
            dup_log = td_path / "dup.jsonl"
            hdr = {"version": 1, "eventId": "h1", "type": "session_header", "sessionId": "s", "fps": 30, "sampleRate": 48000, "samplesPerFrame": 1600, "seed": 1, "node": "sophia"}
            ev = {"version": 1, "eventId": "e1", "type": "camera_cue", "startFrame": 0, "camera": "wide"}
            dup_log.write_text(
                "\n".join([json.dumps(hdr), json.dumps(ev), json.dumps(ev)]) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_and_validate_log(dup_log)

            # 3) 未知カメラの camera_cue は preserve コンパイル時に拒否される
            unk_log = td_path / "unk_cam.jsonl"
            ev_bad = {"version": 1, "eventId": "e1", "type": "camera_cue", "startFrame": 0, "camera": "nonexistent_cam"}
            ev_song = {"version": 1, "eventId": "s1", "type": "song_segment", "startFrame": 0, "durationFrames": 30, "songId": "x", "audio": "x.wav"}
            unk_log.write_text(
                "\n".join([json.dumps(hdr), json.dumps(ev_bad), json.dumps(ev_song)]) + "\n",
                encoding="utf-8",
            )
            scene_path = td_path / "stage.json"
            _write_sample_scene(scene_path)
            with self.assertRaises(ValueError):
                compile_replay(unk_log, scene_path=scene_path, out_dir=td_path / "out_unk", camera_preset="preserve")

            # 4) 途中切り抜き(slice_start > 0)で未シフトの時間依存要素(choreo)を含むベースシーンは拒否される
            log_ok = td_path / "ok.jsonl"
            _write_sample_log(log_ok)
            choreo_scene = td_path / "stage_choreo.json"
            doc = json.loads(scene_path.read_text(encoding="utf-8"))
            doc["nodes"]["sophia"]["choreo"] = "dance.json"
            choreo_scene.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ValueError):
                compile_replay(log_ok, scene_path=choreo_scene, out_dir=td_path / "out_bad_slice", event_id="song-001")

    def test_cli_replay_validate_and_compile(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            log_path = td_path / "live.jsonl"
            scene_path = td_path / "stage.json"
            _write_sample_log(log_path)
            _write_sample_scene(scene_path)

            p_val = subprocess.run(
                [sys.executable, str(REPO / "cli.py"), "replay", "validate", str(log_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_val.returncode, 0, p_val.stderr)
            self.assertTrue(json.loads(p_val.stdout)["ok"])

            p_cmp = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "replay", "compile", str(log_path),
                    "--scene", str(scene_path), "--tier", "preview_540p",
                    "--profile", "shorts_9x16", "--event-id", "song-001",
                    "--out-dir", str(td_path / "compiled"),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_cmp.returncode, 0, p_cmp.stderr)
            payload = json.loads(p_cmp.stdout)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["resolution"], [540, 960])
            self.assertEqual(payload["frames"], 180)


if __name__ == "__main__":
    unittest.main()
