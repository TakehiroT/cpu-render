"""Auto-Director v2 ドラフト生成・ロックショット保持マージ・非同期サブプロセスの回帰テスト。"""

from __future__ import annotations

import asyncio
import copy
import json
import shutil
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

from scene import Scene  # noqa: E402
from scene_io import scene_validator  # noqa: E402
from song_structure import RATE, validate_song_structure  # noqa: E402
from studio_director import (  # noqa: E402
    build_director_draft,
    build_synthetic_song_ir,
    merge_with_locked_shots,
    run_director_draft_job,
)


def _make_silent_fixture_scene(
    *,
    frames: int = 360,
    fps: int = 30,
    with_timeline: bool = True,
) -> dict:
    doc = {
        "version": 1,
        "frames": frames,
        "fps": fps,
        "resolution": [96, 64],
        "light": {
            "direction": [0.3, -1.0, -0.4],
            "diffuse": 0.65,
            "ambient": 0.3,
        },
        "nodes": {
            "hero": {
                "shape": "sphere",
                "translation": [0.0, 1.0, 0.0],
            }
        },
        "cameras": {
            "cam_lock_0": {
                "eye": [0.25, 1.55, 3.1],
                "target": [0.0, 1.0, 0.0],
                "fov": 37.5,
                "near": 0.05,
                "far": 80.0,
            },
            "ad_shot_001": {
                "eye": [1.0, 1.2, 2.5],
                "target": [0.0, 1.0, 0.0],
                "fov": 42.0,
            },
            "cam_lock_2": {
                "eye": [-1.8, 1.35, 2.2],
                "target": [0.1, 1.05, 0.0],
                "fov": 33.0,
                "near": 0.05,
                "far": 80.0,
            },
        },
        "shots": [
            {"start": 0, "camera": "cam_lock_0", "intent": "full_body"},
            {"start": 60, "camera": "ad_shot_001", "intent": "bust"},
            {"start": 300, "camera": "cam_lock_2", "intent": "face"},
        ],
    }
    if with_timeline:
        doc["timeline"] = {
            "tempo": {"bpm": 128, "offsetSeconds": 0.0, "beatsPerBar": 4},
            "tracks": [
                {
                    "target": "/light/diffuse",
                    "keys": [{"t": 0, "v": 0.65}, {"t": frames - 1, "v": 0.85}],
                },
                {
                    "target": "/cameras/cam_lock_0/fov",
                    "keys": [{"t": 0, "v": 37.5}, {"t": 59, "v": 38.5}],
                },
                {
                    "target": "/cameras/ad_shot_001/fov",
                    "keys": [{"t": 60, "v": 42.0}, {"t": 120, "v": 46.0}],
                },
            ],
        }
    return doc


def _shot_end(shots: list[dict], idx: int, frames: int) -> int:
    return int(shots[idx + 1]["start"]) if idx + 1 < len(shots) else frames


def _assert_valid_shot_table(tc: unittest.TestCase, doc: dict) -> None:
    frames = int(doc["frames"])
    shots = doc["shots"]
    cameras = doc["cameras"]
    tc.assertGreaterEqual(len(shots), 1)
    tc.assertEqual(shots[0]["start"], 0)
    prev = -1
    for idx, sh in enumerate(shots):
        st = sh["start"]
        tc.assertIs(type(st), int)
        tc.assertGreater(st, prev)
        tc.assertLess(st, frames)
        nxt = _shot_end(shots, idx, frames)
        tc.assertLess(st, nxt)
        tc.assertIn(sh["camera"], cameras)
        prev = st


class StudioDirectorTests(unittest.TestCase):
    def test_merge_with_locked_shots_preserves_locked_0_and_2_verbatim(self):
        base_doc = _make_silent_fixture_scene(frames=180, fps=30, with_timeline=True)
        # ショット境界を 0..60 (locked), 60..120 (unlocked), 120..180 (locked) に設定
        base_doc["shots"] = [
            {"start": 0, "camera": "cam_lock_0", "intent": "full_body"},
            {"start": 60, "camera": "ad_shot_001", "intent": "bust"},
            {"start": 120, "camera": "cam_lock_2", "intent": "face"},
        ]
        base_doc["timeline"]["tracks"].append(
            {"target": "/shots/2/shadowBounds", "keys": [{"t": 120, "v": [-2, -2, -2, 2, 2, 2]}]}
        )
        base_doc["timeline"]["tracks"].append(
            {"target": "/shots/1/shadowBounds", "keys": [{"t": 60, "v": [-1, -1, -1, 1, 1, 1]}]}
        )
        base_before = copy.deepcopy(base_doc)

        drafted_doc = {
            "version": 1,
            "frames": 180,
            "fps": 30,
            "resolution": [96, 64],
            "nodes": copy.deepcopy(base_doc["nodes"]),
            "cameras": {
                "ad_shot_000": {
                    "eye": [0.4, 1.1, 2.0],
                    "target": [0.0, 1.0, 0.0],
                    "fov": 45.0,
                },
                "ad_shot_001": {
                    "eye": [-0.9, 1.4, 2.3],
                    "target": [0.0, 1.0, 0.0],
                    "fov": 39.0,
                },
                "ad_shot_002": {
                    "eye": [1.4, 1.25, 1.9],
                    "target": [0.0, 1.0, 0.0],
                    "fov": 36.0,
                },
                "ad_shot_003": {
                    "eye": [0.0, 1.9, 3.4],
                    "target": [0.0, 1.0, 0.0],
                    "fov": 48.0,
                },
            },
            "shots": [
                {"start": 0, "camera": "ad_shot_000", "intent": "full_body"},
                {"start": 45, "camera": "ad_shot_001", "intent": "bust"},
                {"start": 90, "camera": "ad_shot_002", "intent": "face"},
                {"start": 135, "camera": "ad_shot_003", "intent": "full_body"},
            ],
            "timeline": {
                "tracks": [
                    {
                        "target": "/cameras/ad_shot_001/fov",
                        "keys": [{"t": 60, "v": 39.0}, {"t": 89, "v": 41.0}],
                    },
                    {
                        "target": "/cameras/ad_shot_000/fov",
                        "keys": [{"t": 0, "v": 45.0}],
                    },
                ]
            },
        }
        drafted_before = copy.deepcopy(drafted_doc)

        merged = merge_with_locked_shots(base_doc, drafted_doc, locked_shot_indices=[0, 2])

        # 入力ディクショナリが破壊されていないこと
        self.assertEqual(base_doc, base_before)
        self.assertEqual(drafted_doc, drafted_before)
        _assert_valid_shot_table(self, merged)

        # 0..60 (locked #0), 60..90 (draft ad_shot_001), 90..120 (draft ad_shot_002), 120..180 (locked #2)
        shots = merged["shots"]
        self.assertEqual(len(shots), 4)

        # Locked shot #0 verbatim (start=0, end=60, exact camera eye/target/fov)
        self.assertEqual(shots[0], base_doc["shots"][0])
        self.assertEqual(_shot_end(shots, 0, 180), 60)
        self.assertEqual(merged["cameras"]["cam_lock_0"], base_doc["cameras"]["cam_lock_0"])

        # Unlocked gap #1 spliced with clipped drafted shots
        self.assertEqual(shots[1]["start"], 60)
        self.assertEqual(_shot_end(shots, 1, 180), 90)
        self.assertEqual(shots[1]["camera"], "ad_shot_001")
        self.assertEqual(merged["cameras"]["ad_shot_001"], drafted_doc["cameras"]["ad_shot_001"])

        self.assertEqual(shots[2]["start"], 90)
        self.assertEqual(_shot_end(shots, 2, 180), 120)
        self.assertEqual(shots[2]["camera"], "ad_shot_002")
        self.assertEqual(merged["cameras"]["ad_shot_002"], drafted_doc["cameras"]["ad_shot_002"])

        # Locked shot #2 verbatim (start=120, end=180, exact camera eye/target/fov)
        self.assertEqual(shots[3], base_doc["shots"][2])
        self.assertEqual(_shot_end(shots, 3, 180), 180)
        self.assertEqual(merged["cameras"]["cam_lock_2"], base_doc["cameras"]["cam_lock_2"])

        # 未参照ドラフトカメラ (ad_shot_000, ad_shot_003) はコピーされないこと
        self.assertNotIn("ad_shot_000", merged["cameras"])
        self.assertNotIn("ad_shot_003", merged["cameras"])

        # timeline.tracks: 非置換ターゲットとロック済みカメラは維持、未ロック ad_shot_001 はドラフト側へ置換、
        # ロック済み /shots/2 は新インデックス /shots/3 へ再マップ、未ロック /shots/1 は除去
        tracks_by_target = {tr["target"]: tr for tr in merged["timeline"]["tracks"]}
        self.assertIn("/light/diffuse", tracks_by_target)
        self.assertIn("/cameras/cam_lock_0/fov", tracks_by_target)
        self.assertIn("/cameras/ad_shot_001/fov", tracks_by_target)
        self.assertEqual(tracks_by_target["/cameras/ad_shot_001/fov"]["keys"][0]["v"], 39.0)
        self.assertNotIn("/cameras/ad_shot_000/fov", tracks_by_target)
        self.assertIn("/shots/3/shadowBounds", tracks_by_target)
        self.assertNotIn("/shots/1/shadowBounds", tracks_by_target)
        self.assertNotIn("/shots/2/shadowBounds", tracks_by_target)

    def test_merge_avoids_camera_name_collision_with_locked_ad_shot(self):
        base_doc = _make_silent_fixture_scene(frames=120, fps=30, with_timeline=True)
        base_doc["cameras"] = {
            "ad_shot_000": {
                "eye": [2.5, 1.8, 3.5],
                "target": [0.0, 1.0, 0.0],
                "fov": 32.0,
            },
            "ad_shot_001": {
                "eye": [0.0, 1.2, 2.5],
                "target": [0.0, 1.0, 0.0],
                "fov": 44.0,
            },
        }
        base_doc["shots"] = [
            {"start": 0, "camera": "ad_shot_000", "intent": "face"},
            {"start": 60, "camera": "ad_shot_001", "intent": "bust"},
        ]
        base_doc["timeline"]["tracks"] = [
            {"target": "/cameras/ad_shot_000/fov", "keys": [{"t": 0, "v": 32.0}]},
            {"target": "/cameras/ad_shot_001/fov", "keys": [{"t": 60, "v": 44.0}]},
        ]

        # ドラフト側が unlocked 区間 [60, 120) で偶然 ad_shot_000 と同名カメラを使用
        drafted_doc = {
            "version": 1,
            "frames": 120,
            "fps": 30,
            "resolution": [96, 64],
            "nodes": copy.deepcopy(base_doc["nodes"]),
            "cameras": {
                "ad_shot_000": {
                    "eye": [-1.2, 1.1, 1.8],
                    "target": [0.0, 1.0, 0.0],
                    "fov": 47.0,
                }
            },
            "shots": [{"start": 0, "camera": "ad_shot_000", "intent": "full_body"}],
            "timeline": {
                "tracks": [
                    {"target": "/cameras/ad_shot_000/fov", "keys": [{"t": 60, "v": 47.0}]}
                ]
            },
        }

        merged = merge_with_locked_shots(base_doc, drafted_doc, locked_shot_indices={0})
        _assert_valid_shot_table(self, merged)
        self.assertEqual(len(merged["shots"]), 2)
        self.assertEqual(merged["shots"][0]["camera"], "ad_shot_000")
        self.assertEqual(merged["cameras"]["ad_shot_000"], base_doc["cameras"]["ad_shot_000"])

        draft_cam_name = merged["shots"][1]["camera"]
        self.assertNotEqual(draft_cam_name, "ad_shot_000")
        self.assertTrue(draft_cam_name.startswith("draft_"))
        self.assertEqual(merged["cameras"][draft_cam_name], drafted_doc["cameras"]["ad_shot_000"])

        tracks_by_target = {tr["target"]: tr for tr in merged["timeline"]["tracks"]}
        self.assertIn("/cameras/ad_shot_000/fov", tracks_by_target)
        self.assertEqual(tracks_by_target["/cameras/ad_shot_000/fov"]["keys"][0]["v"], 32.0)
        self.assertNotIn("/cameras/ad_shot_001/fov", tracks_by_target)
        self.assertIn(f"/cameras/{draft_cam_name}/fov", tracks_by_target)

    def test_build_director_draft_silent_fixture_and_lyrics_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            scene_path = td / "silent_scene.json"
            base_doc = _make_silent_fixture_scene(frames=360, fps=30, with_timeline=True)
            # 外部 $ref を持つ lyrics 設定も同時検証（音声なしフォールバック + 歌詞境界抽出）
            lyrics_path = td / "lyrics.json"
            lyrics_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "cues": [
                            {"start": "1:1", "end": "3:1", "text": "Hello"},
                            {"start": "3:1", "end": "5:1", "text": "World"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            base_doc["lyrics"] = {"file": "lyrics.json", "font": "dummy.ttf"}
            scene_bytes = json.dumps(base_doc).encode("utf-8")
            scene_path.write_bytes(scene_bytes)

            # synthetic song_ir 単体検証
            synth_ir = build_synthetic_song_ir(
                360,
                30.0,
                tempo=base_doc["timeline"]["tempo"],
                source_name="silent_scene.json",
                lyrics_path=lyrics_path,
            )
            validate_song_structure(synth_ir)
            self.assertEqual(synth_ir["bpm"], 128.0)
            self.assertEqual(synth_ir["bpmSource"], "override")
            self.assertTrue(len(synth_ir["phraseBoundaries"]) >= 2)

            res1 = build_director_draft(
                scene_path,
                scene_bytes,
                locked_shot_indices=[0, 2],
                seed=7,
                min_shot_sec=1.2,
            )
            res2 = build_director_draft(
                scene_path,
                scene_bytes,
                locked_shot_indices=[0, 2],
                seed=7,
                min_shot_sec=1.2,
            )
            self.assertEqual(res1, res2)
            self.assertTrue(res1["ok"])
            self.assertEqual(res1["lockedCount"], 2)
            self.assertEqual(res1["shotCount"], len(res1["doc"]["shots"]))
            self.assertFalse(res1["summary"]["usedAudio"])
            self.assertTrue(res1["summary"]["usedLyrics"])
            self.assertEqual(res1["summary"]["bpm"], 128.0)

            merged = res1["doc"]
            # 正規 scene.schema.json 準拠（lyrics $ref 込み）
            errors = list(scene_validator().iter_errors(merged))
            self.assertEqual(errors, [])
            _assert_valid_shot_table(self, merged)

            # ロック済みショット #0 (0..60) と末尾ロック済みショット #2 (300..360) が厳密保持されること
            shots = merged["shots"]
            self.assertGreaterEqual(len(shots), 4)
            self.assertEqual(shots[0], base_doc["shots"][0])
            self.assertEqual(_shot_end(shots, 0, 360), 60)
            self.assertEqual(merged["cameras"]["cam_lock_0"], base_doc["cameras"]["cam_lock_0"])

            self.assertEqual(shots[-1], base_doc["shots"][2])
            self.assertEqual(shots[-1]["start"], 300)
            self.assertEqual(_shot_end(shots, len(shots) - 1, 360), 360)
            self.assertEqual(merged["cameras"]["cam_lock_2"], base_doc["cameras"]["cam_lock_2"])

            # ギャップ [60, 300) に新しい Auto-Director カメラが差し込まれていること
            gap_shots = shots[1:-1]
            self.assertGreaterEqual(len(gap_shots), 2)
            self.assertEqual(gap_shots[0]["start"], 60)
            for gsh in gap_shots:
                self.assertIn(gsh["camera"], merged["cameras"])
                self.assertNotIn(gsh["camera"], {"cam_lock_0", "cam_lock_2"})

            # エンジン Scene として実読み込みできること（lyrics フォント実体なしなので lyrics を除いて確認）
            engine_doc = copy.deepcopy(merged)
            engine_doc.pop("lyrics", None)
            loaded = Scene(scene_path, json.dumps(engine_doc).encode("utf-8"))
            self.assertEqual(loaded.frames, 360)
            loaded.frame_geometry(0)
            loaded.frame_geometry(60)
            loaded.frame_geometry(300)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg が必要です")
    def test_build_director_draft_uses_existing_audio_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            wav_path = td / "beat.wav"
            dur = 8.0
            n = int(round(dur * RATE))
            t = np.arange(n, dtype=np.float64) / RATE
            period = 60.0 / 120.0
            kick = np.exp(-np.mod(t, period) / 0.04) * np.sin(2.0 * np.pi * 70.0 * t)
            pcm = np.clip(kick * 0.8 * 32767.0, -32767, 32767).astype("<i2")
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(RATE)
                wf.writeframes(pcm.tobytes())

            scene_path = td / "audio_scene.json"
            base_doc = _make_silent_fixture_scene(frames=240, fps=30, with_timeline=True)
            base_doc["shots"] = [
                {"start": 0, "camera": "cam_lock_0", "intent": "full_body"},
                {"start": 60, "camera": "ad_shot_001", "intent": "bust"},
                {"start": 180, "camera": "cam_lock_2", "intent": "face"},
            ]
            base_doc["audio"] = {"file": "beat.wav"}
            scene_bytes = json.dumps(base_doc).encode("utf-8")
            scene_path.write_bytes(scene_bytes)

            res = build_director_draft(
                scene_path,
                scene_bytes,
                locked_shot_indices=[0, 2],
                seed=3,
                min_shot_sec=1.2,
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res["summary"]["usedAudio"])
            self.assertEqual(res["lockedCount"], 2)
            self.assertEqual(list(scene_validator().iter_errors(res["doc"])), [])
            _assert_valid_shot_table(self, res["doc"])

    def test_run_director_draft_job_async_subprocess_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            scene_path = td / "scene.json"
            base_doc = _make_silent_fixture_scene(frames=360, fps=30, with_timeline=True)
            scene_bytes = json.dumps(base_doc).encode("utf-8")
            scene_path.write_bytes(scene_bytes)

            expected = build_director_draft(
                scene_path,
                scene_bytes,
                locked_shot_indices=[0, 2],
                seed=11,
                min_shot_sec=1.2,
            )

            async def _run_concurrent():
                ticks = 0

                async def _heartbeat():
                    nonlocal ticks
                    while True:
                        ticks += 1
                        await asyncio.sleep(0.01)

                hb = asyncio.create_task(_heartbeat())
                try:
                    res = await run_director_draft_job(
                        scene_path,
                        scene_bytes,
                        locked_shot_indices=[0, 2],
                        seed=11,
                        min_shot_sec=1.2,
                    )
                finally:
                    hb.cancel()
                    try:
                        await hb
                    except asyncio.CancelledError:
                        pass
                return res, ticks

            result, ticks = asyncio.run(_run_concurrent())
            self.assertGreaterEqual(ticks, 1)
            self.assertEqual(result, expected)
            self.assertTrue(result["ok"])
            self.assertEqual(result["lockedCount"], 2)
            self.assertEqual(list(scene_validator().iter_errors(result["doc"])), [])

            # CLI エントリポイント直接実行も検証
            snap_path = td / "snap.json"
            out_path = td / "out.json"
            snap_path.write_bytes(scene_bytes)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO / "studio_director.py"),
                    "--scene",
                    str(scene_path),
                    "--snapshot",
                    str(snap_path),
                    "--out",
                    str(out_path),
                    "--locked",
                    "0,2",
                    "--seed",
                    "11",
                    "--min-shot-sec",
                    "1.2",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            cli_stdout = json.loads(proc.stdout)
            self.assertTrue(cli_stdout["ok"])
            cli_out = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(cli_out, expected)

            # 不正入力では非同期ジョブがハングせず ValueError/SceneError を返すこと
            with self.assertRaises(ValueError):
                asyncio.run(
                    run_director_draft_job(
                        scene_path,
                        b'{"sequence": []}',
                        locked_shot_indices=(),
                        seed=0,
                    )
                )


if __name__ == "__main__":
    unittest.main()
