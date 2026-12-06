"""共通 Song Structure IR (song_structure.py) の単体・CLI E2E テスト。"""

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

import cli  # noqa: E402
import lyrics as lyrics_mod  # noqa: E402
from song_structure import (  # noqa: E402
    MAX_FRAMES,
    RATE,
    analyze_song_file,
    build_song_structure_from_audio,
    evaluate_energy_at,
    load_song_structure,
    validate_song_structure,
)


def _synth_pop_song(bpm=120.0, duration_sec=32.0):
    """イントロ(0-8s 低) -> Aメロ(8-16s 中) -> サビ(16-24s 高+キック/ハイハット) -> アウトロ(24-32s 低)の合成波形。"""
    n = int(round(duration_sec * RATE))
    t = np.arange(n, dtype=np.float64) / RATE
    period = 60.0 / bpm
    phase = (t % period) / period
    kick = np.sin(2.0 * np.pi * 70.0 * t) * np.exp(-phase * 18.0)
    vocal = np.sin(2.0 * np.pi * 660.0 * t)
    hh_phase = (t % (period * 0.5)) / (period * 0.5)
    hihat = np.sin(2.0 * np.pi * 5000.0 * t) * np.exp(-hh_phase * 25.0)

    out = np.zeros(n, dtype=np.float64)
    m0 = t < 8.0
    out[m0] = 0.08 * vocal[m0] + 0.05 * kick[m0]
    m1 = (t >= 8.0) & (t < 16.0)
    out[m1] = 0.25 * vocal[m1] + 0.30 * kick[m1]
    m2 = (t >= 16.0) & (t < 24.0)
    out[m2] = 0.70 * vocal[m2] + 0.85 * kick[m2] + 0.45 * hihat[m2]
    m3 = t >= 24.0
    out[m3] = 0.06 * vocal[m3]
    return np.clip(out, -0.95, 0.95)


def _write_wav(path: Path, samples: np.ndarray, rate=RATE):
    pcm = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())


class TestSongStructure(unittest.TestCase):
    def test_supported_feature_and_tempo_section_drop_detection(self):
        self.assertIn("song_structure_ir", cli.SUPPORTED_FEATURES)
        audio = _synth_pop_song(bpm=120.0, duration_sec=32.0)
        ir1 = build_song_structure_from_audio(
            audio, source_name="synth.wav", source_sha256="a" * 64, fps=30.0
        )
        ir2 = build_song_structure_from_audio(
            audio, source_name="synth.wav", source_sha256="a" * 64, fps=30.0
        )
        self.assertEqual(ir1, ir2)
        self.assertEqual(ir1["bpmSource"], "estimated")
        # ファインチューニングにより 0.1 BPM 以内の高精度推定
        self.assertAlmostEqual(ir1["bpm"], 120.0, delta=0.1)
        self.assertEqual(ir1["frames"], 960)
        self.assertEqual(ir1["sections"][0]["startFrame"], 0)
        self.assertEqual(ir1["sections"][-1]["endFrame"], 960)
        choruses = [s for s in ir1["sections"] if s["label"] == "chorus"]
        self.assertTrue(len(choruses) >= 1)
        self.assertTrue(any(s["startFrame"] <= 540 < s["endFrame"] for s in choruses))
        self.assertTrue(len(ir1["drops"]) >= 1)
        self.assertTrue(any(abs(d["frame"] - 480) <= 60 for d in ir1["drops"]))
        e_intro = evaluate_energy_at(ir1, 120)
        e_chorus = evaluate_energy_at(ir1, 600)
        self.assertGreater(e_chorus["total"], e_intro["total"] + 0.35)
        self.assertGreater(e_chorus["low"], e_intro["low"] + 0.20)
        self.assertGreater(e_chorus["high"], e_intro["high"] + 0.35)

    def test_low_fps_quantization_bar_alignment_and_validation_guards(self):
        # 低fps(1fps)・高BPM(300BPM)でも60秒の末尾(フレーム59)まで途切れず拍が量子化される
        audio_60s = np.zeros(RATE * 60, dtype=np.float64)
        ir_low = build_song_structure_from_audio(
            audio_60s,
            source_name="lowfps.wav",
            source_sha256="b" * 64,
            fps=1.0,
            frames=60,
            bpm_override=300.0,
            offset_override=0.0,
        )
        self.assertEqual(ir_low["beats"][-1]["frame"], 59)

        # offset > 0 でも beats[].barIndex と sections[].startBar / drops[].barIndex が一致する
        ir_off = build_song_structure_from_audio(
            _synth_pop_song(bpm=120.0, duration_sec=32.0),
            source_name="off.wav",
            source_sha256="c" * 64,
            fps=30.0,
            bpm_override=120.0,
            offset_override=0.2,
        )
        self.assertEqual(ir_off["beats"][0]["frame"], 6)
        bar_to_frame = {b["barIndex"]: b["frame"] for b in ir_off["beats"] if b["isDownbeat"]}
        for sec in ir_off["sections"][1:]:
            self.assertEqual(sec["startFrame"], bar_to_frame[sec["startBar"]])
        for drp in ir_off["drops"]:
            self.assertEqual(drp["frame"], bar_to_frame[drp["barIndex"]])

        # 明示 offset-sec が出力フレーム範囲外ならエラー
        with self.assertRaisesRegex(ValueError, "第1拍オフセット"):
            build_song_structure_from_audio(
                np.zeros(RATE * 4, dtype=np.float64),
                source_name="short.wav",
                source_sha256="d" * 64,
                fps=30.0,
                frames=120,
                bpm_override=120.0,
                offset_override=5.0,
            )

        # frames 上限超過は配列確保前に拒否
        with self.assertRaisesRegex(ValueError, "frames"):
            build_song_structure_from_audio(
                np.zeros(RATE, dtype=np.float64),
                source_name="short.wav",
                source_sha256="d" * 64,
                fps=30.0,
                frames=MAX_FRAMES + 1,
            )

        # 検証異常系: 末尾セクション不足 / 非単調ビート / NaN / duration不一致 / float整数 / 改行SHA
        bad_gap = json.loads(json.dumps(ir_off))
        bad_gap["sections"][-1]["endFrame"] = bad_gap["frames"] - 10
        with self.assertRaisesRegex(ValueError, "末尾セクション"):
            validate_song_structure(bad_gap)

        bad_beat = json.loads(json.dumps(ir_off))
        bad_beat["beats"][1]["frame"] = bad_beat["beats"][0]["frame"]
        with self.assertRaisesRegex(ValueError, "狭義単調増加"):
            validate_song_structure(bad_beat)

        bad_nan = json.loads(json.dumps(ir_off))
        bad_nan["bpm"] = float("nan")
        with self.assertRaisesRegex(ValueError, "非有限値"):
            validate_song_structure(bad_nan)

        bad_dur = json.loads(json.dumps(ir_off))
        bad_dur["durationSeconds"] = 1.0
        with self.assertRaisesRegex(ValueError, "durationSeconds"):
            validate_song_structure(bad_dur)

        bad_float_int = json.loads(json.dumps(ir_off))
        bad_float_int["frames"] = float(bad_float_int["frames"])
        with self.assertRaisesRegex(ValueError, "厳密な整数"):
            validate_song_structure(bad_float_int)

        bad_sha_nl = json.loads(json.dumps(ir_off))
        bad_sha_nl["sourceSha256"] = ("a" * 64) + "\n"
        with self.assertRaisesRegex(ValueError, "スキーマ違反"):
            validate_song_structure(bad_sha_nl)

        bad_bar = json.loads(json.dumps(ir_off))
        bad_bar["beats"][1]["barIndex"] = 999
        bad_bar["beats"][2]["barIndex"] = 0
        with self.assertRaisesRegex(ValueError, "狭義単調増加"):
            validate_song_structure(bad_bar)

        bad_sec_bar = json.loads(json.dumps(ir_off))
        if len(bad_sec_bar["sections"]) >= 2:
            bad_sec_bar["sections"][1]["startBar"] = bad_sec_bar["sections"][0]["endBar"] + 1
            bad_sec_bar["sections"][1]["endBar"] = max(
                bad_sec_bar["sections"][1]["endBar"],
                bad_sec_bar["sections"][1]["startBar"] + 1,
            )
            with self.assertRaisesRegex(ValueError, "小節番号"):
                validate_song_structure(bad_sec_bar)

        bad_es = json.loads(json.dumps(ir_off))
        bad_es["energySummary"]["p25"] = 0.9
        bad_es["energySummary"]["p75"] = 0.2
        with self.assertRaisesRegex(ValueError, "energySummary"):
            validate_song_structure(bad_es)

        # 無音は fallback 由来
        ir_silent = build_song_structure_from_audio(
            np.zeros(RATE * 2, dtype=np.float64),
            source_name="silent.wav",
            source_sha256="e" * 64,
            fps=30.0,
            frames=120,
        )
        self.assertEqual(ir_silent["bpmSource"], "fallback")
        self.assertEqual(ir_silent["downbeatSource"], "fallback")
        self.assertEqual(evaluate_energy_at(ir_silent, 119)["total"], 0.0)

        # 末尾まで有音な 2 秒入力に対し --frames 120 (4 秒) を指定した場合、音声内は正・音声終了後は 0.0
        t_tone = np.arange(RATE * 2, dtype=np.float64) / RATE
        tone_2s = 0.5 * np.sin(2.0 * np.pi * 440.0 * t_tone)
        ir_tone = build_song_structure_from_audio(
            tone_2s,
            source_name="tone2s.wav",
            source_sha256="f" * 64,
            fps=30.0,
            frames=120,
            bpm_override=120.0,
            offset_override=0.0,
        )
        self.assertGreater(evaluate_energy_at(ir_tone, 55)["total"], 0.1)
        self.assertEqual(evaluate_energy_at(ir_tone, 70)["total"], 0.0)
        self.assertEqual(evaluate_energy_at(ir_tone, 119)["total"], 0.0)

        # 1 fps, 120 BPM, offset 0.25s: フレーム 2 に丸められる k=4 (2.25s) のダウンビートが漏れない
        ir_knext = build_song_structure_from_audio(
            np.zeros(RATE * 6, dtype=np.float64),
            source_name="knext.wav",
            source_sha256="1" * 64,
            fps=1.0,
            frames=6,
            bpm_override=120.0,
            offset_override=0.25,
        )
        b_at_2 = [b for b in ir_knext["beats"] if b["frame"] == 2]
        self.assertEqual(len(b_at_2), 1)
        self.assertTrue(b_at_2[0]["isDownbeat"])
        self.assertEqual(b_at_2[0]["barIndex"], 1)

        # 末尾セクションの endBar が最終拍の barIndex を含まない IR を拒否
        bad_end_bar = json.loads(json.dumps(ir_tone))
        bad_end_bar["sections"][-1]["endBar"] = bad_end_bar["beats"][-1]["barIndex"]
        with self.assertRaisesRegex(ValueError, "最終拍の小節"):
            validate_song_structure(bad_end_bar)

        # サポート最小 FPS 未満を拒否
        with self.assertRaisesRegex(ValueError, "fps"):
            build_song_structure_from_audio(
                np.zeros(RATE, dtype=np.float64),
                source_name="tinyfps.wav",
                source_sha256="2" * 64,
                fps=1e-30,
                frames=2,
            )

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg が必要です")
    def test_cli_analyze_with_official_lyrics_import_and_validate_e2e(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            wav_path = td_path / "song.wav"
            _write_wav(wav_path, _synth_pop_song(bpm=128.0, duration_sec=16.0))

            # 公式 lyrics.import_srt の実際の出力形式 (cues + "1s"/"4s") を渡して検証
            srt = (
                "1\n00:00:01,000 --> 00:00:04,000\nHello Sophia\n\n"
                "2\n00:00:08,000 --> 00:00:12,000\nShine bright\n"
            )
            lyrics_doc = lyrics_mod.import_srt(srt)
            lyrics_path = td_path / "lyrics.json"
            lyrics_path.write_text(json.dumps(lyrics_doc), encoding="utf-8")

            out_ir = td_path / "song_ir.json"
            p1 = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "song", "analyze",
                    str(wav_path), "--fps", "30", "--lyrics", str(lyrics_path),
                    "--out", str(out_ir), "--no-build",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p1.returncode, 0, p1.stderr or p1.stdout)
            res = json.loads(p1.stdout)
            self.assertTrue(res["ok"])
            self.assertEqual(res["frames"], 480)
            self.assertAlmostEqual(res["bpm"], 128.0, delta=0.1)

            # 既存ファイル保護（エラーメッセージと既存内容不変を検証）
            before_bytes = out_ir.read_bytes()
            p_dup = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "song", "analyze",
                    str(wav_path), "--out", str(out_ir),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_dup.returncode, 0)
            self.assertIn("既存ファイル保護", p_dup.stderr)
            self.assertEqual(out_ir.read_bytes(), before_bytes)

            # プレイリスト入力 (#EXTM3U) および BOM+コメント付き DASH マニフェストをデコード前に拒否
            m3u = td_path / "evil.m3u8"
            m3u.write_text("#EXTM3U\n" + str(wav_path) + "\n", encoding="utf-8")
            p_m3u = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "song", "analyze",
                    str(m3u), "--out", str(td_path / "evil_ir.json"),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_m3u.returncode, 0)
            self.assertIn("プレイリスト", p_m3u.stderr)

            mpd = td_path / "evil.bin"
            mpd.write_bytes(
                b"\xef\xbb\xbf<!-- comment -->\n<MPD profiles=\"urn:mpeg:dash:profile:isoff-on-demand:2011\"></MPD>\n"
            )
            p_mpd = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "song", "analyze",
                    str(mpd), "--out", str(td_path / "evil_mpd_ir.json"),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_mpd.returncode, 0)
            self.assertIn("外部参照", p_mpd.stderr)

            # 60 BPM, 30 fps, offset 0.15s で拍 (2:1) と歌詞境界 ("2:1") が同一フレーム (124) に丸められる
            cap_half = td_path / "captions_half.json"
            cap_half.write_text(
                json.dumps(
                    {
                        "font": "Helvetica",
                        "items": [{"start": "2:1", "end": "3:1", "text": "Exact"}],
                    }
                ),
                encoding="utf-8",
            )
            half_ir = td_path / "half_ir.json"
            p_half = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "song", "analyze",
                    str(wav_path), "--fps", "30", "--bpm", "60", "--offset-sec", "0.15",
                    "--lyrics", str(cap_half), "--out", str(half_ir),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_half.returncode, 0, p_half.stderr or p_half.stdout)
            half_doc = load_song_structure(half_ir)
            bar1_down = next(b["frame"] for b in half_doc["beats"] if b["barIndex"] == 1 and b["isDownbeat"])
            self.assertEqual(bar1_down, 124)
            self.assertIn(124, half_doc["phraseBoundaries"])

            # captions 形式 (items) と小節:拍 ("2:1" -> "3:1") の歌詞境界抽出
            cap_path = td_path / "captions.json"
            cap_path.write_text(
                json.dumps(
                    {
                        "font": "Helvetica",
                        "items": [{"start": "2:1", "end": "3:1", "text": "Drop!"}],
                    }
                ),
                encoding="utf-8",
            )
            cap_ir = td_path / "cap_ir.json"
            p_cap = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "song", "analyze",
                    str(wav_path), "--fps", "30", "--bpm", "120", "--offset-sec", "0",
                    "--lyrics", str(cap_path), "--out", str(cap_ir),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_cap.returncode, 0, p_cap.stderr or p_cap.stdout)
            cap_doc = load_song_structure(cap_ir)
            # 120 BPM (1 bar = 2.0s = 60 frames) -> bar 2 beat 1 = 60, bar 3 beat 1 = 120
            self.assertEqual(cap_doc["phraseBoundaries"], [60, 120])

            # CLI validate
            p2 = subprocess.run(
                [sys.executable, str(REPO / "cli.py"), "song", "validate", str(out_ir)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p2.returncode, 0, p2.stderr or p2.stdout)
            doc = load_song_structure(out_ir)
            self.assertEqual(doc["phraseBoundaries"], [30, 120, 240, 360])
            self.assertIsNotNone(doc["lyricsSha256"])

            # 重複キー JSON 拒否
            dup = td_path / "dup.json"
            dup.write_text('{"kind": "song_structure_ir", "kind": "song_structure_ir"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "重複キー"):
                load_song_structure(dup)

            # analyze_song_file 直接呼び出しも完全一致
            direct = analyze_song_file(wav_path, fps=30.0, lyrics_path=lyrics_path)
            self.assertEqual(direct, doc)


if __name__ == "__main__":
    unittest.main()
