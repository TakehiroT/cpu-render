"""PJSの歌唱音声と独立した人手音素ラベルで、先頭30秒の口パクを検査する。"""

import argparse
import hashlib
import json
import subprocess
import sys
import wave
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lip_audio import RATE, decode

# 歌詞と無関係な単一母音固定出力も検出するため、評価母音別のスコアを出す。
LIMITS = {"audio": 0.55, "lyrics": 0.62, "phones": 0.90}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp, zipfile.ZipFile(args.archive) as archive:
        tmp = Path(tmp)
        sound, gold, lyrics = [], [], []
        samples = 0
        for name in ("pjs005", "pjs006"):
            base = f"PJS_corpus_ver1.1/{name}/{name}"
            wav = tmp / (name + ".wav")
            wav.write_bytes(archive.read(base + "_song.wav"))
            pcm = decode(wav)
            score = ElementTree.fromstring(archive.read(base + ".musicxml"))
            lyrics.append(
                "".join(el.text or "" for el in score.findall(".//lyric/text"))
            )
            shift = round(samples * 1e7 / RATE)
            for line in (args.labels / (name + ".lab")).read_text().splitlines():
                a, b, phone = line.split()
                gold.append(f"{shift + int(a)} {shift + int(b)} {phone}")
            sound.append(pcm)
            samples += len(pcm)
        wav = tmp / "sing.wav"
        with wave.open(str(wav), "wb") as out:
            out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            out.writeframes(
                np.rint(np.clip(np.concatenate(sound), -1, 1) * 32767)
                .astype("<i2")
                .tobytes()
            )
        reference = tmp / "human.lab"
        reference.write_text("\n".join(gold))
        text = tmp / "kana.txt"
        text.write_text("\n".join(lyrics))
        results = {}
        for mode, options in (
            ("audio", []),
            ("lyrics", ["--lyrics", text]),
            ("phones", ["--alignment", reference]),
        ):
            track = tmp / "track.json"
            cmd = [
                sys.executable,
                ROOT / "cli.py",
                "lipsync",
                wav,
                "--frames",
                "900",
                "--fps",
                "30",
                "--out",
                track,
                *options,
            ]
            subprocess.check_output(cmd)
            first = track.read_bytes()
            subprocess.check_output(cmd)
            assert first == track.read_bytes(), mode
            result = json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        ROOT / "cli.py",
                        "lipsync-audit",
                        wav,
                        track,
                        "--reference",
                        reference,
                    ]
                )
            )
            result["sha256"] = hashlib.sha256(first).hexdigest()
            results[mode] = result
        print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
        for mode, result in results.items():
            assert result["vowelAccuracy"] >= LIMITS[mode], mode
            assert (
                result["energyCorrelation"] > 0.6 and abs(result["lagFrames"]) <= 2
            ), mode


if __name__ == "__main__":
    main()
