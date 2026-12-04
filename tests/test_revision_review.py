import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from review import Input, compare


def png16(path, value):
    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data))
        )

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 3, 2, 16, 6, 0, 0, 0))
        + chunk(
            b"IDAT",
            zlib.compress(
                (b"\0" + struct.pack(">4H", 11000, 1234, 65535, value) * 3) * 2
            ),
        )
        + chunk(b"IEND", b"")
    )


class ReviewTests(unittest.TestCase):
    def test_one_alpha_lsb_and_source_numbering(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / k for k in ("old", "new"))
            a.mkdir()
            b.mkdir()
            for i in range(1001, 1005):
                png16(a / f"cut{i}.png", 35000)
                png16(b / f"cut{i}.png", 35001 if i == 1003 else 35000)
            report, peaks = compare(Input(a), Input(b), 0, 1, [(1001, 1003)], True)
            self.assertEqual(report["unexpected_frames"], 1)
            self.assertEqual(report["source_first_frame"], 1001)
            self.assertEqual(
                [
                    (r["start"], r["end"], r["max_channel_delta"])
                    for r in report["ranges"]
                ],
                [(1003, 1004, 1)],
            )
            self.assertEqual(len(peaks), 1)
            self.assertEqual(
                compare(Input(a), Input(b), 1, 1, [], False)[0]["changed_frames"], 0
            )
            (b / "cut1003.png").unlink()
            with self.assertRaisesRegex(ValueError, "欠落"):
                Input(b)

    def test_cli_second_audio_track_change_and_retiming(self):
        import json
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def create(name, freq, rate):
                path = root / name
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color=c=blue:s=32x32:r={rate}:d=1",
                        "-f",
                        "lavfi",
                        "-i",
                        "sine=frequency=440:duration=1",
                        "-f",
                        "lavfi",
                        "-i",
                        f"sine=frequency={freq}:duration=1",
                        "-map",
                        "0:v",
                        "-map",
                        "1:a",
                        "-map",
                        "2:a",
                        "-c:v",
                        "libx264",
                        "-c:a",
                        "aac",
                        str(path),
                    ],
                    check=True,
                )
                return path

            old = create("old.mp4", 800, 6)
            new = create("new.mp4", 900, 6)
            cli = [
                sys.executable,
                str(Path(__file__).resolve().parents[1] / "review.py"),
                str(old),
            ]
            report = root / "review.json"

            def compare_cli(new, *flags):
                return subprocess.run(
                    [*cli, str(new), "--out", str(report), *flags],
                    check=False,
                    capture_output=True,
                    text=True,
                )

            result = compare_cli(new)
            self.assertEqual(result.returncode, 3, result.stderr)
            self.assertEqual(json.loads(report.read_text())["changed_frames"], 0)
            self.assertTrue(json.loads(report.read_text())["audio_changed"])
            self.assertEqual(compare_cli(new, "--allow-audio").returncode, 0)
            self.assertEqual(compare_cli(create("retime.mp4", 900, 8)).returncode, 2)
