"""通常のCLIを通し、実素材の10秒デモを二度描いて照合する。"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "examples/stage.json"
OUT = ROOT / "output"


def cli(*args):
    return json.loads(
        subprocess.check_output(
            [sys.executable, str(ROOT / "scene.py"), *map(str, args)], text=True
        )
    )


def main():
    OUT.mkdir(exist_ok=True)
    movie = OUT / "stage.mp4"
    manifest = OUT / "stage.manifest.json"
    checked = cli("check", SCENE)
    cli("render", SCENE, "--out", movie, "--manifest", manifest)
    result = json.loads(manifest.read_text())
    assert checked["frames_sha256"] == result["frames_sha256"]
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cli(
            "render",
            SCENE,
            "--out",
            tmp / "repeat.mp4",
            "--manifest",
            tmp / "repeat.json",
        )
        repeat = json.loads((tmp / "repeat.json").read_text())
        if (
            repeat["rgb_sha256"] != result["rgb_sha256"]
            or len(result["rgb_sha256"]) != 240
        ):
            raise AssertionError("再描画した全フレームが一致しません")
        for i in (0, 23, 24, 112, 157, 158, 239):
            out = OUT / "stage-frame-112.png" if i == 112 else tmp / "frame.png"
            cli("frame", SCENE, "--frame", i, "--out", out)
            with Image.open(out) as im:
                digest = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
            if digest != result["rgb_sha256"][i]:
                raise AssertionError(f"PNG画素の不一致 {i}")
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_streams",
                "-of",
                "json",
                str(movie),
            ]
        )
    )
    v, a = probe["streams"]
    assert (
        v["codec_name"],
        v["width"],
        v["height"],
        v["r_frame_rate"],
        int(v["nb_read_frames"]),
    ) == ("h264", 960, 540, "24/1", 240)
    assert (
        a["codec_name"] == "aac"
        and max(abs(float(s["duration"]) - 10) for s in (a, v)) < 0.03
    )
    decoded = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(movie),
            "-map",
            "0:v:0",
            "-vf",
            "scale=96:54",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    stride = 96 * 54 * 3
    assert (
        len(decoded) == 240 * stride
        and len({decoded[i : i + stride] for i in range(0, len(decoded), stride)})
        == 240
    )
    audio = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(movie),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-",
        ]
    )
    rms = float(np.sqrt(np.mean(np.frombuffer(audio, "<f4") ** 2)))
    assert rms > 0.001
    assert result["mp4_sha256"] == hashlib.sha256(movie.read_bytes()).hexdigest()
    print(
        json.dumps(
            {
                "decoded_frames": 240,
                "identical_rgb_frames": 240,
                "matching_pngs": 7,
                "shots": len(result["shots"]),
                "seconds": float(v["duration"]),
                "audio_rms": rms,
                "identical_mp4": result["mp4_sha256"] == repeat["mp4_sha256"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
