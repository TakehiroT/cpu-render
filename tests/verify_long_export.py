"""Sophiaの3分MVを1080pで通し書き出しし、別出力のSIGKILL再開と全RGBハッシュを比べる。"""

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blink import rebase_scene


def prepare(folder, width, height, frames):
    src = ROOT / "examples/stage.json"
    doc = json.loads(src.read_bytes())
    doc.update(fps=30, resolution=[width, height], samples=1, frames=frames)
    # Sophiaの同じBVH区間をループさせる。毎コマ実際に変形・スキニングする。
    for clip in doc["nodes"]["sophia"]["clips"]:
        clip.update(start=0, end=frames, loop=True)
    doc["cameras"] = {"wide": {"eye": [0, 1.4, 5], "target": [0, 1, 0], "fov": 45}}
    doc["shots"] = [{"start": 0, "camera": "wide", "subjects": ["sophia"]}]
    rebase_scene(doc, src.parent, folder)
    path = folder / f"stage-{height}.json"
    path.write_text(json.dumps(doc))
    return path


def export(folder, path, name, budget, workers, interrupt=False):
    mp4 = folder / (name + ".mp4")
    report = folder / (name + ".json")
    cmd = [
        sys.executable,
        ROOT / "cli.py",
        "render",
        path,
        "--out",
        mp4,
        "--manifest",
        report,
        "--workers",
        str(workers),
        "--chunk-frames",
        "90",
        "--memory-mib",
        str(budget),
        "--chunk-dir",
        folder / (name + "-chunks"),
        "--cache",
        folder / (name + ".sqlite"),
        "--external-blobs",
        "--progress",
    ]
    with (
        (folder / (name + "-progress.ndjson")).open("a") as log,
        subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        ) as proc,
    ):
        for line in proc.stderr:
            log.write(line)
            log.flush()
            if interrupt:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("completed", 0) >= 180:
                    os.kill(proc.pid, signal.SIGKILL)
                    assert proc.wait() == -signal.SIGKILL
                    print(f"{name}: {event['completed']}コマでSIGKILL", flush=True)
                    return
        stdout = proc.stdout.read()
        if proc.wait():
            raise ValueError(f"{name}の書き出しに失敗: {log.name}")
        print(stdout.strip(), flush=True)
    info = json.loads(report.read_bytes())
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,codec_name,width,height,nb_frames:format=duration",
                "-of",
                "json",
                mp4,
            ]
        )
    )
    video = next(s for s in probe["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == tuple(info["resolution"])
    assert int(video["nb_frames"]) == info["frames"] == len(info["rgb_sha256"])
    assert abs(float(probe["format"]["duration"]) - info["frames"] / info["fps"]) < 0.05
    assert any(s["codec_type"] == "audio" for s in probe["streams"])
    assert info["peakRssBytes"] <= budget * 2**20
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="新しいベンチマーク用のディレクトリ")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--memory-mib", type=int, default=8192)
    args = parser.parse_args()
    folder = args.folder.resolve()
    folder.mkdir(exist_ok=False, parents=True)
    hd = prepare(folder, 1920, 1080, 5400)
    full = export(folder, hd, "continuous", args.memory_mib, args.workers)
    assert full["reusedFrames"] == 0
    export(folder, hd, "resumed", args.memory_mib, args.workers, True)
    resumed = export(folder, hd, "resumed", args.memory_mib, args.workers)
    assert (
        resumed["reusedFrames"] >= 180 and full["rgb_sha256"] == resumed["rgb_sha256"]
    )
    four = export(
        folder, prepare(folder, 3840, 2160, 240), "4k", args.memory_mib, args.workers
    )
    for report in (full, resumed, four):
        print(
            f"{report['resolution']} {report['frames']}コマ "
            f"{report['elapsedSeconds'] * 1000 / report['frames']:.2f} ms/コマ "
            f"ピークRSS {report['peakRssBytes'] / 2**20:.1f} MiB",
            flush=True,
        )
    print("SIGKILL後の1080p全5400コマのRGB SHA-256が通し書き出しと一致", flush=True)


if __name__ == "__main__":
    main()
