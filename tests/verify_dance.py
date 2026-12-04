"""Sophiaの実テイクで演出の再現、異常検査、中断再開、カット編集を通しで検証する。"""

import hashlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/dance-studio"
TAKE = OUT / "original.take.json"
CLI = [sys.executable, str(ROOT / "dance_take.py")]


def call(*args, status=0):
    proc = subprocess.run(
        [*CLI, *map(str, args)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == status, (proc.stdout, proc.stderr)
    return json.loads(proc.stdout)


def main():
    golden = json.loads((OUT / "golden.json").read_text())["rgb_sha256"]
    assert len(golden) == 300
    movie = OUT / "sophia.mp4"
    with TemporaryDirectory(dir=OUT) as folder:
        tmp = Path(folder)
        cache = tmp / "frames.sqlite"
        dest = tmp / "last-approved.mp4"
        shutil.copyfile(ROOT / "output/sophia-dance-auto.mp4", dest)
        previous = hashlib.sha256(dest.read_bytes()).digest()
        args = ["render", TAKE, "--out", dest, "--cache", cache]
        proc = subprocess.Popen(
            [*CLI, *map(str, args)], start_new_session=True, stdout=subprocess.DEVNULL
        )
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline and proc.poll() is None:
                if cache.exists():
                    with closing(sqlite3.connect(cache)) as db:
                        if (
                            db.execute(
                                "select 1 from sqlite_master where name='frames'"
                            ).fetchone()
                            and db.execute("select count(*) from frames").fetchone()[0]
                            >= 15
                        ):
                            break
                time.sleep(0.1)
            else:
                raise AssertionError("描画中の確定コマが確認できません")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        with closing(sqlite3.connect(cache)) as db:
            saved = db.execute("select count(*) from frames").fetchone()[0]
        assert (
            15 <= saved < 300 and hashlib.sha256(dest.read_bytes()).digest() == previous
        )
        result = call("render", TAKE, "--out", movie, "--cache", cache)
        assert result["cache"]["reuse_ranges"] == [[0, saved]], result
        assert result["cache"]["render_ranges"] == [[saved, 300]], result
        assert (
            json.loads(movie.with_suffix(".manifest.json").read_text())["rgb_sha256"]
            == golden
        )
        print("旧経路300コマとの一致・中断再開を確認", flush=True)
        preview = OUT / "cut-loop.mp4"
        result = call(
            "render",
            TAKE,
            "--out",
            preview,
            "--range",
            "25:36",
            "--loop-html",
            OUT / "cut-loop.html",
            "--cache",
            tmp / "cold.sqlite",
        )
        assert result["cache"]["requires_render"] == 11
        assert (
            json.loads(preview.with_suffix(".manifest.json").read_text())["rgb_sha256"]
            == golden[25:36]
        )
        revised = OUT / "face-wide.take.json"
        call("revise", TAKE, "--shot", 0, "--scale", 0.88, "--out", revised)
        planned = call("plan", revised, "--cache", cache)["cache"]
        assert planned["render_ranges"] == [[0, 30]] and planned["reuse_ranges"] == [
            [30, 300]
        ]
        revised_movie = OUT / "face-wide.mp4"
        result = call("render", revised, "--out", revised_movie, "--cache", cache)
        assert result["cache"] == {
            k: v for k, v in planned.items() if k != "reuse_after_planned_render"
        }
        edited = json.loads(revised_movie.with_suffix(".manifest.json").read_text())[
            "rgb_sha256"
        ]
        assert (
            all(a != b for a, b in zip(golden[:30], edited[:30], strict=True))
            and edited[30:] == golden[30:]
        )
        qa = call("audit", revised, revised_movie, "--html", OUT / "review.html")
        boundaries = {s["start"] for s in json.loads(revised.read_text())["shots"]}
        assert qa["ok"] and all(f["frame"] not in boundaries for f in qa["findings"]), (
            qa
        )
        # 実映像に完全な黒コマを1枚だけ挿入してデコード後に検査する。
        injected = tmp / "bad.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(revised_movie),
                "-vf",
                "drawbox=color=black:t=fill:enable='eq(n,82)'",
                "-c:v",
                "libx264",
                "-crf",
                "0",
                str(injected),
            ],
            check=True,
        )
        findings = call("audit", revised, injected, status=3)["findings"]
        assert [f["frame"] for f in findings if f["severity"] == "error"] == [82], (
            findings
        )
        declared = json.loads(revised.read_text())
        declared["blackouts"] = [[82, 83]]
        for asset in declared["assets"].values():
            asset["path"] = str((OUT / asset["path"]).resolve())
        intentional = tmp / "declared.json"
        intentional.write_text(json.dumps(declared))
        intentional_qa = call("audit", intentional, injected)
        assert intentional_qa["ok"] and all(
            f["frame"] not in (82, 83) for f in intentional_qa["findings"]
        )
        # 納品キャッシュは最後に交換。検証失敗時も前のキャッシュを残す。
        cache.replace(OUT / "frames.sqlite")
    summary = {
        "golden_match_frames": len(golden),
        "kill_committed": saved,
        "previous_mp4_preserved": True,
        "cold_preview_range": [25, 36],
        "planned": planned,
        "modified_rgb_frames": 30,
        "unchanged_rgb_frames": 270,
        "decoded_video_findings": qa["findings"],
        "injected_black_detected": 82,
        "declared_black_errors": 0,
    }
    (OUT / "verification.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
