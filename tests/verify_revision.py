"""Sophiaの240コマで中断再開、ショット修正、キャッシュなしとの一致を検証する。"""

import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "examples/stage.json"
OUT = ROOT / "output"
CLI = [sys.executable, str(ROOT / "scene.py")]


def call(*args):
    tick = time.monotonic()
    result = json.loads(subprocess.check_output([*CLI, *map(str, args)], text=True))
    return result, round(time.monotonic() - tick, 2)


def main():
    with TemporaryDirectory() as folder:
        temp = Path(folder)
        cache = temp / "frames.sqlite"
        old = temp / "base.mp4"
        args = [
            "render",
            BASE,
            "--out",
            old,
            "--cache",
            cache,
            "--manifest",
            temp / "base.json",
        ]
        with subprocess.Popen(
            [*CLI, *map(str, args)], start_new_session=True, stdout=subprocess.DEVNULL
        ) as proc:
            try:
                deadline = time.monotonic() + 120
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError("検証用プロセスが先に終了しました")
                    if time.monotonic() > deadline:
                        raise RuntimeError("初回描画の待機時間を超えました")
                    if cache.exists():
                        with closing(sqlite3.connect(cache)) as db:
                            if (
                                db.execute(
                                    "select 1 from sqlite_master where name='frames'"
                                ).fetchone()
                                and db.execute(
                                    "select count(*) from frames"
                                ).fetchone()[0]
                                >= 12
                            ):
                                break
                    time.sleep(0.12)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
        assert not old.exists()
        baseline, _ = call(*args)
        total = baseline["frames"]
        assert 12 <= baseline["cache"]["reusable"] < total
        reference = json.loads((OUT / "stage.manifest.json").read_text())
        assert (
            reference["rgb_sha256"]
            == json.loads((temp / "base.json").read_text())["rgb_sha256"]
        )
        current = json.loads(BASE.read_text())
        for node in current["nodes"].values():
            if "model" in node:
                node["model"] = str((BASE.parent / node["model"]).resolve())
            for clip in node.get("clips", []):
                if "bvh" in clip:
                    clip["bvh"] = str((BASE.parent / clip["bvh"]).resolve())
        current["audio"]["file"] = str(
            (BASE.parent / current["audio"]["file"]).resolve()
        )
        current["cameras"]["portrait"]["fov"] = 24
        revised = temp / "scene.json"
        revised.write_text(json.dumps(current))
        plan, _ = call("plan", revised, "--cache", cache)
        assert plan["cache"]["render_ranges"] == [[0, 24]], plan
        movie = OUT / "stage-portrait-revision.mp4"
        edit, edit_s = call(
            "render",
            revised,
            "--cache",
            cache,
            "--out",
            movie,
            "--manifest",
            temp / "edit.json",
        )
        warm, warm_s = call(
            "render", revised, "--cache", cache, "--out", temp / "warm.mp4"
        )
        cold, cold_s = call(
            "render",
            revised,
            "--out",
            temp / "cold.mp4",
            "--manifest",
            temp / "cold.json",
        )
        assert (
            edit["cache"]["reusable"] == 216 and warm["cache"]["requires_render"] == 0
        )
        assert cold["frames_sha256"] == warm["frames_sha256"] == edit["frames_sha256"]
        new = json.loads((temp / "edit.json").read_text())
        assert (
            new["rgb_sha256"]
            == json.loads((temp / "cold.json").read_text())["rgb_sha256"]
        )
        assert [
            i
            for i, (a, b) in enumerate(
                zip(new["rgb_sha256"], reference["rgb_sha256"], strict=True)
            )
            if a != b
        ] == list(range(24))
        print(
            json.dumps(
                {
                    "resume": baseline["cache"],
                    "edit": edit["cache"],
                    "warm": warm["cache"],
                    "seconds": {"edit": edit_s, "warm": warm_s, "cold": cold_s},
                    "identical_frames": total,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
