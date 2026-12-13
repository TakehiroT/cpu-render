"""シーン・シーケンス・テイクのSpringBoneを先に積分し、描画が読むだけの成果物にする。"""

import argparse
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from scene_io import read_json


def run(args):
    began = time.perf_counter()
    limits = {"checkpoint_frames": args.checkpoint_frames, "max_frames": args.max_frames}
    doc = read_json(args.input)
    reports = []
    if isinstance(doc, dict) and {"source_start_frame", "assets", "camera"} <= doc.keys():
        from dance_take import Take

        take = Take(doc, args.input.resolve().parent, bakes=args.bakes)
        take.check_assets()
        reports = take.bake(**limits)
        take.check_assets()
    else:
        from scene import open_project

        project = open_project(args.input, args.bakes)
        scenes = getattr(project, "scenes", {project.path: project})
        seen = set()
        for path, scene in scenes.items():
            if scene.ibl and scene.ibl.identity not in seen:
                seen.add(scene.ibl.identity)
                reports.append({"scene":str(path)} | scene.ibl.bake())
            for node, motion in scene.choreos.items():
                if motion.key not in seen:
                    reports.append({"scene": str(path), "node": node} | motion.bake())
                    seen.add(motion.key)
            for node, spring in scene.springs.items():
                # 同じモデルが同じ動きをする複数ノードは、1つの成果物を共有する。
                if spring.key in seen:
                    continue
                seen.add(spring.key)
                report = spring.bake(
                    lambda frame, s=scene, n=node: s.spring_sample(n, frame), **limits
                )
                reports.append({"scene": str(path), "node": node} | report)
            if scene.quality and not any(r["status"] == "partial" for r in reports):
                reports.append({"scene": str(path)} | scene.quality.bake())
        project.verify_assets()
    return {
        "complete": all(r["status"] != "partial" for r in reports),
        "bakes": reports,
        "seconds": round(time.perf_counter() - began, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="scene / sequence / take のJSON")
    parser.add_argument(
        "--bakes",
        type=Path,
        help="ベイク置き場（既定: 入力と同じフォルダの .cpu-render/bakes）",
    )
    parser.add_argument(
        "--checkpoint-frames",
        type=int,
        default=1000,
        help="途中経過を保存する間隔（コマ）",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="ベイク成果物1件あたりで今回進めるコマ数の上限。残りは次回の実行で続きから積分する",
    )
    args = parser.parse_args()
    try:
        print(json.dumps({"ok": True, **run(args)}, ensure_ascii=False))
    except (
        ValueError,
        KeyError,
        OSError,
        TypeError,
        RuntimeError,
        sqlite3.Error,
        subprocess.SubprocessError,
    ) as exc:
        print(
            json.dumps(
                {"ok": False, "path": getattr(exc, "path", "$"), "error": str(exc)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
