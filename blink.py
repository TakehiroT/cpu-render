"""乱数seedから自然な間隔のまばたきキーを作り、表情トラックのJSONとして書き出す。"""

import argparse
import json
import math
import os
import random
from pathlib import Path

from scene_io import scene_validator

from scene_io import SceneError, read_json, require
from scene_output import staged_outputs

DEFAULTS = {
    "meanInterval": 3.6,
    "minInterval": 1.2,
    "maxInterval": 9.0,
    "doubleRate": 0.12,
    "closeSeconds": 0.075,
    "holdSeconds": 0.035,
    "openSeconds": 0.14,
}


def generate(frames, fps, seed, **options):
    """まばたきの区間とLINEARキーを返す。同じ引数なら必ず同じ結果になる。"""
    unknown = sorted(set(options) - DEFAULTS.keys())
    require(not unknown, "$.parameters", f"未知のパラメータです: {unknown}")
    p = DEFAULTS | options
    require(
        type(frames) is int and frames >= 1 and math.isfinite(fps) and fps > 0,
        "$.frames",
        "フレーム数は1以上、fpsは正の有限値です",
    )
    require(type(seed) is int, "$.seed", "seedは整数です")
    require(
        all(math.isfinite(v) for v in p.values())
        and 0 < p["minInterval"] <= p["meanInterval"] <= p["maxInterval"]
        and 0 <= p["doubleRate"] <= 1
        and p["closeSeconds"] > 0
        and p["openSeconds"] > 0
        and p["holdSeconds"] >= 0,
        "$.parameters",
        "間隔は0 < 最小 ≤ 平均 ≤ 最大、連続まばたき率は0〜1、開閉時間は正の値です",
    )
    # 版をまたいで系列が変わらないよう、乱数はrandom()の一様乱数だけから組み立てる。
    rng = random.Random(seed)

    def interval():
        # 最小間隔のあとを指数分布で待つ。平均はmeanIntervalに一致する。
        wait = p["minInterval"] - math.log(1.0 - rng.random()) * (
            p["meanInterval"] - p["minInterval"]
        )
        return min(wait, p["maxInterval"])

    def span(seconds, least):
        return max(least, round(seconds * fps * (0.85 + 0.3 * rng.random())))

    blinks = []
    keys = []
    start = round(rng.random() * p["meanInterval"] * fps)
    while True:
        closing = span(p["closeSeconds"], 1)
        hold = span(p["holdSeconds"], 0)
        opening = span(p["openSeconds"], 1)
        end = start + closing + hold + opening
        double = rng.random() < p["doubleRate"]
        wait = max(1, round(interval() * fps))
        gap = max(1, round((0.08 + 0.1 * rng.random()) * fps))
        if end > frames - 1:
            break
        keys.append({"frame": start, "value": 0})
        keys.append({"frame": start + closing, "value": 1})
        if hold:
            keys.append({"frame": start + closing + hold, "value": 1})
        keys.append({"frame": end, "value": 0})
        blinks.append([start, end])
        start = end + (gap if double else wait)
    if not keys:
        keys.append({"frame": 0, "value": 0})
    return blinks, {"keys": keys, "interpolation": "LINEAR"}


def rebase_scene(doc, source, destination):
    """移動先のシーンから同じ素材を参照できるようにする。"""
    if source == destination:
        return

    def rebase(owner, field):
        value = owner.get(field)
        if value and not Path(value).is_absolute():
            owner[field] = os.path.relpath(source / value, destination)

    if "look" in doc:
        from look_presets import builtin_look, look_path
        if not builtin_look(doc["look"]):
            relative = os.path.relpath(look_path(source, doc["look"]), destination)
            doc["look"] = "./" + relative if builtin_look(relative) else relative
    for node in doc["nodes"].values():
        rebase(node, "model")
        rebase(node, "choreo")
        for clip in node.get("clips", []):
            rebase(clip, "bvh")
            rebase(clip, "motionFile")
    for screen in doc.get("stageEffects", {}).get("screens", []):
        if "files" in screen:
            screen["files"] = [os.path.relpath(source / name, destination) for name in screen["files"]]
    rebase(doc.get("captions", {}), "font")
    for field in ("file", "font"):
        rebase(doc.get("lyrics", {}), field)
    rebase(doc.get("audio", {}), "file")
    rebase(doc.get("timeline", {}).get("tempo", {}), "file")
    for op in doc.get("post", []):
        rebase(op, "file")
    rebase(doc.get("pbr", {}).get("environment", {}), "file")
    if "$schema" in doc:
        from urllib.parse import urlsplit, urlunsplit

        uri = urlsplit(doc["$schema"])
        if not uri.scheme and not uri.netloc and uri.path and not uri.path.startswith("/"):
            path = os.path.relpath(source / uri.path, destination)
            doc["$schema"] = urlunsplit(("", "", path, uri.query, uri.fragment))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scene", type=Path, help="トラックを書き込む元のシーンJSON")
    parser.add_argument("--node", help="--scene 用: まばたきさせるモデルノード")
    parser.add_argument("--expression", default="blink", help="書き込むExpression名")
    parser.add_argument("--frames", type=int, help="単体トラック用: フレーム数")
    parser.add_argument("--fps", type=float, help="単体トラック用: フレームレート")
    parser.add_argument("--mean-interval", type=float, dest="meanInterval")
    parser.add_argument("--min-interval", type=float, dest="minInterval")
    parser.add_argument("--max-interval", type=float, dest="maxInterval")
    parser.add_argument("--double-rate", type=float, dest="doubleRate")
    args = parser.parse_args()
    options = {
        k: getattr(args, k) for k in DEFAULTS if getattr(args, k, None) is not None
    }
    require(
        args.out.suffix.lower() == ".json", "$.out", "出力はJSONファイルです"
    )
    info = {"ok": True, "seed": args.seed, "expression": args.expression}
    if args.scene is not None:
        require(
            args.node is not None and args.frames is None and args.fps is None,
            "$.scene",
            "--scene には --node を指定し、--frames と --fps は指定しません",
        )
        require(
            args.out.resolve() != args.scene.resolve(),
            "$.out",
            "入力シーンとは別の出力先を指定してください",
        )
        doc = read_json(args.scene)
        require(
            isinstance(doc, dict)
            and isinstance(doc.get("nodes"), dict)
            and isinstance(doc.get("frames"), int)
            and isinstance(doc.get("fps"), (int, float)),
            "$.scene",
            "シーンJSONを指定してください",
        )
        node = doc["nodes"].get(args.node)
        require(
            isinstance(node, dict) and "model" in node,
            f"$.nodes.{args.node}",
            "モデルを持つノードを指定してください",
        )
        frames, fps = doc["frames"], doc["fps"]
        blinks, track = generate(frames, fps, args.seed, **options)
        node.setdefault("expressions", {})[args.expression] = track
        error = next(scene_validator().iter_errors(doc), None)
        if error:
            raise SceneError(error.json_path, error.message)
        rebase_scene(doc, args.scene.resolve().parent, args.out.resolve().parent)
        info["node"] = args.node
    else:
        require(
            args.node is None and args.frames is not None and args.fps is not None,
            "$.frames",
            "単体トラックには --frames と --fps を指定します",
        )
        frames, fps = args.frames, args.fps
        blinks, track = generate(frames, fps, args.seed, **options)
        doc = {
            "generator": "cpu-render blink",
            "version": 1,
            "seed": args.seed,
            "frames": frames,
            "fps": fps,
            "parameters": DEFAULTS | options,
            "expression": args.expression,
            "blinks": blinks,
            "track": track,
        }
    with staged_outputs([args.out]) as staged:
        staged[0].write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    info.update(frames=frames, fps=fps, blinks=len(blinks), keys=len(track["keys"]))
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    import sys

    try:
        main()
    except (ValueError, OSError) as exc:
        print(
            json.dumps(
                {"ok": False, "path": getattr(exc, "path", "$"), "error": str(exc)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        sys.exit(2)
