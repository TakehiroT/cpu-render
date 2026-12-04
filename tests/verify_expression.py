"""実素材のステージに表情・視線・自動まばたきを足し、単独評価と連続評価のRGBを照合する。

対応するモデルとモーションが手元にある場合だけ実行できる。出力は output/expression/ に置く。
"""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import blink
from expression import ExpressionSet
from scene import Scene

SOURCE = ROOT / "examples/stage.json"
OUT = ROOT / "output/expression"
NODE = "sophia"
SINGLES = (0, 12, 23, 24, 60, 112, 157, 158, 200, 239)


def cli(*args):
    return json.loads(
        subprocess.check_output(
            [sys.executable, str(ROOT / "cli.py"), *map(str, args)], text=True
        )
    )


def absolute(doc):
    for node in doc["nodes"].values():
        if "model" in node:
            node["model"] = str((SOURCE.parent / node["model"]).resolve())
        for clip in node.get("clips", []):
            if "bvh" in clip:
                clip["bvh"] = str((SOURCE.parent / clip["bvh"]).resolve())
    if "audio" in doc:
        doc["audio"]["file"] = str((SOURCE.parent / doc["audio"]["file"]).resolve())
    return doc


def keys(*pairs):
    return {"keys": [{"frame": f, "value": v} for f, v in pairs]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = absolute(json.loads(SOURCE.read_text()))
    plain = OUT / "plain.json"
    plain.write_text(json.dumps(base))
    frames, fps = base["frames"], base["fps"]

    # 1. 顔寄りの1コマで、主要プリセットがモデルの頂点と画素を実際に動かすことを見る。
    # ステージの先頭コマは顔寄りのカット。シーンはそのままに表情だけを差し替える。
    portrait = base
    path = OUT / "portrait.json"
    names = ExpressionSet(Scene(plain).node_models[NODE]).describe()
    report = {"model": names, "presets": {}}
    path.write_text(json.dumps(portrait))
    rest = Scene(path).frame(0)
    sheet = []
    for name in ("neutral", "happy", "sad", "angry", "surprised", "blink", "aa", "oh"):
        doc = json.loads(json.dumps(portrait))
        doc["nodes"][NODE]["expressions"] = {name: 1}
        path.write_text(json.dumps(doc))
        rgb = Scene(path).frame(0)
        sheet.append(rgb)
        report["presets"][name] = {
            "rgb_sha256": hashlib.sha256(rgb).hexdigest(),
            "changed_pixels": int(np.any(rgb != rest, axis=2).sum()),
        }
        if name != "neutral" and not report["presets"][name]["changed_pixels"]:
            raise AssertionError(f"{name} が画素を変えていません")
    doc = json.loads(json.dumps(portrait))
    doc["nodes"][NODE]["expressions"] = {"happy": 1, "blink": 1}
    path.write_text(json.dumps(doc))
    if hashlib.sha256(Scene(path).frame(0)).hexdigest() != report["presets"]["happy"]["rgb_sha256"]:
        raise AssertionError("happyのoverrideBlink=blockがblinkを打ち消していません")
    for side, x in (("left", 2.0), ("right", -2.0)):
        doc = json.loads(json.dumps(portrait))
        doc["nodes"][NODE]["lookAt"] = {"target": [x, 1.5, 3.0]}
        path.write_text(json.dumps(doc))
        rgb = Scene(path).frame(0)
        sheet.append(rgb)
        report["presets"]["lookAt-" + side] = {
            "rgb_sha256": hashlib.sha256(rgb).hexdigest(),
            "changed_pixels": int(np.any(rgb != rest, axis=2).sum()),
        }
        if not report["presets"]["lookAt-" + side]["changed_pixels"]:
            raise AssertionError("視線が画素を変えていません")
    h, w = rest.shape[:2]
    board = np.zeros((2 * h, 5 * w, 3), np.uint8)
    for i, rgb in enumerate(sheet):
        board[(i // 5) * h : (i // 5 + 1) * h, (i % 5) * w : (i % 5 + 1) * w] = rgb
    Image.fromarray(board).save(OUT / "presets.png")

    # 2. ダンス全編に表情・視線・生成したまばたきを載せ、評価順を変えてRGBを比べる。
    made = cli(
        "blink", "--scene", plain, "--node", NODE, "--seed", 20261205,
        "--out", OUT / "blinking.json",
    )  # fmt: skip
    doc = json.loads((OUT / "blinking.json").read_text())
    doc["nodes"][NODE]["expressions"] |= {
        "happy": keys((0, 0), (20, 1), (120, 1), (150, 0)),
        "aa": keys((150, 0), (156, 1), (162, 0.1), (170, 0.8), (180, 0)),
        "surprised": keys((180, 0), (190, 1), (230, 1), (239, 0)),
    }
    doc["nodes"][NODE]["lookAt"] = {"target": "camera"}
    acting = OUT / "acting.json"
    acting.write_text(json.dumps(doc))
    _, track = blink.generate(frames, fps, 20261205)
    if doc["nodes"][NODE]["expressions"]["blink"] != track:
        raise AssertionError("CLIが書いたまばたきが生成関数と一致しません")

    start = time.perf_counter()
    baseline = cli("check", plain)
    plain_seconds = time.perf_counter() - start
    start = time.perf_counter()
    checked = cli("check", acting)
    acting_seconds = time.perf_counter() - start
    manifest = OUT / "acting.manifest.json"
    cli("render", acting, "--out", OUT / "acting.mp4", "--manifest", manifest)
    result = json.loads(manifest.read_text())
    if checked["frames_sha256"] != result["frames_sha256"] or len(result["rgb_sha256"]) != frames:
        raise AssertionError("並列検査と動画書き出しのRGBが一致しません")
    if checked["frames_sha256"] == baseline["frames_sha256"]:
        raise AssertionError("表情を足しても絵が変わっていません")
    # 連続評価: 1つのシーンを先頭から順に。単独評価: コマごとに別プロセスで読み直す。
    scene = Scene(plain)
    scene.frame(0)
    start = time.perf_counter()
    for i in range(frames):
        scene.frame(i)
    plain_serial_seconds = time.perf_counter() - start
    scene = Scene(acting)
    scene.frame(0)
    start = time.perf_counter()
    sequential = [hashlib.sha256(scene.frame(i)).hexdigest() for i in range(frames)]
    serial_seconds = time.perf_counter() - start
    if sequential != result["rgb_sha256"]:
        raise AssertionError("連続評価のRGBが動画のRGBと一致しません")
    for i in SINGLES:
        single = cli("frame", acting, "--frame", i, "--out", OUT / f"acting-{i:03d}.png")
        with Image.open(OUT / f"acting-{i:03d}.png") as image:
            saved = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
        if not single["rgb_sha256"] == saved == sequential[i]:
            raise AssertionError(f"単独評価と連続評価が一致しません: {i}")
    cache = OUT / "acting.db"
    cache.unlink(missing_ok=True)
    cold = cli("check", acting, "--cache", cache)
    warm = cli("check", acting, "--cache", cache)
    if not cold["frames_sha256"] == warm["frames_sha256"] == checked["frames_sha256"]:
        raise AssertionError("キャッシュ経由のRGBが一致しません")
    if warm["cache"]["requires_render"] != 0:
        raise AssertionError("2回目のキャッシュ利用で再描画が発生しました")
    edited = json.loads(acting.read_text())
    edited["nodes"][NODE]["expressions"]["aa"]["keys"][1]["value"] = 0.5
    (OUT / "edited.json").write_text(json.dumps(edited))
    planned = cli("plan", OUT / "edited.json", "--cache", cache)
    report |= {
        "frames": frames,
        "blinks": made["blinks"],
        "frames_sha256": checked["frames_sha256"],
        "plain_frames_sha256": baseline["frames_sha256"],
        "single_frames_checked": list(SINGLES),
        "seconds": {
            "check_plain_parallel": round(plain_seconds, 3),
            "check_acting_parallel": round(acting_seconds, 3),
            "plain_sequential_one_thread": round(plain_serial_seconds, 3),
            "acting_sequential_one_thread": round(serial_seconds, 3),
        },
        "rerender_after_editing_one_aa_key": planned["cache"]["render_ranges"],
    }
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"ok": True, **report}, ensure_ascii=False))


if __name__ == "__main__":
    main()
