"""採用した自作振付スコアから、Studioで仕上げるSophia完パケ用の撮影台本を生成する。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_json(path, doc):
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def led_sequence(folder):
    # ネオンのEQの背後に、藍・シアン・紫の三つの光が滑らかに流れる。
    x, y = np.meshgrid(np.arange(144) / 144, np.arange(64) / 64)
    palette = np.array([[61, 37, 100], [22, 78, 100], [99, 42, 97]], dtype=float)
    names = []
    for frame in range(24):
        phase = (x + frame / 24 + 0.08 * np.cos(2 * np.pi * y)) * 3
        start = np.floor(phase)
        band = start.astype(int) % len(palette)
        fade = (0.5 - 0.5 * np.cos(np.pi * (phase - start)))[:, :, None]
        pixels = palette[band] * (1 - fade) + palette[(band + 1) % 3] * fade
        name = f"led-{frame:02}.png"
        Image.fromarray(np.rint(pixels).astype("uint8")).save(folder / name)
        names.append(name)
    return names


def prepare(args):
    from score_compile import compile_score
    from scene import Scene
    from take_tournament import ensure_bakes

    source = json.loads(args.scene.read_bytes())
    other_motions = [key for key, node in source["nodes"].items()
                     if key != args.node and (node.get("clips") or node.get("choreo"))]
    if other_motions or "phase5-led" in source["nodes"]:
        raise ValueError("生成先のLEDノード名または他の出演者のモーションと競合します")
    compile_score(args.score.resolve(), args.scene.resolve(), args.node, args.out_dir)
    path = args.out_dir / "stage.json"
    doc = json.loads(path.read_bytes())
    dance = json.loads((args.out_dir / "dance.json").read_bytes())
    if any("authored" not in s for s in dance["sources"].values()) or any(
        node.get("clips") or (key != args.node and node.get("choreo"))
        for key, node in doc["nodes"].items()
    ):
        raise ValueError("この検証には購入・外部クリップを含まないスコアが必要です")
    for shot in doc["shots"]:
        shot.pop("framingBounds", None)
        shot.pop("framingSpace", None)
    doc["mtoon"] = True
    doc["nodes"][args.node]["faceLook"] = {}
    key = "phase5-led"
    doc["nodes"][key] = {"shape": "plane", "translation": [0, 1.55, -3.2],
                         "rotation": [2 ** -0.5, 0, 0, 2 ** -0.5], "scale": [4.9, 1, 2.5]}
    doc.setdefault("stageEffects", {}).setdefault("screens", []).append(
        {"node": key, "files": led_sequence(args.out_dir), "fps": 8, "strength": 0.9,
         "bounce": {"intensity": 2.2, "windowFrames": 9, "range": 7}})
    write_json(path, doc)
    scene = Scene(path, bakes=args.bakes)
    ensure_bakes(scene)
    # 各ショットの全ポーズから投影範囲を求め直し、カット内の画角の呼吸を防ぐ。
    from profiles import humanoid_points

    boxes = {}

    for frame in range(scene.frames):
        index, shot, cam, transforms, _, active, _, _ = scene.frame_inputs(frame)
        placement = transforms[args.node].copy()
        geometry, pose, lift = scene.actor(args.node, active[args.node],
            scene.expression_inputs(args.node, frame, cam), placement, frame=frame)
        placement[:3, 3] += placement[:3, 1] * lift
        intent = shot.get("intent", "full_body")
        if intent in ("face", "bust") and cam.get("targetNode") == args.node and cam.get("targetBone"):
            points = humanoid_points(scene.node_models[args.node], placement, pose, intent)
            if points is None:
                raise ValueError("顔・胸構図に必要なヒューマノイドボーンがありません")
            joint = scene.bones(scene.node_models[args.node])[cam["targetBone"]]["node"]
            points -= (placement @ pose[joint])[:3, 3]
            space = "target"
        else:
            # モデル内のワールド頂点を、撮影ステージの座標系へ移す。
            points = np.concatenate([b.pos[np.unique(b.ids)] for b in geometry if len(b.ids)])
            points = points @ placement[:3, :3].T + placement[:3, 3]
            space = "world"
        low, high = points.min(axis=0), points.max(axis=0)
        if index in boxes:
            low = np.minimum(low, boxes[index][0])
            high = np.maximum(high, boxes[index][1])
        boxes[index] = (low, high, space)
    for i, (low, high, space) in boxes.items():
        doc["shots"][i].update(framingBounds=[(low - 0.003).tolist(), (high + 0.003).tolist()],
                               framingSpace=space)
    write_json(path, doc)
    return {"scene": str(path), "frames": scene.frames, "shots": len(boxes), "sources": len(dance["sources"])}


PACKAGE_CHECKS = frozenset("""
    color_tags faststart video_codec frame_count video_width video_height video_fps
    video_duration duration audio_stream audio_format audio_duration decoded_frames
    decode_errors black_frames white_clipping flicker edge_flicker audio_true_peak
    audio_loudness foot_drift foot_ik foot_contact_coverage joint_velocity framing
    text_safe_area determinism
""".split())


def verify_profile(folder, profile, stage_hash):
    with (folder / f"{profile}.mp4").open("rb") as video:
        video_hash = hashlib.file_digest(video, "sha256").hexdigest()
    manifest_bytes = (folder / f"{profile}.manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    audit = json.loads((folder / f"{profile}.audit.json").read_bytes())
    if hashlib.sha256(manifest_bytes).hexdigest() != audit.get("manifestSha256"):
        raise ValueError(f"{profile}: マニフェストが監査時の内容と異なります")
    if video_hash != manifest["mp4_sha256"] or video_hash != audit["inputSha256"]:
        raise ValueError(f"{profile}: 動画がマニフェストまたは監査の対象と異なります")
    if (stage_hash != manifest["scene_sha256"] or stage_hash != audit["scene"]["sha256"]
            or audit["scene"]["profile"] != profile):
        raise ValueError(f"{profile}: 台本または出力プロファイルが一致しません")
    checks = {item["code"]: item for item in audit["checks"]}
    failed = sorted(PACKAGE_CHECKS.difference(checks) |
                    {item["code"] for item in audit["checks"] if item["status"] != "pass"})
    if failed or not audit["ok"]:
        raise ValueError(f"{profile}: 未合格の監査項目 {failed}")
    frames = manifest["frames"]
    result = checks["determinism"]
    counts = (len(manifest["rgb_sha256"]), audit["metrics"]["decodedFrames"], result["samples"])
    if (frames <= 0 or any(count != frames for count in counts)
            or result.get("manifestMp4Verified") is not True):
        raise ValueError(f"{profile}: 全コマの再描画またはマニフェストの照合が未完了です")
    return {"frames": frames, "passedChecks": len(checks), "mp4Sha256": video_hash}


def verify(args):
    stage_hash = hashlib.sha256((args.out_dir / "stage.json").read_bytes()).hexdigest()
    return {profile: verify_profile(args.out_dir, profile, stage_hash)
            for profile in ("mv_16x9", "shorts_9x16")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="スコアをコンパイルして撮影台本を作る")
    prep.add_argument("scene", type=Path)
    prep.add_argument("score", type=Path)
    prep.add_argument("--node", default="sophia")
    prep.add_argument("--out-dir", type=Path, required=True)
    prep.add_argument("--bakes", type=Path)
    prep.set_defaults(run=prepare)
    audit = commands.add_parser("verify", help="本編とShortsの完成ファイルと全項目の合格を検証する")
    audit.add_argument("--out-dir", type=Path, required=True)
    audit.set_defaults(run=verify)
    args = parser.parse_args()
    try:
        print(json.dumps(args.run(args), ensure_ascii=False))
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
