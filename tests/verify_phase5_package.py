"""採用した自作振付スコアから、Studioで仕上げるSophia完パケ用の撮影台本を生成する。"""

import argparse
import copy
import hashlib
import json
import os
import stat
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


FRAMING_MARGIN = 0.003


def inside(points, bounds, tolerance=1e-8):
    points, bounds = np.asarray(points), np.asarray(bounds)
    return np.all((points >= bounds[0] - tolerance) & (points <= bounds[1] + tolerance), axis=-1)


def framing_boxes(scene, node, previous_report=None):
    """保存済みの各カットの全ポーズを調べ、意図と座標系を独立に決める。"""
    from profiles import humanoid_points
    from scene_io import require

    require(node in scene.node_models, "$.node", "構図を確定するモデルノードがありません")
    model = scene.node_models[node]
    bones = scene.bones(model)
    ends = [shot["start"] for shot in scene.shots[1:]] + [scene.frames]
    previous_shots = {shot["index"]: shot for shot in (previous_report or {}).get("shots", [])}
    results = []
    for index, (original, end) in enumerate(zip(scene.shots, ends, strict=True)):
        intent = original.get("intent", "full_body")
        world_low, relative_low = np.full(3, np.inf), np.full(3, np.inf)
        world_high, relative_high = np.full(3, -np.inf), np.full(3, -np.inf)
        world_excluded, relative_excluded = [], []
        target_requested = (original.get("framingSpace", "world") == "target"
                            if "framingBounds" in original or "framingSpace" in original
                            else intent in ("face", "bust"))
        relative_all = target_requested
        for frame in range(original["start"], end):
            active_index, shot, cam, transforms, _, active, _, _ = scene.frame_inputs(frame)
            require(active_index == index and shot.get("intent", "full_body") == intent,
                    "$.shots", "カット内で構図の意図が変わっています")
            placement = transforms[node].copy()
            geometry, pose, lift = scene.actor(node, active[node],
                scene.expression_inputs(node, frame, cam), placement, frame=frame)
            placement[:3, 3] += placement[:3, 1] * lift
            # 固定カメラやmotion評価後にも、顔／胸は必ず人体の点から選ぶ。
            if intent in ("face", "bust"):
                points = humanoid_points(model, placement, pose, intent)
                require(points is not None, "$.shots", "顔・胸構図に必要なヒューマノイドボーンがありません")
            else:
                vertices = [b.pos[np.unique(b.ids)] for b in geometry if len(b.ids)]
                require(bool(vertices), "$.node", "構図を確定する頂点がありません")
                points = np.concatenate(vertices) @ placement[:3, :3].T + placement[:3, 3]
            world_low = np.minimum(world_low, points.min(axis=0))
            world_high = np.maximum(world_high, points.max(axis=0))
            names = (["hips"] if intent == "face" else []) + (["leftFoot", "rightFoot"] if intent != "full_body" else [])
            excluded = np.array([(placement @ pose[bones[name]["node"]])[:3, 3]
                                 for name in names if name in bones]).reshape(-1, 3)
            world_excluded.extend(excluded)
            relative = (target_requested and cam.get("targetNode") == node
                        and (cam.get("targetBone") in bones or
                             original.get("framingSpace") == "target" and "targetBone" not in cam))
            relative_all &= relative
            if relative:
                origin = ((placement @ pose[bones[cam["targetBone"]]["node"]])[:3, 3]
                          if "targetBone" in cam else transforms[node][:3, 3])
                local = points - origin
                relative_low = np.minimum(relative_low, local.min(axis=0))
                relative_high = np.maximum(relative_high, local.max(axis=0))
                relative_excluded.extend(excluded - origin)
        # 一部のフレームだけtarget基準にできる場合も、worldとの混在は避ける。
        space = "target" if relative_all else "world"
        low, high = (relative_low, relative_high) if relative_all else (world_low, world_high)
        bounds = np.array([low - FRAMING_MARGIN, high + FRAMING_MARGIN])
        excluded = np.asarray(relative_excluded if relative_all else world_excluded).reshape(-1, 3)
        previous = np.asarray(original.get("framingBounds", []))
        reason = "missing-bounds"
        if previous.shape == (2, 3):
            if not np.isfinite(previous).all() or not np.all(previous[0] < previous[1]):
                reason = "invalid-bounds"
            elif original.get("framingSpace", "world") != space:
                reason = "coordinate-space"
            elif not np.all(inside(bounds, previous)):
                reason = "insufficient-coverage"
            elif len(excluded) and np.any(inside(excluded, previous) & ~inside(excluded, bounds)):
                # 顔の箱へ腰・足、胸の箱へ足を余計に含める旧全身箱は温存しない。
                reason = "lower-body-in-closeup"
            else:
                reason = None
                checked = previous_shots.get(index)
                if (checked and checked.get("bounds") == previous.tolist()
                        and checked.get("calculatedBounds") == previous.tolist()
                        and not np.allclose(bounds, previous, atol=1e-8, rtol=0)):
                    # 以前の自動包絡が残っている場合だけ、現在の対象点へ更新する。
                    # ユーザーが余白を増やした箱（前回の最小包絡とは異なる）は維持する。
                    if (checked.get("start"), checked.get("end")) != (original["start"], end):
                        reason = "shot-range"
                    else:
                        reason = "shot-intent" if checked.get("intent") != intent else "pose-envelope"
        results.append({"index": index, "start": original["start"], "end": end,
                        "intent": intent, "space": space,
                        "bounds": previous.tolist() if reason is None else bounds.tolist(),
                        "calculatedBounds": bounds.tolist(),
                        "status": "preserved" if reason is None else "updated", "reason": reason})
    return results


def finalize(args):
    """Studioで保存した台本を再コンパイルせず確定。正しい構図なら元バイトを保持する。"""
    from diagnostics import protect
    from scene import Scene
    from scene_io import read_json, require
    from scene_output import staged_outputs
    from studio_edit import patch_text
    from take_tournament import ensure_bakes

    path = args.scene.resolve()
    raw = path.read_bytes()
    doc = read_json(path, raw)
    scene = Scene(path, source=raw, bakes=args.bakes)
    ensure_bakes(scene)
    report_path = path.with_suffix(".framing.json")
    previous_report = read_json(report_path) if report_path.exists() else None
    if previous_report is not None and (previous_report.get("kind") != "phase5-framing"
                                       or previous_report.get("version") != 1
                                       or previous_report.get("node") != args.node
                                       or previous_report.get("frames") != scene.frames
                                       or previous_report.get("assets") != scene.hashes):
        previous_report = None
    boxes = framing_boxes(scene, args.node, previous_report)
    result = copy.deepcopy(doc)
    changed = [box["index"] for box in boxes if box["status"] == "updated"]
    for box in boxes:
        if box["status"] == "updated":
            result["shots"][box["index"]].update(framingBounds=box["bounds"], framingSpace=box["space"])
    output = patch_text(raw, doc, result) if changed else raw
    protect(scene, [report_path])
    report = {"kind": "phase5-framing", "version": 1, "node": args.node,
              "sceneSha256": hashlib.sha256(output).hexdigest(), "frames": scene.frames,
              "checkedFrames": sum(box["end"] - box["start"] for box in boxes),
              "margin": FRAMING_MARGIN, "shots": boxes, "assets": scene.hashes}
    scene.verify_assets()
    require(path.read_bytes() == raw, "$.scene", "構図の検査中に台本が更新されました")
    paths = [path, report_path] if changed else [report_path]
    with staged_outputs(paths) as staged:
        if changed:
            staged[0].write_bytes(output)
            os.chmod(staged[0], stat.S_IMODE(path.stat().st_mode))
        write_json(staged[-1], report)
        require(path.read_bytes() == raw, "$.scene", "構図の公開前に台本が更新されました")
    return {"scene": str(path), "report": str(report_path), "sceneSha256": report["sceneSha256"],
            "frames": scene.frames, "shots": len(boxes), "checkedFrames": report["checkedFrames"],
            "updatedShots": changed, "unchanged": not changed}


def prepare(args):
    from score_compile import compile_score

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
    result = finalize(argparse.Namespace(scene=path, node=args.node, bakes=args.bakes))
    return result | {"sources": len(dance["sources"])}


PACKAGE_CHECKS = frozenset("""
    color_tags faststart video_codec frame_count video_width video_height video_fps
    video_duration duration audio_stream audio_format audio_duration decoded_frames
    decode_errors black_frames white_clipping flicker edge_flicker audio_true_peak
    audio_loudness foot_drift foot_ik foot_contact_coverage joint_velocity framing
    text_safe_area determinism
""".split())


def verify_profile(folder, profile, stage_hash, *, expected_assets=None):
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
    if expected_assets is not None and manifest.get("assets") != expected_assets:
        raise ValueError(f"{profile}: 入力素材が構図確定時と異なります")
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


def verify_finalization(path, stage_hash, doc):
    report = json.loads(path.read_bytes())
    if (report.get("kind") != "phase5-framing" or report.get("version") != 1
            or report.get("sceneSha256") != stage_hash or report.get("frames") != doc["frames"]
            or report.get("checkedFrames") != doc["frames"] or report.get("margin") != FRAMING_MARGIN
            or report.get("node") not in doc["nodes"] or not isinstance(report.get("assets"), dict)
            or len(report.get("shots", [])) != len(doc["shots"])):
        raise ValueError("台本の構図確定が未完了、または確定後に台本が変更されています")
    ends = [shot["start"] for shot in doc["shots"][1:]] + [doc["frames"]]
    for i, (shot, end, checked) in enumerate(zip(doc["shots"], ends, report["shots"], strict=True)):
        if (checked.get("index") != i or checked.get("start") != shot["start"] or checked.get("end") != end
                or checked.get("intent") != shot.get("intent", "full_body")
                or checked.get("space") != shot.get("framingSpace", "world")
                or checked.get("bounds") != shot.get("framingBounds")
                or checked.get("status") not in ("preserved", "updated")):
            raise ValueError("保存済みカットの範囲・意図・構図箱と確定記録が一致しません")
    return report


def verify(args):
    raw = (args.out_dir / "stage.json").read_bytes()
    stage_hash = hashlib.sha256(raw).hexdigest()
    framing = verify_finalization(args.out_dir / "stage.framing.json", stage_hash, json.loads(raw))
    return {profile: verify_profile(args.out_dir, profile, stage_hash, expected_assets=framing["assets"])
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
    final = commands.add_parser("finalize", help="Studio保存後の全ポーズから構図を確定（再コンパイルなし）")
    final.add_argument("--scene", type=Path, required=True)
    final.add_argument("--node", default="sophia")
    final.add_argument("--bakes", type=Path)
    final.set_defaults(run=finalize)
    audit = commands.add_parser("verify", help="本編とShortsの完成ファイルと全項目の合格を検証する")
    audit.add_argument("--out-dir", type=Path, required=True)
    audit.set_defaults(run=verify)
    args = parser.parse_args()
    try:
        print(json.dumps(args.run(args), ensure_ascii=False))
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
