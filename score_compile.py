"""振付IRを既存のレイヤー・接地IK・.choreoへコンパイルする。"""

import copy
import hashlib
import json
import math
import os
from pathlib import Path

from blink import rebase_scene
from scene_io import read_json, require
from scene_output import staged_outputs
from score import canonical, digest, load
from timeline import BeatGrid, rational


def music_grid(doc, source, fps, audio_offset=0):
    music = doc["music"]
    times = None
    if "beatsFile" in music:
        data = read_json(source.parent / music["beatsFile"])
        times = data["beats"] if isinstance(data, dict) else data
    return BeatGrid(music, fps, audio_offset, times)


def beat_time(grid, beat):
    """絶対0始まり拍から秒へ。外部拍列の非一様間隔を維持する。"""
    from bisect import bisect_right

    idx = max(0, bisect_right(grid.positions, rational(beat)) - 1)
    return (
        grid.seconds[idx] + (rational(beat) - grid.positions[idx]) * grid.periods[idx]
    )


def compile_document(doc, grid, frames):
    from move_library import HANDS

    sources, base, upper, layers, expressions = {}, [], [], [], {}
    clips = doc.get("clips", {})

    def frame(beat):
        return max(0, min(frames, round(beat_time(grid, beat) * grid.fps)))

    def append_base(source_id, seg_start, seg_end, *, beat_map=None, max_fade=6, is_clip=False):
        entry = {"source": source_id, "start": seg_start, "end": seg_end}
        if beat_map:
            entry["beatMap"] = beat_map
        if is_clip:
            entry["damping"] = {"windowFrames": 2}
        if base:
            prev = base[-1]
            prev_len = prev["end"] - prev["start"]
            cur_len = seg_end - seg_start
            if prev["end"] == seg_start and prev_len >= 3 and cur_len >= 12:
                fade_frames = min(max_fade, prev_len - 1 if prev_len < 12 else prev_len // 4, cur_len // 4)
                extra_fade_src = 0
                src_spec = sources.get(source_id) if is_clip else None
                if (
                    isinstance(src_spec, dict)
                    and "firstFrame" in src_spec
                    and "lastFrame" in src_spec
                ):
                    if beat_map:
                        # beatMap 指定時は入力0.0が本来の開始拍を指すため先頭拡張を行わない
                        fade_frames = 0
                    else:
                        orig_span = max(1, int(src_spec["lastFrame"]) - int(src_spec["firstFrame"]))
                        avail_pre = max(0, int(src_spec["firstFrame"]) - 1)
                        body_beats = float(
                            grid.beat(grid.time(seg_end)) - grid.beat(grid.time(seg_start))
                        )
                        # ベイク側 (_raw_sampled) と同じ拍数比から必要プリロール量を算出し、速度と開始拍位相を厳密一致
                        while fade_frames >= 2:
                            ov_beats = float(
                                grid.beat(grid.time(seg_start))
                                - grid.beat(grid.time(seg_start - fade_frames))
                            )
                            req_src = (
                                int(round(orig_span * (ov_beats / body_beats)))
                                if body_beats > 1e-9 and ov_beats > 0.0
                                else int(round(orig_span * (fade_frames / float(cur_len))))
                            )
                            if req_src <= avail_pre:
                                extra_fade_src = req_src
                                break
                            fade_frames -= 1
                        else:
                            fade_frames = 0
                            extra_fade_src = 0
                new_start = seg_start - fade_frames
                prev2_end = base[-2]["end"] if len(base) >= 2 else 0
                if (
                    fade_frames >= 2
                    and new_start > prev["start"]
                    and new_start >= prev2_end
                    and seg_end > prev["end"]
                ):
                    overlap = grid.beat(grid.time(prev["end"])) - grid.beat(
                        grid.time(new_start)
                    )
                    if overlap > 0:
                        entry["start"] = new_start
                        entry["crossfadeBeats"] = float(overlap)
                        if is_clip:
                            entry["cascade"] = True
                            if extra_fade_src > 0 and isinstance(src_spec, dict):
                                src_spec["firstFrame"] = max(1, int(src_spec["firstFrame"]) - extra_fade_src)
        base.append(entry)

    intervals = [move for section in doc["sections"] for move in section["moves"]]
    cursor = 0
    for index, move in enumerate(intervals):
        start, end = frame(move["startBeat"]), frame(move["endBeat"])
        require(
            start < end,
            "$.sections",
            "ムーブが同じフレームへ丸められています。尺を増やしてください",
        )
        is_clip = move["move"] in clips
        lead_in_frames = 0
        lead_in_src_frames = 0
        if cursor < start:
            # 先頭が短いピックアップ区間(<= 0.85秒)かつ外部クリップで十分なプリロール素材があるときだけ
            # 棒立ち rest-0 を挟まずにアウフタクト接続し、元の開始拍の位相と再生速度を厳密維持する
            can_anacrusis = False
            if (
                index == 0
                and cursor == 0
                and is_clip
                and start <= max(2, round(grid.fps * 0.85))
            ):
                cspec0 = clips[move["move"]]
                has_bmap0 = (move.get("beatMap") is not None) or ("beatMap" in cspec0)
                if not has_bmap0 and "firstFrame" in cspec0 and "lastFrame" in cspec0:
                    orig_span0 = max(1, int(cspec0["lastFrame"]) - int(cspec0["firstFrame"]))
                    lead_beats0 = float(grid.beat(grid.time(start)) - grid.beat(grid.time(0)))
                    body_beats0 = float(grid.beat(grid.time(end)) - grid.beat(grid.time(start)))
                    needed_src0 = (
                        int(round(orig_span0 * (lead_beats0 / body_beats0)))
                        if body_beats0 > 1e-9 and lead_beats0 > 0.0
                        else int(round(orig_span0 * (start / float(max(1, end - start)))))
                    )
                    avail_pre0 = max(0, int(cspec0["firstFrame"]) - 1)
                    if needed_src0 > 0 and avail_pre0 >= needed_src0:
                        can_anacrusis = True
                        lead_in_src_frames = needed_src0
            if can_anacrusis:
                lead_in_frames = start
                start = 0
            else:
                identifier = f"rest-{index}"
                sources[identifier] = {
                    "authored": {"move": "idle", "intensity": 0.25},
                    "beats": 4,
                }
                append_base(identifier, cursor, start)
        identifier = f"move-{index:04d}"
        authored = {
            key: move[key]
            for key in (
                "move",
                "intensity",
                "mirror",
                "weightShift",
                "step",
                "turnDegrees",
            )
            if key in move
        }
        beat_map = move.get("beatMap")
        if is_clip:
            cspec = clips[move["move"]]
            clip_source = {
                k: cspec[k]
                for k in ("file", "preset", "firstFrame", "lastFrame", "inPlace")
                if k in cspec
            }
            if lead_in_frames > 0 and lead_in_src_frames > 0 and "firstFrame" in clip_source:
                # 確保済みのプリロール分だけ firstFrame を前へ広げ、本来の firstFrame を曲のダウンビートへ着地させる
                clip_source["firstFrame"] = max(1, int(clip_source["firstFrame"]) - lead_in_src_frames)
            if bool(cspec.get("mirror", False)) ^ bool(move.get("mirror", False)):
                clip_source["mirror"] = True
            sources[identifier] = clip_source
            if beat_map is None and "beatMap" in cspec:
                beat_map = cspec["beatMap"]
        elif move["move"] in doc.get("phrases", {}):
            sources[identifier] = {
                "phrase": doc["phrases"][move["move"]],
                **{k: move[k] for k in ("intensity", "mirror") if k in move},
            }
        else:
            sources[identifier] = {
                "authored": authored,
                "beats": move["endBeat"] - move["startBeat"],
            }
        append_base(identifier, start, end, beat_map=beat_map, max_fade=14 if is_clip else 6, is_clip=is_clip)
        cursor = end
        common = {
            "start": start,
            "end": end,
            "fadeFrames": min(8, max(1, (end - start) // 3)),
        }
        if "upperMove" in move:
            uid = f"upper-{index:04d}"
            upper_name = move["upperMove"]
            if upper_name in clips:
                uspec = clips[upper_name]
                upper_source = {
                    k: uspec[k]
                    for k in ("file", "preset", "firstFrame", "lastFrame", "inPlace")
                    if k in uspec
                }
                if bool(uspec.get("mirror", False)) ^ bool(move.get("upperMirror", False)):
                    upper_source["mirror"] = True
                sources[uid] = upper_source
                u_start = start
                u_end = end
                u_fade = min(12, max(2, (u_end - u_start) // 4))
                if u_start < u_end and (not upper or u_start >= upper[-1]["end"]):
                    u_entry = {
                        "source": uid,
                        "start": u_start,
                        "end": u_end,
                        "fadeFrames": u_fade,
                    }
                    if "beatMap" in uspec:
                        u_entry["beatMap"] = uspec["beatMap"]
                    upper.append(u_entry)
            else:
                u_authored = {
                    "move": upper_name,
                    "intensity": move.get("intensity", 0.75),
                }
                if "mirror" in move:
                    u_authored["mirror"] = move["mirror"]
                sources[uid] = {
                    "authored": u_authored,
                    "beats": move["endBeat"] - move["startBeat"],
                }
                # キメ拍の中央〜後半に重ねて体幹グルーヴを保ちつつ上半身ジェスチャを見せる（end を超えない）
                seg_len = end - start
                pad = min(seg_len // 6, 8) if seg_len >= 6 else 0
                u_start = start + pad
                u_end = min(end, max(u_start + 1, end - pad))
                u_fade = min(10, max(0, (u_end - u_start) // 3))
                if u_start < u_end and (not upper or u_start >= upper[-1]["end"]):
                    upper.append({"source": uid, "start": u_start, "end": u_end, "fadeFrames": u_fade})
        if "upperPose" in move:
            pose_name = ("score-mirror-" if move.get("mirror") else "") + move[
                "upperPose"
            ]
            layers.append(
                {
                    **common,
                    "type": "poses",
                    "intensity": move.get("intensity", 0.7),
                    "keys": [{"at": start, "pose": pose_name}],
                }
            )
        hand_key = move.get("upperMove") or move["move"]
        if "hand" in move or hand_key in HANDS:
            hand = dict(move.get("hand", HANDS.get(hand_key)))
            if move.get("mirror") and hand.get("side") in ("left", "right"):
                hand["side"] = "left" if hand["side"] == "right" else "right"
            layers.append({**common, "type": "fingers", **hand})
        elif move.get("handStyle") and move.get("handStyle") != "off":
            layers.append(
                {
                    **common,
                    "type": "hand_dynamics",
                    "style": move["handStyle"],
                    "intensity": 1.0,
                }
            )
        if "gaze" in move:
            gaze = move["gaze"]
            # downは視線レイヤーのpitch対応へ変換する。
            degrees = {"left": -20, "right": 20, "down": 0}.get(gaze, 0)
            if move.get("mirror"):
                degrees = -degrees
            layer = {
                **common,
                "type": "gaze",
                "mode": "camera" if gaze == "camera" else "side",
                "degrees": degrees,
            }
            if is_clip and gaze == "camera":
                # 実ダンスの頭・ターン運動を壊さない柔らかいアイコンタクト強度に抑える
                layer["intensity"] = 0.42
            if gaze == "down":
                layer["pitchDegrees"] = 12
            layers.append(layer)
        if "expression" in move:
            expression = move["expression"]
            keys = expressions.setdefault(expression["name"], {})
            for f, value in [
                (start, 0),
                (min(end - 1, start + common["fadeFrames"]), expression["weight"]),
                (max(start, end - common["fadeFrames"]), expression["weight"]),
                (end, 0),
            ]:
                if f < frames:
                    keys[f] = value
    if cursor < frames:
        sources["rest-end"] = {
            "authored": {"move": "idle", "intensity": 0.25},
            "beats": 4,
        }
        append_base("rest-end", cursor, frames)
    foot_lock = {"floor": 0, "height": 0.055, "maxSpeed": 0.35}
    if clips:
        foot_lock = {
            "floor": 0,
            "height": 0.024,
            "maxSpeed": 0.16,
            "releaseFrames": 10,
            "groundSnap": True,
        }
    compiled = {
        "version": 1,
        "scoreSha256": digest(doc),
        "sources": sources,
        "base": base,
        "layers": layers,
        "footLock": foot_lock,
    }
    if upper:
        compiled["upper"] = upper
    if "stageCenter" in doc:
        compiled["stageCenter"] = copy.deepcopy(doc["stageCenter"])
    return compiled, expressions


def compile_score(input_path, scene_path, node, out_dir, *, bake=False):
    input_path, scene_path, out_dir = map(
        lambda p: Path(p).resolve(), (input_path, scene_path, out_dir)
    )
    require(not out_dir.exists(), "$.outDir", "新しい出力フォルダを指定してください")
    doc = load(input_path)
    scene_doc = read_json(scene_path)
    require(
        node in scene_doc["nodes"] and "model" in scene_doc["nodes"][node],
        "$.node",
        "モデルノードを指定してください",
    )
    fps, frames = scene_doc["fps"], scene_doc["frames"]
    grid = music_grid(
        doc, input_path, fps, scene_doc.get("audio", {}).get("offsetSeconds", 0)
    )
    # 曲尺より長いIRを黙って切り捨てない。最終拍と末尾の1コマ丸めだけを許す。
    require(
        beat_time(grid, doc["durationBeats"]) <= rational(frames + 1) / rational(fps),
        "$.durationBeats",
        "IRがシーンの尺を超えています",
    )
    compiled, expressions = compile_document(doc, grid, frames)
    for spec in compiled["sources"].values():
        if "phrase" in spec:
            from phrase_motion import validate as validate_phrase

            asset = input_path.parent / spec["phrase"]
            validate_phrase(read_json(asset))
            spec["phrase"] = os.path.relpath(asset, out_dir)
        elif "file" in spec:
            asset = (input_path.parent / spec["file"]).resolve()
            require(asset.exists(), "$.clips", f"外部モーション素材が見つかりません: {spec['file']}")
            spec["file"] = os.path.relpath(asset, out_dir)
    mirrored_poses = {}
    mirror_skeleton = None
    for section in doc["sections"]:
        for move in section["moves"]:
            if "upperPose" in move and move.get("mirror"):
                name = "score-mirror-" + move["upperPose"]
                source_pose = read_json(
                    Path(__file__).with_name("poses") / (move["upperPose"] + ".json")
                )
                if name + ".json" in mirrored_poses:
                    continue
                from animation import quaternion
                from choreography import Skeleton
                from gltf import Model, local_matrix
                from move_library import evaluate
                import numpy as np

                if mirror_skeleton is None:
                    mirror_skeleton = Skeleton(
                        Model(scene_path.parent / scene_doc["nodes"][node]["model"])
                    )
                    evaluate(mirror_skeleton, {"move": "idle"}, 0, 4)
                skeleton = mirror_skeleton
                axes = skeleton.authored_bind[1]
                reflection = np.diag([-1.0, 1.0, 1.0])
                mirrored = {}
                for bone, rotation in source_pose.items():
                    target_bone = (
                        "right" + bone[4:]
                        if bone.startswith("left")
                        else "left" + bone[5:]
                        if bone.startswith("right")
                        else bone
                    )
                    if bone not in skeleton.bones or target_bone not in skeleton.bones:
                        continue
                    source_axis = axes[skeleton.bones[bone]]
                    target_axis = axes[skeleton.bones[target_bone]]
                    canonical_rotation = (
                        source_axis.T
                        @ local_matrix({"rotation": rotation})[:3, :3]
                        @ source_axis
                    )
                    mirrored[target_bone] = quaternion(
                        target_axis
                        @ reflection
                        @ canonical_rotation
                        @ reflection
                        @ target_axis.T
                    ).tolist()
                mirrored_poses[name + ".json"] = mirrored
                compiled.setdefault("poseFiles", {})[name] = name + ".json"
    result = copy.deepcopy(scene_doc)
    rebase_scene(result, scene_path.parent, out_dir)
    target = result["nodes"][node]
    target.pop("clips", None)
    target["choreo"] = "dance.json"
    tempo = {k: copy.deepcopy(v) for k, v in doc["music"].items() if k != "beatsFile"}
    if "beatsFile" in doc["music"]:
        tempo.pop("bpm", None)
        tempo.pop("changes", None)
        tempo["file"] = os.path.relpath(
            input_path.parent / doc["music"]["beatsFile"], out_dir
        )
        compiled["scoreSha256"] = hashlib.sha256(
            canonical([doc, read_json(input_path.parent / doc["music"]["beatsFile"])])
        ).hexdigest()
    result.setdefault("timeline", {})["tempo"] = tempo
    for name, values in expressions.items():
        target.setdefault("expressions", {})[name] = {
            "keys": [{"frame": f, "value": v} for f, v in sorted(values.items())],
            "interpolation": "LINEAR",
        }
    out_dir.mkdir(parents=True)
    outputs = [
        out_dir / n for n in ("score.json", "dance.json", "stage.json", "compile.json")
    ]
    frozen_score = copy.deepcopy(doc)
    if "beatsFile" in frozen_score["music"]:
        frozen_score["music"]["beatsFile"] = os.path.relpath(
            input_path.parent / doc["music"]["beatsFile"], out_dir
        )
    for name, value in frozen_score.get("phrases", {}).items():
        frozen_score["phrases"][name] = os.path.relpath(
            input_path.parent / value, out_dir
        )
    for name, cspec in frozen_score.get("clips", {}).items():
        cspec["file"] = os.path.relpath(input_path.parent / cspec["file"], out_dir)
    external_clip_count = sum("file" in spec for spec in compiled["sources"].values())
    info = {
        "ok": True,
        "scoreSha256": digest(doc),
        "compiledSha256": hashlib.sha256(canonical(compiled)).hexdigest(),
        "score": str(outputs[0]),
        "choreography": str(outputs[1]),
        "scene": str(outputs[2]),
        "authoredMoves": sum(
            "authored" in spec and name.startswith("move-")
            for name, spec in compiled["sources"].items()
        ),
        "importedPhrases": sum(
            "phrase" in spec for spec in compiled["sources"].values()
        ),
        "externalClips": external_clip_count,
        "purchasedMotion": external_clip_count > 0,
    }
    contents = [frozen_score, compiled, result, info]
    outputs.extend(out_dir / filename for filename in mirrored_poses)
    contents.extend(mirrored_poses.values())
    with staged_outputs(outputs) as paths:
        for path, content in zip(paths, contents, strict=True):
            path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n")
    if bake:
        from scene import Scene

        scene = Scene(outputs[2])
        from take_tournament import ensure_bakes

        ensure_bakes(scene)
        info["bakes"] = [str(m.path) for m in scene.choreos.values()]
        scene.verify_assets()
        outputs[3].write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    return info


def physical_gate(scene):
    """master-checkと同じ接地・角速度閾値を用い、候補生成の不採用理由を記録する。"""
    from master_check import Report, configuration, motion_quality

    config = configuration()
    config["verifyDeterminism"] = False
    report = Report(scene.path, config)
    # ここは物理ゲートだけ。字幕・構図・RGBの検査は最終master-checkに委ねる。
    physical = copy.copy(scene)
    physical.overlays = None

    def inputs(frame, **kwargs):
        values = list(scene.frame_inputs(frame, **kwargs))
        values[1] = {**values[1], "subjects": []}
        return tuple(values)

    physical.frame_inputs = inputs
    motion_quality(report, physical)
    checks = [
        c
        for c in report.checks
        if c["code"]
        in (
            "foot_drift",
            "foot_ik",
            "foot_contact_coverage",
            "joint_velocity",
            "self_penetration",
        )
    ]
    return {
        "ok": all(c["status"] != "fail" for c in checks)
        and all(c["status"] == "pass" for c in checks if c["code"] != "self_penetration"),
        "checks": checks,
        "metrics": report.metrics["motion"],
        "thresholds": {
            k: config["thresholds"][k]
            for k in (
                "maxFootDriftMetres",
                "maxAngularVelocityDegPerSecond",
                "maxSelfPenetrationMetres",
            )
        },
    }
