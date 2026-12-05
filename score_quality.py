"""VRM実メッシュ由来のボディプロキシによる自己貫通・モーション動態監査。"""

import numpy as np

from body_proxy import (
    body_proxy_for_model,
    measure_pose_dynamics,
    measure_self_penetration,
)


def point_segment(point, start, end):
    delta = end - start
    length = float(delta @ delta)
    t = np.clip(float((point - start) @ delta) / length, 0, 1) if length > 1e-12 else 0
    return float(np.linalg.norm(point - start - t * delta))


def body_collisions(skeleton, worlds, *, proxy=None, max_depth=0.015):
    """手首・前腕・肘の胴体・頭・脚への自己貫通を検出する。単位m。"""
    resolved_proxy = proxy if proxy is not None else getattr(skeleton, "proxy", None)
    if resolved_proxy is not None:
        res = measure_self_penetration(resolved_proxy, skeleton, worlds)
        sides = []
        for part, obstacle, depth in res["violations"]:
            if depth > max_depth:
                for token in (part, obstacle):
                    if token.startswith("left_"):
                        side = "left"
                    elif token.startswith("right_"):
                        side = "right"
                    else:
                        continue
                    if side not in sides:
                        sides.append(side)
        return sides

    bones = skeleton.bones
    if not all(b in bones for b in ("hips", "chest")):
        return []
    bottom, top = [worlds[bones[b]][:3, 3] for b in ("hips", "chest")]
    radius = float(np.linalg.norm(top - bottom)) * 0.22
    failed = []
    for side in ("left", "right"):
        wrist, elbow = side + "Hand", side + "LowerArm"
        if wrist not in bones:
            continue
        point = worlds[bones[wrist]][:3, 3]
        samples = [point]
        if elbow in bones:
            samples.append((point + worlds[bones[elbow]][:3, 3]) * 0.5)
        if any(point_segment(p, bottom, top) < radius for p in samples):
            failed.append(side)
    return failed


def collision_gate(scene, *, max_depth=0.015):
    failed = []
    count = 0
    max_observed = 0.0
    for node, motion in scene.choreos.items():
        model = scene.node_models.get(node)
        proxy = getattr(motion.skeleton, "proxy", None) or (
            body_proxy_for_model(model) if model is not None else None
        )
        for frame in range(scene.frames):
            worlds = motion.pose(frame)
            count += 1
            if proxy is not None:
                res = measure_self_penetration(proxy, motion.skeleton, worlds)
                if res["maxDepth"] > max_observed:
                    max_observed = res["maxDepth"]
                if res["maxDepth"] > max_depth:
                    worst = max(res["violations"], key=lambda v: v[2])
                    failed.append({
                        "node": node,
                        "frame": frame,
                        "depthMetres": res["maxDepth"],
                        "part": worst[0],
                        "obstacle": worst[1],
                    })
            elif body_collisions(motion.skeleton, worlds):
                failed.append({"node": node, "frame": frame})
    return {
        "ok": not failed,
        "samples": count,
        "maxDepthMetres": max_observed,
        "thresholdMetres": max_depth,
        "failed": failed,
        "method": "VRM実メッシュ由来の胴体・胸前面・頭(ヘッドホン)・太ももカプセル/球プロキシ対手首・前腕・肘。",
    }


def measure_dance_expressiveness(skeleton, worlds_seq, *, fps: float = 30.0, bpm: float = 120.0, proxy=None):
    """踊っている度合いと滑らかさ（ステップ数/小節・手先軌道長/拍・角加速度P95・腰レンジ・骨盤ロール）を計測する。"""
    from motion import rotation_basis

    dyn = measure_pose_dynamics(skeleton, worlds_seq, proxy)
    n = len(worlds_seq)
    if n < 3:
        return {
            **dyn,
            "stepsPerBar": 0.0,
            "handPathMetresPerBeat": 0.0,
            "angularAccelP95DegPerSec2": 0.0,
        }

    bones = skeleton.bones
    duration_sec = (n - 1) / max(1e-6, float(fps))
    beats = max(1e-6, duration_sec * float(bpm) / 60.0)
    bars = max(0.25, beats / 4.0)

    # ステップ数（左右足の離地→接地サイクル）
    steps = 0
    for side in ("left", "right"):
        fname = side + "Foot"
        if fname not in bones:
            continue
        ys = np.array([w[bones[fname]][1, 3] for w in worlds_seq], dtype=np.float64)
        floor_est = float(np.percentile(ys, 15))
        lifted = False
        for yi in ys:
            if not lifted and yi > floor_est + 0.055:
                lifted = True
            elif lifted and yi <= floor_est + 0.030:
                steps += 1
                lifted = False

    # 手先軌道長/拍
    hand_paths = []
    for side in ("left", "right"):
        hname = side + "Hand"
        if hname not in bones:
            continue
        pts = np.array([w[bones[hname]][:3, 3] for w in worlds_seq], dtype=np.float64)
        hand_paths.append(float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))))
    hand_path_per_beat = (float(np.mean(hand_paths)) / beats) if hand_paths else 0.0

    # 滑らかさ（主要関節の角速度のフレーム差分＝角加速度 P95。ロボット的な1コマスナップを検出）
    major = [
        bones[b]
        for b in (
            "hips", "spine", "chest", "head",
            "leftUpperArm", "leftLowerArm", "rightUpperArm", "rightLowerArm",
            "leftUpperLeg", "leftLowerLeg", "leftFoot",
            "rightUpperLeg", "rightLowerLeg", "rightFoot",
        )
        if b in bones
    ]
    accel_p95 = 0.0
    if major:
        rots = np.array(
            [[rotation_basis(skeleton.local(w, idx)) for idx in major] for w in worlds_seq],
            dtype=np.float64,
        )
        delta = np.einsum("fnij,fnjk->fnik", rots[:-1].transpose(0, 1, 3, 2), rots[1:])
        ang_vel = np.degrees(np.arccos(np.clip((np.trace(delta, axis1=2, axis2=3) - 1.0) * 0.5, -1.0, 1.0))) * float(fps)
        if len(ang_vel) >= 2:
            ang_acc = np.abs(np.diff(ang_vel, axis=0)) * float(fps)
            accel_p95 = float(np.percentile(ang_acc, 95))

    return {
        **dyn,
        "stepsPerBar": round(float(steps / bars), 3),
        "handPathMetresPerBeat": round(hand_path_per_beat, 4),
        "angularAccelP95DegPerSec2": round(accel_p95, 1),
    }


def pose_dynamics_report(scene):
    """シーン内の各振付アクターのAポーズ滞留率・腰移動レンジ・骨盤ロール・表現力/滑らかさを計測する。"""
    actors = {}
    bpm = 120.0
    tempo = scene.raw.get("timeline", {}).get("tempo", {}) if hasattr(scene, "raw") else {}
    if isinstance(tempo, dict) and isinstance(tempo.get("bpm"), (int, float)):
        bpm = float(tempo["bpm"])
    for node, motion in scene.choreos.items():
        model = scene.node_models.get(node)
        proxy = getattr(motion.skeleton, "proxy", None) or (
            body_proxy_for_model(model) if model is not None else None
        )
        worlds_seq = [motion.pose(f) for f in range(scene.frames)]
        actors[node] = measure_dance_expressiveness(
            motion.skeleton, worlds_seq, fps=float(scene.fps), bpm=bpm, proxy=proxy
        )
    return actors
