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


def _rotvec_deg(delta_mat: np.ndarray) -> np.ndarray:
    """回転行列配列 (..., 3, 3) を方向付き回転ベクトル（度）へ変換する。"""
    trace = np.trace(delta_mat, axis1=-2, axis2=-1)
    cos_t = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    theta = np.arccos(cos_t)
    sin_t = np.sin(theta)
    skew = np.stack(
        (
            delta_mat[..., 2, 1] - delta_mat[..., 1, 2],
            delta_mat[..., 0, 2] - delta_mat[..., 2, 0],
            delta_mat[..., 1, 0] - delta_mat[..., 0, 1],
        ),
        axis=-1,
    ) * 0.5
    safe_sin = np.where(sin_t > 1e-6, sin_t, 1.0)
    factor = np.where(sin_t > 1e-6, theta / safe_sin, 1.0)
    return np.degrees(skew * factor[..., None])


def measure_dance_expressiveness(
    skeleton,
    worlds_seq,
    *,
    fps: float = 30.0,
    bpm: float = 120.0,
    beats_per_bar: float = 4.0,
    frame_indices=None,
    proxy=None,
):
    """踊っている度合いと滑らかさ（ステップ数/小節・手先軌道長/拍・方向付き角加速度P95・腰レンジ・骨盤ロール）を計測する。"""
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
    # 不連続なSequence区間境界を検出し、連続フレーム間のみ時間微分・軌道を積算する
    if frame_indices is not None and len(frame_indices) == n:
        contiguous = np.array(
            [frame_indices[i + 1] == frame_indices[i] + 1 for i in range(n - 1)],
            dtype=bool,
        )
    else:
        contiguous = np.ones(n - 1, dtype=bool)
    contig_steps = int(np.sum(contiguous))
    if contig_steps < 1:
        return {
            **dyn,
            "stepsPerBar": 0.0,
            "handPathMetresPerBeat": 0.0,
            "angularAccelP95DegPerSec2": 0.0,
        }

    duration_sec = contig_steps / max(1e-6, float(fps))
    beats = max(1e-6, duration_sec * float(bpm) / 60.0)
    bars = max(0.25, beats / max(1.0, float(beats_per_bar)))

    # ステップ数（左右足の離地→接地サイクル、不連続境界で状態リセット）
    steps = 0
    for side in ("left", "right"):
        fname = side + "Foot"
        if fname not in bones:
            continue
        ys = np.array([w[bones[fname]][1, 3] for w in worlds_seq], dtype=np.float64)
        floor_est = float(np.percentile(ys, 15))
        lifted = False
        for i, yi in enumerate(ys):
            if i > 0 and not contiguous[i - 1]:
                lifted = False
            if not lifted and yi > floor_est + 0.055:
                lifted = True
            elif lifted and yi <= floor_est + 0.030:
                steps += 1
                lifted = False

    # 手先軌道長/拍（連続ステップのみ加算）
    hand_paths = []
    for side in ("left", "right"):
        hname = side + "Hand"
        if hname not in bones:
            continue
        pts = np.array([w[bones[hname]][:3, 3] for w in worlds_seq], dtype=np.float64)
        diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        hand_paths.append(float(np.sum(diffs[contiguous])))
    hand_path_per_beat = (float(np.mean(hand_paths)) / beats) if hand_paths else 0.0

    # 滑らかさ（方向付き回転ベクトル速度の差分＝角加速度ノルム P95。反転振動も正確に捉える）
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
        ang_vel_vec = _rotvec_deg(delta) * float(fps)  # (n-1, M, 3)
        if len(ang_vel_vec) >= 2:
            valid_acc = contiguous[:-1] & contiguous[1:]
            if np.any(valid_acc):
                ang_acc = np.linalg.norm(np.diff(ang_vel_vec, axis=0), axis=-1) * float(fps)
                accel_p95 = float(np.percentile(ang_acc[valid_acc], 95))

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
    bpb = 4.0
    doc = getattr(scene, "doc", None) or {}
    tempo = doc.get("timeline", {}).get("tempo", {}) if isinstance(doc, dict) else {}
    if isinstance(tempo, dict):
        if isinstance(tempo.get("bpm"), (int, float)):
            bpm = float(tempo["bpm"])
        if isinstance(tempo.get("beatsPerBar"), (int, float)):
            bpb = float(tempo["beatsPerBar"])
    for node, motion in scene.choreos.items():
        model = scene.node_models.get(node)
        proxy = getattr(motion.skeleton, "proxy", None) or (
            body_proxy_for_model(model) if model is not None else None
        )
        worlds_seq = [motion.pose(f) for f in range(scene.frames)]
        actors[node] = measure_dance_expressiveness(
            motion.skeleton,
            worlds_seq,
            fps=float(scene.fps),
            bpm=bpm,
            beats_per_bar=bpb,
            proxy=proxy,
        )
    return actors
