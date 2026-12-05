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


def pose_dynamics_report(scene):
    """シーン内の各振付アクターのAポーズ滞留率・腰移動レンジ・骨盤ロールを計測する。"""
    actors = {}
    for node, motion in scene.choreos.items():
        model = scene.node_models.get(node)
        proxy = getattr(motion.skeleton, "proxy", None) or (
            body_proxy_for_model(model) if model is not None else None
        )
        worlds_seq = [motion.pose(f) for f in range(scene.frames)]
        actors[node] = measure_pose_dynamics(motion.skeleton, worlds_seq, proxy)
    return actors
