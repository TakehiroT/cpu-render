"""人体ボーンを使った保守的な自己貫通プロキシ。衣装・三角形交差の代替ではない。"""

import numpy as np


def point_segment(point, start, end):
    delta = end - start
    length = float(delta @ delta)
    t = np.clip(float((point - start) @ delta) / length, 0, 1) if length > 1e-12 else 0
    return float(np.linalg.norm(point - start - t * delta))


def body_collisions(skeleton, worlds):
    """手首・前腕中点が胴の中心まで入る明白な貫通だけを検出する。単位m。"""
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


def collision_gate(scene):
    failed = []
    count = 0
    for frame in range(scene.frames):
        for node, motion in scene.choreos.items():
            worlds = motion.pose(frame)
            count += 1
            if body_collisions(motion.skeleton, worlds):
                failed.append({"node": node, "frame": frame})
    return {
        "ok": not failed,
        "samples": count,
        "failed": failed,
        "method": "手首・前腕中点対hips–chestカプセル。衣装・三角形交差は対象外。",
    }
