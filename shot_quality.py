"""出力RGBの白飛びと、現在の姿勢から投影した顔の露出・見切れを検査する。"""

import json

import numpy as np
from PIL import Image, ImageDraw

from diagnostics import Frame, protect, stable_id, target_scene
from scene import open_project
from scene_output import staged_outputs


def area(poly):
    if len(poly) < 3:
        return 0.0
    p = np.asarray(poly)
    return (
        abs(
            float(
                np.dot(p[:, 0], np.roll(p[:, 1], 1))
                - np.dot(p[:, 1], np.roll(p[:, 0], 1))
            )
        )
        / 2
    )


def clip(poly, distance):
    result = []
    for a, b in zip(poly, [*poly[1:], *poly[:1]]):
        da, db = distance(a), distance(b)
        if (da >= 0) != (db >= 0):
            result.append(a + (b - a) * da / (da - db))
        if db >= 0:
            result.append(b)
    return result


def face_quad(model, world, pose):
    ext = model.doc.get("extensions", {})
    bones = {
        k: v["node"]
        for k, v in ext.get("VRMC_vrm", {})
        .get("humanoid", {})
        .get("humanBones", {})
        .items()
    }
    if not bones:
        bones = {
            v["bone"]: v["node"]
            for v in ext.get("VRM", {}).get("humanoid", {}).get("humanBones", [])
        }
    if "head" not in bones:
        return None
    head = world @ pose[bones["head"]]
    up = head[:3, 1] / max(np.linalg.norm(head[:3, 1]), 1e-12)
    if "leftEye" in bones and "rightEye" in bones:
        left, right = [(world @ pose[bones[k]])[:3, 3] for k in ("leftEye", "rightEye")]
        eyes = (left + right) * 0.5
        horizontal = left - right
    else:
        horizontal = np.zeros(3)
    if np.linalg.norm(horizontal) < 1e-5:
        length = (
            np.linalg.norm(head[:3, 3] - (world @ pose[bones["neck"]])[:3, 3])
            if "neck" in bones
            else 0.12 * np.linalg.norm(head[:3, 1])
        )
        scale = max(0.65 * length, 1e-5)
        horizontal = head[:3, 0] * scale / max(np.linalg.norm(head[:3, 0]), 1e-12)
        eyes = head[:3, 3] + up * scale
    vertical = up * np.linalg.norm(horizontal)
    return np.array(
        [
            eyes + x * horizontal + y * vertical
            for x, y in [(-1.2, 1.05), (1.2, 1.05), (1.2, -1.35), (-1.2, -1.35)]
        ]
    )


def face_stats(f, key, quad):
    s = f.scene
    homogeneous = np.column_stack((quad, np.ones(4))) @ f.mvp.T

    def project(poly):
        return [
            np.array(
                [
                    (point[0] / point[3] + 1) * s.w / 2,
                    (1 - point[1] / point[3]) * s.h / 2,
                ]
            )
            for point in poly
        ]

    poly = clip(list(homogeneous), lambda p: p[3] - 1e-6)
    total = area(project(poly))
    # 本番と同じ同次クリップ空間で近面と遠面を切った後、画面内の面積を測る。
    poly = clip(poly, lambda p: p[3] + p[2])
    poly = clip(poly, lambda p: p[3] - p[2])
    clipped = project(poly)
    for axis, sign, edge in [(0, 1, 0), (0, -1, s.w), (1, 1, 0), (1, -1, s.h)]:
        clipped = clip(clipped, lambda p: sign * (p[axis] - edge))
    fraction = min(1.0, area(clipped) / total) if total > 1e-9 else 0.0
    mask = Image.new("1", (s.w, s.h))
    if len(clipped) >= 3:
        ImageDraw.Draw(mask).polygon([tuple(p) for p in clipped], fill=1)
    selection = np.asarray(mask) & (f.channels["objectId"] == stable_id(["node", key]))
    rgb = f.rgb[selection]
    exposure = None
    if len(rgb):
        gamma = rgb.astype(float) / 255.0
        linear = np.where(
            gamma <= 0.04045, gamma / 12.92, ((gamma + 0.055) / 1.055) ** 2.4
        )
        exposure = float(np.mean(linear @ np.array([0.2126, 0.7152, 0.0722])))
    return {
        "node": key,
        "insideFraction": fraction,
        "pixels": len(rgb),
        "meanLinearLuma": exposure,
        "whiteFraction": float(np.mean(np.all(rgb >= 250, axis=1)))
        if len(rgb)
        else None,
    }


def measure(scene, index):
    f = Frame(scene, index)
    _, shot, cam, transforms, visible, active, _, _ = scene.frame_inputs(index)
    findings = []
    white = float(np.mean(np.all(f.rgb >= 250, axis=2)))
    if white > 0.05:
        findings.append({"code": "highlightClipping", "node": None})
    faces = []
    subjects = set(shot.get("subjects", []))
    for key in scene.order:
        if scene.nodes[key].get("parent") in subjects:
            subjects.add(key)
    for key, model in scene.node_models.items():
        if not visible[key] or (subjects and key not in subjects):
            continue
        world = transforms[key].copy()
        _, pose, offset = scene.actor(
            key,
            active[key],
            scene.expression_inputs(key, index, cam),
            world=world,
            frame=index,
        )
        world[:3, 3] += world[:3, 1] * offset
        quad = face_quad(model, world, pose)
        if quad is None:
            continue
        face = face_stats(f, key, quad)
        faces.append(face)
        if face["insideFraction"] < 0.95:
            findings.append({"code": "faceClipped", "node": key})
        if face["pixels"] >= 16:
            if face["whiteFraction"] > 0.1:
                findings.append({"code": "faceOverexposed", "node": key})
            if face["meanLinearLuma"] < 0.025:
                findings.append({"code": "faceUnderexposed", "node": key})
    return {
        "frame": index,
        "camera": shot["camera"],
        "whiteFraction": white,
        "faces": faces,
        "findings": findings,
    }


def run(path, out, frames=None, bakes=None):
    project = open_project(path, bakes)
    protect(project, [out])
    indices = sorted(set(frames)) if frames else range(project.frames)
    results = []
    for i in indices:
        info = measure(*target_scene(project, i))
        results.append(info | {"frame": i})
    count = sum(len(r["findings"]) for r in results)
    report = {
        "kind": "quality",
        "ok": count == 0,
        "findingCount": count,
        "frames": results,
    }
    data = json.dumps(report, ensure_ascii=False, allow_nan=False)
    with staged_outputs([out]) as dest:
        dest[0].write_text(data + "\n")
    print(data)
    return count
