"""踊りの計測、瞳の可視性判定、自作ラスタライザのカメラ制御。"""

import numpy as np

from camera_motion import move
from scene_draw import camera_matrix, look_basis
from render import Raster, camera
from shot_editor import ask_editor, motion_windows


def motion_track(model, rig, poses, yaw):
    bones = model.doc["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]
    eye_ids = [bones[name]["node"] for name in ("leftEye", "rightEye")]
    head_id = rig.nodes["head"]
    forward_local = np.linalg.solve(model.world[head_id][:3, :3], [0, 0, 1])
    direction = view_direction(yaw)
    track = []
    for worlds in poses:
        head = worlds[head_id]
        facing = head[:3, :3] @ forward_local
        facing /= np.linalg.norm(facing)
        hips = worlds[rig.nodes["hips"]][:3, 3]
        limbs = np.array(
            [
                worlds[rig.nodes[k]][:3, 3]
                for k in ("leftHand", "rightHand", "leftFoot", "rightFoot")
            ]
        )
        eyes = np.mean([worlds[i][:3, 3] for i in eye_ids], axis=0)
        track.append(
            {
                "hips": hips,
                "limbs": limbs - hips,
                "feet_z": limbs[2:, 1],
                "facing": float(direction @ facing),
                "face_direction": facing,
                "eyes": eyes,
            }
        )
    return track


def view_direction(yaw):
    angle = np.deg2rad(yaw)
    return np.array([np.sin(angle), 0, np.cos(angle)])


def minimum_iris_samples(raster, ranges):
    pixels = []
    for a, b in ranges:
        pixels.append(np.count_nonzero((raster.ids >= a) & (raster.ids < b)))
    return int(min(pixels)) if len(pixels) == 2 else 0


def eye_visibility(raster, ranges):
    # プローブは縦200px・顔画角。両方の虹彩が面積を持つ方向だけを残す。
    return min(1.0, minimum_iris_samples(raster, ranges) / 24.0)


def iris_nodes(model):
    return {
        i
        for i in model.world
        if model.doc["nodes"][i].get("name")
        in ("Donor_V87_Iris_TS1_L", "Donor_V87_Iris_TS1_R")
    }


def measure_views(model, poses, track, windows, yaw, aspect, draw):
    eyes = iris_nodes(model)
    if len(eyes) != 2:
        raise ValueError("顔の可視性確認に必要なSophiaの虹彩メッシュがありません")
    for w in windows:
        start, end = w["start"], w["end"]
        w["views"] = {}
        facing = np.array([r["face_direction"] for r in track[start:end]])
        candidates = {}
        for angle in (0, -35, 35):
            score = float((facing @ view_direction(yaw + angle)).min())
            if score >= 0.58:
                candidates[angle] = {"facing": round(score, 3), "visibility": 1.0}
        for i in sorted({start + (end - start - 1) * k // 2 for k in (0, 1, 2)}):
            if not candidates:
                break
            batches = list(model.primitives(poses[i]))
            bounds = np.array(
                [
                    point
                    for batch in batches
                    for point in (batch[0].min(axis=0), batch[0].max(axis=0))
                ]
            )
            for angle in list(candidates):
                raster = Raster(max(2, round(200 * aspect)), 200)
                mvp = camera(
                    bounds,
                    track[i]["eyes"],
                    aspect,
                    yaw + angle,
                    False,
                    vertical_span=max(0.43, 0.34 / aspect),
                )
                ranges = draw(raster, batches, mvp, eyes)
                visible = eye_visibility(raster, ranges)
                if visible < 0.6:
                    del candidates[angle]
                else:
                    candidates[angle]["visibility"] = min(
                        candidates[angle]["visibility"], round(visible, 3)
                    )
        w["views"] = {str(k): v for k, v in candidates.items()}
        w["face_ok"] = bool(candidates)


def smooth_target(points, radius, limit):
    output = []
    for i, p in enumerate(points):
        offsets = np.arange(max(-i, -radius), min(len(points) - 1 - i, radius) + 1)
        avg = np.average(points[i + offsets], axis=0, weights=radius + 1 - abs(offsets))
        drift = avg - p
        output.append(p + drift * min(1.0, limit / max(np.linalg.norm(drift), 1e-12)))
    return output


def full_body_cameras(boxes, step, aspect, yaw):
    # 上下方向はステップの高低を残す。大きな水平移動だけを追う。
    centers = (boxes.min(axis=1) + boxes.max(axis=1)) / 2
    centers[:, 1] = (boxes[:, :, 1].min() + boxes[:, :, 1].max()) / 2
    if np.linalg.norm(np.ptp(centers, axis=0)) < 0.30:
        centers[:] = np.mean(centers, axis=0)
    else:
        centers = np.array(smooth_target(centers, max(1, round(0.28 / step)), 0.14))
    relative = (boxes - centers[:, None, :]).reshape(-1, 3)
    projection = camera(relative, np.zeros(3), aspect, yaw, False)
    matrices = []
    for center in centers:
        view = projection.copy()
        view[:, 3] -= projection[:, :3] @ center
        matrices.append(view)
    return matrices


def direct(model, rig, poses, offsets, corners, step, yaw, aspect, draw, edit=None):
    track = motion_track(model, rig, poses, yaw)
    if edit is None:
        windows = motion_windows(track, step)
        measure_views(model, poses, track, windows, yaw, aspect, draw)
        shots, models = ask_editor(windows, step)
    else:
        shots, models = edit
    cameras = []
    for shot in shots:
        a, b = shot["start"], shot["end"]
        if shot["size"] == "バストアップ" and (edit is None or "yaw_offset_deg" not in shot):
            facing = np.mean([t["face_direction"] for t in track[a:b]], axis=0)
            shot["yaw_offset_deg"] = max(
                (0, -35, 35),
                key=lambda d: facing @ view_direction(yaw + d) - 0.08 * bool(d),
            )
        angle = yaw + shot.setdefault("yaw_offset_deg", 0)
        if shot["size"] == "全身":
            cameras.extend(full_body_cameras(corners[a:b], step, aspect, angle))
        else:
            close = shot["size"] == "顔アップ"
            points = np.array([t["eyes"] for t in track[a:b]])
            points[:, 1] += np.asarray(offsets[a:b]) + (0.003 if close else -0.14)
            targets = smooth_target(
                points, max(1, round(0.13 / step)), 0.025 if close else 0.045
            )
            span = max(0.43, 0.34 / aspect) if close else max(0.79, 0.53 / aspect)
            cameras.extend(
                camera(box, target, aspect, angle, False, vertical_span=span)
                for box, target in zip(corners[a:b], targets)
            )
        if "motion" in shot:
            # 編集済みテイクの従来の行列は、そのショットに演出がある場合だけ差し替える。
            for i, matrix in enumerate(cameras[-(b-a):]):
                box = np.asarray(corners[a+i])
                axes = matrix[[0,1,3],:3]
                eye = np.linalg.solve(axes,-matrix[[0,1,3],3])
                forward = matrix[3,:3]
                subject = (box.min(axis=0)+box.max(axis=0))/2 if shot["size"]=="全身" else targets[i]
                target = eye + forward*np.dot(subject-eye,forward)
                eye,target,fov = move(eye,target,24.,shot["motion"],i/max(1,b-a-1))
                basis = look_basis(eye-target)
                coords = (box-target) @ basis.T
                distance = np.linalg.norm(eye-target)
                if shot["size"]=="全身":
                    tan = np.tan(np.deg2rad(fov)/2)
                    fit = np.maximum(abs(coords[:,0])/(tan*aspect),abs(coords[:,1])/tan)
                    distance = max(distance,float(np.max(coords[:,2]+1.06*fit)))
                    eye = target+distance*basis[2]
                depths = distance-coords[:,2]
                near = max(.001,float(depths.min())*.8)
                far = max(near+.01,float(depths.max())*1.2)
                cameras[a+i] = camera_matrix(eye,target,fov,aspect,near,far)
    return cameras, shots, models
