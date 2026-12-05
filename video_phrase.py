"""2〜4拍のローカル動画を姿勢・手指へ採取し、固定済みの語彙アセットにする。"""

import argparse
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from animation import quaternion
from phrase_models import DEFAULT_DIR, MODELS, models, sha
from phrase_motion import LICENSES, validate
from scene_io import read_json, require
from scene_output import staged_outputs

BODY = {}
for side, ids in [
    ("left", [11, 13, 15, 17, 19, 23, 25, 27, 29, 31]),
    ("right", [12, 14, 16, 18, 20, 24, 26, 28, 30, 32]),
]:
    shoulder, elbow, wrist, pinky, index, hip, knee, ankle, heel, toe = ids
    BODY.update(
        {
            side + "UpperArm": (shoulder, elbow),
            side + "LowerArm": (elbow, wrist),
            side + "Hand": (wrist, index),
            side + "UpperLeg": (hip, knee),
            side + "LowerLeg": (knee, ankle),
            side + "Foot": (heel, toe),
            side + "Toes": (heel, toe),
        }
    )
FINGER = {}
for finger, start in [
    ("Thumb", 1),
    ("Index", 5),
    ("Middle", 9),
    ("Ring", 13),
    ("Little", 17),
]:
    parts = (
        ("Metacarpal", "Proximal", "Distal")
        if finger == "Thumb"
        else ("Proximal", "Intermediate", "Distal")
    )
    FINGER.update(
        {finger + part: (start + i, start + i + 1) for i, part in enumerate(parts)}
    )


def probe(path):
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        check=True,
    )
    doc = json.loads(result.stdout)
    stream = next(s for s in doc["streams"] if s["codec_type"] == "video")
    width, height = int(stream["width"]), int(stream["height"])
    rotation = float(stream.get("tags", {}).get("rotate", 0))
    for side in stream.get("side_data_list", []):
        if "rotation" in side:
            rotation = float(side["rotation"])
    nearest = round(rotation / 90) * 90
    require(
        abs(rotation - nearest) < 1e-3,
        "$.video.rotation",
        "回転タグは90度単位の動画に対応しています",
    )
    if nearest % 180:
        width, height = height, width
    return width, height, float(stream.get("duration") or doc["format"]["duration"])


def video_frames(path, start, duration, fps):
    width, height, total = probe(path)
    require(
        start >= 0 and start + duration <= total + 1 / fps,
        "$.range",
        "抜粋が動画の範囲外です",
    )
    require(
        width * height <= 3840 * 2160, "$.video", "採取入力は4K以内に縮小してください"
    )
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        str(start),
        "-i",
        str(path),
        "-t",
        str(duration),
        "-an",
        "-vf",
        f"fps={fps},scale={width}:{height}",
        "-map",
        "0:v:0",
        "-frames:v",
        str(round(duration * fps)),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with (
        tempfile.TemporaryFile() as decoder_stderr,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=decoder_stderr) as process,
    ):

        def stop():
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)

        def diagnostics():
            decoder_stderr.seek(0, 2)
            size = decoder_stderr.tell()
            decoder_stderr.seek(max(0, size - 4096))
            return size, decoder_stderr.read().decode(errors="replace")

        try:
            for _ in range(round(duration * fps)):
                remaining = width * height * 3
                blocks = []
                while remaining:
                    block = process.stdout.read(remaining)
                    if not block:
                        break
                    blocks.append(block)
                    remaining -= len(block)
                if remaining:
                    stop()
                    _, message = diagnostics()
                    require(
                        False,
                        "$.video",
                        "動画のデコードでフレーム不足: " + message[-500:],
                    )
                yield (
                    np.frombuffer(b"".join(blocks), np.uint8)
                    .reshape(height, width, 3)
                    .copy()
                )
            process.stdout.close()
            process.wait(timeout=10)
            stderr_bytes, message = diagnostics()
            require(
                process.returncode == 0 and stderr_bytes == 0,
                "$.video",
                "動画のデコードに失敗しました: " + message[-500:],
            )
        finally:
            stop()


def hand_roi(points, index, width, height):
    """手首を中心にせず、前腕の先へ寄せて指先まで含む矩形を取る。"""
    wrist = np.array([points[index].x * width, points[index].y * height])
    elbow = np.array([points[index - 2].x * width, points[index - 2].y * height])
    forearm = wrist - elbow
    shoulder = math.hypot(
        (points[11].x - points[12].x) * width, (points[11].y - points[12].y) * height
    )
    center = wrist + 0.45 * forearm
    radius = max(32.0, 0.6 * shoulder, 0.55 * np.linalg.norm(forearm))
    return (
        max(0, round(center[0] - radius)),
        max(0, round(center[1] - radius)),
        min(width, round(center[0] + radius)),
        min(height, round(center[1] + radius)),
    )


def wrist_visible(point):
    visibility = getattr(point, "visibility", None)
    presence = getattr(point, "presence", None)
    return (
        visibility is not None
        and visibility >= 0.5
        and (presence is None or presence >= 0.5)
    )


def hand_candidates(result, width, height, roi=None):
    """クロップ座標を元画像へ戻してから、同じ座標系で手を照合する。"""
    candidates = []
    for screen, world, label in zip(
        result.hand_landmarks, result.hand_world_landmarks, result.handedness
    ):
        points = np.array([[v.x, v.y] for v in screen], float)
        if roi is not None:
            x0, y0, x1, y1 = roi
            points[:, 0] = (x0 + points[:, 0] * (x1 - x0)) / width
            points[:, 1] = (y0 + points[:, 1] * (y1 - y0)) / height
        candidates.append(
            {
                "screen": points.tolist(),
                "world": [[v.x, -v.y, -v.z] for v in world],
                "confidence": float(label[0].score),
                "label": label[0].category_name,
                "crop": roi is not None,
            }
        )
    return candidates


def associate_hands(candidates, points, width, height):
    """検出を重複除去し、可視の手首に距離付き一対一対応で割り当てる。"""
    from itertools import product

    scale = np.array([width, height], float)
    unique = []
    for candidate in sorted(candidates, key=lambda v: -v["confidence"]):
        screen = np.asarray(candidate["screen"]) * scale
        duplicate = False
        for old in unique:
            other = np.asarray(old["screen"]) * scale
            extent = max(
                1.0,
                min(
                    np.linalg.norm(np.ptp(screen, axis=0)),
                    np.linalg.norm(np.ptp(other, axis=0)),
                ),
            )
            if np.linalg.norm(screen[0] - other[0]) <= max(
                8.0, extent * 0.35
            ) and np.mean(np.linalg.norm(screen - other, axis=1)) <= max(
                8.0, extent * 0.6
            ):
                duplicate = True
                break
        if not duplicate:
            unique.append(candidate)
    sides = [
        (side, index)
        for side, index in (("left", 15), ("right", 16))
        if wrist_visible(points[index])
    ]
    if not sides:
        return {}
    shoulder = math.hypot(
        (points[11].x - points[12].x) * width, (points[11].y - points[12].y) * height
    )
    costs = {}
    for side, index in sides:
        wrist = np.array([points[index].x, points[index].y]) * scale
        elbow = np.array([points[index - 2].x, points[index - 2].y]) * scale
        radius = max(10.0, shoulder * 0.35, np.linalg.norm(wrist - elbow) * 0.45)
        for i, candidate in enumerate(unique):
            distance = float(
                np.linalg.norm(np.asarray(candidate["screen"])[0] * scale - wrist)
            )
            if distance <= radius:
                costs[side, i] = distance / radius + (
                    0.15 if candidate["label"].lower() != side else 0.0
                )
    best, selected = math.inf, None
    for assignment in product([None] + list(range(len(unique))), repeat=len(sides)):
        occupied = [i for i in assignment if i is not None]
        if len(occupied) != len(set(occupied)):
            continue
        total = sum(
            1.1 if i is None else costs.get((side, i), math.inf)
            for (side, _), i in zip(sides, assignment)
        )
        if total < best:
            best, selected = total, assignment
    return {side: unique[i] for (side, _), i in zip(sides, selected) if i is not None}


def infer(path, start, duration, fps, model_info):
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise ValueError(
            "採取には任意依存mediapipe>=0.10.30,<0.11が必要です。pip installを実行したPythonでこのコマンドを起動してください"
        ) from exc
    vision = mp.tasks.vision

    def options(kind):
        return mp.tasks.BaseOptions(
            model_asset_path=model_info[kind]["path"],
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        )

    pose_opt = vision.PoseLandmarkerOptions(
        base_options=options("pose"),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.25,
        min_pose_presence_confidence=0.25,
        min_tracking_confidence=0.25,
    )
    hand_opt = vision.HandLandmarkerOptions(
        base_options=options("hand"),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.2,
        min_hand_presence_confidence=0.2,
    )
    records = []
    with (
        vision.PoseLandmarker.create_from_options(pose_opt) as pose,
        vision.HandLandmarker.create_from_options(hand_opt) as hands,
    ):
        for frame, rgb in enumerate(video_frames(path, start, duration, fps)):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            p = pose.detect_for_video(image, round(frame * 1000 / fps))
            row = {"body": None, "hands": {}}
            if p.pose_world_landmarks:
                points = p.pose_landmarks[0]
                confidence = min(
                    points[i].visibility for i in (11, 12, 23, 24, 25, 26, 27, 28)
                )
                if confidence >= 0.3:
                    height, width = rgb.shape[:2]
                    row["body"] = [[v.x, -v.y, -v.z] for v in p.pose_world_landmarks[0]]
                    row["confidence"] = float(confidence)
                    row["screen"] = [[v.x, v.y, v.z, v.visibility] for v in points]
                    row["imageSize"] = [width, height]
                    row["handEligibility"] = {
                        side: wrist_visible(points[index])
                        for side, index in (("left", 15), ("right", 16))
                    }
                    candidates = hand_candidates(hands.detect(image), width, height)
                    initial = associate_hands(candidates, points, width, height)
                    # 全身映像の小さな手を、姿勢で求めた手首の周辺に拡大して再検出する。
                    height, width = rgb.shape[:2]
                    for side, index in [("left", 15), ("right", 16)]:
                        if not wrist_visible(points[index]) or side in initial:
                            continue
                        x0, y0, x1, y1 = hand_roi(points, index, width, height)
                        if x1 <= x0 or y1 <= y0:
                            continue
                        from PIL import Image

                        crop = np.asarray(
                            Image.fromarray(rgb[y0:y1, x0:x1]).resize((512, 512))
                        )
                        h = hands.detect(
                            mp.Image(
                                image_format=mp.ImageFormat.SRGB,
                                data=np.ascontiguousarray(crop),
                            )
                        )
                        candidates.extend(
                            hand_candidates(h, width, height, (x0, y0, x1, y1))
                        )
                    row["hands"] = associate_hands(candidates, points, width, height)
            records.append(row)
    return records, mp.__version__


def fill_track(values, max_gap):
    known = [i for i, v in enumerate(values) if v is not None]
    if not known:
        return None, []
    missing = []
    for i, v in enumerate(values):
        if v is None:
            missing.append(i)
    start = 0
    for i in known + [len(values)]:
        if i - start > max_gap:
            return None, missing
        start = i + 1
    result = np.empty((len(values), *np.shape(values[known[0]])), float)
    for column in np.ndindex(np.shape(values[known[0]])):
        result[(slice(None),) + column] = np.interp(
            range(len(values)), known, [np.asarray(values[k])[column] for k in known]
        )
    return result, missing


def fill_hand_track(values, max_gap=8, min_coverage=0.3, min_run=6):
    """手指トラックを補間する。連続欠測が短い場合は通常補間、長い遮蔽があっても十分な観測区間があれば近傍姿勢で補間する。"""
    count = len(values)
    known = [i for i, v in enumerate(values) if v is not None]
    observed = len(known)
    if not known:
        return None, [], "観測率50%未満または欠測9フレーム以上。未観測側はレスト姿勢を保持。"
    track, missing = fill_track(values, max_gap)
    if observed / count >= 0.5 and track is not None:
        return track, missing, None
    if observed / count < min_coverage:
        return None, missing, "観測率30%未満。未観測側はレスト姿勢を保持。"
    best_run = 0
    run = 0
    for idx, frame in enumerate(known):
        if idx == 0 or frame - known[idx - 1] - 1 <= max_gap:
            run += 1
        else:
            run = 1
        if run > best_run:
            best_run = run
    if best_run < min(min_run, count):
        return None, missing, "連続した手指観測が不足。未観測側はレスト姿勢を保持。"
    result = np.empty((count, *np.shape(values[known[0]])), float)
    for column in np.ndindex(np.shape(values[known[0]])):
        result[(slice(None),) + column] = np.interp(
            range(count), known, [np.asarray(values[k])[column] for k in known]
        )
    return result, missing, "長い遮蔽区間を近傍の手指姿勢で補間"


def smooth(values, window):
    radius = window // 2
    weights = np.arange(1, radius + 2, dtype=float)
    weights = np.concatenate((weights, weights[-2::-1]))
    weights /= sum(weights)
    padded = np.pad(
        values, ((radius, radius),) + ((0, 0),) * (values.ndim - 1), mode="edge"
    )
    return sum(weight * padded[i : i + len(values)] for i, weight in enumerate(weights))


ROOT_SCALE_PAIRS = (
    (11, 23),
    (12, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
    (11, 12),
    (23, 24),
)


def estimate_root_translation(
    records, body, initial, fps=30.0, window=5, max_offset=1.0
):
    """接地足アンカー（ゼロスリップ逆算）＋両足離地ジャンプ時のスケール比推定で水平ルート移動 [dx, 0, dz] を求める。"""
    raw_screen = [r.get("screen") for r in records]
    if not any(v is not None for v in raw_screen):
        return None
    screen, _ = fill_track(raw_screen, 3)
    if screen is None:
        return None
    screen = smooth(screen, window)
    size = next((r.get("imageSize") for r in records if r.get("imageSize")), None)
    aspect = float(size[0]) / float(size[1]) if size and size[1] > 0 else 1.0
    # 画面高さを基準とした等方2D座標（Xにアスペクト比を掛ける）
    sxy = np.stack([screen[:, :, 0] * aspect, screen[:, :, 1]], axis=-1)
    bxy = body[:, :, :2]
    num = sum(
        np.linalg.norm(sxy[:, b] - sxy[:, a], axis=-1) for a, b in ROOT_SCALE_PAIRS
    )
    den = sum(
        np.linalg.norm(bxy[:, b] - bxy[:, a], axis=-1) for a, b in ROOT_SCALE_PAIRS
    )
    valid = (num > 1e-4) & (den > 1e-4)
    if not np.all(valid):
        return None
    scale = smooth(num / den, window)
    # ジャンプ（両足とも大きく動く瞬間）用の奥行き・左右変化量
    focal = 0.85 if aspect < 1.0 else 1.15
    z_cam = focal / scale
    hip_sx = 0.5 * (sxy[:, 23, 0] + sxy[:, 24, 0])
    x_cam = (hip_sx - 0.5 * aspect) / scale
    cam_t = np.stack(
        [x_cam - x_cam[0], np.zeros_like(x_cam), z_cam[0] - z_cam], axis=-1
    )
    root_cam = np.einsum("ij,tj->ti", initial.T, cam_t)
    root_cam[:, 1] = 0.0

    # 左右それぞれの足の画面上速度（m/s）から接地重みを計算（静止足は床へアンカー固定してスケート滑りを防ぐ）
    lf2 = smooth(0.5 * (sxy[:, 29] + sxy[:, 31]), min(3, window))
    rf2 = smooth(0.5 * (sxy[:, 30] + sxy[:, 32]), min(3, window))
    lv = np.r_[0.0, np.linalg.norm(np.diff(lf2, axis=0), axis=1)] / scale * float(fps)
    rv = np.r_[0.0, np.linalg.norm(np.diff(rf2, axis=0), axis=1)] / scale * float(fps)
    cl = np.clip((0.65 - lv) / 0.40, 0.0, 1.0)
    cr = np.clip((0.65 - rv) / 0.40, 0.0, 1.0)

    # 骨盤基準の3D足位置（初期体幹座標系）
    hip_mid = 0.5 * (body[:, 23] + body[:, 24])
    lf3 = np.einsum("ij,tj->ti", initial.T, 0.5 * (body[:, 29] + body[:, 31]) - hip_mid)
    rf3 = np.einsum("ij,tj->ti", initial.T, 0.5 * (body[:, 30] + body[:, 32]) - hip_mid)

    # 原点 [0, 0, 0] 開始でフレーム差分を積分：接地時は軸足固定（ゼロスリップ）、両足離地時のみカメラ推定を加算
    root = np.zeros((len(body), 3), dtype=float)
    for t in range(1, len(body)):
        c_sum = float(cl[t] + cr[t])
        d_cam = root_cam[t] - root_cam[t - 1]
        if c_sum > 1e-4:
            dl = lf3[t] - lf3[t - 1]
            dr = rf3[t] - rf3[t - 1]
            d_kin = -(float(cl[t]) * dl + float(cr[t]) * dr) / c_sum
            d_kin[1] = 0.0
            air = max(0.0, 1.0 - c_sum)
            d_root = (1.0 - air) * d_kin + air * d_cam
        else:
            d_root = d_cam
        root[t] = root[t - 1] + d_root

    root = smooth(root, window)
    root -= root[0]
    root[:, 1] = 0.0
    root[:, 0] = np.clip(root[:, 0], -max_offset, max_offset)
    root[:, 2] = np.clip(root[:, 2], -max_offset, max_offset)
    return root


def body_basis(points):
    x = points[11] - points[12]
    x /= np.linalg.norm(x)
    y = (points[11] + points[12] - points[23] - points[24]) * 0.5
    y -= x * np.dot(x, y)
    y /= np.linalg.norm(y)
    return np.column_stack((x, y, np.cross(x, y)))


def clean(
    records,
    beats,
    fps,
    source,
    input_license,
    window=5,
    allow_no_hands=False,
    optimize=True,
):
    count = len(records)
    require(count >= 2, "$.video", "2フレーム以上必要です")
    raw = [r["body"] for r in records]
    coverage = sum(v is not None for v in raw) / count
    require(
        coverage >= 0.8,
        "$.body",
        "全身の観測が80%未満です。単独の人物を全身・正面寄りで写してください",
    )
    body, filled = fill_track(raw, 3)
    require(body is not None, "$.body", "全身の欠測が連続4フレーム以上あります")
    body_unsmoothed = body.copy()
    body = smooth(body, window)
    # MediaPipe pose_world_landmarks([x, -y, -z])は既にカメラ基準の重力鉛直座標系(+X右/+Y上/+Zカメラ向き)。
    # frame0の体幹傾き・ターン向きを基準にしてしまうと動画全体の重力と正面方向が傾くため、単位行列を基準にする。
    initial = np.eye(3)
    root_trans = estimate_root_translation(records, body, initial, fps, window)
    opt_result = None
    if optimize:
        raw_screen = [r.get("screen") for r in records]
        if any(v is not None for v in raw_screen):
            scr_filled, _ = fill_track(raw_screen, 3)
            if scr_filled is not None:
                from phrase_optimizer import optimize_bone_directions

                size = next((r.get("imageSize") for r in records if r.get("imageSize")), None)
                aspect = float(size[0]) / float(size[1]) if size and size[1] > 0 else 1.0
                observed_mask = np.array(
                    [r["body"] is not None and r.get("screen") is not None for r in records],
                    dtype=bool,
                )
                opt_result = optimize_bone_directions(
                    body_unsmoothed,
                    scr_filled,
                    aspect=aspect,
                    fps=fps,
                    observed_mask=observed_mask,
                )
    frames = []
    for idx_f, points in enumerate(body):
        bones = {
            name: (initial.T @ (points[j] - points[i])).tolist()
            for name, (i, j) in BODY.items()
        }
        # 腰中点→肩中点→頭部から体幹・首の方向も記録する（極小ベクトルは除外）
        hip_mid = 0.5 * (points[23] + points[24])
        sh_mid = 0.5 * (points[11] + points[12])
        torso_vec = initial.T @ (sh_mid - hip_mid)
        if float(np.linalg.norm(torso_vec)) > 1e-5:
            bones["spine"] = torso_vec.tolist()
            bones["chest"] = torso_vec.tolist()
        head_vec = initial.T @ (points[0] - sh_mid)
        if float(np.linalg.norm(head_vec)) > 1e-5:
            bones["neck"] = head_vec.tolist()
            bones["head"] = head_vec.tolist()
        root_rot = quaternion(initial.T @ body_basis(points)).tolist()
        if opt_result is not None:
            for b_name, b_arr in opt_result["bones"].items():
                vec = initial.T @ b_arr[idx_f]
                if float(np.linalg.norm(vec)) > 1e-5:
                    bones[b_name] = vec.tolist()
            root_rot = opt_result["rootRotations"][idx_f]
        frame_doc = {
            "bones": bones,
            "rootRotation": root_rot,
        }
        if root_trans is not None:
            frame_doc["rootTranslation"] = root_trans[idx_f].tolist()
        frames.append(frame_doc)
    hands_report = {}
    included = 0
    for side in ("left", "right"):
        values = [r["hands"].get(side, {}).get("world") for r in records]
        observed = sum(v is not None for v in values)
        known = [i for i, v in enumerate(values) if v is not None]
        track, filled_hand, reason = fill_hand_track(values, 8)
        accepted = track is not None
        hands_report[side] = {
            "observedFrames": observed,
            "coverage": observed / count,
            "included": accepted,
            "interpolatedFrames": filled_hand if accepted else [],
            "reason": reason,
        }
        if not accepted:
            continue
        included += 1
        track = smooth(track, window)
        for f, points in enumerate(track):
            nearest_pts = None

            def _safe_vec(idx_a, idx_b):
                nonlocal nearest_pts
                vec = initial.T @ (points[idx_b] - points[idx_a])
                if float(np.linalg.norm(vec)) > 1e-5:
                    return vec.tolist()
                if nearest_pts is None:
                    nk = min(known, key=lambda k: abs(k - f))
                    nearest_pts = np.asarray(values[nk], float)
                fallback = initial.T @ (nearest_pts[idx_b] - nearest_pts[idx_a])
                if float(np.linalg.norm(fallback)) > 1e-5:
                    return fallback.tolist()
                return None

            # HandLandmarker由来の手首→中指付け根・小指→人差し指付け根で掌の向き（ロール）まで記録する
            hand_fwd = _safe_vec(0, 9)
            if hand_fwd is not None:
                frames[f]["bones"][side + "Hand"] = hand_fwd
            palm_lat = _safe_vec(17, 5)
            if palm_lat is not None:
                frames[f]["bones"][side + "PalmLateral"] = palm_lat
            for bone, (i, j) in FINGER.items():
                vec = _safe_vec(i, j)
                if vec is not None:
                    frames[f]["bones"][side + bone] = vec
    require(
        allow_no_hands or included > 0,
        "$.hands",
        "継続した手指観測がありません。手が見える区間を選ぶか--allow-no-handsを明示してください",
    )
    doc = {
        "version": 1,
        "beats": beats,
        "fps": fps,
        "license": {"input": input_license, "asset": input_license},
        "source": source,
        "frames": frames,
    }
    validate(doc)
    limitations = [
        "単眼の水平移動は接地足と画面内スケールからの推定値",
        "欠測が長い手指は生成しない",
        "配布済み重みはApache-2.0だが学習元画像ごとの許諾は公開されていない",
    ]
    if opt_result is not None:
        limitations.insert(1, "最適化済み骨方向の奥行きは画面投影と固定骨長からの推定値")
    else:
        limitations.insert(1, "単眼の奥行きはMediaPipeワールド推定値")
    report = {
        "ok": True,
        "frames": count,
        "bodyCoverage": coverage,
        "interpolatedBodyFrames": filled,
        "hands": hands_report,
        "smoothingWindow": window,
        "trajectoryOptimized": opt_result is not None,
        "estimatedBoneLengths": opt_result["boneLengths"] if opt_result is not None else None,
        "limitations": limitations,
    }
    return doc, report


def pipeline_sha256(*, optimize=True):
    """採取パイプラインのコードと最適化モードを含めた再現性ハッシュを返す。"""
    h = hashlib.sha256()
    h.update(Path(__file__).read_bytes())
    h.update(Path(__file__).with_name("phrase_optimizer.py").read_bytes())
    h.update(b"optimize=1" if optimize else b"optimize=0")
    return h.hexdigest()


def capture(args):
    require(
        args.input_license in LICENSES,
        "$.inputLicense",
        "入力動画の商用利用可能なライセンスまたはユーザー所有の権利宣言が必要です",
    )
    require(
        2 <= args.beats <= 4 and args.bpm > 0 and 1 <= args.fps <= 120,
        "$.range",
        "2〜4拍・正のBPM・1〜120fpsを指定してください",
    )
    require(
        args.smooth_window in (1, 3, 5, 7, 9, 11, 13, 15),
        "$.smoothWindow",
        "平滑化窓は1〜15の奇数です",
    )
    require(not args.out.exists(), "$.out", "新しい出力ファイルを指定してください")
    model_info = models(args.models_dir)
    digest = sha(args.input)
    duration = args.beats * 60 / args.bpm
    require(
        math.isfinite(duration) and 2 <= round(duration * args.fps) <= 1440,
        "$.range",
        "採取は2〜1440フレームの短い区間にしてください",
    )
    records, version = infer(args.input, args.start, duration, args.fps, model_info)
    require(sha(args.input) == digest, "$.input", "採取中に動画が更新されました")
    use_optimize = not getattr(args, "no_optimize", False)
    source = {
        "videoSha256": digest,
        "startSeconds": args.start,
        "durationSeconds": duration,
        "sdk": "mediapipe",
        "sdkVersion": version,
        "pipelineSha256": pipeline_sha256(optimize=use_optimize),
        "models": {
            k: {n: v for n, v in m.items() if n != "path"}
            for k, m in model_info.items()
        },
    }
    doc, report = clean(
        records,
        args.beats,
        args.fps,
        source,
        args.input_license,
        args.smooth_window,
        args.allow_no_hands,
        optimize=use_optimize,
    )
    outputs = [args.out, args.out.with_suffix(".capture.json")]
    require(
        len({p.resolve() for p in outputs}) == 2
        and args.input.resolve() not in {p.resolve() for p in outputs},
        "$.out",
        "入力と出力が重複しています",
    )
    require(
        all(not path.exists() for path in outputs),
        "$.out",
        "入力保護のため全出力は新しいファイルを指定してください",
    )
    if args.landmarks_out:
        require(
            not args.landmarks_out.exists()
            and args.landmarks_out.resolve()
            not in {p.resolve() for p in outputs} | {args.input.resolve()},
            "$.landmarksOut",
            "新しい独立した出力先を指定してください",
        )
        outputs.append(args.landmarks_out)
    payloads = [doc, {**report, "source": source}]
    if args.landmarks_out:
        payloads.append(records)
    with staged_outputs(outputs) as paths:
        for p, d in zip(paths, payloads, strict=True):
            p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n")
    return {**report, "phrase": str(args.out), "sha256": sha(args.out)}


def register(args):
    from score import load, validate as validate_score

    phrase = validate(read_json(args.input))
    doc = copy.deepcopy(load(args.score))
    require(
        re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", args.name) is not None,
        "$.name",
        "英数字・ハイフン・アンダースコアの語彙名が必要です",
    )
    from move_library import MOVES

    require(
        args.name not in MOVES and args.name not in doc.get("phrases", {}),
        "$.name",
        "既存の語彙名は上書きできません",
    )
    require(not args.out.exists(), "$.out", "新しい出力ファイルを指定してください")
    original = args.score.resolve().parent
    destination = args.out.resolve().parent
    for name, value in doc.get("phrases", {}).items():
        doc["phrases"][name] = os.path.relpath(original / value, destination)
    if "beatsFile" in doc["music"]:
        doc["music"]["beatsFile"] = os.path.relpath(
            original / doc["music"]["beatsFile"], destination
        )
    doc.setdefault("phrases", {})[args.name] = os.path.relpath(
        args.input.resolve(), destination
    )
    count = 0
    if args.replace:
        for section in doc["sections"]:
            for move in section["moves"]:
                if move["move"] == args.replace:
                    move["move"] = args.name
                    count += 1
        require(count > 0, "$.replace", "置換対象の語彙がスコアにありません")
    validate_score(doc)
    with staged_outputs([args.out]) as (p,):
        p.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    return {
        "ok": True,
        "score": str(args.out),
        "name": args.name,
        "phraseSha256": sha(args.input),
        "replaced": count,
        "license": phrase["license"],
    }


def configure_parser(parser):
    sub = parser.add_subparsers(dest="phrase_command", required=True)
    p = sub.add_parser("models", help="配布物別のライセンス・GCS世代・SHAを表示/準備")
    p.add_argument("--download", action="store_true")
    p.add_argument("--models-dir", type=Path, default=DEFAULT_DIR)
    p = sub.add_parser("capture", help="ローカル動画の2〜4拍を実推定し固定アセットへ")
    p.add_argument("input", type=Path)
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--beats", type=float, default=4)
    p.add_argument("--bpm", type=float, required=True)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--input-license", required=True, choices=sorted(LICENSES))
    p.add_argument("--models-dir", type=Path, default=DEFAULT_DIR)
    p.add_argument("--smooth-window", type=int, default=5)
    p.add_argument("--allow-no-hands", action="store_true")
    p.add_argument("--no-optimize", action="store_true", help="フレーズ全体の軌跡最適化のみを無効化する（欠測補間・時間平滑化・水平移動推定は維持）")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--landmarks-out", type=Path)
    p = sub.add_parser("benchmark", help="既知3Dモーションを自前レンダ→採取してラウンドトリップ誤差を計測")
    p.add_argument("vrm", type=Path)
    p.add_argument("bvh", type=Path)
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--models-dir", type=Path, default=DEFAULT_DIR)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--no-compare", action="store_true")
    p = sub.add_parser("register", help="採取語彙をscoreへ参照登録")
    p.add_argument("input", type=Path)
    p.add_argument("--score", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--replace")
    p.add_argument("--out", type=Path, required=True)


def run(args):
    if args.phrase_command == "models":
        result = {
            "ok": True,
            "models": models(args.models_dir, download=True)
            if args.download
            else MODELS,
            "trainingDataDisclosure": "配布重みの利用条件を確認。学習元画像ごとの許諾は非公開で、再学習データの商用利用可否までは確認できない。",
        }
    elif args.phrase_command == "benchmark":
        from phrase_bench import run_roundtrip_benchmark

        result = run_roundtrip_benchmark(
            args.vrm,
            args.bvh,
            fps=args.fps,
            frames=args.frames,
            start_frame=args.start_frame,
            models_dir=args.models_dir,
            out_dir=args.out_dir,
            compare=not args.no_compare,
            no_build=bool(getattr(args, "no_build", False)),
        )
    else:
        result = {"capture": capture, "register": register}[args.phrase_command](args)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    configure_parser(p)
    raise SystemExit(run(p.parse_args()))
