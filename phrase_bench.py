"""既知の3Dモーションを自前レンダラで描画→動画フレーズ採取→正解骨格と照合する閉ループ計測ベンチマーク。"""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from animation import quaternion
from gltf import local_matrix
from motion import BVH
from scene_io import read_json

EVAL_BONES = (
    "leftUpperArm",
    "leftLowerArm",
    "rightUpperArm",
    "rightLowerArm",
    "leftUpperLeg",
    "leftLowerLeg",
    "rightUpperLeg",
    "rightLowerLeg",
    "spine",
    "chest",
    "neck",
    "head",
)

UPPER_LIMBS = ("leftUpperArm", "leftLowerArm", "rightUpperArm", "rightLowerArm")
LOWER_LIMBS = ("leftUpperLeg", "leftLowerLeg", "rightUpperLeg", "rightLowerLeg")
TORSO_BONES = ("spine", "chest", "neck", "head")

BONE_PAIRS = {
    "leftUpperArm": ("leftUpperArm", "leftLowerArm"),
    "leftLowerArm": ("leftLowerArm", "leftHand"),
    "rightUpperArm": ("rightUpperArm", "rightLowerArm"),
    "rightLowerArm": ("rightLowerArm", "rightHand"),
    "leftUpperLeg": ("leftUpperLeg", "leftLowerLeg"),
    "leftLowerLeg": ("leftLowerLeg", "leftFoot"),
    "rightUpperLeg": ("rightUpperLeg", "rightLowerLeg"),
    "rightLowerLeg": ("rightLowerLeg", "rightFoot"),
}


def _unit(v):
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-8 else None


def _angle_deg(a, b):
    ua, ub = _unit(a), _unit(b)
    if ua is None or ub is None:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, float(ua @ ub)))))


def _basis_ypr_deg(rot):
    """回転行列(列が右+X, 上+Y, 前+Z)から yaw, pitch, roll (deg) を抽出する。"""
    fwd = rot[:, 2]
    right = rot[:, 0]
    up = rot[:, 1]
    yaw = math.degrees(math.atan2(float(fwd[0]), float(fwd[2])))
    pitch = math.degrees(math.asin(float(np.clip(-fwd[1], -1.0, 1.0))))
    # 前方軸まわりのロール
    roll = math.degrees(math.atan2(float(right[1]), float(up[1])))
    return yaw, pitch, roll


def _wrap_deg(d):
    return (d + 180.0) % 360.0 - 180.0


def extract_ground_truth_from_scene(scene_path, bakes_dir, node_name="actor"):
    """ベイク済みシーンの choreo.pose(f) からカメラ正面基準の正解骨格を抽出する。"""
    from scene import open_project

    sc = open_project(Path(scene_path), Path(bakes_dir))
    choreo = sc.choreos[node_name]
    sk = choreo.skeleton
    # 正面カメラ(eye=+Z -> target=0)基準では、ワールド座標(+X右, +Y上, +Zカメラ向き)が
    # MediaPipe pose_world_landmarks([x, -y, -z])の座標系と直接一致する。
    b_t = np.eye(3)

    gt_frames = []
    hip0 = None
    for f in range(sc.frames):
        worlds = choreo.pose(f)

        def _pos(bone_name):
            return worlds[sk.bones[bone_name]][:3, 3]

        bones = {}
        for name, (a, b) in BONE_PAIRS.items():
            if a in sk.bones and b in sk.bones:
                vec = b_t @ (_pos(b) - _pos(a))
                if float(np.linalg.norm(vec)) > 1e-6:
                    bones[name] = vec.tolist()

        if all(k in sk.bones for k in ("leftUpperLeg", "rightUpperLeg", "leftUpperArm", "rightUpperArm")):
            hip_mid = 0.5 * (_pos("leftUpperLeg") + _pos("rightUpperLeg"))
            sh_mid = 0.5 * (_pos("leftUpperArm") + _pos("rightUpperArm"))
            torso_vec = b_t @ (sh_mid - hip_mid)
            if float(np.linalg.norm(torso_vec)) > 1e-6:
                bones["spine"] = torso_vec.tolist()
                bones["chest"] = torso_vec.tolist()
            if "head" in sk.bones:
                head_vec = b_t @ (_pos("head") - sh_mid)
                if float(np.linalg.norm(head_vec)) > 1e-6:
                    bones["neck"] = head_vec.tolist()
                    bones["head"] = head_vec.tolist()
            x_axis = b_t @ (_pos("leftUpperArm") - _pos("rightUpperArm"))
            nx = float(np.linalg.norm(x_axis))
            y_axis = b_t @ (sh_mid - hip_mid)
            if nx > 1e-6 and float(np.linalg.norm(y_axis)) > 1e-6:
                x_axis = x_axis / nx
                y_axis = y_axis - x_axis * float(np.dot(x_axis, y_axis))
                ny = float(np.linalg.norm(y_axis))
                if ny > 1e-6:
                    y_axis = y_axis / ny
                    rot_mat = np.column_stack((x_axis, y_axis, np.cross(x_axis, y_axis)))
                else:
                    rot_mat = np.eye(3)
            else:
                rot_mat = np.eye(3)
        else:
            rot_mat = np.eye(3)

        hip_pos = b_t @ _pos("hips")
        if hip0 is None:
            hip0 = hip_pos.copy()
        root_t = hip_pos - hip0
        root_t[1] = 0.0

        gt_frames.append(
            {
                "bones": bones,
                "rootRotation": quaternion(rot_mat).tolist(),
                "rootTranslation": root_t.tolist(),
            }
        )
    return gt_frames


def _sequence_jerk_deg(frames_list, bone_names):
    """ボーン方向列の2次差分（角加速度＝ジッタ指標, deg/frame^2）平均を求める。"""
    n = len(frames_list)
    if n < 3:
        return 0.0
    jerks = []
    for b in bone_names:
        vecs = []
        for f in frames_list:
            v = f["bones"].get(b)
            u = _unit(v) if v is not None else None
            if u is None:
                vecs = []
                break
            vecs.append(u)
        if len(vecs) < 3:
            continue
        arr = np.asarray(vecs, dtype=np.float64)
        # 2次差分ベクトル長を角度(deg)へ換算
        d2 = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
        jerks.extend(np.degrees(np.linalg.norm(d2, axis=1)).tolist())
    return float(np.mean(jerks)) if jerks else 0.0


def evaluate_roundtrip(gt_frames, pred_doc):
    """正解フレーム列と採取フレーズJSONを比較し、要因別誤差レポートを返す。"""
    pred_frames = pred_doc["frames"]
    n = min(len(gt_frames), len(pred_frames))
    if n == 0:
        raise ValueError("比較可能なフレームがありません")

    per_bone = {b: [] for b in EVAL_BONES}
    depth_z_abs = []
    yaw_errs, pitch_errs, roll_errs = [], [], []
    root_x_errs, root_z_errs, root_xz_errs = [], [], []

    for i in range(n):
        gt, pr = gt_frames[i], pred_frames[i]
        for b in EVAL_BONES:
            gv = gt["bones"].get(b)
            pv = pr["bones"].get(b)
            if gv is not None and pv is not None:
                ang = _angle_deg(gv, pv)
                if ang is not None:
                    per_bone[b].append(ang)
                ug, up = _unit(gv), _unit(pv)
                if ug is not None and up is not None:
                    depth_z_abs.append(abs(float(ug[2] - up[2])))

        gr = local_matrix({"rotation": gt["rootRotation"]})[:3, :3]
        pr_mat = local_matrix({"rotation": pr["rootRotation"]})[:3, :3]
        gy, gp, g_roll = _basis_ypr_deg(gr)
        py, pp, p_roll = _basis_ypr_deg(pr_mat)
        yaw_errs.append(abs(_wrap_deg(py - gy)))
        pitch_errs.append(abs(_wrap_deg(pp - gp)))
        roll_errs.append(abs(_wrap_deg(p_roll - g_roll)))

        if "rootTranslation" in pr and "rootTranslation" in gt:
            gt_t = np.asarray(gt["rootTranslation"], dtype=np.float64)
            pr_t = np.asarray(pr["rootTranslation"], dtype=np.float64)
            dx = float(pr_t[0] - gt_t[0])
            dz = float(pr_t[2] - gt_t[2])
            root_x_errs.append(dx * dx)
            root_z_errs.append(dz * dz)
            root_xz_errs.append(dx * dx + dz * dz)

    def _mean(seq):
        return round(float(np.mean(seq)), 3) if seq else None

    all_errs = [v for vals in per_bone.values() for v in vals]
    upper_errs = [v for b in UPPER_LIMBS for v in per_bone[b]]
    lower_errs = [v for b in LOWER_LIMBS for v in per_bone[b]]
    torso_errs = [v for b in TORSO_BONES for v in per_bone[b]]

    gt_jerk = _sequence_jerk_deg(gt_frames[:n], EVAL_BONES)
    pr_jerk = _sequence_jerk_deg(pred_frames[:n], EVAL_BONES)

    return {
        "frames": n,
        "overallBoneAngleErrorDeg": _mean(all_errs),
        "upperLimbErrorDeg": _mean(upper_errs),
        "lowerLimbErrorDeg": _mean(lower_errs),
        "torsoDirectionErrorDeg": _mean(torso_errs),
        "rootYawErrorDeg": _mean(yaw_errs),
        "rootPitchErrorDeg": _mean(pitch_errs),
        "rootRollErrorDeg": _mean(roll_errs),
        "depthZComponentMae": round(float(np.mean(depth_z_abs)), 4) if depth_z_abs else None,
        "rootTranslationRmseM": round(math.sqrt(float(np.mean(root_xz_errs))), 4) if root_xz_errs else None,
        "rootXErrorRmseM": round(math.sqrt(float(np.mean(root_x_errs))), 4) if root_x_errs else None,
        "rootZErrorRmseM": round(math.sqrt(float(np.mean(root_z_errs))), 4) if root_z_errs else None,
        "predJerkDegPerF2": round(pr_jerk, 3),
        "gtJerkDegPerF2": round(gt_jerk, 3),
        "jerkRatio": round(pr_jerk / max(gt_jerk, 1e-4), 3),
        "perBoneMeanDeg": {b: _mean(vals) for b, vals in per_bone.items() if vals},
    }


def render_synthetic_dance_video(
    vrm_path,
    bvh_path,
    out_mp4,
    *,
    fps=30,
    frames=60,
    start_frame=0,
    width=540,
    height=540,
    preset="auto",
    camera_distance=3.3,
):
    """VRM + BVH を正面固定カメラで高速レンダリングし、動画MP4と完全一致の正解骨格を返す。"""
    vrm_path = Path(vrm_path).resolve()
    bvh_path = Path(bvh_path).resolve()
    out_mp4 = Path(out_mp4).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        choreo_path = td_path / "bench_choreo.json"
        scene_path = td_path / "bench_scene.json"
        bvh = BVH(bvh_path)
        src_fps = 1.0 / max(bvh.step, 1e-6)
        n_bvh = len(bvh.frames)
        first_f = max(1, int(round(start_frame * src_fps / fps)) + 1)
        last_f = min(n_bvh, max(first_f + 1, int(round((start_frame + frames) * src_fps / fps))))
        choreo_doc = {
            "version": 1,
            "sources": {
                "clip": {
                    "file": str(bvh_path),
                    "preset": preset,
                    "firstFrame": first_f,
                    "lastFrame": last_f,
                    "inPlace": True,
                }
            },
            "base": [{"source": "clip", "start": 0, "end": frames}],
        }
        choreo_path.write_text(json.dumps(choreo_doc, indent=2), encoding="utf-8")
        scene_doc = {
            "mtoon": True,
            "version": 1,
            "fps": int(fps),
            "frames": int(frames),
            "resolution": [int(width), int(height)],
            "samples": 2,
            "shading": "pixel",
            "background": [0.90, 0.92, 0.95],
            "cameras": {
                "front": {
                    "eye": [0.0, 0.95, float(camera_distance)],
                    "target": [0.0, 0.95, 0.0],
                    "fov": 38.0,
                }
            },
            "shots": [{"camera": "front", "start": 0}],
            "light": {
                "direction": [0.3, 0.7, 0.6],
                "color": [1.0, 1.0, 1.0],
                "ambient": 0.85,
                "diffuse": 0.75,
            },
            "nodes": {
                "actor": {
                    "model": str(vrm_path),
                    "choreo": str(choreo_path),
                }
            },
        }
        scene_path.write_text(json.dumps(scene_doc, indent=2), encoding="utf-8")
        cli = Path(__file__).with_name("cli.py")
        bakes_dir = td_path / ".bakes"
        for cmd in (
            [sys.executable, str(cli), "bake", str(scene_path), "--bakes", str(bakes_dir)],
            [
                sys.executable,
                str(cli),
                "render",
                str(scene_path),
                "--bakes",
                str(bakes_dir),
                "--shading",
                "pixel",
                "--out",
                str(out_mp4),
            ],
        ):
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"ベンチマーク用レンダリングに失敗しました: {proc.stderr or proc.stdout}")
        gt_frames = extract_ground_truth_from_scene(scene_path, bakes_dir, node_name="actor")
    return out_mp4, gt_frames


def run_roundtrip_benchmark(
    vrm_path,
    bvh_path,
    *,
    fps=30,
    frames=60,
    start_frame=0,
    models_dir=None,
    out_dir=None,
    compare=True,
    width=540,
    height=540,
):
    """自前レンダラ→MediaPipe採取→正解比較の完全ラウンドトリップベンチマークを実行する。"""
    from phrase_models import DEFAULT_DIR, models as phrase_models
    from scene_io import require
    from video_phrase import clean, infer, sha

    require(
        2 <= int(frames) <= 1440 and 1 <= int(fps) <= 120 and int(start_frame) >= 0,
        "$.range",
        "ベンチマークは2〜1440フレーム・1〜120fps・開始フレーム0以上で指定してください",
    )
    require(
        int(width) >= 64 and int(height) >= 64 and int(width) * int(height) <= 3840 * 2160,
        "$.resolution",
        "ベンチマーク解像度は64px以上・4K以内で指定してください",
    )

    work_ctx = tempfile.TemporaryDirectory() if out_dir is None else None
    work_dir = Path(work_ctx.name) if work_ctx is not None else Path(out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        mp4_path = work_dir / f"{Path(bvh_path).stem}_synth.mp4"
        mp4_path, gt_frames = render_synthetic_dance_video(
            vrm_path,
            bvh_path,
            mp4_path,
            fps=fps,
            frames=frames,
            start_frame=start_frame,
            width=width,
            height=height,
        )
        m_info = phrase_models(models_dir or DEFAULT_DIR)
        duration = frames / float(fps)
        records, version = infer(mp4_path, 0.0, duration, int(fps), m_info)
        source = {
            "videoSha256": sha(mp4_path),
            "startSeconds": 0.0,
            "durationSeconds": duration,
            "sdk": "mediapipe",
            "sdkVersion": version,
            "pipelineSha256": sha(Path(__file__).with_name("video_phrase.py")),
            "models": {
                k: {n: v for n, v in m.items() if n != "path"}
                for k, m in m_info.items()
            },
        }
        beats = max(2.0, min(4.0, duration * 2.0))
        res = {
            "ok": True,
            "vrm": str(vrm_path),
            "bvh": str(bvh_path),
            "frames": frames,
            "fps": fps,
        }
        if compare:
            raw_doc, raw_rep = clean(
                records, beats, int(fps), source, "LicenseRef-User-Owned",
                window=5, allow_no_hands=True, optimize=False,
            )
            opt_doc, opt_rep = clean(
                records, beats, int(fps), source, "LicenseRef-User-Owned",
                window=5, allow_no_hands=True, optimize=True,
            )
            res["baseline"] = evaluate_roundtrip(gt_frames, raw_doc)
            res["optimized"] = evaluate_roundtrip(gt_frames, opt_doc)
            res["delta"] = {
                k: round(res["optimized"][k] - res["baseline"][k], 4)
                for k in (
                    "overallBoneAngleErrorDeg",
                    "upperLimbErrorDeg",
                    "lowerLimbErrorDeg",
                    "torsoDirectionErrorDeg",
                    "rootYawErrorDeg",
                    "rootPitchErrorDeg",
                    "rootRollErrorDeg",
                    "depthZComponentMae",
                    "predJerkDegPerF2",
                )
                if res["baseline"].get(k) is not None and res["optimized"].get(k) is not None
            }
        else:
            opt_doc, _ = clean(
                records, beats, int(fps), source, "LicenseRef-User-Owned",
                window=5, allow_no_hands=True, optimize=True,
            )
            res["optimized"] = evaluate_roundtrip(gt_frames, opt_doc)
        if out_dir is not None:
            (work_dir / "records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
            (work_dir / "report.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return res
    finally:
        if work_ctx is not None:
            work_ctx.cleanup()
