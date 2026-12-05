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

# 重複ベクトル(spine=chest, neck=head)を二重計上しない独立10ボーン構成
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
    "head",
)

UPPER_LIMBS = ("leftUpperArm", "leftLowerArm", "rightUpperArm", "rightLowerArm")
LOWER_LIMBS = ("leftUpperLeg", "leftLowerLeg", "rightUpperLeg", "rightLowerLeg")
TORSO_BONES = ("spine",)
HEAD_BONES = ("head",)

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


def _camera_view_basis(cam):
    """シーンカメラの eye/target/up から MediaPipe カメラ基準(+X右, +Y上, +Zカメラ向き)の回転行列を求める。"""
    eye = np.asarray(cam["eye"], dtype=np.float64)
    target = np.asarray(cam["target"], dtype=np.float64)
    up_hint = np.asarray(cam.get("up", [0.0, 1.0, 0.0]), dtype=np.float64)
    z_axis = eye - target  # カメラ向き (+Z)
    zn = float(np.linalg.norm(z_axis))
    if zn < 1e-8:
        return np.eye(3)
    z_axis /= zn
    x_axis = np.cross(up_hint, z_axis)
    xn = float(np.linalg.norm(x_axis))
    if xn < 1e-8:
        return np.eye(3)
    x_axis /= xn
    y_axis = np.cross(z_axis, x_axis)
    # ワールドベクトル v に対し v_cam = basis @ v
    return np.vstack((x_axis, y_axis, z_axis))


def extract_ground_truth_from_scene(scene_path, bakes_dir, node_name="actor"):
    """ベイク済みシーンの choreo.pose(f) と実際のカメラ・ノード変換からカメラ基準の正解骨格を抽出する。"""
    from scene import open_project

    sc = open_project(Path(scene_path), Path(bakes_dir))
    choreo = sc.choreos[node_name]
    sk = choreo.skeleton

    gt_frames = []
    hip0 = None
    for f in range(sc.frames):
        _, _, cam, transforms, *_ = sc.frame_inputs(f, with_motion=False)
        node_world = transforms[node_name]
        b_t = _camera_view_basis(cam)
        worlds = choreo.pose(f)

        def _pos(bone_name):
            w_pos = (node_world @ worlds[sk.bones[bone_name]])[:3, 3]
            return w_pos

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
                # 頭ボーン原点(頭蓋底)から頭部ローカル上方向へ約8cmオフセットした頭蓋中心(耳中点相当)
                head_mat = node_world @ worlds[sk.bones["head"]]
                head_up = head_mat[:3, 1]
                hu_n = float(np.linalg.norm(head_up))
                head_center = head_mat[:3, 3] + (head_up / hu_n * 0.08 if hu_n > 1e-6 else np.zeros(3))
                head_vec = b_t @ (head_center - sh_mid)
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
    """ボーン方向列の隣接コマ間角変位の変化（角加速度, deg/frame^2）平均を求める。定速回転時は0になる。"""
    n = len(frames_list)
    if n < 3:
        return 0.0
    accels = []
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
        dots = np.clip(np.einsum("ij,ij->i", arr[:-1], arr[1:]), -1.0, 1.0)
        step_deg = np.degrees(np.arccos(dots))
        accels.extend(np.abs(np.diff(step_deg)).tolist())
    return float(np.mean(accels)) if accels else 0.0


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
    head_errs = [v for b in HEAD_BONES for v in per_bone[b]]

    gt_jerk = _sequence_jerk_deg(gt_frames[:n], EVAL_BONES)
    pr_jerk = _sequence_jerk_deg(pred_frames[:n], EVAL_BONES)

    return {
        "frames": n,
        "overallBoneAngleErrorDeg": _mean(all_errs),
        "upperLimbErrorDeg": _mean(upper_errs),
        "lowerLimbErrorDeg": _mean(lower_errs),
        "torsoDirectionErrorDeg": _mean(torso_errs),
        "headDirectionErrorDeg": _mean(head_errs),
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
    no_build=False,
):
    """VRM + BVH を正面固定カメラで高速レンダリングし、動画MP4と完全一致の正解骨格を返す。"""
    from scene_io import require

    vrm_path = Path(vrm_path).resolve()
    bvh_path = Path(bvh_path).resolve()
    out_mp4 = Path(out_mp4).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    bvh = BVH(bvh_path)
    src_fps = 1.0 / max(bvh.step, 1e-6)
    n_bvh = len(bvh.frames)
    # 出力コマ i (0..frames-1) が (start_frame + i) / fps 秒の BVH 時刻を厳密に参照する。
    # Choreography.sampled は i 番目コマで進捗 u = i / frames を区間 [firstFrame-1, lastFrame-1] へ掛けるため、
    # last_f = first_f + round(frames * src_fps / fps) とし、素材長内に収まることを描画前に1箇所で検証する。
    first_f = int(round(start_frame * src_fps / float(fps))) + 1
    span_excl = max(1, int(round(frames * src_fps / float(fps))))
    last_f = first_f + span_excl
    require(
        1 <= first_f < last_f <= n_bvh,
        "$.range",
        f"要求区間(BVH {first_f}..{last_f} / 素材長 {n_bvh}フレーム @ {src_fps:.2f}fps)がBVH素材尺を超えています",
    )

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        choreo_path = td_path / "bench_choreo.json"
        scene_path = td_path / "bench_scene.json"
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
        prefix = [sys.executable, str(cli)]
        if no_build:
            prefix.append("--no-build")
        for cmd in (
            [*prefix, "bake", str(scene_path), "--bakes", str(bakes_dir)],
            [
                *prefix,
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
    no_build=False,
):
    """自前レンダラ→MediaPipe採取→正解比較の完全ラウンドトリップベンチマークを実行する。"""
    from phrase_models import DEFAULT_DIR, models as phrase_models
    from scene_io import require
    from video_phrase import clean, infer, pipeline_sha256, sha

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

    out_root = Path(out_dir).resolve() if out_dir is not None else None
    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)

    # 描画・採取・評価・出力生成のすべてを実行専用の一時ディレクトリで完結させ、
    # 並行実行の競合や途中失敗による部分出力・既存上書きを完全に防ぐ。
    stem = Path(bvh_path).stem
    with tempfile.TemporaryDirectory(
        dir=str(out_root) if out_root is not None else None,
        prefix=f".staging_{stem}_",
    ) as stage_str:
        stage_dir = Path(stage_str)
        mp4_path = stage_dir / f"{stem}_synth.mp4"
        mp4_path, gt_frames = render_synthetic_dance_video(
            vrm_path,
            bvh_path,
            mp4_path,
            fps=fps,
            frames=frames,
            start_frame=start_frame,
            width=width,
            height=height,
            no_build=no_build,
        )
        m_info = phrase_models(models_dir or DEFAULT_DIR)
        duration = frames / float(fps)
        records, version = infer(mp4_path, 0.0, duration, int(fps), m_info)
        base_source = {
            "videoSha256": sha(mp4_path),
            "startSeconds": 0.0,
            "durationSeconds": duration,
            "sdk": "mediapipe",
            "sdkVersion": version,
            "pipelineSha256": pipeline_sha256(optimize=False),
            "models": {
                k: {n: v for n, v in m.items() if n != "path"}
                for k, m in m_info.items()
            },
        }
        opt_source = {**base_source, "pipelineSha256": pipeline_sha256(optimize=True)}
        beats = max(2.0, min(4.0, duration * 2.0))
        res = {
            "ok": True,
            "vrm": str(vrm_path),
            "bvh": str(bvh_path),
            "frames": frames,
            "fps": fps,
            "inPlaceGroundTruth": True,
        }
        if compare:
            raw_doc, _ = clean(
                records, beats, int(fps), base_source, "LicenseRef-User-Owned",
                window=5, allow_no_hands=True, optimize=False,
            )
            opt_doc, opt_rep = clean(
                records, beats, int(fps), opt_source, "LicenseRef-User-Owned",
                window=5, allow_no_hands=True, optimize=True,
            )
            require(
                bool(opt_rep.get("trajectoryOptimized")),
                "$.optimize",
                "軌跡最適化が実行されませんでした（画面座標の欠測またはスケール推定不可）",
            )
            res["trajectoryOptimized"] = True
            res["baseline"] = evaluate_roundtrip(gt_frames, raw_doc)
            res["optimized"] = evaluate_roundtrip(gt_frames, opt_doc)
            res["delta"] = {
                k: round(res["optimized"][k] - res["baseline"][k], 4)
                for k in (
                    "overallBoneAngleErrorDeg",
                    "upperLimbErrorDeg",
                    "lowerLimbErrorDeg",
                    "torsoDirectionErrorDeg",
                    "headDirectionErrorDeg",
                    "rootYawErrorDeg",
                    "rootPitchErrorDeg",
                    "rootRollErrorDeg",
                    "depthZComponentMae",
                    "predJerkDegPerF2",
                )
                if res["baseline"].get(k) is not None and res["optimized"].get(k) is not None
            }
        else:
            opt_doc, opt_rep = clean(
                records, beats, int(fps), opt_source, "LicenseRef-User-Owned",
                window=5, allow_no_hands=True, optimize=True,
            )
            require(
                bool(opt_rep.get("trajectoryOptimized")),
                "$.optimize",
                "軌跡最適化が実行されませんでした（画面座標の欠測またはスケール推定不可）",
            )
            res["trajectoryOptimized"] = True
            res["optimized"] = evaluate_roundtrip(gt_frames, opt_doc)

        if out_root is not None:
            # 動画・records.json・report.json がすべて揃ってから一意な結果ディレクトリへ原子公開する
            import os

            (stage_dir / "records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
            published = False
            for seq in range(1, 10000):
                dest = out_root / f"{stem}_run{seq:04d}"
                if dest.exists():
                    continue
                res["outDir"] = str(dest)
                (stage_dir / "report.json").write_text(
                    json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                try:
                    os.rename(stage_dir, dest)
                    published = True
                    break
                except OSError:
                    continue
            if not published:
                raise RuntimeError(f"一意な出力ディレクトリを公開できません: {out_root}")
            # TemporaryDirectory のクリーンアップ用に空ディレクトリを再作成（失敗しても公開自体は完了）
            try:
                stage_dir.mkdir(exist_ok=True)
            except OSError:
                pass
        return res
