"""Opus §5 PDCA 品質監査ツール: ベイク済み MC シーンの立ち振る舞い・視線・遷移・口パクを自動数値監査する。

使い方:
  python3 -m live.mc_audit <scene.json> [--node sophia] [--crops out_dir]

監査基準 (Opus §5):
  1. transition_wrist_peak_cm_per_frame <= 9.0 cm/f（クロスフェード遷移区間の手首ピーク速度）
  2. head_angular_vel_p99_deg_s <= 150 °/s（サッカード追従含む最大 <= 250 °/s）
  3. gaze_layer_count == 1 & gaze_weight_max_delta <= 0.10 /f（または timeline バネ制御）
  4. short_segments_under_30f == 0（30f未満のベース断片ゼロ）
  5. camera_facing_ratio in [0.25, 0.65]（推奨 0.35..0.55; 頭がカメラ水平方向から±5°以内にある割合）
  6. lipsync_blocked_frames == 0, max_aa <= 0.76, blinks_near_cuts == 0
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from expression import MOUTH, ExpressionSet
from motion import rotation_basis
from performance import _eval_track_array
from scene import Scene


def audit_mc_scene(scene_path, *, node="sophia"):
    """ベイク済み（または未ベイク）MC シーンを評価し、Opus PDCA 監査レポート dict を返す。"""
    scene_path = Path(scene_path).resolve()
    scene = Scene(scene_path)
    doc = scene.doc
    frames = int(scene.frames)
    fps = float(scene.fps)

    choreo = scene.choreos.get(node)
    if choreo is None:
        raise ValueError(f"ノード '{node}' に choreo が設定されていません")
    if choreo.load() is None:
        choreo.bake()

    sk = choreo.skeleton
    choreo_doc = choreo.doc
    base_segs = choreo_doc.get("base", [])
    layers = choreo_doc.get("layers", [])

    # 1. 短セグメント監査 (< 30f)
    short_segments = []
    transition_ranges = []
    for idx, seg in enumerate(base_segs):
        s_f = choreo.frame(seg["start"])
        e_f = choreo.frame(seg["end"])
        if (e_f - s_f) < 30:
            short_segments.append({"index": idx, "source": seg["source"], "start": s_f, "end": e_f, "length": e_f - s_f})
        if idx > 0:
            prev_e = choreo.frame(base_segs[idx - 1]["end"])
            if prev_e > s_f:
                transition_ranges.append((s_f, prev_e))

    # 2. gaze レイヤー監査
    gaze_layers = [ly for ly in layers if ly.get("type") == "gaze"]
    gaze_max_delta = 0.0
    gaze_mode = gaze_layers[0].get("mode") if gaze_layers else None
    if len(gaze_layers) == 1:
        inten = gaze_layers[0].get("intensity", 1.0)
        if isinstance(inten, list) and len(inten) >= 2:
            ts = [choreo.frame(k["at"]) for k in inten]
            vs = [float(k["value"]) for k in inten]
            arr = np.interp(np.arange(frames), ts, vs)
            gaze_max_delta = float(np.max(np.abs(np.diff(arr)))) if frames > 1 else 0.0

    # 3. 遷移区間の手首ピーク速度 (cm/f) / 首角速度 (°/s) / カメラ正対率 (±5°)
    lh_idx = sk.bones.get("leftHand")
    rh_idx = sk.bones.get("rightHand")
    hd_idx = sk.bones.get("head")
    nk_idx = sk.bones.get("neck")

    lh_world = np.zeros((frames, 3), dtype=np.float64)
    rh_world = np.zeros((frames, 3), dtype=np.float64)
    hd_rot = []
    cam_yaw_deg = np.zeros(frames, dtype=np.float64)
    cam_pitch_deg = np.zeros(frames, dtype=np.float64)
    cam_angle_deg = np.zeros(frames, dtype=np.float64)

    for f in range(frames):
        worlds = choreo.pose(f)
        _, _, cam, node_worlds, *_ = scene.frame_inputs(f, with_motion=False)
        nw = node_worlds[node]
        if lh_idx is not None:
            lh_world[f] = (nw @ worlds[lh_idx])[:3, 3]
        if rh_idx is not None:
            rh_world[f] = (nw @ worlds[rh_idx])[:3, 3]
        ref_idx = hd_idx if hd_idx is not None else nk_idx
        if ref_idx is not None:
            hw = nw @ worlds[ref_idx]
            R = rotation_basis(hw, preserve_reflection=True)
            hd_rot.append(R)
            to_cam = np.asarray(cam["eye"], dtype=np.float64) - hw[:3, 3]
            # 頭部の非等方縮尺を排除するため正規直交基底 R^T でローカル方向へ変換する
            rel = R.T @ to_cam
            cam_yaw_deg[f] = abs(math.degrees(math.atan2(rel[0], rel[2])))
            cam_pitch_deg[f] = math.degrees(math.atan2(rel[1], math.hypot(rel[0], rel[2])))
            nrm = float(np.linalg.norm(to_cam))
            if nrm > 1e-6:
                fwd = R[:, 2]
                cos_a = float(np.clip(np.dot(fwd, to_cam / nrm), -1.0, 1.0))
                cam_angle_deg[f] = math.degrees(math.acos(cos_a))

    lh_spd_cm = np.linalg.norm(np.diff(lh_world, axis=0), axis=1) * 100.0 if frames > 1 else np.zeros(0)
    rh_spd_cm = np.linalg.norm(np.diff(rh_world, axis=0), axis=1) * 100.0 if frames > 1 else np.zeros(0)
    wrist_spd_cm = np.maximum(lh_spd_cm, rh_spd_cm)

    trans_mask = np.zeros(max(0, frames - 1), dtype=bool)
    for a, b in transition_ranges:
        lo = max(0, a)
        hi = min(frames - 1, b)
        if hi > lo:
            trans_mask[lo:hi] = True
    trans_wrist_peak = float(np.max(wrist_spd_cm[trans_mask])) if np.any(trans_mask) else 0.0
    trans_wrist_peak_frame = int(np.argmax(np.where(trans_mask, wrist_spd_cm, -1.0))) if np.any(trans_mask) else -1

    head_vel = []
    for f in range(1, len(hd_rot)):
        tr = float(np.trace(hd_rot[f - 1].T @ hd_rot[f]))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5))))
        head_vel.append(ang * fps)
    head_vel_arr = np.asarray(head_vel, dtype=np.float64) if head_vel else np.zeros(1)
    head_p99 = float(np.percentile(head_vel_arr, 99))
    head_max = float(np.max(head_vel_arr))

    # 頭がカメラ水平方向 ±5° 以内にあるフレーム割合（俯瞰カメラの仰角差とは分離して評価）
    cam_yaw_within_5 = float(np.mean(cam_yaw_deg <= 5.0)) if frames > 0 else 0.0
    cam_within_10 = float(np.mean(cam_angle_deg <= 10.0)) if frames > 0 else 0.0
    mean_pitch = float(np.mean(cam_pitch_deg)) if frames > 0 else 0.0

    # 4. 表情・口パク・まばたき監査
    node_doc = doc["nodes"][node]
    exprs = node_doc.get("expressions") or {}
    lip_blocked = 0
    lip_open = 0
    max_aa = 0.0
    if "aa" in exprs:
        max_aa = float(np.max(_eval_track_array(exprs["aa"], frames)))
    model = scene.node_models.get(node)
    if model is not None and exprs:
        es = ExpressionSet(model)
        eval_tracks = {k: _eval_track_array(v, frames) for k, v in exprs.items()}
        for f in range(frames):
            w = {k: float(arr[f]) for k, arr in eval_tracks.items()}
            raw_m = max((w.get(v, 0.0) for v in MOUTH), default=0.0)
            resolved, _ = es.resolve(w)
            res_m = max((resolved.get(v, 0.0) for v in MOUTH), default=0.0)
            if raw_m > 0.05 and res_m <= 1e-4:
                lip_blocked += 1
            if res_m > 0.05:
                lip_open += 1

    cut_frames = [int(sh["start"]) for sh in doc.get("shots", [])[1:]]
    blinks_near_cuts = 0
    if "blink" in exprs:
        b_arr = _eval_track_array(exprs["blink"], frames)
        for c in cut_frames:
            lo, hi = max(0, c - 1), min(frames, c + 6)
            if np.any(b_arr[lo:hi] > 0.2):
                blinks_near_cuts += 1

    checks = {
        "transition_wrist_peak_cm_f": {
            "value": round(trans_wrist_peak, 2),
            "peak_frame": trans_wrist_peak_frame,
            "limit": "<= 9.0",
            "pass": trans_wrist_peak <= 9.0,
        },
        "head_angular_vel_p99_deg_s": {
            "value": round(head_p99, 1),
            "max": round(head_max, 1),
            "limit": "p99 <= 150, max <= 250",
            "pass": head_p99 <= 150.0 and head_max <= 250.0,
        },
        "gaze_unified": {
            "layers": len(gaze_layers),
            "mode": gaze_mode,
            "max_weight_delta": round(gaze_max_delta, 4),
            "limit": "layers == 1 and |dw| <= 0.10",
            "pass": len(gaze_layers) == 1 and gaze_max_delta <= 0.10,
        },
        "short_segments_under_30f": {
            "count": len(short_segments),
            "items": short_segments,
            "limit": "== 0",
            "pass": len(short_segments) == 0,
        },
        "camera_facing_ratio_5deg": {
            "value": round(cam_yaw_within_5, 3),
            "within_10deg_3d": round(cam_within_10, 3),
            "mean_cam_pitch_deg": round(mean_pitch, 2),
            "limit": "0.25 .. 0.65 (ideal 0.35..0.55)",
            "pass": 0.25 <= cam_yaw_within_5 <= 0.65,
        },
        "lipsync_and_blinks": {
            "blocked_frames": lip_blocked,
            "open_frames": lip_open,
            "max_aa": round(max_aa, 3),
            "blinks_near_cuts": blinks_near_cuts,
            "limit": "blocked == 0, max_aa <= 0.76, blinks_near_cuts == 0",
            "pass": lip_blocked == 0 and max_aa <= 0.76 and blinks_near_cuts == 0,
        },
    }
    return {
        "scene": str(scene_path),
        "node": node,
        "frames": frames,
        "fps": fps,
        "base_segments": len(base_segs),
        "transitions": transition_ranges,
        "cuts": cut_frames,
        "all_pass": all(c["pass"] for c in checks.values()),
        "checks": checks,
    }


def render_audit_crops(scene_path, report, out_dir, *, width=960, height=540, samples=2):
    """各遷移・カットの中央フレームを高速レンダリングして目視監査用PNG群を出力する。"""
    from PIL import Image

    scene_path = Path(scene_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = json.loads(scene_path.read_text(encoding="utf-8"))
    doc["resolution"] = [int(width), int(height)]
    doc["samples"] = int(samples)
    scene = Scene(scene_path, json.dumps(doc).encode("utf-8"))
    scene.bake_springs_in_memory()

    frames_to_shot = []
    for idx, (a, b) in enumerate(report["transitions"]):
        mid = max(0, min(scene.frames - 1, (a + b) // 2))
        frames_to_shot.append((f"trans_{idx:02d}_f{mid:03d}.png", mid))
    for idx, c in enumerate(report["cuts"]):
        f_after = max(0, min(scene.frames - 1, c + 4))
        frames_to_shot.append((f"cut_{idx:02d}_f{f_after:03d}.png", f_after))

    written = []
    for fname, f_idx in frames_to_shot:
        rgb = scene.frame(f_idx)
        out_p = out_dir / fname
        Image.fromarray(rgb).save(out_p)
        written.append(str(out_p))
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="監査対象の MC シーン JSON")
    parser.add_argument("--node", default="sophia", help="対象キャラクターノード名")
    parser.add_argument("--crops", type=Path, default=None, help="遷移・カット目視確認PNGの出力フォルダ")
    args = parser.parse_args()

    rep = audit_mc_scene(args.scene, node=args.node)
    if args.crops is not None:
        rep["crops"] = render_audit_crops(args.scene, rep, args.crops)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    raise SystemExit(0 if rep["all_pass"] else 1)


if __name__ == "__main__":
    main()
