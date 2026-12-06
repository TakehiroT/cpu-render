"""Mixamo FBX フォルダを Blender ヘッドレスで 30fps Y-up BVH へ一括変換し、mc_motion_bank.json を生成する。

使い方:
  python3 live/import_mixamo.py --fbx-dir ../Sophia-R94-ProRig/mocap/mc_fbx --out-dir ../Sophia-R94-ProRig/mocap/mc_bvh
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DEFAULT_BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"

# ファイル名キーワードから MC スロットを自動推定するルール
SLOT_KEYWORDS = {
    "idle_talk": ("talking", "talk", "idle", "weight_shift", "weight shift", "breathing"),
    "wave": ("waving", "wave", "greeting"),
    "point_audience": ("pointing", "point", "acknowledging"),
    "hands_up": ("cheering", "cheer", "excited", "victory", "hands_up"),
    "clap": ("clapping", "clap"),
    "bow": ("bow", "thankful", "thanks"),
    "heart": ("heart", "grateful", "praying"),
    "nod": ("nod", "agree"),
    "think": ("think", "shrug", "wonder"),
    "mic_to_crowd": ("mic", "sing", "present"),
}

BLENDER_SCRIPT = r'''
import json, math, sys
from pathlib import Path
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
fbx_dir = Path(argv[0])
out_dir = Path(argv[1])
fps = int(argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

results = []
for fbx in sorted(fbx_dir.glob("*.fbx")):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = fps
    bpy.ops.import_scene.fbx(filepath=str(fbx), automatic_bone_orientation=False)

    armatures = [obj for obj in bpy.data.objects if obj.type == "ARMATURE"]
    if not armatures:
        results.append({"fbx": str(fbx), "error": "Armatureが見つかりません"})
        continue
    arm = armatures[0]
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm

    # アクションの実フレーム範囲を取得し、FBXが上書きしたFPSと異なる場合は再生時間を維持して目標FPSへ再サンプリング
    src_fps = bpy.context.scene.render.fps / max(1e-6, bpy.context.scene.render.fps_base)
    f_start, f_end = 1, 90
    if arm.animation_data and arm.animation_data.action:
        r0, r1 = arm.animation_data.action.frame_range
        f_start = max(1, int(round(r0)))
        f_end = max(f_start + 1, int(round(r1)))
    if abs(src_fps - float(fps)) > 0.01 and arm.animation_data and arm.animation_data.action:
        from fractions import Fraction

        ratio = float(fps) / src_fps
        new_start = max(1, int(round(f_start * ratio)))
        new_end = max(new_start + 1, int(round(f_end * ratio)))
        # Blender の frame_map 上限(900)を超えないよう既約分数で時間リマップ比を設定
        frac = Fraction(ratio).limit_denominator(100)
        bpy.context.scene.render.frame_map_old = max(1, min(900, frac.denominator))
        bpy.context.scene.render.frame_map_new = max(1, min(900, frac.numerator))
        bpy.ops.object.mode_set(mode="POSE")
        bpy.ops.pose.select_all(action="SELECT")
        bpy.ops.nla.bake(
            frame_start=new_start,
            frame_end=new_end,
            only_selected=False,
            visual_keying=True,
            clear_constraints=False,
            use_current_action=True,
            bake_types={"POSE"},
        )
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.scene.render.frame_map_old = 100
        bpy.context.scene.render.frame_map_new = 100
        bpy.context.scene.render.fps = fps
        bpy.context.scene.render.fps_base = 1.0
        f_start, f_end = new_start, new_end
    else:
        bpy.context.scene.render.fps = fps
        bpy.context.scene.render.fps_base = 1.0
    bpy.context.scene.frame_start = f_start
    bpy.context.scene.frame_end = f_end

    # Blender の export_anim.bvh は Z-up -> Y-up 変換を行うため、Armature 側の回転をそのまま適用して書き出す
    out_bvh = out_dir / (fbx.stem + ".bvh")
    bpy.ops.export_anim.bvh(
        filepath=str(out_bvh),
        frame_start=f_start,
        frame_end=f_end,
        rotate_mode="NATIVE",
        root_transform_only=True,
    )
    results.append({
        "fbx": str(fbx),
        "bvh": str(out_bvh),
        "frames": f_end - f_start + 1,
        "fps": fps,
    })

print("MIXAMO_CONVERT_JSON:" + json.dumps(results, ensure_ascii=False))
'''


def guess_slot(stem):
    low = stem.lower().replace("-", "_")
    for slot, keywords in SLOT_KEYWORDS.items():
        if low == slot:
            return slot
    for slot, keywords in SLOT_KEYWORDS.items():
        if any(k in low for k in keywords):
            return slot
    return None


def find_best_calm_range(bvh, *, min_frames=30, max_wrist_y_cm=122.0, max_spread_cm=60.0, max_wrist_speed_cm=4.5):
    """Opus §1-4(a) 基準で BVH から最も長く落ち着いた連続区間 (firstFrame, lastFrame) [1-based] を自動抽出する。"""
    import math
    import numpy as np
    from motion import humanoid_mapping, rotation_basis

    n = len(bvh.frames) if hasattr(bvh.frames, "__len__") else int(bvh.frames)
    if n < 2:
        raise ValueError(f"BVH のフレーム数が2未満のため登録できません: frames={n}")
    if n < min_frames:
        return 1, n
    p0 = bvh.pose(0)
    target_bones = ("hips", "head", "leftHand", "rightHand")
    mapping = humanoid_mapping(list(p0.keys()), target_bones, preset="auto")
    hip_key = mapping.get("hips")
    lh_key = mapping.get("leftHand")
    rh_key = mapping.get("rightHand")
    hd_key = mapping.get("head")
    if not (hip_key and lh_key and rh_key):
        return 1, n

    hip0_y = float(bvh.pose(0)[hip_key][1, 3])
    scale_cm = 1.0 if hip0_y > 10.0 else 100.0

    lh_pts = np.empty((n, 3), dtype=np.float64)
    rh_pts = np.empty((n, 3), dtype=np.float64)
    head_up_deg = np.zeros(n, dtype=np.float64)
    for f in range(n):
        p = bvh.pose(f)
        lh_pts[f] = p[lh_key][:3, 3] * scale_cm
        rh_pts[f] = p[rh_key][:3, 3] * scale_cm
        if hd_key:
            basis = rotation_basis(p[hd_key], preserve_reflection=True)
            head_up_deg[f] = math.degrees(math.asin(float(np.clip(basis[1, 2], -1.0, 1.0))))

    med_pitch = float(np.median(head_up_deg))
    lh_spd = np.zeros(n, dtype=np.float64)
    rh_spd = np.zeros(n, dtype=np.float64)
    lh_spd[1:] = np.linalg.norm(np.diff(lh_pts, axis=0), axis=1)
    rh_spd[1:] = np.linalg.norm(np.diff(rh_pts, axis=0), axis=1)
    spread = np.linalg.norm(lh_pts[:, [0, 2]] - rh_pts[:, [0, 2]], axis=1)

    calm = (
        (lh_pts[:, 1] <= max_wrist_y_cm)
        & (rh_pts[:, 1] <= max_wrist_y_cm)
        & (spread <= max_spread_cm)
        & (head_up_deg <= med_pitch + 5.0)
        & (np.maximum(lh_spd, rh_spd) <= max_wrist_speed_cm * 1.35)
    )
    best_s, best_e = 0, -1
    f = 0
    while f < n:
        if not calm[f]:
            f += 1
            continue
        s = f
        while f < n and calm[f]:
            f += 1
        e = f - 1
        seg_spd = np.maximum(lh_spd[s : e + 1], rh_spd[s : e + 1])
        if (e - s + 1) >= min_frames and float(np.percentile(seg_spd, 95)) <= max_wrist_speed_cm:
            if (e - s) > (best_e - best_s):
                best_s, best_e = s, e
    if best_e < best_s:
        return 1, n
    return best_s + 1, best_e + 1


def build_motion_bank_from_bvh_dir(out_dir):
    """既存の BVH フォルダを解析し、idle_talk へ calm 区間を自動設定した mc_motion_bank.json を生成する。"""
    from mc_director import validate_motion_bank
    from motion import BVH

    out_dir = Path(out_dir).resolve()
    bvh_files = sorted(out_dir.glob("*.bvh"))
    if not bvh_files:
        raise FileNotFoundError(f"BVH ファイルが見つかりません: {out_dir}")

    slots = {}
    unmapped = []
    for bvh_path in bvh_files:
        bvh = BVH(bvh_path)
        n_frames = len(bvh.frames) if hasattr(bvh.frames, "__len__") else int(bvh.frames)
        slot = guess_slot(bvh_path.stem)
        if not (slot and slot not in slots):
            unmapped.append({"bvh": str(bvh_path), "frames": n_frames, "guessed": slot})
            continue
        if n_frames < 2:
            raise ValueError(f"BVH のフレーム数が2未満のためバンク登録できません ({bvh_path.name}): frames={n_frames}")
        f0, f1 = 1, n_frames
        if slot == "idle_talk":
            f0, f1 = find_best_calm_range(bvh)
        eff_frames = max(2, f1 - f0 + 1)
        nat_sec = round(max(0.4, min(6.0, eff_frames * bvh.step)), 2)
        slots[slot] = {
            "kind": "bvh",
            "file": bvh_path.name,
            "preset": "auto",
            "firstFrame": int(f0),
            "lastFrame": int(f1),
            "step": round(float(bvh.step), 6),
            "inPlace": True,
            "naturalSeconds": nat_sec,
        }

    bank = {
        "version": 1,
        "defaultSlot": "idle_talk" if "idle_talk" in slots else (next(iter(slots)) if slots else "idle_talk"),
        "slots": slots,
    }
    validate_motion_bank(bank)
    bank_path = out_dir / "mc_motion_bank.json"
    bank_path.write_text(json.dumps(bank, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"bank": str(bank_path), "slots": slots, "unmapped": unmapped}


def convert_fbx_folder(fbx_dir, out_dir, *, blender_bin=DEFAULT_BLENDER, fps=30):
    fbx_dir = Path(fbx_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fbx_files = sorted(fbx_dir.glob("*.fbx"))
    if not fbx_files:
        raise FileNotFoundError(f"FBX ファイルが見つかりません: {fbx_dir}")

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(BLENDER_SCRIPT)
        script_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [blender_bin, "--background", "--python", str(script_path), "--", str(fbx_dir), str(out_dir), str(fps)],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        script_path.unlink(missing_ok=True)

    if proc.returncode != 0:
        raise RuntimeError("Blender 変換に失敗しました:\n" + (proc.stderr or proc.stdout)[-1000:])

    marker = "MIXAMO_CONVERT_JSON:"
    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith(marker):
            payload = json.loads(line[len(marker):])
            break
    if payload is None:
        raise RuntimeError("Blender からの変換結果JSONを取得できませんでした")

    bank_rep = build_motion_bank_from_bvh_dir(out_dir)
    return {
        "bank": bank_rep["bank"],
        "converted": payload,
        "slots": list(bank_rep["slots"].keys()),
        "unmapped": bank_rep["unmapped"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fbx-dir", type=Path, help="Mixamo FBX フォルダ（--rebuild-bank-only 時は省略可）")
    parser.add_argument("--out-dir", type=Path, required=True, help="BVH と mc_motion_bank.json の出力先")
    parser.add_argument("--blender", default=DEFAULT_BLENDER, help="Blender 実行ファイルパス")
    parser.add_argument("--fps", type=int, default=30, help="書き出し FPS (既定: 30)")
    parser.add_argument("--rebuild-bank-only", action="store_true", help="既存BVHから calm 区間を再解析し mc_motion_bank.json のみ再生成")
    args = parser.parse_args()
    if args.rebuild_bank_only:
        rep = build_motion_bank_from_bvh_dir(args.out_dir)
    else:
        if not args.fbx_dir:
            parser.error("--fbx-dir が必要です（または --rebuild-bank-only を指定してください）")
        rep = convert_fbx_folder(args.fbx_dir, args.out_dir, blender_bin=args.blender, fps=args.fps)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
