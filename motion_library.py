"""外部モーキャプ（BVH/glTF）をコムフィルタ拍・ダウンビート頭出し＋姿勢速度マッチング付きフレーズライブラリへ索引化し、ハイブリッド振付を編成する。"""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path

import numpy as np

from body_proxy import body_proxy_for_model, measure_pose_dynamics
from choreography import Skeleton
from motion import BVH

SIGNATURE_BONES = (
    "chest",
    "head",
    "leftHand",
    "rightHand",
    "leftFoot",
    "rightFoot",
)

SECTION_ENERGY = {
    "Intro": 0.30,
    "Verse": 0.50,
    "PreChorus": 0.70,
    "Chorus": 0.90,
    "Bridge": 0.45,
    "Outro": 0.28,
}

AIST_GENRE_TAGS = {
    "gBR": ("aist", "break", "hiphop"),
    "gHO": ("aist", "house", "footwork"),
    "gJB": ("aist", "ballet_jazz", "jazz", "graceful"),
    "gJS": ("aist", "street_jazz", "jazz", "pop"),
    "gKR": ("aist", "krump", "hiphop", "intense"),
    "gLH": ("aist", "la_hiphop", "hiphop"),
    "gLO": ("aist", "lock", "funk"),
    "gMH": ("aist", "middle_hiphop", "hiphop"),
    "gPO": ("aist", "pop", "popping"),
    "gWA": ("aist", "waack", "arm_heavy"),
}

_FILENAME_KEYWORDS = (
    "hiphop",
    "pop",
    "kpop",
    "girl",
    "nayeon",
    "wave",
    "snake",
    "tut",
    "slide",
    "bboy",
    "kickstep",
    "uprock",
    "jazz",
    "lock",
    "waack",
    "house",
    "break",
    "krump",
    "graceful",
    "idol",
    "mixamo",
    "groove",
    "dougie",
)


def infer_style_tags(path: Path) -> list[str]:
    """ファイル名と親ディレクトリ名からスタイルタグを決定論的に推定する。"""
    tags: list[str] = []
    stem = path.stem
    prefix = stem.split("_", 1)[0]
    if prefix in AIST_GENRE_TAGS:
        for t in AIST_GENRE_TAGS[prefix]:
            if t not in tags:
                tags.append(t)
    haystack = f"{path.parent.name}_{stem}".lower()
    for kw in _FILENAME_KEYWORDS:
        if kw in haystack and kw not in tags:
            tags.append(kw)
    if not tags:
        tags.append("general")
    return tags


def infer_hand_style(tags: list[str] | tuple[str, ...]) -> str:
    """スタイルタグから最適な手首・手のひら・手指ダイナミクススタイルを返す。"""
    tset = {str(t).lower() for t in tags}
    if "lock" in tset or "funk" in tset:
        return "lock"
    if "waack" in tset or "ballet_jazz" in tset or "graceful" in tset:
        return "waack"
    if "pop" in tset or "popping" in tset:
        return "pop"
    if tset & {"girl", "nayeon", "kpop", "idol", "street_jazz"}:
        return "idol"
    if tset & {"hiphop", "la_hiphop", "middle_hiphop", "krump", "break", "house", "bboy"}:
        return "hiphop"
    return "natural"


_SONG_IR_SECTION_MAP = {
    "intro": "Intro",
    "verse": "Verse",
    "pre_chorus": "PreChorus",
    "prechorus": "PreChorus",
    "buildup": "PreChorus",
    "chorus": "Chorus",
    "drop": "Chorus",
    "hook": "Chorus",
    "bridge": "Bridge",
    "breakdown": "Bridge",
    "outro": "Outro",
}

# オプトイン時に上半身キメジェスチャーとして重ね掛けできるアイドル語彙
UPPER_ACCENT_MOVES = {
    "camera_point",
    "wink_wave",
    "double_wave",
    "heart_offer",
    "hand_on_heart",
    "listen_headphones",
    "mic_sing",
    "peace_sign",
    "finger_point_up",
    "palm_present",
    "small_clap",
    "salute",
}


def _pose_signature(skeleton: Skeleton, worlds_a, worlds_b, dt: float):
    """腰基準の相対3D位置と速度を並べた姿勢・速度署名ベクトルを返す。"""
    bones = skeleton.bones
    hip_a = worlds_a[bones["hips"]][:3, 3]
    hip_b = worlds_b[bones["hips"]][:3, 3]
    inv_dt = 1.0 / max(1e-6, float(dt))
    pos_vec = []
    vel_vec = []
    for name in SIGNATURE_BONES:
        if name in bones:
            pa = worlds_a[bones[name]][:3, 3] - hip_a
            pb = worlds_b[bones[name]][:3, 3] - hip_b
            pos_vec.extend(pb.tolist())
            vel_vec.extend(((pb - pa) * inv_dt).tolist())
        else:
            pos_vec.extend([0.0, 0.0, 0.0])
            vel_vec.extend([0.0, 0.0, 0.0])
    return {
        "pos": [round(float(x), 5) for x in pos_vec],
        "vel": [round(float(x), 5) for x in vel_vec],
    }


def transition_cost(exit_sig: dict, entry_sig: dict, *, vel_weight: float = 0.22) -> float:
    """先行フレーズ終端と後続フレーズ開始の姿勢・速度差コスト（小さいほど滑らかにつながる）。"""
    p_out = np.asarray(exit_sig["pos"], dtype=np.float64)
    p_in = np.asarray(entry_sig["pos"], dtype=np.float64)
    v_out = np.asarray(exit_sig["vel"], dtype=np.float64)
    v_in = np.asarray(entry_sig["vel"], dtype=np.float64)
    pos_dist = float(np.linalg.norm(p_out - p_in))
    vel_dist = float(np.linalg.norm(v_out - v_in))
    return pos_dist + vel_weight * vel_dist


def detect_tempogram_and_downbeat(
    hips_y: np.ndarray,
    hand_speed: np.ndarray,
    fps: float,
    *,
    min_bpm: float = 80.0,
    max_bpm: float = 150.0,
):
    """コムフィルタ・テンポグラムでダンス固有BPMと1拍目ダウンビート位置（0始まりフレーム）を推定する。"""
    n = len(hips_y)
    if n < 12:
        return 100.0, 0, max(4.0, n / 4.0)

    dy = np.gradient(hips_y) * fps
    ddy = np.gradient(dy) * fps
    bounce_imp = np.maximum(0.0, ddy)
    hand_hit = np.maximum(0.0, -np.gradient(hand_speed) * fps)

    b_std = float(np.std(bounce_imp))
    h_std = float(np.std(hand_hit))
    imp = (
        (bounce_imp / b_std if b_std > 1e-8 else np.zeros(n))
        + 0.5 * (hand_hit / h_std if h_std > 1e-8 else np.zeros(n))
    )
    imp_s = np.convolve(imp, np.array([0.25, 0.5, 0.25]), mode="same")

    best_score = -1.0
    best_bpm = 100.0
    best_phase = 0.0
    best_period = fps * 60.0 / 100.0
    steps = max(2, int(round((max_bpm - min_bpm) * 2.0)) + 1)
    for bpm in np.linspace(min_bpm, max_bpm, steps):
        period = fps * 60.0 / float(bpm)
        max_ph = min(float(n - 4), period)
        if max_ph < 1.0:
            continue
        for ph in np.arange(0.0, max_ph, 1.0):
            idxs = np.arange(ph, n - 1, period)
            if len(idxs) < 4:
                continue
            ii = np.round(idxs).astype(np.int64)
            mean_imp = float(np.mean(imp_s[ii]))
            prior = 1.0 - 0.12 * abs(float(bpm) - 112.0) / 40.0
            sc = mean_imp * prior
            if sc > best_score:
                best_score = sc
                best_bpm = float(bpm)
                best_phase = float(ph)
                best_period = float(period)

    return round(best_bpm, 2), int(round(best_phase)), float(best_period)


def analyze_phrase_window(
    model,
    clip,
    skeleton: Skeleton,
    *,
    first_frame: int,
    last_frame: int,
    musical_beats: int = 8,
    native_bpm: float | None = None,
    in_place: bool = True,
):
    """リターゲット済みクリップの指定0始まりフレーム区間を解析し、エネルギー・ステップ数・姿勢署名を返す。"""
    step = float(clip.bvh.step)
    fps = 1.0 / max(1e-6, step)
    count = max(2, last_frame - first_frame + 1)
    start_t = first_frame * step
    end_t = last_frame * step

    travel = np.zeros(3, dtype=np.float64)
    if in_place and hasattr(clip, "mapping") and "hips" in clip.mapping:
        hip_src = clip.mapping["hips"]
        motion_delta = clip.bvh.pose(last_frame)[hip_src][:3, 3] - clip.bvh.pose(first_frame)[hip_src][:3, 3]
        travel = clip.rig.scale * (clip.rig.yaw @ motion_delta)
        if getattr(clip, "mirror", False):
            travel = travel.copy()
            travel[0] = -travel[0]
        travel[1] = 0.0

    worlds_seq = []
    for i in range(count):
        p = i / float(count - 1)
        t = p * (end_t - start_t)
        w, _ = clip.at(t, False)
        if in_place and np.any(travel):
            w = {k: v.copy() for k, v in w.items()}
            skeleton.translate_body(w, -travel * p)
        worlds_seq.append(w)

    bones = skeleton.bones
    hips_arr = np.array([w[bones["hips"]][:3, 3] for w in worlds_seq], dtype=np.float64)
    fl_arr = np.array([w[bones["leftFoot"]][:3, 3] for w in worlds_seq], dtype=np.float64)
    fr_arr = np.array([w[bones["rightFoot"]][:3, 3] for w in worlds_seq], dtype=np.float64)
    hl_arr = np.array([w[bones["leftHand"]][:3, 3] for w in worlds_seq], dtype=np.float64)
    hr_arr = np.array([w[bones["rightHand"]][:3, 3] for w in worlds_seq], dtype=np.float64)

    dl = np.linalg.norm(np.diff(hl_arr, axis=0), axis=1)
    dr = np.linalg.norm(np.diff(hr_arr, axis=0), axis=1)
    hand_speed = np.concatenate(([0.0], (dl + dr) * 0.5 * fps))
    hand_path_per_beat = float((np.sum(dl) + np.sum(dr)) * 0.5 / max(1.0, float(musical_beats)))

    steps = 0
    for foot_arr in (fl_arr, fr_arr):
        y = foot_arr[:, 1]
        floor_est = float(np.percentile(y, 15))
        lifted = False
        for yi in y:
            if not lifted and yi > floor_est + 0.060:
                lifted = True
            elif lifted and yi <= floor_est + 0.035:
                steps += 1
                lifted = False
    bars = max(0.5, float(musical_beats) / 4.0)
    steps_per_bar = float(steps / bars)

    proxy = body_proxy_for_model(model)
    dyn = measure_pose_dynamics(skeleton, worlds_seq, proxy)
    if native_bpm is None:
        native_bpm, _, _ = detect_tempogram_and_downbeat(hips_arr[:, 1], hand_speed, fps)

    raw_energy = (
        0.35 * min(1.0, hand_path_per_beat / 0.45)
        + 0.25 * min(1.0, dyn["hipsVerticalRange"] / 0.18)
        + 0.20 * min(1.0, dyn["hipsHorizontalRange"] / 0.35)
        + 0.20 * min(1.0, steps_per_bar / 4.0)
    )
    energy = round(float(np.clip(raw_energy, 0.0, 1.0)), 4)
    upper_energy = round(
        float(
            np.clip(
                0.75 * min(1.0, hand_path_per_beat / 0.45)
                + 0.25 * min(1.0, dyn["pelvisRollDegRange"] / 25.0),
                0.0,
                1.0,
            )
        ),
        4,
    )
    lower_energy = round(
        float(
            np.clip(
                0.40 * min(1.0, steps_per_bar / 4.0)
                + 0.35 * min(1.0, dyn["hipsVerticalRange"] / 0.18)
                + 0.25 * min(1.0, dyn["hipsHorizontalRange"] / 0.35),
                0.0,
                1.0,
            )
        ),
        4,
    )

    # 正面率（両肩ベクトルから推定した胸の向きがカメラ側 +Z を向いているフレーム割合）
    front_count = 0
    ls_idx = bones.get("leftUpperArm") or bones.get("leftShoulder")
    rs_idx = bones.get("rightUpperArm") or bones.get("rightShoulder")
    if ls_idx is not None and rs_idx is not None:
        for w in worlds_seq:
            # 右肩 -> 左肩ベクトルは正面立ちで +X、Y_up × (R->L) = (0,1,0) × (1,0,0) = (0,0,-1) なので (L-R) × Y_up = +Z
            lr = w[ls_idx][:3, 3] - w[rs_idx][:3, 3]
            fwd_z = float(-lr[0])  # VRM正面は +Z (左肩が +X のとき +Z 向き? 検算: Sophiaでは左が+Xなので lr.x > 0 が正面!)
            # 実モデル座標系: Sophia leftUpperArm.x > 0, rightUpperArm.x < 0 -> lr.x > 0 が正面!
            if float(lr[0]) > 0.05:
                front_count += 1
        front_facing = round(front_count / float(max(1, len(worlds_seq))), 4)
    else:
        front_facing = 1.0

    entry_sig = _pose_signature(skeleton, worlds_seq[0], worlds_seq[min(1, count - 1)], step)
    exit_sig = _pose_signature(skeleton, worlds_seq[max(0, count - 2)], worlds_seq[-1], step)

    return {
        "firstFrame": int(first_frame) + 1,
        "lastFrame": int(last_frame) + 1,
        "beats": int(musical_beats),
        "nativeBpm": float(native_bpm),
        "energy": energy,
        "upperEnergy": upper_energy,
        "lowerEnergy": lower_energy,
        "frontFacingFraction": front_facing,
        "metrics": {
            "stepsPerBar": round(steps_per_bar, 2),
            "handPathMetresPerBeat": round(hand_path_per_beat, 4),
            "meanHandSpeed": round(float(np.mean(hand_speed)), 4),
            "hipsHorizontalRange": round(dyn["hipsHorizontalRange"], 4),
            "hipsVerticalRange": round(dyn["hipsVerticalRange"], 4),
            "pelvisRollDegRange": round(dyn["pelvisRollDegRange"], 2),
            "aPoseFraction": round(dyn["aPoseFraction"], 4),
        },
        "entry": entry_sig,
        "exit": exit_sig,
    }


def _load_sidecar_metadata(directory: Path, *, recursive: bool = False) -> dict[str, dict]:
    """ディレクトリ内（recursive=True時はサブディレクトリ含む）の manifest.json から素材別メタデータを読む。

    manifest.json が存在するのに読めない・破損している・ルートが辞書でない場合は、
    ライセンス情報の黙殺を防ぐため例外を送出する。
    """
    meta: dict[str, dict] = {}
    manifest_paths = (
        sorted(directory.rglob("manifest.json"))
        if recursive
        else ([directory / "manifest.json"] if (directory / "manifest.json").exists() else [])
    )
    for mf in manifest_paths:
        try:
            doc = json.loads(mf.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"manifest.json を読み込めません ({mf}): {exc}") from exc
        if not isinstance(doc, dict):
            raise ValueError(f"manifest.json のルートはオブジェクトである必要があります: {mf}")
        if "clips" in doc:
            entries = doc["clips"]
            if not isinstance(entries, list):
                raise ValueError(f"manifest.json の clips は配列である必要があります: {mf}")
        elif "files" in doc:
            entries = doc["files"]
            if not isinstance(entries, list):
                raise ValueError(f"manifest.json の files は配列である必要があります: {mf}")
        else:
            entries = []
        default_lic = doc.get("license")
        default_preset = doc.get("preset")
        for idx_e, entry in enumerate(entries):
            if not isinstance(entry, dict) or "file" not in entry:
                raise ValueError(
                    f"manifest.json の項目[{idx_e}]に file キーがありません: {mf}"
                )
            resolved = str((mf.parent / entry["file"]).resolve())
            merged = dict(entry)
            if default_lic and "license" not in merged:
                merged["license"] = default_lic
            if default_preset and "preset" not in merged:
                merged["preset"] = default_preset
            if resolved in meta:
                prev_lic = meta[resolved].get("license")
                new_lic = merged.get("license")
                if prev_lic and new_lic and prev_lic != new_lic:
                    raise ValueError(
                        f"複数の manifest.json で同一素材のライセンスが矛盾しています ({resolved}): "
                        f"{prev_lic!r} vs {new_lic!r}"
                    )
            meta[resolved] = merged
    return meta


def index_directory(
    model,
    directory: Path,
    out_path: Path,
    *,
    preset: str = "auto",
    phrase_beats: int = 8,
    target_bpm: float = 104.0,
    tempo_scale: float = 1.0,
    license_id: str = "LicenseRef-External-Mocap",
    include_mirror: bool = True,
    recursive: bool = False,
):
    """フォルダ内の外部BVH群をダウンビート頭出し済みのフルルーチン（等速・無歪み）として索引化する。

    - include_mirror=True（既定）で各BVHの左右ミラー版も姿勢署名付きで自動登録し、
      バリエーションを2倍化しつつ左右対称遷移の滑らかさを高める。
    - tempo_scale=2.0 を指定すると、8拍フルルーチンを曲の倍テン4拍枠（例: 104 BPM曲の倍テン208 BPM）
      へ丸ごと等倍収容するよう musical_beats を半減して登録する。
    """
    from scene import MotionClip

    directory = Path(directory).resolve()
    out_path = Path(out_path).resolve()
    skeleton = Skeleton(model)
    bones = skeleton.bones
    phrases = []
    used_ids: set[str] = set()
    sidecar_meta = _load_sidecar_metadata(directory, recursive=recursive)

    def _safe_unique_id(raw_name: str) -> str:
        clean = re.sub(r"[^A-Za-z0-9_-]", "_", raw_name)
        if not clean or not clean[0].isalpha():
            clean = "clip_" + clean
        cand = clean
        suffix = 1
        while cand in used_ids:
            cand = f"{clean}_{suffix}"
            suffix += 1
        used_ids.add(cand)
        return cand

    scale = max(0.5, min(4.0, float(tempo_scale)))
    musical_beats = max(2, int(round(phrase_beats / scale)))

    bvh_files = sorted(directory.rglob("*.bvh") if recursive else directory.glob("*.bvh"))
    for bvh_path in bvh_files:
        bvh = BVH(bvh_path, "absolute", spherical=True)
        n_frames = len(bvh.frames)
        if n_frames < 16:
            continue
        fps = 1.0 / max(1e-6, float(bvh.step))
        rel_file = os.path.relpath(bvh_path, out_path.parent)
        meta = sidecar_meta.get(str(bvh_path.resolve()), {})
        clip_preset = meta.get("preset", preset)
        clip_license = meta.get("license", license_id)
        tags = list(infer_style_tags(bvh_path))
        for extra_tag in meta.get("tags", []):
            if extra_tag not in tags:
                tags.append(extra_tag)

        # 全フレームを仮サンプリングしてダウンビート(1拍目)と固有BPMを精密検出
        full_spec = {
            "file": rel_file,
            "preset": clip_preset,
            "firstFrame": 1,
            "lastFrame": n_frames,
            "inPlace": True,
            "ground": False,
        }
        full_clip = MotionClip(model, full_spec, bvh)
        ws = [full_clip.at(i * bvh.step, False)[0] for i in range(n_frames)]
        hips_y = np.array([w[bones["hips"]][1, 3] for w in ws], dtype=np.float64)
        hl = np.array([w[bones["leftHand"]][:3, 3] for w in ws], dtype=np.float64)
        hr = np.array([w[bones["rightHand"]][:3, 3] for w in ws], dtype=np.float64)
        fl = np.array([w[bones["leftFoot"]][:3, 3] for w in ws], dtype=np.float64)
        fr = np.array([w[bones["rightFoot"]][:3, 3] for w in ws], dtype=np.float64)
        dl = np.linalg.norm(np.diff(hl, axis=0), axis=1)
        dr = np.linalg.norm(np.diff(hr, axis=0), axis=1)
        dfl = np.linalg.norm(np.diff(fl, axis=0), axis=1)
        dfr = np.linalg.norm(np.diff(fr, axis=0), axis=1)
        hand_speed = np.concatenate(([0.0], (dl + dr) * 0.5 * fps))
        native_bpm, downbeat_f, period = detect_tempogram_and_downbeat(hips_y, hand_speed, fps)

        # 検出ダウンビート位相に揃えつつ、冒頭の待機・棒立ち区間および手足のトラッキング飛び区間を避けて
        # 全身運動量（手速度＋腰の上下運動）が高く滑らかなピーク盛り上がり区間（phrase_beats 拍分）を自動抽出する
        span_f = int(round(phrase_beats * period))
        bar_f = max(4, int(round(4.0 * period)))
        if n_frames > span_f + 4:
            hips_dy = np.abs(np.concatenate(([0.0], np.diff(hips_y)))) * fps
            act = hand_speed + 2.5 * hips_dy
            # 1フレームあたりの手・足ジャンプ量(m/frame at 30fps相当)でトラッキング破損窓をペナルティ除外
            limb_jump = np.concatenate(([0.0], np.maximum(np.maximum(dl, dr), np.maximum(dfl, dfr)))) * (fps / 30.0)
            best_f0 = max(0, min(n_frames - 16, downbeat_f))
            best_score = -1e9
            cand = max(0, downbeat_f)
            while cand + span_f < n_frames:
                win_act = float(np.mean(act[cand : cand + span_f]))
                win_max_jump = float(np.max(limb_jump[cand : cand + span_f]))
                # 1フレーム 16cm (30fps換算) を超える不自然な手足ワープを含む窓は強く減点
                jump_penalty = max(0.0, win_max_jump - 0.16) * 30.0
                score = win_act - jump_penalty
                if score > best_score:
                    best_score = score
                    best_f0 = cand
                cand += bar_f
            f0 = best_f0
            f1 = min(n_frames - 1, f0 + span_f)
        else:
            f0 = max(0, min(n_frames - 16, downbeat_f))
            f1 = min(n_frames - 1, f0 + span_f)
            if f1 - f0 < 15:
                f0, f1 = 0, n_frames - 1

        variants = (False, True) if include_mirror else (False,)
        for is_mirror in variants:
            spec = {
                "file": rel_file,
                "preset": clip_preset,
                "firstFrame": int(f0) + 1,
                "lastFrame": int(f1) + 1,
                "inPlace": True,
                "ground": False,
                "mirror": is_mirror,
            }
            clip = MotionClip(model, spec, bvh)
            info = analyze_phrase_window(
                model,
                clip,
                skeleton,
                first_frame=f0,
                last_frame=f1,
                musical_beats=musical_beats,
                native_bpm=round(native_bpm * scale, 2),
                in_place=True,
            )
            stem_name = f"{bvh_path.stem}_mirror" if is_mirror else bvh_path.stem
            pid = _safe_unique_id(stem_name)
            entry = {
                "id": pid,
                "file": rel_file,
                "fileSha256": bvh.source_hash,
                "preset": clip_preset,
                "inPlace": True,
                "mirror": is_mirror,
                "downbeatFrame": int(f0) + 1,
                "totalFrames": int(n_frames),
                "sourceFps": round(float(fps), 3),
                "license": clip_license,
                "tags": tags,
                **info,
            }
            phrases.append(entry)

    library = {
        "version": 1,
        "targetBpm": float(target_bpm),
        "tempoScale": scale,
        "includeMirror": bool(include_mirror),
        "phraseCount": len(phrases),
        "phrases": phrases,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(library, ensure_ascii=False, indent=2) + "\n")
    return library


def compose_hybrid_score(
    library_doc: dict,
    base_score_doc: dict,
    *,
    library_dir: Path | None = None,
    base_score_dir: Path | None = None,
    out_score_dir: Path | None = None,
    add_upper_accents: bool = False,
    remix_upper: bool = False,
    remix_rate: float = 0.40,
    exclude_licenses: list[str] | set[str] | None = None,
    preferred_tags: list[str] | set[str] | None = None,
    section_energy_overrides: dict[str, float] | None = None,
    recency_window: int = 5,
    beam_width: int = 12,
    clip_speed: float = 1.0,
    seed: int = 0,
):
    """既存score.jsonの楽曲・セクション・表情・目線を維持し、反復ループを防ぎながらフルルーチンを滑らかに編成する。

    - デフォルトでは add_upper_accents=False とし、実ダンサーの腕・肩・頭を数式ポーズで上書きしない。
    - remix_upper=True で外部BVH同士の上下半身クロスリミックスを自動編成し、組み合わせバリエーションを増幅する。
    - exclude_licenses で商用利用不可ライセンス等を除外可能。
    - 直近 recency_window 枠内の同一素材再利用を強く抑制するビーム探索で、全素材を多彩に展開する。
    """
    from move_library import MOVES

    raw_phrases = library_doc.get("phrases", [])
    excluded = set(exclude_licenses or ())
    phrases = [p for p in raw_phrases if p.get("license", "") not in excluded]
    if not phrases:
        raise ValueError("モーションライブラリに条件を満たすフレーズがありません")

    pref_tags = {t.lower() for t in (preferred_tags or ())}
    rng = np.random.default_rng(int(seed))
    music_bpm = float(base_score_doc["music"]["bpm"])
    doc = copy.deepcopy(base_score_doc)
    doc["stageCenter"] = {"maxRadius": 0.45, "returnRate": 0.35}

    preserved_phrases = set(doc.get("phrases", {}))
    slots = []
    overrides = section_energy_overrides or {}
    for sec_idx, sec in enumerate(doc["sections"]):
        target_e = float(
            overrides.get(sec["id"], SECTION_ENERGY.get(sec["kind"], 0.55))
        )
        for mv_idx, mv in enumerate(sec["moves"]):
            if mv.get("move") in preserved_phrases:
                continue
            span = float(mv["endBeat"] - mv["startBeat"])
            slots.append((sec_idx, mv_idx, sec["kind"], target_e, span, mv))

    n_slots = len(slots)
    n_ph = len(phrases)

    orig_clips = copy.deepcopy(doc.get("clips", {}))
    reserved = set(MOVES) | set(doc.get("phrases", {})) | set(orig_clips.keys())
    id_map: dict[tuple[str, int, int], str] = {}
    used_clips: dict[str, dict] = {}

    if n_slots == 0:
        # 置換対象スロットが無くても既存クリップ参照の除外ライセンス検査・パス再基準化は必ず実行する
        for sec in doc["sections"]:
            for mv in sec["moves"]:
                for ref_key in ("move", "upperMove"):
                    ref_id = mv.get(ref_key)
                    if ref_id and ref_id not in used_clips and ref_id in orig_clips:
                        oc = copy.deepcopy(orig_clips[ref_id])
                        if oc.get("license", "") in excluded:
                            raise ValueError(
                                f"既存参照クリップ {ref_id!r} のライセンス {oc.get('license')!r} が除外対象です"
                            )
                        if (
                            "file" in oc
                            and base_score_dir is not None
                            and out_score_dir is not None
                        ):
                            abs_oc = (Path(base_score_dir) / oc["file"]).resolve()
                            oc["file"] = os.path.relpath(abs_oc, Path(out_score_dir).resolve())
                        used_clips[ref_id] = oc
        if used_clips:
            doc["clips"] = used_clips
        return doc

    # 単項コスト: セクションエネルギー一致 + 尺適合度 + テンポ適合度 + タグ優先
    unary = np.zeros((n_slots, n_ph), dtype=np.float64)
    jitter = rng.uniform(0.0, 0.03, size=(n_slots, n_ph)) if seed != 0 else np.zeros((n_slots, n_ph))
    for t, (_, _, _, target_e, span, _) in enumerate(slots):
        for i, ph in enumerate(phrases):
            e_cost = abs(ph["energy"] - target_e) * 2.0
            bpm_ratio = abs(ph["nativeBpm"] - music_bpm) / max(40.0, music_bpm)
            bpm_cost = bpm_ratio * 0.8
            span_ratio = abs(ph["beats"] - span) / max(2.0, span)
            span_cost = span_ratio * 3.0
            tag_cost = 0.0
            if pref_tags:
                ph_tags = {str(x).lower() for x in ph.get("tags", ())}
                if not (ph_tags & pref_tags):
                    tag_cost = 0.65
            # 背面時間が長いクリップはアップカットで背中が映りやすいため緩やかに減点
            ff = float(ph.get("frontFacingFraction", 1.0))
            back_cost = max(0.0, 0.80 - ff) * 2.2
            # 高エネルギー区間では実ハンド速度(m/s)が高いキレのある振付を優遇
            hand_spd = float(ph.get("metrics", {}).get("meanHandSpeed", 0.9))
            speed_bonus = max(0.0, 1.25 - hand_spd) * 0.70 if target_e >= 0.65 else 0.0
            unary[t, i] = e_cost + bpm_cost + span_cost + tag_cost + back_cost + speed_bonus + float(jitter[t, i])

    target_clip_speed = max(0.75, min(1.85, float(clip_speed)))

    def _resolve_window(ph: dict, slot_span_beats: float | None) -> tuple[int, int, bool]:
        """スロット尺と目標再生速度に対応する (firstFrame, lastFrame, boundary_shifted) を探索前に確定する。"""
        base_f0 = max(1, int(ph["firstFrame"]))
        base_f1 = max(base_f0 + 1, int(ph["lastFrame"]))
        total_f = int(ph.get("totalFrames", 0))
        src_fps = float(ph.get("sourceFps", 0.0))
        if (
            abs(target_clip_speed - 1.0) > 1e-6
            and total_f > 0
            and src_fps > 0.0
            and slot_span_beats is not None
            and slot_span_beats > 0.0
        ):
            slot_sec = float(slot_span_beats) * 60.0 / max(40.0, music_bpm)
            desired_span = int(round(slot_sec * target_clip_speed * src_fps))
            cur_span = base_f1 - base_f0
            if desired_span > cur_span and total_f > cur_span + 2:
                center = 0.5 * (base_f0 + base_f1)
                half = 0.5 * desired_span
                new_f0 = int(round(center - half))
                new_f1 = int(round(center + half))
                if new_f0 < 1:
                    new_f1 += 1 - new_f0
                    new_f0 = 1
                if new_f1 > total_f:
                    new_f0 = max(1, new_f0 - (new_f1 - total_f))
                    new_f1 = total_f
                if new_f1 > new_f0:
                    return new_f0, new_f1, (new_f0 != base_f0 or new_f1 != base_f1)
        return base_f0, base_f1, False

    slot_windows: list[list[tuple[int, int, bool]]] = [
        [_resolve_window(ph, span) for ph in phrases]
        for (_, _, _, _, span, _) in slots
    ]

    # 遷移コスト行列: 境界窓が索引済み署名と一致する組のみ姿勢・速度一致コストを評価する
    trans = np.zeros((n_ph, n_ph), dtype=np.float64)
    for i in range(n_ph):
        for j in range(n_ph):
            trans[i, j] = transition_cost(phrases[i]["exit"], phrases[j]["entry"])
    neutral_trans = float(np.median(trans)) if trans.size else 0.0

    # 決定論的ビーム探索（2クリップ往復ピンポンを完全に防ぐ履歴ペナルティ付き）
    beam: list[tuple[float, tuple[int, ...], tuple[int, ...]]] = []
    for i in range(n_ph):
        counts = [0] * n_ph
        counts[i] = 1
        beam.append((float(unary[0, i]), (i,), tuple(counts)))
    beam.sort(key=lambda x: (x[0], x[1]))
    beam = beam[:beam_width]

    for t in range(1, n_slots):
        next_candidates = []
        for cost_so_far, path, counts in beam:
            prev_i = path[-1]
            prev_shifted = slot_windows[t - 1][prev_i][2]
            recent = path[-recency_window:] if recency_window > 0 else ()
            recent_ids = [phrases[k]["id"] for k in recent]
            recent_files = [phrases[k]["file"] for k in recent]
            for j in range(n_ph):
                cur_shifted = slot_windows[t][j][2]
                t_cost = neutral_trans if (prev_shifted or cur_shifted) else float(trans[prev_i, j])
                step_cost = float(t_cost + unary[t, j])
                id_j = phrases[j]["id"]
                f_j = phrases[j]["file"]
                if id_j in recent_ids:
                    dist_back = len(recent_ids) - (len(recent_ids) - 1 - recent_ids[::-1].index(id_j))
                    step_cost += 6.0 / float(dist_back)
                elif f_j in recent_files:
                    # 同一ファイルのミラー版は別バリエーションとして活かしつつ直連続のみ抑制
                    dist_back = len(recent_files) - (len(recent_files) - 1 - recent_files[::-1].index(f_j))
                    step_cost += 2.5 / float(dist_back)
                step_cost += counts[j] * 0.45
                new_counts = list(counts)
                new_counts[j] += 1
                next_candidates.append((cost_so_far + step_cost, path + (j,), tuple(new_counts)))
        next_candidates.sort(key=lambda x: (x[0], x[1]))
        pruned = []
        per_last: dict[int, int] = {}
        for cand in next_candidates:
            last_id = cand[1][-1]
            if per_last.get(last_id, 0) >= 2:
                continue
            per_last[last_id] = per_last.get(last_id, 0) + 1
            pruned.append(cand)
            if len(pruned) >= beam_width:
                break
        beam = pruned

    chosen = list(beam[0][1])

    def _register_clip(ph: dict, slot_span_beats: float | None = None, window: tuple[int, int] | None = None) -> str:
        orig_cid = ph["id"]
        if window is not None:
            first_f, last_f = window
        else:
            first_f, last_f, _ = _resolve_window(ph, slot_span_beats)
        reg_key = (orig_cid, first_f, last_f)
        if reg_key not in id_map:
            cid = re.sub(r"[^A-Za-z0-9_-]", "_", orig_cid)
            if not cid or not cid[0].isalpha():
                cid = "clip_" + cid
            base_cid = cid
            suffix = 1
            while cid in reserved or cid in used_clips:
                cid = f"clip_{base_cid}_{suffix}"
                suffix += 1
            id_map[reg_key] = cid
        cid = id_map[reg_key]
        if cid not in used_clips:
            file_ref = ph["file"]
            if library_dir is not None and out_score_dir is not None:
                abs_file = (Path(library_dir) / ph["file"]).resolve()
                file_ref = os.path.relpath(abs_file, Path(out_score_dir).resolve())
            clip_entry = {
                "file": file_ref,
                "preset": ph.get("preset", "auto"),
                "firstFrame": first_f,
                "lastFrame": last_f,
                "inPlace": bool(ph.get("inPlace", True)),
                "license": ph.get("license", "LicenseRef-External-Mocap"),
            }
            if ph.get("mirror"):
                clip_entry["mirror"] = True
            if "beatMap" in ph:
                clip_entry["beatMap"] = ph["beatMap"]
            used_clips[cid] = clip_entry
        return cid

    recent_upper_files: list[str] = []
    upper_use_counts: dict[str, int] = {}
    clamped_remix_rate = max(0.0, min(1.0, float(remix_rate)))

    for idx, (sec_idx, mv_idx, sec_kind, target_e, span, orig_mv) in enumerate(slots):
        ph_idx = chosen[idx]
        ph = phrases[ph_idx]
        win_f0, win_f1, _ = slot_windows[idx][ph_idx]
        cid = _register_clip(ph, span, window=(win_f0, win_f1))
        mv = doc["sections"][sec_idx]["moves"][mv_idx]
        orig_name = mv["move"]
        mv["move"] = cid
        for k in ("step", "weightShift", "turnDegrees", "mirror"):
            mv.pop(k, None)
        if not mv.get("hand") and not mv.get("handStyle"):
            mv["handStyle"] = infer_hand_style(ph.get("tags", ()))
        if add_upper_accents and orig_name in UPPER_ACCENT_MOVES:
            mv["upperMove"] = orig_name
            mv.pop("upperMirror", None)
        elif remix_upper and len({p["file"] for p in phrases}) >= 2:
            # 高エネルギー区間ほど上下半身クロスリミックスを積極的に採用
            eff_rate = (
                min(1.0, max(clamped_remix_rate, min(0.85, clamped_remix_rate * 1.35)))
                if sec_kind in ("Chorus", "PreChorus")
                else clamped_remix_rate
            )
            # 決定論的にリミックス対象スロットを決定
            slot_roll = ((idx * 2654435761 + int(seed) * 40503) & 0xFFFF) / 65536.0
            if eff_rate > 0.0 and (eff_rate >= 1.0 or slot_roll < eff_rate):
                best_u = None
                best_cost = float("inf")
                for cand_u in phrases:
                    if cand_u["file"] == ph["file"]:
                        continue
                    u_e = float(cand_u.get("upperEnergy", cand_u["energy"]))
                    u_cost = abs(u_e - target_e) * 1.8
                    u_cost += abs(cand_u["nativeBpm"] - ph["nativeBpm"]) / max(40.0, music_bpm) * 0.9
                    u_cost += abs(cand_u["beats"] - span) / max(2.0, span) * 1.5
                    if cand_u["file"] in recent_upper_files[-4:]:
                        u_cost += 3.5
                    u_cost += upper_use_counts.get(cand_u["id"], 0) * 0.5
                    if u_cost < best_cost:
                        best_cost = u_cost
                        best_u = cand_u
                if best_u is not None:
                    ucid = _register_clip(best_u, span)
                    mv["upperMove"] = ucid
                    mv.pop("upperMirror", None)
                    recent_upper_files.append(best_u["file"])
                    upper_use_counts[best_u["id"]] = upper_use_counts.get(best_u["id"], 0) + 1

    # 既存スコアから残存しているクリップ参照（例: upperMove）の定義を保持し、相対パス再基準化＋除外ライセンス拒否を行う
    for sec in doc["sections"]:
        for mv in sec["moves"]:
            for ref_key in ("move", "upperMove"):
                ref_id = mv.get(ref_key)
                if ref_id and ref_id not in used_clips and ref_id in orig_clips:
                    oc = copy.deepcopy(orig_clips[ref_id])
                    if oc.get("license", "") in excluded:
                        raise ValueError(
                            f"既存参照クリップ {ref_id!r} のライセンス {oc.get('license')!r} が除外対象です"
                        )
                    if (
                        "file" in oc
                        and base_score_dir is not None
                        and out_score_dir is not None
                    ):
                        abs_oc = (Path(base_score_dir) / oc["file"]).resolve()
                        oc["file"] = os.path.relpath(abs_oc, Path(out_score_dir).resolve())
                    used_clips[ref_id] = oc

    if used_clips:
        doc["clips"] = used_clips
    return doc


def arrange_score_from_song_ir(
    library_doc: dict,
    song_ir_doc: dict,
    *,
    library_dir: Path | None = None,
    base_score_dir: Path | None = None,
    out_score_dir: Path | None = None,
    title: str = "Auto Arranged Dance",
    phrase_beats: int | None = None,
    tempo_multiplier: float = 1.0,
    clip_speed: float = 1.0,
    first_beat_override: float | None = None,
    remix_upper: bool = False,
    remix_rate: float = 0.35,
    add_upper_accents: bool = False,
    preferred_tags: list[str] | set[str] | None = None,
    exclude_licenses: list[str] | set[str] | None = None,
    seed: int = 0,
):
    """Song Structure IR (song_ir.json) とモーションライブラリから全曲振付スコアを自動編成する。

    tempo_multiplier=2.0 を指定すると、倍テン曲（例: 103 BPM 推定の 206 BPM 電波ポップ）へ
    倍テン拍グリッドで同期する。
    """
    t_mult = max(0.5, min(2.0, float(tempo_multiplier)))
    bpm = max(40.0, float(song_ir_doc.get("bpm", 120.0)) * t_mult)
    ts = song_ir_doc.get("timeSignature") or [4, 4]
    beats_per_bar = max(1, min(16, int(ts[0])))
    fps = float(song_ir_doc.get("fps", 24.0))
    frames = int(song_ir_doc.get("frames", 240))
    duration_sec = float(song_ir_doc.get("durationSeconds", frames / max(1.0, fps)))
    # 曲の正確なダウンビート位相を保持（冒頭の短いピックアップはコンパイラ側でアウフタクト接続する）
    offset_sec = (
        float(first_beat_override)
        if first_beat_override is not None
        else float(song_ir_doc.get("firstBeatSeconds", 0.0))
    )
    if phrase_beats is None:
        lib_beats = [int(p.get("beats", 4)) for p in library_doc.get("phrases", []) if p.get("beats")]
        step_beats = max(2, int(round(float(np.median(lib_beats))))) if lib_beats else 4
    else:
        step_beats = max(2, int(phrase_beats))

    raw_total_beats = round(max(0.0, duration_sec - offset_sec) * bpm / 60.0, 3)
    if raw_total_beats <= 0.0:
        raise ValueError("曲の有効尺が 0 拍以下です（firstBeatSeconds が曲長以上です）")
    total_beats = raw_total_beats

    raw_sections = song_ir_doc.get("sections") or []
    sections = []
    energy_overrides: dict[str, float] = {}
    cursor_beat = 0.0

    def _split_moves(start_b: float, end_b: float) -> list[dict]:
        moves = []
        b = start_b
        while b < end_b - 1e-6:
            nxt = min(end_b, b + float(step_beats))
            # 末尾に 1.5 拍未満の極小端数が残るなら前スロットへ吸収
            if end_b - nxt < 1.5 and end_b - nxt > 1e-6:
                nxt = end_b
            moves.append(
                {
                    "move": "beat_bounce",
                    "startBeat": round(b, 3),
                    "endBeat": round(nxt, 3),
                    "expression": {"name": "happy", "weight": 0.28},
                }
            )
            b = nxt
        return moves

    if raw_sections:
        for idx, s in enumerate(raw_sections):
            label_raw = str(s.get("label", "verse")).lower()
            kind = _SONG_IR_SECTION_MAP.get(label_raw, "Verse")
            sf = int(s.get("startFrame", 0))
            ef = int(s.get("endFrame", frames))
            sb = cursor_beat if idx == 0 else max(cursor_beat, round((sf / max(1.0, fps) - offset_sec) * bpm / 60.0, 3))
            eb = total_beats if idx == len(raw_sections) - 1 else min(total_beats, round((ef / max(1.0, fps) - offset_sec) * bpm / 60.0, 3))
            if eb - sb < 1.0:
                continue
            sid = f"sec-{idx:02d}-{kind.lower()}"
            moves = _split_moves(sb, eb)
            if not moves:
                continue
            sections.append(
                {
                    "id": sid,
                    "kind": kind,
                    "startBeat": round(sb, 3),
                    "endBeat": round(eb, 3),
                    "moves": moves,
                }
            )
            if "meanEnergy" in s:
                energy_overrides[sid] = float(np.clip(float(s["meanEnergy"]), 0.1, 1.0))
            cursor_beat = eb

    if not sections:
        sid = "sec-00-chorus"
        sections = [
            {
                "id": sid,
                "kind": "Chorus",
                "startBeat": 0.0,
                "endBeat": round(total_beats, 3),
                "moves": _split_moves(0.0, total_beats),
            }
        ]
        mean_e = float(song_ir_doc.get("energySummary", {}).get("mean", 0.75))
        energy_overrides[sid] = float(np.clip(mean_e, 0.1, 1.0))

    base_score = {
        "version": 1,
        "title": title,
        "music": {
            "bpm": round(bpm, 3),
            "beatsPerBar": beats_per_bar,
            "offsetSeconds": round(offset_sec, 4),
        },
        "durationBeats": round(sections[-1]["endBeat"], 3),
        "sections": sections,
    }

    arranged = compose_hybrid_score(
        library_doc,
        base_score,
        library_dir=library_dir,
        out_score_dir=out_score_dir,
        add_upper_accents=add_upper_accents,
        remix_upper=remix_upper,
        remix_rate=remix_rate,
        exclude_licenses=exclude_licenses,
        preferred_tags=preferred_tags,
        section_energy_overrides=energy_overrides,
        clip_speed=clip_speed,
        seed=seed,
    )

    # 編成サマリー統計を集計
    all_moves = [m for sec in arranged["sections"] for m in sec["moves"]]
    clips_map = arranged.get("clips", {})
    mirrored_slots = sum(
        1 for m in all_moves if clips_map.get(m["move"], {}).get("mirror", False)
    )
    remixed_slots = sum(
        1 for m in all_moves if m.get("upperMove") in clips_map
    )
    unique_base_files = len(
        {clips_map[m["move"]]["file"] for m in all_moves if m["move"] in clips_map}
    )
    report = {
        "schemaVersion": 1,
        "kind": "dance_arrangement_report",
        "bpm": round(bpm, 3),
        "sections": len(arranged["sections"]),
        "totalSlots": len(all_moves),
        "uniqueClipsUsed": len(clips_map),
        "uniqueSourceFiles": unique_base_files,
        "mirroredSlots": mirrored_slots,
        "upperRemixedSlots": remixed_slots,
        "licenses": sorted({c.get("license", "") for c in clips_map.values()}),
    }
    return arranged, report
