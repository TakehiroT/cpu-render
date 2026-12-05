"""外部モーキャプ（BVH/glTF）を拍解析・姿勢速度マッチング付きフレーズライブラリへ索引化し、ハイブリッド振付を編成する。"""

from __future__ import annotations

import hashlib
import json
import math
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
    "Intro": 0.28,
    "Verse": 0.48,
    "PreChorus": 0.68,
    "Chorus": 0.90,
    "Bridge": 0.42,
    "Outro": 0.25,
}

# 上半身キメジェスチャーとしてハイブリッド重ね掛けに適したアイドル語彙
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
    """腰基準の相対3D位置と速度を並べた姿勢・速度署名ベクトル（24〜36次元）を返す。"""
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
    return {"pos": [round(float(x), 5) for x in pos_vec], "vel": [round(float(x), 5) for x in vel_vec]}


def transition_cost(exit_sig: dict, entry_sig: dict, *, vel_weight: float = 0.22) -> float:
    """先行フレーズ終端と後続フレーズ開始の姿勢・速度差コスト（小さいほど滑らかにつながる）。"""
    p_out = np.asarray(exit_sig["pos"], dtype=np.float64)
    p_in = np.asarray(entry_sig["pos"], dtype=np.float64)
    v_out = np.asarray(exit_sig["vel"], dtype=np.float64)
    v_in = np.asarray(entry_sig["vel"], dtype=np.float64)
    pos_dist = float(np.linalg.norm(p_out - p_in))
    vel_dist = float(np.linalg.norm(v_out - v_in))
    return pos_dist + vel_weight * vel_dist


def _detect_beats_and_map(
    hips_y: np.ndarray,
    foot_l_y: np.ndarray,
    foot_r_y: np.ndarray,
    hand_speed: np.ndarray,
    fps: float,
    target_beats: int,
):
    """腰バウンス・接地インパクト・手先ヒットから固有BPMと単調beatMapを推定する。"""
    n = len(hips_y)
    if n < 8:
        return float(target_beats * 60.0 / max(0.5, n / max(1.0, fps))), [[0.0, 0.0], [1.0, 1.0]]

    # 1. 腰の下向き加速度（バウンス底のオンビート感）
    dy = np.gradient(hips_y) * fps
    ddy = np.gradient(dy) * fps
    bounce_imp = np.maximum(0.0, ddy)  # 底で上向き加速度が最大＝沈み切りの拍

    # 2. 足接地インパクト（足が低位置へ減速する瞬間）
    foot_imp = np.zeros(n, dtype=np.float64)
    for fy in (foot_l_y, foot_r_y):
        v = np.gradient(fy) * fps
        a = np.gradient(v) * fps
        low_mask = fy <= (np.percentile(fy, 35) + 0.06)
        foot_imp += np.where(low_mask, np.maximum(0.0, a), 0.0)

    # 3. 手先の減速ヒット（キメで止まる瞬間）
    hand_hit = np.maximum(0.0, -np.gradient(hand_speed) * fps)

    def _norm(arr):
        s = float(np.std(arr))
        return (arr - float(np.mean(arr))) / s if s > 1e-8 else np.zeros_like(arr)

    onset = np.maximum(0.0, 0.45 * _norm(bounce_imp) + 0.35 * _norm(foot_imp) + 0.20 * _norm(hand_hit))

    # 自己相関で固有BPMを [75, 160] BPM の範囲から推定
    min_lag = max(4, int(round(fps * 60.0 / 160.0)))
    max_lag = min(n // 2, int(round(fps * 60.0 / 75.0)))
    best_lag = int(round(n / max(1.0, float(target_beats))))
    best_corr = -1.0
    if max_lag > min_lag:
        for lag in range(min_lag, max_lag + 1):
            c = float(np.dot(onset[:-lag], onset[lag:])) / max(1, n - lag)
            if c > best_corr:
                best_corr = c
                best_lag = lag
    native_bpm = float(np.clip(60.0 * fps / max(1.0, float(best_lag)), 75.0, 160.0))

    # 各音楽拍（1..target_beats-1）の近傍 ±20% 窓内で最も強い運動アクセントを探して beatMap を構築
    # 局所速度が極端に歪まないよう各拍のずれを ±0.16拍以内に制限し、厳密単調増加を保証する
    beat_map = [[0.0, 0.0]]
    prev_y = 0.0
    for k in range(1, target_beats):
        mx = k / float(target_beats)
        expected_idx = mx * (n - 1)
        win = max(2, int(round(0.16 * (n - 1) / float(target_beats))))
        lo = max(1, int(round(expected_idx)) - win)
        hi = min(n - 2, int(round(expected_idx)) + win)
        if hi >= lo:
            local = onset[lo : hi + 1]
            # 期待位置への緩やかな事前バイアスを加え、ノイズしかない区間では等速を保つ
            offsets = np.arange(lo, hi + 1) - expected_idx
            prior = np.exp(-0.5 * (offsets / max(1.0, win * 0.6)) ** 2)
            peak = lo + int(np.argmax(local * (0.65 + 0.35 * prior)))
            sy = peak / float(n - 1)
        else:
            sy = mx
        # 厳密単調増加かつ過度な伸縮を防ぐ安全クランプ
        min_step = 0.55 / float(target_beats)
        max_step = 1.45 / float(target_beats)
        sy = float(np.clip(sy, prev_y + min_step, min(1.0 - (target_beats - k) * min_step, prev_y + max_step)))
        beat_map.append([round(mx, 5), round(sy, 5)])
        prev_y = sy
    beat_map.append([1.0, 1.0])
    return round(native_bpm, 2), beat_map


def analyze_phrase_window(
    model,
    clip,
    skeleton: Skeleton,
    *,
    first_frame: int,
    last_frame: int,
    target_beats: int = 8,
    in_place: bool = True,
):
    """リターゲット済みクリップの指定フレーム区間を解析し、拍・エネルギー・ステップ数・姿勢署名を返す。"""
    step = float(clip.bvh.step)
    fps = 1.0 / max(1e-6, step)
    count = max(2, last_frame - first_frame + 1)
    start_t = first_frame * step
    end_t = last_frame * step

    # inPlace 時の全体水平ドリフトを算出
    travel = np.zeros(3, dtype=np.float64)
    if in_place and hasattr(clip, "mapping") and "hips" in clip.mapping:
        hip_src = clip.mapping["hips"]
        motion_delta = clip.bvh.pose(last_frame)[hip_src][:3, 3] - clip.bvh.pose(first_frame)[hip_src][:3, 3]
        travel = clip.rig.scale * (clip.rig.yaw @ motion_delta)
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

    # 手先軌道長と速度
    dl = np.linalg.norm(np.diff(hl_arr, axis=0), axis=1)
    dr = np.linalg.norm(np.diff(hr_arr, axis=0), axis=1)
    hand_speed = np.concatenate(([0.0], (dl + dr) * 0.5 * fps))
    hand_path_per_beat = float((np.sum(dl) + np.sum(dr)) * 0.5 / max(1.0, float(target_beats)))

    # ステップ数（左右の足の離地→接地イベント回数）
    steps = 0
    for foot_arr in (fl_arr, fr_arr):
        y = foot_arr[:, 1]
        floor_est = float(np.percentile(y, 15))
        lifted = False
        for yi in y:
            if not lifted and yi > floor_est + 0.065:
                lifted = True
            elif lifted and yi <= floor_est + 0.035:
                steps += 1
                lifted = False
    bars = max(0.5, float(target_beats) / 4.0)
    steps_per_bar = float(steps / bars)

    proxy = body_proxy_for_model(model)
    dyn = measure_pose_dynamics(skeleton, worlds_seq, proxy)
    native_bpm, beat_map = _detect_beats_and_map(
        hips_arr[:, 1], fl_arr[:, 1], fr_arr[:, 1], hand_speed, fps, target_beats
    )

    # エネルギー指標 (0..1)
    raw_energy = (
        0.35 * min(1.0, hand_path_per_beat / 0.45)
        + 0.25 * min(1.0, dyn["hipsVerticalRange"] / 0.18)
        + 0.20 * min(1.0, dyn["hipsHorizontalRange"] / 0.35)
        + 0.20 * min(1.0, steps_per_bar / 4.0)
    )
    energy = round(float(np.clip(raw_energy, 0.0, 1.0)), 4)

    entry_sig = _pose_signature(skeleton, worlds_seq[0], worlds_seq[min(1, count - 1)], step)
    exit_sig = _pose_signature(skeleton, worlds_seq[max(0, count - 2)], worlds_seq[-1], step)

    return {
        "firstFrame": int(first_frame) + 1,
        "lastFrame": int(last_frame) + 1,
        "beats": int(target_beats),
        "nativeBpm": native_bpm,
        "beatMap": beat_map,
        "energy": energy,
        "metrics": {
            "stepsPerBar": round(steps_per_bar, 2),
            "handPathMetresPerBeat": round(hand_path_per_beat, 4),
            "hipsHorizontalRange": round(dyn["hipsHorizontalRange"], 4),
            "hipsVerticalRange": round(dyn["hipsVerticalRange"], 4),
            "pelvisRollDegRange": round(dyn["pelvisRollDegRange"], 2),
            "aPoseFraction": round(dyn["aPoseFraction"], 4),
        },
        "entry": entry_sig,
        "exit": exit_sig,
    }


def index_directory(
    model,
    directory: Path,
    out_path: Path,
    *,
    preset: str = "actorcore",
    phrase_beats: int = 4,
    target_bpm: float = 100.0,
    license_id: str = "LicenseRef-External-Mocap",
):
    """フォルダ内の外部BVH群をフレーズ解析して決定論的なモーションライブラリ索引JSONを生成する。"""
    from scene import MotionClip

    directory = Path(directory).resolve()
    out_path = Path(out_path).resolve()
    skeleton = Skeleton(model)
    phrases = []
    used_ids: set[str] = set()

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

    bvh_files = sorted(directory.glob("*.bvh"))
    for bvh_path in bvh_files:
        bvh = BVH(bvh_path, "absolute", spherical=True)
        n_frames = len(bvh.frames)
        fps = 1.0 / max(1e-6, float(bvh.step))
        # 目標BPMに合わせた1フレーズの等倍フレーム長（過度な早送り/スローを避ける）
        ideal_frames = int(round(phrase_beats * 60.0 / max(40.0, float(target_bpm)) * fps))
        usable_start = min(8, max(0, n_frames // 20))
        usable_end = max(usable_start + 2, n_frames - 1 - min(6, n_frames // 30))
        usable_len = usable_end - usable_start + 1
        if usable_len < 16:
            continue

        windows = []
        if usable_len >= int(ideal_frames * 1.75):
            # 1クリップから等倍速度の複数フレーズを切り出す
            n_win = min(3, max(2, usable_len // ideal_frames))
            stride = max(1, (usable_len - ideal_frames) // max(1, n_win - 1))
            for wi in range(n_win):
                f0 = usable_start + wi * stride
                f1 = min(usable_end, f0 + ideal_frames - 1)
                if f1 - f0 >= 16:
                    windows.append((f0, f1, phrase_beats))
        elif usable_len >= int(ideal_frames * 0.70):
            f1 = min(usable_end, usable_start + ideal_frames - 1)
            windows.append((usable_start, f1, phrase_beats))
        else:
            actual_beats = max(2, int(round(usable_len / fps * target_bpm / 60.0)))
            windows.append((usable_start, usable_end, actual_beats))

        rel_file = os.path.relpath(bvh_path, out_path.parent)
        stem = bvh_path.stem
        for idx, win in enumerate(windows):
            if len(win) == 3:
                f0, f1, beats_val = win
            else:
                f0, f1 = win
                beats_val = phrase_beats
            spec = {
                "file": rel_file,
                "preset": preset,
                "firstFrame": int(f0) + 1,
                "lastFrame": int(f1) + 1,
                "inPlace": True,
                "ground": False,
            }
            clip = MotionClip(model, spec, bvh)
            info = analyze_phrase_window(
                model,
                clip,
                skeleton,
                first_frame=f0,
                last_frame=f1,
                target_beats=beats_val,
                in_place=True,
            )
            raw_pid = f"{stem}_{idx:02d}" if len(windows) > 1 else stem
            pid = _safe_unique_id(raw_pid)
            phrases.append(
                {
                    "id": pid,
                    "file": rel_file,
                    "fileSha256": bvh.source_hash,
                    "preset": preset,
                    "inPlace": True,
                    "license": license_id,
                    **info,
                }
            )

    library = {
        "version": 1,
        "targetBpm": float(target_bpm),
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
    out_score_dir: Path | None = None,
    add_upper_accents: bool = True,
):
    """既存score.jsonの楽曲・セクション・表情・目線を維持し、Viterbi最適化で実モーキャプ土台＋上半身キメを合成する。"""
    import copy

    phrases = library_doc.get("phrases", [])
    if not phrases:
        raise ValueError("モーションライブラリにフレーズがありません")

    music_bpm = float(base_score_doc["music"]["bpm"])
    doc = copy.deepcopy(base_score_doc)
    doc["stageCenter"] = {"maxRadius": 0.45, "returnRate": 0.35}

    # セクションごとのスロット一覧（4〜8拍単位）を構築
    slots = []
    for sec_idx, sec in enumerate(doc["sections"]):
        target_e = SECTION_ENERGY.get(sec["kind"], 0.55)
        for mv_idx, mv in enumerate(sec["moves"]):
            span = float(mv["endBeat"] - mv["startBeat"])
            slots.append((sec_idx, mv_idx, target_e, span, mv))

    n_slots = len(slots)
    n_ph = len(phrases)

    # 単項コスト: セクションエネルギー一致 + テンポ適合度 + 尺適合度（倍速/半速の歪みを強く抑制）
    unary = np.zeros((n_slots, n_ph), dtype=np.float64)
    for t, (_, _, target_e, span, _) in enumerate(slots):
        for i, ph in enumerate(phrases):
            e_cost = abs(ph["energy"] - target_e) * 2.0
            bpm_ratio = abs(ph["nativeBpm"] - music_bpm) / max(40.0, music_bpm)
            bpm_cost = bpm_ratio * 1.2
            span_ratio = abs(ph["beats"] - span) / max(2.0, span)
            span_cost = span_ratio * 3.5
            unary[t, i] = e_cost + bpm_cost + span_cost

    # 遷移コスト行列: 姿勢・速度一致コスト + 同一ファイル連続ペナルティ
    trans = np.zeros((n_ph, n_ph), dtype=np.float64)
    for i in range(n_ph):
        for j in range(n_ph):
            c = transition_cost(phrases[i]["exit"], phrases[j]["entry"])
            if i == j:
                c += 1.6
            elif phrases[i]["file"] == phrases[j]["file"]:
                c += 0.45
            trans[i, j] = c

    # Viterbi DP（決定論的最小コスト経路）
    dp = np.full((n_slots, n_ph), 1e18, dtype=np.float64)
    back = np.zeros((n_slots, n_ph), dtype=np.int64)
    dp[0] = unary[0]
    for t in range(1, n_slots):
        for j in range(n_ph):
            costs = dp[t - 1] + trans[:, j]
            best_i = int(np.argmin(costs))
            dp[t, j] = costs[best_i] + unary[t, j]
            back[t, j] = best_i

    chosen = [0] * n_slots
    chosen[-1] = int(np.argmin(dp[-1]))
    for t in range(n_slots - 2, -1, -1):
        chosen[t] = int(back[t + 1, chosen[t + 1]])

    # 選ばれたクリップだけを doc["clips"] へ登録し、組込語彙・既存フレーズとの衝突を避けてハイブリッド化
    from move_library import MOVES

    reserved = set(MOVES) | set(doc.get("phrases", {}))
    id_map: dict[str, str] = {}
    used_clips = {}
    for idx, (sec_idx, mv_idx, _, _, orig_mv) in enumerate(slots):
        ph = phrases[chosen[idx]]
        orig_cid = ph["id"]
        if orig_cid not in id_map:
            cid = re.sub(r"[^A-Za-z0-9_-]", "_", orig_cid)
            if not cid or not cid[0].isalpha():
                cid = "clip_" + cid
            base_cid = cid
            suffix = 1
            while cid in reserved or cid in used_clips:
                cid = f"clip_{base_cid}_{suffix}"
                suffix += 1
            id_map[orig_cid] = cid
        cid = id_map[orig_cid]
        if cid not in used_clips:
            file_ref = ph["file"]
            if library_dir is not None and out_score_dir is not None:
                abs_file = (Path(library_dir) / ph["file"]).resolve()
                file_ref = os.path.relpath(abs_file, Path(out_score_dir).resolve())
            used_clips[cid] = {
                "file": file_ref,
                "preset": ph.get("preset", "actorcore"),
                "firstFrame": max(1, int(ph["firstFrame"])),
                "lastFrame": max(2, int(ph["lastFrame"])),
                "inPlace": bool(ph.get("inPlace", True)),
                "beatMap": ph["beatMap"],
                "license": ph.get("license", "LicenseRef-External-Mocap"),
            }
        mv = doc["sections"][sec_idx]["moves"][mv_idx]
        orig_name = mv["move"]
        # 採取フレーズはそのまま残し、自前語彙を実モーキャプ土台へ置き換える
        if orig_name in doc.get("phrases", {}):
            continue
        mv["move"] = cid
        # 外部クリップで未対応の自前移動/反転パラメータをクリアする
        for k in ("step", "weightShift", "turnDegrees", "mirror"):
            mv.pop(k, None)
        # キメ拍のアイドル語彙は上半身重ね掛け (upperMove) として残す
        if add_upper_accents and orig_name in UPPER_ACCENT_MOVES:
            mv["upperMove"] = orig_name

    if used_clips:
        doc["clips"] = used_clips
    return doc
