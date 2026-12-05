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

    entry_sig = _pose_signature(skeleton, worlds_seq[0], worlds_seq[min(1, count - 1)], step)
    exit_sig = _pose_signature(skeleton, worlds_seq[max(0, count - 2)], worlds_seq[-1], step)

    return {
        "firstFrame": int(first_frame) + 1,
        "lastFrame": int(last_frame) + 1,
        "beats": int(musical_beats),
        "nativeBpm": float(native_bpm),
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
    phrase_beats: int = 8,
    target_bpm: float = 104.0,
    tempo_scale: float = 1.0,
    license_id: str = "LicenseRef-External-Mocap",
):
    """フォルダ内の外部BVH群をダウンビート頭出し済みのフルルーチン（等速・無歪み）として索引化する。

    tempo_scale=2.0 を指定すると、8拍フルルーチンを曲の倍テン4拍枠（例: 104 BPM曲の倍テン208 BPM）
    へ丸ごと等倍収容するよう musical_beats を半減して登録する。
    """
    from scene import MotionClip

    directory = Path(directory).resolve()
    out_path = Path(out_path).resolve()
    skeleton = Skeleton(model)
    bones = skeleton.bones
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

    scale = max(0.5, min(4.0, float(tempo_scale)))
    musical_beats = max(2, int(round(phrase_beats / scale)))

    bvh_files = sorted(directory.glob("*.bvh"))
    for bvh_path in bvh_files:
        bvh = BVH(bvh_path, "absolute", spherical=True)
        n_frames = len(bvh.frames)
        if n_frames < 16:
            continue
        fps = 1.0 / max(1e-6, float(bvh.step))
        rel_file = os.path.relpath(bvh_path, out_path.parent)

        # 全フレームを仮サンプリングしてダウンビート(1拍目)と固有BPMを精密検出
        full_spec = {
            "file": rel_file,
            "preset": preset,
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
        dl = np.linalg.norm(np.diff(hl, axis=0), axis=1)
        dr = np.linalg.norm(np.diff(hr, axis=0), axis=1)
        hand_speed = np.concatenate(([0.0], (dl + dr) * 0.5 * fps))
        native_bpm, downbeat_f, period = detect_tempogram_and_downbeat(hips_y, hand_speed, fps)

        # 検出ダウンビートを1拍目として、フルルーチン（phrase_beats 拍分）を途切れさせず切り出す
        f0 = max(0, min(n_frames - 16, downbeat_f))
        span_f = int(round(phrase_beats * period))
        f1 = min(n_frames - 1, f0 + span_f)
        if f1 - f0 < 15:
            f0, f1 = 0, n_frames - 1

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
            musical_beats=musical_beats,
            native_bpm=round(native_bpm * scale, 2),
            in_place=True,
        )
        pid = _safe_unique_id(bvh_path.stem)
        phrases.append(
            {
                "id": pid,
                "file": rel_file,
                "fileSha256": bvh.source_hash,
                "preset": preset,
                "inPlace": True,
                "downbeatFrame": int(f0) + 1,
                "license": license_id,
                **info,
            }
        )

    library = {
        "version": 1,
        "targetBpm": float(target_bpm),
        "tempoScale": scale,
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
    add_upper_accents: bool = False,
    recency_window: int = 5,
    beam_width: int = 12,
):
    """既存score.jsonの楽曲・セクション・表情・目線を維持し、反復ループを防ぎながらフルルーチンを滑らかに編成する。

    - デフォルトでは add_upper_accents=False とし、実ダンサーの腕・肩・頭を数式ポーズで上書きしない。
    - 直近 recency_window 枠内の同一素材再利用を強く抑制するビーム探索で、全素材を多彩に展開する。
    """
    from move_library import MOVES

    phrases = library_doc.get("phrases", [])
    if not phrases:
        raise ValueError("モーションライブラリにフレーズがありません")

    music_bpm = float(base_score_doc["music"]["bpm"])
    doc = copy.deepcopy(base_score_doc)
    doc["stageCenter"] = {"maxRadius": 0.45, "returnRate": 0.35}

    slots = []
    for sec_idx, sec in enumerate(doc["sections"]):
        target_e = SECTION_ENERGY.get(sec["kind"], 0.55)
        for mv_idx, mv in enumerate(sec["moves"]):
            span = float(mv["endBeat"] - mv["startBeat"])
            slots.append((sec_idx, mv_idx, target_e, span, mv))

    n_slots = len(slots)
    n_ph = len(phrases)

    # 単項コスト: セクションエネルギー一致 + 尺適合度 + テンポ適合度
    unary = np.zeros((n_slots, n_ph), dtype=np.float64)
    for t, (_, _, target_e, span, _) in enumerate(slots):
        for i, ph in enumerate(phrases):
            e_cost = abs(ph["energy"] - target_e) * 2.0
            bpm_ratio = abs(ph["nativeBpm"] - music_bpm) / max(40.0, music_bpm)
            bpm_cost = bpm_ratio * 0.8
            span_ratio = abs(ph["beats"] - span) / max(2.0, span)
            span_cost = span_ratio * 3.0
            unary[t, i] = e_cost + bpm_cost + span_cost

    # 遷移コスト行列: 姿勢・速度一致コスト
    trans = np.zeros((n_ph, n_ph), dtype=np.float64)
    for i in range(n_ph):
        for j in range(n_ph):
            trans[i, j] = transition_cost(phrases[i]["exit"], phrases[j]["entry"])

    # 決定論的ビーム探索（2クリップ往復ピンポンを完全に防ぐ履歴ペナルティ付き）
    # 各ビーム状態: (累積コスト, 選択インデックス列, 使用回数タプル)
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
            recent = path[-recency_window:] if recency_window > 0 else ()
            recent_files = [phrases[k]["file"] for k in recent]
            for j in range(n_ph):
                step_cost = float(trans[prev_i, j] + unary[t, j])
                # 直近 recency_window 枠内の同一素材再使用を強く抑制（直近ほど高ペナルティ）
                f_j = phrases[j]["file"]
                if f_j in recent_files:
                    # 最後の出現位置からの距離（1=直前, 2=2つ前...）
                    dist_back = len(recent_files) - (len(recent_files) - 1 - recent_files[::-1].index(f_j))
                    step_cost += 6.0 / float(dist_back)
                # 全体を通じた偏り防止（使用済み回数に比例した軽いペナルティ）
                step_cost += counts[j] * 0.45
                new_counts = list(counts)
                new_counts[j] += 1
                next_candidates.append((cost_so_far + step_cost, path + (j,), tuple(new_counts)))
        # 末尾クリップごとに最良の1経路を残しつつ上位 beam_width 本へ絞る（決定論的タイブレーク）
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
            clip_entry = {
                "file": file_ref,
                "preset": ph.get("preset", "actorcore"),
                "firstFrame": max(1, int(ph["firstFrame"])),
                "lastFrame": max(2, int(ph["lastFrame"])),
                "inPlace": bool(ph.get("inPlace", True)),
                "license": ph.get("license", "LicenseRef-External-Mocap"),
            }
            if "beatMap" in ph:
                clip_entry["beatMap"] = ph["beatMap"]
            used_clips[cid] = clip_entry
        mv = doc["sections"][sec_idx]["moves"][mv_idx]
        orig_name = mv["move"]
        if orig_name in doc.get("phrases", {}):
            continue
        mv["move"] = cid
        for k in ("step", "weightShift", "turnDegrees", "mirror"):
            mv.pop(k, None)
        if add_upper_accents and orig_name in UPPER_ACCENT_MOVES:
            mv["upperMove"] = orig_name

    if used_clips:
        doc["clips"] = used_clips
    return doc
