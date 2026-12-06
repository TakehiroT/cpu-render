"""Song Structure IR・スタイルプロファイル・審美クリティックから全曲カット割りとカメラを純関数設計する。"""

import copy
import hashlib
import json
import math
from bisect import bisect_left
from functools import cache
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator

from blink import rebase_scene
from scene_io import require
from song_structure import (
    _loads_strict_json,
    _read_json_bytes_bounded,
    _require_strict_int,
    _to_finite_float,
    _write_new_json_atomic,
    evaluate_energy_at,
    validate_song_structure,
)

SHOT_SIZE_TO_INTENT = {
    "closeup": "face",
    "bust": "bust",
    "medium": "full_body",
    "full": "full_body",
}
SHOT_SIZES = ("closeup", "bust", "medium", "full")

# セクション種別ごとの標準拍数・ショットサイズ語彙・カメラモーション傾向
_SECTION_PRESETS = {
    "intro": {
        "targetBeats": 8,
        "sizes": ("full", "medium", "bust"),
        "motions": ("dolly", "crane", "static"),
        "fov": 38.0,
        "motionProb": 0.65,
    },
    "verse": {
        "targetBeats": 6,
        "sizes": ("medium", "bust", "closeup", "medium"),
        "motions": ("static", "dolly", "orbit"),
        "fov": 40.0,
        "motionProb": 0.50,
    },
    "pre_chorus": {
        "targetBeats": 4,
        "sizes": ("bust", "closeup", "medium"),
        "motions": ("dolly", "orbit", "crane"),
        "fov": 36.0,
        "motionProb": 0.75,
    },
    "chorus": {
        "targetBeats": 3,
        "sizes": ("closeup", "full", "bust", "medium"),
        "motions": ("orbit", "dolly", "crane"),
        "fov": 44.0,
        "motionProb": 0.90,
    },
    "drop": {
        "targetBeats": 2,
        "sizes": ("closeup", "full", "bust"),
        "motions": ("orbit", "dolly", "crane"),
        "fov": 46.0,
        "motionProb": 0.95,
    },
    "bridge": {
        "targetBeats": 6,
        "sizes": ("closeup", "bust", "full"),
        "motions": ("orbit", "static", "crane"),
        "fov": 35.0,
        "motionProb": 0.60,
    },
    "outro": {
        "targetBeats": 8,
        "sizes": ("medium", "full"),
        "motions": ("dolly", "crane", "static"),
        "fov": 38.0,
        "motionProb": 0.70,
    },
}

_SIZE_DISTANCE_SCALE = {
    "closeup": 0.52,
    "bust": 0.74,
    "medium": 1.00,
    "full": 1.32,
}
_SIZE_ELEVATION_OFFSET = {
    "closeup": 0.12,
    "bust": 0.06,
    "medium": 0.0,
    "full": -0.04,
}


@cache
def _shot_list_validator():
    schema_path = Path(__file__).with_name("auto_director.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


@cache
def _scene_validator():
    schema_path = Path(__file__).with_name("scene.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def _deterministic_rng(seed: int, tag: str):
    h = hashlib.sha256(f"cpu-render:auto_director:v1:{int(seed)}:{tag}".encode("utf-8")).digest()
    entropy = [int.from_bytes(h[k : k + 4], "little") for k in range(0, 32, 4)]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def _exit_yaw(shot: dict) -> float:
    """orbit モーション終了時点の実効カメラ方位角を返す。"""
    yaw = float(shot["yawDegrees"])
    if shot.get("motionType") == "orbit":
        yaw += float(shot["motionAmount"])
    return yaw


def _is_jump_cut(prev_shot: dict, curr_shot: dict) -> bool:
    """同一サイズまたは同一 intent かつ前ショット終了角との差が 20° 未満をジャンプカットと判定する。"""
    same_framing = (
        prev_shot["shotSize"] == curr_shot["shotSize"]
        or prev_shot["intent"] == curr_shot["intent"]
    )
    return same_framing and abs(float(curr_shot["yawDegrees"]) - _exit_yaw(prev_shot)) < 20.0


def _compute_summary(shots: list[dict], fps: float) -> dict:
    durs = [(s["endFrame"] - s["startFrame"]) / fps for s in shots]
    moving = sum(1 for s in shots if s["motionType"] != "static")
    drop_hits = sum(1 for s in shots if s["isDropCut"])
    return {
        "shotCount": len(shots),
        "meanShotSeconds": round(float(np.mean(durs)), 4),
        "minShotSeconds": round(float(np.min(durs)), 4),
        "maxShotSeconds": round(float(np.max(durs)), 4),
        "motionFraction": round(float(moving) / float(len(shots)), 4),
        "dropCutsHit": int(drop_hits),
    }


def validate_shot_list(doc: dict) -> dict:
    """Shot List IR のスキーマ・区間連続性・最短尺・ドリー安全域・ジャンプカット禁止を厳格検証する。"""
    require(
        isinstance(doc, dict) and doc.get("kind") == "auto_director_shot_list",
        "$.kind",
        "auto_director_shot_list 形式の JSON が必要です",
    )
    first_err = next(_shot_list_validator().iter_errors(doc), None)
    if first_err is not None:
        path = ".".join(map(str, first_err.path)) or "$"
        raise ValueError(f"Shot List IR スキーマ違反 ({path}): {first_err.message}")

    frames = _require_strict_int(doc["frames"], "$.frames")
    min_shot_f = _require_strict_int(doc["minShotFrames"], "$.minShotFrames")
    effective_min_f = min(min_shot_f, frames)
    shots = doc["shots"]
    require(shots[0]["startFrame"] == 0, "$.shots[0].startFrame", "先頭ショットはフレーム0開始が必要です")
    seen_cams = set()
    for i, s in enumerate(shots):
        idx = _require_strict_int(s["index"], f"$.shots[{i}].index")
        sf = _require_strict_int(s["startFrame"], f"$.shots[{i}].startFrame")
        ef = _require_strict_int(s["endFrame"], f"$.shots[{i}].endFrame")
        require(idx == i, f"$.shots[{i}].index", "ショット index は 0 始まりの連番が必要です")
        cam_name = s["cameraName"]
        require(cam_name not in seen_cams, f"$.shots[{i}].cameraName", f"cameraName が重複しています: {cam_name}")
        seen_cams.add(cam_name)
        require(0 <= sf < ef <= frames, f"$.shots[{i}]", "ショット区間が不正です")
        require(
            ef - sf >= effective_min_f,
            f"$.shots[{i}]",
            f"ショット長 ({ef - sf}f) が最短尺 ({effective_min_f}f) 未満です",
        )
        require(
            s["intent"] == SHOT_SIZE_TO_INTENT[s["shotSize"]],
            f"$.shots[{i}].intent",
            "intent と shotSize の対応が一致しません",
        )
        for key in ("yawDegrees", "distance", "elevation", "fov", "motionAmount"):
            _to_finite_float(s[key], f"$.shots[{i}].{key}")
        dist = float(s["distance"])
        m_amt = float(s["motionAmount"])
        if s["motionType"] == "static":
            require(
                abs(m_amt) <= 1e-9,
                f"$.shots[{i}].motionAmount",
                "static ショットの motionAmount は 0.0 が必要です",
            )
        elif s["motionType"] == "dolly":
            require(
                m_amt <= 0.45 * dist + 1e-6,
                f"$.shots[{i}].motionAmount",
                f"dolly-in ({m_amt}m) が安全上限 (0.45 * distance = {0.45 * dist:.3f}m) を超えています",
            )
        if i > 0:
            require(
                sf == shots[i - 1]["endFrame"],
                f"$.shots[{i}].startFrame",
                "ショット区間は隙間なく連続している必要があります",
            )
            require(
                not _is_jump_cut(shots[i - 1], s),
                f"$.shots[{i}]",
                "連続するジャンプカット（同一サイズ/intent・実効角度差20度未満）が検出されました",
            )
    require(
        shots[-1]["endFrame"] == frames,
        "$.shots[-1].endFrame",
        "末尾ショットは総フレーム数で終わる必要があります",
    )
    require(
        doc["summary"]["shotCount"] == len(shots),
        "$.summary.shotCount",
        "summary.shotCount が shots 配列長と一致しません",
    )
    return doc


def repair_shot_list(doc: dict, *, max_iters: int = 8) -> dict:
    """有界かつ厳密冪等 (repair(repair(x)) == repair(x)) なショットリスト修復パス。

    - 短尺ショットをすべて（上限 len(shots) の内側ループで）隣接ショットへ統合し、ドロップ境界を優先維持
    - orbit 終了角を含む実効角度差でジャンプカットを検出し安全領域内で解消
    - dolly/crane 移動量を距離比で安全クランプし、index/cameraName/summary を再計算
    """
    require(
        isinstance(doc, dict) and isinstance(doc.get("shots"), list) and len(doc["shots"]) >= 1,
        "$",
        "修復対象の shots 配列が必要です",
    )
    out = copy.deepcopy(doc)
    frames = _require_strict_int(out["frames"], "$.frames")
    fps = _to_finite_float(out["fps"], "$.fps")
    min_shot_f = _require_strict_int(out["minShotFrames"], "$.minShotFrames")
    effective_min_f = min(min_shot_f, frames)
    shots = out["shots"]

    for i, s in enumerate(shots):
        require(isinstance(s, dict), f"$.shots[{i}]", "ショット要素はオブジェクトが必要です")
        require(s.get("shotSize") in SHOT_SIZE_TO_INTENT, f"$.shots[{i}].shotSize", "未対応の shotSize です")
        _require_strict_int(s.get("startFrame"), f"$.shots[{i}].startFrame")
        _require_strict_int(s.get("endFrame"), f"$.shots[{i}].endFrame")
        for key in ("yawDegrees", "distance", "elevation", "fov", "motionAmount"):
            _to_finite_float(s.get(key), f"$.shots[{i}].{key}")

    for _ in range(max_iters):
        changed = False
        # 1) 区間の連続性・境界正規化
        if shots[0]["startFrame"] != 0:
            shots[0]["startFrame"] = 0
            changed = True
        for i in range(1, len(shots)):
            if shots[i]["startFrame"] != shots[i - 1]["endFrame"]:
                shots[i]["startFrame"] = shots[i - 1]["endFrame"]
                changed = True
        if shots[-1]["endFrame"] != frames:
            shots[-1]["endFrame"] = frames
            changed = True
        valid_shots = [s for s in shots if s["endFrame"] > s["startFrame"]]
        if len(valid_shots) != len(shots):
            shots = valid_shots
            changed = True

        # 2) 最短尺未満のショットをすべて統合（上限 len(shots) で必ず収束）
        merge_budget = len(shots)
        while len(shots) > 1 and merge_budget > 0:
            merge_budget -= 1
            short_idx = None
            short_len = effective_min_f
            for i, s in enumerate(shots):
                dur = s["endFrame"] - s["startFrame"]
                if dur < short_len:
                    short_len = dur
                    short_idx = i
            if short_idx is None:
                break
            if short_idx == 0:
                # 先頭を次へ統合（開始フレームは 0 に移るため次ショットのドロップ印は解除）
                shots[1]["startFrame"] = shots[0]["startFrame"]
                shots[1]["isDropCut"] = bool(shots[0]["isDropCut"])
                shots.pop(0)
            elif short_idx == len(shots) - 1:
                shots[-2]["endFrame"] = shots[-1]["endFrame"]
                shots.pop()
            else:
                # ドロップ境界が短尺の開始点にある場合は直後へ統合してドロップ開始点を極力維持
                if shots[short_idx]["isDropCut"] and not shots[short_idx + 1]["isDropCut"]:
                    shots[short_idx]["endFrame"] = shots[short_idx + 1]["endFrame"]
                    shots.pop(short_idx + 1)
                else:
                    prev_dur = shots[short_idx - 1]["endFrame"] - shots[short_idx - 1]["startFrame"]
                    next_dur = shots[short_idx + 1]["endFrame"] - shots[short_idx + 1]["startFrame"]
                    # 次がドロップ開始点なら直前へ吸収してドロップ開始フレームを守る
                    if shots[short_idx + 1]["isDropCut"] or prev_dur <= next_dur:
                        shots[short_idx - 1]["endFrame"] = shots[short_idx]["endFrame"]
                        shots.pop(short_idx)
                    else:
                        shots[short_idx + 1]["startFrame"] = shots[short_idx]["startFrame"]
                        shots[short_idx + 1]["isDropCut"] = bool(shots[short_idx]["isDropCut"])
                        shots.pop(short_idx)
            changed = True

        # 3) カメラ幾何・モーション安全クランプ + orbit 終端角を含むジャンプカット解消
        for i, s in enumerate(shots):
            yaw = max(-80.0, min(80.0, round(float(s["yawDegrees"]), 3)))
            dist = max(0.45, min(12.0, round(float(s["distance"]), 4)))
            elev = max(-0.5, min(1.2, round(float(s["elevation"]), 4)))
            fov = max(24.0, min(65.0, round(float(s["fov"]), 3)))
            intent = SHOT_SIZE_TO_INTENT[s["shotSize"]]
            m_type = s["motionType"]
            if m_type == "static":
                m_amt = 0.0
            elif m_type == "dolly":
                m_amt = round(max(-0.5 * dist, min(0.35 * dist, float(s["motionAmount"]))), 4)
            elif m_type == "crane":
                max_crane = 0.35 * max(0.3, dist)
                m_amt = round(max(-max_crane, min(max_crane, float(s["motionAmount"]))), 4)
            else:  # orbit
                m_amt = round(max(-45.0, min(45.0, float(s["motionAmount"]))), 3)

            if (
                yaw != s["yawDegrees"]
                or dist != s["distance"]
                or elev != s["elevation"]
                or fov != s["fov"]
                or intent != s["intent"]
                or m_amt != s["motionAmount"]
            ):
                s["yawDegrees"] = yaw
                s["distance"] = dist
                s["elevation"] = elev
                s["fov"] = fov
                s["intent"] = intent
                s["motionAmount"] = m_amt
                changed = True

            if i > 0 and _is_jump_cut(shots[i - 1], s):
                ref_yaw = _exit_yaw(shots[i - 1])
                cand_plus = round(min(80.0, ref_yaw + 35.0), 3)
                cand_minus = round(max(-80.0, ref_yaw - 35.0), 3)
                # より大きく離れた側を採用し、確実に 20° 以上の実効角度差を作る
                new_yaw = (
                    cand_plus
                    if abs(cand_plus - ref_yaw) >= abs(cand_minus - ref_yaw)
                    else cand_minus
                )
                s["yawDegrees"] = new_yaw
                changed = True

        if not changed:
            break

    for i, s in enumerate(shots):
        s["index"] = i
        s["cameraName"] = f"ad_shot_{i:03d}"

    out["shots"] = shots
    out["summary"] = _compute_summary(shots, fps)
    return validate_shot_list(out)


def _snap_to_nearest(target: int, candidates: list[int], max_dist: int):
    if not candidates:
        return None
    pos = bisect_left(candidates, target)
    best = None
    best_d = max_dist + 1
    for idx in (pos - 1, pos):
        if 0 <= idx < len(candidates):
            d = abs(candidates[idx] - target)
            if d < best_d:
                best_d = d
                best = candidates[idx]
    return best


def plan_shot_list(
    song_ir: dict,
    *,
    song_ir_sha256: str,
    subject_node=None,
    base_distance: float = 2.4,
    style_profile=None,
    style_profile_sha256=None,
    critic_doc=None,
    critic_sha256=None,
    seed: int = 0,
    min_shot_seconds: float = 1.2,
) -> dict:
    """Song Structure IR から全曲のカット割り・カメラ設計を決定論的純関数で生成する。"""
    validate_song_structure(song_ir)
    seed = _require_strict_int(seed, "$.seed")
    min_shot_seconds = _to_finite_float(min_shot_seconds, "$.minShotSeconds")
    require(0.25 <= min_shot_seconds <= 10.0, "$.minShotSeconds", "min-shot-sec は 0.25〜10.0 秒の範囲で指定してください")
    base_distance = _to_finite_float(base_distance, "$.baseDistance")
    require(0.6 <= base_distance <= 10.0, "$.baseDistance", "base_distance が範囲外です")

    fps = float(song_ir["fps"])
    frames = int(song_ir["frames"])
    bpm = float(song_ir["bpm"])
    beat_frames = [int(b["frame"]) for b in song_ir["beats"]]
    drop_frames = {int(d["frame"]) for d in song_ir["drops"]}
    phrase_bounds = [int(p) for p in song_ir["phraseBoundaries"]]
    min_shot_frames = max(1, round(min_shot_seconds * fps))
    frames_per_beat = max(1.0, (60.0 / bpm) * fps)

    pace_scale = 1.0
    motion_bias = 0.0
    if style_profile is not None:
        from aesthetic_critic import validate_style_profile

        validate_style_profile(style_profile)
        ref_med = float(style_profile["cutDurationSeconds"]["median"])
        default_med = max(min_shot_seconds, 4.0 * 60.0 / bpm)
        pace_scale = max(0.55, min(1.8, ref_med / default_med))
        me = style_profile.get("motionEnergy")
        if isinstance(me, dict) and "mean" in me:
            me_mean = float(me["mean"])
            if me.get("unit") == "meters_per_sec":
                motion_bias = max(-0.35, min(0.35, (me_mean - 0.35) * 0.5))
            else:
                motion_bias = max(-0.35, min(0.35, (me_mean - 0.12) * 1.5))

    critic_weights = None
    critic_predict = None
    if critic_doc is not None:
        from aesthetic_critic import (
            predict_critic_bonus_from_weights,
            prepare_critic_weights,
        )

        critic_weights = prepare_critic_weights(critic_doc)
        critic_predict = predict_critic_bonus_from_weights

    # 1) セクション・ドロップ・拍・歌詞境界から決定論カット点を生成
    cut_points = {0}
    for sec in song_ir["sections"]:
        cut_points.add(int(sec["startFrame"]))
    for df in drop_frames:
        if 0 < df < frames:
            cut_points.add(df)

    for sec in song_ir["sections"]:
        sf, ef = int(sec["startFrame"]), int(sec["endFrame"])
        label = sec["label"]
        preset = _SECTION_PRESETS.get(label, _SECTION_PRESETS["verse"])
        target_beats = max(2, round(preset["targetBeats"] * pace_scale))
        target_step = max(min_shot_frames, round(target_beats * frames_per_beat))
        cursor = sf
        while cursor + target_step < ef - min_shot_frames // 2:
            ideal = cursor + target_step
            near_drop = _snap_to_nearest(ideal, sorted(drop_frames), int(round(1.5 * frames_per_beat)))
            near_phrase = _snap_to_nearest(ideal, phrase_bounds, int(round(1.5 * frames_per_beat)))
            near_beat = _snap_to_nearest(ideal, beat_frames, int(round(frames_per_beat)))
            chosen = None
            for cand in (near_drop, near_phrase, near_beat, ideal):
                if cand is not None and cursor + min_shot_frames <= cand <= ef - min_shot_frames:
                    chosen = int(cand)
                    break
            if chosen is None:
                break
            cut_points.add(chosen)
            cursor = chosen

    ordered_cuts = sorted(c for c in cut_points if 0 <= c < frames)
    if not ordered_cuts or ordered_cuts[0] != 0:
        ordered_cuts = [0, *ordered_cuts]
    boundaries = [*ordered_cuts, frames]

    # 2) 各ショットの演出・カメラパラメータを決定論生成
    rng = _deterministic_rng(seed, "shots")
    sec_by_frame = song_ir["sections"]

    def _section_at(frame_num: int) -> str:
        for s in sec_by_frame:
            if s["startFrame"] <= frame_num < s["endFrame"]:
                return s["label"]
        return sec_by_frame[-1]["label"]

    raw_shots = []
    prev_shot = None
    for idx, (sf, ef) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        sec_label = _section_at(sf)
        is_drop = sf in drop_frames
        preset = _SECTION_PRESETS["drop"] if is_drop else _SECTION_PRESETS.get(sec_label, _SECTION_PRESETS["verse"])
        mid_f = (sf + ef - 1) // 2
        energy = evaluate_energy_at(song_ir, mid_f)["total"]

        size_pool = list(preset["sizes"])
        shot_size = size_pool[idx % len(size_pool)]
        prev_size = prev_shot["shotSize"] if prev_shot else None
        if is_drop:
            shot_size = "closeup" if prev_size != "closeup" else "full"
        elif shot_size == prev_size and len(size_pool) > 1:
            shot_size = size_pool[(idx + 1) % len(size_pool)]

        base_yaw = float(rng.choice([-42.0, -24.0, -10.0, 12.0, 28.0, 44.0]))
        if prev_shot is not None:
            ref_yaw = _exit_yaw(prev_shot)
            same_framing = (
                shot_size == prev_shot["shotSize"]
                or SHOT_SIZE_TO_INTENT[shot_size] == prev_shot["intent"]
            )
            if same_framing and abs(base_yaw - ref_yaw) < 25.0:
                base_yaw = ref_yaw + 36.0 if ref_yaw <= 15.0 else ref_yaw - 36.0
        base_yaw = max(-68.0, min(68.0, base_yaw))
        dist = round(max(0.45, base_distance * _SIZE_DISTANCE_SCALE[shot_size]), 4)
        elev = round(_SIZE_ELEVATION_OFFSET[shot_size] + float(rng.uniform(-0.04, 0.05)), 4)

        if critic_weights is not None:
            variants = (
                (base_yaw, dist, elev),
                (max(-68.0, base_yaw - 14.0), max(0.45, dist * 0.92), elev + 0.03),
                (min(68.0, base_yaw + 14.0), max(0.45, dist * 0.92), elev - 0.02),
                (base_yaw * 0.6, dist * 1.08, elev + 0.04),
                (max(-68.0, min(68.0, base_yaw * 1.2)), max(0.45, dist * 0.86), elev),
            )
            best_v = variants[0]
            best_bonus = -math.inf
            for v_yaw, v_dist, v_elev in variants:
                if prev_shot is not None:
                    same_f = (
                        shot_size == prev_shot["shotSize"]
                        or SHOT_SIZE_TO_INTENT[shot_size] == prev_shot["intent"]
                    )
                    if same_f and abs(v_yaw - _exit_yaw(prev_shot)) < 22.0:
                        continue
                pseudo_params = {
                    "yawDegrees": max(-35.0, min(35.0, v_yaw)),
                    "distance": max(0.75, min(1.35, v_dist / max(0.5, base_distance))),
                    "elevation": max(-0.16, min(0.16, v_elev)),
                    "lightGain": 1.0,
                    "lightYawDegrees": 0.0,
                    "motionOffsetFrames": 0,
                }
                bonus = float(critic_predict(critic_weights, pseudo_params, scale=1.0))
                if bonus > best_bonus:
                    best_bonus = bonus
                    best_v = (v_yaw, v_dist, v_elev)
            base_yaw, dist, elev = best_v[0], round(best_v[1], 4), round(best_v[2], 4)

        # カメラモーション決定（dolly/crane は距離比で安全上限クランプ）
        m_prob = max(0.0, min(1.0, preset["motionProb"] + motion_bias + 0.12 * (energy - 0.5)))
        if float(rng.random()) <= m_prob:
            non_static = [m for m in preset["motions"] if m != "static"] or ["orbit"]
            motion_type = str(non_static[int(rng.integers(0, len(non_static)))])
            sign = 1.0 if idx % 2 == 0 else -1.0
            if motion_type == "orbit":
                motion_amount = round(sign * (10.0 + 18.0 * energy), 3)
            elif motion_type == "dolly":
                dolly_sign = -1.0 if sec_label == "outro" else 1.0
                raw_dolly = dolly_sign * min(0.32 * dist, 0.15 + 0.25 * energy)
                motion_amount = round(raw_dolly, 4)
            else:  # crane
                raw_crane = sign * min(0.30 * dist, 0.12 + 0.20 * energy)
                motion_amount = round(raw_crane, 4)
        else:
            motion_type = "static"
            motion_amount = 0.0

        shot_obj = {
            "index": idx,
            "cameraName": f"ad_shot_{idx:03d}",
            "startFrame": int(sf),
            "endFrame": int(ef),
            "sectionLabel": sec_label,
            "shotSize": shot_size,
            "intent": SHOT_SIZE_TO_INTENT[shot_size],
            "yawDegrees": round(float(base_yaw), 3),
            "distance": round(float(dist), 4),
            "elevation": round(float(elev), 4),
            "fov": round(float(preset["fov"]), 3),
            "motionType": motion_type,
            "motionAmount": float(motion_amount),
            "isDropCut": bool(is_drop),
        }
        raw_shots.append(shot_obj)
        prev_shot = shot_obj

    draft = {
        "schemaVersion": 1,
        "kind": "auto_director_shot_list",
        "songIrSha256": song_ir_sha256,
        "styleProfileSha256": style_profile_sha256,
        "criticSha256": critic_sha256,
        "seed": seed,
        "fps": fps,
        "frames": frames,
        "minShotFrames": min_shot_frames,
        "subjectNode": subject_node,
        "summary": _compute_summary(raw_shots, fps),
        "shots": raw_shots,
    }
    return repair_shot_list(draft)


def _static_vec3(value, default):
    """静的 3 要素配列またはキーフレーム dict から初期フレームの 3 次元ベクトルを取り出す。"""
    if isinstance(value, list) and len(value) == 3:
        return np.array(value, dtype=np.float64)
    if isinstance(value, dict) and isinstance(value.get("keys"), list) and value["keys"]:
        first_v = value["keys"][0].get("value")
        if isinstance(first_v, list) and len(first_v) == 3:
            return np.array(first_v, dtype=np.float64)
    return np.array(default, dtype=np.float64)


def _infer_base_camera_frame(base_doc: dict, subject_node):
    """先頭ショットのカメラと被写体ノードから、targetNode 規約を厳守して基準座標系を推定する。

    Returns:
        (world_target, target_offset, dist, base_dir, near, far, use_target_node, target_bone)
    """
    cameras = base_doc.get("cameras", {})
    shots = base_doc.get("shots", [])
    nodes = base_doc.get("nodes", {})
    first_cam = None
    if isinstance(shots, list) and shots and isinstance(cameras, dict):
        first_cam = cameras.get(shots[0].get("camera"))
    if first_cam is None and isinstance(cameras, dict) and cameras:
        first_cam = next(iter(cameras.values()))

    near = float(first_cam.get("near", 0.02)) if isinstance(first_cam, dict) else 0.02
    far = float(first_cam.get("far", 100.0)) if isinstance(first_cam, dict) else 100.0
    cam_t_node = first_cam.get("targetNode") if isinstance(first_cam, dict) else None
    cam_t_bone = first_cam.get("targetBone") if isinstance(first_cam, dict) else None

    def _node_anchor(name):
        nspec = nodes.get(name, {}) if isinstance(nodes, dict) else {}
        return _static_vec3(nspec.get("translation"), [0.0, 0.0, 0.0])

    # 被写体ノードが指定され、元カメラの targetNode と一致する場合のみ targetNode/targetBone を継承
    use_target_node = None
    target_bone = None
    if subject_node is not None and subject_node in nodes:
        if cam_t_node == subject_node:
            use_target_node = subject_node
            target_bone = cam_t_bone
            # エンジン規約: targetNode 付きの target 省略既定値は [0,0,0]（オフセット）
            target_offset = _static_vec3(
                first_cam.get("target") if isinstance(first_cam, dict) else None,
                [0.0, 0.0, 0.0],
            )
            world_target = _node_anchor(subject_node) + target_offset
        elif cam_t_node is None and isinstance(first_cam, dict):
            # 静的カメラの被写体が先頭ショットと一致するならカメラの target を使い、別ノード指定時はそのノード位置を追う
            orig_subjects = shots[0].get("subjects", []) if shots else []
            if not orig_subjects or subject_node in orig_subjects:
                world_target = _static_vec3(first_cam.get("target"), _node_anchor(subject_node))
            else:
                world_target = _node_anchor(subject_node)
            target_offset = world_target.copy()
        else:
            # --subject で元カメラとは別ノードが指定された場合は stale な targetBone を持ち越さず追従
            use_target_node = subject_node
            target_bone = None
            target_offset = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            world_target = _node_anchor(subject_node)
    elif cam_t_node and cam_t_node in nodes:
        use_target_node = cam_t_node
        target_bone = cam_t_bone
        target_offset = _static_vec3(
            first_cam.get("target") if isinstance(first_cam, dict) else None,
            [0.0, 0.0, 0.0],
        )
        world_target = _node_anchor(cam_t_node) + target_offset
    else:
        world_target = _static_vec3(
            first_cam.get("target") if isinstance(first_cam, dict) else None,
            [0.0, 1.0, 0.0],
        )
        target_offset = world_target.copy()

    dist = 2.4
    base_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if isinstance(first_cam, dict) and "eye" in first_cam:
        eye = _static_vec3(first_cam.get("eye"), world_target + np.array([0.0, 0.2, 2.4]))
        vec = eye - world_target
        horiz = np.array([vec[0], 0.0, vec[2]], dtype=np.float64)
        h_norm = float(np.linalg.norm(horiz))
        v_norm = float(np.linalg.norm(vec))
        if v_norm > 0.2:
            dist = max(0.8, min(8.0, v_norm))
        if h_norm > 1e-4:
            base_dir = horiz / h_norm

    return world_target, target_offset, dist, base_dir, near, far, use_target_node, target_bone


def compile_scene_with_shot_list(
    base_doc: dict,
    shot_list: dict,
    *,
    sync_frames: bool = False,
) -> dict:
    """ベース scene.json に Shot List IR のカメラ群と shots 配列をコンパイルして返す（元 doc は不変）。"""
    validate_shot_list(shot_list)
    doc = copy.deepcopy(base_doc)
    scene_fps = float(doc.get("fps", shot_list["fps"]))
    require(
        abs(scene_fps - float(shot_list["fps"])) <= 1e-4,
        "$.fps",
        f"ベースシーンの fps ({scene_fps}) が Song Structure IR の fps ({shot_list['fps']}) と一致しません",
    )
    if sync_frames:
        doc["frames"] = int(shot_list["frames"])
    else:
        require(
            int(doc["frames"]) == int(shot_list["frames"]),
            "$.frames",
            f"ベースシーンの frames ({doc['frames']}) が Song Structure IR ({shot_list['frames']}) と一致しません（--sync-frames で同期可能）",
        )

    subject = shot_list["subjectNode"]
    if subject is not None:
        require(
            subject in doc.get("nodes", {}),
            "$.subjectNode",
            f"指定された被写体ノードがベースシーンに存在しません: {subject}",
        )

    (
        world_target,
        target_offset,
        _,
        base_dir,
        near,
        far,
        use_target_node,
        target_bone,
    ) = _infer_base_camera_frame(doc, subject)

    # 再 arrange 時に前回の自動生成カメラ (ad_shot_*) が残骸として残らないよう掃除
    cameras = {
        k: v
        for k, v in dict(doc.get("cameras", {})).items()
        if not k.startswith("ad_shot_")
    }
    compiled_shots = []
    for s in shot_list["shots"]:
        rad = math.radians(float(s["yawDegrees"]))
        c, sn = math.cos(rad), math.sin(rad)
        rot_dir = np.array(
            [
                c * base_dir[0] + sn * base_dir[2],
                0.0,
                -sn * base_dir[0] + c * base_dir[2],
            ],
            dtype=np.float64,
        )
        eye_vec = world_target + rot_dir * float(s["distance"])
        eye_vec[1] = max(0.15, float(eye_vec[1] + float(s["elevation"])))

        cam_spec = {
            "eye": [round(float(x), 5) for x in eye_vec],
            "target": [round(float(x), 5) for x in (target_offset if use_target_node else world_target)],
            "fov": float(s["fov"]),
            "near": near,
            "far": far,
        }
        if use_target_node:
            cam_spec["targetNode"] = use_target_node
            if target_bone:
                cam_spec["targetBone"] = target_bone
        if s["motionType"] == "orbit":
            cam_spec["motion"] = {
                "type": "orbit",
                "degrees": float(s["motionAmount"]),
                "ease": "easeInOut",
            }
        elif s["motionType"] == "dolly":
            cam_spec["motion"] = {
                "type": "dolly",
                "meters": float(s["motionAmount"]),
                "ease": "easeInOut",
            }
        elif s["motionType"] == "crane":
            # 床下への沈み込みを防ぐため下降量を eye.y - 0.15 以内へ制限
            crane_m = float(s["motionAmount"])
            if crane_m < 0.0:
                crane_m = max(crane_m, -(float(eye_vec[1]) - 0.15))
            cam_spec["motion"] = {
                "type": "crane",
                "meters": round(crane_m, 4),
                "ease": "easeInOut",
            }
        cameras[s["cameraName"]] = cam_spec

        shot_entry = {
            "start": int(s["startFrame"]),
            "camera": s["cameraName"],
            "intent": s["intent"],
        }
        if subject is not None:
            shot_entry["subjects"] = [subject]
        compiled_shots.append(shot_entry)

    doc["cameras"] = cameras
    doc["shots"] = compiled_shots

    err = next(_scene_validator().iter_errors(doc), None)
    if err is not None:
        path = ".".join(map(str, err.path)) or "$"
        raise ValueError(f"生成した scene.json が scene.schema.json に違反しています ({path}): {err.message}")
    return doc


def arrange_command(args) -> dict:
    """CLI `cpu-render direct arrange` エントリポイント。"""
    base_path = Path(args.input).resolve()
    require(base_path.is_file(), "$.input", f"ベースシーンが見つかりません: {base_path}")
    base_raw = _read_json_bytes_bounded(base_path, "$.input")
    base_doc = _loads_strict_json(base_raw)
    require(isinstance(base_doc, dict) and "nodes" in base_doc, "$.input", "単一シーン JSON を指定してください")
    base_err = next(_scene_validator().iter_errors(base_doc), None)
    if base_err is not None:
        path = ".".join(map(str, base_err.path)) or "$"
        raise ValueError(f"ベースシーンが scene.schema.json に違反しています ({path}): {base_err.message}")

    song_path = Path(args.song_ir).resolve()
    require(song_path.is_file(), "$.songIr", f"Song Structure IR が見つかりません: {song_path}")
    song_raw = _read_json_bytes_bounded(song_path, "$.songIr")
    song_sha = hashlib.sha256(song_raw).hexdigest()
    song_ir = validate_song_structure(_loads_strict_json(song_raw))

    style_doc = None
    style_sha = None
    if getattr(args, "style", None) is not None:
        sp = Path(args.style).resolve()
        require(sp.is_file(), "$.style", f"スタイルプロファイルが見つかりません: {sp}")
        s_raw = _read_json_bytes_bounded(sp, "$.style")
        style_sha = hashlib.sha256(s_raw).hexdigest()
        style_doc = _loads_strict_json(s_raw)

    critic_doc = None
    critic_sha = None
    if getattr(args, "critic", None) is not None:
        cp = Path(args.critic).resolve()
        require(cp.is_file(), "$.critic", f"審美クリティックが見つかりません: {cp}")
        c_raw = _read_json_bytes_bounded(cp, "$.critic")
        critic_sha = hashlib.sha256(c_raw).hexdigest()
        critic_doc = _loads_strict_json(c_raw)

    out_scene = Path(args.out).resolve()
    shot_list_out = getattr(args, "shot_list_out", None)
    sl_path = Path(shot_list_out).resolve() if shot_list_out is not None else None
    if sl_path is not None:
        require(sl_path != out_scene, "$.shotListOut", "--out と --shot-list-out に同じパスは指定できません")
        require(not sl_path.exists(), "$.shotListOut", f"既存ファイル保護のため新しい出力先を指定してください: {sl_path}")
    require(not out_scene.exists(), "$.out", f"既存ファイル保護のため新しい出力先を指定してください: {out_scene}")

    subject = getattr(args, "subject", None)
    if subject is None:
        existing_shots = base_doc.get("shots", [])
        if existing_shots and existing_shots[0].get("subjects"):
            subject = existing_shots[0]["subjects"][0]
        elif base_doc.get("nodes"):
            # モデルノードがあれば床・背景プリミティブより優先して被写体に選ぶ
            model_nodes = [n for n, spec in base_doc["nodes"].items() if isinstance(spec, dict) and "model" in spec]
            subject = model_nodes[0] if model_nodes else next(iter(base_doc["nodes"].keys()))

    _, _, base_dist, _, _, _, _, _ = _infer_base_camera_frame(base_doc, subject)
    shot_list = plan_shot_list(
        song_ir,
        song_ir_sha256=song_sha,
        subject_node=subject,
        base_distance=base_dist,
        style_profile=style_doc,
        style_profile_sha256=style_sha,
        critic_doc=critic_doc,
        critic_sha256=critic_sha,
        seed=int(args.seed),
        min_shot_seconds=float(args.min_shot_sec),
    )
    compiled = compile_scene_with_shot_list(
        base_doc,
        shot_list,
        sync_frames=bool(getattr(args, "sync_frames", False)),
    )
    rebase_scene(compiled, base_path.parent, out_scene.parent)

    _write_new_json_atomic(out_scene, compiled)
    if sl_path is not None:
        try:
            _write_new_json_atomic(sl_path, shot_list)
        except BaseException:
            out_scene.unlink(missing_ok=True)
            raise

    result = {
        "ok": True,
        "scene": str(out_scene),
        "frames": compiled["frames"],
        "shots": len(compiled["shots"]),
        "summary": shot_list["summary"],
    }
    if sl_path is not None:
        result["shotList"] = str(sl_path)
    return result
