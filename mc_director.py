"""MC IR + TTS実サンプル数から cpu-render シーンJSONと音声キューシートを決定論的に展開する純関数モジュール。

ディスクI/Oやネットワーク呼び出しを一切行わず、同じ入力から常に同一のシーンJSON・音声キューシートを返す。
"""

import copy
import hashlib
import json
import math
import random
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

from mc_ir import (
    EMOTION_WEIGHTS,
    FPS,
    MOVE_SLOTS,
    SAMPLES_PER_FRAME,
    validate_envelope,
)


@lru_cache(maxsize=1)
def _bank_validator():
    schema_path = Path(__file__).with_name("mc_motion_bank.schema.json")
    return Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8")))


def validate_motion_bank(bank):
    """MCモーションバンク(BVH / phrase クリップ定義)をスキーマ検証する。"""
    if bank is None:
        return None
    errors = sorted(_bank_validator().iter_errors(bank), key=lambda e: list(e.path))
    if errors:
        e = errors[0]
        raise ValueError(f"motion_bank スキーマ違反 ({'.'.join(map(str, e.path)) or '$'}): {e.message}")
    for slot, spec in bank["slots"].items():
        if spec["kind"] == "bvh" and spec["lastFrame"] <= spec["firstFrame"]:
            raise ValueError(f"motion_bank.slots.{slot}: lastFrame は firstFrame より大きくしてください")
    return bank


def load_motion_bank(path):
    """ファイルからモーションバンクを読み、内部パスを絶対パスに解決し BVH の step(Frame Time) も事前取得する。"""
    bank_path = Path(path).resolve()
    bank = json.loads(bank_path.read_text(encoding="utf-8"))
    validate_motion_bank(bank)
    resolved = copy.deepcopy(bank)
    for spec in resolved["slots"].values():
        p = Path(spec["file"])
        if not p.is_absolute():
            spec["file"] = str((bank_path.parent / p).resolve())
        if spec["kind"] == "bvh" and "step" not in spec:
            loaded = _load_bvh_for_analysis(spec["file"])
            if loaded is not None:
                spec["step"] = float(loaded[0].step)
    return resolved

# 品質ティア定義（タイミング・動き・乱数には一切影響させない）
RENDER_TIERS = {
    "live_1080p30_hq": {
        "resolution": [1920, 1080],
        "samples": 2,
        "shadowMap": 512,
        "audience_count": 800,
    },
    "live_1080p30": {
        "resolution": [1920, 1080],
        "samples": 1,
        "shadowMap": 512,
        "audience_count": 800,
    },
}

MIN_SHOT_FRAMES = 75  # 2.5秒 @ 30fps
GAP_FRAMES = 9  # 文間の自然な呼吸（0.3秒 = 9コマ = 14,400サンプル）
LEAD_IN_FRAMES = 15  # 冒頭0.5秒の溜め
TAIL_OUT_FRAMES = 18  # 末尾0.6秒の余韻


def _stage_cameras(actor_pos, node, seed):
    """固定4台のライブ中継カメラ定義を生成する（CAM1〜CAM4）。"""
    ax, ay, az = float(actor_pos[0]), float(actor_pos[1]), float(actor_pos[2])
    return {
        # CAM1: センター引き・三脚（アリーナ客席の頭越しに全身＋前景ペンライト）
        "cam1_center_wide": {
            "eye": [ax, ay + 1.68, az + 3.75],
            "targetNode": node,
            "targetBone": "chest",
            "fov": 36,
            "rig": "tripod",
            "follow": {
                "target": {"node": node, "bone": "chest", "offset": [0.0, 0.05, 0.0]},
                "kernel": "exp_causal",
                "lagSeconds": {"pan": 0.30, "tilt": 0.42},
                "windowSeconds": 0.8,
                "anchorSeconds": 1.6,
                "deadzoneDeg": 1.0,
                "prestart": "sample",
            },
            "handheld": {
                "seed": seed,
                "amplitudeDeg": {"pan": 0.20, "tilt": 0.14, "roll": 0.05},
                "baseHz": 0.32,
                "octaves": 3,
                "lacunarity": 2.6,
                "gain": 0.5,
                "fovScale": True,
                "panSpeedGain": 0.10,
            },
        },
        # CAM2: 正面バストアップ望遠・三脚＋上体(chest)遅れフォロー（頷きでカメラが酔うのを防ぐ）
        "cam2_bust_tele": {
            "eye": [ax + 0.08, ay + 1.38, az + 1.65],
            "targetNode": node,
            "targetBone": "chest",
            "fov": 26,
            "rig": "tripod",
            "follow": {
                "target": {"node": node, "bone": "chest", "offset": [0.0, 0.24, 0.0]},
                "kernel": "exp_causal",
                "lagSeconds": {"pan": 0.27, "tilt": 0.37},
                "windowSeconds": 0.8,
                "anchorSeconds": 1.5,
                "deadzoneDeg": 0.8,
                "prestart": "sample",
            },
            "handheld": {
                "seed": seed,
                "amplitudeDeg": {"pan": 0.22, "tilt": 0.15, "roll": 0.06},
                "baseHz": 0.35,
                "octaves": 3,
                "lacunarity": 2.6,
                "gain": 0.5,
                "fovScale": True,
                "panSpeedGain": 0.12,
            },
        },
        # CAM3: 斜めウエストショット・手持ち shoulder（chest 追従）
        "cam3_angle_handheld": {
            "eye": [ax + 1.15, ay + 1.28, az + 1.95],
            "targetNode": node,
            "targetBone": "chest",
            "fov": 30,
            "rig": "shoulder",
            "follow": {
                "target": {"node": node, "bone": "chest", "offset": [0.0, 0.16, 0.0]},
                "kernel": "exp_causal",
                "lagSeconds": {"pan": 0.24, "tilt": 0.34},
                "windowSeconds": 0.75,
                "anchorSeconds": 1.4,
                "deadzoneDeg": 0.7,
                "prestart": "sample",
            },
            "handheld": {
                "seed": seed,
                "amplitudeDeg": {"pan": 0.32, "tilt": 0.22, "roll": 0.10},
                "amplitudeMeters": 0.005,
                "baseHz": 0.38,
                "octaves": 3,
                "lacunarity": 2.6,
                "gain": 0.5,
                "fovScale": True,
                "panSpeedGain": 0.18,
            },
        },
        # CAM4: 客席後方からの引き（前景ペンライト＋ソフィアの煽りシルエット両立）
        "cam4_crowd_wide": {
            "eye": [ax - 0.58, ay + 1.98, az + 4.88],
            "targetNode": node,
            "targetBone": "chest",
            "fov": 38,
            "rig": "tripod",
            "follow": {
                "target": {"node": node, "bone": "chest", "offset": [0.0, 0.10, 0.0]},
                "kernel": "exp_causal",
                "lagSeconds": {"pan": 0.35, "tilt": 0.45},
                "windowSeconds": 0.9,
                "anchorSeconds": 1.8,
                "deadzoneDeg": 1.2,
                "prestart": "sample",
            },
            "handheld": {
                "seed": seed,
                "amplitudeDeg": {"pan": 0.18, "tilt": 0.12, "roll": 0.05},
                "baseHz": 0.30,
                "octaves": 3,
                "lacunarity": 2.6,
                "gain": 0.5,
                "fovScale": True,
                "panSpeedGain": 0.08,
            },
        },
    }


def _choose_shots(spans, lines, total_frames):
    """ルールベースのライブスイッチング（CAM2 約7割、文境界カット、最短2.5秒）。"""
    shots = []
    last_cut = -MIN_SHOT_FRAMES
    last_cam = None
    n = len(lines)

    for idx, ((start_f, end_f), line) in enumerate(zip(spans, lines)):
        cut_at = 0 if idx == 0 else start_f
        if idx > 0 and (
            cut_at <= 0
            or (cut_at - last_cut) < MIN_SHOT_FRAMES
            or (total_frames - cut_at) < MIN_SHOT_FRAMES
        ):
            continue

        if idx == 0:
            cam = "cam1_center_wide" if line["crowd"] == "cheer" else "cam2_bust_tele"
        elif idx == n - 1 and line["crowd"] in ("cheer", "clap"):
            cam = "cam4_crowd_wide"
        elif line.get("shows_comment"):
            cam = "cam2_bust_tele"
        elif line["emotion"] in ("excited", "surprised") and last_cam == "cam2_bust_tele":
            cam = "cam3_angle_handheld"
        elif line["crowd"] == "cheer" and last_cam != "cam4_crowd_wide":
            cam = "cam1_center_wide"
        else:
            cam = "cam2_bust_tele"

        if cam == last_cam:
            continue
        shots.append({"start": cut_at, "camera": cam})
        last_cut = cut_at
        last_cam = cam

    if not shots:
        shots.append({"start": 0, "camera": "cam2_bust_tele"})
    # 末尾に十分な長さがあれば最後の歓声で引きカットを許す（前後とも最短2.5秒＆カメラ切替遵守）
    last_span_start = spans[-1][0] if spans else 0
    fallback_cam = "cam1_center_wide"
    if (
        len(shots) == 1
        and last_span_start >= MIN_SHOT_FRAMES
        and (total_frames - last_span_start) >= MIN_SHOT_FRAMES
        and last_cam != fallback_cam
        and lines[-1]["crowd"] in ("cheer", "clap")
    ):
        shots.append({"start": last_span_start, "camera": fallback_cam})
    return shots


# パーツ分離表情を持つVRM(Sophia等)向け: overrideMouth='none' で口パクを絶対にブロックしない感情マッピング
# Opusチューニング: brow_surprised は見開き凝視感を防ぐため上限 0.40 以内に抑制
MOUTH_SAFE_EMOTION_WEIGHTS = {
    "happy": {"brow_happy": 0.60},
    "excited": {"brow_happy": 0.78, "brow_surprised": 0.22},
    "gentle": {"brow_relaxed": 0.60, "brow_happy": 0.25},
    "surprised": {"brow_surprised": 0.40},
    "shy": {"brow_relaxed": 0.45, "brow_happy": 0.30},
    "grateful": {"brow_happy": 0.55, "brow_relaxed": 0.42},
    "cool": {"brow_relaxed": 0.28},
    "neutral": {},
}


def _eval_lip_activity(lip_tracks, total_frames):
    """各フレームで口パク(aa/ih/ou/ee/oh)がどれだけ開いているか [0..1] 配列を返す。"""
    act = [0.0] * total_frames
    if not lip_tracks:
        return act
    for vowel in ("aa", "ih", "ou", "ee", "oh"):
        spec = lip_tracks.get(vowel)
        if not isinstance(spec, dict) or not spec.get("keys"):
            continue
        keys = spec["keys"]
        kf = [float(k["frame"]) for k in keys]
        kv = [float(k["value"]) for k in keys]
        j = 0
        for f in range(total_frames):
            while j + 1 < len(kf) and kf[j + 1] <= f:
                j += 1
            if f <= kf[0]:
                v = kv[0]
            elif f >= kf[-1]:
                v = kv[-1]
            else:
                span = max(1e-9, kf[j + 1] - kf[j])
                v = kv[j] + (kv[j + 1] - kv[j]) * ((f - kf[j]) / span)
            if v > act[f]:
                act[f] = v
    return act


def _refine_lip_tracks(lip_tracks, total_frames, *, lead_frames=1, aa_cap=0.75):
    """MC話し声向けに口パクを1コマ先行させ、aa の最大開口を自然な 0.75 に抑える。"""
    if not lip_tracks:
        return None
    out = {}
    for vowel, spec in lip_tracks.items():
        if not isinstance(spec, dict) or not spec.get("keys"):
            out[vowel] = spec
            continue
        cap = aa_cap if vowel == "aa" else 0.88
        shifted = []
        for k in spec["keys"]:
            nf = max(0, min(total_frames - 1, int(k["frame"]) - int(lead_frames)))
            nv = round(min(cap, float(k["value"]) * cap), 4)
            if shifted and shifted[-1]["frame"] == nf:
                shifted[-1]["value"] = max(shifted[-1]["value"], nv)
            else:
                shifted.append({"frame": nf, "value": nv})
        if shifted[0]["frame"] > 0:
            shifted.insert(0, {"frame": 0, "value": 0.0})
        if shifted[-1]["frame"] < total_frames - 1:
            shifted.append({"frame": total_frames - 1, "value": 0.0})
        out[vowel] = {"keys": shifted, "interpolation": spec.get("interpolation", "LINEAR")}
    return out


def _filter_blinks_near_cuts(blink_track, cut_frames):
    """カメラカット直前〜直後 [cut-1, cut+6) に重なるまばたきを除外する。"""
    if not blink_track or not blink_track.get("keys") or not cut_frames:
        return blink_track
    keys = blink_track["keys"]
    # 0 -> 1 -> 1 -> 0 の4点グループ単位で判定
    kept = []
    i = 0
    while i < len(keys):
        if i + 3 < len(keys) and keys[i]["value"] == 0 and keys[i + 1]["value"] > 0 and keys[i + 3]["value"] == 0:
            a, b = keys[i]["frame"], keys[i + 3]["frame"]
            blocked = any(not (b < c - 1 or a >= c + 6) for c in cut_frames)
            if not blocked:
                kept.extend(keys[i : i + 4])
            i += 4
        else:
            kept.append(keys[i])
            i += 1
    return {"keys": kept, "interpolation": blink_track.get("interpolation", "LINEAR")} if kept else None


def _generate_mc_blinks(total_frames, seed, cut_frames=None, gaze_shift_frames=None):
    """Opus §4 準拠の自然な非対称まばたき（閉じ2f→保持1f→開き3f、約21回/分、視線移動連動、カット回避）。"""
    rng = random.Random(int(seed) ^ 0x5B17C3)
    cuts = list(cut_frames or ())
    shifts = sorted(set(int(f) for f in (gaze_shift_frames or ())))

    def is_near_cut(start_f):
        end_f = start_f + 6
        return any(not (end_f < c - 1 or start_f >= c + 6) for c in cuts)

    # 1. ベース自発まばたき（1.5〜4.4s 間隔、約21回/分、10%二重まばたき）
    candidates = []
    f = int(round(rng.uniform(0.9, 2.2) * FPS))
    while f < total_frames - 8:
        candidates.append((f, False))
        if rng.random() < 0.10 and f + 9 < total_frames - 8:
            candidates.append((f + 8, True))
        f += int(round(rng.uniform(1.5, 4.4) * FPS))

    # 2. 12°超の視線移動開始時に70%確率でサッカード連動まばたきを追加
    for sf in shifts:
        if 4 <= sf < total_frames - 8 and rng.random() < 0.70:
            candidates.append((sf, False))

    candidates.sort(key=lambda x: x[0])
    chosen = []
    for bf, is_double in candidates:
        if is_near_cut(bf):
            continue
        if chosen:
            gap = bf - chosen[-1]
            if is_double:
                if gap < 7:
                    continue
            elif gap < 18:  # 非二重まばたきは最低 0.6s 間隔を確保
                continue
        chosen.append(bf)

    # 3. 非対称プロファイル（閉じ2f -> 保持1f -> 開き3f）でキーフレーム生成
    keys = [{"frame": 0, "value": 0.0}]
    for bf in chosen:
        pts = [
            (bf, 0.0),
            (bf + 2, 1.0),
            (bf + 3, 1.0),
            (bf + 6, 0.0),
        ]
        for pf, pv in pts:
            if pf <= 0 or pf >= total_frames:
                continue
            if keys and keys[-1]["frame"] >= pf:
                continue
            keys.append({"frame": pf, "value": pv})
    if keys[-1]["frame"] < total_frames - 1:
        keys.append({"frame": total_frames - 1, "value": 0.0})
    return {"keys": keys, "interpolation": "LINEAR"}


def _build_gaze_plan(spans, lines, shots, cameras, actor_pos, total_frames, seed):
    """Opus §2-1〜2-3 準拠の会話視線スケジュールを決定論生成する（首スプリングと眼球lookAtの共通ソース）。

    Kendon (1967) 型:
      - 文頭 [onset-4f, onset+12f): 3文中2文で左右交互の軽い視線外し（言葉を探す仕草）
      - 文中: 観客 L/R スキャン（point_audience は客席方向、hands_up は上段客席）
      - 文末40%: カメラ目線へ戻る ＋ 語尾の軽い頷き（-4.5°, 5f下げ/9f戻し）
      - CAM2 望遠カット直後: cut+3f でカメラに気づく眼球サッカード（1文1回まで）
    """
    rng = random.Random(int(seed) ^ 0x6A2E11)
    ax, ay, az = float(actor_pos[0]), float(actor_pos[1]), float(actor_pos[2])
    hx, hy, hz = ax, ay + 1.48, az
    cam_weight = {
        "cam1_center_wide": 0.55,
        "cam2_bust_tele": 0.68,
        "cam3_angle_handheld": 0.58,
        "cam4_crowd_wide": 0.45,
    }

    def active_cam_at(frame):
        cam_name = shots[0]["camera"]
        for sh in shots:
            if int(sh["start"]) <= frame:
                cam_name = sh["camera"]
            else:
                break
        return cam_name

    def dir_point(yaw_deg, pitch_deg, dist=3.2):
        yr = math.radians(yaw_deg)
        pr = math.radians(pitch_deg)
        return [
            round(hx + dist * math.sin(yr) * math.cos(pr), 4),
            round(hy + dist * math.sin(pr), 4),
            round(hz + dist * math.cos(yr) * math.cos(pr), 4),
        ]

    events = []  # (frame, kind, point_or_None, yaw_deg, pitch_deg, weight, big_shift)
    nods = []
    avert_side = 1.0 if rng.random() < 0.5 else -1.0

    # 冒頭は初期カメラを優しく見る
    c0 = active_cam_at(0)
    events.append((0, "camera", None, 0.0, 0.0, cam_weight.get(c0, 0.55), False))

    for idx, ((start_f, end_f), line) in enumerate(zip(spans, lines)):
        dur = max(1, end_f - start_f)
        cam_start = active_cam_at(start_f)
        cam_end = active_cam_at(max(start_f, end_f - 10))
        move = line["move"]

        # 1. 文頭の視線外し（3文中2文: 冒頭挨拶以外の文頭で軽く思考の視線外し）
        if dur >= 45 and (idx % 3 != 0):
            av_f = max(0, start_f - 4)
            y_deg = avert_side * round(rng.uniform(8.5, 11.5), 1)
            avert_side = -avert_side
            events.append((av_f, "world", dir_point(y_deg, -4.5), y_deg, -4.5, 0.48, False))

        # 2. 文中の観客スキャン / ジェスチャー連動視線（文末カメラ復帰より前に収まる場合のみ）
        mid_start = start_f + (12 if (dur >= 45 and idx % 3 != 0) else 6)
        end_cam_at = max(0, min(total_frames - 1, start_f + int(round(dur * 0.60))))
        if mid_start < end_cam_at and mid_start < total_frames:
            if move == "hands_up":
                # Cheering 中は上段客席を仰ぐように見渡す（weight 0.42）
                events.append((mid_start, "world", dir_point(avert_side * 12.0, 4.5), avert_side * 12.0, 4.5, 0.42, True))
            elif move == "point_audience":
                # Pointing 中は指差し先の客席を見る
                scan_y = round(rng.uniform(14.0, 20.0), 1) * avert_side
                events.append((mid_start, "world", dir_point(scan_y, -2.0), scan_y, -2.0, 0.58, True))
                if end_cam_at - mid_start >= 38:
                    mid2 = mid_start + int(round((end_cam_at - mid_start) * 0.52))
                    events.append((mid2, "camera", None, 0.0, 0.0, cam_weight.get(cam_start, 0.62), True))
            elif end_cam_at - mid_start >= 26:
                scan_y = round(rng.uniform(15.0, 21.0), 1) * avert_side
                avert_side = -avert_side
                events.append((mid_start, "world", dir_point(scan_y, -2.5), scan_y, -2.5, 0.56, True))
                if end_cam_at - mid_start >= 58:
                    mid2 = mid_start + int(round((end_cam_at - mid_start) * 0.55))
                    scan_y2 = round(rng.uniform(14.0, 19.0), 1) * avert_side
                    avert_side = -avert_side
                    events.append((mid2, "world", dir_point(scan_y2, -1.5), scan_y2, -1.5, 0.54, True))

        # 3. 文末40%はカメラ目線へ戻す + 語尾の軽い頷き
        w_end = cam_weight.get(cam_end, 0.58)
        events.append((end_cam_at, "camera", None, 0.0, 0.0, w_end, True))
        nod_f = max(start_f + 10, min(total_frames - 15, end_f - 10))
        nods.append({"at": nod_f, "deg": -4.5, "downFrames": 5, "upFrames": 9})

    # 4. CAM2（望遠バストアップ）へのカット直後は cut+3f でカメラに気づく演出（1文1回以内）
    for sh in shots[1:]:
        cf = int(sh["start"])
        if sh["camera"] == "cam2_bust_tele" and cf + 3 < total_frames:
            events.append((cf + 3, "camera", None, 0.0, 0.0, cam_weight["cam2_bust_tele"], False))

    # 時刻昇順に整理し、近すぎるイベント(6f未満)は後者を優先して統合
    events.sort(key=lambda e: e[0])
    cleaned = []
    for ev in events:
        if cleaned and ev[0] - cleaned[-1][0] < 6:
            cleaned[-1] = ev
        else:
            cleaned.append(ev)

    targets = []
    shift_frames = []
    prev_yaw = 0.0
    for f_at, kind, pt, y_deg, p_deg, w, big in cleaned:
        item = {"at": int(f_at), "kind": kind, "weight": round(float(w), 3)}
        if kind == "world" and pt is not None:
            item["point"] = pt
        targets.append(item)
        if big and abs(y_deg - prev_yaw) >= 12.0:
            shift_frames.append(int(f_at))
        prev_yaw = y_deg

    # 眼球 lookAt 3Dキー列生成（ターゲット切替は 2f サッカード、CAM2 中は微小マイクロサッカード）
    def resolved_point(item, frame):
        if item["kind"] == "camera":
            return list(cameras[active_cam_at(frame)]["eye"])
        return list(item["point"])

    look_keys = []
    for i, item in enumerate(targets):
        t0 = item["at"]
        pt = resolved_point(item, t0)
        if i == 0:
            look_keys.append({"frame": 0, "value": pt})
        else:
            prev_pt = resolved_point(targets[i - 1], max(0, t0 - 1))
            if t0 - 1 > look_keys[-1]["frame"]:
                look_keys.append({"frame": t0 - 1, "value": prev_pt})
            sac_end = min(total_frames - 1, t0 + 2)
            look_keys.append({"frame": sac_end, "value": pt})

        # CAM2 望遠カメラでカメラ注視中なら 0.8〜1.3s 間隔で 0.8〜1.1° のマイクロサッカード
        t_next = targets[i + 1]["at"] - 2 if i + 1 < len(targets) else total_frames - 1
        if item["kind"] == "camera" and active_cam_at(t0) == "cam2_bust_tele" and t_next - t0 >= 30:
            mf = t0 + int(round(rng.uniform(0.75, 1.25) * FPS))
            while mf + 4 < t_next:
                dist = max(0.5, math.hypot(pt[0] - hx, pt[2] - hz))
                dx = dist * math.tan(math.radians(rng.uniform(-1.05, 1.05)))
                dy = dist * math.tan(math.radians(rng.uniform(-0.65, 0.65)))
                m_pt = [round(pt[0] + dx, 4), round(pt[1] + dy, 4), round(pt[2], 4)]
                if mf > look_keys[-1]["frame"]:
                    look_keys.append({"frame": mf, "value": m_pt})
                mf += int(round(rng.uniform(0.80, 1.35) * FPS))

    if look_keys[-1]["frame"] < total_frames - 1:
        look_keys.append({"frame": total_frames - 1, "value": look_keys[-1]["value"]})

    return {
        "targets": targets,
        "nods": nods,
        "shift_frames": shift_frames,
        "look_at": {"target": {"keys": look_keys, "interpolation": "LINEAR"}},
    }


def _build_expression_tracks(
    spans, lines, total_frames, seed, lip_tracks=None, available_expressions=None, cut_frames=None, gaze_shift_frames=None
):
    """8感情タグ + 自動まばたき + 音声リップシンクを VRM Expression キー列へ展開する。

    VRM 1.0 で happy/surprised/relaxed に overrideMouth='block' がある場合、
    発話フレームでそれらを >0 にすると口パクが完全に無効化される。
    lip_tracks がある場合は発話中を口パク保護し（モデルに brow_happy 等があれば眉表情を常時活用、
    フル感情はブレス/無音区間のみ入れる）、口パク・まばたき・視線・笑顔をすべて両立させる。
    """
    avail = set(available_expressions) if available_expressions is not None else None
    tuned_lip = _refine_lip_tracks(lip_tracks, total_frames, lead_frames=1, aa_cap=0.75) if lip_tracks else None
    lip_act = _eval_lip_activity(tuned_lip, total_frames)
    has_lip = bool(tuned_lip) and max(lip_act, default=0.0) > 0.02
    has_brow_parts = avail is not None and {"brow_happy", "brow_relaxed", "brow_surprised"} <= avail

    per_expr = {}
    for idx, ((start_f, end_f), line) in enumerate(zip(spans, lines)):
        if has_lip and has_brow_parts:
            for expr_name, peak in MOUTH_SAFE_EMOTION_WEIGHTS[line["emotion"]].items():
                per_expr.setdefault(expr_name, []).append((start_f, end_f, peak, False))
            for expr_name, peak in EMOTION_WEIGHTS[line["emotion"]].items():
                if avail is None or expr_name in avail:
                    per_expr.setdefault(expr_name, []).append((start_f, end_f, peak * 0.65, True))
        else:
            for expr_name, peak in EMOTION_WEIGHTS[line["emotion"]].items():
                if avail is None or expr_name in avail:
                    per_expr.setdefault(expr_name, []).append((start_f, end_f, peak, has_lip))

    tracks = {}
    for expr_name, segments in per_expr.items():
        vals = [0.0] * total_frames
        for a, b, peak, mute_during_lip in segments:
            attack = min(6, max(1, (b - a) // 4))
            release = min(8, max(1, (b - a) // 4))
            for f in range(max(0, a), min(total_frames, b + release)):
                if mute_during_lip and lip_act[f] > 0.02:
                    continue
                if f < a + attack:
                    w = peak * (f - a + 1) / attack
                elif f < b:
                    w = peak
                else:
                    w = peak * max(0.0, 1.0 - (f - b + 1) / release)
                if w > vals[f]:
                    vals[f] = round(w, 4)
        if max(vals, default=0.0) <= 0.0:
            continue
        keys = [{"frame": 0, "value": vals[0]}]
        for f in range(1, total_frames - 1):
            if vals[f] != vals[f - 1] or vals[f] != vals[f + 1]:
                keys.append({"frame": f, "value": vals[f]})
        if total_frames > 1:
            keys.append({"frame": total_frames - 1, "value": vals[-1]})
        tracks[expr_name] = {"keys": keys, "interpolation": "LINEAR"}

    # 非対称自動まばたき（モデルが持つ表情名に合わせて割り当て、未定義表情は追加しない）
    blink_track = _generate_mc_blinks(
        total_frames, seed, cut_frames=cut_frames, gaze_shift_frames=gaze_shift_frames
    )
    if blink_track and blink_track.get("keys"):
        if avail is None or "blink" in avail:
            tracks["blink"] = blink_track
        elif {"blinkLeft", "blinkRight"} <= avail:
            tracks["blinkLeft"] = blink_track
            tracks["blinkRight"] = copy.deepcopy(blink_track)

    if tuned_lip:
        for vowel, spec in tuned_lip.items():
            tracks[vowel] = spec
    return tracks


def _build_audience_tracks(spans, lines, total_frames, base_audience, actor_pos=(0.0, 0.0, 0.0)):
    """crowd キューに連動して観客ペンライトの揺れ幅・速さ・発光強度のキーフレームを作る。"""
    ax, _, az = float(actor_pos[0]), float(actor_pos[1]), float(actor_pos[2])
    aud = copy.deepcopy(base_audience) if isinstance(base_audience, dict) else {}
    aud.setdefault("rows", 20)
    aud.setdefault("columns", 40)
    aud.setdefault("count", 800)
    aud.setdefault("seed", 24)
    aud.setdefault("origin", [ax, -0.55, az + 2.55])
    aud.setdefault("spacing", [0.42, 0.42])
    aud.setdefault("rowDirection", 1)
    aud.setdefault("height", 1.0)
    aud.setdefault("palette", [[0.1, 0.7, 1.0], [1.0, 0.1, 0.4], [0.6, 0.15, 1.0]])
    aud["reactionDelay"] = float(aud.get("reactionDelay", 0.28))
    aud["participation"] = float(aud.get("participation", 0.86))

    # ベースは MC を聞いている穏やかな揺れ
    base_rate, base_amp, base_str = 0.25, 0.18, 2.2
    rate_vals = [base_rate] * total_frames
    amp_vals = [base_amp] * total_frames
    str_vals = [base_str] * total_frames

    # 連続発火の抑制（直前と2秒未満なら弱める）
    last_cue_frame = -999
    crowd_events = []
    for (start_f, end_f), line in zip(spans, lines):
        cue = line["crowd"]
        if cue == "none":
            continue
        fire = max(start_f, end_f - 6)
        suppressed = (fire - last_cue_frame) < 60
        last_cue_frame = fire
        scale = 0.65 if suppressed else 1.0
        if cue == "cheer":
            p_rate, p_amp, p_str, dur = 0.75 * scale, 0.62 * scale, 4.6 * scale, 54
        elif cue == "clap":
            p_rate, p_amp, p_str, dur = 0.90 * scale, 0.45 * scale, 3.6 * scale, 42
        else:  # laugh
            p_rate, p_amp, p_str, dur = 0.45 * scale, 0.30 * scale, 2.9 * scale, 30
        crowd_events.append({"cue": cue, "frame": fire, "sample": fire * SAMPLES_PER_FRAME, "scale": scale})
        for f in range(fire, min(total_frames, fire + dur)):
            u = (f - fire) / max(1, dur - 1)
            env = (u / 0.2) if u < 0.2 else max(0.0, 1.0 - (u - 0.2) / 0.8)
            rate_vals[f] = max(rate_vals[f], round(base_rate + (p_rate - base_rate) * env, 4))
            amp_vals[f] = max(amp_vals[f], round(base_amp + (p_amp - base_amp) * env, 4))
            str_vals[f] = max(str_vals[f], round(base_str + (p_str - base_str) * env, 4))

    def to_track(arr):
        keys = [{"frame": 0, "value": arr[0]}]
        for f in range(1, total_frames - 1):
            if arr[f] != arr[f - 1] or arr[f] != arr[f + 1]:
                keys.append({"frame": f, "value": arr[f]})
        if total_frames > 1:
            keys.append({"frame": total_frames - 1, "value": arr[-1]})
        return {"keys": keys, "interpolation": "LINEAR"}

    aud["waveRate"] = to_track(rate_vals)
    aud["amplitude"] = to_track(amp_vals)
    aud["strength"] = to_track(str_vals)
    return aud, crowd_events


def build_mc_score(spans, lines, total_frames, bpm=120.0, *, motion_bank=None):
    """MCの各文のmoveスロットから score_compile 互換ドキュメントを生成する。

    Opusチューニング反映:
      - BVH クリップは常に実尺 1.0x 等倍速で切り出す（早送り・スロー防止）。
      - 連続する idle_talk 区間（文間ギャップ・末尾余韻含む）は1本に統合し、9コマ断片をゼロにする。
      - Cheering(hands_up) は約2.1秒(63コマ)で切り上げて跳ねすぎを抑える。
      - 各 move に個別 gaze を付けない（11分割カクつき防止。compile_mc_choreo で全区間1本化する）。
    """
    bank = validate_motion_bank(motion_bank)
    beats_per_frame = bpm / (60.0 * FPS)
    beats_per_sec = bpm / 60.0
    duration_beats = round(total_frames * beats_per_frame, 6)

    clips_map = {}
    phrases_map = {}
    slot_specs = {}
    bvh_cursors = {}
    slice_counter = [0]
    default_slot = (bank.get("defaultSlot", "idle_talk") if bank else "idle_talk")

    if bank:
        for slot, spec in bank["slots"].items():
            key = f"mc_{slot}"
            slot_specs[slot] = (key, spec)
            if spec["kind"] == "bvh":
                bvh_cursors[slot] = int(spec["firstFrame"])
            else:
                phrases_map[key] = spec["file"]

    def resolve_slot(slot_name):
        if slot_name in slot_specs:
            return slot_name, slot_specs[slot_name][0], slot_specs[slot_name][1]
        if default_slot in slot_specs:
            return default_slot, slot_specs[default_slot][0], slot_specs[default_slot][1]
        return None, None, None

    def _bvh_step_sec(spec):
        # ディスクI/Oを行わない純関数設計: 明示 step -> naturalSeconds からの逆算 -> 既定 1/FPS の順で決定
        step = spec.get("step")
        if step is not None and float(step) > 0.0:
            return float(step)
        nat_sec = spec.get("naturalSeconds")
        clip_frames = int(spec["lastFrame"]) - int(spec["firstFrame"]) + 1
        if nat_sec is not None and float(nat_sec) > 0.0 and clip_frames > 0:
            return float(nat_sec) / float(clip_frames)
        return 1.0 / float(FPS)

    def bvh_natural_sec(slot_name, spec):
        clip_frames = int(spec["lastFrame"]) - int(spec["firstFrame"]) + 1
        nat = max(0.4, clip_frames * _bvh_step_sec(spec))
        # Cheering(hands_up) は1周まるごとだと応援団感が強いため 2.1s で切り上げ
        if slot_name == "hands_up":
            nat = min(nat, 2.1)
        return nat

    def allocate_bvh_slice(resolved_slot, spec, seg_frames):
        """BVH から seg_frames (シーンFPS基準) 分を素材の Frame Time で等倍速切り出しして登録する。"""
        f0 = int(spec["firstFrame"])
        f1 = int(spec["lastFrame"])
        clip_len = f1 - f0 + 1
        step_sec = _bvh_step_sec(spec)
        need = max(2, int(round((float(seg_frames) / float(FPS)) / step_sec)))
        if need >= clip_len:
            sub_start, sub_end = f0, f1
        else:
            cur = bvh_cursors.get(resolved_slot, f0)
            if cur + need - 1 > f1:
                cur = f0
            sub_start = cur
            sub_end = cur + need - 1
            nxt = sub_end + 1
            bvh_cursors[resolved_slot] = f0 if nxt > f1 else nxt
        slice_counter[0] += 1
        clip_key = f"mc_{resolved_slot}_{slice_counter[0]:03d}"
        entry = {
            "file": spec["file"],
            "firstFrame": sub_start,
            "lastFrame": sub_end,
            "inPlace": bool(spec.get("inPlace", True)),
        }
        if "preset" in spec:
            entry["preset"] = spec["preset"]
        clips_map[clip_key] = entry
        return clip_key

    # まず (slot_name, start_beat, end_beat) の論理タイムラインを構築し、連続する defaultSlot を統合する
    raw_segments = []

    def push_seg(slot_name, sb, eb):
        if eb - sb < beats_per_frame * 2:
            return
        resolved_slot, key, spec = resolve_slot(slot_name)
        eff_slot = resolved_slot if key is not None else slot_name
        if (
            raw_segments
            and eff_slot == default_slot
            and raw_segments[-1][0] == default_slot
            and abs(raw_segments[-1][2] - sb) < 1e-4
        ):
            raw_segments[-1] = (default_slot, raw_segments[-1][1], eb)
        else:
            raw_segments.append((eff_slot, sb, eb))

    cursor_beat = 0.0
    for idx, ((start_f, end_f), line) in enumerate(zip(spans, lines)):
        sb = start_f * beats_per_frame
        eb = end_f * beats_per_frame
        if eb - sb < 0.5:
            continue
        slot_name = line["move"]
        resolved_slot, key, spec = resolve_slot(slot_name)

        # 冒頭の短い溜め(<30f)の直後にBVHジェスチャーが来る場合は極短断片を作らず0から自然に入る
        if (
            bank
            and idx == 0
            and sb > cursor_beat
            and (sb - cursor_beat) < 30 * beats_per_frame
            and key is not None
            and spec["kind"] == "bvh"
            and resolved_slot != default_slot
        ):
            sb = cursor_beat
        elif bank and sb > cursor_beat + beats_per_frame * 2:
            push_seg(default_slot, cursor_beat, sb)

        if key is not None:
            nat_sec = bvh_natural_sec(resolved_slot, spec) if spec["kind"] == "bvh" else float(spec.get("naturalSeconds", 2.5))
            nat_beats = max(0.5, nat_sec * beats_per_sec)
            span_beats = eb - sb
            if resolved_slot == default_slot:
                push_seg(default_slot, sb, eb)
            elif spec["kind"] == "bvh" and nat_sec < 1.0:
                # Opus §1-1: Waving 等の短ループは複数貼り直しをやめ 1 セグメント(1.35〜1.6s)でシームレスループ
                target_loop_sec = 1.50 if idx == 0 and sb == 0.0 else 1.35
                loop_beats = min(span_beats, max(nat_beats * 2.0, target_loop_sec * beats_per_sec))
                # 残りの Talking が 30f 未満になるならループを丸ごと文末まで伸ばして極短断片を回避
                if 0 < (eb - (sb + loop_beats)) < 30 * beats_per_frame:
                    loop_beats = span_beats
                push_seg(resolved_slot, sb, sb + loop_beats)
                if sb + loop_beats < eb - beats_per_frame * 2:
                    push_seg(default_slot, sb + loop_beats, eb)
            elif span_beats <= nat_beats * 1.15:
                push_seg(resolved_slot, sb, eb)
            else:
                # 残りの Talking が 30f 未満にならないよう調整
                use_beats = nat_beats
                if 0 < (eb - (sb + use_beats)) < 30 * beats_per_frame:
                    use_beats = min(span_beats, max(nat_beats * 0.80, span_beats - 32 * beats_per_frame))
                push_seg(resolved_slot, sb, sb + use_beats)
                if sb + use_beats < eb - beats_per_frame * 2:
                    push_seg(default_slot, sb + use_beats, eb)
        else:
            push_seg(slot_name, sb, eb)
        cursor_beat = eb

    if bank and duration_beats > cursor_beat + beats_per_frame * 2:
        push_seg(default_slot, cursor_beat, duration_beats)

    # 30f 未満の BVH default_slot 断片が残らないよう近傍へ吸収
    min_talk_beats = 30 * beats_per_frame
    merged_segments = []
    for seg in raw_segments:
        slot_name, sb, eb = seg
        if (
            bank
            and slot_name == default_slot
            and (eb - sb) < min_talk_beats
            and merged_segments
        ):
            p_slot, p_sb, _ = merged_segments[-1]
            _, _, p_spec = resolve_slot(p_slot)
            if p_spec is not None and p_spec["kind"] == "bvh":
                merged_segments[-1] = (p_slot, p_sb, eb)
                continue
        merged_segments.append(seg)

    # 論理セグメントをクリップ実尺の上限以内で等倍速タイル化（短ループBVHは1本のまま loop=true 委譲）
    moves = []
    for slot_name, sb, eb in merged_segments:
        resolved_slot, key, spec = resolve_slot(slot_name)
        if key is None:
            move_name, intensity = MOVE_SLOTS[slot_name]
            moves.append(
                {
                    "move": move_name,
                    "startBeat": round(sb, 6),
                    "endBeat": round(eb, 6),
                    "intensity": intensity,
                }
            )
            continue
        nat_sec = bvh_natural_sec(resolved_slot, spec) if spec["kind"] == "bvh" else float(spec.get("naturalSeconds", 3.0))
        if spec["kind"] == "bvh" and nat_sec < 1.0:
            # 短ループBVHは1セグメントのまま全ループ範囲を割り当て（compile_mc_choreo で loop=True + 位相合わせ）
            seg_frames = max(2, round((eb - sb) / beats_per_frame))
            move_key = allocate_bvh_slice(resolved_slot, spec, seg_frames)
            moves.append(
                {
                    "move": move_key,
                    "startBeat": round(sb, 6),
                    "endBeat": round(eb, 6),
                    "intensity": float(spec.get("intensity", 1.0)),
                }
            )
            continue
        max_beats = max(0.5, nat_sec * beats_per_sec)
        total_b = eb - sb
        if total_b <= max_beats * 1.15:
            chunks = [(sb, eb)]
        else:
            # 均等分割で <30f の余り断片を作らない
            n_chunks = max(2, int(math.ceil(total_b / max_beats)))
            step_b = total_b / n_chunks
            chunks = [(sb + i * step_b, eb if i == n_chunks - 1 else sb + (i + 1) * step_b) for i in range(n_chunks)]
        for cur, nxt in chunks:
            seg_frames = max(2, round((nxt - cur) / beats_per_frame))
            move_key = allocate_bvh_slice(resolved_slot, spec, seg_frames) if spec["kind"] == "bvh" else key
            item = {
                "move": move_key,
                "startBeat": round(cur, 6),
                "endBeat": round(nxt, 6),
                "intensity": float(spec.get("intensity", 1.0)),
            }
            if spec["kind"] == "phrase" and spec.get("mirror"):
                item["mirror"] = True
            moves.append(item)

    score_doc = {
        "version": 1,
        "title": "live-mc",
        "music": {"bpm": bpm, "beatsPerBar": 4, "offsetSeconds": 0.0},
        "durationBeats": duration_beats,
        "sections": [
            {
                "id": "mc-1",
                "kind": "Verse",
                "startBeat": 0.0,
                "endBeat": duration_beats,
                "moves": moves,
            }
        ],
    }
    if clips_map:
        score_doc["clips"] = clips_map
    if phrases_map:
        score_doc["phrases"] = phrases_map
    return score_doc


@lru_cache(maxsize=32)
def _load_bvh_for_analysis(path_str):
    p = Path(path_str)
    if not p.is_file():
        return None
    from motion import BVH, humanoid_mapping

    bvh = BVH(p, "absolute", spherical=True)
    p0 = bvh.pose(0)
    target_bones = (
        "hips", "leftUpperArm", "leftLowerArm", "leftHand",
        "rightUpperArm", "rightLowerArm", "rightHand",
    )
    mapping = humanoid_mapping(list(p0.keys()), target_bones, preset="auto")
    n_frames = len(bvh.frames) if hasattr(bvh.frames, "__len__") else int(bvh.frames)
    hip_name = mapping.get("hips")
    hip_y = float(p0[hip_name][1, 3]) if hip_name else 100.0
    scale_cm = 1.0 if hip_y > 10.0 else 100.0
    return bvh, mapping, scale_cm, n_frames


def _bvh_wrist_dist_cm(src_a, frame_a, src_b, frame_b):
    """2つの BVH ポーズ間の左右手首3D移動距離の最大値(cm)を返す。ファイル不在時は None。"""
    import numpy as np

    fa = src_a.get("file") if isinstance(src_a, dict) else None
    fb = src_b.get("file") if isinstance(src_b, dict) else None
    if not fa or not fb:
        return None
    la = _load_bvh_for_analysis(fa)
    lb = _load_bvh_for_analysis(fb)
    if la is None or lb is None:
        return None
    bvh_a, map_a, sc_a, na = la
    bvh_b, map_b, sc_b, nb = lb
    ia = max(0, min(na - 1, int(frame_a) - 1))
    ib = max(0, min(nb - 1, int(frame_b) - 1))
    pa = bvh_a.pose(ia)
    pb = bvh_b.pose(ib)
    ha = pa[map_a["hips"]][:3, 3] * sc_a
    hb = pb[map_b["hips"]][:3, 3] * sc_b
    best = 0.0
    for side in ("leftHand", "rightHand"):
        if side in map_a and side in map_b:
            wa = pa[map_a[side]][:3, 3] * sc_a - ha
            wb = pb[map_b[side]][:3, 3] * sc_b - hb
            d = float(np.linalg.norm(wa - wb))
            if d > best:
                best = d
    return best


def _best_loop_phase(src_from, frame_from, src_loop):
    """Opus §1-1 位相合わせ: ループクリップ内で遷移元の腕姿勢に最も近いフレームオフセット k* を返す。"""
    import numpy as np

    ff = src_from.get("file") if isinstance(src_from, dict) else None
    fl = src_loop.get("file") if isinstance(src_loop, dict) else None
    if not ff or not fl:
        return 0
    lf = _load_bvh_for_analysis(ff)
    ll = _load_bvh_for_analysis(fl)
    if lf is None or ll is None:
        return 0
    bvh_f, map_f, sc_f, nf = lf
    bvh_l, map_l, sc_l, nl = ll
    f0 = int(src_loop.get("firstFrame", 1))
    f1 = int(src_loop.get("lastFrame", nl))
    if f1 <= f0:
        return 0
    idx_f = max(0, min(nf - 1, int(frame_from) - 1))
    pf = bvh_f.pose(idx_f)
    hf = pf[map_f["hips"]][:3, 3] * sc_f
    arm_keys = [k for k in ("leftUpperArm", "leftLowerArm", "leftHand", "rightUpperArm", "rightLowerArm", "rightHand") if k in map_f and k in map_l]
    if not arm_keys:
        return 0
    ref = [pf[map_f[k]][:3, 3] * sc_f - hf for k in arm_keys]
    best_k, best_cost = 0, float("inf")
    # 再生側の [0, period_t) 折り返しと統一し、終端重複キー(f1)を除外した [0..f1-f0) で探索する
    for k in range(f1 - f0):
        idx_l = max(0, min(nl - 1, (f0 - 1) + k))
        pl = bvh_l.pose(idx_l)
        hl = pl[map_l["hips"]][:3, 3] * sc_l
        cost = sum(float(np.linalg.norm((pl[map_l[ak]][:3, 3] * sc_l - hl) - r)) for ak, r in zip(arm_keys, ref))
        if cost < best_cost:
            best_cost = cost
            best_k = k
    return best_k


# Opus §1-4(b)(c) 日本語MC向け落ち着いた Talking 振幅ダンピング設定
MC_TALK_DAMPING = {
    "windowFrames": 20,
    "rootXZ": 0.5,
    "chinUpClampDeg": 6.0,
    "bones": {
        "hips": 0.6,
        "spine": 0.6,
        "chest": 0.65,
        "upperChest": 0.7,
        "neck": 0.5,
        "head": 0.5,
        "shoulder": 0.8,
        "upperArm": 0.85,
    },
}


# Cheering 向け: 腕上げの勢いは残しつつ、話しながらの激しい首振り・過度な腕の鞭打ちを抑制
MC_CHEER_DAMPING = {
    "windowFrames": 10,
    "rootXZ": 0.6,
    "chinUpClampDeg": 6.0,
    "bones": {
        "spine": 0.75,
        "chest": 0.80,
        "upperChest": 0.80,
        "neck": 0.35,
        "head": 0.35,
        "shoulder": 0.78,
        "upperArm": 0.75,
        "lowerArm": 0.85,
    },
}


def compile_mc_choreo(cue_sheet, out_dir):
    """MC スコアを choreo JSON へコンパイルし、Opus全チューニングを適用する。

    適用内容:
      - 手首移動量ベース遷移長 + cut-on-action（発話8-10f前から準備・カットで62%到達）
      - 部位カスケード crossfade (`cascade: true`)
      - 短ループBVH(Waving等)のシームレスループ + 位相合わせ (`loop`, `loopPhase`, `loopFreezeIn`)
      - Cheering の root Y バウンス抑制 (`rootYScale: 0.5`)
      - Talking のゼロ位相ローパス振幅ダンピング + あご上げ 6° tanh ソフトクランプ (`damping`)
      - 臨界減衰バネ + neck/head配分 + 文末頷き付きの単一 `gaze` レイヤー (`mode: "timeline"`)
    """
    from score_compile import compile_document, music_grid

    out_dir = Path(out_dir)
    score = cue_sheet["score"]
    total_frames = int(cue_sheet["total_frames"])
    fps = int(cue_sheet["fps"])
    bpm = float(score["music"]["bpm"])
    beats_per_frame = bpm / (60.0 * fps)

    grid = music_grid(score, out_dir / "score.json", fps, 0.0)
    dance_doc, _ = compile_document(score, grid, total_frames)

    base = dance_doc.get("base", [])
    sources = dance_doc.get("sources", {})

    def src_stem(src_id):
        return Path(sources.get(src_id, {}).get("file", "")).stem.lower()

    def is_short_loop_src(src_id, seg):
        s = sources.get(src_id, {})
        if "file" not in s:
            return False
        clip_len = int(s.get("lastFrame", 1)) - int(s.get("firstFrame", 1)) + 1
        loaded = _load_bvh_for_analysis(s["file"])
        step = float(loaded[0].step) if loaded is not None else (1.0 / float(fps))
        clip_dur = clip_len * step
        seg_dur = (seg["end"] - seg["start"]) / float(fps)
        return clip_dur < 1.0 and seg_dur > clip_dur * 1.15

    # 1. 各セグメントへ loop / Talking damping を付与。
    #    スポーツ応援風の Mixamo Cheering.bvh が来た場合は、前後を本物の人間モキャップ Talking.bvh で維持し、
    #    盛り上がり頂点の一瞬(約46f = 1.53s, 地球重力9.8m/s^2滞空13f)だけ全身しゃがみジャンプ `mc_hype` を挿入する。
    talking_src_id = next((sid for sid in sources if "talking" in src_stem(sid)), None)
    hype_count = 0
    new_base = []
    i = 0
    while i < len(base):
        seg = base[i]
        sid = seg["source"]
        stem = src_stem(sid)
        if is_short_loop_src(sid, seg):
            seg["loop"] = True
            if new_base:
                prev_src = sources.get(new_base[-1]["source"], {})
                prev_end_f = int(prev_src.get("lastFrame", 1))
                seg["loopPhase"] = _best_loop_phase(prev_src, prev_end_f, sources[sid])
            else:
                seg["loopPhase"] = 0
        if "cheering" in stem:
            hype_count += 1
            hype_src = f"mc_hype_base_{hype_count:02d}"
            # 直後が Talking なら全尺をまとめて「前Talking + 46f地球重力ジャンプ + 後Talking」へ配置
            orig_fade_f = round(float(seg.get("crossfadeBeats", 0.0)) / beats_per_frame)
            span_start = int(seg["start"]) + orig_fade_f
            span_end = int(seg["end"])
            trailing_talk_src = None
            if i + 1 < len(base) and "talking" in src_stem(base[i + 1]["source"]):
                trailing_talk_src = base[i + 1]["source"]
                span_end = int(base[i + 1]["end"])
                i += 1
            jump_len = 46  # 1.53s -> 地球重力9.8m/s^2 で滞空13f(0.43s, 高さ22cm)
            if talking_src_id is not None and (span_end - span_start) >= jump_len + 64:
                # 頂点(p=0.475)が区間の約62%（発話クライマックス「もりあがって！」）に来るよう配置
                apex_target = span_start + int(round((span_end - span_start) * 0.60))
                j_start = max(span_start + 32, min(span_end - jump_len - 32, apex_target - int(round(jump_len * 0.475))))
                j_end = j_start + jump_len
                sources[hype_src] = {
                    "authored": {"move": "mc_hype", "intensity": 0.90},
                    "beats": round(jump_len * beats_per_frame, 4),
                }
                # 前Talking（自然な人間モキャップを 1.0x 等倍速で切り出し）
                pre_len = max(2, j_start - int(seg["start"]))
                t_ref = sources[talking_src_id]
                t_f0 = int(t_ref.get("firstFrame", 1))
                t_f1 = int(t_ref.get("lastFrame", t_f0 + pre_len))
                pre_src_id = f"mc_talk_pre_{hype_count:02d}"
                sources[pre_src_id] = {
                    **t_ref,
                    "firstFrame": t_f0,
                    "lastFrame": min(t_f1, t_f0 + pre_len - 1),
                }
                pre_seg = {
                    "source": pre_src_id,
                    "start": int(seg["start"]),
                    "end": j_start,
                    "damping": copy.deepcopy(MC_TALK_DAMPING),
                }
                if "crossfadeBeats" in seg:
                    pre_seg["crossfadeBeats"] = seg["crossfadeBeats"]
                new_base.append(pre_seg)
                # 地球重力しゃがみジャンプ（46f）
                new_base.append(
                    {
                        "source": hype_src,
                        "start": j_start,
                        "end": j_end,
                    }
                )
                # 後Talking（着地後の自然な余韻）
                new_base.append(
                    {
                        "source": trailing_talk_src or talking_src_id,
                        "start": j_end,
                        "end": span_end,
                        "damping": copy.deepcopy(MC_TALK_DAMPING),
                    }
                )
            else:
                hype_beats = max(2.0, round((span_end - int(seg["start"])) * beats_per_frame, 4))
                sources[hype_src] = {
                    "authored": {"move": "mc_hype", "intensity": 0.90},
                    "beats": hype_beats,
                }
                seg["source"] = hype_src
                seg["end"] = span_end
                seg.pop("rootYScale", None)
                seg.pop("damping", None)
                new_base.append(seg)
        elif "talking" in stem:
            seg["damping"] = copy.deepcopy(MC_TALK_DAMPING)
            new_base.append(seg)
        else:
            new_base.append(seg)
        i += 1
    base = new_base
    dance_doc["base"] = base

    # 2. 手首移動量から遷移長を算出し、cut-on-action & 部位カスケードを適用（3重重なり禁止）
    def desired_fade_frames(prev_seg, cur_seg):
        prev_sid, cur_sid = prev_seg["source"], cur_seg["source"]
        prev_stem, cur_stem = src_stem(prev_sid), src_stem(cur_sid)
        prev_src = sources.get(prev_sid, {})
        cur_src = sources.get(cur_sid, {})
        exiting = ("talking" in cur_stem) and ("talking" not in prev_stem)
        energetic = ("cheering" in cur_stem) or ("cheering" in prev_stem)
        f_from = int(prev_src.get("lastFrame", 1))
        f_to = int(cur_src.get("firstFrame", 1)) + int(cur_seg.get("loopPhase", 0))
        d_cm = _bvh_wrist_dist_cm(prev_src, f_from, cur_src, f_to)
        if d_cm is not None and d_cm > 1.0:
            vmax = 8.5 if energetic else 7.0
            if exiting:
                vmax *= 0.85
            return max(8, min(22, int(math.ceil(1.5 * d_cm / vmax))))
        if energetic:
            return 20 if exiting else 18
        if "waving" in cur_stem or "waving" in prev_stem:
            return 13 if exiting else 12
        if any(k in cur_stem or k in prev_stem for k in ("pointing", "thankful")):
            return 10
        return 10

    # 論理境界を先に記録
    orig_boundaries = [0]
    for i in range(1, len(base)):
        orig_fade_f = round(float(base[i].get("crossfadeBeats", 0.0)) / beats_per_frame)
        orig_boundaries.append(int(base[i]["start"]) + orig_fade_f)

    for i in range(1, len(base)):
        prev = base[i - 1]
        cur = base[i]
        orig_b = orig_boundaries[i]
        want = desired_fade_frames(prev, cur)
        prev2_end = int(base[i - 2]["end"]) if i >= 2 else 0
        next_b = orig_boundaries[i + 1] if i + 1 < len(base) else total_frames

        # Talking -> ジェスチャー遷移は発話/カット境界が 62% 地点に来るよう前後分割（cut on action）
        entering_gesture = ("talking" in src_stem(prev["source"])) and ("talking" not in src_stem(cur["source"]))
        if entering_gesture:
            pre_want = int(round(want * 0.62))
            post_want = want - pre_want
        else:
            pre_want = want
            post_want = 0

        max_pre = min(
            pre_want,
            orig_b - prev2_end,
            max(0, (orig_b - int(prev["start"])) * 45 // 100),
            orig_b - int(prev["start"]) - 1,
        )
        max_post = min(
            post_want,
            max(0, (next_b - orig_b) * 35 // 100),
            max(0, int(cur["end"]) - orig_b - 2),
        )
        if max_pre + max_post < 3:
            continue
        new_cur_start = orig_b - max_pre
        new_prev_end = orig_b + max_post
        if new_cur_start > int(prev["start"]) and new_cur_start >= prev2_end and new_prev_end < int(cur["end"]):
            prev["end"] = int(new_prev_end)
            cur["start"] = int(new_cur_start)
            fade_f = new_prev_end - new_cur_start
            cur["crossfadeBeats"] = round(
                float(grid.beat(grid.time(new_prev_end)) - grid.beat(grid.time(new_cur_start))),
                6,
            )
            cur["cascade"] = True
            if cur.get("loop"):
                cur["loopFreezeIn"] = min(fade_f, 10)

    # 3. 細切れの gaze レイヤーを全廃し、全区間 [0..total_frames) の臨界減衰バネ timeline gaze へ統合
    layers = [l for l in dance_doc.get("layers", []) if l.get("type") != "gaze"]
    gaze_plan = cue_sheet.get("gaze_plan")
    if gaze_plan and gaze_plan.get("targets"):
        gaze_layer = {
            "type": "gaze",
            "mode": "timeline",
            "start": 0,
            "end": total_frames,
            "intensity": 1.0,
            "fadeFrames": 6,
            "targets": gaze_plan["targets"],
            "headHalflife": 0.14,
            "neckHalflife": 0.25,
            "yawSplit": [0.4, 0.6],
            "pitchSplit": [0.5, 0.5],
            "maxYawDeg": 20.0,
            "maxPitchUpDeg": 6.0,
            "maxPitchDownDeg": 11.5,
        }
        if gaze_plan.get("nods"):
            gaze_layer["nods"] = gaze_plan["nods"]
        layers.append(gaze_layer)
    else:
        shots = cue_sheet.get("shots", [{"start": 0, "camera": "cam2_bust_tele"}])
        layers.append(
            {
                "type": "gaze",
                "mode": "timeline",
                "start": 0,
                "end": total_frames,
                "intensity": 1.0,
                "fadeFrames": 6,
                "targets": [{"at": int(sh["start"]), "kind": "camera", "weight": 0.58} for sh in shots],
                "headHalflife": 0.14,
                "neckHalflife": 0.25,
                "yawSplit": [0.4, 0.6],
                "pitchSplit": [0.5, 0.5],
                "maxYawDeg": 20.0,
                "maxPitchUpDeg": 6.0,
                "maxPitchDownDeg": 11.5,
            }
        )
    dance_doc["layers"] = layers
    return dance_doc


def expand_mc(
    base_scene,
    envelope,
    *,
    node="sophia",
    lip_tracks=None,
    audio_file=None,
    enable_spring_bone=True,
    preroll_frames=45,
    motion_bank=None,
    available_expressions=None,
    lead_in_frames=LEAD_IN_FRAMES,
    gap_frames=GAP_FRAMES,
    tail_out_frames=TAIL_OUT_FRAMES,
):
    """(ベースシーンdict, MC IRエンベロープ) -> (展開済みシーンdict, 音声キューシートdict)。

    完全決定論の純関数。ディスクI/Oやネットワーク呼び出しを行わない。
    """
    env = validate_envelope(envelope)
    lines = env["lines"]
    tts_items = env["tts"]
    seed = int(env["seed"])
    tier_name = env["render_tier"]
    tier = RENDER_TIERS[tier_name]

    # 各文の整数フレーム区間を決定（1コマ = 1600サンプル厳密対応）
    spans = []
    audio_lines = []
    cursor = int(lead_in_frames)
    for idx, (line, tts) in enumerate(zip(lines, tts_items)):
        n_frames = tts["samples"] // SAMPLES_PER_FRAME
        start_f = cursor
        end_f = start_f + n_frames
        spans.append((start_f, end_f))
        audio_lines.append(
            {
                "index": idx,
                "wav": tts["wav"],
                "start_frame": start_f,
                "end_frame": end_f,
                "start_sample": start_f * SAMPLES_PER_FRAME,
                "samples": tts["samples"],
                "text": line["text"],
                "emotion": line["emotion"],
                "move": line["move"],
                "crowd": line["crowd"],
                "shows_comment": bool(line.get("shows_comment", False)),
            }
        )
        cursor = end_f + (int(gap_frames) if idx < len(lines) - 1 else 0)
    total_frames = cursor + int(tail_out_frames)
    total_samples = total_frames * SAMPLES_PER_FRAME

    scene = copy.deepcopy(base_scene)
    scene["frames"] = total_frames
    scene["fps"] = FPS
    scene["resolution"] = list(tier["resolution"])
    scene["samples"] = int(tier["samples"])
    if "light" in scene and isinstance(scene["light"], dict):
        scene["light"]["shadowMap"] = int(tier["shadowMap"])
    scene.pop("audio", None)
    if audio_file is not None:
        scene["audio"] = {"file": str(audio_file), "volume": 1.0}
    scene.pop("profiles", None)

    actor = scene["nodes"][node]
    raw_trans = actor.get("translation", [0.0, 0.0, 0.0])
    if isinstance(raw_trans, dict) and "keys" in raw_trans:
        from animation import Track

        ks = raw_trans["keys"]
        tr = Track(
            [k["frame"] for k in ks],
            [k["value"] for k in ks],
            raw_trans.get("interpolation", "LINEAR"),
        )
        actor_pos = [float(v) for v in tr.at(0)]
    else:
        actor_pos = [float(v) for v in raw_trans]
    actor.pop("clips", None)
    actor.pop("choreo", None)
    # 4台固定スイッチングカメラ + 遅れフォロー + handheld
    scene["cameras"] = _stage_cameras(actor_pos, node, seed)
    scene["shots"] = _choose_shots(spans, lines, total_frames)
    cut_frames = [int(s["start"]) for s in scene["shots"][1:]]

    # 首スプリング gaze と眼球 lookAt の共通スケジュールを生成（目が先・首が後の自然視線）
    gaze_plan = _build_gaze_plan(spans, lines, scene["shots"], scene["cameras"], actor_pos, total_frames, seed)
    actor["lookAt"] = gaze_plan["look_at"]

    actor["expressions"] = _build_expression_tracks(
        spans,
        lines,
        total_frames,
        seed,
        lip_tracks=lip_tracks,
        available_expressions=available_expressions,
        cut_frames=cut_frames,
        gaze_shift_frames=gaze_plan["shift_frames"],
    )
    if enable_spring_bone:
        actor["springBone"] = {"prerollFrames": int(preroll_frames)}
    else:
        actor.pop("springBone", None)

    # 観客ペンライト連動（既存レイアウトの収容数 rows×columns を超えないよう制限）
    base_aud = scene.get("audience") if isinstance(scene.get("audience"), dict) else {}
    base_aud = copy.deepcopy(base_aud)
    aud_cap = int(base_aud.get("rows", 20)) * int(base_aud.get("columns", 40))
    base_aud["count"] = min(int(tier["audience_count"]), aud_cap)
    scene["audience"], crowd_events = _build_audience_tracks(spans, lines, total_frames, base_aud, actor_pos=actor_pos)

    # 決定論ダイジェスト（アーカイブ検証用）
    cue_sheet = {
        "version": 1,
        "turn_id": env["turn_id"],
        "seed": seed,
        "fps": FPS,
        "sample_rate": FPS * SAMPLES_PER_FRAME,
        "total_frames": total_frames,
        "total_samples": total_samples,
        "render_tier": tier_name,
        "picked_comment": env["picked_comment"],
        "lines": audio_lines,
        "crowd_events": crowd_events,
        "shots": scene["shots"],
        "gaze_plan": gaze_plan,
        "score": build_mc_score(spans, lines, total_frames, motion_bank=motion_bank),
    }
    cue_sheet["digest"] = hashlib.sha256(
        json.dumps(
            {"scene_shots": scene["shots"], "lines": audio_lines, "crowd": crowd_events, "seed": seed},
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()
    return scene, cue_sheet


def build_performance_annotations(cue_sheet):
    """MC音声キューシートから performance.build_performance 用の感情注釈リストを決定論生成する。"""
    fps = float(cue_sheet.get("fps", FPS))
    annotations = []
    for item in cue_sheet.get("lines", []):
        emo = item.get("emotion", "happy")
        intensity = 0.82 if emo in ("excited", "surprised") else 0.68
        annotations.append(
            {
                "start": round(item["start_frame"] / fps, 4),
                "end": round(item["end_frame"] / fps, 4),
                "emotion": emo,
                "intensity": intensity,
                "note": str(item.get("text", ""))[:40],
            }
        )
    return annotations
