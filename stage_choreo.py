"""Song Structure IR からステージ照明・ブルーム・ボリュメトリック演出を純関数生成し、PSE 安全クランプと実フレーム輝度監査を行う。"""

import copy
import hashlib
import json
import math
import re
import tempfile
from functools import cache
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator
from PIL import Image, UnidentifiedImageError

from auto_director import _check_frame_shrink_safety
from blink import rebase_scene
from scene_io import require
from song_structure import (
    _compress_track,
    _loads_strict_json,
    _read_json_bytes_bounded,
    _to_finite_float,
    _write_new_json_atomic,
    evaluate_energy_at,
    validate_song_structure,
)

PSE_EXIT_VIOLATION = 3
STAGE_LIGHT_IDS = ("stage_choreo_key_L", "stage_choreo_key_R")
MAX_AUDIT_FRAMES = 50000

# 4つのステージ演出プリセット（すべて ITU-R BT.709 リニア色値・安全レンジ）
MOOD_PRESETS = {
    "cyber_neon": {
        "keyColorQuiet": [0.65, 0.82, 1.0],
        "keyColorChorus": [0.92, 0.78, 1.0],
        "spotLColor": [0.15, 0.88, 1.0],
        "spotRColor": [1.0, 0.22, 0.78],
        "ambientBase": 0.35,
        "diffuseBase": 0.55,
        "diffuseGain": 0.38,
        "spotBase": 1.4,
        "spotGain": 2.4,
        "bloomBase": 0.16,
        "bloomGain": 0.32,
        "bloomRadius": 0.35,
        "volumeGain": 0.08,
    },
    "sunset_ballad": {
        "keyColorQuiet": [1.0, 0.80, 0.62],
        "keyColorChorus": [1.0, 0.88, 0.72],
        "spotLColor": [1.0, 0.58, 0.28],
        "spotRColor": [1.0, 0.44, 0.62],
        "ambientBase": 0.42,
        "diffuseBase": 0.58,
        "diffuseGain": 0.28,
        "spotBase": 1.1,
        "spotGain": 1.6,
        "bloomBase": 0.14,
        "bloomGain": 0.22,
        "bloomRadius": 0.45,
        "volumeGain": 0.06,
    },
    "idol_pop": {
        "keyColorQuiet": [0.95, 0.92, 1.0],
        "keyColorChorus": [1.0, 0.96, 0.98],
        "spotLColor": [1.0, 0.52, 0.82],
        "spotRColor": [0.42, 0.90, 1.0],
        "ambientBase": 0.48,
        "diffuseBase": 0.62,
        "diffuseGain": 0.32,
        "spotBase": 1.5,
        "spotGain": 2.0,
        "bloomBase": 0.15,
        "bloomGain": 0.26,
        "bloomRadius": 0.32,
        "volumeGain": 0.05,
    },
    "dark_electro": {
        "keyColorQuiet": [0.55, 0.70, 0.95],
        "keyColorChorus": [0.95, 0.82, 0.88],
        "spotLColor": [0.95, 0.18, 0.32],
        "spotRColor": [0.22, 0.68, 1.0],
        "ambientBase": 0.24,
        "diffuseBase": 0.45,
        "diffuseGain": 0.42,
        "spotBase": 1.2,
        "spotGain": 2.6,
        "bloomBase": 0.18,
        "bloomGain": 0.34,
        "bloomRadius": 0.38,
        "volumeGain": 0.10,
    },
}

# sRGB -> リニア変換 LUT（256 段階厳密 IEC 61966-2-1）
_SRGB_LUT = np.array(
    [
        (c / 255.0) / 12.92
        if (c / 255.0) <= 0.04045
        else (((c / 255.0) + 0.055) / 1.055) ** 2.4
        for c in range(256)
    ],
    dtype=np.float64,
)


@cache
def _stage_schema_doc():
    schema_path = Path(__file__).with_name("stage_choreo.schema.json")
    return json.loads(schema_path.read_text(encoding="utf-8"))


@cache
def _stage_validator_for(kind: str):
    doc = _stage_schema_doc()
    target = "pseAuditReport" if kind == "pse_audit_report" else "stageArrangeReport"
    return Draft202012Validator(
        {"$schema": doc["$schema"], "$defs": doc["$defs"], "$ref": f"#/$defs/{target}"}
    )


@cache
def _scene_validator():
    schema_path = Path(__file__).with_name("scene.schema.json")
    return Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8")))


def validate_stage_report(doc: dict) -> dict:
    require(isinstance(doc, dict), "$", "レポートは JSON オブジェクトが必要です")
    kind = doc.get("kind")
    require(
        kind in ("pse_audit_report", "stage_choreography_report"),
        "$.kind",
        f"未対応のレポート種別です: {kind}",
    )
    err = next(_stage_validator_for(kind).iter_errors(doc), None)
    if err is not None:
        path = ".".join(map(str, err.path)) or "$"
        raise ValueError(f"ステージ演出レポート スキーマ違反 ({path}): {err.message}")
    return doc


def _count_opposing_flashes(
    series: np.ndarray,
    fps: float,
    min_delta: float,
    *,
    dark_cap=None,
    max_flashes_per_sec: float = 3.0,
):
    """1秒スライディング窓ごとの対向遷移（明→暗 / 暗→明）を厳密検出し、最大フラッシュ周波数 [Hz] と違反窓を返す。

    極値追跡 (cur_min / cur_max) を行い、dark_cap 未達の中間値でアンカーをリセットしないため、
    0.95 -> 0.82 -> 0.75 のような多段遷移や初期値からの対称振動も取りこぼさない。
    """
    n = len(series)
    if n < 2:
        return 0.0, [0, max(1, n)], []

    events = []  # list of (frame, direction: +1 or -1)
    cur_min = float(series[0])
    cur_max = float(series[0])
    last_dir = 0  # 0: 未定, +1: 直前が上昇完了 (ピーク追跡中), -1: 直前が下降完了 (谷追跡中)

    for t in range(1, n):
        cur = float(series[t])
        if last_dir == 0:
            if cur < cur_min:
                cur_min = cur
            if cur > cur_max:
                cur_max = cur
            up_ok = (cur - cur_min >= min_delta) and (dark_cap is None or cur_min < dark_cap)
            down_ok = (cur_max - cur >= min_delta) and (dark_cap is None or cur < dark_cap)
            if up_ok:
                events.append((t, 1))
                last_dir = 1
                cur_max = cur
            elif down_ok:
                events.append((t, -1))
                last_dir = -1
                cur_min = cur
        elif last_dir == 1:
            # 上昇状態: さらに高くなればピークを更新、min_delta 以上下がり暗側 < dark_cap なら下降イベント確定
            if cur > cur_max:
                cur_max = cur
            elif (cur_max - cur >= min_delta) and (dark_cap is None or cur < dark_cap):
                events.append((t, -1))
                last_dir = -1
                cur_min = cur
        else:  # last_dir == -1
            # 下降状態: さらに低くなれば谷を更新、min_delta 以上上がり暗側 < dark_cap なら上昇イベント確定
            if cur < cur_min:
                cur_min = cur
            elif (cur - cur_min >= min_delta) and (dark_cap is None or cur_min < dark_cap):
                events.append((t, 1))
                last_dir = 1
                cur_max = cur

    win_frames = max(2, math.ceil(fps))
    max_flashes = 0.0
    worst_window = [0, min(n, win_frames)]
    violation_windows = []

    ev_frames = [e[0] for e in events]
    left = 0
    for right, ef in enumerate(ev_frames):
        while ev_frames[left] <= ef - win_frames:
            left += 1
        flashes = (right - left + 1) / 2.0
        w_start = max(0, ef - win_frames + 1)
        w_end = min(n, ef + 1)
        if flashes > max_flashes:
            max_flashes = flashes
            worst_window = [w_start, w_end]
        if flashes > max_flashes_per_sec:
            if not violation_windows or w_start > violation_windows[-1][1]:
                violation_windows.append([w_start, w_end, flashes])
            else:
                violation_windows[-1][1] = max(violation_windows[-1][1], w_end)
                violation_windows[-1][2] = max(violation_windows[-1][2], flashes)

    return (
        round(float(max_flashes), 4),
        worst_window,
        [(a, b, fl) for a, b, fl in violation_windows],
    )


def apply_pse_safety_clamp(
    values: np.ndarray,
    fps: float,
    *,
    lo: float,
    hi: float,
    max_rate_per_sec: float = 1.6,
):
    """光感受性発作 (PSE) 予防のため、実信号振幅ベースのスルーレート制限とトラック全体の反復平滑化を行う。"""
    arr = np.clip(np.asarray(values, dtype=np.float64), lo, hi)
    n = len(arr)
    if n <= 1:
        return arr, 0

    # 実信号のダイナミックレンジを基準にし、狭振幅の高周波ストロボも見逃さず抑制する
    clip_span = max(1e-6, hi - lo)
    actual_span = float(np.max(arr) - np.min(arr))
    eff_span = min(clip_span, max(0.15 * clip_span, actual_span))
    max_step = (max_rate_per_sec * eff_span) / max(0.25, float(fps))

    clamped = arr.copy()
    for i in range(1, n):
        delta = clamped[i] - clamped[i - 1]
        if abs(delta) > max_step:
            clamped[i] = clamped[i - 1] + math.copysign(max_step, delta)

    # 実信号幅の 10% を遷移閾値とし、1秒窓 <= 2.5 Hz に収束するまでトラック全体を平滑化
    min_delta = max(1e-4, 0.10 * max(actual_span, 0.10 * clip_span))
    for _ in range(10):
        rate_hz, _, _ = _count_opposing_flashes(
            clamped, fps, min_delta=min_delta, max_flashes_per_sec=2.5
        )
        if rate_hz <= 2.5:
            break
        k = max(3, int(round(fps * 0.30)) | 1)
        pad = k // 2
        padded = np.pad(clamped, (pad, pad), mode="edge")
        kernel = np.ones(k, dtype=np.float64) / float(k)
        clamped = np.clip(np.convolve(padded, kernel, mode="valid"), lo, hi)

    clamped = np.clip(clamped, lo, hi)
    clamped_count = int(np.sum(np.abs(clamped - arr) > 1e-6))
    return clamped, clamped_count


def _compress_vec3_track(values: np.ndarray, tol: float = 0.015):
    """3 要素ベクトル時系列 (N, 3) を反復 RDP で誤差 tol 以内の [{'t': int, 'v': [x,y,z]}] へ圧縮する。"""
    n = len(values)
    if n == 0:
        return [{"t": 0, "v": [0.0, 0.0, 0.0]}]
    if n == 1:
        return [{"t": 0, "v": [round(float(x), 4) for x in values[0]]}]

    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[n - 1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a <= 1:
            continue
        va, vb = values[a], values[b]
        ts = (np.arange(a + 1, b, dtype=np.float64) - a) / float(b - a)
        interp = va[None, :] + ts[:, None] * (vb - va)[None, :]
        errs = np.max(np.abs(values[a + 1 : b] - interp), axis=1)
        rel_idx = int(np.argmax(errs))
        if float(errs[rel_idx]) > tol:
            mid = a + 1 + rel_idx
            keep[mid] = True
            stack.append((a, mid))
            stack.append((mid, b))
    indices = np.flatnonzero(keep)
    return [
        {"t": int(i), "v": [round(float(x), 4) for x in values[i]]}
        for i in indices
    ]


def _compress_scalar_track(values: np.ndarray, lo: float, hi: float, tol: float = 0.015):
    """スカラー時系列を [{'t': int, 'v': float}] へ圧縮する。"""
    n = len(values)
    if n == 0:
        return [{"t": 0, "v": round(lo, 4)}]
    span = max(1e-6, hi - lo)
    norm = np.clip((values - lo) / span, 0.0, 1.0)
    keys = _compress_track(norm, tol=tol)
    return [
        {"t": int(k["f"]), "v": round(float(np.clip(lo + k["v"] * span, lo, hi)), 4)}
        for k in keys
    ]


def _remap_indexed_target(target: str, prefix: str, index_map: dict[int, int]):
    """'/lights/N/...' や '/post/N/...' 形式のターゲットを index_map に従って安全に付け替える（削除対象は None）。"""
    if not isinstance(target, str) or not target.startswith(prefix):
        return target
    rest = target[len(prefix) :]
    parts = rest.split("/", 1)
    if not (parts[0].isascii() and parts[0].isdigit()):
        return target
    old_idx = int(parts[0])
    if old_idx not in index_map:
        return None
    new_idx = index_map[old_idx]
    suffix = "/" + parts[1] if len(parts) > 1 else ""
    return f"{prefix}{new_idx}{suffix}"


def arrange_stage_scene(
    base_doc: dict,
    song_ir: dict,
    *,
    song_ir_sha256: str,
    mood: str = "cyber_neon",
    intensity: float = 1.0,
    pse_safe: bool = True,
    add_lights: bool = True,
    add_bloom: bool = True,
    sync_frames: bool = False,
):
    """Song Structure IR とムードプリセットからステージ照明・ブルーム・ボリュメトリック演出を純関数生成する。"""
    validate_song_structure(song_ir)
    require(mood in MOOD_PRESETS, "$.mood", f"未対応のムードプリセットです: {mood}")
    intensity = _to_finite_float(intensity, "$.intensity")
    require(0.1 <= intensity <= 2.0, "$.intensity", "intensity は 0.1〜2.0 の範囲で指定してください")

    doc = copy.deepcopy(base_doc)
    base_err = next(_scene_validator().iter_errors(doc), None)
    if base_err is not None:
        path = ".".join(map(str, base_err.path)) or "$"
        raise ValueError(f"ベースシーンが scene.schema.json に違反しています ({path}): {base_err.message}")

    scene_fps = float(doc["fps"])
    require(
        abs(scene_fps - float(song_ir["fps"])) <= 1e-4,
        "$.fps",
        f"ベースシーンの fps ({scene_fps}) が Song Structure IR ({song_ir['fps']}) と一致しません",
    )
    old_frames = int(doc["frames"])
    frames = int(song_ir["frames"])
    if sync_frames:
        if frames < old_frames:
            _check_frame_shrink_safety(doc, frames, scene_fps)
        doc["frames"] = frames
    else:
        require(
            old_frames == frames,
            "$.frames",
            f"ベースシーンの frames ({old_frames}) が Song Structure IR ({frames}) と一致しません（--sync-frames で同期可能）",
        )

    preset = MOOD_PRESETS[mood]
    fps = float(song_ir["fps"])

    # 1) 全フレームの5帯域エネルギーとセクションブーストを純関数評価
    low = np.zeros(frames, dtype=np.float64)
    mid = np.zeros(frames, dtype=np.float64)
    high = np.zeros(frames, dtype=np.float64)
    total = np.zeros(frames, dtype=np.float64)
    onset = np.zeros(frames, dtype=np.float64)
    for f in range(frames):
        e = evaluate_energy_at(song_ir, f)
        low[f] = e["low"]
        mid[f] = e["mid"]
        high[f] = e["high"]
        total[f] = e["total"]
        onset[f] = e["onset"]

    chorus_mask = np.zeros(frames, dtype=np.float64)
    for sec in song_ir["sections"]:
        if sec["label"] in ("chorus", "drop"):
            chorus_mask[int(sec["startFrame"]) : int(sec["endFrame"])] = 1.0
        elif sec["label"] == "pre_chorus":
            chorus_mask[int(sec["startFrame"]) : int(sec["endFrame"])] = 0.45

    drop_env = np.zeros(frames, dtype=np.float64)
    decay_frames = max(2, int(round(fps * 0.6)))
    for d in song_ir["drops"]:
        df = int(d["frame"])
        end_d = min(frames, df + decay_frames)
        t_rel = np.arange(end_d - df, dtype=np.float64) / float(decay_frames)
        drop_env[df:end_d] = np.maximum(drop_env[df:end_d], (1.0 - t_rel) ** 2)

    # 2) ディレクショナルキーライト・スポットライト・ブルームのフレーム波形を生成
    diffuse_raw = (
        preset["diffuseBase"]
        + intensity * preset["diffuseGain"] * (0.55 * total + 0.30 * chorus_mask + 0.15 * drop_env)
    )
    spot_l_raw = (
        preset["spotBase"]
        + intensity * preset["spotGain"] * (0.60 * low + 0.25 * chorus_mask + 0.15 * onset)
    )
    spot_r_raw = (
        preset["spotBase"]
        + intensity * preset["spotGain"] * (0.60 * high + 0.25 * chorus_mask + 0.15 * drop_env)
    )
    bloom_raw = (
        preset["bloomBase"]
        + intensity * preset["bloomGain"] * (0.50 * total + 0.30 * high + 0.20 * drop_env)
    )

    clamped_tracks = 0
    clamped_samples = 0
    max_rate = 1.6

    def _safe_series(raw_arr, lo_v, hi_v):
        nonlocal clamped_tracks, clamped_samples
        if pse_safe:
            out_arr, cnt = apply_pse_safety_clamp(raw_arr, fps, lo=lo_v, hi=hi_v, max_rate_per_sec=max_rate)
            if cnt > 0:
                clamped_tracks += 1
                clamped_samples += cnt
            return out_arr
        return np.clip(raw_arr, lo_v, hi_v)

    diffuse_arr = _safe_series(diffuse_raw, 0.10, 1.80)
    spot_l_arr = _safe_series(spot_l_raw, 0.10, 6.00)
    spot_r_arr = _safe_series(spot_r_raw, 0.10, 6.00)
    bloom_arr = _safe_series(bloom_raw, 0.0, 0.85)

    c_quiet = np.asarray(preset["keyColorQuiet"], dtype=np.float64)
    c_chorus = np.asarray(preset["keyColorChorus"], dtype=np.float64)
    mix_t = np.clip(0.5 * chorus_mask + 0.5 * total, 0.0, 1.0)
    if pse_safe:
        mix_t, cnt = apply_pse_safety_clamp(mix_t, fps, lo=0.0, hi=1.0, max_rate_per_sec=1.2)
        if cnt > 0:
            clamped_tracks += 1
            clamped_samples += cnt
    key_color_arr = c_quiet[None, :] + mix_t[:, None] * (c_chorus - c_quiet)[None, :]

    bpm = float(song_ir["bpm"])
    t_sec = np.arange(frames, dtype=np.float64) / fps
    sweep_phase = 2.0 * math.pi * (bpm / 240.0) * t_sec
    spot_l_target = np.stack(
        [
            0.85 * np.sin(sweep_phase),
            np.full(frames, 1.0, dtype=np.float64),
            0.35 * np.cos(sweep_phase),
        ],
        axis=-1,
    )

    # 3) ライトの安全な除去・再番号付け（既存ユーザーライトの /lights/N/* トラックを完全保持）
    base_light = dict(doc.get("light", {}))
    base_light.setdefault("direction", [-0.4, 0.8, 0.5])
    if "ambient" not in base_light:
        base_light["ambient"] = float(preset["ambientBase"])
    base_light["diffuse"] = round(float(diffuse_arr[0]), 4)
    base_light["color"] = [round(float(x), 4) for x in key_color_arr[0]]
    doc["light"] = base_light

    orig_lights = list(doc.get("lights", []))
    kept_lights = []
    light_index_map = {}
    for old_i, lt in enumerate(orig_lights):
        if isinstance(lt, dict) and lt.get("id") in STAGE_LIGHT_IDS:
            continue
        light_index_map[old_i] = len(kept_lights)
        kept_lights.append(lt)

    lights_added = []
    spot_l_idx = None
    spot_r_idx = None
    if add_lights:
        require(
            len(kept_lights) + 2 <= 64,
            "$.lights",
            "ステージライト2灯を追加すると lights 上限(64)を超えます",
        )
        spot_l_idx = len(kept_lights)
        kept_lights.append(
            {
                "id": STAGE_LIGHT_IDS[0],
                "type": "spot",
                "position": [-2.6, 3.2, -1.8],
                "target": [round(float(x), 4) for x in spot_l_target[0]],
                "color": list(preset["spotLColor"]),
                "intensity": round(float(spot_l_arr[0]), 4),
                "range": 14.0,
                "innerConeAngle": 18.0,
                "outerConeAngle": 42.0,
            }
        )
        spot_r_idx = len(kept_lights)
        kept_lights.append(
            {
                "id": STAGE_LIGHT_IDS[1],
                "type": "spot",
                "position": [2.6, 3.2, -1.8],
                "target": [0.0, 1.0, 0.0],
                "color": list(preset["spotRColor"]),
                "intensity": round(float(spot_r_arr[0]), 4),
                "range": 14.0,
                "innerConeAngle": 18.0,
                "outerConeAngle": 42.0,
            }
        )
        lights_added = list(STAGE_LIGHT_IDS)
    if kept_lights or "lights" in doc:
        doc["lights"] = kept_lights

    # 4) post の bloom 確保（tone/grade/lut/dither の手前へ挿入し、既存 /post/N/* トラックを安全に付け替え）
    orig_post = list(doc.get("post", []))
    post_index_map = {i: i for i in range(len(orig_post))}
    bloom_idx = None
    if add_bloom:
        post_ops = copy.deepcopy(orig_post)
        for idx_p, op in enumerate(post_ops):
            if isinstance(op, dict) and op.get("op") == "bloom":
                bloom_idx = idx_p
                op["strength"] = round(float(bloom_arr[0]), 4)
                break
        if bloom_idx is None:
            bloom_op = {
                "op": "bloom",
                "radius": float(preset["bloomRadius"]),
                "strength": round(float(bloom_arr[0]), 4),
                "streak": 0.0,
            }
            # post.py の制約（dither は末尾、bloom は tone/grade/lut/dither より前のリニア段）を厳守
            insert_pos = next(
                (
                    i
                    for i, op in enumerate(post_ops)
                    if isinstance(op, dict) and op.get("op") in ("tone", "grade", "lut", "dither")
                ),
                len(post_ops),
            )
            post_ops.insert(insert_pos, bloom_op)
            bloom_idx = insert_pos
            post_index_map = {
                old_i: (old_i if old_i < insert_pos else old_i + 1)
                for old_i in range(len(orig_post))
            }
        doc["post"] = post_ops

    new_tracks = [
        {"target": "/light/diffuse", "keys": _compress_scalar_track(diffuse_arr, 0.10, 1.80)},
        {"target": "/light/color", "keys": _compress_vec3_track(key_color_arr, tol=0.015)},
    ]
    if spot_l_idx is not None and spot_r_idx is not None:
        new_tracks.extend(
            [
                {
                    "target": f"/lights/{spot_l_idx}/intensity",
                    "keys": _compress_scalar_track(spot_l_arr, 0.10, 6.00),
                },
                {
                    "target": f"/lights/{spot_l_idx}/target",
                    "keys": _compress_vec3_track(spot_l_target, tol=0.02),
                },
                {
                    "target": f"/lights/{spot_r_idx}/intensity",
                    "keys": _compress_scalar_track(spot_r_arr, 0.10, 6.00),
                },
            ]
        )
    if bloom_idx is not None:
        new_tracks.append(
            {
                "target": f"/post/{bloom_idx}/strength",
                "keys": _compress_scalar_track(bloom_arr, 0.0, 0.85),
            }
        )

    if isinstance(doc.get("volume"), dict) and "density" in doc["volume"]:
        base_dens = float(doc["volume"]["density"])
        vol_raw = base_dens + intensity * preset["volumeGain"] * (0.6 * total + 0.4 * chorus_mask)
        vol_arr = _safe_series(vol_raw, 0.0, max(0.5, base_dens + 0.35))
        # doc["volume"]["density"] 本体は変更せずトラックのみ更新し、再実行時のドリフトを防ぐ
        new_tracks.append(
            {
                "target": "/volume/density",
                "keys": _compress_scalar_track(vol_arr, 0.0, max(0.5, base_dens + 0.35)),
            }
        )

    # 既存 timeline トラックを index_map で正確に付け替え、削除対象と今回管理対象のみ置換
    managed_targets = {t["target"] for t in new_tracks}
    timeline = copy.deepcopy(doc.get("timeline", {})) if isinstance(doc.get("timeline"), dict) else {}
    kept_tracks = []
    for tr in timeline.get("tracks", []):
        if not isinstance(tr, dict):
            continue
        tgt = tr.get("target", "")
        if isinstance(tgt, str) and tgt.startswith("/lights/"):
            tgt = _remap_indexed_target(tgt, "/lights/", light_index_map)
            if tgt is None:
                continue
        elif isinstance(tgt, str) and tgt.startswith("/post/"):
            tgt = _remap_indexed_target(tgt, "/post/", post_index_map)
            if tgt is None:
                continue
        if tgt in managed_targets:
            continue
        tr_copy = copy.deepcopy(tr)
        tr_copy["target"] = tgt
        kept_tracks.append(tr_copy)
    timeline["tracks"] = [*kept_tracks, *new_tracks]
    doc["timeline"] = timeline

    err = next(_scene_validator().iter_errors(doc), None)
    if err is not None:
        path = ".".join(map(str, err.path)) or "$"
        raise ValueError(f"生成したステージ演出 scene.json がスキーマに違反しています ({path}): {err.message}")

    report = {
        "schemaVersion": 1,
        "kind": "stage_choreography_report",
        "mood": mood,
        "songIrSha256": song_ir_sha256,
        "fps": fps,
        "frames": frames,
        "intensity": float(intensity),
        "pseSafeEnabled": bool(pse_safe),
        "tracksAdded": len(new_tracks),
        "lightsAdded": lights_added,
        "pseClampStats": {
            "clampedTracks": clamped_tracks,
            "clampedSamples": clamped_samples,
            "maxRatePerSec": max_rate if pse_safe else 0.0,
        },
    }
    validate_stage_report(report)
    return doc, report


def _frame_region_metrics(rgb_u8: np.ndarray):
    """全画面＋3x3重複50%x50%領域（各25%面積・中央スポットを含む全10領域）の BT.709 相対輝度と飽和赤指標を算出する。"""
    lin = _SRGB_LUT[rgb_u8]
    r_lin = lin[..., 0]
    g_lin = lin[..., 1]
    b_lin = lin[..., 2]
    luma = 0.2126 * r_lin + 0.7152 * g_lin + 0.0722 * b_lin
    rgb_sum = r_lin + g_lin + b_lin
    is_sat_red = (rgb_sum > 1e-6) & ((r_lin / np.maximum(rgb_sum, 1e-6)) >= 0.80)
    # WCAG 2.1 / ITU-R BT.1702 飽和赤指標: (R - G - B) * 320 > 20 <=> (R - G - B) > 0.0625
    red_val = np.where(is_sat_red, np.maximum(0.0, r_lin - g_lin - b_lin), 0.0)

    h, w = luma.shape
    half_h, half_w = max(1, h // 2), max(1, w // 2)
    q_h, q_w = h // 4, w // 4
    y_ranges = ((0, half_h), (q_h, min(h, q_h + half_h)), (max(0, h - half_h), h))
    x_ranges = ((0, half_w), (q_w, min(w, q_w + half_w)), (max(0, w - half_w), w))

    slices = [(slice(0, h), slice(0, w))]
    for ya, yb in y_ranges:
        for xa, xb in x_ranges:
            slices.append((slice(ya, yb), slice(xa, xb)))

    luma_means = [float(np.mean(luma[sy, sx])) for sy, sx in slices]
    red_means = [float(np.mean(red_val[sy, sx])) for sy, sx in slices]
    return luma_means, red_means


def audit_frames_pse(
    frame_iter,
    *,
    fps: float,
    max_flashes_per_sec: float = 3.0,
    min_luma_delta: float = 0.10,
    dark_luma_threshold: float = 0.80,
    min_red_delta: float = 0.0625,
) -> dict:
    """実フレーム列（ポストブルーム後 sRGB uint8）を ITU-R BT.1702 / WCAG 2.1 基準で PSE 監査する。

    画像本体は 1 フレームずつ破棄してスカラー時系列（フレーム数 × 10 領域）のみを保持する。
    """
    fps = _to_finite_float(fps, "$.fps")
    require(0.25 <= fps <= 240.0, "$.fps", "fps は [0.25, 240] の範囲で指定してください")
    max_flashes_per_sec = _to_finite_float(max_flashes_per_sec, "$.maxFlashesPerSecond")
    require(max_flashes_per_sec > 0.0, "$.maxFlashesPerSecond", "max_flashes_per_sec は正値が必要です")

    n_regions = 10
    region_luma = [[] for _ in range(n_regions)]
    region_red = [[] for _ in range(n_regions)]
    n_frames = 0
    for rgb in frame_iter:
        n_frames += 1
        require(n_frames <= MAX_AUDIT_FRAMES, "$.frames", f"監査フレーム上限 ({MAX_AUDIT_FRAMES}) を超えています")
        arr = np.asarray(rgb, dtype=np.uint8)
        require(arr.ndim == 3 and arr.shape[2] == 3, "$.frame", "RGB フレームは (H, W, 3) uint8 が必要です")
        lm, rm = _frame_region_metrics(arr)
        for idx in range(n_regions):
            region_luma[idx].append(lm[idx])
            region_red[idx].append(rm[idx])

    require(n_frames >= 1, "$.frames", "監査対象フレームが 1 枚以上必要です")

    max_gen_hz = 0.0
    max_red_hz = 0.0
    worst_hz = 0.0
    max_delta_luma = 0.0
    worst_win = [0, min(n_frames, max(2, math.ceil(fps)))]
    raw_violations = []

    for idx in range(n_regions):
        l_arr = np.asarray(region_luma[idx], dtype=np.float64)
        r_arr = np.asarray(region_red[idx], dtype=np.float64)
        if n_frames >= 2:
            d_max = float(np.max(np.abs(np.diff(l_arr))))
            if d_max > max_delta_luma:
                max_delta_luma = d_max

        g_hz, g_win, g_viols = _count_opposing_flashes(
            l_arr,
            fps,
            min_delta=min_luma_delta,
            dark_cap=dark_luma_threshold,
            max_flashes_per_sec=max_flashes_per_sec,
        )
        if g_hz > max_gen_hz:
            max_gen_hz = g_hz
        if g_hz > worst_hz:
            worst_hz = g_hz
            worst_win = g_win
        for ws, we, fl in g_viols:
            raw_violations.append(("general_luminance_flash", int(ws), int(we), float(fl)))

        r_hz, r_win, r_viols = _count_opposing_flashes(
            r_arr,
            fps,
            min_delta=min_red_delta,
            dark_cap=None,
            max_flashes_per_sec=max_flashes_per_sec,
        )
        if r_hz > max_red_hz:
            max_red_hz = r_hz
        if r_hz > worst_hz:
            worst_hz = r_hz
            worst_win = r_win
        for ws, we, fl in r_viols:
            raw_violations.append(("saturated_red_flash", int(ws), int(we), float(fl)))

    # 複数領域で重なる同一種別の違反区間をマージして見やすく集約
    raw_violations.sort(key=lambda x: (x[0], x[1], x[2]))
    merged = []
    for kind_v, ws, we, fl in raw_violations:
        if merged and merged[-1][0] == kind_v and ws <= merged[-1][2]:
            merged[-1][2] = max(merged[-1][2], we)
            merged[-1][3] = max(merged[-1][3], fl)
        else:
            merged.append([kind_v, ws, we, fl])
    violations = [
        {
            "kind": kind_v,
            "startFrame": ws,
            "endFrame": we,
            "flashesPerSec": round(fl, 4),
        }
        for kind_v, ws, we, fl in sorted(merged, key=lambda x: (x[1], x[0]))
    ]

    passed = (max_gen_hz <= max_flashes_per_sec) and (max_red_hz <= max_flashes_per_sec)
    report = {
        "schemaVersion": 1,
        "kind": "pse_audit_report",
        "passed": bool(passed),
        "fps": float(fps),
        "framesAudited": int(n_frames),
        "limits": {
            "maxFlashesPerSecond": float(max_flashes_per_sec),
            "minLumaDelta": float(min_luma_delta),
            "darkLumaThreshold": float(dark_luma_threshold),
            "minRedDelta": float(min_red_delta),
        },
        "maxGeneralFlashesPerSec": round(float(max_gen_hz), 4),
        "maxRedFlashesPerSec": round(float(max_red_hz), 4),
        "maxDeltaLuma": round(float(max_delta_luma), 4),
        "worstWindowFrames": [int(worst_win[0]), int(worst_win[1])],
        "violations": violations,
    }
    return validate_stage_report(report)


def _resolve_audit_resolution(src_res, audit_width, audit_height):
    """元シーンのアスペクト比を維持しつつ既定長辺 160px 以内の監査解像度を決定する。"""
    src_w = max(16, int(src_res[0])) if isinstance(src_res, list) and len(src_res) == 2 else 160
    src_h = max(16, int(src_res[1])) if isinstance(src_res, list) and len(src_res) == 2 else 90
    if audit_width is None and audit_height is None:
        scale = min(1.0, 160.0 / float(max(src_w, src_h)))
        aw = max(16, int(round(src_w * scale)))
        ah = max(16, int(round(src_h * scale)))
    elif audit_width is not None and audit_height is None:
        aw = audit_width
        ah = max(16, min(1080, int(round(aw * (src_h / float(src_w))))))
    elif audit_width is None and audit_height is not None:
        ah = audit_height
        aw = max(16, min(1920, int(round(ah * (src_w / float(src_h))))))
    else:
        aw, ah = audit_width, audit_height
    require(
        type(aw) is int and type(ah) is int and 16 <= aw <= 1920 and 16 <= ah <= 1080,
        "$.auditResolution",
        "監査解像度は 16〜1920 × 16〜1080 の整数で指定してください",
    )
    return aw, ah


def audit_scene_pse(
    scene_path,
    *,
    audit_width: int | None = None,
    audit_height: int | None = None,
    full_res: bool = False,
    bakes=None,
    max_flashes_per_sec: float = 3.0,
) -> dict:
    """scene.json を実描画（ポストブルーム適用後）して PSE 光過敏性フラッシュ監査を実行する。"""
    from scene import Scene

    sp = Path(scene_path).resolve()
    require(sp.is_file(), "$.input", f"シーンファイルが見つかりません: {sp}")
    if full_res:
        sc = Scene(sp, bakes=bakes)
        require(
            sc.frames <= MAX_AUDIT_FRAMES,
            "$.frames",
            f"監査フレーム上限 ({MAX_AUDIT_FRAMES}) を超えています ({sc.frames})",
        )
        return audit_frames_pse(
            (sc.frame(f) for f in range(sc.frames)),
            fps=float(sc.fps),
            max_flashes_per_sec=max_flashes_per_sec,
        )

    raw = _read_json_bytes_bounded(sp, "$.input")
    doc = _loads_strict_json(raw)
    require(isinstance(doc, dict) and "nodes" in doc, "$.input", "単一シーン JSON を指定してください")
    aw, ah = _resolve_audit_resolution(doc.get("resolution"), audit_width, audit_height)
    doc["resolution"] = [aw, ah]
    doc["samples"] = 1
    with tempfile.TemporaryDirectory(prefix=".pse-audit-") as td:
        tmp_dir = Path(td).resolve()
        tmp_scene = tmp_dir / "audit.scene.json"
        rebase_scene(doc, sp.parent, tmp_dir)
        tmp_scene.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        sc = Scene(tmp_scene, bakes=bakes)
        require(
            sc.frames <= MAX_AUDIT_FRAMES,
            "$.frames",
            f"監査フレーム上限 ({MAX_AUDIT_FRAMES}) を超えています ({sc.frames})",
        )
        return audit_frames_pse(
            (sc.frame(f) for f in range(sc.frames)),
            fps=float(sc.fps),
            max_flashes_per_sec=max_flashes_per_sec,
        )


def _load_png_rgb_u8(path: Path) -> np.ndarray:
    """16bit グレースケールやアルファ付き PNG を含め、正確な 8bit sRGB (H, W, 3) へ変換する。"""
    with Image.open(path) as im:
        if im.mode in ("I;16", "I;16B", "I;16L", "I;16N"):
            arr16 = np.asarray(im, dtype=np.uint16)
            g8 = (arr16 >> 8).astype(np.uint8)
            return np.stack([g8, g8, g8], axis=-1)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            return np.asarray(Image.alpha_composite(bg, rgba).convert("RGB"), dtype=np.uint8)
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _natural_sort_key(path: Path):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def audit_frames_dir_pse(frames_dir, *, fps: float, max_flashes_per_sec: float = 3.0) -> dict:
    """連番 PNG ディレクトリに対して自然順ソートで PSE 輝度監査を実行する。"""
    d = Path(frames_dir).resolve()
    require(d.is_dir(), "$.framesDir", f"フレームディレクトリが見つかりません: {d}")
    pngs = sorted(
        (p for p in d.iterdir() if p.is_file() and p.suffix.lower() == ".png"),
        key=_natural_sort_key,
    )
    require(bool(pngs), "$.framesDir", f"PNG ファイルが見つかりません: {d}")
    require(len(pngs) <= MAX_AUDIT_FRAMES, "$.framesDir", f"PNG 枚数が上限 ({MAX_AUDIT_FRAMES}) を超えています")

    def _iter_pngs():
        for p in pngs:
            try:
                yield _load_png_rgb_u8(p)
            except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
                raise ValueError(f"PNG を読み込めません: {p} ({exc})") from exc

    return audit_frames_pse(
        _iter_pngs(), fps=fps, max_flashes_per_sec=max_flashes_per_sec
    )


def configure_parser(parser, parents=()):
    subs = parser.add_subparsers(dest="stage_command", required=True)
    p_arr = subs.add_parser(
        "arrange",
        parents=list(parents),
        help="Song Structure IR から音楽連動のステージ照明・ブルーム演出を生成（PSE安全クランプ既定ON）",
    )
    p_arr.add_argument("input", type=Path, help="ベースとなる単一シーン JSON")
    p_arr.add_argument("--song-ir", type=Path, required=True, help="Song Structure IR JSON")
    p_arr.add_argument(
        "--mood",
        default="cyber_neon",
        choices=tuple(MOOD_PRESETS.keys()),
        help="ステージ演出ムードプリセット（既定 cyber_neon）",
    )
    p_arr.add_argument("--intensity", type=float, default=1.0, help="演出強度 0.1〜2.0（既定 1.0）")
    p_arr.add_argument(
        "--allow-unsafe-flash",
        action="store_true",
        help="PSE 光過敏性安全クランプを明示的に無効化する（非推奨・要手動監査）",
    )
    p_arr.add_argument("--no-lights", action="store_true", help="ステージ用スポットライト2灯を追加しない")
    p_arr.add_argument("--no-bloom", action="store_true", help="ブルーム強度アニメーションを追加しない")
    p_arr.add_argument("--sync-frames", action="store_true", help="出力 scene.json の frames を Song Structure IR に同期")
    p_arr.add_argument("--out", type=Path, required=True, help="新規出力 scene.json のパス")
    p_arr.add_argument("--report-out", type=Path, help="ステージ演出レポート JSON の保存先（任意）")

    p_pse = subs.add_parser(
        "pse-audit",
        parents=list(parents),
        help="実描画フレーム（ポストブルーム後）の ITU-R BT.1702 / WCAG PSE フラッシュ監査（違反時終了コード 3）",
    )
    src_group = p_pse.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--scene", type=Path, help="監査対象の単一シーン JSON")
    src_group.add_argument("--frames-dir", type=Path, help="監査対象の連番 PNG ディレクトリ")
    p_pse.add_argument("--fps", type=float, help="--frames-dir 監査時のフレームレート（--frames-dir 指定時必須）")
    p_pse.add_argument("--audit-width", type=int, help="シーン監査描画幅（既定 160、--scene かつ --full-res 以外のみ）")
    p_pse.add_argument("--audit-height", type=int, help="シーン監査描画高（既定 90、--scene かつ --full-res 以外のみ）")
    p_pse.add_argument("--full-res", action="store_true", help="シーンの本番解像度のまま全フレーム監査（--scene のみ）")
    p_pse.add_argument("--max-flashes", type=float, default=3.0, help="1秒あたり許容フラッシュ回数上限（既定 3.0）")
    p_pse.add_argument("--bakes", type=Path, help="ベイクディレクトリ")
    p_pse.add_argument("--out", type=Path, help="PSE 監査レポート JSON の保存先（任意）")
    return parser


def run(args) -> int:
    if args.stage_command == "arrange":
        base_path = Path(args.input).resolve()
        require(base_path.is_file(), "$.input", f"ベースシーンが見つかりません: {base_path}")
        base_doc = _loads_strict_json(_read_json_bytes_bounded(base_path, "$.input"))
        require(isinstance(base_doc, dict) and "nodes" in base_doc, "$.input", "単一シーン JSON を指定してください")

        song_path = Path(args.song_ir).resolve()
        require(song_path.is_file(), "$.songIr", f"Song Structure IR が見つかりません: {song_path}")
        song_raw = _read_json_bytes_bounded(song_path, "$.songIr")
        song_sha = hashlib.sha256(song_raw).hexdigest()
        song_ir = validate_song_structure(_loads_strict_json(song_raw))

        out_scene = Path(args.out).resolve()
        report_out = Path(args.report_out).resolve() if args.report_out is not None else None
        if report_out is not None:
            require(report_out != out_scene, "$.reportOut", "--out と --report-out に同じパスは指定できません")
            require(not report_out.exists(), "$.reportOut", f"既存ファイル保護のため新しい出力先を指定してください: {report_out}")
        require(not out_scene.exists(), "$.out", f"既存ファイル保護のため新しい出力先を指定してください: {out_scene}")

        compiled, report = arrange_stage_scene(
            base_doc,
            song_ir,
            song_ir_sha256=song_sha,
            mood=args.mood,
            intensity=args.intensity,
            pse_safe=not args.allow_unsafe_flash,
            add_lights=not args.no_lights,
            add_bloom=not args.no_bloom,
            sync_frames=bool(args.sync_frames),
        )
        rebase_scene(compiled, base_path.parent, out_scene.parent)
        _write_new_json_atomic(out_scene, compiled)
        if report_out is not None:
            try:
                _write_new_json_atomic(report_out, report)
            except Exception:
                out_scene.unlink(missing_ok=True)
                raise

        payload = {"ok": True, "scene": str(out_scene), **report}
        if report_out is not None:
            payload["report"] = str(report_out)
        print(json.dumps(payload, ensure_ascii=False, allow_nan=False))
        return 0

    if args.stage_command == "pse-audit":
        out_path = Path(args.out).resolve() if args.out is not None else None
        if out_path is not None:
            require(
                not out_path.exists(),
                "$.out",
                f"既存ファイル保護のため新しい出力先を指定してください: {out_path}",
            )
        if args.frames_dir is not None:
            require(args.fps is not None, "$.fps", "--frames-dir 指定時は --fps が必須です")
            require(
                args.audit_width is None and args.audit_height is None and not args.full_res,
                "$.auditResolution",
                "--audit-width/--audit-height/--full-res は --scene 指定時のみ使用できます",
            )
            report = audit_frames_dir_pse(
                args.frames_dir, fps=args.fps, max_flashes_per_sec=args.max_flashes
            )
        else:
            require(args.fps is None, "$.fps", "--scene 指定時はシーンの fps を使うため --fps は指定できません")
            if args.full_res:
                require(
                    args.audit_width is None and args.audit_height is None,
                    "$.auditResolution",
                    "--full-res と --audit-width/--audit-height は併用できません",
                )
            report = audit_scene_pse(
                args.scene,
                audit_width=args.audit_width,
                audit_height=args.audit_height,
                full_res=bool(args.full_res),
                bakes=args.bakes,
                max_flashes_per_sec=args.max_flashes,
            )
        if out_path is not None:
            _write_new_json_atomic(out_path, report)
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
        return 0 if report["passed"] else PSE_EXIT_VIOLATION

    raise ValueError(f"未対応の stage サブコマンドです: {args.stage_command}")
