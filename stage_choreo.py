"""Song Structure IR からステージ照明・ブルーム・ボリュメトリック演出を純関数生成し、PSE 安全クランプと実フレーム輝度監査を行う。"""

import copy
import hashlib
import json
import math
import os
import re
import tempfile
from functools import cache
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator
from PIL import Image, UnidentifiedImageError

from auto_director import _check_frame_shrink_safety
from blink import rebase_scene
from look_presets import look_path
from scene_io import read_json, require, scene_validator
from song_structure import (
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
MAX_AUDIT_PIXELS = 3840 * 2160 * 4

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
        # 対向遷移が完結した組（1組 = 2遷移）のみをフラッシュとして計上する
        flashes = float((right - left + 1) // 2)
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
    """3 要素ベクトル時系列 (N, 3) を厳密 O(N) 線形コリドー法で誤差 tol 以内の [{'t': int, 'v': [x,y,z]}] へ圧縮する。"""
    n = len(values)
    if n == 0:
        return [{"t": 0, "v": [0.0, 0.0, 0.0]}]
    if n == 1:
        return [{"t": 0, "v": [round(float(x), 4) for x in values[0]]}]

    half_tol = max(1e-6, float(tol) * 0.5)
    indices = [0]
    a = 0
    v_a = values[0]
    s_lo = [-math.inf, -math.inf, -math.inf]
    s_hi = [math.inf, math.inf, math.inf]

    for i in range(1, n):
        dt = float(i - a)
        vi = values[i]
        feasible = True
        n_lo = [0.0, 0.0, 0.0]
        n_hi = [0.0, 0.0, 0.0]
        for c in range(3):
            lo_c = max(s_lo[c], (float(vi[c]) - half_tol - float(v_a[c])) / dt)
            hi_c = min(s_hi[c], (float(vi[c]) + half_tol - float(v_a[c])) / dt)
            if lo_c > hi_c:
                feasible = False
                break
            n_lo[c] = lo_c
            n_hi[c] = hi_c
        if not feasible:
            a = i - 1
            indices.append(a)
            v_a = values[a]
            dt = 1.0
            for c in range(3):
                s_lo[c] = (float(vi[c]) - half_tol - float(v_a[c])) / dt
                s_hi[c] = (float(vi[c]) + half_tol - float(v_a[c])) / dt
        else:
            s_lo = n_lo
            s_hi = n_hi

    if indices[-1] != n - 1:
        indices.append(n - 1)
    return [
        {"t": int(i), "v": [round(float(x), 4) for x in values[i]]}
        for i in indices
    ]


def _compress_scalar_track(values: np.ndarray, lo: float, hi: float, tol: float = 0.015):
    """スカラー時系列を厳密 O(N) 線形コリドー法で [{'t': int, 'v': float}] へ圧縮する。"""
    n = len(values)
    if n == 0:
        return [{"t": 0, "v": round(lo, 4)}]
    clipped = np.clip(np.asarray(values, dtype=np.float64), lo, hi)
    if n == 1:
        return [{"t": 0, "v": round(float(clipped[0]), 4)}]

    span = max(1e-6, hi - lo)
    half_tol = max(1e-6, float(tol) * span * 0.5)
    indices = [0]
    a = 0
    y_a = float(clipped[0])
    s_lo = -math.inf
    s_hi = math.inf

    for i in range(1, n):
        dt = float(i - a)
        yi = float(clipped[i])
        n_lo = max(s_lo, (yi - half_tol - y_a) / dt)
        n_hi = min(s_hi, (yi + half_tol - y_a) / dt)
        if n_lo > n_hi:
            a = i - 1
            indices.append(a)
            y_a = float(clipped[a])
            s_lo = yi - half_tol - y_a
            s_hi = yi + half_tol - y_a
        else:
            s_lo = n_lo
            s_hi = n_hi

    if indices[-1] != n - 1:
        indices.append(n - 1)
    return [
        {"t": int(i), "v": round(float(clipped[i]), 4)}
        for i in indices
    ]


def _pointer_parts(target: str) -> tuple[str, ...] | None:
    """RFC 6901 JSON ポインタをトークンタプルへ分解する。"""
    if not isinstance(target, str) or not target.startswith("/"):
        return None
    return tuple(tok.replace("~1", "/").replace("~0", "~") for tok in target[1:].split("/"))


def _pointers_overlap(a: tuple[str, ...] | None, b: tuple[str, ...] | None) -> bool:
    if a is None or b is None:
        return False
    return a[: len(b)] == b or b[: len(a)] == a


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
    base_dir: Path | None = None,
):
    """Song Structure IR とムードプリセットからステージ照明・ブルーム・ボリュメトリック演出を純関数生成する。"""
    validate_song_structure(song_ir)
    require(mood in MOOD_PRESETS, "$.mood", f"未対応のムードプリセットです: {mood}")
    intensity = _to_finite_float(intensity, "$.intensity")
    require(0.1 <= intensity <= 2.0, "$.intensity", "intensity は 0.1〜2.0 の範囲で指定してください")

    doc = copy.deepcopy(base_doc)
    base_err = next(scene_validator().iter_errors(doc), None)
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
    if not sync_frames:
        require(
            old_frames == frames,
            "$.frames",
            f"ベースシーンの frames ({old_frames}) が Song Structure IR ({frames}) と一致しません（--sync-frames で同期可能）",
        )

    # look から継承される lights / post を事前解決（シーン明示値があれば常にそちらを優先）
    look_doc = None
    look_file_path = None
    if "look" in doc and base_dir is not None:
        look_file_path = look_path(Path(base_dir).resolve(), doc["look"])
        loaded_look = read_json(look_file_path)
        if isinstance(loaded_look, dict):
            look_doc = loaded_look

    if "lights" in doc:
        orig_lights = list(doc["lights"])
    elif look_doc is not None and isinstance(look_doc.get("lights"), list):
        orig_lights = copy.deepcopy(look_doc["lights"])
    else:
        orig_lights = []

    kept_lights = []
    light_index_map = {}
    for old_i, lt in enumerate(orig_lights):
        if isinstance(lt, dict) and lt.get("id") in STAGE_LIGHT_IDS:
            continue
        light_index_map[old_i] = len(kept_lights)
        kept_lights.append(lt)

    if "post" in doc:
        orig_post = list(doc["post"])
    elif look_doc is not None and isinstance(look_doc.get("post"), list):
        inherited = copy.deepcopy(look_doc["post"])
        for item in inherited:
            if isinstance(item, dict) and isinstance(item.get("file"), str):
                item["file"] = os.path.relpath(
                    look_file_path.parent / item["file"], Path(base_dir).resolve()
                )
        orig_post = inherited
    else:
        orig_post = []

    # 今回置換する管理対象ターゲットを先に確定し、--sync-frames 短縮検査から置換予定トラックを除外
    planned_targets = ["/light/diffuse", "/light/color"]
    if add_lights:
        planned_l_idx = len(kept_lights)
        planned_r_idx = len(kept_lights) + 1
        planned_targets.extend(
            [
                f"/lights/{planned_l_idx}/intensity",
                f"/lights/{planned_l_idx}/target",
                f"/lights/{planned_r_idx}/intensity",
            ]
        )
    planned_bloom_idx = None
    planned_post_map = {i: i for i in range(len(orig_post))}
    if add_bloom:
        for idx_p, op in enumerate(orig_post):
            if isinstance(op, dict) and op.get("op") == "bloom":
                planned_bloom_idx = idx_p
                break
        if planned_bloom_idx is None:
            insert_pos_pre = next(
                (
                    i
                    for i, op in enumerate(orig_post)
                    if isinstance(op, dict) and op.get("op") in ("tone", "grade", "lut", "dither")
                ),
                len(orig_post),
            )
            planned_bloom_idx = insert_pos_pre
            planned_post_map = {
                old_i: (old_i if old_i < insert_pos_pre else old_i + 1)
                for old_i in range(len(orig_post))
            }
        planned_targets.append(f"/post/{planned_bloom_idx}/strength")
    if isinstance(doc.get("volume"), dict) and "density" in doc["volume"]:
        planned_targets.append("/volume/density")
    planned_parts = [_pointer_parts(t) for t in planned_targets]

    if sync_frames:
        if frames < old_frames:
            shrink_doc = copy.deepcopy(doc)
            if isinstance(shrink_doc.get("timeline"), dict) and isinstance(shrink_doc["timeline"].get("tracks"), list):
                retained = []
                for tr in shrink_doc["timeline"]["tracks"]:
                    if not isinstance(tr, dict):
                        retained.append(tr)
                        continue
                    tgt = tr.get("target", "")
                    if isinstance(tgt, str) and tgt.startswith("/lights/"):
                        tgt = _remap_indexed_target(tgt, "/lights/", light_index_map)
                        if tgt is None:
                            continue
                    elif isinstance(tgt, str) and tgt.startswith("/post/"):
                        tgt = _remap_indexed_target(tgt, "/post/", planned_post_map)
                        if tgt is None:
                            continue
                    if any(_pointers_overlap(_pointer_parts(tgt), mp) for mp in planned_parts):
                        continue
                    retained.append(tr)
                shrink_doc["timeline"]["tracks"] = retained
            _check_frame_shrink_safety(shrink_doc, frames, scene_fps)
            for si, shot in enumerate(doc.get("shots", [])):
                s_start = int(shot["start"])
                require(
                    0 <= s_start < frames,
                    f"$.shots[{si}].start",
                    f"--sync-frames 短縮後の frames ({frames}) の範囲外にショット開始 ({s_start}) があります",
                )
        doc["frames"] = frames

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

    # 3) ライトの安全な除去・再番号付け（look 継承＋既存ユーザーライトの /lights/N/* トラックを完全保持）
    base_light = dict(doc.get("light", {}))
    base_light.setdefault("direction", [-0.4, 0.8, 0.5])
    if "ambient" not in base_light:
        base_light["ambient"] = float(preset["ambientBase"])
    base_light["diffuse"] = round(float(diffuse_arr[0]), 4)
    base_light["color"] = [round(float(x), 4) for x in key_color_arr[0]]
    doc["light"] = base_light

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

    # 4) post の bloom 確保（look 継承 post を保持し、tone/grade/lut/dither の手前へ挿入＋既存 /post/N/* トラック付け替え）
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

    # 既存 timeline トラックを index_map で正確に付け替え、削除対象と親子重複する管理対象のみ置換
    managed_parts = [_pointer_parts(t["target"]) for t in new_tracks]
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
        tgt_parts = _pointer_parts(tgt)
        if any(_pointers_overlap(tgt_parts, mp) for mp in managed_parts):
            continue
        tr_copy = copy.deepcopy(tr)
        tr_copy["target"] = tgt
        kept_tracks.append(tr_copy)
    timeline["tracks"] = [*kept_tracks, *new_tracks]
    doc["timeline"] = timeline

    err = next(scene_validator().iter_errors(doc), None)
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


def _frame_pixel_features(rgb_u8: np.ndarray):
    """画素ごとの BT.709 相対輝度・飽和赤フラグ・(R-G-B)・CIE 1976 UCS (u', v') を float32 で算出する。"""
    lin = _SRGB_LUT[rgb_u8].astype(np.float32, copy=False)
    r_lin = lin[..., 0]
    g_lin = lin[..., 1]
    b_lin = lin[..., 2]
    luma = 0.2126 * r_lin + 0.7152 * g_lin + 0.0722 * b_lin

    rgb_sum = r_lin + g_lin + b_lin
    is_sat_red = (rgb_sum > 1e-6) & ((r_lin / np.maximum(rgb_sum, 1e-6)) >= 0.80)
    # ITU-R BT.1702 飽和赤指標: (R - G - B) * 320 > 20 <=> (R - G - B) > 0.0625
    red_val = np.where(is_sat_red, np.maximum(np.float32(0.0), r_lin - g_lin - b_lin), np.float32(0.0))

    # CIE 1976 UCS (u', v') 色度座標 (sRGB D65 -> XYZ -> u', v')
    x_xyz = 0.4124564 * r_lin + 0.3575761 * g_lin + 0.1804375 * b_lin
    y_xyz = 0.2126729 * r_lin + 0.7151522 * g_lin + 0.0721750 * b_lin
    z_xyz = 0.0193339 * r_lin + 0.1191920 * g_lin + 0.9503041 * b_lin
    denom = x_xyz + 15.0 * y_xyz + 3.0 * z_xyz
    has_chroma = denom > 1e-6
    safe_denom = np.where(has_chroma, denom, np.float32(1.0))
    u_prime = np.where(has_chroma, (4.0 * x_xyz) / safe_denom, np.float32(0.0))
    v_prime = np.where(has_chroma, (9.0 * y_xyz) / safe_denom, np.float32(0.0))
    return luma, is_sat_red, red_val, u_prime, v_prime, has_chroma


def _count_flash_events_in_window(event_frames: list[int], n_frames: int, fps: float, max_flashes_per_sec: float):
    """フラッシュ完了時刻列から 1 秒スライド窓内の最大回数・最悪窓・違反区間を集計する。"""
    win_frames = max(2, math.ceil(fps))
    max_fl = 0.0
    worst_win = [0, min(n_frames, win_frames)]
    viols = []
    left = 0
    for right, ef in enumerate(event_frames):
        while event_frames[left] <= ef - win_frames:
            left += 1
        fl = float(right - left + 1)
        w_start = max(0, ef - win_frames + 1)
        w_end = min(n_frames, ef + 1)
        if fl > max_fl:
            max_fl = fl
            worst_win = [w_start, w_end]
        if fl > max_flashes_per_sec:
            viols.append((w_start, w_end, fl))
    return max_fl, worst_win, viols


def audit_frames_pse(
    frame_iter,
    *,
    fps: float,
    max_flashes_per_sec: float = 3.0,
    min_luma_delta: float = 0.10,
    dark_luma_threshold: float = 0.80,
    min_red_delta: float = 0.0625,
    min_red_ucs_delta: float = 0.20,
    area_fraction: float = 0.25,
) -> dict:
    """実フレーム列（ポストブルーム後 sRGB uint8）を ITU-R BT.1702 全画面基準（同時明滅面積 >= area_fraction、
    一般輝度フラッシュ＋飽和赤 (R-G-B) および CIE 1976 UCS 色度差フラッシュ）で PSE 監査する。

    フラッシュ完了ごとに同時面積判定してフレーム時刻のみを記録するため、メモリ消費は fps・フレーム数に依存しない
    定数 O(H * W) である（WCAG 10° 視野角基準ではなく ITU-R BT.1702 の有効画面面積比率を判定する）。
    """
    fps = _to_finite_float(fps, "$.fps")
    require(0.25 <= fps <= 240.0, "$.fps", "fps は [0.25, 240] の範囲で指定してください")
    max_flashes_per_sec = _to_finite_float(max_flashes_per_sec, "$.maxFlashesPerSecond")
    require(max_flashes_per_sec > 0.0, "$.maxFlashesPerSecond", "max_flashes_per_sec は正値が必要です")
    min_red_ucs_delta = _to_finite_float(min_red_ucs_delta, "$.minRedUcsDelta")
    require(0.0 < min_red_ucs_delta <= 1.0, "$.minRedUcsDelta", "min_red_ucs_delta は (0, 1] の範囲が必要です")
    area_fraction = _to_finite_float(area_fraction, "$.areaFraction")
    require(0.0 < area_fraction <= 1.0, "$.areaFraction", "area_fraction は (0, 1] の範囲が必要です")

    frame_shape = None
    g_min = g_max = g_last_dir = g_phase = None
    r_min_v = r_max_v = r_anchor_sr = r_anchor_u = r_anchor_v = r_anchor_hc = r_last_dir = r_phase = None
    prev_luma = None

    g_flash_frames: list[int] = []
    r_flash_frames: list[int] = []
    max_delta_luma = 0.0
    n_frames = 0

    for t, rgb in enumerate(frame_iter):
        n_frames = t + 1
        require(n_frames <= MAX_AUDIT_FRAMES, "$.frames", f"監査フレーム上限 ({MAX_AUDIT_FRAMES}) を超えています")
        arr = np.asarray(rgb, dtype=np.uint8)
        require(arr.ndim == 3 and arr.shape[2] == 3, "$.frame", "RGB フレームは (H, W, 3) uint8 が必要です")
        if frame_shape is None:
            frame_shape = arr.shape[:2]
            require(
                frame_shape[0] * frame_shape[1] <= MAX_AUDIT_PIXELS,
                "$.frame",
                f"フレーム画素数が監査上限 ({MAX_AUDIT_PIXELS}) を超えています: {frame_shape}",
            )
        else:
            require(
                arr.shape[:2] == frame_shape,
                "$.frame",
                f"フレーム解像度が途中で変化しました: {frame_shape} -> {arr.shape[:2]}",
            )

        luma, sr, red_v, u_p, v_p, hc = _frame_pixel_features(arr)
        h, w = frame_shape
        total_px = h * w
        area_px = max(1, math.ceil(area_fraction * total_px))
        k_idx = max(0, total_px - area_px)

        if t == 0:
            g_min = luma.copy()
            g_max = luma.copy()
            g_last_dir = np.zeros((h, w), dtype=np.int8)
            g_phase = np.zeros((h, w), dtype=np.int8)

            r_min_v = red_v.copy()
            r_max_v = red_v.copy()
            r_anchor_sr = sr.copy()
            r_anchor_u = u_p.copy()
            r_anchor_v = v_p.copy()
            r_anchor_hc = hc.copy()
            r_last_dir = np.zeros((h, w), dtype=np.int8)
            r_phase = np.zeros((h, w), dtype=np.int8)
            prev_luma = luma
            continue

        # 同時明滅面積 (>= area_fraction) における最大フレーム間輝度差
        d_luma = np.abs(luma - prev_luma).ravel()
        d_area = float(np.partition(d_luma, k_idx)[k_idx])
        if d_area > max_delta_luma:
            max_delta_luma = d_area
        prev_luma = luma

        # --- 1) 画素ごとの一般輝度対向遷移（極値追跡＋完了ペア単位で同時面積を判定） ---
        c_min = np.minimum(g_min, luma)
        c_max = np.maximum(g_max, luma)

        init_mask = g_last_dir == 0
        up_init = init_mask & ((luma - c_min) >= min_luma_delta) & (c_min < dark_luma_threshold)
        down_init = init_mask & (~up_init) & ((c_max - luma) >= min_luma_delta) & (luma < dark_luma_threshold)
        down_from_up = (g_last_dir == 1) & ((c_max - luma) >= min_luma_delta) & (luma < dark_luma_threshold)
        up_from_down = (g_last_dir == -1) & ((luma - c_min) >= min_luma_delta) & (c_min < dark_luma_threshold)

        g_up = up_init | up_from_down
        g_down = down_init | down_from_up
        g_trans = g_up | g_down
        g_complete = g_trans & (g_phase == 1)

        g_last_dir = np.where(g_up, np.int8(1), np.where(g_down, np.int8(-1), g_last_dir))
        g_phase = np.where(g_trans, np.where(g_phase == 1, np.int8(0), np.int8(1)), g_phase)
        g_min = np.where(g_trans, luma, c_min)
        g_max = np.where(g_trans, luma, c_max)

        if int(np.count_nonzero(g_complete)) >= area_px:
            g_flash_frames.append(t)

        # --- 2) 画素ごとの飽和赤対向遷移（同方向でも極値 r_min_v / r_max_v を更新し反転を取りこぼさない） ---
        c_rmin = np.minimum(r_min_v, red_v)
        c_rmax = np.maximum(r_max_v, red_v)
        ucs_dist = np.hypot(u_p - r_anchor_u, v_p - r_anchor_v)
        ucs_jump = (sr | r_anchor_sr) & hc & r_anchor_hc & (ucs_dist >= min_red_ucs_delta)
        ucs_up = ucs_jump & ((sr & (~r_anchor_sr)) | ((sr == r_anchor_sr) & (u_p > r_anchor_u)))
        ucs_down = ucs_jump & (~ucs_up)

        r_up_cand = ((red_v - c_rmin) >= min_red_delta) | ucs_up
        r_down_cand = ((c_rmax - red_v) >= min_red_delta) | ucs_down

        r_init = r_last_dir == 0
        r_up = (r_init & r_up_cand) | ((r_last_dir == -1) & r_up_cand)
        r_down = (r_init & (~r_up_cand) & r_down_cand) | ((r_last_dir == 1) & r_down_cand)
        r_trans = r_up | r_down
        r_complete = r_trans & (r_phase == 1)

        r_last_dir = np.where(r_up, np.int8(1), np.where(r_down, np.int8(-1), r_last_dir))
        r_phase = np.where(r_trans, np.where(r_phase == 1, np.int8(0), np.int8(1)), r_phase)
        # 遷移時リセット・非遷移時も同方向ピーク/谷を追跡（0 -> 80 -> 120 -> 80 のような多段赤遷移を捕捉）
        r_min_v = np.where(r_trans, red_v, c_rmin)
        r_max_v = np.where(r_trans, red_v, c_rmax)
        r_anchor_sr = np.where(r_trans, sr, r_anchor_sr)
        r_anchor_u = np.where(r_trans, u_p, r_anchor_u)
        r_anchor_v = np.where(r_trans, v_p, r_anchor_v)
        r_anchor_hc = np.where(r_trans, hc, r_anchor_hc)

        if int(np.count_nonzero(r_complete)) >= area_px:
            r_flash_frames.append(t)

    require(n_frames >= 1, "$.frames", "監査対象フレームが 1 枚以上必要です")

    max_gen_hz, g_win, g_viols = _count_flash_events_in_window(
        g_flash_frames, n_frames, fps, max_flashes_per_sec
    )
    max_red_hz, r_win, r_viols = _count_flash_events_in_window(
        r_flash_frames, n_frames, fps, max_flashes_per_sec
    )
    worst_win = r_win if max_red_hz > max_gen_hz else g_win
    raw_violations = [
        *[("general_luminance_flash", ws, we, fl) for ws, we, fl in g_viols],
        *[("saturated_red_flash", ws, we, fl) for ws, we, fl in r_viols],
    ]

    # 連続・重複する同一種別の違反区間をマージして見やすく集約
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
            "standard": "itu_r_bt_1702",
            "maxFlashesPerSecond": float(max_flashes_per_sec),
            "minLumaDelta": float(min_luma_delta),
            "darkLumaThreshold": float(dark_luma_threshold),
            "minRedDelta": float(min_red_delta),
            "minRedUcsDelta": float(min_red_ucs_delta),
            "areaFraction": float(area_fraction),
        },
        "maxGeneralFlashesPerSec": round(float(max_gen_hz), 4),
        "maxRedFlashesPerSec": round(float(max_red_hz), 4),
        "maxDeltaLuma": round(float(max_delta_luma), 4),
        "worstWindowFrames": [int(worst_win[0]), int(worst_win[1])],
        "violations": violations,
    }
    return validate_stage_report(report)


def _round_even(val: float, lo: int, hi: int) -> int:
    even = int(round(val / 2.0)) * 2
    return max(lo, min(hi, even))


def _validate_explicit_audit_dim(val, flag_name: str, hi: int) -> None:
    require(
        type(val) is int and 16 <= val <= hi and (val % 2 == 0),
        "$.auditResolution",
        f"{flag_name} は 16〜{hi} の偶数で指定してください（指定値: {val!r}）",
    )


def _resolve_audit_resolution(src_res, audit_width, audit_height):
    """元シーンのアスペクト比を維持しつつレンダラー受理可能な偶数（既定長辺 160px 以内）へ決定する。"""
    if audit_width is not None:
        _validate_explicit_audit_dim(audit_width, "--audit-width", 1920)
    if audit_height is not None:
        _validate_explicit_audit_dim(audit_height, "--audit-height", 1080)

    src_w = max(16, int(src_res[0])) if isinstance(src_res, list) and len(src_res) == 2 else 160
    src_h = max(16, int(src_res[1])) if isinstance(src_res, list) and len(src_res) == 2 else 90
    if audit_width is None and audit_height is None:
        scale = min(1.0, 160.0 / float(max(src_w, src_h)))
        aw = _round_even(src_w * scale, 16, 1920)
        ah = _round_even(src_h * scale, 16, 1080)
    elif audit_width is not None and audit_height is None:
        aw = audit_width
        ah = _round_even(aw * (src_h / float(src_w)), 16, 1080)
    elif audit_width is None and audit_height is not None:
        ah = audit_height
        aw = _round_even(ah * (src_w / float(src_h)), 16, 1920)
    else:
        aw, ah = audit_width, audit_height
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
    """scene.json を実描画（ポストブルーム適用後）して ITU-R BT.1702 基準の PSE フラッシュ監査を実行する。

    既定では元シーンの本番解像度・サンプル数をそのまま描画し、微細な発光パターンの見落としを防ぐ。
    高速プレビュー用に明示的に audit_width / audit_height を指定した場合のみアスペクト比維持の偶数解像度へ縮小する。
    """
    from scene import Scene

    sp = Path(scene_path).resolve()
    require(sp.is_file(), "$.input", f"シーンファイルが見つかりません: {sp}")
    resolved_bakes = sp.parent / ".cpu-render" / "bakes" if bakes is None else bakes
    if full_res or (audit_width is None and audit_height is None):
        sc = Scene(sp, bakes=resolved_bakes)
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
    with tempfile.TemporaryDirectory(prefix=".pse-audit-") as td:
        tmp_dir = Path(td).resolve()
        tmp_scene = tmp_dir / "audit.scene.json"
        rebase_scene(doc, sp.parent, tmp_dir)
        tmp_scene.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        sc = Scene(tmp_scene, bakes=resolved_bakes)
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
    """16bit グレースケール・RGBA/LA・tRNS 透過色付き RGB/L/P PNG を含め、黒背景合成した 8bit sRGB (H, W, 3) へ変換する。"""
    with Image.open(path) as im:
        has_trns = "transparency" in im.info and im.info["transparency"] is not None
        if im.mode in ("I;16", "I;16B", "I;16L", "I;16N"):
            arr16 = np.asarray(im, dtype=np.uint16)
            if has_trns and isinstance(im.info["transparency"], int):
                arr16 = np.where(arr16 == im.info["transparency"], np.uint16(0), arr16)
            g8 = (arr16 >> 8).astype(np.uint8)
            return np.stack([g8, g8, g8], axis=-1)
        if im.mode in ("RGBA", "LA", "PA") or has_trns:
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
        help="実描画フレーム（ポストブルーム後）の ITU-R BT.1702 全画面面積基準 PSE フラッシュ監査（違反時終了コード 3）",
    )
    src_group = p_pse.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--scene", type=Path, help="監査対象の単一シーン JSON")
    src_group.add_argument("--frames-dir", type=Path, help="監査対象の連番 PNG ディレクトリ")
    p_pse.add_argument("--fps", type=float, help="--frames-dir 監査時のフレームレート（--frames-dir 指定時必須）")
    p_pse.add_argument("--audit-width", type=int, help="高速プロキシ監査描画幅（偶数、省略時は元シーン解像度）")
    p_pse.add_argument("--audit-height", type=int, help="高速プロキシ監査描画高（偶数、省略時は元シーン解像度）")
    p_pse.add_argument("--full-res", action="store_true", help="元シーンの本番解像度・サンプル数のまま監査（既定動作を明示）")
    p_pse.add_argument("--max-flashes", type=float, default=3.0, help="1秒あたり許容フラッシュ回数上限（既定 3.0）")
    p_pse.add_argument("--bakes", type=Path, help="ベイクディレクトリ")
    p_pse.add_argument("--out", type=Path, help="PSE 監査レポート JSON の保存先（任意）")
    return parser


def validate_pse_audit_args(args) -> Path | None:
    """pse-audit の CLI 引数をネイティブビルドや描画の前に検証し、出力先パスを返す。"""
    out_path = Path(args.out).resolve() if args.out is not None else None
    if out_path is not None:
        require(
            not out_path.exists(),
            "$.out",
            f"既存ファイル保護のため新しい出力先を指定してください: {out_path}",
        )
    max_fl = _to_finite_float(args.max_flashes, "$.maxFlashesPerSecond")
    require(max_fl > 0.0, "$.maxFlashesPerSecond", "--max-flashes は正値が必要です")
    if args.frames_dir is not None:
        require(args.fps is not None, "$.fps", "--frames-dir 指定時は --fps が必須です")
        fps_v = _to_finite_float(args.fps, "$.fps")
        require(0.25 <= fps_v <= 240.0, "$.fps", "--fps は [0.25, 240] の範囲で指定してください")
        require(
            args.audit_width is None and args.audit_height is None and not args.full_res,
            "$.auditResolution",
            "--audit-width/--audit-height/--full-res は --scene 指定時のみ使用できます",
        )
    else:
        require(args.fps is None, "$.fps", "--scene 指定時はシーンの fps を使うため --fps は指定できません")
        if args.full_res:
            require(
                args.audit_width is None and args.audit_height is None,
                "$.auditResolution",
                "--full-res と --audit-width/--audit-height は併用できません",
            )
        if args.audit_width is not None:
            _validate_explicit_audit_dim(args.audit_width, "--audit-width", 1920)
        if args.audit_height is not None:
            _validate_explicit_audit_dim(args.audit_height, "--audit-height", 1080)
    return out_path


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
            base_dir=base_path.parent,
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
        out_path = validate_pse_audit_args(args)
        if args.frames_dir is not None:
            report = audit_frames_dir_pse(
                args.frames_dir, fps=args.fps, max_flashes_per_sec=args.max_flashes
            )
        else:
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
