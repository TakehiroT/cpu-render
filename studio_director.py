"""Studio 用 Auto-Director v2 ドラフト生成・ロックショット保持マージ・非同期サブプロセス実行。"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import os
import re
import signal
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from auto_director import (
    _infer_base_camera_frame,
    compile_scene_with_shot_list,
    plan_shot_list,
    repair_shot_list,
)
from scene_io import SceneError, read_json, require, scene_validator
from song_structure import (
    MAX_FRAMES,
    MIN_FPS,
    TRACK_NAMES,
    _extract_phrase_boundaries,
    _quantize_beats,
    _require_strict_int,
    _segment_sections,
    _to_finite_float,
    analyze_song_file,
    validate_song_structure,
)
from timeline import rational

_EXTERNAL_SCHEMA_REF_KEYS = ("lyrics", "captions", "stageEffects")


def _escape_json_pointer_token(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _unescape_json_pointer_token(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def _parse_camera_target(target: str) -> tuple[str, str] | None:
    if not isinstance(target, str) or not target.startswith("/cameras/"):
        return None
    tail = target[len("/cameras/") :]
    if not tail:
        return None
    slash = tail.find("/")
    if slash == -1:
        return _unescape_json_pointer_token(tail), ""
    return _unescape_json_pointer_token(tail[:slash]), tail[slash:]


def _parse_shot_target(target: str) -> tuple[int, str] | None:
    if not isinstance(target, str) or not target.startswith("/shots/"):
        return None
    tail = target[len("/shots/") :]
    if not tail:
        return None
    slash = tail.find("/")
    idx_tok = tail if slash == -1 else tail[:slash]
    rest = "" if slash == -1 else tail[slash:]
    if re.fullmatch(r"0|[1-9]\d*", idx_tok) is None:
        return None
    return int(idx_tok), rest


def _allocate_unique_camera_name(preferred: str, existing: set[str]) -> str:
    if preferred not in existing:
        return preferred
    candidate = f"draft_{preferred}"
    if candidate not in existing:
        return candidate
    suffix = 1
    while True:
        candidate = f"draft_{suffix}_{preferred}"
        if candidate not in existing:
            return candidate
        suffix += 1


MIN_SHOT_SEC_MIN = 0.25
MIN_SHOT_SEC_MAX = 10.0


def _normalize_locked_indices(
    locked_shot_indices: Iterable[int] | None, shot_count: int
) -> list[int]:
    if locked_shot_indices is None:
        return []
    valid = set()
    for item in locked_shot_indices:
        require(
            type(item) is int,
            "$.lockedShotIndices",
            f"ロック対象のショット添字は整数が必要です: {item!r}",
        )
        require(
            0 <= item < shot_count,
            "$.lockedShotIndices",
            f"ロック対象のショット添字が範囲外です (0..{max(0, shot_count - 1)}): {item}",
        )
        valid.add(item)
    return sorted(valid)


def _parse_locked_arg(text: str | None) -> list[int]:
    if text is None or not str(text).strip():
        return []
    indices = []
    for raw_part in str(text).split(","):
        part = raw_part.strip()
        require(
            re.fullmatch(r"0|[1-9]\d*", part) is not None,
            "$.locked",
            f"--locked には0以上の整数をカンマ区切りで指定してください: {raw_part!r}",
        )
        indices.append(int(part))
    return sorted(set(indices))


def _shot_intervals(shots: list[dict], frames: int) -> list[tuple[int, int, int, dict]]:
    intervals = []
    for idx, shot in enumerate(shots):
        require(
            isinstance(shot, dict),
            f"$.shots[{idx}]",
            "ショット定義はオブジェクトが必要です",
        )
        s_raw = shot.get("start")
        require(
            type(s_raw) is int,
            f"$.shots[{idx}].start",
            "ショット開始フレームは厳密な整数が必要です",
        )
        if idx + 1 < len(shots):
            nxt_raw = shots[idx + 1].get("start")
            require(
                type(nxt_raw) is int,
                f"$.shots[{idx + 1}].start",
                "ショット開始フレームは厳密な整数が必要です",
            )
            end = nxt_raw
        else:
            end = frames
        start_clamped = max(0, min(frames, s_raw))
        end_clamped = max(start_clamped, min(frames, end))
        intervals.append((start_clamped, end_clamped, idx, shot))
    return intervals


def merge_with_locked_shots(
    base_doc: dict,
    drafted_doc: dict,
    locked_shot_indices: list[int] | set[int] = (),
) -> dict:
    """ロックされたショット区間とカメラ定義をそのまま保持し、未ロック区間のみドラフトを差し込む。"""
    require(isinstance(base_doc, dict), "$.baseDoc", "ベースシーンはオブジェクトが必要です")
    require(isinstance(drafted_doc, dict), "$.draftedDoc", "ドラフトシーンはオブジェクトが必要です")

    out = copy.deepcopy(base_doc)
    frames = _require_strict_int(out.get("frames"), "$.frames")
    require(frames >= 1, "$.frames", "frames は 1 以上が必要です")

    base_shots = out.get("shots") if isinstance(out.get("shots"), list) else []
    draft_shots = (
        drafted_doc.get("shots") if isinstance(drafted_doc.get("shots"), list) else []
    )
    base_cameras = out.get("cameras") if isinstance(out.get("cameras"), dict) else {}
    draft_cameras = (
        drafted_doc.get("cameras")
        if isinstance(drafted_doc.get("cameras"), dict)
        else {}
    )

    valid_locked = set(_normalize_locked_indices(locked_shot_indices, len(base_shots)))
    base_intervals = _shot_intervals(base_shots, frames)
    draft_intervals = _shot_intervals(draft_shots, frames)

    # ロック済みショット区間とその参照カメラを特定
    locked_segments = []
    locked_cam_names = set()
    for start, end, idx, shot in base_intervals:
        if idx in valid_locked and start < end:
            cam_name = shot.get("camera")
            require(
                isinstance(cam_name, str) and cam_name in base_cameras,
                f"$.shots[{idx}].camera",
                f"ロック対象ショットのカメラ定義が見つかりません: {cam_name!r}",
            )
            locked_segments.append((start, end, idx, shot))
            locked_cam_names.add(cam_name)
    locked_segments.sort(key=lambda item: (item[0], item[2]))

    # ベースカメラはロック対象（ad_shot_* 含む）と非 ad_shot_* を保持し、未ロックの旧 ad_shot_* のみ置換対象とする
    replaced_ad_cameras = {
        cname
        for cname in base_cameras
        if cname.startswith("ad_shot_") and cname not in locked_cam_names
    }
    out_cameras = {
        cname: copy.deepcopy(cspec)
        for cname, cspec in base_cameras.items()
        if cname not in replaced_ad_cameras
    }
    used_camera_names = set(out_cameras.keys())
    draft_cam_map: dict[str, str] = {}

    def _copy_draft_camera(d_cam_name: str) -> str:
        require(
            isinstance(d_cam_name, str) and d_cam_name in draft_cameras,
            "$.draftedDoc.cameras",
            f"ドラフトショットが参照するカメラ定義が見つかりません: {d_cam_name!r}",
        )
        if d_cam_name in draft_cam_map:
            return draft_cam_map[d_cam_name]
        assigned = _allocate_unique_camera_name(d_cam_name, used_camera_names)
        used_camera_names.add(assigned)
        out_cameras[assigned] = copy.deepcopy(draft_cameras[d_cam_name])
        draft_cam_map[d_cam_name] = assigned
        return assigned

    def _splice_gap(gap_start: int, gap_end: int) -> list[dict]:
        spliced = []
        cursor = gap_start
        for ds, de, _didx, d_shot in draft_intervals:
            if de <= gap_start:
                continue
            if ds >= gap_end:
                break
            cs = max(ds, cursor)
            ce = min(de, gap_end)
            if cs >= ce:
                continue
            shot_copy = copy.deepcopy(d_shot)
            shot_copy["start"] = int(cs)
            shot_copy["camera"] = _copy_draft_camera(d_shot.get("camera"))
            spliced.append(shot_copy)
            cursor = ce

        if spliced:
            if spliced[0]["start"] != gap_start:
                spliced[0]["start"] = int(gap_start)
            return spliced

        # ドラフト側がこのギャップを覆っていない場合の防御的フォールバック
        if draft_shots:
            fallback = copy.deepcopy(draft_shots[0])
            fallback["start"] = int(gap_start)
            fallback["camera"] = _copy_draft_camera(fallback.get("camera"))
            return [fallback]

        for bs, be, _bidx, b_shot in base_intervals:
            cs = max(bs, gap_start)
            ce = min(be, gap_end)
            if cs < ce:
                b_cam = b_shot.get("camera")
                if isinstance(b_cam, str) and b_cam in base_cameras:
                    if b_cam not in out_cameras:
                        out_cameras[b_cam] = copy.deepcopy(base_cameras[b_cam])
                        used_camera_names.add(b_cam)
                        replaced_ad_cameras.discard(b_cam)
                    shot_copy = copy.deepcopy(b_shot)
                    shot_copy["start"] = int(cs)
                    spliced.append(shot_copy)
        return spliced

    merged_shots: list[dict] = []
    locked_index_map: dict[int, int] = {}
    cursor = 0
    for ls, le, orig_idx, b_shot in locked_segments:
        if cursor < ls:
            merged_shots.extend(_splice_gap(cursor, ls))
        locked_copy = copy.deepcopy(b_shot)
        locked_copy["start"] = int(ls)
        locked_index_map[orig_idx] = len(merged_shots)
        merged_shots.append(locked_copy)
        cursor = le
    if cursor < frames:
        merged_shots.extend(_splice_gap(cursor, frames))

    # 最終不変条件チェック: 0開始・狭義昇順・全カメラ存在
    require(len(merged_shots) >= 1, "$.shots", "マージ後の shots が空です")
    require(
        merged_shots[0]["start"] == 0,
        "$.shots[0].start",
        "マージ後の先頭ショットはフレーム 0 開始が必要です",
    )
    prev_start = -1
    for idx, sh in enumerate(merged_shots):
        st = _require_strict_int(sh.get("start"), f"$.shots[{idx}].start")
        require(
            0 <= st < frames and st > prev_start,
            f"$.shots[{idx}].start",
            f"マージ後のショット開始フレームが狭義昇順ではありません: {st} (prev={prev_start})",
        )
        cam_name = sh.get("camera")
        require(
            isinstance(cam_name, str) and cam_name in out_cameras,
            f"$.shots[{idx}].camera",
            f"マージ後のショットが未定義カメラを参照しています: {cam_name!r}",
        )
        prev_start = st

    out["cameras"] = out_cameras
    out["shots"] = merged_shots

    # timeline.tracks のマージ: 非置換カメラ・ロック済みカメラ・他ターゲットは保持し、未ロック ad_shot_* のみ置換
    base_timeline = out.get("timeline")
    draft_timeline = drafted_doc.get("timeline")
    merged_tracks = []
    seen_targets = set()

    if isinstance(base_timeline, dict) and isinstance(base_timeline.get("tracks"), list):
        for tr in base_timeline["tracks"]:
            if not isinstance(tr, dict):
                merged_tracks.append(tr)
                continue
            target = tr.get("target")
            if not isinstance(target, str):
                merged_tracks.append(tr)
                continue
            cam_parsed = _parse_camera_target(target)
            if cam_parsed is not None:
                cam_name, _rest = cam_parsed
                if cam_name in replaced_ad_cameras or cam_name not in out_cameras:
                    continue
                merged_tracks.append(tr)
                seen_targets.add(target)
                continue
            shot_parsed = _parse_shot_target(target)
            if shot_parsed is not None:
                old_idx, rest = shot_parsed
                if old_idx in locked_index_map:
                    remapped = copy.deepcopy(tr)
                    remapped["target"] = f"/shots/{locked_index_map[old_idx]}{rest}"
                    merged_tracks.append(remapped)
                    seen_targets.add(remapped["target"])
                continue
            merged_tracks.append(tr)
            seen_targets.add(target)

    if isinstance(draft_timeline, dict) and isinstance(
        draft_timeline.get("tracks"), list
    ):
        for tr in draft_timeline["tracks"]:
            if not isinstance(tr, dict):
                continue
            target = tr.get("target")
            if not isinstance(target, str):
                continue
            cam_parsed = _parse_camera_target(target)
            if cam_parsed is None:
                continue
            d_cam_name, rest = cam_parsed
            if d_cam_name not in draft_cam_map:
                continue
            assigned_name = draft_cam_map[d_cam_name]
            new_target = f"/cameras/{_escape_json_pointer_token(assigned_name)}{rest}"
            if new_target in seen_targets:
                continue
            copied_tr = copy.deepcopy(tr)
            copied_tr["target"] = new_target
            merged_tracks.append(copied_tr)
            seen_targets.add(new_target)

    if isinstance(base_timeline, dict):
        out["timeline"]["tracks"] = merged_tracks
    elif merged_tracks:
        out["timeline"] = {"tracks": merged_tracks}

    return out


def _extract_tempo_settings(
    base_doc: dict, fps: float, frames: int
) -> tuple[float | None, float | None, int]:
    timeline = base_doc.get("timeline")
    tempo = (
        timeline.get("tempo")
        if isinstance(timeline, dict) and isinstance(timeline.get("tempo"), dict)
        else {}
    )
    bpm_override = None
    if "bpm" in tempo and tempo["bpm"] is not None:
        try:
            bpm_val = float(rational(tempo["bpm"]))
        except (ValueError, TypeError):
            bpm_val = None
        if bpm_val is not None and 30.0 <= bpm_val <= 300.0:
            bpm_override = bpm_val

    offset_override = None
    if "offsetSeconds" in tempo and tempo["offsetSeconds"] is not None:
        try:
            audio_off = 0
            if isinstance(base_doc.get("audio"), dict):
                audio_off = base_doc["audio"].get("offsetSeconds", 0) or 0
            eff_off = float(rational(tempo["offsetSeconds"]) - rational(audio_off))
        except (ValueError, TypeError):
            eff_off = None
        if eff_off is not None and eff_off >= 0.0:
            first_f = int(round(rational(eff_off) * rational(fps)))
            if 0 <= first_f < frames:
                offset_override = eff_off

    beats_per_bar = 4
    bpb_raw = tempo.get("beatsPerBar")
    if type(bpb_raw) is int and 2 <= bpb_raw <= 12:
        beats_per_bar = bpb_raw

    return bpm_override, offset_override, beats_per_bar


def build_synthetic_song_ir(
    frames: int,
    fps: float,
    *,
    tempo: dict | None = None,
    source_name: str = "synthetic_scene.json",
    source_sha256: str | None = None,
    lyrics_path: Path | None = None,
) -> dict:
    """音声が無いシーン向けに最小かつスキーマ準拠の Song Structure IR を生成する。"""
    frames = _require_strict_int(frames, "$.frames")
    require(
        1 <= frames <= MAX_FRAMES,
        "$.frames",
        f"frames は 1〜{MAX_FRAMES} の範囲が必要です",
    )
    fps_val = _to_finite_float(fps, "$.fps")
    require(
        MIN_FPS <= fps_val <= 240.0,
        "$.fps",
        f"fps は [{MIN_FPS}, 240] の範囲が必要です",
    )

    tempo_dict = tempo if isinstance(tempo, dict) else {}
    bpm_override = None
    if "bpm" in tempo_dict and tempo_dict["bpm"] is not None:
        try:
            cand_bpm = float(rational(tempo_dict["bpm"]))
        except (ValueError, TypeError):
            cand_bpm = None
        if cand_bpm is not None and 30.0 <= cand_bpm <= 300.0:
            bpm_override = cand_bpm
    bpm = bpm_override if bpm_override is not None else 120.0
    bpm_source = "override" if bpm_override is not None else "fallback"

    first_beat_sec = 0.0
    offset_explicit = False
    downbeat_source = "fallback"
    if "offsetSeconds" in tempo_dict and tempo_dict["offsetSeconds"] is not None:
        try:
            cand_off = float(rational(tempo_dict["offsetSeconds"]))
        except (ValueError, TypeError):
            cand_off = None
        if cand_off is not None and cand_off >= 0.0:
            first_f = int(round(rational(cand_off) * rational(fps_val)))
            if 0 <= first_f < frames:
                first_beat_sec = cand_off
                offset_explicit = True
                downbeat_source = "override"

    bpb_raw = tempo_dict.get("beatsPerBar")
    beats_per_bar = bpb_raw if (type(bpb_raw) is int and 2 <= bpb_raw <= 12) else 4

    neutral = np.full(frames, 0.5, dtype=np.float64)
    bands_frame = {name: neutral for name in TRACK_NAMES}
    beats, resolved_first_beat = _quantize_beats(
        bpm,
        first_beat_sec,
        fps_val,
        frames,
        neutral,
        offset_explicit=offset_explicit,
        beats_per_bar=beats_per_bar,
    )
    if resolved_first_beat != first_beat_sec:
        downbeat_source = "fallback"

    sections, _es, _ee, _bs, _bi = _segment_sections(beats, bands_frame, frames)

    phrase_bounds: list[int] = []
    lyrics_sha: str | None = None
    if lyrics_path is not None:
        lp = Path(lyrics_path).resolve()
        if lp.is_file():
            phrase_bounds, lyrics_sha = _extract_phrase_boundaries(
                lp, fps_val, frames, bpm, resolved_first_beat, beats_per_bar=beats_per_bar
            )

    clean_name = source_name if isinstance(source_name, str) and source_name else "synthetic_scene.json"
    sha_hex = (
        source_sha256
        if isinstance(source_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", source_sha256)
        else hashlib.sha256(
            f"synthetic:{clean_name}:{frames}:{fps_val}:{bpm}:{resolved_first_beat}".encode("utf-8")
        ).hexdigest()
    )

    doc = {
        "schemaVersion": 1,
        "kind": "song_structure_ir",
        "sourceName": clean_name,
        "sourceSha256": sha_hex,
        "lyricsSha256": lyrics_sha,
        "fps": fps_val,
        "frames": frames,
        "durationSeconds": float(frames / fps_val),
        "bpm": float(bpm),
        "bpmSource": bpm_source,
        "downbeatSource": downbeat_source,
        "timeSignature": [beats_per_bar, 4],
        "firstBeatSeconds": float(resolved_first_beat),
        "beats": beats,
        "sections": sections,
        "drops": [],
        "phraseBoundaries": phrase_bounds,
        "energySummary": {
            "mean": 0.5,
            "p25": 0.5,
            "p75": 0.5,
            "max": 0.5,
        },
        "tracks": {name: [{"f": 0, "v": 0.5}] for name in TRACK_NAMES},
    }
    return validate_song_structure(doc)


def _select_subject_node(base_doc: dict) -> str | None:
    existing_shots = base_doc.get("shots")
    if isinstance(existing_shots, list) and existing_shots:
        first_subjects = existing_shots[0].get("subjects")
        if isinstance(first_subjects, list) and first_subjects:
            cand = first_subjects[0]
            if isinstance(cand, str) and cand in (base_doc.get("nodes") or {}):
                return cand
    nodes = base_doc.get("nodes")
    if isinstance(nodes, dict) and nodes:
        model_nodes = [
            name
            for name, spec in nodes.items()
            if isinstance(spec, dict) and "model" in spec
        ]
        if model_nodes:
            return model_nodes[0]
        return next(iter(nodes.keys()))
    return None


def build_director_draft(
    scene_path: Path,
    scene_bytes: bytes,
    *,
    locked_shot_indices: Iterable[int] = (),
    seed: int = 0,
    min_shot_sec: float = 1.2,
) -> dict:
    """ベースシーンとロック指定から Auto-Director ドラフトを生成・マージして返す。"""
    resolved_scene = Path(scene_path).resolve()
    require(isinstance(scene_bytes, (bytes, bytearray)), "$.sceneBytes", "scene_bytes が必要です")
    raw_bytes = bytes(scene_bytes)
    base_doc = read_json(resolved_scene, raw_bytes)
    require(
        isinstance(base_doc, dict) and "nodes" in base_doc and "sequence" not in base_doc,
        "$",
        "Auto-Director は単一シーン JSON に対して実行してください",
    )

    frames = _require_strict_int(base_doc.get("frames"), "$.frames")
    fps = _to_finite_float(base_doc.get("fps"), "$.fps")
    seed_int = _require_strict_int(seed, "$.seed")
    min_sec = _to_finite_float(min_shot_sec, "$.minShotSec")
    require(
        MIN_SHOT_SEC_MIN <= min_sec <= MIN_SHOT_SEC_MAX,
        "$.minShotSec",
        f"min_shot_sec は {MIN_SHOT_SEC_MIN}〜{MIN_SHOT_SEC_MAX} 秒の範囲で指定してください",
    )

    base_shots = base_doc.get("shots") if isinstance(base_doc.get("shots"), list) else []
    valid_locked = _normalize_locked_indices(locked_shot_indices, len(base_shots))

    bpm_override, offset_override, beats_per_bar = _extract_tempo_settings(base_doc, fps, frames)

    # 音声・歌詞ファイル解決（scene_path.parent 基準）
    audio_path = None
    audio_offset_sec = 0.0
    audio_cfg = base_doc.get("audio")
    if isinstance(audio_cfg, dict) and isinstance(audio_cfg.get("file"), str) and audio_cfg["file"]:
        cand_audio = (resolved_scene.parent / audio_cfg["file"]).resolve()
        if cand_audio.is_file():
            audio_path = cand_audio
        if audio_cfg.get("offsetSeconds") is not None:
            try:
                ao = float(rational(audio_cfg["offsetSeconds"]))
                if ao > 0.0:
                    audio_offset_sec = ao
            except (ValueError, TypeError):
                pass

    lyrics_path = None
    lyrics_cfg = base_doc.get("lyrics")
    if isinstance(lyrics_cfg, dict) and isinstance(lyrics_cfg.get("file"), str) and lyrics_cfg["file"]:
        cand_lyrics = (resolved_scene.parent / lyrics_cfg["file"]).resolve()
        if cand_lyrics.is_file():
            lyrics_path = cand_lyrics

    used_audio = audio_path is not None
    if audio_path is not None:
        song_ir = analyze_song_file(
            audio_path,
            fps=fps,
            frames=frames,
            bpm_override=bpm_override,
            offset_override=offset_override,
            beats_per_bar=beats_per_bar,
            audio_offset_sec=audio_offset_sec,
            lyrics_path=lyrics_path,
        )
    else:
        timeline = base_doc.get("timeline")
        tempo_cfg = timeline.get("tempo") if isinstance(timeline, dict) else None
        song_ir = build_synthetic_song_ir(
            frames,
            fps,
            tempo=tempo_cfg,
            source_name=resolved_scene.name or "synthetic_scene.json",
            source_sha256=hashlib.sha256(raw_bytes).hexdigest(),
            lyrics_path=lyrics_path,
        )

    song_ir_bytes = json.dumps(
        song_ir, ensure_ascii=False, sort_keys=True, allow_nan=False
    ).encode("utf-8")
    song_ir_sha256 = hashlib.sha256(song_ir_bytes).hexdigest()

    subject = _select_subject_node(base_doc)
    _, _, base_dist, _, _, _, _, _ = _infer_base_camera_frame(base_doc, subject)

    shot_list = plan_shot_list(
        song_ir,
        song_ir_sha256=song_ir_sha256,
        subject_node=subject,
        base_distance=base_dist,
        seed=seed_int,
        min_shot_seconds=min_sec,
    )
    shot_list = repair_shot_list(shot_list)

    # compile_scene_with_shot_list 内のローカル検証器が外部 $ref スキーマを持たないため、
    # 一時入力から外部 $ref キーを退避してコンパイルし、完全な base_doc へマージ後に正規検証する。
    compile_input = {
        k: v for k, v in base_doc.items() if k not in _EXTERNAL_SCHEMA_REF_KEYS
    }
    drafted_doc = compile_scene_with_shot_list(compile_input, shot_list)
    merged_doc = merge_with_locked_shots(
        base_doc, drafted_doc, locked_shot_indices=valid_locked
    )

    err = next(scene_validator().iter_errors(merged_doc), None)
    if err is not None:
        path = ".".join(map(str, err.path)) or "$"
        raise SceneError(
            f"$.{path}" if path != "$" else "$",
            f"マージ後の scene.json が scene.schema.json に違反しています ({path}): {err.message}",
        )

    merged_shots = merged_doc["shots"]
    merged_durs = [
        (
            (int(merged_shots[i + 1]["start"]) if i + 1 < len(merged_shots) else frames)
            - int(merged_shots[i]["start"])
        )
        / fps
        for i in range(len(merged_shots))
    ]
    summary = {
        **shot_list["summary"],
        "shotCount": len(merged_shots),
        "draftedShotCount": len(shot_list["shots"]),
        "lockedCount": len(valid_locked),
        "meanShotSeconds": round(float(np.mean(merged_durs)), 4),
        "minShotSeconds": round(float(np.min(merged_durs)), 4),
        "maxShotSeconds": round(float(np.max(merged_durs)), 4),
        "bpm": float(song_ir["bpm"]),
        "bpmSource": song_ir["bpmSource"],
        "usedAudio": bool(used_audio),
        "usedLyrics": bool(lyrics_path is not None),
        "seed": seed_int,
        "minShotSecondsConfig": min_sec,
    }
    locked_starts = {
        int(base_shots[i].get("start", 0)): base_shots[i].get("camera")
        for i in valid_locked
    }
    locked_indices_after = [
        idx
        for idx, sh in enumerate(merged_shots)
        if int(sh.get("start", -1)) in locked_starts
        and sh.get("camera") == locked_starts[int(sh.get("start", -1))]
    ]
    return {
        "ok": True,
        "doc": merged_doc,
        "shotCount": len(merged_shots),
        "lockedCount": len(valid_locked),
        "lockedIndicesAfter": locked_indices_after,
        "summary": summary,
    }


def _write_json_atomic_replace(out_path: Path, payload_obj: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(payload_obj, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.", suffix=".tmp", dir=out_path.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(payload)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)


async def run_director_draft_job(
    scene_path: Path,
    scene_bytes: bytes,
    *,
    locked_shot_indices: Iterable[int] = (),
    seed: int = 0,
    min_shot_sec: float = 1.2,
    timeout: float = 120.0,
) -> dict:
    """Studio の単一ワーカースレッドを塞がず非同期サブプロセスで Auto-Director ドラフトを生成する。"""
    resolved_scene = Path(scene_path).resolve()
    require(isinstance(scene_bytes, (bytes, bytearray)), "$.sceneBytes", "scene_bytes が必要です")
    seed_int = _require_strict_int(seed, "$.seed")
    min_sec = _to_finite_float(min_shot_sec, "$.minShotSec")
    require(
        MIN_SHOT_SEC_MIN <= min_sec <= MIN_SHOT_SEC_MAX,
        "$.minShotSec",
        f"min_shot_sec は {MIN_SHOT_SEC_MIN}〜{MIN_SHOT_SEC_MAX} 秒の範囲で指定してください",
    )
    timeout_sec = _to_finite_float(timeout, "$.timeout")
    require(timeout_sec > 0.0, "$.timeout", "timeout は正の値が必要です")

    locked_list = []
    if locked_shot_indices is not None:
        for item in locked_shot_indices:
            require(
                type(item) is int and item >= 0,
                "$.lockedShotIndices",
                f"ロック対象ショット添字は0以上の整数が必要です: {item!r}",
            )
            locked_list.append(item)
    locked_list = sorted(set(locked_list))

    with tempfile.TemporaryDirectory(prefix="cpu-render-director-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        snap_path = tmp_root / "snapshot.json"
        out_path = tmp_root / "draft_result.json"
        snap_path.write_bytes(bytes(scene_bytes))

        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--scene",
            str(resolved_scene),
            "--snapshot",
            str(snap_path),
            "--out",
            str(out_path),
            "--seed",
            str(seed_int),
            "--min-shot-sec",
            str(min_sec),
        ]
        if locked_list:
            cmd.extend(["--locked", ",".join(str(i) for i in locked_list)])

        sub_env = dict(os.environ)
        sub_env["TMPDIR"] = str(tmp_root)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=sub_env,
            start_new_session=True,
        )

        def _kill_group():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass

        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_sec
            )
        except (asyncio.TimeoutError, TimeoutError) as exc:
            _kill_group()
            await proc.wait()
            raise TimeoutError(
                f"Auto-Director ドラフト生成がタイムアウトしました ({timeout_sec}s)"
            ) from exc
        except asyncio.CancelledError:
            _kill_group()
            await proc.wait()
            raise

        if proc.returncode != 0:
            err_text = stderr_b.decode("utf-8", errors="replace").strip()
            err_path = "$"
            err_msg = err_text or stdout_b.decode("utf-8", errors="replace").strip()
            try:
                parsed_err = json.loads(err_text)
                if isinstance(parsed_err, dict) and isinstance(
                    parsed_err.get("error"), str
                ):
                    err_msg = parsed_err["error"]
                    if isinstance(parsed_err.get("path"), str):
                        err_path = parsed_err["path"]
            except json.JSONDecodeError:
                pass
            raise SceneError(
                err_path,
                err_msg or f"Auto-Director サブプロセスが失敗しました (rc={proc.returncode})",
            )

        require(
            out_path.is_file(),
            "$.out",
            "Auto-Director サブプロセスの出力ファイルが生成されませんでした",
        )
        result = json.loads(out_path.read_text(encoding="utf-8"))
        require(
            isinstance(result, dict)
            and result.get("ok") is True
            and isinstance(result.get("doc"), dict),
            "$.out",
            "Auto-Director サブプロセスの出力形式が不正です",
        )
        return result


def configure_parser(
    parser: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=Path, required=True, help="元シーン JSON パス")
    p.add_argument(
        "--snapshot",
        type=Path,
        default=None,
        help="編集中スナップショット JSON パス（省略時は --scene を使用）",
    )
    p.add_argument("--out", type=Path, required=True, help="出力結果 JSON パス")
    p.add_argument(
        "--locked",
        type=str,
        default="",
        help="ロックするショット添字のカンマ区切り (例: 0,2)",
    )
    p.add_argument("--seed", type=int, default=0, help="決定論シード (既定 0)")
    p.add_argument(
        "--min-shot-sec",
        type=float,
        default=1.2,
        help="最短ショット尺[秒] (既定 1.2)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = configure_parser()
    args = parser.parse_args(argv)
    try:
        scene_path = args.scene.resolve()
        snapshot_path = (
            args.snapshot.resolve() if args.snapshot is not None else scene_path
        )
        require(
            snapshot_path.is_file(),
            "$.snapshot",
            f"スナップショットファイルが見つかりません: {snapshot_path}",
        )
        scene_bytes = snapshot_path.read_bytes()
        locked = _parse_locked_arg(args.locked)
        result = build_director_draft(
            scene_path,
            scene_bytes,
            locked_shot_indices=locked,
            seed=args.seed,
            min_shot_sec=args.min_shot_sec,
        )
        out_path = args.out.resolve()
        _write_json_atomic_replace(out_path, result)
        print(
            json.dumps(
                {
                    "ok": True,
                    "out": str(out_path),
                    "shotCount": result["shotCount"],
                    "lockedCount": result["lockedCount"],
                    "summary": result["summary"],
                },
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return 0
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "path": getattr(exc, "path", "$"),
                    "error": str(exc),
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
