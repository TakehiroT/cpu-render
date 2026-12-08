"""Phase 8 Studio Zero-to-MV Wizard バックエンド。

音声 + VRM (+ 任意歌詞) から 1 コマンドで Studio をそのまま開ける完全な MV プロジェクト
(`stage.json` + `.cpu-render/takes.json`) を生成する `run_zero_to_mv` と、
既存 Studio プロジェクト上でロックショットを保護しつつ顔自動・特効・ルック・カメラ演出を
非破壊 A/B ワイプ提案パッチとして生成する `build_wizard_proposal` を提供する。
"""

from __future__ import annotations

import copy
import json
import math
import os
import tempfile
import wave
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from look_presets import builtin_look
from scene_io import SceneError, require, scene_validator
from song_structure import analyze_song_file
from studio_edit import difference as json_difference
from studio_face import build_auto_face_patch
from studio_palette import (
    apply_rfc6902_patch,
    build_fx_drop_patch,
    validate_scene_doc,
)
from studio_qa import (
    TakeTray,
    build_partial_merge_patch,
    compute_doc_hash,
    generate_take_candidates,
    partition_patch_by_track,
)

# ---------------------------------------------------------------------------
# Style Presets & Atomic Write Helpers
# ---------------------------------------------------------------------------

_STYLE_PROFILES: dict[str, dict[str, Any]] = {
    "idol": {
        "fxPreset": "chorus_laser_burst",
        "fxIntensity": 1.0,
        "defaultLook": "idol_sparkle",
        "background": [0.05, 0.04, 0.09],
        "floorColor": [0.12, 0.11, 0.18],
        "keyLight": {
            "direction": [0.32, 0.72, 0.62],
            "color": [1.0, 0.96, 0.98],
            "ambient": 0.44,
            "diffuse": 0.64,
        },
        "stageLights": [
            {
                "id": "wizard_rim_left",
                "type": "point",
                "position": [-2.4, 2.4, -1.6],
                "color": [1.0, 0.52, 0.84],
                "intensity": 1.4,
                "range": 10.0,
            },
            {
                "id": "wizard_rim_right",
                "type": "point",
                "position": [2.4, 2.4, -1.6],
                "color": [0.42, 0.90, 1.0],
                "intensity": 1.4,
                "range": 10.0,
            },
        ],
    },
    "cyber": {
        "fxPreset": "neon_pulse",
        "fxIntensity": 1.15,
        "defaultLook": "cyber_neon",
        "background": [0.02, 0.03, 0.07],
        "floorColor": [0.08, 0.10, 0.16],
        "keyLight": {
            "direction": [0.28, 0.70, 0.65],
            "color": [0.85, 0.92, 1.0],
            "ambient": 0.34,
            "diffuse": 0.58,
        },
        "stageLights": [
            {
                "id": "wizard_rim_left",
                "type": "point",
                "position": [-2.5, 2.2, -1.5],
                "color": [0.12, 0.88, 1.0],
                "intensity": 1.6,
                "range": 11.0,
            },
            {
                "id": "wizard_rim_right",
                "type": "point",
                "position": [2.5, 2.2, -1.5],
                "color": [1.0, 0.20, 0.78],
                "intensity": 1.6,
                "range": 11.0,
            },
        ],
    },
    "ballad": {
        "fxPreset": "soft_stage_fog",
        "fxIntensity": 0.95,
        "defaultLook": "cinematic_halation",
        "background": [0.06, 0.04, 0.05],
        "floorColor": [0.14, 0.11, 0.12],
        "keyLight": {
            "direction": [0.35, 0.68, 0.64],
            "color": [1.0, 0.88, 0.76],
            "ambient": 0.42,
            "diffuse": 0.56,
        },
        "stageLights": [
            {
                "id": "wizard_rim_left",
                "type": "point",
                "position": [-2.2, 2.6, -1.4],
                "color": [1.0, 0.64, 0.38],
                "intensity": 1.2,
                "range": 10.0,
            },
            {
                "id": "wizard_rim_right",
                "type": "point",
                "position": [2.2, 2.6, -1.4],
                "color": [0.88, 0.62, 0.96],
                "intensity": 1.1,
                "range": 10.0,
            },
        ],
    },
    "electro": {
        "fxPreset": "strobe_drop",
        "fxIntensity": 1.1,
        "defaultLook": "cyber_neon",
        "background": [0.02, 0.02, 0.05],
        "floorColor": [0.07, 0.08, 0.12],
        "keyLight": {
            "direction": [0.25, 0.74, 0.62],
            "color": [0.92, 0.90, 1.0],
            "ambient": 0.30,
            "diffuse": 0.56,
        },
        "stageLights": [
            {
                "id": "wizard_rim_left",
                "type": "point",
                "position": [-2.6, 2.3, -1.5],
                "color": [0.95, 0.20, 0.36],
                "intensity": 1.5,
                "range": 11.0,
            },
            {
                "id": "wizard_rim_right",
                "type": "point",
                "position": [2.6, 2.3, -1.5],
                "color": [0.24, 0.72, 1.0],
                "intensity": 1.5,
                "range": 11.0,
            },
        ],
    },
}


def _resolve_style(style: str) -> tuple[str, dict[str, Any]]:
    key = str(style or "idol").strip().lower()
    if key in _STYLE_PROFILES:
        return key, _STYLE_PROFILES[key]
    # 近いエイリアスを安全に吸収し、未知語は idol へフォールバック
    if any(tok in key for tok in ("cyber", "neon", "synth")):
        return "cyber", _STYLE_PROFILES["cyber"]
    if any(tok in key for tok in ("ballad", "slow", "cinematic", "soft")):
        return "ballad", _STYLE_PROFILES["ballad"]
    if any(tok in key for tok in ("electro", "edm", "rock", "drop")):
        return "electro", _STYLE_PROFILES["electro"]
    return "idol", _STYLE_PROFILES["idol"]


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _rel_posix(target: Path, base_dir: Path) -> str:
    return Path(os.path.relpath(target.resolve(), base_dir.resolve())).as_posix()


def _wav_duration_seconds(audio_path: Path) -> float | None:
    if audio_path.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(audio_path), "rb") as wf:
            rate = wf.getframerate()
            nframes = wf.getnframes()
            if rate > 0 and nframes > 0:
                return float(nframes) / float(rate)
    except Exception:
        return None
    return None


def _analyze_audio_with_fallback(
    audio_path: Path,
    *,
    fps: int,
    max_seconds: float | None,
    lyrics_path: Path | None,
) -> dict[str, Any]:
    """song_structure.analyze_song_file を優先し、極短WAV等では WAV尺 + 120BPM へ安全フォールバックする。"""
    max_frames: int | None = None
    if max_seconds is not None:
        require(
            isinstance(max_seconds, (int, float))
            and not isinstance(max_seconds, bool)
            and math.isfinite(float(max_seconds))
            and float(max_seconds) > 0,
            "$.wizard.maxSeconds",
            "max_seconds は正の有限値で指定してください",
        )
        max_frames = max(1, int(round(float(max_seconds) * fps)))

    json_lyrics = (
        lyrics_path
        if (lyrics_path is not None and lyrics_path.is_file() and lyrics_path.suffix.lower() == ".json")
        else None
    )

    try:
        song_ir = analyze_song_file(
            audio_path,
            fps=float(fps),
            frames=max_frames,
            lyrics_path=json_lyrics,
        )
        frames = int(song_ir["frames"])
        if max_frames is not None:
            frames = min(frames, max_frames)
        bpm = float(song_ir.get("bpm", 120.0))
        if not math.isfinite(bpm) or bpm <= 0:
            bpm = 120.0
        raw_sections = song_ir.get("sections") or []
        sections = []
        for idx, sec in enumerate(raw_sections):
            s_f = max(0, min(frames, int(sec.get("startFrame", 0))))
            e_f = max(s_f, min(frames, int(sec.get("endFrame", frames))))
            if e_f <= s_f:
                continue
            sections.append(
                {
                    "id": str(sec.get("id") or f"sec_{idx}"),
                    "label": str(sec.get("label") or sec.get("kind") or "verse"),
                    "startFrame": s_f,
                    "endFrame": e_f,
                    "energy": round(float(sec.get("energy", 0.5)), 4),
                }
            )
        if not sections:
            sections = _default_sections(frames)
        return {
            "source": "song_structure",
            "frames": max(1, frames),
            "bpm": round(bpm, 3),
            "firstBeatSeconds": float(song_ir.get("firstBeatSeconds", 0.0)),
            "sections": sections,
        }
    except Exception:
        dur = _wav_duration_seconds(audio_path)
        if dur is None:
            dur = float(max_seconds) if max_seconds is not None else 8.0
        if max_seconds is not None:
            dur = min(dur, float(max_seconds))
        frames = max(2, int(round(dur * fps)))
        return {
            "source": "wav_fallback",
            "frames": frames,
            "bpm": 120.0,
            "firstBeatSeconds": 0.0,
            "sections": _default_sections(frames),
        }


def _default_sections(frames: int) -> list[dict[str, Any]]:
    if frames < 12:
        return [{"id": "chorus_0", "label": "chorus", "startFrame": 0, "endFrame": frames, "energy": 0.85}]
    t1 = frames // 3
    t2 = (2 * frames) // 3
    return [
        {"id": "intro_0", "label": "intro", "startFrame": 0, "endFrame": t1, "energy": 0.4},
        {"id": "chorus_1", "label": "chorus", "startFrame": t1, "endFrame": t2, "energy": 0.88},
        {"id": "outro_2", "label": "outro", "startFrame": t2, "endFrame": frames, "energy": 0.5},
    ]


def _pick_fx_intervals(sections: list[dict[str, Any]], frames: int) -> list[tuple[int, int]]:
    """サビまたは高エネルギー区間を最大 2 区間選んで返す。"""
    chorus_like = [
        (int(s["startFrame"]), int(s["endFrame"]))
        for s in sections
        if (
            "chorus" in str(s.get("label", "")).lower()
            or "drop" in str(s.get("label", "")).lower()
            or float(s.get("energy", 0.0)) >= 0.72
        )
        and int(s["endFrame"]) > int(s["startFrame"])
    ]
    if chorus_like:
        return chorus_like[:2]
    # フォールバック: 最もエネルギーの高い区間、なければ中央1/3
    if sections:
        best = max(sections, key=lambda s: (float(s.get("energy", 0.0)), int(s["endFrame"]) - int(s["startFrame"])))
        s_f, e_f = int(best["startFrame"]), int(best["endFrame"])
        if e_f > s_f:
            return [(s_f, e_f)]
    if frames >= 6:
        return [(frames // 3, max(frames // 3 + 1, (2 * frames) // 3))]
    return [(0, max(1, frames))]


def _build_base_stage_doc(
    *,
    audio_rel: str,
    vrm_rel: str,
    lyrics_rel: str | None,
    fps: int,
    frames: int,
    bpm: float,
    first_beat_sec: float,
    style_profile: dict[str, Any],
    look_name: str | None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "version": 1,
        "fps": int(fps),
        "frames": int(frames),
        "resolution": [1280, 720],
        "background": list(style_profile["background"]),
        "light": copy.deepcopy(style_profile["keyLight"]),
        "lights": copy.deepcopy(style_profile["stageLights"]),
        "nodes": {
            "actor": {
                "model": vrm_rel,
            },
            "floor": {
                "shape": "plane",
                "scale": [12.0, 1.0, 12.0],
                "color": list(style_profile["floorColor"]),
            },
        },
        "cameras": {
            "wide": {
                "eye": [0.0, 1.45, 3.6],
                "target": [0.0, 1.05, 0.0],
                "fov": 44,
            },
            "mid": {
                "eye": [0.45, 1.42, 2.35],
                "target": [0.0, 1.22, 0.0],
                "fov": 38,
            },
            "close": {
                "eye": [-0.28, 1.48, 1.45],
                "target": [0.0, 1.38, 0.0],
                "fov": 32,
            },
        },
        "shots": [
            {"start": 0, "camera": "wide", "intent": "full_body"},
        ],
        "audio": {
            "file": audio_rel,
        },
        "post": [
            {"op": "tone", "ev": 0.0, "curve": "neutral"},
            {"op": "bloom", "radius": 0.35, "strength": 0.18},
            {"op": "dither"},
        ],
        "timeline": {
            "tempo": {
                "bpm": round(float(bpm), 3),
                "beatsPerBar": 4,
                **({"offsetSeconds": round(float(first_beat_sec), 6)} if first_beat_sec else {}),
            },
            "tracks": [],
        },
    }
    if look_name is not None:
        require(
            bool(builtin_look(look_name)),
            "$.wizard.look",
            f"組み込みルック名が見つかりません: {look_name}",
        )
        doc["look"] = look_name
    if lyrics_rel is not None and not lyrics_rel.lower().endswith(".srt"):
        doc["lyrics"] = {
            "file": lyrics_rel,
            "font": "sans-serif",
        }
    return doc


def _build_captions_from_srt(srt_path: Path, *, fps: int, frames: int) -> dict[str, Any] | None:
    try:
        import lip_text

        rows = lip_text.timing(srt_path)
    except Exception:
        return None
    items: list[dict[str, Any]] = []
    for start_s, end_s, _kind, text in rows:
        txt = str(text).strip()
        if not txt:
            continue
        s_f = max(0, min(frames - 1, int(round(float(start_s) * fps))))
        e_f = max(s_f + 1, min(frames, int(round(float(end_s) * fps))))
        if e_f > s_f:
            items.append({"text": txt, "start": s_f, "end": e_f})
    if not items:
        return None
    return {"font": "sans-serif", "items": items}


def _combine_take_ops(take: dict[str, Any]) -> list[dict[str, Any]]:
    tracks = take.get("tracks") or {}
    ops: list[dict[str, Any]] = []
    for layer in ("camera", "look", "fx", "shots"):
        ops.extend(tracks.get(layer) or [])
    return ops


def _rebase_takes_to_final_doc(
    pre_take_doc: dict[str, Any],
    final_doc: dict[str, Any],
    takes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """採用済み final_doc を新ベースとして全テイクの baseHash と tracks を再基準化する。"""
    new_base_hash = compute_doc_hash(final_doc)
    rebased: list[dict[str, Any]] = []
    for t in takes:
        orig_ops = _combine_take_ops(t)
        take_doc = apply_rfc6902_patch(pre_take_doc, orig_ops) if orig_ops else copy.deepcopy(pre_take_doc)
        new_ops = json_difference(final_doc, take_doc)
        item = copy.deepcopy(t)
        item["baseHash"] = new_base_hash
        item["tracks"] = partition_patch_by_track(new_ops)
        rebased.append(item)
    return rebased


# ---------------------------------------------------------------------------
# 1. Zero-to-MV Project Generator
# ---------------------------------------------------------------------------


def run_zero_to_mv(
    audio_path: Path | str,
    vrm_path: Path | str,
    out_dir: Path | str,
    *,
    lyrics_path: Path | str | None = None,
    style: str = "idol",
    look: str | None = "idol_sparkle",
    fps: int = 30,
    max_seconds: float | None = None,
    take_count: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """音声 + VRM から Studio で即開ける MV プロジェクト一式を原子的に生成する。"""
    a_path = Path(audio_path)
    v_path = Path(vrm_path)
    o_dir = Path(out_dir)
    l_path = Path(lyrics_path) if lyrics_path is not None else None

    require(a_path.is_file(), "$.wizard.audioPath", f"音声ファイルが見つかりません: {audio_path}")
    require(v_path.is_file(), "$.wizard.vrmPath", f"VRMファイルが見つかりません: {vrm_path}")
    if l_path is not None:
        require(l_path.is_file(), "$.wizard.lyricsPath", f"歌詞ファイルが見つかりません: {lyrics_path}")
    require(type(fps) is int and 1 <= fps <= 120, "$.wizard.fps", "fps は 1〜120 の整数で指定してください")
    require(type(take_count) is int and 1 <= take_count <= 16, "$.wizard.takeCount", "take_count は 1〜16 の整数で指定してください")
    require(type(seed) is int, "$.wizard.seed", "seed は整数で指定してください")

    style_key, style_profile = _resolve_style(style)
    resolved_look = look if look is not None else style_profile["defaultLook"]

    o_dir.mkdir(parents=True, exist_ok=True)
    scene_path = o_dir / "stage.json"
    takes_path = o_dir / ".cpu-render" / "takes.json"
    stages: dict[str, Any] = {}

    # Stage 1: 音声解析
    audio_info = _analyze_audio_with_fallback(
        a_path, fps=fps, max_seconds=max_seconds, lyrics_path=l_path
    )
    frames = audio_info["frames"]
    bpm = audio_info["bpm"]
    sections = audio_info["sections"]
    stages["audioAnalysis"] = {
        "source": audio_info["source"],
        "frames": frames,
        "bpm": bpm,
        "sectionCount": len(sections),
    }

    # Stage 2: ベース stage.json 構築
    doc = _build_base_stage_doc(
        audio_rel=_rel_posix(a_path, o_dir),
        vrm_rel=_rel_posix(v_path, o_dir),
        lyrics_rel=_rel_posix(l_path, o_dir) if (l_path is not None and l_path.suffix.lower() == ".json") else None,
        fps=fps,
        frames=frames,
        bpm=bpm,
        first_beat_sec=audio_info["firstBeatSeconds"],
        style_profile=style_profile,
        look_name=resolved_look,
    )
    if l_path is not None and l_path.suffix.lower() == ".srt":
        caps = _build_captions_from_srt(l_path, fps=fps, frames=frames)
        if caps is not None:
            doc["captions"] = caps
    validate_scene_doc(doc)
    stages["baseScene"] = {"ok": True, "style": style_key, "look": resolved_look}

    # Stage 3: Phase 5 顔自動 (リップシンク + まばたき + 視線)
    face_fallback = None
    try:
        face_meta, face_ops = build_auto_face_patch(
            scene_path,
            doc,
            enable_lip=True,
            enable_blink=True,
            enable_look=True,
            node="actor",
            seed=seed,
        )
    except ValueError as exc:
        # 漢字読み変換 (pykakasi) 未導入環境でも音声リップシンク＋瞬き＋視線で継続する
        doc_no_lyrics = {k: v for k, v in doc.items() if k != "lyrics"}
        face_meta, face_ops = build_auto_face_patch(
            scene_path,
            doc_no_lyrics,
            enable_lip=True,
            enable_blink=True,
            enable_look=True,
            node="actor",
            seed=seed,
        )
        face_fallback = str(exc)
    if face_ops:
        doc = apply_rfc6902_patch(doc, face_ops)
        validate_scene_doc(doc)
    stages["autoFace"] = {
        "ok": True,
        "opCount": len(face_ops),
        "lipMode": face_meta.get("lipMode"),
        "blinkCount": face_meta.get("blinkCount"),
        "glanceCount": face_meta.get("glanceCount"),
        **({"fallback": face_fallback} if face_fallback else {}),
    }

    # Stage 4: Phase 6 ビート同期ステージ特効 (サビ/高エネルギー区間へ配置)
    fx_preset = style_profile["fxPreset"]
    fx_intervals = _pick_fx_intervals(sections, frames)
    fx_applied = 0
    for s_f, e_f in fx_intervals:
        if e_f <= s_f:
            continue
        fx_res = build_fx_drop_patch(
            doc,
            preset_id=fx_preset,
            start_frame=s_f,
            end_frame=e_f,
            intensity=float(style_profile["fxIntensity"]),
            snap_to_beat=True,
        )
        if fx_res.get("patch"):
            doc = apply_rfc6902_patch(doc, fx_res["patch"])
            validate_scene_doc(doc)
            fx_applied += 1
    stages["stageFx"] = {
        "ok": True,
        "presetId": fx_preset,
        "appliedIntervals": fx_applied,
    }

    # Stage 5: Phase 7 マルチテイク生成 -> 最高スコア採用 + 全テイクを新ベースへ再基準化して TakeTray 保存
    pre_take_doc = copy.deepcopy(doc)
    takes = generate_take_candidates(
        scene_path,
        pre_take_doc,
        count=take_count,
        seed=seed,
    )
    selected_take = takes[0]
    selected_ops = _combine_take_ops(selected_take)
    final_doc = (
        apply_rfc6902_patch(pre_take_doc, selected_ops)
        if selected_ops
        else copy.deepcopy(pre_take_doc)
    )
    validate_scene_doc(final_doc)

    # 原子的書き出し (stage.json)
    _write_json_atomic(scene_path, final_doc)

    # 全テイクの baseHash と tracks を final_doc 基準に更新して TakeTray へ永続化
    rebased_takes = _rebase_takes_to_final_doc(pre_take_doc, final_doc, takes)
    tray = TakeTray(takes_path)
    tray.clear(persist=False)
    for item in rebased_takes:
        tray.add(item, persist=False)
    tray.save()

    stages["takes"] = {
        "ok": True,
        "count": len(rebased_takes),
        "selectedTakeId": selected_take["id"],
        "selectedScore": selected_take["score"],
    }

    return {
        "ok": True,
        "scenePath": str(scene_path),
        "takesPath": str(takes_path),
        "frames": frames,
        "fps": fps,
        "bpm": bpm,
        "sections": sections,
        "selectedTakeId": selected_take["id"],
        "takeCount": len(rebased_takes),
        "stages": stages,
    }


# ---------------------------------------------------------------------------
# 2. In-Studio Non-Destructive Wizard Proposal Generator
# ---------------------------------------------------------------------------


def build_wizard_proposal(
    scene_path: Path | str,
    doc: dict[str, Any],
    *,
    locked_shots: Iterable[int] = (),
    style: str = "idol",
    look: str | None = None,
    seed: int = 0,
    enable_face: bool = True,
    enable_fx: bool = True,
) -> dict[str, Any]:
    """既存 Studio シーンに対してロックショットを保持した非破壊ウィザード提案パッチを生成する。"""
    require(isinstance(doc, dict), "$.doc", "シーン辞書が必要です")
    require(type(seed) is int, "$.wizard.seed", "seed は整数で指定してください")
    validate_scene_doc(doc)

    style_key, style_profile = _resolve_style(style)
    shots = doc.get("shots") or []
    locked_list: list[int] = []
    for idx in locked_shots:
        require(
            type(idx) is int and 0 <= idx < len(shots),
            "$.wizard.lockedShots",
            f"ロック対象ショット添字が範囲外です: {idx!r}",
        )
        if idx not in locked_list:
            locked_list.append(idx)
    locked_list.sort()

    working = copy.deepcopy(doc)
    frames = max(1, int(working.get("frames", 1)))
    stages: dict[str, Any] = {}

    # 1. Optional look preset
    if look is not None:
        require(
            bool(builtin_look(look)),
            "$.wizard.look",
            f"組み込みルック名が見つかりません: {look}",
        )
        working["look"] = look
        stages["look"] = {"applied": True, "look": look}
    else:
        stages["look"] = {"applied": False, "look": working.get("look")}

    # 2. Optional Phase 5 Auto-Face (when at least one model node exists)
    has_model_node = any(
        isinstance(n, dict) and "model" in n for n in (working.get("nodes") or {}).values()
    )
    if enable_face and has_model_node:
        face_meta, face_ops = build_auto_face_patch(
            scene_path,
            working,
            enable_lip=True,
            enable_blink=True,
            enable_look=True,
            seed=seed,
        )
        if face_ops:
            working = apply_rfc6902_patch(working, face_ops)
        stages["autoFace"] = {
            "applied": True,
            "opCount": len(face_ops),
            "lipMode": face_meta.get("lipMode"),
        }
    else:
        stages["autoFace"] = {"applied": False}

    # 3. Optional Phase 6 Beat-Synced Chorus FX Drop
    if enable_fx and frames >= 2:
        fx_start = frames // 3 if frames >= 6 else 0
        fx_end = max(fx_start + 1, (2 * frames) // 3 if frames >= 6 else frames)
        fx_preset = style_profile["fxPreset"]
        fx_res = build_fx_drop_patch(
            working,
            preset_id=fx_preset,
            start_frame=fx_start,
            end_frame=fx_end,
            intensity=float(style_profile["fxIntensity"]),
            snap_to_beat=True,
        )
        if fx_res.get("patch"):
            working = apply_rfc6902_patch(working, fx_res["patch"])
        stages["stageFx"] = {
            "applied": True,
            "presetId": fx_preset,
            "interval": [fx_res["snappedStartFrame"], fx_res["snappedEndFrame"]],
        }
    else:
        stages["stageFx"] = {"applied": False}

    # 4. Phase 7 Camera / Shot direction respecting locked_shots
    takes = generate_take_candidates(
        scene_path,
        working,
        count=1,
        seed=seed,
        locked_shots=locked_list,
    )
    best_take = takes[0]
    cam_merge = build_partial_merge_patch(
        best_take,
        compute_doc_hash(working),
        layers=("camera", "shots"),
    )
    if cam_merge.get("ok") and cam_merge.get("patch"):
        working = apply_rfc6902_patch(working, cam_merge["patch"])
    stages["direction"] = {
        "applied": True,
        "takeId": best_take["id"],
        "score": best_take["score"],
        "lockedShots": locked_list,
    }

    validate_scene_doc(working)
    combined_ops = json_difference(doc, working)
    return {
        "ok": True,
        "style": style_key,
        "look": working.get("look"),
        "baseHash": compute_doc_hash(doc),
        "lockedShots": locked_list,
        "patch": combined_ops,
        "doc": working,
        "stages": stages,
    }
