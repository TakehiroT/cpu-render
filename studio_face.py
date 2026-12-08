"""Studio Phase 5: 顔トラック（リップシンク・まばたき・視線・表情スタンプ）の RFC6902 パッチ生成と AOV 書き出しコマンド構築。"""

from __future__ import annotations

import bisect
import copy
import math
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

import aov_export
import blink as blink_mod
import expression as expression_mod
import lip_audio
import lip_text
import lipsync as lipsync_mod
from scene_io import require
from studio_edit import address


_EXPRESSION_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "smile",
        "label": "笑顔",
        "description": "サビや決めカット向けの明るいスマイル",
        "expressions": {"happy": 0.85},
    },
    {
        "id": "wink_left",
        "label": "左ウインク",
        "description": "左目を閉じたアイドル向けウインク",
        "expressions": {"blinkLeft": 1.0, "happy": 0.45},
    },
    {
        "id": "wink_right",
        "label": "右ウインク",
        "description": "右目を閉じたアイドル向けウインク",
        "expressions": {"blinkRight": 1.0, "happy": 0.45},
    },
    {
        "id": "sing_open",
        "label": "熱唱オープン",
        "description": "ロングトーンやサビ頭で大きく歌う表情",
        "expressions": {"aa": 0.75, "happy": 0.35},
    },
    {
        "id": "surprised",
        "label": "驚き",
        "description": "ブレイクやアクセントで目を丸くする表情",
        "expressions": {"surprised": 0.9},
    },
    {
        "id": "cool_focus",
        "label": "クール集中",
        "description": "ラップやクールな決め絵向けの引き締まった表情",
        "expressions": {"relaxed": 0.35, "angry": 0.25},
    },
    {
        "id": "sad_soft",
        "label": "切ない微笑",
        "description": "バラードや落ちサビ向けのやわらかな切ない表情",
        "expressions": {"sad": 0.65},
    },
)

_PRESET_MAP: dict[str, dict[str, Any]] = {p["id"]: p for p in _EXPRESSION_PRESETS}

_ASCII_VOWEL_INDEX = {"a": 0, "i": 1, "u": 2, "e": 3, "o": 4}


def list_expression_presets() -> list[dict[str, Any]]:
    """組み込み MV 表情プリセット一覧を返す。"""
    return [copy.deepcopy(p) for p in _EXPRESSION_PRESETS]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _clamp01(value: float) -> float:
    return round(min(1.0, max(0.0, float(value))), 6)


def _eval_track(track: Any, frame: int) -> float:
    """既存 expression トラック（未設定・スカラー・キー配列）の指定フレーム値を評価する。"""
    if track is None:
        return 0.0
    if isinstance(track, (int, float)) and not isinstance(track, bool):
        return _clamp01(float(track))
    if not isinstance(track, dict):
        return 0.0
    keys = track.get("keys")
    if not isinstance(keys, list) or not keys:
        return 0.0
    frames_list = [int(k["frame"]) for k in keys]
    values_list = [float(k["value"]) for k in keys]
    if frame <= frames_list[0]:
        return _clamp01(values_list[0])
    if frame >= frames_list[-1]:
        return _clamp01(values_list[-1])
    idx = bisect.bisect_right(frames_list, frame) - 1
    if frames_list[idx] == frame:
        return _clamp01(values_list[idx])
    if track.get("interpolation", "LINEAR") == "STEP":
        return _clamp01(values_list[idx])
    f0, f1 = frames_list[idx], frames_list[idx + 1]
    v0, v1 = values_list[idx], values_list[idx + 1]
    t = (frame - f0) / (f1 - f0)
    return _clamp01(v0 + (v1 - v0) * t)


def _splice_track(
    existing: Any,
    *,
    frames: int,
    start_frame: int,
    end_frame: int,
    peak: float,
    fade_frames: int,
) -> dict[str, Any]:
    """区間外のキーフレームを保持したまま、[start_frame, end_frame] に表情スタンプを差し込む。"""
    if fade_frames > 0:
        region_start = max(0, start_frame - fade_frames)
        region_end = min(frames - 1, end_frame + fade_frames)
    else:
        region_start = max(0, start_frame - 1) if start_frame > 0 else 0
        region_end = min(frames - 1, end_frame + 1) if end_frame < frames - 1 else frames - 1

    preserved: dict[int, float] = {}
    if isinstance(existing, dict) and isinstance(existing.get("keys"), list):
        for k in existing["keys"]:
            f = int(k["frame"])
            if f < region_start or f > region_end:
                preserved[f] = _clamp01(float(k["value"]))
    elif isinstance(existing, (int, float)) and not isinstance(existing, bool):
        base_val = _clamp01(float(existing))
        if region_start > 0:
            preserved[0] = base_val
        if region_end < frames - 1:
            preserved[frames - 1] = base_val

    if region_start < start_frame:
        preserved[region_start] = _eval_track(existing, region_start)
    preserved[start_frame] = _clamp01(peak)
    if end_frame > start_frame:
        preserved[end_frame] = _clamp01(peak)
    if region_end > end_frame:
        preserved[region_end] = _eval_track(existing, region_end)

    keys = [{"frame": f, "value": preserved[f]} for f in sorted(preserved)]
    return {"interpolation": "LINEAR", "keys": keys}


def _emit_expression_ops(
    doc: dict[str, Any],
    node: str,
    tracks: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """studio_edit.py の許可ルールに沿った RFC6902 パッチ列を組み立てる。"""
    node_doc = doc["nodes"][node]
    existing = node_doc.get("expressions")
    if not isinstance(existing, dict):
        return [
            {
                "op": "add",
                "path": address(["nodes", node, "expressions"]),
                "value": tracks,
            }
        ]
    ops: list[dict[str, Any]] = []
    for name in sorted(tracks):
        ops.append(
            {
                "op": "replace" if name in existing else "add",
                "path": address(["nodes", node, "expressions", name]),
                "value": tracks[name],
            }
        )
    return ops


def build_expression_stamp_patch(
    doc: dict[str, Any],
    *,
    node: str,
    start_frame: int,
    end_frame: int,
    preset: str,
    intensity: float = 1.0,
    fade_frames: int = 4,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """指定フレーム区間へ MV 表情プリセットを安全に差し込む RFC6902 パッチを生成する。"""
    require(isinstance(doc, dict) and isinstance(doc.get("nodes"), dict), "$.scene", "有効なシーンJSONが必要です")
    frames = doc.get("frames")
    require(_is_int(frames) and frames >= 1, "$.frames", "フレーム数は1以上の整数が必要です")
    require(isinstance(node, str) and node in doc["nodes"], "$.node", f"ノードが見つかりません: {node}")
    require(isinstance(doc["nodes"][node], dict), f"$.nodes.{node}", "有効なノードオブジェクトが必要です")
    require(
        isinstance(preset, str) and preset in _PRESET_MAP,
        "$.preset",
        f"未知の表情プリセットです: {preset}（候補: {', '.join(_PRESET_MAP)}）",
    )
    require(
        _is_int(start_frame) and _is_int(end_frame) and 0 <= start_frame <= end_frame < frames,
        "$.frames",
        f"フレーム区間が不正です: [{start_frame}, {end_frame}]（0〜{frames - 1}）",
    )
    require(
        isinstance(intensity, (int, float))
        and not isinstance(intensity, bool)
        and math.isfinite(intensity)
        and 0.0 <= float(intensity) <= 2.0,
        "$.intensity",
        "intensity は 0〜2 の有限値で指定してください",
    )
    require(
        _is_int(fade_frames) and fade_frames >= 0,
        "$.fadeFrames",
        "fade_frames は0以上の整数で指定してください",
    )

    spec = _PRESET_MAP[preset]
    existing_exprs = doc["nodes"][node].get("expressions")
    existing_map = existing_exprs if isinstance(existing_exprs, dict) else {}

    stamped: dict[str, dict[str, Any]] = {}
    for expr_name, base_weight in spec["expressions"].items():
        peak = _clamp01(float(base_weight) * float(intensity))
        stamped[expr_name] = _splice_track(
            existing_map.get(expr_name),
            frames=frames,
            start_frame=start_frame,
            end_frame=end_frame,
            peak=peak,
            fade_frames=fade_frames,
        )

    patch_ops = _emit_expression_ops(doc, node, stamped)
    summary = {
        "node": node,
        "preset": preset,
        "label": spec["label"],
        "startFrame": start_frame,
        "endFrame": end_frame,
        "intensity": round(float(intensity), 4),
        "fadeFrames": fade_frames,
        "tracks": sorted(stamped),
        "patchCount": len(patch_ops),
    }
    return summary, patch_ops


def _resolve_target_node(doc: dict[str, Any], node: str | None) -> str:
    nodes = doc.get("nodes")
    require(isinstance(nodes, dict) and bool(nodes), "$.nodes", "ノード定義が必要です")
    if node is not None:
        require(node in nodes and isinstance(nodes[node], dict), "$.node", f"ノードが見つかりません: {node}")
        require("model" in nodes[node], f"$.nodes.{node}", "モデルを持つノードを指定してください")
        return node
    for key, value in nodes.items():
        if isinstance(value, dict) and "model" in value:
            return key
    require(False, "$.nodes", "モデルを持つノードが見つかりません")
    raise AssertionError("unreachable")


def _available_expressions(scene_path: Path | str | None, doc: dict[str, Any], node: str) -> set[str]:
    if scene_path is not None:
        model_rel = doc["nodes"][node].get("model")
        if isinstance(model_rel, str) and model_rel:
            model_path = (Path(scene_path).resolve().parent / model_rel).resolve()
            if model_path.is_file():
                try:
                    from gltf import Model

                    model = Model(model_path)
                    items = set(expression_mod.ExpressionSet(model).items)
                    if items:
                        return items
                except Exception:
                    pass
    return set(expression_mod.PRESETS)


def _symbols_for_text_fallback(text: str) -> list[int]:
    """lip_text.lyric_symbols を優先し、辞書未導入語や英字でも落ちないフォールバックを提供する。"""
    try:
        return lip_text.lyric_symbols(text)
    except ValueError:
        pass
    normalized = unicodedata.normalize("NFKC", text)
    symbols: list[int] = []
    for char in normalized:
        if "ァ" <= char <= "ヶ":
            char = chr(ord(char) - 96)
        if char == "ー" and symbols and symbols[-1] >= 0:
            symbols.append(symbols[-1])
        elif char in "んっ":
            symbols.append(lip_text.REST)
        elif char in lip_text.KANA:
            if char in "ばびぶべぼぱぴぷぺぽまみむめも":
                symbols.append(lip_text.CLOSED)
            symbols.append(lip_text.KANA[char])
        elif char.lower() in _ASCII_VOWEL_INDEX:
            symbols.append(_ASCII_VOWEL_INDEX[char.lower()])
        elif char.lower() in ("p", "b", "m"):
            symbols.append(lip_text.CLOSED)
    return symbols


def _lipsync_from_rows(
    rows: list[tuple[float, float, str, str]],
    *,
    frames: int,
    fps: float,
) -> dict[str, dict[str, Any]]:
    """(start_sec, end_sec, kind, text) 列から合成エンベロープでリップトラックを生成する。"""
    duration = frames / float(fps)
    n_steps = max(1, math.ceil(duration * lip_audio.RATE / lip_audio.HOP))
    labels = np.full(n_steps, lip_text.REST, dtype=int)
    level = np.zeros(n_steps, dtype=float)
    for start, end, kind, value in rows:
        a = max(0, min(n_steps, math.ceil(start * lip_audio.RATE / lip_audio.HOP - 1.0e-8)))
        b = max(0, min(n_steps, math.ceil(end * lip_audio.RATE / lip_audio.HOP - 1.0e-8)))
        if a >= b:
            continue
        seq = lip_text.phones(value) if kind == "phone" else _symbols_for_text_fallback(value)
        if not seq:
            continue
        span = b - a
        for idx, symbol in enumerate(seq):
            seg_a = a + (span * idx) // len(seq)
            seg_b = a + (span * (idx + 1)) // len(seq)
            if seg_a >= seg_b:
                continue
            labels[seg_a:seg_b] = symbol
            if symbol >= 0:
                level[seg_a:seg_b] = 0.82
    return lipsync_mod.make_tracks(labels, level, frames, fps, 0.05, 0.08, 12.0)


def _generate_lip_tracks(
    scene_path: Path | str | None,
    doc: dict[str, Any],
    *,
    frames: int,
    fps: float,
) -> tuple[str, dict[str, dict[str, Any]], str | None]:
    scene_dir = Path(scene_path).resolve().parent if scene_path is not None else None
    audio_rel = (doc.get("audio") or {}).get("file") if isinstance(doc.get("audio"), dict) else None
    lyrics_rel = (doc.get("lyrics") or {}).get("file") if isinstance(doc.get("lyrics"), dict) else None

    audio_path = (scene_dir / audio_rel).resolve() if (scene_dir and isinstance(audio_rel, str) and audio_rel) else None
    lyrics_path = (scene_dir / lyrics_rel).resolve() if (scene_dir and isinstance(lyrics_rel, str) and lyrics_rel) else None

    if audio_path is not None and audio_path.is_file():
        audio = lip_audio.decode(audio_path)
        level, costs = lip_audio.features(audio)
        duration = len(audio) / lip_audio.RATE
        source_path = None
        plain_lyrics = None
        if lyrics_path is not None and lyrics_path.is_file():
            if lyrics_path.suffix.lower() in {".srt", ".lab", ".json"}:
                source_path = lyrics_path
            else:
                plain_lyrics = lyrics_path
        labels, mode = lipsync_mod.labels_for(source_path, plain_lyrics, level, costs, duration)
        tracks = lipsync_mod.make_tracks(labels, level, frames, fps, 0.05, 0.08, 12.0)
        return mode, tracks, None

    # 音声が無い場合は lyrics ファイルまたは captions.items からフォールバック生成する。
    if lyrics_path is not None and lyrics_path.is_file():
        if lyrics_path.suffix.lower() in {".srt", ".lab", ".json"}:
            rows = lip_text.timing(lyrics_path)
            return "lyrics_timing", _lipsync_from_rows(rows, frames=frames, fps=fps), None
        text = lyrics_path.read_text(encoding="utf-8-sig").strip()
        if text:
            rows = [(0.0, frames / float(fps), "text", text)]
            return "lyrics_text", _lipsync_from_rows(rows, frames=frames, fps=fps), None

    captions = doc.get("captions")
    if isinstance(captions, dict) and isinstance(captions.get("items"), list):
        rows: list[tuple[float, float, str, str]] = []
        for item in captions["items"]:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            s = item.get("start")
            e = item.get("end")
            if text and isinstance(s, (int, float)) and isinstance(e, (int, float)) and e > s:
                rows.append((float(s) / float(fps), float(e) / float(fps), "text", text))
        if rows:
            return "captions_fallback", _lipsync_from_rows(rows, frames=frames, fps=fps), None

    return "skipped", {}, "音声・歌詞・キャプションが未設定のためリップシンクをスキップしました"


def _generate_gaze_tracks(
    frames: int,
    fps: float,
    seed: int,
) -> tuple[int, dict[str, dict[str, Any]]]:
    """自然な視線ゆらぎ（lookLeft/lookRight/lookUp/lookDown）をシード決定論的に生成する。"""
    rng = random.Random(seed ^ 0x5A17)
    names = ("lookLeft", "lookRight", "lookUp", "lookDown")
    series: dict[str, dict[int, float]] = {name: {0: 0.0} for name in names}
    glances = 0

    transition = max(2, round(0.16 * fps))
    cursor = max(1, round((0.8 + rng.random() * 1.4) * fps))
    while cursor + transition * 2 + 2 < frames:
        hold = max(2, round((0.45 + rng.random() * 0.9) * fps))
        end = cursor + transition + hold + transition
        if end >= frames:
            break
        horiz = rng.choice(("lookLeft", "lookRight"))
        vert = rng.choice(("lookUp", "lookDown"))
        h_amp = round(0.06 + rng.random() * 0.14, 4)
        v_amp = round(0.03 + rng.random() * 0.08, 4)

        for name in names:
            series[name][cursor] = 0.0
            series[name][cursor + transition] = h_amp if name == horiz else (v_amp if name == vert else 0.0)
            series[name][cursor + transition + hold] = series[name][cursor + transition]
            series[name][end] = 0.0

        glances += 1
        wait = max(2, round((1.8 + rng.random() * 2.4) * fps))
        cursor = end + wait

    tracks: dict[str, dict[str, Any]] = {}
    for name in names:
        ordered = sorted(series[name].items())
        # 連続する同値の冗長キーを圧縮（両端のみ保持）
        compact: list[dict[str, Any]] = []
        for i, (f, v) in enumerate(ordered):
            prev_same = i > 0 and ordered[i - 1][1] == v
            next_same = i + 1 < len(ordered) and ordered[i + 1][1] == v
            if prev_same and next_same:
                continue
            compact.append({"frame": int(f), "value": _clamp01(v)})
        tracks[name] = {"interpolation": "LINEAR", "keys": compact or [{"frame": 0, "value": 0.0}]}
    return glances, tracks


def build_auto_face_patch(
    scene_path: Path | str | None,
    doc: dict[str, Any],
    *,
    enable_lip: bool = True,
    enable_blink: bool = True,
    enable_look: bool = True,
    node: str | None = None,
    seed: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """リップシンク・自然なまばたき・視線ゆらぎを一括生成する RFC6902 パッチを返す。"""
    require(isinstance(doc, dict) and isinstance(doc.get("nodes"), dict), "$.scene", "有効なシーンJSONが必要です")
    frames = doc.get("frames")
    fps = doc.get("fps")
    require(
        _is_int(frames) and frames >= 1 and isinstance(fps, (int, float)) and not isinstance(fps, bool) and math.isfinite(fps) and fps > 0,
        "$.frames",
        "フレーム数は1以上の整数、fps は正の有限値が必要です",
    )
    require(_is_int(seed), "$.seed", "seed は整数で指定してください")
    require(
        bool(enable_lip or enable_blink or enable_look),
        "$.autoFace",
        "enable_lip / enable_blink / enable_look のいずれか1つ以上を有効にしてください",
    )

    target_node = _resolve_target_node(doc, node)
    available = _available_expressions(scene_path, doc, target_node)

    generated: dict[str, dict[str, Any]] = {}
    lip_info: dict[str, Any] = {"enabled": bool(enable_lip), "mode": "disabled", "tracks": []}
    blink_info: dict[str, Any] = {"enabled": bool(enable_blink), "blinks": 0, "keys": 0}
    look_info: dict[str, Any] = {
        "enabled": bool(enable_look),
        "glances": 0,
        "tracks": [],
        "faceLookConfigured": bool(doc["nodes"][target_node].get("faceLook", doc.get("faceLook", False))),
    }

    if enable_lip:
        mode, lip_tracks, reason = _generate_lip_tracks(scene_path, doc, frames=frames, fps=float(fps))
        kept = {k: v for k, v in lip_tracks.items() if k in available}
        generated.update(kept)
        lip_info = {"enabled": True, "mode": mode, "tracks": sorted(kept)}
        if reason:
            lip_info["reason"] = reason

    if enable_blink:
        blinks, blink_track = blink_mod.generate(frames, float(fps), seed)
        if "blink" in available:
            generated["blink"] = blink_track
            blink_info = {"enabled": True, "blinks": len(blinks), "keys": len(blink_track["keys"])}
        else:
            blink_info = {"enabled": True, "blinks": 0, "keys": 0, "reason": "モデルに blink Expression がありません"}

    if enable_look:
        glances, gaze_tracks = _generate_gaze_tracks(frames, float(fps), seed)
        kept_look = {k: v for k, v in gaze_tracks.items() if k in available}
        generated.update(kept_look)
        look_info["glances"] = glances
        look_info["tracks"] = sorted(kept_look)

    require(bool(generated), "$.autoFace", "生成できる表情トラックがありませんでした")
    patch_ops = _emit_expression_ops(doc, target_node, generated)
    summary = {
        "node": target_node,
        "frames": frames,
        "fps": float(fps),
        "seed": seed,
        "tracks": sorted(generated),
        "lip": lip_info,
        "blink": blink_info,
        "look": look_info,
        "patchCount": len(patch_ops),
    }
    return summary, patch_ops


def build_aov_export_command(
    scene_path: Path | str,
    out_dir: Path | str,
    *,
    frames: str | int | tuple[int, int] | list[int] | None = None,
    profile: str | None = None,
    channels: str | list[str] | tuple[str, ...] | None = None,
    fmt: str = "both",
    direction: str = "forward",
    bakes: Path | str | None = None,
    python_exe: str | None = None,
    cli_path: Path | str | None = None,
) -> list[str]:
    """Studio ExportJobManager 連携用の `cli.py aov export` コマンド配列を組み立てる。"""
    require(bool(str(scene_path).strip()), "$.aov.scene", "シーンパスを指定してください")
    require(bool(str(out_dir).strip()), "$.aov.outDir", "出力ディレクトリを指定してください")
    require(
        fmt in aov_export.VALID_FORMATS,
        "$.aov.format",
        f"format は {aov_export.VALID_FORMATS} のいずれかです",
    )
    require(
        direction in aov_export.VALID_DIRECTIONS,
        "$.aov.direction",
        f"direction は {aov_export.VALID_DIRECTIONS} のいずれかです",
    )

    exe = str(python_exe) if python_exe is not None else sys.executable
    cli = str(Path(cli_path)) if cli_path is not None else str(Path(__file__).with_name("cli.py"))

    cmd = [
        exe,
        cli,
        "aov",
        "export",
        str(Path(scene_path)),
        "--out-dir",
        str(Path(out_dir)),
        "--format",
        fmt,
        "--direction",
        direction,
    ]

    if channels is not None:
        raw_items = [channels] if isinstance(channels, str) else list(channels)
        allowed_channels = set(aov_export.ALL_CHANNELS) | {"all"}
        cleaned: list[str] = []
        for entry in raw_items:
            for token in str(entry).split(","):
                name = token.strip()
                if not name:
                    continue
                require(
                    name in allowed_channels,
                    "$.aov.channels",
                    f"未知の AOV チャンネルです: {name}",
                )
                cleaned.append(name)
        if cleaned:
            cmd.extend(["--channels", ",".join(cleaned)])

    if frames is not None:
        if _is_int(frames):
            require(frames >= 0, "$.aov.frames", "フレーム番号は0以上です")
            frames_arg = str(frames)
        elif isinstance(frames, (tuple, list)):
            require(
                len(frames) == 2 and _is_int(frames[0]) and _is_int(frames[1]) and 0 <= frames[0] < frames[1],
                "$.aov.frames",
                "フレーム範囲は (start, end) で 0 <= start < end を指定してください",
            )
            frames_arg = f"{frames[0]}:{frames[1]}"
        else:
            frames_arg = str(frames).strip()
            require(
                re.fullmatch(r"\d+|\d*:\d*", frames_arg) is not None and frames_arg != ":",
                "$.aov.frames",
                f"不正なフレーム指定です: {frames_arg}",
            )
        cmd.extend(["--frames", frames_arg])

    if profile is not None:
        prof = str(profile).strip()
        require(bool(prof), "$.aov.profile", "プロファイル名は空にできません")
        cmd.extend(["--profile", prof])

    if bakes is not None:
        bakes_str = str(bakes).strip()
        require(bool(bakes_str), "$.aov.bakes", "ベイクディレクトリは空にできません")
        cmd.extend(["--bakes", str(Path(bakes_str))])

    return cmd


def build_aov_bridge_command(
    manifest_path: Path | str,
    out_dir: Path | str,
    *,
    flow_range: float | None = None,
    depth_max: float | None = None,
    python_exe: str | None = None,
    cli_path: Path | str | None = None,
) -> list[str]:
    """DaVinci Fusion ブリッジ書き出し (`cli.py aov bridge`) コマンド配列を組み立てる。"""
    require(bool(str(manifest_path).strip()), "$.aov.manifest", "マニフェストパスを指定してください")
    require(bool(str(out_dir).strip()), "$.aov.outDir", "出力ディレクトリを指定してください")

    exe = str(python_exe) if python_exe is not None else sys.executable
    cli = str(Path(cli_path)) if cli_path is not None else str(Path(__file__).with_name("cli.py"))

    cmd = [
        exe,
        cli,
        "aov",
        "bridge",
        str(Path(manifest_path)),
        "--out-dir",
        str(Path(out_dir)),
    ]
    if flow_range is not None:
        require(
            isinstance(flow_range, (int, float))
            and not isinstance(flow_range, bool)
            and math.isfinite(flow_range)
            and float(flow_range) > 0,
            "$.aov.flowRange",
            "flow_range は正の有限値です",
        )
        cmd.extend(["--flow-range", str(float(flow_range))])
    if depth_max is not None:
        require(
            isinstance(depth_max, (int, float))
            and not isinstance(depth_max, bool)
            and math.isfinite(depth_max)
            and float(depth_max) > 0,
            "$.aov.depthMax",
            "depth_max は正の有限値です",
        )
        cmd.extend(["--depth-max", str(float(depth_max))])
    return cmd
