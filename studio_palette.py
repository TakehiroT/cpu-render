"""Phase 6 Studio 演出パレット: ダンスフレーズ差し替え・ビート同期特効・音楽時間テンプレート。

生成するすべての RFC6902 パッチは scene.schema.json (scene_validator) への準拠と、
既存の timeline.tracks / post 添字破壊の防止、外部 .choreo の読み取り専用保護を保証する。
"""

from __future__ import annotations

import copy
import json
import math
import re
from bisect import bisect_right
from fractions import Fraction
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from dance_qa import MotionReview
from lighting import MAX_LIGHTS
from move_library import MOVES
from scene_io import SceneError, read_json, require, scene_validator
from studio_edit import SAFE_AUTORIM_KEYS, address, difference, tokens
from timeline import BeatGrid, rational
from volume import validate_volume

# ---------------------------------------------------------------------------
# Move metadata (curated Japanese labels & descriptions for move_library.MOVES)
# ---------------------------------------------------------------------------

_MOVE_META: dict[str, tuple[str, str]] = {
    "idle": ("アイドル待機", "自然な呼吸と軽い重心揺れを保つ基準ポーズ"),
    "beat_bounce": ("ビートバウンス", "拍の表で沈み裏拍で弾む基本リズムバウンス"),
    "weight_shift": ("ウェイトシフト", "左右へ大きく体重移動するグルーヴステップ"),
    "step_touch": ("ステップタッチ", "左右に踏み出して揃える王道ポップステップ"),
    "side_step": ("サイドステップ", "横幅を活かした軽快なサイド移動ステップ"),
    "march": ("マーチステップ", "腕振りと足上げを揃えた元気なマーチ"),
    "heel_tap": ("ヒールタップ", "かかとでリズムを刻む軽やかな足さばき"),
    "toe_tap": ("トゥタップ", "つま先で拍を取るキレのあるリズムステップ"),
    "hip_sway": ("ヒップスウェイ", "骨盤のロールと体幹の捻りを強調する揺れ"),
    "shoulder_groove": ("ショルダーグルーヴ", "肩と胸のアクセントで魅せるリズムノリ"),
    "cross_step": ("クロスステップ", "脚を交差させてリズムを運ぶダンスステップ"),
    "rock_step": ("ロックステップ", "前後の踏み込みでタメを作るリズムステップ"),
    "quarter_turn": ("クォーターターン", "90度ターンでカメラへ向きを変える転換ムーブ"),
    "half_turn": ("ハーフターン", "180度ターンで大きくシルエットを変える回転"),
    "jump_pulse": ("ジャンプパルス", "予備沈み込みから軽やかに跳ねるサビ向けアクセント"),
    "chorus_open": ("コーラスオープン", "両腕を大きく開いてサビの高揚感を演出"),
    "chorus_pump": ("コーラスパンプ", "力強い拳のパンプでビートを煽るサビ主力ムーブ"),
    "power_v": ("パワーVポーズ", "両腕をV字に掲げるダイナミックなキメポーズ"),
    "diagonal_reach": ("ダイアゴナルリーチ", "斜め上へ手を伸ばす広がりのあるフレーズ"),
    "finish_pose": ("フィニッシュポーズ", "セクション末尾を綺麗に締める決めポーズ"),
    "camera_point": ("カメラポイント", "カメラの向こうの視聴者を指差すファンサ"),
    "wink_wave": ("ウインクウェーブ", "片手を可愛く振るアイドル定番フレーズ"),
    "double_wave": ("ダブルウェーブ", "両手を大きく振って会場全体を巻き込む動き"),
    "heart_offer": ("ハートオファー", "胸元から前へ想いを差し出すアイドルジェスチャ"),
    "hand_on_heart": ("ハンドオンハート", "胸に手を当てて感情を込める歌唱ポーズ"),
    "listen_headphones": ("ヘッドホンリスン", "ヘッドホンに手を添えて音に乗るキメ動作"),
    "mic_sing": ("マイクシング", "マイクを握って情感たっぷりに歌い上げる動き"),
    "peace_sign": ("ピースサイン", "首かしげとピースで魅せる王道カメラアピール"),
    "finger_point_up": ("フィンガーアップ", "人差し指を天へ突き上げる高揚アクセント"),
    "palm_present": ("パームプレゼント", "手のひらを差し出して視線を誘導する所作"),
    "small_clap": ("スモールクラップ", "拍に合わせて可愛く手拍子するリズム動作"),
    "bow": ("お辞儀", "丁寧なお辞儀で感謝を伝えるアウトロ・挨拶動作"),
    "shy_sway": ("シャイスウェイ", "少し照れた雰囲気で小さく揺れる可愛い表現"),
    "salute": ("サリュート", "キレのある敬礼でアクセントを作るアイドルポーズ"),
    "ribbon_wave": ("リボンウェーブ", "リボンを描くように腕を大きく波打たせる動き"),
    "outro_thanks": ("アウトロサンクス", "曲の終わりに温かく手を添える締めジェスチャ"),
    "mc_hype": ("MCハイプジャンプ", "タメから跳躍して盛り上げるライブハイプ動作"),
}

_STYLE_ALIASES: dict[str, set[str]] = {
    "rhythm": {"rhythm", "groove", "step"},
    "dynamic": {"dynamic", "chorus", "energy", "high"},
    "idol": {"idol", "cute", "appeal", "vocal"},
    "clip": {"clip", "bvh", "gltf", "bank", "external"},
}

_MAX_VOLUME_SHAFTS = 16
_MAX_SCAN_CLIPS = 64


# ---------------------------------------------------------------------------
# BeatGrid & Musical-Time Helpers
# ---------------------------------------------------------------------------


def _build_beat_grid(doc: dict[str, Any], scene_path: str | Path | None = None) -> BeatGrid:
    fps = doc.get("fps", 30)
    audio_offset = (doc.get("audio") or {}).get("offsetSeconds", 0)
    tempo = (doc.get("timeline") or {}).get("tempo") or {}
    beat_times = None
    if "file" in tempo and scene_path is not None:
        beat_file = Path(scene_path).resolve().parent / tempo["file"]
        if beat_file.is_file():
            raw = read_json(beat_file)
            beat_times = raw["beats"] if isinstance(raw, dict) else raw
    clean_tempo = {k: v for k, v in tempo.items() if k != "file"}
    return BeatGrid(clean_tempo, fps, audio_offset, beat_times)


def _frame_to_beat(grid: BeatGrid, frame: int) -> Fraction:
    return grid.beat(Fraction(int(frame)) / grid.fps)


def _beat_to_seconds(grid: BeatGrid, beat: Fraction | float | int) -> Fraction:
    b = beat if isinstance(beat, Fraction) else rational(beat)
    idx = max(0, bisect_right(grid.positions, b) - 1)
    return grid.seconds[idx] + (b - grid.positions[idx]) * grid.periods[idx]


def _beat_to_frame(
    grid: BeatGrid,
    beat: Fraction | float | int,
    *,
    min_frame: int = 0,
    max_frame: int | None = None,
) -> int:
    frame = int(round(_beat_to_seconds(grid, beat) * grid.fps))
    if frame < min_frame:
        frame = min_frame
    if max_frame is not None and frame > max_frame:
        frame = max_frame
    return frame


def _snap_frame_to_beat(
    grid: BeatGrid,
    frame: int,
    *,
    max_frame: int | None = None,
    subdivision: int = 1,
) -> int:
    sub = max(1, int(subdivision))
    beat = _frame_to_beat(grid, frame)
    snapped_beat = Fraction(int(round(float(beat) * sub)), sub)
    return _beat_to_frame(grid, snapped_beat, min_frame=0, max_frame=max_frame)


def _format_bar_beat(grid: BeatGrid, beat_pos: Fraction) -> str | int:
    """絶対0始まり拍を BeatGrid.position() 互換の 'bar:beat' 文字列へ整形する。"""
    if beat_pos < 0:
        return _beat_to_frame(grid, beat_pos, min_frame=0)
    bar_len = int(grid.bar)
    # 1/16拍精度に丸めて不要な巨大分母を避ける
    quant = Fraction(int(round(float(beat_pos) * 16)), 16)
    if quant < 0:
        quant = Fraction(0)
    whole_beats = int(quant)
    frac = quant - whole_beats
    bar_idx = whole_beats // bar_len + 1
    beat_in_bar = whole_beats % bar_len + 1
    if frac == 0:
        return f"{bar_idx}:{beat_in_bar}"
    return f"{bar_idx}:{beat_in_bar}+{frac.numerator}/{frac.denominator}"


def _format_relative_bar_beat(offset_beats: float, beats_per_bar: int) -> str:
    bar_len = max(1, int(beats_per_bar))
    quant = max(0.0, round(float(offset_beats), 4))
    bars = int(quant // bar_len)
    rem = round(quant - bars * bar_len, 4)
    if rem.is_integer():
        return f"{bars}:{int(rem)}"
    return f"{bars}:{rem:g}"


def _parse_time_to_frame(grid: BeatGrid, t_val: int | str) -> int:
    if isinstance(t_val, int) and not isinstance(t_val, bool):
        return t_val
    return int(round(grid.time(t_val) * grid.fps))


def _parse_time_to_beat(grid: BeatGrid, t_val: int | str) -> Fraction:
    return grid.beat(grid.time(t_val))


# ---------------------------------------------------------------------------
# RFC6902 Patch Application & Schema Validation Helpers
# ---------------------------------------------------------------------------


def apply_rfc6902_patch(
    doc: dict[str, Any], operations: list[dict[str, Any]]
) -> dict[str, Any]:
    """RFC6902 パッチ配列 (add / replace / remove) をディープコピーへ適用して返す。"""
    require(isinstance(operations, list), "$.patch", "差分配列が必要です")
    out = copy.deepcopy(doc)
    for op in operations:
        require(
            isinstance(op, dict) and op.get("op") in {"add", "replace", "remove"},
            "$.patch",
            "add・replace・remove の差分が必要です",
        )
        path = tokens(op.get("path"))
        require(bool(path), "$.patch.path", "ルート全体は置換できません")
        parent: Any = out
        for key in path[:-1]:
            if isinstance(parent, list):
                require(
                    re.fullmatch(r"0|[1-9]\d*", key) is not None,
                    "$.patch.path",
                    f"配列添字が不正です: {key}",
                )
                parent = parent[int(key)]
            else:
                require(
                    isinstance(parent, dict) and key in parent,
                    "$.patch.path",
                    f"親パスが存在しません: {op.get('path')}",
                )
                parent = parent[key]
        leaf = path[-1]
        kind = op["op"]
        if isinstance(parent, list):
            if kind == "add" and leaf == "-":
                require("value" in op, "$.patch.value", "値が必要です")
                parent.append(copy.deepcopy(op["value"]))
                continue
            require(
                re.fullmatch(r"0|[1-9]\d*", leaf) is not None,
                "$.patch.path",
                f"配列添字が不正です: {leaf}",
            )
            idx = int(leaf)
            if kind == "remove":
                require(0 <= idx < len(parent), "$.patch.path", "配列添字が範囲外です")
                del parent[idx]
            elif kind == "add":
                require(0 <= idx <= len(parent), "$.patch.path", "配列添字が範囲外です")
                require("value" in op, "$.patch.value", "値が必要です")
                parent.insert(idx, copy.deepcopy(op["value"]))
            else:
                require(0 <= idx < len(parent), "$.patch.path", "配列添字が範囲外です")
                require("value" in op, "$.patch.value", "値が必要です")
                parent[idx] = copy.deepcopy(op["value"])
        else:
            require(isinstance(parent, dict), "$.patch.path", "オブジェクトが必要です")
            if kind == "remove":
                require(leaf in parent, "$.patch.path", f"削除対象がありません: {leaf}")
                del parent[leaf]
            elif kind == "replace":
                require(leaf in parent, "$.patch.path", f"置換対象がありません: {leaf}")
                require("value" in op, "$.patch.value", "値が必要です")
                parent[leaf] = copy.deepcopy(op["value"])
            else:
                require("value" in op, "$.patch.value", "値が必要です")
                parent[leaf] = copy.deepcopy(op["value"])
    json.dumps(out, allow_nan=False)
    return out


def validate_scene_doc(doc: dict[str, Any]) -> None:
    """scene.schema.json および volume 追加制約でシーン文書を厳密検証する。"""
    err = next(scene_validator().iter_errors(doc), None)
    require(
        err is None,
        err.json_path if err else "$",
        err.message if err else "",
    )
    if "volume" in doc:
        validate_volume(doc["volume"])


def _choreo_validator() -> Draft202012Validator:
    schema = read_json(Path(__file__).with_name("choreo.schema.json"))
    return Draft202012Validator(schema)


def _validate_choreo_doc(doc: dict[str, Any]) -> None:
    err = next(_choreo_validator().iter_errors(doc), None)
    require(
        err is None,
        err.json_path if err else "$",
        err.message if err else "",
    )


def _unique_id(prefix: str, existing: set[str]) -> str:
    if prefix not in existing:
        existing.add(prefix)
        return prefix
    i = 2
    while f"{prefix}_{i}" in existing:
        i += 1
    ident = f"{prefix}_{i}"
    existing.add(ident)
    return ident


def _safe_float(value: Any, *, name: str) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value)),
        name,
        f"有限な数値が必要です: {value!r}",
    )
    return float(value)


def _validate_interval(doc: dict[str, Any], start_frame: int, end_frame: int) -> tuple[int, int, int]:
    require(
        type(start_frame) is int and type(end_frame) is int,
        "$.palette.interval",
        "start_frame / end_frame は整数で指定してください",
    )
    frames = max(1, int(doc.get("frames", max(end_frame, 1))))
    require(
        0 <= start_frame < end_frame <= frames,
        "$.palette.interval",
        f"有効なフレーム区間が必要です (0 <= {start_frame} < {end_frame} <= {frames})",
    )
    return start_frame, end_frame, frames


# ---------------------------------------------------------------------------
# 1. Dance Phrase Candidate & Swap Patch Generator
# ---------------------------------------------------------------------------


def _move_energy(recipe: dict[str, Any]) -> float:
    raw = (
        recipe["sway"] * 4.5
        + recipe["bounce"] * 8.0
        + recipe["leg"] / 40.0
        + recipe["arm"] / 115.0
        + recipe["twist"] / 40.0
    ) / 3.4
    return round(max(0.1, min(1.0, raw)), 3)


def _discover_bank_clips(
    doc: dict[str, Any], scene_path: str | Path | None
) -> list[dict[str, Any]]:
    discovered: dict[str, dict[str, Any]] = {}

    # 1. Existing clips already referenced in doc nodes
    for node_spec in (doc.get("nodes") or {}).values():
        if not isinstance(node_spec, dict):
            continue
        for clip in node_spec.get("clips") or []:
            if not isinstance(clip, dict):
                continue
            rel = clip.get("bvh") or clip.get("gltf")
            if isinstance(rel, str) and rel and rel not in discovered:
                stem = Path(rel).stem
                discovered[rel] = {
                    "id": f"clip:{rel}",
                    "label": stem.replace("_", " ").title(),
                    "energy": 0.65,
                    "style": "clip",
                    "durationBeats": 4,
                    "description": f"シーン既存モーションクリップ ({rel})",
                    "sourceKind": "clip",
                    "clipPath": rel,
                    "clipFormat": "bvh" if "bvh" in clip else "gltf",
                }

    # 2. Scan scene directory (and standard subdirs) for bank .bvh / library JSON
    if scene_path is not None:
        base_dir = Path(scene_path).resolve().parent
        if base_dir.is_dir():
            for lib_name in ("motion_library.json", "clip_library.json"):
                lib_file = base_dir / lib_name
                if lib_file.is_file():
                    try:
                        lib_doc = read_json(lib_file)
                    except Exception:
                        lib_doc = None
                    if isinstance(lib_doc, dict):
                        for entry in lib_doc.get("phrases") or lib_doc.get("clips") or []:
                            if not isinstance(entry, dict):
                                continue
                            rel = entry.get("file") or entry.get("bvh") or entry.get("path")
                            if not isinstance(rel, str) or not rel:
                                continue
                            rel_posix = Path(rel).as_posix()
                            if rel_posix in discovered:
                                continue
                            tags = entry.get("tags") or []
                            style_val = str(tags[0]) if tags else "clip"
                            energy_val = float(entry.get("energy", 0.65))
                            beats_val = int(entry.get("beats", 4))
                            discovered[rel_posix] = {
                                "id": f"clip:{rel_posix}",
                                "label": str(entry.get("id") or Path(rel_posix).stem),
                                "energy": round(max(0.0, min(1.0, energy_val)), 3),
                                "style": style_val,
                                "durationBeats": max(1, beats_val),
                                "description": f"バンク登録モーション ({rel_posix})",
                                "sourceKind": "clip",
                                "clipPath": rel_posix,
                                "clipFormat": "bvh" if rel_posix.lower().endswith(".bvh") else "gltf",
                            }

            scan_dirs = [base_dir] + [
                base_dir / sub
                for sub in ("clips", "motions", "bvh", "bank")
                if (base_dir / sub).is_dir()
            ]
            found_files: list[Path] = []
            for d in scan_dirs:
                found_files.extend(sorted(d.glob("*.bvh")))
            for bvh_path in found_files[:_MAX_SCAN_CLIPS]:
                rel_posix = bvh_path.relative_to(base_dir).as_posix()
                if rel_posix not in discovered:
                    discovered[rel_posix] = {
                        "id": f"clip:{rel_posix}",
                        "label": bvh_path.stem.replace("_", " ").title(),
                        "energy": 0.65,
                        "style": "clip",
                        "durationBeats": 4,
                        "description": f"バンクBVHクリップ ({rel_posix})",
                        "sourceKind": "clip",
                        "clipPath": rel_posix,
                        "clipFormat": "bvh",
                    }

    return [discovered[k] for k in sorted(discovered)]


def _matches_style(candidate_style: str, requested_style: str | None) -> bool:
    if requested_style is None or not str(requested_style).strip():
        return True
    req = str(requested_style).strip().lower()
    if req == "all":
        return True
    c_style = candidate_style.lower()
    if c_style == req:
        return True
    for canonical, aliases in _STYLE_ALIASES.items():
        if req in aliases and (c_style == canonical or c_style in aliases):
            return True
    return False


def list_dance_candidates(
    doc: dict[str, Any],
    start_frame: int,
    end_frame: int,
    *,
    style: str | None = None,
    scene_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """move_library.MOVES とシーン周辺バンククリップからダンス候補一覧を返す。"""
    start_f, end_f, _ = _validate_interval(doc, start_frame, end_frame)
    grid = _build_beat_grid(doc, scene_path)
    interval_beats = max(0.25, float(_frame_to_beat(grid, end_f) - _frame_to_beat(grid, start_f)))

    candidates: list[dict[str, Any]] = []
    for name, recipe in MOVES.items():
        cat = str(recipe.get("category", "rhythm"))
        if not _matches_style(cat, style):
            continue
        label, desc = _MOVE_META.get(
            name, (name.replace("_", " ").title(), f"自前ダンス語彙 ({cat})")
        )
        dur_beats = int(recipe.get("beats", 4))
        energy = _move_energy(recipe)
        candidates.append(
            {
                "id": f"move:{name}",
                "moveName": name,
                "label": label,
                "energy": energy,
                "style": cat,
                "durationBeats": dur_beats,
                "description": desc,
                "sourceKind": "move",
                "fitsInterval": interval_beats >= dur_beats * 0.5,
            }
        )

    for clip_cand in _discover_bank_clips(doc, scene_path):
        if _matches_style(clip_cand["style"], style) or _matches_style("clip", style):
            clip_cand["fitsInterval"] = interval_beats >= clip_cand["durationBeats"] * 0.5
            candidates.append(clip_cand)

    candidates.sort(
        key=lambda c: (
            0 if c["fitsInterval"] else 1,
            0 if c["sourceKind"] == "move" else 1,
            abs(c["durationBeats"] - interval_beats),
            -c["energy"],
            c["id"],
        )
    )
    return candidates


def _resolve_candidate(candidate_id: str) -> tuple[str, str]:
    require(
        isinstance(candidate_id, str) and bool(candidate_id.strip()),
        "$.palette.candidateId",
        "candidate_id を指定してください",
    )
    cid = candidate_id.strip()
    if cid.startswith("move:"):
        name = cid[len("move:") :]
        require(name in MOVES, "$.palette.candidateId", f"未登録のムーブです: {name}")
        return "move", name
    if cid.startswith("clip:"):
        rel = cid[len("clip:") :]
        require(bool(rel), "$.palette.candidateId", "クリップパスが空です")
        return "clip", rel
    if cid in MOVES:
        return "move", cid
    if cid.lower().endswith((".bvh", ".gltf", ".glb")):
        return "clip", cid
    raise SceneError("$.palette.candidateId", f"未対応のダンス候補IDです: {candidate_id}")


def _build_proposed_choreo_swap(
    choreo_doc: dict[str, Any],
    *,
    start_frame: int,
    end_frame: int,
    kind: str,
    target_ref: str,
    blend_frames: int,
    grid: BeatGrid,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """外部 .choreo 文書の非破壊コピー上で区間差し替えを行い、差分パッチも返す。"""
    after = copy.deepcopy(choreo_doc)
    sources = after.setdefault("sources", {})
    existing_ids = set(sources.keys())

    if kind == "move":
        src_id = _unique_id(f"palette_{target_ref}", existing_ids)
        interval_beats = max(
            0.25,
            round(float(_frame_to_beat(grid, end_frame) - _frame_to_beat(grid, start_frame)), 4),
        )
        sources[src_id] = {
            "authored": {"move": target_ref, "intensity": 0.8},
            "beats": interval_beats,
        }
    else:
        stem = re.sub(r"[^A-Za-z0-9_]+", "_", Path(target_ref).stem) or "clip"
        src_id = _unique_id(f"palette_{stem}", existing_ids)
        sources[src_id] = {"file": target_ref}

    new_base: list[dict[str, Any]] = []
    for seg in after.get("base") or []:
        s_f = _parse_time_to_frame(grid, seg["start"])
        e_f = _parse_time_to_frame(grid, seg["end"])
        if e_f <= start_frame or s_f >= end_frame:
            new_base.append(seg)
            continue
        if s_f < start_frame:
            pre = copy.deepcopy(seg)
            pre["end"] = start_frame
            new_base.append(pre)
        if e_f > end_frame:
            post = copy.deepcopy(seg)
            post["start"] = end_frame
            if blend_frames > 0:
                post["fadeFrames"] = min(blend_frames, max(1, (e_f - end_frame) // 2))
            new_base.append(post)

    inserted: dict[str, Any] = {
        "source": src_id,
        "start": start_frame,
        "end": end_frame,
    }
    if blend_frames > 0:
        inserted["fadeFrames"] = min(blend_frames, max(1, (end_frame - start_frame) // 2))
    new_base.append(inserted)
    new_base.sort(key=lambda s: (_parse_time_to_frame(grid, s["start"]), _parse_time_to_frame(grid, s["end"])))
    after["base"] = new_base
    _validate_choreo_doc(after)
    return after, difference(choreo_doc, after)


def _advance_post_clip_continuity(
    clip: dict[str, Any],
    *,
    orig_start: int,
    new_start: int,
    fps: float,
    anchor_converge: bool,
) -> dict[str, Any]:
    """区間後の継続クリップが先頭へ巻き戻らないよう位相オフセットを前進させる。"""
    post = copy.deepcopy(clip)
    post["start"] = new_start
    if not anchor_converge or new_start <= orig_start:
        return post
    delta_frames = new_start - orig_start
    speed = float(post.get("speed", 1.0))
    if "gltf" in post and "motionFile" not in post:
        base_offset = float(post.get("offsetSeconds", 0.0))
        post["offsetSeconds"] = round(base_offset + (delta_frames / max(1.0, fps)) * speed, 6)
    elif "bvh" in post or "motionFile" in post:
        if "firstFrame" in post:
            first_f = int(post["firstFrame"])
            last_f = post.get("lastFrame")
            shifted = first_f + max(0, int(round(delta_frames * speed)))
            if isinstance(last_f, int) and shifted >= last_f:
                span = max(1, last_f - first_f)
                shifted = first_f + ((shifted - first_f) % span)
            post["firstFrame"] = max(1, shifted)
    return post


def build_dance_swap_patch(
    scene_path: str | Path | None,
    doc: dict[str, Any],
    *,
    node: str,
    start_frame: int,
    end_frame: int,
    candidate_id: str,
    blend_frames: int = 8,
    anchor_converge: bool = True,
) -> dict[str, Any]:
    """指定ノードの [start_frame, end_frame] にダンスフレーズを差し替える RFC6902 パッチを生成する。

    - 外部 .choreo を参照するノードでは外部ファイルを直接書き換えず、読み取り専用保護エラーと
      派生 .choreo 用パッチ案 (proposedChoreoPatch) を返す。
    - clips ベースノードでは前後区間を分割し、区間後クリップの位相を進めて連続性を維持する。
    """
    start_f, end_f, _ = _validate_interval(doc, start_frame, end_frame)
    require(
        isinstance(blend_frames, int) and not isinstance(blend_frames, bool) and blend_frames >= 0,
        "$.palette.blendFrames",
        "blend_frames は 0 以上の整数で指定してください",
    )
    nodes = doc.get("nodes") or {}
    require(node in nodes and isinstance(nodes[node], dict), "$.palette.node", f"ノード {node} が見つかりません")
    node_spec = nodes[node]
    require("model" in node_spec, "$.palette.node", f"ノード {node} はモデルノードではありません")

    kind, target_ref = _resolve_candidate(candidate_id)
    grid = _build_beat_grid(doc, scene_path)
    fps = float(doc.get("fps", 30))
    effective_blend = min(blend_frames, max(0, (end_f - start_f) // 2))

    # 外部 .choreo 読み取り専用保護 (scene.py は choreo と clips の併用も禁止)
    if "choreo" in node_spec:
        choreo_rel = node_spec["choreo"]
        proposed_patch: list[dict[str, Any]] | None = None
        proposed_doc: dict[str, Any] | None = None
        if scene_path is not None:
            choreo_path = Path(scene_path).resolve().parent / choreo_rel
            if choreo_path.is_file():
                try:
                    raw_choreo = read_json(choreo_path)
                    proposed_doc, proposed_patch = _build_proposed_choreo_swap(
                        raw_choreo,
                        start_frame=start_f,
                        end_frame=end_f,
                        kind=kind,
                        target_ref=target_ref,
                        blend_frames=effective_blend,
                        grid=grid,
                    )
                except Exception:
                    proposed_patch = None
                    proposed_doc = None
        return {
            "ok": False,
            "code": "external_choreo_readonly",
            "node": node,
            "choreoFile": choreo_rel,
            "interval": [start_f, end_f],
            "candidateId": candidate_id,
            "blendFrames": effective_blend,
            "anchorConverge": bool(anchor_converge),
            "error": (
                f"ノード '{node}' は外部振付ファイル '{choreo_rel}' を参照しているため、"
                "読み取り専用保護によりシーン直接パッチでは書き換えできません。"
            ),
            "actionableHint": (
                "元の .choreo を保護したまま、提案された proposedChoreoDoc を別名 .choreo へ保存するか、"
                "`cpu-render score compile` で再コンパイルしてください。"
            ),
            "patch": [],
            "proposedChoreoPatch": proposed_patch,
            "proposedChoreoDoc": proposed_doc,
        }

    # move:* 候補で clips が既にあるノードは scene.py 上 choreo + clips 併用不可
    if kind == "move":
        derived_name = f"{node}_palette_{target_ref}.choreo"
        interval_beats = max(
            0.25,
            round(float(_frame_to_beat(grid, end_f) - _frame_to_beat(grid, start_f)), 4),
        )
        proposed_choreo = {
            "version": 1,
            "sources": {
                f"palette_{target_ref}": {
                    "authored": {"move": target_ref, "intensity": 0.8},
                    "beats": interval_beats,
                }
            },
            "base": [
                {
                    "source": f"palette_{target_ref}",
                    "start": start_f,
                    "end": end_f,
                    **({"fadeFrames": effective_blend} if effective_blend > 0 else {}),
                }
            ],
        }
        _validate_choreo_doc(proposed_choreo)
        if node_spec.get("clips"):
            return {
                "ok": False,
                "code": "choreo_clips_conflict",
                "node": node,
                "interval": [start_f, end_f],
                "candidateId": candidate_id,
                "blendFrames": effective_blend,
                "anchorConverge": bool(anchor_converge),
                "error": (
                    f"ノード '{node}' は clips 配列を使用しており、自前ムーブ '{target_ref}' 用の "
                    "choreo 指定とは併用できません。"
                ),
                "actionableHint": (
                    "clips ノードでは clip:<path> (.bvh/.gltf) 候補を選択するか、"
                    "proposedChoreoDoc を外部 .choreo として書き出して切り替えてください。"
                ),
                "patch": [],
                "proposedChoreoDoc": proposed_choreo,
            }
        ops = [{"op": "add", "path": address(["nodes", node, "choreo"]), "value": derived_name}]
        patched = apply_rfc6902_patch(doc, ops)
        validate_scene_doc(patched)
        return {
            "ok": True,
            "mode": "choreo_bind",
            "node": node,
            "interval": [start_f, end_f],
            "candidateId": candidate_id,
            "blendFrames": effective_blend,
            "anchorConverge": bool(anchor_converge),
            "choreoFile": derived_name,
            "choreoDoc": proposed_choreo,
            "patch": ops,
        }

    # clip:* 候補 -> /nodes/<node>/clips の区間差し替え (前後分割＋継続位相維持)
    is_bvh = target_ref.lower().endswith(".bvh")
    new_clip: dict[str, Any] = {
        "start": start_f,
        "end": end_f,
        "loop": True,
        "speed": 1.0,
    }
    if is_bvh:
        new_clip["bvh"] = target_ref
        new_clip["preset"] = "auto"
    else:
        new_clip["gltf"] = target_ref

    existing_clips = list(node_spec.get("clips") or [])
    rebuilt_clips: list[dict[str, Any]] = []
    preserved_post = False
    for clip in existing_clips:
        c_start = int(clip["start"])
        c_end = int(clip["end"])
        if c_end <= start_f:
            rebuilt_clips.append(copy.deepcopy(clip))
        elif c_start >= end_f:
            rebuilt_clips.append(copy.deepcopy(clip))
            preserved_post = True
        else:
            if c_start < start_f:
                pre = copy.deepcopy(clip)
                pre["end"] = start_f
                rebuilt_clips.append(pre)
            if c_end > end_f:
                post = _advance_post_clip_continuity(
                    clip,
                    orig_start=c_start,
                    new_start=end_f,
                    fps=fps,
                    anchor_converge=anchor_converge,
                )
                rebuilt_clips.append(post)
                preserved_post = True

    rebuilt_clips.append(new_clip)
    rebuilt_clips.sort(key=lambda c: (int(c["start"]), int(c["end"])))

    clips_path = address(["nodes", node, "clips"])
    if "clips" in node_spec:
        ops = [{"op": "replace", "path": clips_path, "value": rebuilt_clips}]
    else:
        ops = [{"op": "add", "path": clips_path, "value": rebuilt_clips}]

    patched = apply_rfc6902_patch(doc, ops)
    validate_scene_doc(patched)
    return {
        "ok": True,
        "mode": "clips_swap",
        "node": node,
        "interval": [start_f, end_f],
        "candidateId": candidate_id,
        "blendFrames": effective_blend,
        "anchorConverge": bool(anchor_converge),
        "preservedPostContinuity": preserved_post,
        "clipCount": len(rebuilt_clips),
        "patch": ops,
    }


def evaluate_dance_interval_qa(
    scene_path: str | Path | None,
    doc: dict[str, Any],
    start_frame: int,
    end_frame: int,
    *,
    frames_rgb: list[tuple[int, Any]] | None = None,
) -> dict[str, Any]:
    """dance_qa.MotionReview と区間解析を組み合わせた軽量バッジ向けQAサマリーを返す。"""
    start_f, end_f, _ = _validate_interval(doc, start_frame, end_frame)
    grid = _build_beat_grid(doc, scene_path)

    duration_frames = end_f - start_f
    start_beat = _frame_to_beat(grid, start_f)
    end_beat = _frame_to_beat(grid, end_f)
    duration_beats = round(float(end_beat - start_beat), 4)

    snapped_start = _snap_frame_to_beat(grid, start_f)
    snapped_end = _snap_frame_to_beat(grid, end_f)
    beat_err = max(abs(start_f - snapped_start), abs(end_f - snapped_end))

    warnings: list[dict[str, Any]] = []
    shots = doc.get("shots") or []
    review = MotionReview(shots, [])
    cuts_in_interval = sorted(c for c in review.cuts if start_f < c < end_f)

    if frames_rgb:
        for f_idx, rgb in sorted(frames_rgb, key=lambda pair: pair[0]):
            if start_f <= f_idx < end_f:
                review.inspect(f_idx, rgb)
        for finding in review.findings:
            warnings.append(
                {
                    "code": finding["kind"],
                    "severity": "error" if finding["severity"] == "error" else "warning",
                    "frame": finding["frame"],
                    "message": (
                        f"未宣言の黒フレーム検出 (frame {finding['frame']})"
                        if finding["kind"] == "unexpected_black"
                        else f"急な輝度変化 (frame {finding['frame']}, Δ={finding.get('max_luma_change')})"
                    ),
                }
            )

    if beat_err > 2:
        warnings.append(
            {
                "code": "beat_misaligned",
                "severity": "warning",
                "frame": start_f,
                "message": f"区間端がビートグリッドから最大 {beat_err} フレームずれています",
            }
        )

    clip_gaps = 0
    clip_overlaps = 0
    for node_name, node_spec in (doc.get("nodes") or {}).items():
        if not isinstance(node_spec, dict) or "model" not in node_spec:
            continue
        clips = sorted(
            [c for c in (node_spec.get("clips") or []) if c["end"] > start_f and c["start"] < end_f],
            key=lambda c: (int(c["start"]), int(c["end"])),
        )
        for i, c in enumerate(clips):
            spd = float(c.get("speed", 1.0))
            if spd < 0.5 or spd > 2.0:
                warnings.append(
                    {
                        "code": "extreme_clip_speed",
                        "severity": "warning",
                        "frame": max(start_f, int(c["start"])),
                        "message": f"ノード '{node_name}' のクリップ速度が極端です (speed={spd})",
                    }
                )
            if i > 0:
                prev_end = int(clips[i - 1]["end"])
                cur_start = int(c["start"])
                if cur_start > prev_end:
                    clip_gaps += 1
                    warnings.append(
                        {
                            "code": "clip_gap",
                            "severity": "warning",
                            "frame": prev_end,
                            "message": f"ノード '{node_name}' にクリップ空白区間があります ({prev_end}..{cur_start})",
                        }
                    )
                elif cur_start < prev_end:
                    clip_overlaps += 1
                    warnings.append(
                        {
                            "code": "clip_overlap",
                            "severity": "warning",
                            "frame": cur_start,
                            "message": f"ノード '{node_name}' のクリップが重複しています ({cur_start}..{prev_end})",
                        }
                    )

        if "choreo" in node_spec and scene_path is not None:
            choreo_path = Path(scene_path).resolve().parent / node_spec["choreo"]
            if choreo_path.is_file():
                try:
                    cdoc = read_json(choreo_path)
                    segs = cdoc.get("base") or []
                    for seg in segs:
                        sf = _parse_time_to_frame(grid, seg["start"])
                        ef = _parse_time_to_frame(grid, seg["end"])
                        if ef <= start_f or sf >= end_f:
                            continue
                        if ef - sf < 6:
                            warnings.append(
                                {
                                    "code": "short_choreo_segment",
                                    "severity": "warning",
                                    "frame": sf,
                                    "message": f"振付セグメントが短すぎます ({ef - sf}f)",
                                }
                            )
                except Exception:
                    warnings.append(
                        {
                            "code": "choreo_unreadable",
                            "severity": "error",
                            "frame": start_f,
                            "message": f"外部振付ファイル '{node_spec['choreo']}' を読み込めません",
                        }
                    )

    has_error = any(w["severity"] == "error" for w in warnings)
    has_warn = any(w["severity"] == "warning" for w in warnings)
    badge = "error" if has_error else ("warn" if has_warn else "pass")
    return {
        "ok": not has_error,
        "badge": badge,
        "interval": [start_f, end_f],
        "warnings": warnings,
        "metrics": {
            "durationFrames": duration_frames,
            "durationBeats": duration_beats,
            "beatAlignmentErrorFrames": beat_err,
            "cutsInInterval": len(cuts_in_interval),
            "clipGaps": clip_gaps,
            "clipOverlaps": clip_overlaps,
            "reviewFindings": len(review.findings),
        },
    }


# ---------------------------------------------------------------------------
# 2. Beat-Synced Stage FX & Volume Preset Dropper
# ---------------------------------------------------------------------------

_FX_PRESETS: list[dict[str, Any]] = [
    {
        "id": "chorus_laser_burst",
        "label": "サビ・レーザーバースト",
        "category": "chorus",
        "description": "交差するボリュメトリック光束とスパーク粒子、拍同期パルス光を同時投入",
        "targets": ["volume", "stageEffects", "lights", "timeline.tracks"],
        "defaultIntensity": 1.0,
    },
    {
        "id": "strobe_drop",
        "label": "ストロボ・ドロップ",
        "category": "drop",
        "description": "半拍ストロボ変調スポットライトと衝撃スパークでドロップを強調",
        "targets": ["lights", "stageEffects", "timeline.tracks"],
        "defaultIntensity": 1.0,
    },
    {
        "id": "soft_stage_fog",
        "label": "ソフト・ステージフォグ",
        "category": "atmosphere",
        "description": "柔らかなステージ霧と漂う光粒子、滑らかな濃度イージングを追加",
        "targets": ["volume", "stageEffects", "timeline.tracks"],
        "defaultIntensity": 1.0,
    },
    {
        "id": "neon_pulse",
        "label": "ネオン・ビートパルス",
        "category": "rhythm",
        "description": "シアン＆マゼンタの拍同期パルスライトと浮遊ネオン粒子を配置",
        "targets": ["lights", "stageEffects", "timeline.tracks"],
        "defaultIntensity": 1.0,
    },
    {
        "id": "spotlight_sweep",
        "label": "スポットライト・スイープ",
        "category": "drama",
        "description": "ステージ左右を掃引する頭上スポットライトとボリュメトリック光束",
        "targets": ["lights", "volume", "timeline.tracks"],
        "defaultIntensity": 1.0,
    },
]
_FX_PRESET_MAP: dict[str, dict[str, Any]] = {p["id"]: p for p in _FX_PRESETS}


def list_fx_presets() -> list[dict[str, Any]]:
    """ビート同期ステージ特効・ボリュメトリックのプリセット一覧を返す。"""
    return copy.deepcopy(_FX_PRESETS)


def _merge_scalar_track_keys(
    existing_keys: list[dict[str, Any]],
    new_keys: list[dict[str, Any]],
    grid: BeatGrid,
    start_f: int,
    end_f: int,
) -> list[dict[str, Any]]:
    """既存トラックの区間外キーを保持しつつ新規キーを昇順マージする。"""
    kept = [
        copy.deepcopy(k)
        for k in existing_keys
        if not (start_f <= _parse_time_to_frame(grid, k["t"]) <= end_f)
    ]
    combined = kept + copy.deepcopy(new_keys)
    by_time: dict[Fraction, dict[str, Any]] = {}
    for k in combined:
        t_sec = grid.time(k["t"])
        by_time[t_sec] = k
    return [by_time[t] for t in sorted(by_time)]


def _append_tracks_ops(
    doc: dict[str, Any],
    new_tracks: list[dict[str, Any]],
    *,
    grid: BeatGrid,
    start_f: int,
    end_f: int,
) -> tuple[list[dict[str, Any]], int]:
    """既存 timeline.tracks の添字を絶対に壊さずにトラックを追加・マージする RFC6902 ops を組む。"""
    ops: list[dict[str, Any]] = []
    if not new_tracks:
        return ops, 0

    existing_timeline = doc.get("timeline")
    if existing_timeline is None:
        ops.append({"op": "add", "path": "/timeline", "value": {"tracks": new_tracks}})
        return ops, len(new_tracks)

    existing_tracks = list(existing_timeline.get("tracks") or [])
    target_to_idx = {
        t.get("target"): i
        for i, t in enumerate(existing_tracks)
        if isinstance(t, dict) and isinstance(t.get("target"), str)
    }

    append_idx = len(existing_tracks)
    added = 0
    for trk in new_tracks:
        tgt = trk["target"]
        if tgt in target_to_idx:
            idx = target_to_idx[tgt]
            cur = existing_tracks[idx]
            if "keys" in cur and "keys" in trk and "mod" not in trk:
                merged_keys = _merge_scalar_track_keys(
                    cur["keys"], trk["keys"], grid, start_f, end_f
                )
                ops.append(
                    {
                        "op": "replace",
                        "path": address(["timeline", "tracks", str(idx), "keys"]),
                        "value": merged_keys,
                    }
                )
                added += 1
            # 同一ターゲットへの重複 mod トラック追加は Timeline が禁止するためスキップ
            continue
        ops.append(
            {
                "op": "add",
                "path": address(["timeline", "tracks", str(append_idx)]),
                "value": trk,
            }
        )
        target_to_idx[tgt] = append_idx
        append_idx += 1
        added += 1
    return ops, added


def _append_lights_ops(
    doc: dict[str, Any], new_lights: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[int], list[str]]:
    ops: list[dict[str, Any]] = []
    if not new_lights:
        return ops, [], []
    existing_lights = list(doc.get("lights") or [])
    existing_ids = {
        str(l.get("id")) for l in existing_lights if isinstance(l, dict) and l.get("id")
    }
    require(
        len(existing_lights) + len(new_lights) <= MAX_LIGHTS,
        "$.lights",
        f"ライト総数が上限 {MAX_LIGHTS} を超えます",
    )

    indices: list[int] = []
    ids: list[str] = []
    prepared: list[dict[str, Any]] = []
    base_idx = len(existing_lights)
    for offset, spec in enumerate(new_lights):
        item = copy.deepcopy(spec)
        item["id"] = _unique_id(str(item.get("id", "fx_light")), existing_ids)
        prepared.append(item)
        indices.append(base_idx + offset)
        ids.append(item["id"])

    if "lights" not in doc:
        ops.append({"op": "add", "path": "/lights", "value": prepared})
    else:
        for idx, item in zip(indices, prepared):
            ops.append({"op": "add", "path": address(["lights", str(idx)]), "value": item})
    return ops, indices, ids


def _append_particles_ops(
    doc: dict[str, Any], new_particles: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[str]]:
    ops: list[dict[str, Any]] = []
    if not new_particles:
        return ops, []
    existing_fx = doc.get("stageEffects")
    existing_particles = list((existing_fx or {}).get("particles") or [])
    existing_ids = {
        str(p.get("id")) for p in existing_particles if isinstance(p, dict) and p.get("id")
    }
    prepared: list[dict[str, Any]] = []
    ids: list[str] = []
    for spec in new_particles:
        item = copy.deepcopy(spec)
        item["id"] = _unique_id(str(item.get("id", "fx_particles")), existing_ids)
        prepared.append(item)
        ids.append(item["id"])

    if existing_fx is None:
        ops.append({"op": "add", "path": "/stageEffects", "value": {"particles": prepared}})
    elif "particles" not in existing_fx:
        ops.append({"op": "add", "path": "/stageEffects/particles", "value": prepared})
    else:
        base_idx = len(existing_particles)
        for offset, item in enumerate(prepared):
            ops.append(
                {
                    "op": "add",
                    "path": address(["stageEffects", "particles", str(base_idx + offset)]),
                    "value": item,
                }
            )
    return ops, ids


def _merge_volume_ops(
    doc: dict[str, Any],
    *,
    default_bounds: list[list[float]],
    default_color: list[float],
    default_density: float,
    new_shafts: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    ops: list[dict[str, Any]] = []
    shafts = list(new_shafts or [])
    if "volume" not in doc:
        vol: dict[str, Any] = {
            "bounds": default_bounds,
            "color": default_color,
            "density": default_density,
        }
        if shafts:
            vol["shafts"] = shafts[:_MAX_VOLUME_SHAFTS]
        ops.append({"op": "add", "path": "/volume", "value": vol})
        return ops

    existing_vol = doc["volume"]
    if shafts:
        existing_shafts = list(existing_vol.get("shafts") or [])
        room = max(0, _MAX_VOLUME_SHAFTS - len(existing_shafts))
        to_add = shafts[:room]
        if to_add:
            if "shafts" not in existing_vol:
                ops.append({"op": "add", "path": "/volume/shafts", "value": to_add})
            else:
                base_idx = len(existing_shafts)
                for offset, sh in enumerate(to_add):
                    ops.append(
                        {
                            "op": "add",
                            "path": address(["volume", "shafts", str(base_idx + offset)]),
                            "value": sh,
                        }
                    )
    return ops


def build_fx_drop_patch(
    doc: dict[str, Any],
    *,
    preset_id: str,
    start_frame: int,
    end_frame: int,
    intensity: float = 1.0,
    snap_to_beat: bool = True,
) -> dict[str, Any]:
    """指定プリセットを BeatGrid にスナップして配置する RFC6902 パッチを生成する。"""
    require(
        preset_id in _FX_PRESET_MAP,
        "$.palette.presetId",
        f"未登録のFXプリセットです: {preset_id}",
    )
    start_f, end_f, frames = _validate_interval(doc, start_frame, end_frame)
    gain = _safe_float(intensity, name="$.palette.intensity")
    require(0.0 < gain <= 3.0, "$.palette.intensity", "intensity は (0, 3] の範囲で指定してください")

    grid = _build_beat_grid(doc)
    if snap_to_beat:
        snapped_start = _snap_frame_to_beat(grid, start_f, max_frame=max(0, frames - 1))
        snapped_end = _snap_frame_to_beat(grid, end_f, max_frame=frames)
        if snapped_end <= snapped_start:
            one_beat_after = _beat_to_frame(
                grid, _frame_to_beat(grid, snapped_start) + Fraction(1), max_frame=frames
            )
            snapped_end = max(snapped_start + 1, min(frames, one_beat_after))
            if snapped_end <= snapped_start:
                snapped_start = max(0, snapped_end - 1)
    else:
        snapped_start, snapped_end = start_f, end_f

    ops: list[dict[str, Any]] = []
    added_light_ids: list[str] = []
    added_particle_ids: list[str] = []
    new_tracks: list[dict[str, Any]] = []

    if preset_id == "chorus_laser_burst":
        vol_ops = _merge_volume_ops(
            doc,
            default_bounds=[[-5.0, 0.0, -5.0], [5.0, 5.0, 5.0]],
            default_color=[0.18, 0.72, 1.0],
            default_density=round(0.03 * gain, 4),
            new_shafts=[
                {
                    "start": [-3.2, 4.2, -2.5],
                    "end": [2.2, 0.2, 1.5],
                    "radius": 0.22,
                    "radiance": [round(0.25 * gain, 4), round(0.95 * gain, 4), round(1.2 * gain, 4)],
                    "surfaceStrength": 0.45,
                },
                {
                    "start": [3.2, 4.2, -2.5],
                    "end": [-2.2, 0.2, 1.5],
                    "radius": 0.22,
                    "radiance": [round(1.2 * gain, 4), round(0.25 * gain, 4), round(0.88 * gain, 4)],
                    "surfaceStrength": 0.45,
                },
            ],
        )
        ops.extend(vol_ops)
        l_ops, l_indices, l_ids = _append_lights_ops(
            doc,
            [
                {
                    "id": f"fx_laser_pulse_{snapped_start}",
                    "type": "point",
                    "position": [0.0, 3.2, -1.5],
                    "color": [0.35, 0.85, 1.0],
                    "intensity": round(0.8 * gain, 4),
                    "range": 12.0,
                }
            ],
        )
        ops.extend(l_ops)
        added_light_ids.extend(l_ids)
        p_ops, p_ids = _append_particles_ops(
            doc,
            [
                {
                    "id": f"fx_laser_sparks_{snapped_start}",
                    "count": max(24, min(400, int(round(120 * gain)))),
                    "seed": snapped_start,
                    "start": snapped_start,
                    "end": snapped_end,
                    "lifetime": 1.4,
                    "loop": True,
                    "origin": [0.0, 1.6, -1.2],
                    "area": [4.5, 2.2, 2.5],
                    "velocity": [0.0, 1.2, 0.3],
                    "spread": [1.4, 0.9, 0.8],
                    "gravity": [0.0, -0.6, 0.0],
                    "kind": "spark",
                    "size": 0.022,
                    "palette": [[0.2, 0.9, 1.0], [1.0, 0.3, 0.85], [1.0, 0.95, 0.6]],
                    "emission": round(1.8 * gain, 4),
                    "opacity": 0.85,
                }
            ],
        )
        ops.extend(p_ops)
        added_particle_ids.extend(p_ids)
        new_tracks.append(
            {
                "target": address(["lights", str(l_indices[0]), "intensity"]),
                "range": [snapped_start, snapped_end],
                "mod": {
                    "fn": "pulse",
                    "periodBeats": 1,
                    "amplitude": round(1.6 * gain, 4),
                    "decay": 5.0,
                },
            }
        )

    elif preset_id == "strobe_drop":
        l_ops, l_indices, l_ids = _append_lights_ops(
            doc,
            [
                {
                    "id": f"fx_strobe_{snapped_start}",
                    "type": "spot",
                    "position": [0.0, 4.0, 2.2],
                    "target": [0.0, 1.0, 0.0],
                    "color": [0.95, 0.96, 1.0],
                    "intensity": 0.0,
                    "range": 14.0,
                    "innerConeAngle": 18.0,
                    "outerConeAngle": 42.0,
                }
            ],
        )
        ops.extend(l_ops)
        added_light_ids.extend(l_ids)
        p_ops, p_ids = _append_particles_ops(
            doc,
            [
                {
                    "id": f"fx_strobe_burst_{snapped_start}",
                    "count": max(20, min(300, int(round(90 * gain)))),
                    "seed": snapped_start + 7,
                    "start": snapped_start,
                    "end": snapped_end,
                    "lifetime": 0.9,
                    "loop": True,
                    "origin": [0.0, 1.8, -0.6],
                    "area": [3.5, 1.8, 1.8],
                    "velocity": [0.0, 0.9, 0.4],
                    "spread": [1.8, 1.2, 1.0],
                    "gravity": [0.0, -1.2, 0.0],
                    "kind": "spark",
                    "size": 0.02,
                    "color": [1.0, 0.95, 0.85],
                    "emission": round(1.5 * gain, 4),
                    "opacity": 0.8,
                }
            ],
        )
        ops.extend(p_ops)
        added_particle_ids.extend(p_ids)
        new_tracks.append(
            {
                "target": address(["lights", str(l_indices[0]), "intensity"]),
                "range": [snapped_start, snapped_end],
                "mod": {
                    "fn": "strobe",
                    "periodBeats": "1/2",
                    "duty": 0.25,
                    "amplitude": round(2.2 * gain, 4),
                },
            }
        )

    elif preset_id == "soft_stage_fog":
        base_density = round(0.025 * gain, 4)
        peak_density = round(0.085 * gain, 4)
        vol_ops = _merge_volume_ops(
            doc,
            default_bounds=[[-6.0, 0.0, -6.0], [6.0, 4.5, 6.0]],
            default_color=[0.78, 0.85, 0.98],
            default_density=base_density,
            new_shafts=[
                {
                    "start": [0.0, 4.4, -1.2],
                    "end": [0.0, 0.1, 0.0],
                    "radius": 1.1,
                    "radiance": [round(0.45 * gain, 4), round(0.52 * gain, 4), round(0.68 * gain, 4)],
                    "surfaceStrength": 0.25,
                }
            ],
        )
        ops.extend(vol_ops)
        p_ops, p_ids = _append_particles_ops(
            doc,
            [
                {
                    "id": f"fx_fog_dust_{snapped_start}",
                    "count": max(16, min(200, int(round(64 * gain)))),
                    "seed": snapped_start + 13,
                    "start": snapped_start,
                    "end": snapped_end,
                    "lifetime": 3.5,
                    "loop": True,
                    "origin": [0.0, 1.2, 0.0],
                    "area": [5.5, 2.5, 4.0],
                    "velocity": [0.0, 0.18, 0.0],
                    "spread": [0.25, 0.12, 0.25],
                    "gravity": [0.0, -0.02, 0.0],
                    "kind": "light",
                    "size": 0.03,
                    "color": [0.85, 0.9, 1.0],
                    "emission": round(0.8 * gain, 4),
                    "opacity": 0.45,
                }
            ],
        )
        ops.extend(p_ops)
        added_particle_ids.extend(p_ids)
        mid = snapped_start + max(1, (snapped_end - snapped_start) // 2)
        if mid < snapped_end:
            keys = [
                {"t": snapped_start, "v": base_density, "ease": "easeInOut"},
                {"t": mid, "v": peak_density, "ease": "easeInOut"},
                {"t": snapped_end, "v": base_density},
            ]
        else:
            keys = [
                {"t": snapped_start, "v": peak_density, "ease": "easeInOut"},
                {"t": snapped_end, "v": base_density},
            ]
        new_tracks.append(
            {
                "target": "/volume/density",
                "keys": keys,
            }
        )

    elif preset_id == "neon_pulse":
        l_ops, l_indices, l_ids = _append_lights_ops(
            doc,
            [
                {
                    "id": f"fx_neon_cyan_{snapped_start}",
                    "type": "point",
                    "position": [-2.2, 2.0, -1.2],
                    "color": [0.12, 0.88, 1.0],
                    "intensity": round(0.7 * gain, 4),
                    "range": 10.0,
                },
                {
                    "id": f"fx_neon_magenta_{snapped_start}",
                    "type": "point",
                    "position": [2.2, 2.0, -1.2],
                    "color": [1.0, 0.18, 0.78],
                    "intensity": round(0.7 * gain, 4),
                    "range": 10.0,
                },
            ],
        )
        ops.extend(l_ops)
        added_light_ids.extend(l_ids)
        p_ops, p_ids = _append_particles_ops(
            doc,
            [
                {
                    "id": f"fx_neon_orbs_{snapped_start}",
                    "count": max(20, min(260, int(round(80 * gain)))),
                    "seed": snapped_start + 29,
                    "start": snapped_start,
                    "end": snapped_end,
                    "lifetime": 2.2,
                    "loop": True,
                    "origin": [0.0, 1.4, -0.8],
                    "area": [4.8, 2.4, 3.0],
                    "velocity": [0.0, 0.45, 0.0],
                    "spread": [0.55, 0.35, 0.45],
                    "gravity": [0.0, -0.05, 0.0],
                    "kind": "light",
                    "size": 0.028,
                    "palette": [[0.15, 0.9, 1.0], [1.0, 0.22, 0.82]],
                    "emission": round(1.5 * gain, 4),
                    "opacity": 0.72,
                }
            ],
        )
        ops.extend(p_ops)
        added_particle_ids.extend(p_ids)
        new_tracks.append(
            {
                "target": address(["lights", str(l_indices[0]), "intensity"]),
                "range": [snapped_start, snapped_end],
                "mod": {
                    "fn": "pulse",
                    "periodBeats": 1,
                    "phase": 0.0,
                    "amplitude": round(1.5 * gain, 4),
                    "decay": 4.0,
                },
            }
        )
        new_tracks.append(
            {
                "target": address(["lights", str(l_indices[1]), "intensity"]),
                "range": [snapped_start, snapped_end],
                "mod": {
                    "fn": "pulse",
                    "periodBeats": 1,
                    "phase": 0.5,
                    "amplitude": round(1.5 * gain, 4),
                    "decay": 4.0,
                },
            }
        )

    elif preset_id == "spotlight_sweep":
        l_ops, l_indices, l_ids = _append_lights_ops(
            doc,
            [
                {
                    "id": f"fx_spot_sweep_{snapped_start}",
                    "type": "spot",
                    "position": [0.0, 4.6, 1.8],
                    "target": [-1.8, 0.9, 0.0],
                    "color": [1.0, 0.92, 0.78],
                    "intensity": round(1.8 * gain, 4),
                    "range": 16.0,
                    "innerConeAngle": 14.0,
                    "outerConeAngle": 30.0,
                }
            ],
        )
        ops.extend(l_ops)
        added_light_ids.extend(l_ids)
        vol_ops = _merge_volume_ops(
            doc,
            default_bounds=[[-5.5, 0.0, -5.5], [5.5, 5.0, 5.5]],
            default_color=[0.95, 0.9, 0.82],
            default_density=round(0.02 * gain, 4),
            new_shafts=[
                {
                    "start": [0.0, 4.6, 1.8],
                    "end": [0.0, 0.2, 0.0],
                    "radius": 0.65,
                    "radiance": [round(0.75 * gain, 4), round(0.68 * gain, 4), round(0.52 * gain, 4)],
                    "surfaceStrength": 0.3,
                }
            ],
        )
        ops.extend(vol_ops)
        span = snapped_end - snapped_start
        q1 = snapped_start + max(1, span // 3)
        q2 = snapped_start + max(2, (2 * span) // 3)
        if q1 < q2 < snapped_end:
            sweep_keys = [
                {"t": snapped_start, "v": [-1.8, 0.9, 0.0], "ease": "easeInOut"},
                {"t": q1, "v": [0.0, 1.15, 0.0], "ease": "easeInOut"},
                {"t": q2, "v": [1.8, 0.9, 0.0], "ease": "easeInOut"},
                {"t": snapped_end, "v": [0.0, 1.0, 0.0]},
            ]
        else:
            sweep_keys = [
                {"t": snapped_start, "v": [-1.6, 0.9, 0.0], "ease": "easeInOut"},
                {"t": snapped_end, "v": [1.6, 0.9, 0.0]},
            ]
        new_tracks.append(
            {
                "target": address(["lights", str(l_indices[0]), "target"]),
                "keys": sweep_keys,
            }
        )

    t_ops, added_tracks = _append_tracks_ops(
        doc, new_tracks, grid=grid, start_f=snapped_start, end_f=snapped_end
    )
    ops.extend(t_ops)

    patched = apply_rfc6902_patch(doc, ops)
    validate_scene_doc(patched)
    return {
        "ok": True,
        "presetId": preset_id,
        "snappedStartFrame": snapped_start,
        "snappedEndFrame": snapped_end,
        "intensity": gain,
        "patch": ops,
        "addedLightIds": added_light_ids,
        "addedParticleIds": added_particle_ids,
        "addedTrackCount": added_tracks,
    }


# ---------------------------------------------------------------------------
# 3. Musical-Time (bar:beat) Reusable Section Templates
# ---------------------------------------------------------------------------

_TEMPLATE_CAMERA_KEYS = ("eye", "target", "fov", "motion", "rig", "near", "far")


def _extract_track_relative(
    track: dict[str, Any],
    grid: BeatGrid,
    start_beat: Fraction,
    end_beat: Fraction,
    beats_per_bar: int,
) -> dict[str, Any] | None:
    """区間 [start_beat, end_beat] に重なるトラックを相対 bar:beat オフセットへ正規化する。"""
    has_keys = "keys" in track and isinstance(track["keys"], list)
    has_range = "range" in track and isinstance(track["range"], list) and len(track["range"]) == 2
    has_mod = "mod" in track and isinstance(track["mod"], dict)

    rel_keys: list[dict[str, Any]] = []
    if has_keys:
        for k in track["keys"]:
            kb = _parse_time_to_beat(grid, k["t"])
            if start_beat <= kb <= end_beat:
                rel = round(float(kb - start_beat), 6)
                entry: dict[str, Any] = {
                    "offsetBeats": rel,
                    "barBeat": _format_relative_bar_beat(rel, beats_per_bar),
                    "v": copy.deepcopy(k["v"]),
                }
                if "ease" in k:
                    entry["ease"] = copy.deepcopy(k["ease"])
                rel_keys.append(entry)

    rel_range: list[float] | None = None
    if has_range:
        r0 = _parse_time_to_beat(grid, track["range"][0])
        r1 = _parse_time_to_beat(grid, track["range"][1])
        if r1 <= start_beat or r0 >= end_beat:
            return None
        c0 = max(Fraction(0), r0 - start_beat)
        c1 = min(end_beat - start_beat, r1 - start_beat)
        if c1 > c0:
            rel_range = [round(float(c0), 6), round(float(c1), 6)]

    if not rel_keys and not (has_mod and (rel_range is not None or not has_range)):
        return None

    result: dict[str, Any] = {"target": track["target"]}
    if rel_keys:
        result["keys"] = rel_keys
    if has_mod:
        result["mod"] = copy.deepcopy(track["mod"])
    if rel_range is not None:
        result["range"] = rel_range
    return result


def export_section_template(
    doc: dict[str, Any],
    start_frame: int,
    end_frame: int,
    *,
    name: str,
    label: str = "",
) -> dict[str, Any]:
    """[start_frame, end_frame] 内のカメラ・FX・表情パターンを相対 bar:beat で抽出する。"""
    require(
        isinstance(name, str) and bool(name.strip()),
        "$.template.name",
        "テンプレート名を指定してください",
    )
    start_f, end_f, _ = _validate_interval(doc, start_frame, end_frame)
    grid = _build_beat_grid(doc)
    start_beat = _frame_to_beat(grid, start_f)
    end_beat = _frame_to_beat(grid, end_f)
    duration_beats = max(0.25, float(end_beat - start_beat))
    beats_per_bar = int(grid.bar)
    tempo_spec = (doc.get("timeline") or {}).get("tempo") or {}

    # 1. Shots & Cameras overlapping [start_f, end_f]
    cameras = doc.get("cameras") or {}
    shots = sorted(doc.get("shots") or [], key=lambda s: int(s["start"]))
    tpl_shots: list[dict[str, Any]] = []
    cam_keys_in_section: set[str] = set()
    for i, sh in enumerate(shots):
        s_start = int(sh["start"])
        s_end = int(shots[i + 1]["start"]) if i + 1 < len(shots) else int(doc.get("frames", end_f))
        if s_end <= start_f or s_start >= end_f:
            continue
        clamped_start = max(start_f, s_start)
        rel_beats = max(0.0, round(float(_frame_to_beat(grid, clamped_start) - start_beat), 6))
        cam_name = sh["camera"]
        cam_spec = cameras.get(cam_name) or {}
        cam_copy = {k: copy.deepcopy(cam_spec[k]) for k in _TEMPLATE_CAMERA_KEYS if k in cam_spec}
        cam_keys_in_section.add(cam_name)
        shot_entry: dict[str, Any] = {
            "offsetBeats": rel_beats,
            "barBeat": _format_relative_bar_beat(rel_beats, beats_per_bar),
            "cameraKey": cam_name,
            "camera": cam_copy,
        }
        if "intent" in sh:
            shot_entry["intent"] = sh["intent"]
        tpl_shots.append(shot_entry)

    # 2. Timeline tracks partitioned into camera / fx / expression
    cam_tracks: list[dict[str, Any]] = []
    fx_tracks: list[dict[str, Any]] = []
    expr_tracks: list[dict[str, Any]] = []
    referenced_light_indices: set[int] = set()

    for trk in (doc.get("timeline") or {}).get("tracks") or []:
        if not isinstance(trk, dict) or not isinstance(trk.get("target"), str):
            continue
        rel_trk = _extract_track_relative(trk, grid, start_beat, end_beat, beats_per_bar)
        if rel_trk is None:
            continue
        parts = tokens(trk["target"])
        if len(parts) >= 3 and parts[0] == "cameras":
            if parts[1] in cam_keys_in_section or not cam_keys_in_section:
                rel_trk["cameraKey"] = parts[1]
                rel_trk["propertyPath"] = parts[2:]
                cam_tracks.append(rel_trk)
        elif len(parts) >= 4 and parts[0] == "nodes" and parts[2] == "expressions":
            rel_trk["nodeKey"] = parts[1]
            rel_trk["expression"] = parts[3]
            expr_tracks.append(rel_trk)
        elif parts and parts[0] in {"lights", "light", "volume", "autoRim"}:
            if parts[0] == "lights" and len(parts) >= 3 and parts[1].isdigit():
                l_idx = int(parts[1])
                referenced_light_indices.add(l_idx)
                rel_trk["lightIndex"] = l_idx
                rel_trk["propertyPath"] = parts[2:]
            fx_tracks.append(rel_trk)

    # 3. FX particles & referenced lights & autoRim
    lights = doc.get("lights") or []
    tpl_lights: list[dict[str, Any]] = []
    for l_idx in sorted(referenced_light_indices):
        if 0 <= l_idx < len(lights):
            tpl_lights.append({"sourceIndex": l_idx, "spec": copy.deepcopy(lights[l_idx])})

    tpl_particles: list[dict[str, Any]] = []
    for p in (doc.get("stageEffects") or {}).get("particles") or []:
        if not isinstance(p, dict):
            continue
        p_start = int(p.get("start", 0))
        p_end = int(p.get("end", doc.get("frames", end_f)))
        if p_end <= start_f or p_start >= end_f:
            continue
        r0 = max(0.0, round(float(_frame_to_beat(grid, max(start_f, p_start)) - start_beat), 6))
        r1 = max(
            r0 + 0.25,
            round(float(_frame_to_beat(grid, min(end_f, p_end)) - start_beat), 6),
        )
        p_copy = {k: copy.deepcopy(v) for k, v in p.items() if k not in {"start", "end"}}
        tpl_particles.append(
            {
                "startOffsetBeats": r0,
                "endOffsetBeats": r1,
                "startBarBeat": _format_relative_bar_beat(r0, beats_per_bar),
                "endBarBeat": _format_relative_bar_beat(r1, beats_per_bar),
                "spec": p_copy,
            }
        )

    auto_rim_tpl = None
    if isinstance(doc.get("autoRim"), dict):
        filtered = {k: copy.deepcopy(v) for k, v in doc["autoRim"].items() if k in SAFE_AUTORIM_KEYS}
        if filtered:
            auto_rim_tpl = filtered

    # 4. Static expressions on primary model node
    static_exprs: dict[str, float] = {}
    for node_spec in (doc.get("nodes") or {}).values():
        if isinstance(node_spec, dict) and "model" in node_spec and isinstance(node_spec.get("expressions"), dict):
            static_exprs = copy.deepcopy(node_spec["expressions"])
            break

    return {
        "version": 1,
        "name": name.strip(),
        "label": label.strip() or name.strip(),
        "sourceTempo": {
            "bpm": tempo_spec.get("bpm", 120),
            "beatsPerBar": beats_per_bar,
            "fps": doc.get("fps", 30),
        },
        "durationBeats": round(duration_beats, 6),
        "durationBarBeat": _format_relative_bar_beat(duration_beats, beats_per_bar),
        "shots": tpl_shots,
        "cameraTracks": cam_tracks,
        "fx": {
            "particles": tpl_particles,
            "tracks": fx_tracks,
            "lights": tpl_lights,
            "autoRim": auto_rim_tpl,
        },
        "expressions": {
            "static": static_exprs,
            "tracks": expr_tracks,
        },
    }


def _remap_track_to_target(
    rel_trk: dict[str, Any],
    *,
    target_ptr: str,
    target_grid: BeatGrid,
    base_beat: Fraction,
    frames: int,
) -> dict[str, Any] | None:
    """相対拍トラックを対象曲の BeatGrid 上の bar:beat キー・区間へ再マッピングする。"""
    out: dict[str, Any] = {"target": target_ptr}
    if "keys" in rel_trk:
        mapped_keys: list[dict[str, Any]] = []
        last_time: Fraction | None = None
        for k in rel_trk["keys"]:
            abs_beat = base_beat + rational(k["offsetBeats"])
            t_str = _format_bar_beat(target_grid, abs_beat)
            t_sec = target_grid.time(t_str)
            if last_time is not None and t_sec <= last_time:
                # 昇順制約を満たすため、最小フレーム刻みで進める
                next_f = _parse_time_to_frame(target_grid, t_str) + 1
                if next_f >= frames:
                    continue
                t_str = next_f
                t_sec = target_grid.time(t_str)
            last_time = t_sec
            entry: dict[str, Any] = {"t": t_str, "v": copy.deepcopy(k["v"])}
            if "ease" in k:
                entry["ease"] = copy.deepcopy(k["ease"])
            mapped_keys.append(entry)
        if mapped_keys:
            out["keys"] = mapped_keys

    if "mod" in rel_trk:
        out["mod"] = copy.deepcopy(rel_trk["mod"])

    if "range" in rel_trk and len(rel_trk["range"]) == 2:
        r0 = _beat_to_frame(
            target_grid,
            base_beat + rational(rel_trk["range"][0]),
            min_frame=0,
            max_frame=max(0, frames - 1),
        )
        r1 = _beat_to_frame(
            target_grid,
            base_beat + rational(rel_trk["range"][1]),
            min_frame=r0 + 1,
            max_frame=frames,
        )
        if r1 > r0:
            out["range"] = [r0, r1]

    if "keys" not in out and "mod" not in out:
        return None
    return out


def apply_section_template_patch(
    doc: dict[str, Any],
    template: dict[str, Any],
    *,
    target_start_frame: int,
    target_node: str | None = None,
) -> dict[str, Any]:
    """音楽時間テンプレートを対象曲の BeatGrid に再マッピングし RFC6902 パッチを生成する。"""
    require(
        isinstance(template, dict) and template.get("version") == 1,
        "$.template",
        "version=1 のテンプレートが必要です",
    )
    duration_beats = _safe_float(template.get("durationBeats", 0), name="$.template.durationBeats")
    require(duration_beats > 0, "$.template.durationBeats", "durationBeats は正の数が必要です")

    frames = max(1, int(doc.get("frames", 1)))
    require(
        type(target_start_frame) is int and 0 <= target_start_frame < frames,
        "$.template.targetStartFrame",
        f"target_start_frame が範囲外です (0..{frames - 1})",
    )

    target_grid = _build_beat_grid(doc)
    base_beat = _frame_to_beat(target_grid, target_start_frame)
    target_end_frame = _beat_to_frame(
        target_grid,
        base_beat + rational(duration_beats),
        min_frame=min(frames, target_start_frame + 1),
        max_frame=frames,
    )

    ops: list[dict[str, Any]] = []
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", str(template.get("name", "tpl"))).strip("_") or "tpl"

    # 1. Cameras & Shots remapping
    existing_cameras = set((doc.get("cameras") or {}).keys())
    cam_remap: dict[str, str] = {}
    added_cameras: list[str] = []
    remapped_shots: list[dict[str, Any]] = []

    for idx, sh in enumerate(template.get("shots") or []):
        orig_cam = str(sh.get("cameraKey", f"cam_{idx}"))
        if orig_cam not in cam_remap:
            new_cam = _unique_id(f"tpl_{slug}_{orig_cam}", existing_cameras)
            cam_remap[orig_cam] = new_cam
            cam_spec = copy.deepcopy(sh.get("camera") or {})
            if "eye" not in cam_spec:
                cam_spec["eye"] = [0.0, 1.35, 3.0]
            if "target" not in cam_spec:
                cam_spec["target"] = [0.0, 1.1, 0.0]
            ops.append({"op": "add", "path": address(["cameras", new_cam]), "value": cam_spec})
            added_cameras.append(new_cam)
        shot_start = _beat_to_frame(
            target_grid,
            base_beat + rational(sh.get("offsetBeats", 0.0)),
            min_frame=target_start_frame,
            max_frame=max(target_start_frame, frames - 1),
        )
        new_shot: dict[str, Any] = {"start": shot_start, "camera": cam_remap[orig_cam]}
        if "intent" in sh:
            new_shot["intent"] = sh["intent"]
        remapped_shots.append(new_shot)

    if remapped_shots:
        existing_shots = sorted(copy.deepcopy(doc.get("shots") or []), key=lambda s: int(s["start"]))
        # 区間前のショットと区間後のショットを保持し、区間内をテンプレートショットで置換する
        kept_before = [s for s in existing_shots if int(s["start"]) < target_start_frame]
        kept_after = [s for s in existing_shots if int(s["start"]) >= target_end_frame]
        merged_by_start: dict[int, dict[str, Any]] = {}
        for s in kept_before:
            merged_by_start[int(s["start"])] = s
        for s in remapped_shots:
            merged_by_start[int(s["start"])] = s
        for s in kept_after:
            if int(s["start"]) not in merged_by_start:
                merged_by_start[int(s["start"])] = s
        merged_shots = [merged_by_start[k] for k in sorted(merged_by_start)]
        if merged_shots and int(merged_shots[0]["start"]) != 0:
            merged_shots[0]["start"] = 0
        ops.append({"op": "replace", "path": "/shots", "value": merged_shots})

    # 2. FX Lights & Particles & autoRim
    fx = template.get("fx") or {}
    light_index_map: dict[int, int] = {}
    tpl_lights = fx.get("lights") or []
    if tpl_lights:
        new_light_specs = [copy.deepcopy(entry["spec"]) for entry in tpl_lights]
        l_ops, l_indices, _ = _append_lights_ops(doc, new_light_specs)
        ops.extend(l_ops)
        for entry, new_idx in zip(tpl_lights, l_indices):
            light_index_map[int(entry["sourceIndex"])] = new_idx

    tpl_particles = fx.get("particles") or []
    remapped_particles: list[dict[str, Any]] = []
    for p_entry in tpl_particles:
        p_spec = copy.deepcopy(p_entry["spec"])
        p_start = _beat_to_frame(
            target_grid,
            base_beat + rational(p_entry.get("startOffsetBeats", 0.0)),
            min_frame=0,
            max_frame=max(0, frames - 1),
        )
        p_end = _beat_to_frame(
            target_grid,
            base_beat + rational(p_entry.get("endOffsetBeats", duration_beats)),
            min_frame=min(frames, p_start + 1),
            max_frame=frames,
        )
        if p_end <= p_start:
            continue
        p_spec["start"] = p_start
        p_spec["end"] = p_end
        remapped_particles.append(p_spec)
    p_ops, added_p_ids = _append_particles_ops(doc, remapped_particles)
    ops.extend(p_ops)

    if isinstance(fx.get("autoRim"), dict):
        safe_rim = {k: copy.deepcopy(v) for k, v in fx["autoRim"].items() if k in SAFE_AUTORIM_KEYS}
        if safe_rim:
            ops.append(
                {
                    "op": "replace" if "autoRim" in doc else "add",
                    "path": "/autoRim",
                    "value": safe_rim,
                }
            )

    # 3. Expressions on target actor node
    expr_section = template.get("expressions") or {}
    actor_node = target_node
    if actor_node is None:
        for n_name, n_spec in (doc.get("nodes") or {}).items():
            if isinstance(n_spec, dict) and "model" in n_spec:
                actor_node = n_name
                break

    static_exprs = expr_section.get("static") or {}
    expr_tracks_tpl = expr_section.get("tracks") or []
    needed_expr_keys = set(static_exprs.keys()) | {
        str(t["expression"]) for t in expr_tracks_tpl if "expression" in t
    }
    if actor_node and actor_node in (doc.get("nodes") or {}) and needed_expr_keys:
        cur_exprs = copy.deepcopy((doc["nodes"][actor_node].get("expressions") or {}))
        for k, v in static_exprs.items():
            cur_exprs[k] = v
        for k in needed_expr_keys:
            cur_exprs.setdefault(k, 0.0)
        ops.append(
            {
                "op": "replace" if "expressions" in doc["nodes"][actor_node] else "add",
                "path": address(["nodes", actor_node, "expressions"]),
                "value": cur_exprs,
            }
        )

    # 4. Timeline tracks (camera + fx + expression)
    new_tracks: list[dict[str, Any]] = []
    for c_trk in template.get("cameraTracks") or []:
        orig_cam = c_trk.get("cameraKey")
        mapped_cam = cam_remap.get(orig_cam)
        if not mapped_cam:
            continue
        prop_path = list(c_trk.get("propertyPath") or [])
        if not prop_path:
            continue
        target_ptr = address(["cameras", mapped_cam, *prop_path])
        remapped = _remap_track_to_target(
            c_trk,
            target_ptr=target_ptr,
            target_grid=target_grid,
            base_beat=base_beat,
            frames=frames,
        )
        if remapped:
            new_tracks.append(remapped)

    for f_trk in fx.get("tracks") or []:
        if "lightIndex" in f_trk:
            src_idx = int(f_trk["lightIndex"])
            if src_idx not in light_index_map:
                continue
            target_ptr = address(["lights", str(light_index_map[src_idx]), *f_trk["propertyPath"]])
        else:
            target_ptr = f_trk["target"]
            parts = tokens(target_ptr)
            if parts and parts[0] not in doc and not any(op["path"] == f"/{parts[0]}" for op in ops):
                continue
        remapped = _remap_track_to_target(
            f_trk,
            target_ptr=target_ptr,
            target_grid=target_grid,
            base_beat=base_beat,
            frames=frames,
        )
        if remapped:
            new_tracks.append(remapped)

    if actor_node and actor_node in (doc.get("nodes") or {}):
        for e_trk in expr_tracks_tpl:
            expr_name = e_trk.get("expression")
            if not expr_name:
                continue
            target_ptr = address(["nodes", actor_node, "expressions", str(expr_name)])
            remapped = _remap_track_to_target(
                e_trk,
                target_ptr=target_ptr,
                target_grid=target_grid,
                base_beat=base_beat,
                frames=frames,
            )
            if remapped:
                new_tracks.append(remapped)

    t_ops, added_tracks = _append_tracks_ops(
        doc, new_tracks, grid=target_grid, start_f=target_start_frame, end_f=target_end_frame
    )
    ops.extend(t_ops)

    patched = apply_rfc6902_patch(doc, ops)
    validate_scene_doc(patched)
    return {
        "ok": True,
        "templateName": template["name"],
        "targetStartFrame": target_start_frame,
        "targetEndFrame": target_end_frame,
        "patch": ops,
        "addedCameras": added_cameras,
        "addedTrackCount": added_tracks,
        "addedParticleCount": len(added_p_ids),
    }
