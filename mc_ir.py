"""ライブMCの中間表現(MC IR)スキーマ検証とエンベロープ生成。"""

import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

from performance import EMOTIONS, EMOTION_WEIGHTS

SAMPLES_PER_FRAME = 1600  # 48,000 Hz / 30.000 fps 厳密固定
FPS = 30
SAMPLE_RATE = 48000
MAX_TOTAL_CHARS = 280

CROWD_CUES = ("none", "clap", "cheer", "laugh")

# MC用10スロット → 既存 move_library.py 語彙への決定論マッピング
MOVE_SLOTS = {
    "idle_talk": ("idle", 0.35),
    "wave": ("wink_wave", 0.65),
    "point_audience": ("camera_point", 0.65),
    "hands_up": ("chorus_open", 0.72),
    "clap": ("small_clap", 0.65),
    "bow": ("outro_thanks", 0.68),
    "heart": ("hand_on_heart", 0.62),
    "nod": ("beat_bounce", 0.32),
    "think": ("shy_sway", 0.55),
    "mic_to_crowd": ("mic_sing", 0.65),
}


@lru_cache(maxsize=1)
def _validator():
    schema_path = Path(__file__).with_name("mc_ir.schema.json")
    return Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8")))


def validate_llm_lines(lines):
    """LLM出力（lines配列のみ）を検証する。picked_commentは含めない。"""
    if not isinstance(lines, list) or not (1 <= len(lines) <= 8):
        raise ValueError("lines は 1〜8 文の配列が必要です")
    total_chars = 0
    cleaned = []
    for i, item in enumerate(lines):
        if not isinstance(item, dict):
            raise ValueError(f"lines[{i}] はオブジェクトが必要です")
        unknown = set(item) - {"text", "emotion", "move", "crowd", "shows_comment"}
        if unknown:
            raise ValueError(f"lines[{i}] に未知のキーがあります: {sorted(unknown)}")
        text = item.get("text")
        if not isinstance(text, str) or not (1 <= len(text.strip()) <= 60):
            raise ValueError(f"lines[{i}].text は 1〜60 文字が必要です")
        text = text.strip()
        total_chars += len(text)
        emotion = item.get("emotion")
        if emotion not in EMOTIONS:
            raise ValueError(f"lines[{i}].emotion が不正です: {emotion}")
        move = item.get("move")
        if move not in MOVE_SLOTS:
            raise ValueError(f"lines[{i}].move が不正です: {move}")
        crowd = item.get("crowd")
        if crowd not in CROWD_CUES:
            raise ValueError(f"lines[{i}].crowd が不正です: {crowd}")
        raw_shows = item.get("shows_comment", False)
        if not isinstance(raw_shows, bool):
            raise ValueError(f"lines[{i}].shows_comment は真偽値が必要です: {raw_shows!r}")
        shows = raw_shows
        cleaned.append(
            {
                "text": text,
                "emotion": emotion,
                "move": move,
                "crowd": crowd,
                "shows_comment": shows,
            }
        )
    if total_chars > MAX_TOTAL_CHARS:
        raise ValueError(f"台本合計文字数 {total_chars} が上限 {MAX_TOTAL_CHARS} を超えています")
    return cleaned


def sanitize_comment(comment):
    """選定段の生コメントをテロップ表示向けに切り詰め・正規化する。"""
    if comment is None:
        return None
    author = " ".join(str(comment.get("author", "")).split())[:20]
    body = " ".join(str(comment.get("body", "")).split())[:40]
    if not author or not body:
        return None
    return {"author": author, "body": body}


def validate_envelope(envelope):
    """完全な MC IR エンベロープを検証する。"""
    errors = sorted(_validator().iter_errors(envelope), key=lambda e: list(e.path))
    if errors:
        e = errors[0]
        raise ValueError(f"MC IR スキーマ違反 ({'.'.join(map(str, e.path)) or '$'}): {e.message}")
    lines = envelope["lines"]
    tts = envelope["tts"]
    if len(lines) != len(tts):
        raise ValueError(f"lines({len(lines)}) と tts({len(tts)}) の件数が一致しません")
    total_chars = sum(len(line["text"]) for line in lines)
    if total_chars > MAX_TOTAL_CHARS:
        raise ValueError(f"台本合計文字数 {total_chars} が上限 {MAX_TOTAL_CHARS} を超えています")
    if envelope["picked_comment"] is None:
        if any(line.get("shows_comment", False) for line in lines):
            raise ValueError("picked_comment が null のとき shows_comment はすべて false にしてください")
    for i, item in enumerate(tts):
        s = item["samples"]
        if isinstance(s, bool) or not isinstance(s, (int, float)) or (isinstance(s, float) and not s.is_integer()):
            raise ValueError(f"tts[{i}].samples({s!r}) は整数が必要です")
        s_int = int(s)
        if s_int % SAMPLES_PER_FRAME != 0:
            raise ValueError(
                f"tts[{i}].samples({s_int}) は {SAMPLES_PER_FRAME} の整数倍が必要です"
            )
        item["samples"] = s_int
    return envelope


def build_envelope(
    *,
    turn_id,
    seed,
    next_song_id,
    picked_comment,
    lines,
    tts,
    render_tier="live_1080p30_hq",
):
    """選定コメント・LLM lines・TTS実サンプル数から決定論エンベロープを組み立て検証する。"""
    clean_comment = sanitize_comment(picked_comment)
    clean_lines = validate_llm_lines(lines)
    if clean_comment is None:
        for line in clean_lines:
            line["shows_comment"] = False
    envelope = {
        "version": 1,
        "turn_id": str(turn_id),
        "seed": int(seed),
        "next_song_id": str(next_song_id),
        "picked_comment": clean_comment,
        "lines": clean_lines,
        "tts": [{"wav": str(t["wav"]), "samples": int(t["samples"])} for t in tts],
        "render_tier": render_tier,
    }
    return validate_envelope(envelope)
