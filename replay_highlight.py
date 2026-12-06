"""ライブ決定論リプレイログ (Plan C JSONL) からオフラインで盛り上がり区間 (Shorts 候補) を抽出する純関数モジュール。"""

import hashlib
import json
import shutil
from collections import deque
from functools import cache
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator

from scene_io import require
from song_structure import (
    _loads_strict_json,
    _read_json_bytes_bounded,
    _to_finite_float,
    _write_new_json_atomic,
    evaluate_energy_at,
    validate_song_structure,
)

# 10 時間 @ 30fps を上限とし、極端な startFrame によるメモリ枯渇を防ぐ
MAX_HIGHLIGHT_FRAMES = 1_080_000

CROWD_CUE_WEIGHTS = {
    "cheer": 1.0,
    "laugh": 0.90,
    "clap": 0.75,
    "none": 0.10,
}

LINE_CROWD_WEIGHTS = {
    "cheer": 0.75,
    "laugh": 0.65,
    "clap": 0.50,
    "none": 0.0,
}

EMOTION_EXCITEMENT = {
    "excited": 1.0,
    "surprised": 0.95,
    "happy": 0.80,
    "grateful": 0.75,
    "shy": 0.65,
    "cool": 0.60,
    "gentle": 0.45,
    "neutral": 0.15,
}

HIGH_ENERGY_MOVES = frozenset({"hands_up", "wave", "point_audience", "clap", "jump", "cheer", "bow"})


@cache
def _highlight_validator():
    schema_path = Path(__file__).with_name("replay_highlight.schema.json")
    return Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8")))


def validate_highlight_report(doc: dict) -> dict:
    require(isinstance(doc, dict), "$", "ハイライトレポートは JSON オブジェクトが必要です")
    err = next(_highlight_validator().iter_errors(doc), None)
    if err is not None:
        path = ".".join(map(str, err.path)) or "$"
        raise ValueError(f"ハイライトレポート スキーマ違反 ({path}): {err.message}")
    return doc


def _mc_line_spans(ev: dict, spf: int):
    """mc_utterance イベントから各セリフの絶対フレーム区間 [(start, end, line_dict), ...] を返す。"""
    base_start = int(ev["startFrame"])
    dur_f = int(ev["durationFrames"])
    tts_list = ev["tts"]
    has_offsets = any("offsetFrames" in t for t in tts_list)
    cursor = 0
    spans = []
    for line, t_item in zip(ev["lines"], tts_list):
        seg_f = int(t_item["samples"]) // spf
        off_f = int(t_item.get("offsetFrames", cursor)) if has_offsets else cursor
        s_abs = base_start + off_f
        e_abs = min(base_start + dur_f, s_abs + seg_f)
        if e_abs > s_abs:
            spans.append((s_abs, e_abs, line))
        cursor = off_f + seg_f
    return spans


def _sliding_window_max(arr: np.ndarray, win: int) -> np.ndarray:
    """長さ N の 1D 配列に対し、サイズ win の各窓 [s, s+win) の最大値を O(N) 単調デックで計算する。"""
    n = len(arr)
    out = np.empty(n - win + 1, dtype=np.float64)
    dq: deque[int] = deque()
    for i in range(n):
        v = float(arr[i])
        while dq and float(arr[dq[-1]]) <= v:
            dq.pop()
        dq.append(i)
        start = i - win + 1
        if dq[0] < start:
            dq.popleft()
        if start >= 0:
            out[start] = float(arr[dq[0]])
    return out


def _snap_window_to_boundaries(
    s: int,
    e: int,
    *,
    total_frames: int,
    boundaries: list[int],
    max_snap_frames: int,
    selected: list[tuple[int, int]],
    min_gap_frames: int,
) -> tuple[int, int]:
    """選択区間 [s, e) を最寄りの自然な発話・楽曲境界へ ±max_snap_frames 以内でスナップする。

    スナップ後に既選択区間と競合（min_gap_frames 未満）する場合や区間が潰れる場合は元区間を維持する。
    """
    if not boundaries or max_snap_frames <= 0:
        return s, e

    def _nearest(pos: int) -> int:
        best = pos
        best_d = max_snap_frames + 1
        for b in boundaries:
            d = abs(b - pos)
            if d < best_d:
                best_d = d
                best = b
        return best

    ns = max(0, min(total_frames - 1, _nearest(s)))
    ne = max(ns + 1, min(total_frames, _nearest(e)))
    # スナップによって極端に短くなったり、目標尺 (e - s = win_frames) を超過（例: Shorts 60秒上限超過）しないように制限
    max_len = e - s
    min_len = max(1, max_len // 2)
    if (ne - ns) > max_len:
        ne = min(total_frames, ns + max_len)
    if (ne - ns) < min_len:
        return s, e
    for ss, se in selected:
        if not (ne + min_gap_frames <= ss or ns >= se + min_gap_frames):
            return s, e
    return ns, ne


def _build_reasons(
    events: list[dict],
    s: int,
    e: int,
    spf: int,
    breakdown: dict[str, float],
    aligned_song_ev: dict | None,
    song_ir: dict | None,
    fps: int,
) -> tuple[list[str], list[str]]:
    """区間 [s, e) に含まれるイベントと特徴量から人間可読な推薦理由とイベント ID 一覧を生成する。"""
    included_ids = []
    crowd_cues: dict[str, int] = {}
    top_emotions: dict[str, int] = {}
    has_comment_callout = False
    cam_switches = 0
    song_titles = []

    for ev in events:
        kind = ev["type"]
        ev_s = int(ev["startFrame"])
        ev_e = ev_s + int(ev.get("durationFrames", 1))
        if ev_e <= s or ev_s >= e:
            continue
        included_ids.append(ev["eventId"])
        if kind == "crowd_reaction":
            cue = ev["cue"]
            if cue != "none":
                crowd_cues[cue] = crowd_cues.get(cue, 0) + 1
            if ev.get("comment") is not None:
                has_comment_callout = True
        elif kind == "mc_utterance":
            for ls, le, line in _mc_line_spans(ev, spf):
                if le <= s or ls >= e:
                    continue
                emo = line["emotion"]
                top_emotions[emo] = top_emotions.get(emo, 0) + 1
                if line.get("crowd") and line["crowd"] != "none":
                    c = line["crowd"]
                    crowd_cues[c] = crowd_cues.get(c, 0) + 1
                if line.get("shows_comment"):
                    has_comment_callout = True
        elif kind == "camera_cue":
            cam_switches += 1
        elif kind == "song_segment":
            song_titles.append(ev.get("title") or ev["songId"])

    reasons = []
    if crowd_cues:
        summary = "・".join(f"{k}×{v}" for k, v in sorted(crowd_cues.items(), key=lambda kv: (-kv[1], kv[0])))
        reasons.append(f"観客リアクション集中 ({summary})")
    if has_comment_callout:
        reasons.append("視聴者コメント拾い上げ・掛け合いあり")
    if top_emotions:
        best_emo = max(top_emotions.items(), key=lambda kv: (EMOTION_EXCITEMENT.get(kv[0], 0.0), kv[1], kv[0]))[0]
        reasons.append(f"感情ピーク ({best_emo})")
    if song_titles:
        title_str = song_titles[0]
        if len(title_str) > 100:
            title_str = title_str[:100] + "…"
        reasons.append(f"歌唱パート ({title_str})")
    if aligned_song_ev is not None and song_ir is not None:
        seg_s = max(0, int(aligned_song_ev["startFrame"]))
        seg_e = seg_s + int(aligned_song_ev["durationFrames"])
        ov_s = max(s, seg_s)
        ov_e = min(e, seg_e)
        if ov_e > ov_s:
            ir_fps = float(song_ir["fps"])
            ir_s = (ov_s - seg_s) * (ir_fps / float(fps))
            ir_e = (ov_e - seg_s) * (ir_fps / float(fps))
            hit_sections = {
                sec["label"]
                for sec in song_ir["sections"]
                if float(sec["endFrame"]) > ir_s and float(sec["startFrame"]) < ir_e and sec["label"] in ("chorus", "drop")
            }
            if hit_sections:
                reasons.append(f"楽曲ハイライト区間 ({'/'.join(sorted(hit_sections))})")
    if cam_switches >= 2:
        reasons.append(f"カメラ切替が活発 ({cam_switches}回)")
    if not reasons:
        top_dim = max(breakdown.items(), key=lambda kv: (kv[1], kv[0]))[0]
        reasons.append(f"総合盛り上がり上位 ({top_dim})")

    return [r[:160] for r in reasons[:12]], sorted(set(included_ids))


def extract_replay_highlights(
    parsed_log: dict,
    *,
    top_k: int = 5,
    window_sec: float = 20.0,
    min_gap_sec: float = 5.0,
    song_ir: dict | None = None,
    song_ir_sha256: str | None = None,
    song_event_id: str | None = None,
    profile: str = "shorts_9x16",
    tier: str = "hq_1080p",
    camera_preset: str = "dynamic",
    snap_to_event: bool = True,
) -> dict:
    """検証済みリプレイログから盛り上がり区間 Top-K を決定論的純関数で抽出する。"""
    from replay_log import ARCHIVE_TIERS, CAMERA_PRESETS, PROFILES

    require(
        type(top_k) is int and 1 <= top_k <= 50,
        "$.topK",
        f"top-k は 1〜50 の整数で指定してください: {top_k!r}",
    )
    window_sec = _to_finite_float(window_sec, "$.windowSec")
    require(1.0 <= window_sec <= 120.0, "$.windowSec", "window-sec は 1.0〜120.0 秒の範囲で指定してください")
    min_gap_sec = _to_finite_float(min_gap_sec, "$.minGapSec")
    require(0.0 <= min_gap_sec <= 600.0, "$.minGapSec", "min-gap-sec は 0.0〜600.0 秒の範囲で指定してください")
    require(profile in PROFILES, "$.profile", f"未対応の profile です: {profile}")
    require(tier in ARCHIVE_TIERS, "$.tier", f"未対応の tier です: {tier}")
    require(camera_preset in CAMERA_PRESETS, "$.cameraPreset", f"未対応の camera-preset です: {camera_preset}")

    header = parsed_log["header"]
    events = parsed_log["events"]
    fps = int(header["fps"])
    spf = int(header["samplesPerFrame"])
    total_frames = int(parsed_log["totalFrames"])
    require(total_frames >= 1, "$.log", "イベントが空のリプレイログからはハイライトを抽出できません")
    require(
        total_frames <= MAX_HIGHLIGHT_FRAMES,
        "$.log",
        f"総フレーム数 ({total_frames}) がハイライト抽出上限 ({MAX_HIGHLIGHT_FRAMES}) を超えています",
    )

    # 任意 Song Structure IR の整合先 song_segment を解決
    aligned_song_ev = None
    if song_ir is not None:
        validate_song_structure(song_ir)
        require(
            isinstance(song_ir_sha256, str) and len(song_ir_sha256) == 64,
            "$.songIrSha256",
            "song_ir 指定時は song_ir_sha256 が必須です",
        )
        song_segs = [ev for ev in events if ev["type"] == "song_segment"]
        require(bool(song_segs), "$.songIr", "ログ内に song_segment イベントが存在しないため --song-ir を適用できません")
        if song_event_id is not None:
            matched = [ev for ev in song_segs if ev["eventId"] == song_event_id]
            require(bool(matched), "$.songEventId", f"指定された song_segment が見つかりません: {song_event_id}")
            aligned_song_ev = matched[0]
        else:
            require(
                len(song_segs) == 1,
                "$.songEventId",
                f"song_segment が複数({len(song_segs)}件)あるため --song-event-id で対応楽曲を指定してください",
            )
            aligned_song_ev = song_segs[0]
    else:
        require(song_event_id is None, "$.songEventId", "--song-event-id は --song-ir と併用してください")

    crowd = np.zeros(total_frames, dtype=np.float64)
    emotion = np.zeros(total_frames, dtype=np.float64)
    base_activity = np.zeros(total_frames, dtype=np.float64)
    cam_activity = np.zeros(total_frames, dtype=np.float64)
    music = np.zeros(total_frames, dtype=np.float64)
    has_music = np.zeros(total_frames, dtype=bool)
    boundaries_set = {0, total_frames}

    cam_pulse_half = max(1, int(round(fps * 0.5)))

    for ev in events:
        kind = ev["type"]
        if kind == "crowd_reaction":
            s = max(0, int(ev["startFrame"]))
            e = min(total_frames, s + int(ev["durationFrames"]))
            if e > s:
                w_cue = CROWD_CUE_WEIGHTS.get(ev["cue"], 0.1)
                val = float(ev["intensity"]) * w_cue + (0.20 if ev.get("comment") is not None else 0.0)
                crowd[s:e] = np.clip(crowd[s:e] + val, 0.0, 1.0)
        elif kind == "mc_utterance":
            s_ev = max(0, int(ev["startFrame"]))
            e_ev = min(total_frames, s_ev + int(ev["durationFrames"]))
            boundaries_set.add(s_ev)
            boundaries_set.add(e_ev)
            for ls, le, line in _mc_line_spans(ev, spf):
                ls_c = max(0, ls)
                le_c = min(total_frames, le)
                if le_c <= ls_c:
                    continue
                boundaries_set.add(ls_c)
                boundaries_set.add(le_c)
                emo_v = EMOTION_EXCITEMENT.get(line["emotion"], 0.2) + (0.20 if line.get("shows_comment") else 0.0)
                emotion[ls_c:le_c] = np.maximum(emotion[ls_c:le_c], min(1.0, emo_v))
                lc = LINE_CROWD_WEIGHTS.get(line.get("crowd", "none"), 0.0)
                if lc > 0.0:
                    crowd[ls_c:le_c] = np.clip(crowd[ls_c:le_c] + lc, 0.0, 1.0)
                mv_v = 0.65 if line.get("move") in HIGH_ENERGY_MOVES else 0.30
                base_activity[ls_c:le_c] = np.maximum(base_activity[ls_c:le_c], mv_v)
        elif kind == "camera_cue":
            cf = max(0, min(total_frames - 1, int(ev["startFrame"])))
            p0 = max(0, cf - cam_pulse_half)
            p1 = min(total_frames, cf + cam_pulse_half + 1)
            cam_activity[p0:p1] += 0.35
        elif kind == "song_segment":
            s = max(0, int(ev["startFrame"]))
            e = min(total_frames, s + int(ev["durationFrames"]))
            boundaries_set.add(s)
            boundaries_set.add(e)
            if e > s:
                base_activity[s:e] = np.maximum(base_activity[s:e], 0.45)

    # イベント出現順に依存しないよう、基本動作の最大値とカメラ切替パルスを独立集計してから合成
    activity = np.clip(base_activity + cam_activity, 0.0, 1.0)

    # Song Structure IR による楽曲エネルギー・サビ・ドロップ加点
    if aligned_song_ev is not None and song_ir is not None:
        seg_s = max(0, int(aligned_song_ev["startFrame"]))
        seg_e = min(total_frames, seg_s + int(aligned_song_ev["durationFrames"]))
        ir_fps = float(song_ir["fps"])
        ir_frames = int(song_ir["frames"])

        # セクション/フレーズ境界もスナップ候補へ追加
        for sec in song_ir["sections"]:
            for b_ir in (int(sec["startFrame"]), int(sec["endFrame"])):
                b_rep = seg_s + int(round(b_ir * (float(fps) / ir_fps)))
                if seg_s <= b_rep <= seg_e:
                    boundaries_set.add(b_rep)
        for pb in song_ir.get("phraseBoundaries", []):
            b_rep = seg_s + int(round(int(pb) * (float(fps) / ir_fps)))
            if seg_s <= b_rep <= seg_e:
                boundaries_set.add(b_rep)

        chorus_ir = np.zeros(ir_frames, dtype=np.float64)
        for sec in song_ir["sections"]:
            if sec["label"] in ("chorus", "drop"):
                chorus_ir[int(sec["startFrame"]) : int(sec["endFrame"])] = 1.0
            elif sec["label"] == "pre_chorus":
                chorus_ir[int(sec["startFrame"]) : int(sec["endFrame"])] = 0.45

        drop_ir = np.zeros(ir_frames, dtype=np.float64)
        decay_f = max(2, int(round(ir_fps * 1.5)))
        for d in song_ir["drops"]:
            df = int(d["frame"])
            de = min(ir_frames, df + decay_f)
            if de > df:
                rel = np.arange(de - df, dtype=np.float64) / float(decay_f)
                drop_ir[df:de] = np.maximum(drop_ir[df:de], 1.0 - rel)

        ir_dur_sec = float(ir_frames) / ir_fps
        for f in range(seg_s, seg_e):
            local_sec = (f - seg_s) / float(fps)
            if local_sec < 0.0 or local_sec >= ir_dur_sec:
                continue
            ir_f = min(ir_frames - 1, max(0, int(round(local_sec * ir_fps))))
            e_dict = evaluate_energy_at(song_ir, ir_f)
            m_val = 0.45 * e_dict["total"] + 0.35 * chorus_ir[ir_f] + 0.20 * drop_ir[ir_f]
            music[f] = min(1.0, max(0.0, m_val))
            has_music[f] = True

    # フレームごとの総合盛り上がり度 (0..1)
    excitement_no_music = 0.40 * crowd + 0.35 * emotion + 0.25 * activity
    excitement_with_music = 0.30 * crowd + 0.25 * emotion + 0.20 * activity + 0.25 * music
    excitement = np.where(has_music, excitement_with_music, excitement_no_music)
    excitement = np.clip(excitement, 0.0, 1.0)

    win_frames = min(total_frames, max(1, int(round(window_sec * fps))))
    min_gap_frames = int(round(min_gap_sec * fps))
    max_snap_frames = int(round(2.0 * fps))
    boundaries = sorted(boundaries_set)

    # プレフィックス和＋単調デックにより厳密 O(T) で全スライド窓を採点（丸め誤差によるタイブレーク崩れを防止）
    csum = np.concatenate(([0.0], np.cumsum(excitement)))
    win_means = (csum[win_frames:] - csum[:-win_frames]) / float(win_frames)
    win_maxs = _sliding_window_max(excitement, win_frames)
    masked_scores = np.round(np.clip(0.70 * win_means + 0.30 * win_maxs, 0.0, 1.0), 6)
    n_win = len(masked_scores)

    # O(top_k * T) の決定的貪欲抽出（np.argmax は同点時最小インデックスを返すため開始フレーム昇順が保証される）
    selected_spans: list[tuple[int, int]] = []
    for _ in range(top_k):
        best_idx = int(np.argmax(masked_scores))
        if masked_scores[best_idx] < 0.0:
            break
        s0 = best_idx
        e0 = s0 + win_frames
        if snap_to_event and total_frames > win_frames:
            s_fin, e_fin = _snap_window_to_boundaries(
                s0,
                e0,
                total_frames=total_frames,
                boundaries=boundaries,
                max_snap_frames=max_snap_frames,
                selected=selected_spans,
                min_gap_frames=min_gap_frames,
            )
        else:
            s_fin, e_fin = s0, e0
        selected_spans.append((s_fin, e_fin))
        # 既選択区間と min_gap_frames 未満で競合する開始位置を一括マスク (-1.0)
        ban_lo = max(0, s_fin - min_gap_frames - win_frames + 1)
        ban_hi = min(n_win, e_fin + min_gap_frames)
        if ban_hi > ban_lo:
            masked_scores[ban_lo:ban_hi] = -1.0

    # 最終スパンに対して実際の確定スコア・内訳・ピーク・推薦理由を計算しランク付け
    scored_items = []
    for s_fin, e_fin in selected_spans:
        seg_exc = excitement[s_fin:e_fin]
        seg_mean = float(np.mean(seg_exc))
        seg_max = float(np.max(seg_exc))
        final_score = float(np.clip(0.70 * seg_mean + 0.30 * seg_max, 0.0, 1.0))
        peak_rel = int(np.argmax(seg_exc))
        peak_f = s_fin + peak_rel
        breakdown = {
            "crowd": round(float(np.mean(crowd[s_fin:e_fin])), 4),
            "emotion": round(float(np.mean(emotion[s_fin:e_fin])), 4),
            "activity": round(float(np.mean(activity[s_fin:e_fin])), 4),
            "music": round(float(np.mean(music[s_fin:e_fin])), 4),
        }
        reasons, included_ids = _build_reasons(
            events, s_fin, e_fin, spf, breakdown, aligned_song_ev, song_ir, fps
        )
        scored_items.append(
            {
                "startFrame": s_fin,
                "endFrame": e_fin,
                "durationFrames": e_fin - s_fin,
                "startSec": round(s_fin / float(fps), 3),
                "endSec": round(e_fin / float(fps), 3),
                "durationSec": round((e_fin - s_fin) / float(fps), 3),
                "score": round(final_score, 4),
                "peakFrame": peak_f,
                "peakSec": round(peak_f / float(fps), 3),
                "breakdown": breakdown,
                "reasons": reasons,
                "includedEventIds": included_ids,
                "compileArgs": {
                    "startFrame": s_fin,
                    "endFrame": e_fin,
                    "profile": profile,
                    "tier": tier,
                    "cameraPreset": camera_preset,
                },
            }
        )

    scored_items.sort(key=lambda item: (-item["score"], item["startFrame"]))
    highlights = []
    for rank, item in enumerate(scored_items, start=1):
        highlights.append({"rank": rank, **item})

    report = {
        "schemaVersion": 1,
        "kind": "replay_highlight_report",
        "sessionId": header["sessionId"],
        "logSha256": parsed_log["logSha256"],
        "fps": fps,
        "totalFrames": total_frames,
        "durationSeconds": round(total_frames / float(fps), 3),
        "windowSec": round(float(window_sec), 3),
        "minGapSec": round(float(min_gap_sec), 3),
        "topK": top_k,
        "songIrSha256": song_ir_sha256,
        "highlights": highlights,
    }
    return validate_highlight_report(report)


def run_highlights_cli(args) -> int:
    """`cpu-render replay highlights` の実行エントリポイント。"""
    from replay_log import compile_replay, load_and_validate_log

    require(
        (args.compile_scene is None) == (args.compile_dir is None),
        "$.compile",
        "--compile-scene と --compile-dir は必ず両方同時に指定してください",
    )
    out_path = Path(args.out).resolve() if args.out is not None else None
    if out_path is not None:
        require(
            not out_path.exists(),
            "$.out",
            f"既存ファイル保護のため新しい出力先を指定してください: {out_path}",
        )
    compile_dir = Path(args.compile_dir).resolve() if args.compile_dir is not None else None
    if compile_dir is not None:
        require(
            not compile_dir.exists() or (compile_dir.is_dir() and not any(compile_dir.iterdir())),
            "$.compileDir",
            f"既存ファイル保護のため空または新規の --compile-dir を指定してください: {compile_dir}",
        )
        if out_path is not None:
            require(
                out_path != compile_dir and compile_dir not in out_path.parents,
                "$.out",
                "--out は --compile-dir の外側に指定してください",
            )

    parsed = load_and_validate_log(args.log)

    song_ir = None
    song_ir_sha = None
    if args.song_ir is not None:
        sp = Path(args.song_ir).resolve()
        require(sp.is_file(), "$.songIr", f"Song Structure IR が見つかりません: {sp}")
        raw_ir = _read_json_bytes_bounded(sp, "$.songIr")
        song_ir_sha = hashlib.sha256(raw_ir).hexdigest()
        song_ir = validate_song_structure(_loads_strict_json(raw_ir))

    report = extract_replay_highlights(
        parsed,
        top_k=args.top_k,
        window_sec=args.window_sec,
        min_gap_sec=args.min_gap_sec,
        song_ir=song_ir,
        song_ir_sha256=song_ir_sha,
        song_event_id=args.song_event_id,
        profile=args.profile,
        tier=args.tier,
        camera_preset=args.camera_preset,
        snap_to_event=not args.no_snap_to_event,
    )

    compiled_clips = []
    owns_compile_dir = False
    created_dirs: list[Path] = []
    if compile_dir is not None:
        try:
            compile_dir.mkdir(parents=True, exist_ok=False)
            owns_compile_dir = True
        except FileExistsError:
            require(
                compile_dir.is_dir() and not any(compile_dir.iterdir()),
                "$.compileDir",
                f"既存ファイル保護のため空または新規の --compile-dir を指定してください: {compile_dir}",
            )
        try:
            for hl in report["highlights"]:
                clip_dir = compile_dir / f"clip_{hl['rank']:02d}"
                # 排他的にディレクトリ所有権を確保してから登録し、並行実行時の他プロセス出力削除を防ぐ
                try:
                    clip_dir.mkdir(exist_ok=False)
                except FileExistsError as exc:
                    raise ValueError(
                        f"既存出力保護のため新しい --compile-dir を指定してください（重複: {clip_dir}）"
                    ) from exc
                created_dirs.append(clip_dir)
                c_args = hl["compileArgs"]
                res = compile_replay(
                    args.log,
                    scene_path=args.compile_scene,
                    out_dir=clip_dir,
                    node_name=args.node,
                    tier=c_args["tier"],
                    profile=c_args["profile"],
                    camera_preset=c_args["cameraPreset"],
                    start_frame=c_args["startFrame"],
                    end_frame=c_args["endFrame"],
                )
                require(
                    res["logSha256"] == report["logSha256"],
                    "$.log",
                    "ハイライト抽出後にリプレイログが更新されたためコンパイルを中断しました",
                )
                compiled_clips.append(
                    {"rank": hl["rank"], "outDir": res["outDir"], "stage": res["stage"], "cueSheet": res["cueSheet"]}
                )
        except Exception:
            for d in created_dirs:
                shutil.rmtree(d, ignore_errors=True)
            if owns_compile_dir and compile_dir.exists():
                shutil.rmtree(compile_dir, ignore_errors=True)
            raise

    if out_path is not None:
        try:
            _write_new_json_atomic(out_path, report)
        except Exception:
            for d in created_dirs:
                shutil.rmtree(d, ignore_errors=True)
            if owns_compile_dir and compile_dir is not None and compile_dir.exists():
                shutil.rmtree(compile_dir, ignore_errors=True)
            raise

    payload = {"ok": True, **report}
    if out_path is not None:
        payload["out"] = str(out_path)
    if compiled_clips:
        payload["compiledClips"] = compiled_clips
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    return 0
