"""ライブMCと本体最新機能(performance.py / replay_log.py)を接続する統合ヘルパー。"""

import hashlib
import json
import os
from pathlib import Path

from mc_director import build_performance_annotations
from performance import apply_to_scene, build_performance


def _file_sha256(path):
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _tune_performance_for_mc(perf_doc, cue_sheet):
    """Opus §3 チューニング: セグメント種別ごとの軸別減衰（Talking/短ループ/ワンショット）＋発話前吸気を付与する。"""
    import math

    mt = perf_doc["motionTrack"]
    frames = int(perf_doc["frames"])

    # Opus §3 表: Talking / 短ループ(wave, clap, hands_up) / ワンショット(point_audience, bow) で軸別スケールを切替
    profile_talk = {
        "spineSwayRad": 0.25,
        "chestPitchRad": 0.50,
        "shoulderLiftRad": 0.40,
        "headPitchRad": 0.40,
        "headYawRad": 0.40,
        "cameraGazeWeight": 0.0,
    }
    profile_loop = {
        "spineSwayRad": 0.60,
        "chestPitchRad": 0.50,
        "shoulderLiftRad": 0.40,
        "headPitchRad": 0.60,
        "headYawRad": 0.60,
        "cameraGazeWeight": 0.0,
    }
    profile_oneshot = {
        "spineSwayRad": 0.15,
        "chestPitchRad": 0.30,
        "shoulderLiftRad": 0.20,
        "headPitchRad": 0.30,
        "headYawRad": 0.30,
        "cameraGazeWeight": 0.0,
    }

    # スコア上の move 割り当てからフレームごとのプロファイルを決定
    frame_prof = [profile_talk] * frames
    score = cue_sheet.get("score") or {}
    fps = float(cue_sheet.get("fps", 30))
    bpm = float(score.get("music", {}).get("bpm", 120.0))
    bpf = bpm / (60.0 * fps)
    clips = score.get("clips") or {}
    for sec in score.get("sections", []):
        for mv in sec.get("moves", []):
            f0 = max(0, int(round(float(mv["startBeat"]) / bpf)))
            f1 = min(frames, int(round(float(mv["endBeat"]) / bpf)))
            mkey = str(mv.get("move", "")).lower()
            src_file = Path(clips.get(mv.get("move", ""), {}).get("file", "")).stem.lower()
            tag = mkey + " " + src_file
            if any(k in tag for k in ("wave", "waving", "clap", "clapping", "hands_up", "cheering")):
                prof = profile_loop
            elif any(k in tag for k in ("point", "bow", "thankful")):
                prof = profile_oneshot
            else:
                prof = profile_talk
            for f in range(f0, f1):
                frame_prof[f] = prof

    for key in ("spineSwayRad", "chestPitchRad", "shoulderLiftRad", "headPitchRad", "headYawRad", "cameraGazeWeight"):
        if key in mt:
            arr = mt[key]
            mt[key] = [round(float(arr[f]) * frame_prof[f][key], 6) for f in range(min(frames, len(arr)))]

    # 2. 発話前の吸気（直前の無音が10f以上の文: onset-12f〜onset-2f に胸-2.0°・肩+1.2°・頭+1.0°）
    prev_end = -999
    for item in cue_sheet.get("lines", []):
        onset = int(item["start_frame"])
        if onset - prev_end >= 10:
            a = max(0, onset - 12)
            peak = max(a + 1, onset - 2)
            b = min(frames, onset + 14)
            for f in range(a, b):
                if f <= peak:
                    u = (f - a) / max(1, peak - a)
                    w = u * u * (3.0 - 2.0 * u)
                else:
                    u = (f - peak) / max(1, b - peak)
                    w = 1.0 - u * u * (3.0 - 2.0 * u)
                mt["chestPitchRad"][f] = round(mt["chestPitchRad"][f] - math.radians(2.0) * w, 6)
                mt["shoulderLiftRad"][f] = round(mt["shoulderLiftRad"][f] + math.radians(1.2) * w, 6)
                mt["headPitchRad"][f] = round(mt["headPitchRad"][f] + math.radians(1.0) * w, 6)
        prev_end = int(item["end_frame"])
    return perf_doc


def apply_mc_performance(
    dry_voice_wav,
    scene_path,
    cue_sheet,
    *,
    node="sophia",
    out_dir=None,
    intensity=0.85,
    expression_scale=0.50,
    protect_mouth_overrides=True,
    mc_tuning=True,
):
    """MCのドライ発話音声から Performance IR を生成し、既存Mixamo/choreoと表情へ非破壊合成する。"""
    scene_path = Path(scene_path).resolve()
    target_dir = Path(out_dir).resolve() if out_dir is not None else scene_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)

    annotations = build_performance_annotations(cue_sheet)
    perf_doc = build_performance(
        audio_path=Path(dry_voice_wav).resolve(),
        fps=int(cue_sheet["fps"]),
        frames=int(cue_sheet["total_frames"]),
        annotations=annotations,
        scene_path=scene_path,
        default_emotion="happy",
    )
    if mc_tuning:
        _tune_performance_for_mc(perf_doc, cue_sheet)
    perf_path = target_dir / f"{scene_path.stem}.performance.json"
    perf_path.write_text(json.dumps(perf_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    out_scene = target_dir / f"{scene_path.stem}_perf.json"
    applied = apply_to_scene(
        perf_path,
        scene_path,
        node_name=node,
        out_scene_path=out_scene,
        intensity=intensity,
        expression_scale=expression_scale,
    )

    _prune_unknown_expressions(Path(applied["scene"]), node)
    if protect_mouth_overrides:
        _guard_mouth_override_expressions(Path(applied["scene"]), node)

    return applied | {"performance": str(perf_path), "performance_doc": perf_doc}


def _prune_unknown_expressions(scene_path, node_name):
    """対象VRMモデルに定義されていない表情名を最終シーンから除去し、読込エラーを防ぐ。"""
    from expression import ExpressionSet
    from gltf import Model

    doc = json.loads(scene_path.read_text(encoding="utf-8"))
    node = doc.get("nodes", {}).get(node_name, {})
    exprs = node.get("expressions")
    model_rel = node.get("model")
    if not exprs or not model_rel:
        return
    model_path = (scene_path.parent / model_rel).resolve()
    if not model_path.is_file():
        return
    valid = set(ExpressionSet(Model(model_path)).items)
    unknown = [k for k in exprs if k not in valid]
    if unknown:
        for k in unknown:
            exprs.pop(k, None)
        scene_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _encode_exact_zero_track(arr):
    """ゼロ区間の境界を絶対に間引かず、補間結果がゼロ区間で厳密 0.0 になる LINEAR トラックを返す。

    VRM 1.0 の override='block' は weight > 0（0.000001 でも）で発動するため、
    Douglas-Peucker 近似の tol による 0 区間への微小滲み出しを完全に防ぐ。
    """
    vals = [0.0 if float(v) <= 1e-6 else round(min(1.0, float(v)), 4) for v in arr]
    n = len(vals)
    if n == 0:
        return {"interpolation": "LINEAR", "keys": [{"frame": 0, "value": 0.0}]}
    keys = [{"frame": 0, "value": vals[0]}]
    for f in range(1, n - 1):
        # ゼロ境界・勾配変化点はすべて保持（ゼロ区間の中間だけ安全に間引く）
        if vals[f] == 0.0 and vals[f - 1] == 0.0 and vals[f + 1] == 0.0:
            continue
        if vals[f] == vals[f - 1] == vals[f + 1]:
            continue
        keys.append({"frame": f, "value": vals[f]})
    if n > 1:
        keys.append({"frame": n - 1, "value": vals[-1]})
    return {"interpolation": "LINEAR", "keys": keys}


def _guard_mouth_override_expressions(scene_path, node_name):
    """VRMの overrideMouth='block' を持つ感情トラックが口パク発話フレームを潰さないよう自動調整する。"""
    import numpy as np
    from expression import MOUTH, ExpressionSet
    from gltf import Model
    from performance import _compress_keys, _eval_track_array

    doc = json.loads(scene_path.read_text(encoding="utf-8"))
    node = doc.get("nodes", {}).get(node_name, {})
    exprs = node.get("expressions")
    model_rel = node.get("model")
    if not exprs or not model_rel:
        return
    if not any(v in exprs for v in MOUTH):
        return
    model_path = (scene_path.parent / model_rel).resolve()
    if not model_path.is_file():
        return

    frames = int(doc["frames"])
    lip_max = np.zeros(frames, dtype=np.float64)
    for v in MOUTH:
        if v in exprs:
            lip_max = np.maximum(lip_max, _eval_track_array(exprs[v], frames))
    raw_speaking = lip_max > 0.015
    if not np.any(raw_speaking):
        return
    # Opusチューニング: 発話中の細かい隙間(±5コマ)を埋め、15コマ未満の短い無音では笑顔を上げないヒステリシス
    margin = 5
    speaking = np.convolve(raw_speaking.astype(np.int32), np.ones(margin * 2 + 1, dtype=np.int32), mode="same") > 0
    gate = np.zeros(frames, dtype=np.float64)
    # 連続する無音区間を抽出し、15コマ以上だけ「3コマ遅れ → 9コマ ease-out → 0.65上限 → 5コマ前フェードアウト」
    f = 0
    while f < frames:
        if speaking[f]:
            f += 1
            continue
        s = f
        while f < frames and not speaking[f]:
            f += 1
        e = f
        if (e - s) < 15:
            continue
        a = s + 3
        b = e - 5 if e < frames else e
        if b <= a:
            continue
        for t in range(a, b):
            rise = min(1.0, (t - a + 1) / 9.0)
            rise = rise * (2.0 - rise)  # ease-out
            fall = min(1.0, (b - t) / 5.0) if e < frames else 1.0
            gate[t] = 0.65 * min(rise, fall)

    es = ExpressionSet(Model(model_path))
    changed = False
    # まず対象モデルに存在しない表情（apply_to_scene が追加した未知プリセット等）を除去
    for unknown_k in [k for k in list(exprs) if k not in es.items]:
        exprs.pop(unknown_k, None)
        changed = True
    brow_map = {
        "happy": "brow_happy",
        "relaxed": "brow_relaxed",
        "surprised": "brow_surprised",
        "angry": "brow_angry",
        "sad": "brow_sad",
    }
    for name in list(exprs):
        item = es.items.get(name)
        if item is None or item.overrides[2] != "block":
            continue
        arr = _eval_track_array(exprs[name], frames)
        brow_name = brow_map.get(name)
        if brow_name and brow_name in es.items and es.items[brow_name].overrides[2] == "none":
            base_brow = _eval_track_array(exprs[brow_name], frames) if brow_name in exprs else np.zeros(frames)
            merged_brow = np.clip(np.maximum(base_brow, arr * 0.85), 0.0, 1.0)
            exprs[brow_name] = _compress_keys(merged_brow, tol=0.005)
        arr = arr * gate
        arr[speaking] = 0.0
        # 厳密ゼロ保持エンコード（0.000001の滲み出しで overrideMouth='block' が発動するのを完全防止）
        exprs[name] = _encode_exact_zero_track(arr)
        changed = True
    if changed:
        scene_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def record_mc_turn(writer, envelope, cue_sheet, *, start_frame=0):
    """MC 1ターン分を ReplayLogWriter へ正式イベント(mc_utterance / crowd_reaction / camera_cue)として記録する。

    戻り値は次のメインイベント開始フレーム (start_frame + duration_frames)。
    """
    log_dir = writer.path.resolve().parent
    turn_id = str(envelope["turn_id"])
    # 発話前後・発話間の無音も含むターン総尺をそのまま保持する
    duration_frames = int(cue_sheet["total_frames"])
    cue_lines = cue_sheet.get("lines", [])

    tts_records = []
    for idx, item in enumerate(envelope["tts"]):
        wav_p = Path(item["wav"])
        rel_wav = os.path.relpath(wav_p.resolve(), log_dir) if wav_p.is_file() else str(item["wav"])
        rec_t = {
            "wav": rel_wav,
            "samples": int(item["samples"]),
            "sha256": _file_sha256(wav_p),
        }
        if idx < len(cue_lines) and "start_frame" in cue_lines[idx]:
            rec_t["offsetFrames"] = int(cue_lines[idx]["start_frame"])
        tts_records.append(rec_t)

    writer.append_event(
        {
            "eventId": f"mc-{turn_id}",
            "type": "mc_utterance",
            "startFrame": int(start_frame),
            "durationFrames": duration_frames,
            "turnId": turn_id,
            "seed": int(envelope["seed"]),
            "nextSongId": envelope.get("next_song_id"),
            "pickedComment": envelope.get("picked_comment"),
            "lines": envelope["lines"],
            "tts": tts_records,
        }
    )

    # カメラ切替イベント（MC内ローカルフレームをグローバルフレームへオフセット・duration内に収める）
    for idx, shot in enumerate(cue_sheet.get("shots", [])):
        local_f = min(duration_frames - 1, int(shot["start"]))
        writer.append_event(
            {
                "eventId": f"cam-{turn_id}-{idx:02d}",
                "type": "camera_cue",
                "startFrame": int(start_frame) + local_f,
                "camera": str(shot["camera"]),
            }
        )

    # 観客リアクションイベント
    for idx, ev in enumerate(cue_sheet.get("crowd_events", [])):
        if ev.get("cue") == "none":
            continue
        local_f = min(duration_frames - 1, int(ev["frame"]))
        dur = min(duration_frames - local_f, 54 if ev["cue"] == "cheer" else (42 if ev["cue"] == "clap" else 30))
        if dur < 1:
            continue
        writer.append_event(
            {
                "eventId": f"crowd-{turn_id}-{idx:02d}",
                "type": "crowd_reaction",
                "startFrame": int(start_frame) + local_f,
                "durationFrames": dur,
                "cue": str(ev["cue"]),
                "intensity": round(min(1.0, float(ev.get("scale", 1.0)) * 0.85), 3),
                "comment": envelope.get("picked_comment") if idx == 0 else None,
            }
        )

    return int(start_frame) + duration_frames
