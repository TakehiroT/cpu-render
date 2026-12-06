"""ライブ配信の入力イベントをJSONLへ決定論記録し、後日4KアーカイブMVや縦型Shortsへ再コンパイルする基盤。"""

import copy
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator

from blink import rebase_scene
from expression import BLINK, LOOK, MOUTH
from performance import EMOTION_PRESETS, EMOTION_WEIGHTS, _compress_keys, _eval_track_array
from scene_io import read_json, require
from scene_output import staged_outputs

ARCHIVE_TIERS = {
    "archive_4k": {
        "resolution": [3840, 2160],
        "samples": 4,
        "shading": "sample",
        "shadowMap": 2048,
    },
    "hq_1080p": {
        "resolution": [1920, 1080],
        "samples": 4,
        "shading": "sample",
        "shadowMap": 1024,
    },
    "fast_1080p": {
        "resolution": [1920, 1080],
        "samples": 2,
        "shading": "pixel",
        "shadowMap": 1024,
    },
    "preview_540p": {
        "resolution": [960, 540],
        "samples": 2,
        "shading": "pixel",
        "shadowMap": 512,
    },
}

CAMERA_PRESETS = ("preserve", "dynamic", "closeup", "wide")
PROFILES = ("mv_16x9", "shorts_9x16")
TIME_DEPENDENT_SCENE_KEYS = ("timeline", "audio", "lyrics", "captions", "stageEffects")
TIME_DEPENDENT_NODE_KEYS = ("choreo", "clips", "springBone", "lookAt")


@lru_cache(maxsize=1)
def _validators_by_type():
    """oneOf の各イベント型ごとに独立した Draft202012Validator を構築し、具体的なフィールド単位エラーを返す。"""
    schema_path = Path(__file__).with_name("replay_log.schema.json")
    root = json.loads(schema_path.read_text(encoding="utf-8"))
    by_type = {}
    for branch in root["oneOf"]:
        kind = branch["properties"]["type"]["const"]
        by_type[kind] = Draft202012Validator(branch)
    return by_type


def validate_record(record, *, line_no=1):
    """JSONL の 1 行（1 イベント）を type 別サブスキーマで検証する。"""
    if not isinstance(record, dict):
        raise ValueError(f"リプレイログ {line_no}行目 スキーマ違反 ($): オブジェクトが必要です")
    kind = record.get("type")
    validators = _validators_by_type()
    if not isinstance(kind, str) or kind not in validators:
        raise ValueError(
            f"リプレイログ {line_no}行目 スキーマ違反 (type): 未知または欠損したイベント種別です: {kind!r}"
        )
    errors = sorted(
        validators[kind].iter_errors(record),
        key=lambda e: [str(p) for p in e.path],
    )
    if errors:
        e = errors[0]
        path = ".".join(map(str, e.path)) or "$"
        raise ValueError(f"リプレイログ {line_no}行目 スキーマ違反 ({path}): {e.message}")
    return record


def _validate_event_semantics(rec, *, header, last_main_end, seen_ids, line_no):
    """ライターとローダーで共通利用するイベント意味論検証。新しい last_main_end を返す。"""
    eid = rec["eventId"]
    require(
        eid not in seen_ids,
        f"$.lines[{line_no}].eventId",
        f"重複した eventId です: {eid}",
    )
    require(
        rec["type"] != "session_header",
        f"$.lines[{line_no}].type",
        "session_header は1行目に1回だけ記述してください",
    )
    spf = int(header["samplesPerFrame"])
    kind = rec["type"]
    new_last_end = last_main_end

    if kind == "mc_utterance":
        require(
            len(rec["lines"]) == len(rec["tts"]),
            f"$.lines[{line_no}].tts",
            f"lines({len(rec['lines'])}) と tts({len(rec['tts'])}) の件数が一致しません",
        )
        if rec["pickedComment"] is None:
            require(
                not any(line.get("shows_comment", False) for line in rec["lines"]),
                f"$.lines[{line_no}].lines",
                "pickedComment が null のとき shows_comment はすべて false にしてください",
            )
        total_samples = 0
        has_offsets = any("offsetFrames" in t_item for t_item in rec["tts"])
        prev_end_f = 0
        dur_f = int(rec["durationFrames"])
        for j, t_item in enumerate(rec["tts"]):
            s = int(t_item["samples"])
            require(
                s % spf == 0,
                f"$.lines[{line_no}].tts[{j}].samples",
                f"TTSサンプル数({s})は samplesPerFrame({spf}) の整数倍が必要です",
            )
            seg_f = s // spf
            if has_offsets:
                off_f = int(t_item.get("offsetFrames", prev_end_f))
                require(
                    off_f >= prev_end_f and off_f + seg_f <= dur_f,
                    f"$.lines[{line_no}].tts[{j}].offsetFrames",
                    f"発話区間 [{off_f}, {off_f + seg_f}) が直前終端({prev_end_f})またはターン尺({dur_f})と不整合です",
                )
                prev_end_f = off_f + seg_f
            total_samples += s
        if not has_offsets:
            expected_samples = dur_f * spf
            require(
                total_samples == expected_samples,
                f"$.lines[{line_no}].durationFrames",
                f"TTS合計サンプル({total_samples})が durationFrames*spf({expected_samples})と一致しません",
            )
        start_f = int(rec["startFrame"])
        require(
            start_f >= last_main_end,
            "$.timeline",
            f"イベント {eid} の開始フレーム({start_f})が先行区間終了({last_main_end})と重複または逆転しています",
        )
        new_last_end = start_f + int(rec["durationFrames"])
    elif kind == "song_segment":
        start_f = int(rec["startFrame"])
        require(
            start_f >= last_main_end,
            "$.timeline",
            f"イベント {eid} の開始フレーム({start_f})が先行区間終了({last_main_end})と重複または逆転しています",
        )
        new_last_end = start_f + int(rec["durationFrames"])

    return new_last_end


def _serialize_jsonl_line(rec):
    """JSONL 1行として安全に直列化する（Unicode 行区切り U+2028/U+2029/U+0085 を明示エスケープ）。"""
    text = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
    return (
        text.replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
        .replace("\u0085", "\\u0085")
        + "\n"
    )


def load_and_validate_log(log_path):
    """JSONL リプレイログ全体を読み込み、時系列整合・サンプル境界・ID一意性を検証する。"""
    log_path = Path(log_path)
    raw_bytes = log_path.read_bytes()
    log_sha = hashlib.sha256(raw_bytes).hexdigest()
    # str.splitlines() は U+2028/U+2029/U+0085 で分割してしまうため、LF(\n) のみで行区切りする
    raw_lines = raw_bytes.decode("utf-8").split("\n")

    records = []
    seen_ids = set()
    header = None
    last_main_end = -1
    non_empty_seen = 0

    for real_line_no, raw in enumerate(raw_lines, start=1):
        text = raw.rstrip("\r")
        if not text.strip():
            continue
        non_empty_seen += 1
        try:
            rec = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"リプレイログ {real_line_no}行目のJSON構文が不正です: {exc}"
            ) from exc
        validate_record(rec, line_no=real_line_no)

        if non_empty_seen == 1:
            require(
                rec["type"] == "session_header",
                f"$.lines[{real_line_no}].type",
                "1行目は session_header である必要があります",
            )
            require(
                rec["sampleRate"] == rec["fps"] * rec["samplesPerFrame"],
                f"$.lines[{real_line_no}].samplesPerFrame",
                f"sampleRate({rec['sampleRate']}) は fps({rec['fps']}) * samplesPerFrame({rec['samplesPerFrame']}) と一致する必要があります",
            )
            header = rec
            seen_ids.add(rec["eventId"])
        else:
            last_main_end = _validate_event_semantics(
                rec,
                header=header,
                last_main_end=last_main_end,
                seen_ids=seen_ids,
                line_no=real_line_no,
            )
            seen_ids.add(rec["eventId"])
        records.append(rec)

    require(header is not None, "$.log", "空のリプレイログです")
    events = records[1:]
    max_frame = 0
    for ev in events:
        if "durationFrames" in ev:
            max_frame = max(max_frame, int(ev["startFrame"]) + int(ev["durationFrames"]))
        elif "startFrame" in ev:
            max_frame = max(max_frame, int(ev["startFrame"]) + 1)

    counts = {}
    for ev in events:
        counts[ev["type"]] = counts.get(ev["type"], 0) + 1

    return {
        "logPath": str(log_path),
        "logSha256": log_sha,
        "header": header,
        "events": events,
        "totalFrames": max_frame,
        "durationSeconds": round(max_frame / float(header["fps"]), 3),
        "eventCounts": counts,
    }


class ReplayLogWriter:
    """配信ランタイムから決定論リプレイログへ1イベントずつ安全に記録する新規ファイル専用ライター。"""

    def __init__(self, path, *, fsync=False):
        self.path = Path(path)
        self.fsync = bool(fsync)
        self._header = None
        self._seen_ids = set()
        self._line_no = 0
        self._last_main_end = -1

    def write_header(
        self,
        *,
        session_id,
        node="sophia",
        fps=30,
        sample_rate=48000,
        seed=42,
        base_scene=None,
        created_at=None,
        event_id="header",
    ):
        require(self._header is None, "$.header", "session_header は既に書き込み済みです")
        require(
            isinstance(fps, int) and not isinstance(fps, bool) and 1 <= fps <= 120,
            "$.fps",
            f"fps は 1〜120 の整数が必要です: {fps!r}",
        )
        require(
            isinstance(sample_rate, int)
            and not isinstance(sample_rate, bool)
            and sample_rate > 0
            and sample_rate % fps == 0,
            "$.sampleRate",
            f"sampleRate({sample_rate}) は fps({fps}) で割り切れる正の整数が必要です",
        )
        rec = {
            "version": 1,
            "eventId": str(event_id),
            "type": "session_header",
            "sessionId": str(session_id),
            "fps": int(fps),
            "sampleRate": int(sample_rate),
            "samplesPerFrame": int(sample_rate // fps),
            "seed": int(seed),
            "node": str(node),
            "baseScene": str(base_scene) if base_scene is not None else None,
            "createdAt": str(created_at) if created_at is not None else None,
        }
        validate_record(rec, line_no=1)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # 既存ログ破壊を防ぐため排他新規作成("x")でヘッダを書き込む
        line = _serialize_jsonl_line(rec)
        try:
            with self.path.open("x", encoding="utf-8") as fp:
                fp.write(line)
                fp.flush()
                if self.fsync:
                    os.fsync(fp.fileno())
        except FileExistsError as exc:
            raise ValueError(f"既存のリプレイログは上書きできません: {self.path}") from exc
        self._line_no = 1
        self._header = rec
        self._seen_ids.add(rec["eventId"])
        return rec

    def append_event(self, record):
        require(self._header is not None, "$.header", "先に write_header を呼んでください")
        rec = copy.deepcopy(record)
        rec.setdefault("version", 1)
        next_line = self._line_no + 1
        validate_record(rec, line_no=next_line)
        new_last_end = _validate_event_semantics(
            rec,
            header=self._header,
            last_main_end=self._last_main_end,
            seen_ids=self._seen_ids,
            line_no=next_line,
        )
        line = _serialize_jsonl_line(rec)
        with self.path.open("a", encoding="utf-8") as fp:
            fp.write(line)
            fp.flush()
            if self.fsync:
                os.fsync(fp.fileno())
        # ディスク書き込み成功後にのみ内部状態を確定させる
        self._line_no = next_line
        self._last_main_end = new_last_end
        self._seen_ids.add(rec["eventId"])
        return rec


def _select_slice_window(parsed, *, event_id=None, start_frame=None, end_frame=None):
    """リプレイ全体の範囲または指定イベント／フレーム区間の切り抜き範囲 [s, e) を決定する。"""
    total = int(parsed["totalFrames"])
    require(total > 0, "$.log", "再コンパイル対象のフレームがありません")
    if event_id is not None:
        require(
            start_frame is None and end_frame is None,
            "$.slice",
            "--event-id と --start-frame/--end-frame は同時に指定できません",
        )
        matched = [ev for ev in parsed["events"] if ev["eventId"] == event_id]
        require(bool(matched), "$.eventId", f"指定された eventId がログに見つかりません: {event_id}")
        ev = matched[0]
        s = int(ev["startFrame"])
        e = s + int(ev.get("durationFrames", 1))
        return s, e
    s = 0 if start_frame is None else int(start_frame)
    e = total if end_frame is None else int(end_frame)
    require(0 <= s < e <= total, "$.slice", f"切り抜き範囲 [{s}, {e}) が総フレーム {total} の範囲外です")
    return s, e


def _build_archive_shots(
    base_cameras, base_shots, events, slice_start, slice_end, *, camera_preset="preserve"
):
    """配信イベント列とカメラプリセットから決定論的な shots 配列を生成する。"""
    cam_names = list(base_cameras.keys())
    require(bool(cam_names), "$.cameras", "ベースシーンにカメラが定義されていません")
    default_cam = (
        base_shots[0]["camera"]
        if base_shots and base_shots[0].get("camera") in base_cameras
        else cam_names[0]
    )

    def _pick_cam(role):
        # 単語境界（_ / - 分割）で厳密一致を優先してカメラ名を解決する
        hints = {
            "closeup": ("closeup", "close", "face", "bust", "portrait", "tight"),
            "wide": ("wide", "full", "stage", "main", "front"),
            "side": ("side", "left", "right", "angle", "orbit", "diag"),
        }.get(role, ())
        for name in cam_names:
            tokens = set(name.lower().replace("-", "_").split("_"))
            if name.lower() in hints or tokens.intersection(hints):
                return name
        if role == "closeup" and len(cam_names) >= 2:
            return cam_names[1]
        if role == "side" and len(cam_names) >= 3:
            return cam_names[2]
        return default_cam

    if camera_preset == "closeup":
        return [{"camera": _pick_cam("closeup"), "start": 0}]
    if camera_preset == "wide":
        return [{"camera": _pick_cam("wide"), "start": 0}]

    if camera_preset == "preserve":
        # camera_cue が1件以上あれば配信ログのカメラ切替を優先（startFrame 安定ソート・同一フレーム後勝ち）。
        # camera_cue が0件の場合はベースシーンのスライス内ショット割りをそのまま保持する。
        cues = [
            (int(ev["startFrame"]), idx, ev)
            for idx, ev in enumerate(events)
            if ev["type"] == "camera_cue"
        ]
        cues.sort(key=lambda item: (item[0], item[1]))
        active_cam = default_cam
        for sh in base_shots or []:
            if int(sh.get("start", 0)) <= slice_start and sh.get("camera") in base_cameras:
                active_cam = sh["camera"]

        frame_to_cam = {}
        if cues:
            for f, _, ev in cues:
                cam = ev["camera"]
                require(
                    cam in base_cameras,
                    f"$.events.{ev['eventId']}.camera",
                    f"camera_cue のカメラ '{cam}' がベースシーンに定義されていません",
                )
                if f <= slice_start:
                    active_cam = cam
                elif f < slice_end:
                    frame_to_cam[f - slice_start] = cam
        else:
            for sh in base_shots or []:
                f = int(sh.get("start", 0))
                cam = sh.get("camera")
                if slice_start < f < slice_end and cam in base_cameras:
                    frame_to_cam[f - slice_start] = cam

        shots = [{"camera": active_cam, "start": 0}]
        for local_f in sorted(frame_to_cam):
            cam = frame_to_cam[local_f]
            if shots[-1]["camera"] != cam:
                shots.append({"camera": cam, "start": local_f})
        return shots

    # dynamic: MC はバスト/アップ寄り、楽曲はワイド、歓声や発話切替でリズムよくカット割り
    out_frames = slice_end - slice_start
    events_in_slice = [
        ev
        for ev in events
        if int(ev["startFrame"]) < slice_end
        and int(ev["startFrame"]) + int(ev.get("durationFrames", 1)) > slice_start
    ]
    raw_cuts = [(0, _pick_cam("wide"))]
    for ev in events_in_slice:
        ev_s = int(ev["startFrame"])
        local_s = max(0, ev_s - slice_start)
        if ev["type"] == "mc_utterance":
            raw_cuts.append((local_s, _pick_cam("closeup")))
            # 複数文の MC はイベント実中点（スライス補正後）でサイドへ切り替えて単調さを防ぐ
            if len(ev["lines"]) >= 3:
                mid = (ev_s + int(ev["durationFrames"]) // 2) - slice_start
                if 0 < mid < out_frames:
                    raw_cuts.append((mid, _pick_cam("side")))
        elif ev["type"] == "song_segment":
            raw_cuts.append((local_s, _pick_cam("wide")))
        elif ev["type"] == "crowd_reaction" and ev["cue"] in ("cheer", "clap") and ev["intensity"] >= 0.6:
            raw_cuts.append((local_s, _pick_cam("wide")))

    raw_cuts.sort(key=lambda x: x[0])
    dedup = {}
    for f, cam in raw_cuts:
        dedup[f] = cam
    shots = []
    for f in sorted(dedup):
        cam = dedup[f]
        if not shots or shots[-1]["camera"] != cam:
            shots.append({"camera": cam, "start": f})
    return shots


def _slice_expression_track(spec, total_frames, slice_start, slice_end):
    """ベースシーンの表情トラックをスライス範囲 [slice_start, slice_end) へシフト切り出しする。"""
    full = _eval_track_array(spec, max(total_frames, slice_end))
    sliced = full[slice_start:slice_end]
    return sliced


def _resolve_log_asset(raw_path, log_dir, out_dir):
    """ログ基準の相対アセットパスを出力ディレクトリ基準の相対パスへ正規化する。"""
    p = Path(raw_path)
    abs_p = p if p.is_absolute() else (log_dir / p).resolve()
    return os.path.relpath(abs_p, out_dir)


def compile_replay(
    log_path,
    *,
    scene_path,
    out_dir,
    node_name=None,
    tier="hq_1080p",
    profile="mv_16x9",
    camera_preset="preserve",
    event_id=None,
    start_frame=None,
    end_frame=None,
):
    """配信JSONLログから高画質アーカイブMVまたは縦9:16 Shorts用シーンJSONと音声キューシートを決定論生成する。"""
    require(tier in ARCHIVE_TIERS, "$.tier", f"未知の品質ティアです: {tier}")
    require(profile in PROFILES, "$.profile", f"未知のプロファイルです: {profile}")
    require(camera_preset in CAMERA_PRESETS, "$.cameraPreset", f"未知のカメラプリセットです: {camera_preset}")

    log_path = Path(log_path).resolve()
    parsed = load_and_validate_log(log_path)
    header = parsed["header"]
    fps = int(header["fps"])
    spf = int(header["samplesPerFrame"])
    target_node = node_name or header["node"]

    slice_start, slice_end = _select_slice_window(
        parsed, event_id=event_id, start_frame=start_frame, end_frame=end_frame
    )
    out_frames = slice_end - slice_start

    scene_path = Path(scene_path).resolve()
    out_dir = Path(out_dir).resolve()
    stage_out = out_dir / "stage.json"
    cue_out = out_dir / "cue_sheet.json"
    require(
        not stage_out.exists() and not cue_out.exists(),
        "$.outDir",
        f"既存出力保護のため新しい出力先を指定してください: {out_dir}",
    )

    scene_doc = read_json(scene_path)
    nodes = scene_doc.get("nodes", {})
    require(target_node in nodes, f"$.nodes.{target_node}", f"ノードが見つかりません: {target_node}")
    if "fps" in scene_doc:
        require(
            abs(float(scene_doc["fps"]) - float(fps)) < 1e-6,
            "$.fps",
            f"ベースシーンの fps({scene_doc['fps']}) がログの fps({fps}) と一致しません",
        )
    if slice_start > 0:
        # 途中切り抜き時にシフト未対応の時間依存要素が 0f 起点でズレて混入するのを防ぐ
        bad_scene = [k for k in TIME_DEPENDENT_SCENE_KEYS if scene_doc.get(k)]
        require(
            not bad_scene,
            "$.slice",
            f"途中切り抜き(startFrame={slice_start})では未シフトのシーン時間依存要素を含められません: {bad_scene}",
        )
        for n_name, n_doc in nodes.items():
            if not isinstance(n_doc, dict):
                continue
            bad_node = [k for k in TIME_DEPENDENT_NODE_KEYS if n_doc.get(k)]
            require(
                not bad_node,
                f"$.nodes.{n_name}",
                f"途中切り抜き(startFrame={slice_start})ではノード '{n_name}' に未シフトの時間依存要素を含められません: {bad_node}",
            )

    rebased = copy.deepcopy(scene_doc)
    rebase_scene(rebased, scene_path.parent, out_dir)

    tier_cfg = ARCHIVE_TIERS[tier]
    res_w, res_h = tier_cfg["resolution"]
    if profile == "shorts_9x16":
        res_w, res_h = res_h, res_w
    base_frames = int(rebased.get("frames", parsed["totalFrames"]))
    rebased["fps"] = fps
    rebased["frames"] = out_frames
    rebased["resolution"] = [res_w, res_h]
    rebased["samples"] = int(tier_cfg["samples"])
    rebased["shading"] = tier_cfg["shading"]
    if isinstance(rebased.get("light"), dict) and "shadowMap" in rebased["light"]:
        rebased["light"]["shadowMap"] = int(tier_cfg["shadowMap"])

    rebased["shots"] = _build_archive_shots(
        rebased.get("cameras", {}),
        scene_doc.get("shots", []),
        parsed["events"],
        slice_start,
        slice_end,
        camera_preset=camera_preset,
    )

    # MC 発話イベントの感情タグを VRM Expression トラックへ決定論展開（既存トラックはスライスシフトして温存）
    emo_mat = {p: np.zeros(out_frames, dtype=np.float64) for p in EMOTION_PRESETS}
    audio_cues = []
    crowd_cues = []
    included_events = []

    for ev in parsed["events"]:
        ev_s = int(ev["startFrame"])
        ev_e = ev_s + int(ev.get("durationFrames", 1))
        if ev_e <= slice_start or ev_s >= slice_end:
            continue
        included_events.append(ev["eventId"])
        if ev["type"] == "mc_utterance":
            cursor = ev_s
            for ln, t_item in zip(ev["lines"], ev["tts"]):
                seg_frames = int(t_item["samples"]) // spf
                seg_s = ev_s + int(t_item["offsetFrames"]) if "offsetFrames" in t_item else cursor
                seg_e = seg_s + seg_frames
                cursor = seg_e
                ov_s = max(seg_s, slice_start)
                ov_e = min(seg_e, slice_end)
                if ov_e <= ov_s:
                    continue
                local_a = ov_s - slice_start
                local_b = ov_e - slice_start
                weights = EMOTION_WEIGHTS.get(ln["emotion"], {})
                for preset, val in weights.items():
                    if preset in emo_mat:
                        emo_mat[preset][local_a:local_b] = np.maximum(
                            emo_mat[preset][local_a:local_b], float(val)
                        )
                audio_cues.append(
                    {
                        "eventId": ev["eventId"],
                        "kind": "mc_tts",
                        "wav": _resolve_log_asset(t_item["wav"], log_path.parent, out_dir),
                        "sha256": t_item.get("sha256"),
                        "startFrame": local_a,
                        "durationFrames": local_b - local_a,
                        "sourceOffsetSamples": (ov_s - seg_s) * spf,
                        "samples": (ov_e - ov_s) * spf,
                        "text": ln["text"],
                        "emotion": ln["emotion"],
                        "move": ln["move"],
                        "crowd": ln["crowd"],
                    }
                )
        elif ev["type"] == "crowd_reaction":
            ov_s = max(ev_s, slice_start)
            ov_e = min(ev_e, slice_end)
            crowd_cues.append(
                {
                    "eventId": ev["eventId"],
                    "startFrame": ov_s - slice_start,
                    "durationFrames": ov_e - ov_s,
                    "cue": ev["cue"],
                    "intensity": float(ev["intensity"]),
                    "comment": ev.get("comment"),
                }
            )
        elif ev["type"] == "song_segment":
            ov_s = max(ev_s, slice_start)
            ov_e = min(ev_e, slice_end)
            audio_cues.append(
                {
                    "eventId": ev["eventId"],
                    "kind": "song",
                    "songId": ev["songId"],
                    "title": ev.get("title"),
                    "audio": _resolve_log_asset(ev["audio"], log_path.parent, out_dir),
                    "audioSha256": ev.get("audioSha256"),
                    "choreo": _resolve_log_asset(ev["choreo"], log_path.parent, out_dir)
                    if ev.get("choreo")
                    else None,
                    "performance": _resolve_log_asset(ev["performance"], log_path.parent, out_dir)
                    if ev.get("performance")
                    else None,
                    "lyrics": _resolve_log_asset(ev["lyrics"], log_path.parent, out_dir)
                    if ev.get("lyrics")
                    else None,
                    "startFrame": ov_s - slice_start,
                    "durationFrames": ov_e - ov_s,
                    "sourceOffsetSamples": (ov_s - ev_s) * spf,
                    "samples": (ov_e - ov_s) * spf,
                }
            )

    protected = set(MOUTH) | set(BLINK) | set(LOOK)
    node_doc = rebased["nodes"][target_node]
    orig_exprs = dict(node_doc.get("expressions", {}))
    exprs = {}
    # 既存の口パク・まばたき・視線等のトラックもスライス範囲 [slice_start, slice_end) へ正確にシフトする
    for name, spec in orig_exprs.items():
        if slice_start > 0 or out_frames != base_frames:
            shifted = _slice_expression_track(spec, base_frames, slice_start, slice_end)
            exprs[name] = _compress_keys(shifted, tol=0.004)
        else:
            exprs[name] = spec

    applied_emotions = []
    for preset in EMOTION_PRESETS:
        if preset in protected or float(emo_mat[preset].max()) < 0.01:
            continue
        if preset in exprs:
            base_arr = _eval_track_array(exprs[preset], out_frames)
            merged = np.clip(np.maximum(base_arr, emo_mat[preset]), 0.0, 1.0)
        else:
            merged = np.clip(emo_mat[preset], 0.0, 1.0)
        exprs[preset] = _compress_keys(merged, tol=0.005)
        applied_emotions.append(preset)
    if exprs:
        node_doc["expressions"] = exprs

    cue_sheet = {
        "version": 1,
        "sessionId": header["sessionId"],
        "seed": int(header["seed"]),
        "logSha256": parsed["logSha256"],
        "fps": fps,
        "sampleRate": int(header["sampleRate"]),
        "samplesPerFrame": spf,
        "slice": {"startFrame": slice_start, "endFrame": slice_end, "frames": out_frames},
        "profile": profile,
        "tier": tier,
        "resolution": [res_w, res_h],
        "cameraPreset": camera_preset,
        "node": target_node,
        "includedEvents": included_events,
        "appliedExpressions": sorted(applied_emotions),
        "audioCues": audio_cues,
        "crowdCues": crowd_cues,
    }

    with staged_outputs([stage_out, cue_out]) as (tmp_stage, tmp_cue):
        tmp_stage.write_text(
            json.dumps(rebased, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        tmp_cue.write_text(
            json.dumps(cue_sheet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    return {
        "ok": True,
        "outDir": str(out_dir),
        "stage": str(stage_out),
        "cueSheet": str(cue_out),
        "logSha256": parsed["logSha256"],
        "frames": out_frames,
        "fps": fps,
        "resolution": [res_w, res_h],
        "tier": tier,
        "profile": profile,
        "cameraPreset": camera_preset,
        "audioCues": len(audio_cues),
        "shots": len(rebased["shots"]),
    }


def configure_parser(parser):
    subs = parser.add_subparsers(dest="replay_command", required=True)

    p_val = subs.add_parser("validate", help="ライブ決定論リプレイログ(JSONL)のスキーマ・時系列・サンプル境界を検証")
    p_val.add_argument("log", type=Path)

    p_cmp = subs.add_parser("compile", help="配信JSONLログから高画質アーカイブMVまたは縦9:16 Shorts用シーンを決定論再生成")
    p_cmp.add_argument("log", type=Path)
    p_cmp.add_argument("--scene", type=Path, required=True, help="ベースとなるステージシーンJSON")
    p_cmp.add_argument("--node", help="対象モデルノード名（省略時はログヘッダの node）")
    p_cmp.add_argument("--tier", default="hq_1080p", choices=sorted(ARCHIVE_TIERS))
    p_cmp.add_argument("--profile", default="mv_16x9", choices=PROFILES)
    p_cmp.add_argument("--camera-preset", default="preserve", choices=CAMERA_PRESETS)
    p_cmp.add_argument("--event-id", help="単一イベント(MCターンや楽曲)だけを切り抜く")
    p_cmp.add_argument("--start-frame", type=int)
    p_cmp.add_argument("--end-frame", type=int)
    p_cmp.add_argument("--out-dir", type=Path, required=True)

    p_hl = subs.add_parser(
        "highlights",
        help="ライブ決定論リプレイログ(JSONL)からオフラインで盛り上がり区間(Shorts候補)を自動抽出",
    )
    p_hl.add_argument("log", type=Path, help="入力リプレイログ JSONL")
    p_hl.add_argument("--top-k", type=int, default=5, help="抽出する上位ハイライト本数 1〜50（既定 5）")
    p_hl.add_argument("--window-sec", type=float, default=20.0, help="目標切り抜き尺 [秒] 1〜120（既定 20.0）")
    p_hl.add_argument("--min-gap-sec", type=float, default=5.0, help="ハイライト同士の最小間隔 [秒]（既定 5.0）")
    p_hl.add_argument("--song-ir", type=Path, help="楽曲サビ/ドロップ加点に使う Song Structure IR JSON（任意）")
    p_hl.add_argument("--song-event-id", help="--song-ir を対応付ける song_segment の eventId（複数楽曲時必須）")
    p_hl.add_argument("--profile", default="shorts_9x16", choices=PROFILES, help="compileArgs 用出力プロファイル（既定 shorts_9x16）")
    p_hl.add_argument("--tier", default="hq_1080p", choices=sorted(ARCHIVE_TIERS), help="compileArgs 用画質ティア（既定 hq_1080p）")
    p_hl.add_argument("--camera-preset", default="dynamic", choices=CAMERA_PRESETS, help="compileArgs 用カメラプリセット（既定 dynamic）")
    p_hl.add_argument("--no-snap-to-event", action="store_true", help="発話/楽曲境界へのスナップを無効化する")
    p_hl.add_argument("--out", type=Path, help="ハイライト計画 JSON の保存先（任意・新規のみ）")
    p_hl.add_argument("--compile-scene", type=Path, help="抽出した各ハイライトを即座に Shorts/アーカイブ再コンパイルするベースシーン JSON")
    p_hl.add_argument("--compile-dir", type=Path, help="--compile-scene 指定時の出力親ディレクトリ（clip_01, clip_02... を生成）")
    p_hl.add_argument("--node", help="--compile-scene 指定時の対象モデルノード名（省略時はログヘッダの node）")


def run(args):
    cmd = args.replay_command
    if cmd == "highlights":
        import replay_highlight

        return replay_highlight.run_highlights_cli(args)

    if cmd == "validate":
        parsed = load_and_validate_log(args.log)
        print(
            json.dumps(
                {
                    "ok": True,
                    "log": parsed["logPath"],
                    "logSha256": parsed["logSha256"],
                    "sessionId": parsed["header"]["sessionId"],
                    "fps": parsed["header"]["fps"],
                    "sampleRate": parsed["header"]["sampleRate"],
                    "totalFrames": parsed["totalFrames"],
                    "durationSeconds": parsed["durationSeconds"],
                    "eventCounts": parsed["eventCounts"],
                },
                ensure_ascii=False,
            )
        )
        return 0

    if cmd == "compile":
        res = compile_replay(
            args.log,
            scene_path=args.scene,
            out_dir=args.out_dir,
            node_name=args.node,
            tier=args.tier,
            profile=args.profile,
            camera_preset=args.camera_preset,
            event_id=args.event_id,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
        )
        print(json.dumps(res, ensure_ascii=False))
        return 0

    raise ValueError(f"未知のコマンドです: {cmd}")
