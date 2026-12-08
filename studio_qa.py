"""Phase 7 AI Co-Director: 時間軸QAヒートマップ・マルチテイクトレイ・Bradley-Terry好み較正。"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from aesthetic_critic import (
    BASE as CRITIC_BASE,
    FEATURE_NAMES,
    PARAMETERS as CRITIC_PARAMETERS,
    fit_bradley_terry,
    parameter_features,
    predict_critic_bonus_from_weights,
)
from diagnostics import Frame
from scene_io import SceneError, read_json, require, scene_validator
from shot_quality import measure as measure_shot_quality
from studio_director import build_director_draft
from studio_edit import address as pointer_address, difference as json_difference, tokens as pointer_tokens
from temporal_quality import LuminanceMeter

TRACK_NAMES: tuple[str, ...] = ("camera", "look", "fx", "shots")
# パッチ適用順序: 新規カメラ定義をショット参照より先に追加する
_MERGE_TRACK_ORDER: tuple[str, ...] = ("camera", "shots", "look", "fx")

LONG_SHOT_SECONDS = 5.0
MICRO_CUT_SECONDS = 0.4
JARRING_ANGLE_DEGREES = 110.0


# ---------------------------------------------------------------------------
# 共通ヘルパー（決定論ハッシュ・RFC6902適用・原子的JSON書き出し）
# ---------------------------------------------------------------------------


def compute_doc_hash(doc: dict) -> str:
    """シーン辞書から決定論的な SHA-256 ハッシュを計算する。"""
    require(isinstance(doc, dict), "$.doc", "シーン辞書が必要です")
    raw = json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _write_json_atomic(path: Path, payload_obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(payload_obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(payload)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def apply_rfc6902_patch(doc: dict, operations: Sequence[dict]) -> dict:
    """RFC6902 パッチ配列をディープコピーした doc へ適用して返す（元辞書は変更しない）。"""
    require(isinstance(doc, dict), "$.doc", "対象ドキュメントは辞書が必要です")
    require(isinstance(operations, (list, tuple)), "$.patch", "パッチ配列が必要です")
    out = copy.deepcopy(doc)
    for idx, op in enumerate(operations):
        require(
            isinstance(op, dict) and op.get("op") in {"add", "replace", "remove"},
            f"$.patch[{idx}]",
            "op は add / replace / remove のいずれかが必要です",
        )
        parts = pointer_tokens(op.get("path"))
        require(len(parts) >= 1, f"$.patch[{idx}].path", "ルート置換はサポートされていません")
        parent: Any = out
        for tok in parts[:-1]:
            if isinstance(parent, list):
                require(re.fullmatch(r"0|[1-9]\d*", tok) is not None, f"$.patch[{idx}].path", "配列添字が不正です")
                parent = parent[int(tok)]
            else:
                require(isinstance(parent, dict) and tok in parent, f"$.patch[{idx}].path", f"親キーが見つかりません: {tok}")
                parent = parent[tok]
        key = parts[-1]
        kind = op["op"]
        if isinstance(parent, list):
            if kind == "add" and key == "-":
                require("value" in op, f"$.patch[{idx}].value", "add には value が必要です")
                parent.append(copy.deepcopy(op["value"]))
                continue
            require(re.fullmatch(r"0|[1-9]\d*", key) is not None, f"$.patch[{idx}].path", "配列添字が不正です")
            k_int = int(key)
            if kind == "add":
                require(0 <= k_int <= len(parent), f"$.patch[{idx}].path", "配列挿入位置が範囲外です")
                require("value" in op, f"$.patch[{idx}].value", "add には value が必要です")
                parent.insert(k_int, copy.deepcopy(op["value"]))
            elif kind == "replace":
                require(0 <= k_int < len(parent), f"$.patch[{idx}].path", "配列置換位置が範囲外です")
                require("value" in op, f"$.patch[{idx}].value", "replace には value が必要です")
                parent[k_int] = copy.deepcopy(op["value"])
            else:
                require(0 <= k_int < len(parent), f"$.patch[{idx}].path", "配列削除位置が範囲外です")
                del parent[k_int]
        else:
            require(isinstance(parent, dict), f"$.patch[{idx}].path", "親コンテナがオブジェクトではありません")
            if kind == "remove":
                require(key in parent, f"$.patch[{idx}].path", f"削除対象キーが存在しません: {key}")
                del parent[key]
            elif kind == "replace":
                require(key in parent, f"$.patch[{idx}].path", f"置換対象キーが存在しません: {key}")
                require("value" in op, f"$.patch[{idx}].value", "replace には value が必要です")
                parent[key] = copy.deepcopy(op["value"])
            else:
                require("value" in op, f"$.patch[{idx}].value", "add には value が必要です")
                parent[key] = copy.deepcopy(op["value"])
    return out


def validate_scene_doc(doc: dict) -> None:
    """scene.schema.json に対して検証し、違反があれば SceneError を送出する。"""
    err = next(scene_validator().iter_errors(doc), None)
    if err is not None:
        path = ".".join(map(str, err.path)) or "$"
        raise SceneError(
            f"$.{path}" if path != "$" else "$",
            f"scene.schema.json 違反 ({path}): {err.message}",
        )


def _deterministic_issue_id(kind: str, shot_index: int, start_frame: int, end_frame: int, camera: str) -> str:
    raw = f"qa:v1:{kind}:{shot_index}:{start_frame}:{end_frame}:{camera}".encode("utf-8")
    return "qa_" + hashlib.sha256(raw).hexdigest()[:12]


# ---------------------------------------------------------------------------
# 1. 時間軸 QA ヒートマップ & ワンクリック修正パッチ提案
# ---------------------------------------------------------------------------


def _extract_vec3(value: Any, default: tuple[float, float, float]) -> np.ndarray:
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return np.array([float(value[0]), float(value[1]), float(value[2])], dtype=np.float64)
    if isinstance(value, dict) and isinstance(value.get("keys"), list) and value["keys"]:
        v = value["keys"][0].get("value")
        if isinstance(v, (list, tuple)) and len(v) == 3:
            return np.array([float(v[0]), float(v[1]), float(v[2])], dtype=np.float64)
    return np.array(default, dtype=np.float64)


def _extract_scalar(value: Any, default: float) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, dict) and isinstance(value.get("keys"), list) and value["keys"]:
        v = value["keys"][0].get("value")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return float(default)


def _camera_eye_target_at(scene: Any, doc: dict, cam_name: str, frame_idx: int) -> tuple[np.ndarray, np.ndarray]:
    if scene is not None and hasattr(scene, "frame_inputs"):
        try:
            _, _, cam, *_ = scene.frame_inputs(frame_idx)
            eye = np.asarray(cam["eye"], dtype=np.float64)
            target = np.asarray(cam["target"], dtype=np.float64)
            if "targetNode" in cam and hasattr(scene, "_anchor_at"):
                target = target + scene._anchor_at(cam["targetNode"], cam.get("targetBone"), frame_idx)
            if np.isfinite(eye).all() and np.isfinite(target).all():
                return eye, target
        except Exception:
            pass
    cams = doc.get("cameras") if isinstance(doc.get("cameras"), dict) else {}
    spec = cams.get(cam_name) if isinstance(cams.get(cam_name), dict) else {}
    eye = _extract_vec3(spec.get("eye"), (0.0, 1.4, 3.0))
    target = _extract_vec3(spec.get("target"), (0.0, 1.0, 0.0))
    return eye, target


def _camera_has_motion(doc: dict, cam_name: str) -> bool:
    cams = doc.get("cameras") if isinstance(doc.get("cameras"), dict) else {}
    spec = cams.get(cam_name) if isinstance(cams.get(cam_name), dict) else {}
    if isinstance(spec.get("motion"), dict):
        return True
    if isinstance(spec.get("eye"), dict) and len(spec["eye"].get("keys", [])) > 1:
        return True
    timeline = doc.get("timeline")
    if isinstance(timeline, dict) and isinstance(timeline.get("tracks"), list):
        prefix = f"/cameras/{cam_name}/"
        for tr in timeline["tracks"]:
            if isinstance(tr, dict) and isinstance(tr.get("target"), str):
                if tr["target"].startswith(prefix) and len(tr.get("keys", [])) > 1:
                    return True
    return False


def _shot_spans(shots: list[dict], frames: int) -> list[dict]:
    spans = []
    for idx, sh in enumerate(shots):
        start = max(0, min(frames - 1, int(sh.get("start", 0))))
        nxt = int(shots[idx + 1]["start"]) if idx + 1 < len(shots) else frames
        end = max(start, min(frames - 1, nxt - 1))
        spans.append(
            {
                "shotIndex": idx,
                "startFrame": start,
                "endFrame": end,
                "durationFrames": max(1, end - start + 1),
                "camera": str(sh.get("camera", "")),
                "shot": sh,
            }
        )
    return spans


def _shot_index_for_frame(spans: list[dict], frame_idx: int) -> dict:
    for sp in spans:
        if sp["startFrame"] <= frame_idx <= sp["endFrame"]:
            return sp
    return spans[-1] if spans else {"shotIndex": 0, "startFrame": 0, "endFrame": 0, "camera": ""}


def _angle_degrees(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_a))


def compute_qa_heatmap(
    scene: Any,
    *,
    sample_step: int | None = None,
    include_render_checks: bool = True,
    bucket_count: int | None = None,
) -> dict:
    """時間軸全体の解析的QAチェックとサンプリング描画QAを統合し、ヒートマップと問題一覧を返す。"""
    doc = scene.doc if hasattr(scene, "doc") else scene
    require(isinstance(doc, dict), "$.scene", "Scene インスタンスまたはシーン辞書が必要です")
    frames = int(getattr(scene, "frames", doc.get("frames", 1)))
    fps = float(getattr(scene, "fps", doc.get("fps", 30.0)))
    require(frames >= 1 and fps > 0.0, "$.frames", "正の frames と fps が必要です")

    shots = list(getattr(scene, "shots", doc.get("shots", [])))
    spans = _shot_spans(shots, frames)

    issues: list[dict] = []

    def _add_issue(
        *,
        kind: str,
        severity: str,
        start_frame: int,
        end_frame: int,
        shot_index: int,
        camera: str,
        message: str,
        fixable: bool,
        fix_kind: str | None,
        metrics: dict | None = None,
    ) -> None:
        sf = max(0, min(frames - 1, int(start_frame)))
        ef = max(sf, min(frames - 1, int(end_frame)))
        item = {
            "id": _deterministic_issue_id(kind, shot_index, sf, ef, camera),
            "kind": kind,
            "severity": severity,
            "startFrame": sf,
            "endFrame": ef,
            "shotIndex": int(shot_index),
            "camera": str(camera),
            "message": message,
            "fixable": bool(fixable),
            "fixKind": fix_kind,
        }
        if metrics:
            item["metrics"] = metrics
        issues.append(item)

    # 1. 高速な解析的チェック（長尺単調ショット・マイクロカット・急角度ジャンプ）
    for sp in spans:
        idx = sp["shotIndex"]
        sf = sp["startFrame"]
        ef = sp["endFrame"]
        dur_sec = sp["durationFrames"] / fps
        cam_name = sp["camera"]

        if dur_sec > LONG_SHOT_SECONDS and not _camera_has_motion(doc, cam_name):
            sev = "error" if dur_sec > 10.0 else "warn"
            _add_issue(
                kind="longShot",
                severity=sev,
                start_frame=sf,
                end_frame=ef,
                shot_index=idx,
                camera=cam_name,
                message=f"ショット#{idx} ({cam_name}) が {dur_sec:.2f}秒と長く動きが単調です（推奨 <= {LONG_SHOT_SECONDS:.1f}秒）",
                fixable=sp["durationFrames"] >= 2,
                fix_kind="split_shot" if sp["durationFrames"] >= 2 else None,
                metrics={"durationSeconds": round(dur_sec, 3)},
            )

        if len(spans) > 1 and dur_sec < MICRO_CUT_SECONDS:
            _add_issue(
                kind="microCut",
                severity="warn",
                start_frame=sf,
                end_frame=ef,
                shot_index=idx,
                camera=cam_name,
                message=f"ショット#{idx} ({cam_name}) が {dur_sec:.2f}秒の極短カットです（推奨 >= {MICRO_CUT_SECONDS:.1f}秒）",
                fixable=True,
                fix_kind="extend_shot",
                metrics={"durationSeconds": round(dur_sec, 3)},
            )

        if idx > 0:
            prev_sp = spans[idx - 1]
            prev_eye, prev_tgt = _camera_eye_target_at(scene, doc, prev_sp["camera"], prev_sp["endFrame"])
            curr_eye, curr_tgt = _camera_eye_target_at(scene, doc, cam_name, sf)
            jump_deg = _angle_degrees(prev_eye - prev_tgt, curr_eye - curr_tgt)
            if jump_deg > JARRING_ANGLE_DEGREES:
                sev = "error" if jump_deg > 150.0 else "warn"
                span_end = min(ef, sf + max(1, int(round(fps * 0.5))))
                _add_issue(
                    kind="angleJump",
                    severity=sev,
                    start_frame=sf,
                    end_frame=span_end,
                    shot_index=idx,
                    camera=cam_name,
                    message=f"ショット#{idx - 1}→#{idx} でカメラ角度が {jump_deg:.1f}° 急変しています（上限 {JARRING_ANGLE_DEGREES:.0f}°）",
                    fixable=True,
                    fix_kind="smooth_angle",
                    metrics={"angleDegrees": round(jump_deg, 2)},
                )

    # 2. サンプリング描画QA（shot_quality.measure + temporal_quality.LuminanceMeter）
    if sample_step is not None:
        require(type(sample_step) is int and sample_step >= 1, "$.sampleStep", "sample_step は1以上の整数が必要です")
        step = sample_step
        sampled_frames = list(range(0, frames, step))
    else:
        step = max(1, math.ceil(frames / 24))
        frame_set = set(range(0, frames, step))
        if len(spans) <= 24:
            for sp in spans:
                frame_set.add((sp["startFrame"] + sp["endFrame"]) // 2)
        sampled_frames = sorted(frame_set)

    can_render = include_render_checks and hasattr(scene, "frame_inputs") and hasattr(scene, "node_models")
    if can_render and sampled_frames:
        meter = LuminanceMeter()
        prev_shot_idx = None
        # 同一 (kind, shotIndex, camera) の連続サンプルを1つの区間へ集約
        grouped: dict[tuple[str, int, str], dict] = {}

        def _record_sample_finding(
            kind: str,
            severity: str,
            frame_idx: int,
            sp: dict,
            message: str,
            fix_kind: str | None,
            extra: dict | None = None,
        ) -> None:
            key = (kind, sp["shotIndex"], sp["camera"])
            cur = grouped.get(key)
            if cur is None:
                grouped[key] = {
                    "kind": kind,
                    "severity": severity,
                    "startFrame": frame_idx,
                    "endFrame": min(sp["endFrame"], frame_idx + step - 1),
                    "shotIndex": sp["shotIndex"],
                    "camera": sp["camera"],
                    "message": message,
                    "fixable": fix_kind is not None,
                    "fixKind": fix_kind,
                    "metrics": dict(extra or {}),
                    "hitFrames": [frame_idx],
                }
            else:
                if severity == "error":
                    cur["severity"] = "error"
                cur["endFrame"] = max(cur["endFrame"], min(sp["endFrame"], frame_idx + step - 1))
                cur["hitFrames"].append(frame_idx)

        for f_idx in sampled_frames:
            sp = _shot_index_for_frame(spans, f_idx)
            is_cut = prev_shot_idx is not None and sp["shotIndex"] != prev_shot_idx
            prev_shot_idx = sp["shotIndex"]

            sq = measure_shot_quality(scene, f_idx)
            for finding in sq.get("findings", []):
                code = finding.get("code")
                node_name = finding.get("node")
                if code == "faceClipped":
                    _record_sample_finding(
                        "faceClipped",
                        "error",
                        f_idx,
                        sp,
                        f"フレーム{f_idx}で顔が見切れています ({node_name or sp['camera']})",
                        "reframe_face",
                        {"node": node_name},
                    )
                elif code == "faceUnderexposed":
                    _record_sample_finding(
                        "darkFace",
                        "warn",
                        f_idx,
                        sp,
                        f"フレーム{f_idx}で顔の露出が暗すぎます ({node_name or sp['camera']})",
                        "lift_face_light",
                        {"node": node_name},
                    )
                elif code in {"faceOverexposed", "highlightClipping"}:
                    white_frac = float(sq.get("whiteFraction", 0.0))
                    sev = "error" if white_frac > 0.15 else "warn"
                    _record_sample_finding(
                        "whiteOut",
                        sev,
                        f_idx,
                        sp,
                        f"フレーム{f_idx}で白飛びを検出しました (white={white_frac:.2%})",
                        "trim_exposure",
                        {"whiteFraction": round(white_frac, 4), "node": node_name},
                    )

            # LuminanceMeter による時間方向の明滅・フリッカー検出
            frame_obj = Frame(scene, f_idx)
            luma_step = meter.update(frame_obj.rgb, f_idx, cut=is_cut)
            if meter.flagged and meter.flagged[-1] == f_idx:
                _record_sample_finding(
                    "whiteOut",
                    "warn",
                    f_idx,
                    sp,
                    f"フレーム{f_idx}で急激な輝度明滅（フリッカー）を検出しました",
                    "trim_exposure",
                    {
                        "meanDelta": round(float(luma_step["meanDelta"] or 0.0), 4),
                        "distributionResidual": (
                            round(float(luma_step["distributionResidual"]), 4)
                            if luma_step["distributionResidual"] is not None
                            else None
                        ),
                        "source": "temporal_quality",
                    },
                )

        for entry in grouped.values():
            metrics = dict(entry["metrics"])
            metrics["hitCount"] = len(entry["hitFrames"])
            _add_issue(
                kind=entry["kind"],
                severity=entry["severity"],
                start_frame=entry["startFrame"],
                end_frame=entry["endFrame"],
                shot_index=entry["shotIndex"],
                camera=entry["camera"],
                message=entry["message"],
                fixable=entry["fixable"],
                fix_kind=entry["fixKind"],
                metrics=metrics,
            )

    # 決定論ソート: startFrame -> severity(error先) -> kind -> id
    sev_rank = {"error": 0, "warn": 1, "info": 2}
    issues.sort(key=lambda it: (it["startFrame"], sev_rank.get(it["severity"], 9), it["kind"], it["id"]))

    # ヒートマップバケット生成
    n_buckets = min(frames, 60) if bucket_count is None else max(1, min(frames, int(bucket_count)))
    buckets: list[dict] = []
    for b in range(n_buckets):
        bs = int(b * frames // n_buckets)
        be = max(bs, int(((b + 1) * frames // n_buckets) - 1))
        overlapping = [it for it in issues if it["startFrame"] <= be and it["endFrame"] >= bs]
        err_c = sum(1 for it in overlapping if it["severity"] == "error")
        warn_c = sum(1 for it in overlapping if it["severity"] == "warn")
        if err_c > 0:
            b_sev = "error"
        elif warn_c > 0:
            b_sev = "warn"
        else:
            b_sev = "ok"
        b_score = round(max(0.0, 1.0 - 0.65 * err_c - 0.35 * warn_c), 4)
        buckets.append(
            {
                "index": b,
                "startFrame": bs,
                "endFrame": be,
                "severity": b_sev,
                "score": b_score,
                "issueCount": len(overlapping),
                "issueIds": [it["id"] for it in overlapping],
            }
        )

    by_kind: dict[str, int] = {}
    for it in issues:
        by_kind[it["kind"]] = by_kind.get(it["kind"], 0) + 1

    return {
        "ok": len(issues) == 0,
        "frames": frames,
        "fps": fps,
        "sampleStep": step,
        "sampledFrames": sampled_frames if can_render else [],
        "buckets": buckets,
        "issues": issues,
        "summary": {
            "totalIssues": len(issues),
            "errorCount": sum(1 for it in issues if it["severity"] == "error"),
            "warnCount": sum(1 for it in issues if it["severity"] == "warn"),
            "byKind": by_kind,
        },
    }


def _unique_camera_name(base: str, existing: set[str]) -> str:
    if base not in existing:
        return base
    suffix = 1
    while f"{base}_{suffix}" in existing:
        suffix += 1
    return f"{base}_{suffix}"


def _rotate_y(vec: np.ndarray, degrees: float) -> np.ndarray:
    rad = math.radians(degrees)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([vec[0] * c + vec[2] * s, vec[1], -vec[0] * s + vec[2] * c], dtype=np.float64)


def _insert_post_stage(post_list: list[dict], stage: dict) -> None:
    """dither が末尾にある場合はその直前へ挿入し、PostStack の末尾制約を保つ。"""
    for idx, entry in enumerate(post_list):
        if isinstance(entry, dict) and entry.get("op") == "dither":
            post_list.insert(idx, stage)
            return
    post_list.append(stage)


def _bump_scalar_or_keys(val: Any, delta: float, *, low: float, high: float) -> Any:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return round(float(max(low, min(high, val + delta))), 4)
    if isinstance(val, dict) and isinstance(val.get("keys"), list):
        out = copy.deepcopy(val)
        for k in out["keys"]:
            if isinstance(k.get("value"), (int, float)) and not isinstance(k.get("value"), bool):
                k["value"] = round(float(max(low, min(high, k["value"] + delta))), 4)
        return out
    return round(float(max(low, min(high, delta))), 4)


def build_qa_fix_patch(scene: Any, doc: dict, issue: dict) -> dict:
    """QA ヒートマップの修正可能な問題に対して scene.schema.json 準拠の RFC6902 パッチを生成する。"""
    require(isinstance(doc, dict), "$.doc", "シーン辞書が必要です")
    require(isinstance(issue, dict), "$.issue", "issue オブジェクトが必要です")

    issue_id = str(issue.get("id", ""))
    kind = str(issue.get("kind", ""))
    fix_kind = issue.get("fixKind")
    cam_name = str(issue.get("camera", ""))
    shot_index = int(issue.get("shotIndex", 0))
    frames = int(doc.get("frames", 1))
    fps = float(doc.get("fps", 30.0))
    cameras = doc.get("cameras") if isinstance(doc.get("cameras"), dict) else {}
    shots = doc.get("shots") if isinstance(doc.get("shots"), list) else []

    if not issue.get("fixable", True) or not fix_kind:
        return {
            "ok": False,
            "issueId": issue_id,
            "kind": kind,
            "fixKind": fix_kind,
            "description": "この問題は自動パッチ修正の対象外です",
            "patch": [],
        }

    ops: list[dict] = []
    description = ""

    if kind == "faceClipped" or fix_kind == "reframe_face":
        require(cam_name in cameras, "$.issue.camera", f"対象カメラが見つかりません: {cam_name}")
        cam_spec = cameras[cam_name]
        eye, target = _camera_eye_target_at(scene, doc, cam_name, int(issue.get("startFrame", 0)))
        offset = eye - target
        dist = float(np.linalg.norm(offset))
        if dist < 1e-4:
            offset = np.array([0.0, 0.1, 2.0], dtype=np.float64)
        new_eye = target + offset * 1.18 + np.array([0.0, 0.05, 0.0], dtype=np.float64)
        if isinstance(cam_spec.get("eye"), list):
            ops.append(
                {
                    "op": "replace",
                    "path": pointer_address(("cameras", cam_name, "eye")),
                    "value": [round(float(x), 4) for x in new_eye],
                }
            )
        if "fov" in cam_spec:
            new_fov = _bump_scalar_or_keys(cam_spec["fov"], 6.0, low=10.0, high=85.0)
            ops.append(
                {
                    "op": "replace",
                    "path": pointer_address(("cameras", cam_name, "fov")),
                    "value": new_fov,
                }
            )
        else:
            ops.append(
                {
                    "op": "add",
                    "path": pointer_address(("cameras", cam_name, "fov")),
                    "value": 51.0,
                }
            )
        description = f"カメラ {cam_name} を後方へ引き FOV を広げて顔の見切れを解消します"

    elif kind == "longShot" or fix_kind == "split_shot":
        require(0 <= shot_index < len(shots), "$.issue.shotIndex", "対象ショット添字が範囲外です")
        cur_shot = shots[shot_index]
        start_f = int(cur_shot["start"])
        next_start = int(shots[shot_index + 1]["start"]) if shot_index + 1 < len(shots) else frames
        mid_f = (start_f + next_start) // 2
        if not (start_f < mid_f < next_start):
            return {
                "ok": False,
                "issueId": issue_id,
                "kind": kind,
                "fixKind": fix_kind,
                "description": "ショット長が短すぎるため分割できません",
                "patch": [],
            }
        src_cam_name = str(cur_shot["camera"])
        require(src_cam_name in cameras, "$.issue.camera", f"対象カメラが見つかりません: {src_cam_name}")
        src_cam = copy.deepcopy(cameras[src_cam_name])
        eye, target = _camera_eye_target_at(scene, doc, src_cam_name, mid_f)
        rotated = target + _rotate_y(eye - target, 38.0) * 0.92
        new_cam_name = _unique_camera_name(f"{src_cam_name}_split_{mid_f}", set(cameras.keys()))
        src_cam["eye"] = [round(float(x), 4) for x in rotated]
        if "fov" in src_cam:
            src_cam["fov"] = _bump_scalar_or_keys(src_cam["fov"], -4.0, low=15.0, high=75.0)
        else:
            src_cam["fov"] = 38.0
        new_shot = copy.deepcopy(cur_shot)
        new_shot["start"] = int(mid_f)
        new_shot["camera"] = new_cam_name
        ops.append(
            {
                "op": "add",
                "path": pointer_address(("cameras", new_cam_name)),
                "value": src_cam,
            }
        )
        ops.append(
            {
                "op": "add",
                "path": pointer_address(("shots", shot_index + 1)),
                "value": new_shot,
            }
        )
        description = f"ショット#{shot_index} をフレーム {mid_f} で分割し、対向アングル {new_cam_name} を挿入します"

    elif kind == "microCut" or fix_kind == "extend_shot":
        require(0 <= shot_index < len(shots) and len(shots) > 1, "$.issue.shotIndex", "統合対象のショットがありません")
        if shot_index > 0:
            ops.append(
                {
                    "op": "remove",
                    "path": pointer_address(("shots", shot_index)),
                }
            )
            description = f"極短ショット#{shot_index} を直前ショットへ統合します"
        else:
            min_end = min(frames - 1, max(1, int(math.ceil(0.5 * fps))))
            if len(shots) > 2 and int(shots[2]["start"]) <= min_end:
                ops.append({"op": "remove", "path": pointer_address(("shots", 1))})
                description = "先頭の極短ショットを次ショットと統合します"
            else:
                ops.append(
                    {
                        "op": "replace",
                        "path": pointer_address(("shots", 1, "start")),
                        "value": int(min_end),
                    }
                )
                description = f"先頭ショットの終了位置をフレーム {min_end} まで延長します"

    elif kind == "angleJump" or fix_kind == "smooth_angle":
        require(1 <= shot_index < len(shots), "$.issue.shotIndex", "角度補間には直前ショットが必要です")
        prev_shot = shots[shot_index - 1]
        cur_shot = shots[shot_index]
        prev_cam_name = str(prev_shot["camera"])
        cur_cam_name = str(cur_shot["camera"])
        require(cur_cam_name in cameras, "$.issue.camera", f"対象カメラが見つかりません: {cur_cam_name}")
        cur_start = int(cur_shot["start"])
        prev_eye, prev_tgt = _camera_eye_target_at(scene, doc, prev_cam_name, max(0, cur_start - 1))
        cur_eye, cur_tgt = _camera_eye_target_at(scene, doc, cur_cam_name, cur_start)

        v_prev = prev_eye - prev_tgt
        v_cur = cur_eye - cur_tgt
        d_cur = max(float(np.linalg.norm(v_cur)), 1e-3)
        u_prev = v_prev / max(float(np.linalg.norm(v_prev)), 1e-6)
        u_cur = v_cur / d_cur
        # 前ショット方向と現在方向の加重平均で角度差を穏やかにする（目標 <= 60°）
        blended = 0.65 * u_prev + 0.35 * u_cur
        if float(np.linalg.norm(blended)) < 1e-5:
            blended = _rotate_y(u_prev, 55.0)
        blended = blended / float(np.linalg.norm(blended))
        new_eye = cur_tgt + blended * d_cur
        new_eye_list = [round(float(x), 4) for x in new_eye]

        shared_count = sum(1 for sh in shots if sh.get("camera") == cur_cam_name)
        if shared_count > 1:
            smooth_name = _unique_camera_name(f"{cur_cam_name}_smooth_{shot_index}", set(cameras.keys()))
            smooth_spec = copy.deepcopy(cameras[cur_cam_name])
            smooth_spec["eye"] = new_eye_list
            ops.append({"op": "add", "path": pointer_address(("cameras", smooth_name)), "value": smooth_spec})
            ops.append(
                {
                    "op": "replace",
                    "path": pointer_address(("shots", shot_index, "camera")),
                    "value": smooth_name,
                }
            )
            description = f"ショット#{shot_index} に角度緩和カメラ {smooth_name} を割り当てます"
        else:
            ops.append(
                {
                    "op": "replace",
                    "path": pointer_address(("cameras", cur_cam_name, "eye")),
                    "value": new_eye_list,
                }
            )
            description = f"カメラ {cur_cam_name} の視線角度を直前ショットに近づけて急変を緩和します"

    elif kind == "darkFace" or fix_kind == "lift_face_light":
        if isinstance(doc.get("light"), dict):
            light = doc["light"]
            if "ambient" in light:
                ops.append(
                    {
                        "op": "replace",
                        "path": "/light/ambient",
                        "value": _bump_scalar_or_keys(light["ambient"], 0.12, low=0.0, high=1.0),
                    }
                )
            else:
                ops.append({"op": "add", "path": "/light/ambient", "value": 0.42})
            if "diffuse" in light:
                ops.append(
                    {
                        "op": "replace",
                        "path": "/light/diffuse",
                        "value": _bump_scalar_or_keys(light["diffuse"], 0.15, low=0.0, high=2.5),
                    }
                )
            else:
                ops.append({"op": "add", "path": "/light/diffuse", "value": 0.85})
        else:
            ops.append(
                {
                    "op": "add",
                    "path": "/light",
                    "value": {"direction": [0.25, -0.85, -0.45], "ambient": 0.42, "diffuse": 0.85},
                }
            )
        if not isinstance(doc.get("autoRim"), dict):
            ops.append(
                {
                    "op": "add",
                    "path": "/autoRim",
                    "value": {
                        "enabled": True,
                        "intensity": 1.2,
                        "color": [1.0, 1.0, 1.0],
                        "elevation": 20.0,
                        "azimuth": 135.0,
                    },
                }
            )
        elif not doc["autoRim"].get("enabled", True):
            ops.append({"op": "replace", "path": "/autoRim/enabled", "value": True})
        description = "主光源の ambient/diffuse と AutoRim を穏やかに持ち上げて顔の暗さを改善します"

    elif kind == "whiteOut" or fix_kind == "trim_exposure":
        existing_post = copy.deepcopy(doc.get("post")) if isinstance(doc.get("post"), list) else []
        found_tone = False
        for entry in existing_post:
            if not isinstance(entry, dict):
                continue
            if entry.get("op") == "tone":
                cur_ev = float(entry.get("ev", 0.0))
                entry["ev"] = round(max(-24.0, cur_ev - 0.35), 4)
                entry.setdefault("curve", "neutral")
                found_tone = True
            elif entry.get("op") == "bloom":
                cur_str = float(entry.get("strength", 0.25))
                entry["strength"] = round(max(0.0, min(1.0, cur_str * 0.7)), 4)
        if not found_tone:
            _insert_post_stage(existing_post, {"op": "tone", "ev": -0.35, "curve": "neutral"})
        ops.append(
            {
                "op": "replace" if "post" in doc else "add",
                "path": "/post",
                "value": existing_post,
            }
        )
        description = "ポスト処理の露出 (tone.ev) とブルーム強度を抑えて白飛び・明滅を軽減します"

    else:
        return {
            "ok": False,
            "issueId": issue_id,
            "kind": kind,
            "fixKind": fix_kind,
            "description": f"未対応の修正種別です: {kind}/{fix_kind}",
            "patch": [],
        }

    # 生成パッチが scene.schema.json に厳密適合することを検証
    patched = apply_rfc6902_patch(doc, ops)
    validate_scene_doc(patched)
    return {
        "ok": True,
        "issueId": issue_id,
        "kind": kind,
        "fixKind": fix_kind,
        "description": description,
        "patch": ops,
    }


# ---------------------------------------------------------------------------
# 2. パッチベース・マルチテイクトレイ & トラック選択的部分マージ
# ---------------------------------------------------------------------------


def classify_patch_track(path: str) -> str:
    """RFC6902 JSON ポインタを camera / look / fx / shots の4トラックへ分類する。"""
    parts = pointer_tokens(path)
    if not parts:
        return "fx"
    head = parts[0]
    if head == "cameras":
        return "camera"
    if head == "shots":
        return "shots"
    if head in {"look", "light", "lights", "autoRim", "background", "pbr", "mtoon"}:
        return "look"
    if head == "timeline" and len(parts) >= 2 and parts[1] == "tracks":
        return "fx"
    return "fx"


def partition_patch_by_track(operations: Sequence[dict]) -> dict[str, list[dict]]:
    """RFC6902 パッチ配列を4トラック (camera / look / fx / shots) へ分離する。"""
    tracks: dict[str, list[dict]] = {name: [] for name in TRACK_NAMES}
    for op in operations:
        require(isinstance(op, dict) and isinstance(op.get("path"), str), "$.patch", "不正なパッチ項目です")
        tr = classify_patch_track(op["path"])
        tracks[tr].append(copy.deepcopy(op))
    return tracks


def _validate_take_record(take: dict) -> dict:
    require(isinstance(take, dict), "$.take", "テイクはオブジェクトが必要です")
    for req_key in ("id", "title", "baseHash", "createdAt", "score", "advice", "tracks"):
        require(req_key in take, f"$.take.{req_key}", f"必須フィールド {req_key} が不足しています")
    # フルシーンコピー混入防止
    forbidden = {"nodes", "frames", "resolution", "cameras", "shots", "document", "scene"}
    require(
        not (set(take.keys()) & forbidden),
        "$.take",
        "テイクにはフルシーンではなくトラック別RFC6902パッチのみを保存してください",
    )
    require(isinstance(take["id"], str) and bool(take["id"].strip()), "$.take.id", "有効な id が必要です")
    require(isinstance(take["baseHash"], str) and bool(take["baseHash"].strip()), "$.take.baseHash", "baseHash が必要です")
    tracks = take["tracks"]
    require(isinstance(tracks, dict), "$.take.tracks", "tracks はオブジェクトが必要です")
    require(set(tracks.keys()) == set(TRACK_NAMES), "$.take.tracks", f"tracks は {TRACK_NAMES} を持つ必要があります")
    for name in TRACK_NAMES:
        ops = tracks[name]
        require(isinstance(ops, list), f"$.take.tracks.{name}", "トラックパッチは配列が必要です")
        for idx, op in enumerate(ops):
            require(
                isinstance(op, dict)
                and op.get("op") in {"add", "replace", "remove"}
                and isinstance(op.get("path"), str),
                f"$.take.tracks.{name}[{idx}]",
                "有効な RFC6902 パッチオブジェクトが必要です",
            )
    return take


class TakeTray:
    """軽量パッチベース・マルチテイクトレイ（メモリまたは .cpu-render/takes.json 原子的永続化）。"""

    def __init__(self, storage_path: Path | str | None = None):
        self.storage_path: Path | None = Path(storage_path) if storage_path is not None else None
        self._takes: list[dict] = []
        if self.storage_path is not None and self.storage_path.is_file():
            self.load()

    @classmethod
    def for_scene(cls, scene_path: Path | str) -> TakeTray:
        sp = Path(scene_path).resolve()
        return cls(sp.parent / ".cpu-render" / "takes.json")

    def load(self) -> list[dict]:
        if self.storage_path is None or not self.storage_path.is_file():
            return self.list_takes()
        raw = read_json(self.storage_path)
        require(
            isinstance(raw, dict) and raw.get("version") == 1 and isinstance(raw.get("takes"), list),
            "$.takes",
            "takes.json の形式が不正です",
        )
        self._takes = [copy.deepcopy(_validate_take_record(t)) for t in raw["takes"]]
        return self.list_takes()

    def save(self) -> None:
        if self.storage_path is None:
            return
        payload = {"version": 1, "takes": self._takes}
        _write_json_atomic(self.storage_path, payload)

    def list_takes(self) -> list[dict]:
        return copy.deepcopy(self._takes)

    def get(self, take_id: str) -> dict | None:
        for t in self._takes:
            if t["id"] == take_id:
                return copy.deepcopy(t)
        return None

    def add(self, take: dict, *, persist: bool = True) -> dict:
        clean = copy.deepcopy(_validate_take_record(take))
        self._takes = [t for t in self._takes if t["id"] != clean["id"]]
        self._takes.append(clean)
        if persist:
            self.save()
        return copy.deepcopy(clean)

    def remove(self, take_id: str, *, persist: bool = True) -> bool:
        before = len(self._takes)
        self._takes = [t for t in self._takes if t["id"] != take_id]
        removed = len(self._takes) != before
        if removed and persist:
            self.save()
        return removed

    def clear(self, *, persist: bool = True) -> None:
        self._takes.clear()
        if persist:
            self.save()


_TAKE_ARCHETYPES = (
    {
        "slug": "dynamic_balanced",
        "title": "Dynamic Cut / Balanced",
        "minShotSec": 1.2,
        "ambientDelta": 0.05,
        "diffuseDelta": 0.08,
        "rimIntensity": 1.1,
        "rimColor": [0.95, 0.98, 1.0],
        "ev": 0.0,
        "bloomStrength": 0.22,
        "params": {
            "yawDegrees": 12.0,
            "distance": 1.0,
            "elevation": 0.02,
            "lightGain": 1.05,
            "lightYawDegrees": 10.0,
            "motionOffsetFrames": 0.0,
        },
        "advice": "標準ペースのカット割りとニュートラルな照明バランス",
    },
    {
        "slug": "intimate_warm",
        "title": "Intimate / Warm Look",
        "minShotSec": 1.8,
        "ambientDelta": 0.1,
        "diffuseDelta": 0.14,
        "rimIntensity": 1.35,
        "rimColor": [1.0, 0.88, 0.76],
        "ev": 0.12,
        "bloomStrength": 0.30,
        "params": {
            "yawDegrees": -18.0,
            "distance": 0.85,
            "elevation": 0.06,
            "lightGain": 1.15,
            "lightYawDegrees": -16.0,
            "motionOffsetFrames": 0.0,
        },
        "advice": "寄り気味の落ち着いた尺と暖色系リムライトによる親密な演出",
    },
    {
        "slug": "energetic_neon",
        "title": "High-Energy / Neon Punch",
        "minShotSec": 0.85,
        "ambientDelta": -0.02,
        "diffuseDelta": 0.18,
        "rimIntensity": 1.75,
        "rimColor": [0.55, 0.9, 1.0],
        "ev": -0.08,
        "bloomStrength": 0.38,
        "params": {
            "yawDegrees": 26.0,
            "distance": 1.12,
            "elevation": -0.06,
            "lightGain": 1.22,
            "lightYawDegrees": 22.0,
            "motionOffsetFrames": 0.0,
        },
        "advice": "テンポ重視の細かいカットとシアン系ハイコントラスト演出",
    },
)


def _apply_archetype_look_fx(doc: dict, arch: dict) -> dict:
    out = copy.deepcopy(doc)
    # Look (light + autoRim)
    if isinstance(out.get("light"), dict):
        light = out["light"]
        light["ambient"] = _bump_scalar_or_keys(light.get("ambient", 0.3), arch["ambientDelta"], low=0.05, high=1.0)
        light["diffuse"] = _bump_scalar_or_keys(light.get("diffuse", 0.7), arch["diffuseDelta"], low=0.1, high=2.5)
    else:
        out["light"] = {
            "direction": [0.25, -0.85, -0.45],
            "ambient": round(max(0.05, 0.3 + arch["ambientDelta"]), 4),
            "diffuse": round(max(0.1, 0.7 + arch["diffuseDelta"]), 4),
        }

    rim = copy.deepcopy(out["autoRim"]) if isinstance(out.get("autoRim"), dict) else {}
    rim["enabled"] = True
    rim["intensity"] = float(arch["rimIntensity"])
    rim["color"] = list(arch["rimColor"])
    rim.setdefault("elevation", 20.0)
    rim.setdefault("azimuth", 135.0)
    out["autoRim"] = rim

    # FX (post tone + bloom)
    post = copy.deepcopy(out["post"]) if isinstance(out.get("post"), list) else []
    has_tone = False
    has_bloom = False
    for entry in post:
        if not isinstance(entry, dict):
            continue
        if entry.get("op") == "tone":
            entry["ev"] = round(float(arch["ev"]), 4)
            entry.setdefault("curve", "neutral")
            has_tone = True
        elif entry.get("op") == "bloom":
            entry["strength"] = round(float(arch["bloomStrength"]), 4)
            has_bloom = True
    if not has_tone:
        _insert_post_stage(post, {"op": "tone", "ev": round(float(arch["ev"]), 4), "curve": "neutral"})
    if not has_bloom:
        _insert_post_stage(post, {"op": "bloom", "radius": 0.25, "strength": round(float(arch["bloomStrength"]), 4)})
    out["post"] = post
    return out


def _score_candidate_doc(
    cand_doc: dict,
    params: dict,
    *,
    critic_weights: np.ndarray | None = None,
    kind_weights: dict[str, float] | None = None,
    kind_tag: str = "",
) -> tuple[float, dict]:
    qa = compute_qa_heatmap(cand_doc, include_render_checks=False)
    err_c = qa["summary"]["errorCount"]
    warn_c = qa["summary"]["warnCount"]
    shots = cand_doc.get("shots", [])
    unique_cams = len({sh.get("camera") for sh in shots if isinstance(sh, dict)})
    variety = min(1.0, unique_cams / max(1, min(len(shots), 6)))
    base_score = 1.0 - 0.25 * err_c - 0.1 * warn_c + 0.2 * variety

    pref_bonus = 0.0
    if critic_weights is not None and len(critic_weights) == len(FEATURE_NAMES):
        pref_bonus += predict_critic_bonus_from_weights(critic_weights, params, scale=0.35)
    if kind_weights and kind_tag in kind_weights:
        pref_bonus += 0.2 * float(kind_weights[kind_tag])

    total = round(float(base_score + pref_bonus), 4)
    return total, {
        "baseScore": round(float(base_score), 4),
        "preferenceBonus": round(float(pref_bonus), 4),
        "qaErrors": err_c,
        "qaWarnings": warn_c,
        "shotCount": len(shots),
        "uniqueCameras": unique_cams,
    }


def generate_take_candidates(
    scene_path: Path | str,
    doc: dict,
    *,
    count: int = 3,
    seed: int = 0,
    locked_shots: Iterable[int] = (),
    preferences: dict | None = None,
    decisions_path: Path | str | None = None,
    created_at: str | None = None,
) -> list[dict]:
    """Auto-Director と審美スコアを用いて多様なパッチベース・テイク候補を決定論的に生成する。"""
    require(isinstance(doc, dict), "$.doc", "シーン辞書が必要です")
    require(type(count) is int and 1 <= count <= 16, "$.count", "count は 1〜16 の整数が必要です")
    require(type(seed) is int, "$.seed", "seed は整数が必要です")

    resolved_path = Path(scene_path).resolve()
    base_hash = compute_doc_hash(doc)
    raw_bytes = json.dumps(doc, ensure_ascii=False, allow_nan=False).encode("utf-8")
    locked_list = list(locked_shots)
    timestamp = created_at or _utc_now_iso()

    # 好み較正重みのロード（任意）
    cal = preferences
    if cal is None and decisions_path is not None:
        cal = calibrate_preferences(decisions_path)
    critic_weights: np.ndarray | None = None
    kind_weights: dict[str, float] | None = None
    if isinstance(cal, dict):
        w_raw = cal.get("weights")
        if isinstance(w_raw, list) and len(w_raw) == len(FEATURE_NAMES) and cal.get("fitted", False):
            critic_weights = np.asarray(w_raw, dtype=np.float64)
        if isinstance(cal.get("kindWeights"), dict):
            kind_weights = cal["kindWeights"]

    takes: list[dict] = []
    for idx in range(count):
        arch = _TAKE_ARCHETYPES[idx % len(_TAKE_ARCHETYPES)]
        cand_seed = seed + idx * 101
        drafted = build_director_draft(
            resolved_path,
            raw_bytes,
            locked_shot_indices=locked_list,
            seed=cand_seed,
            min_shot_sec=float(arch["minShotSec"]),
        )
        cand_doc = _apply_archetype_look_fx(drafted["doc"], arch)
        validate_scene_doc(cand_doc)

        ops = json_difference(doc, cand_doc)
        tracks = partition_patch_by_track(ops)
        kind_tag = f"take:{arch['slug']}"
        score, breakdown = _score_candidate_doc(
            cand_doc,
            arch["params"],
            critic_weights=critic_weights,
            kind_weights=kind_weights,
            kind_tag=kind_tag,
        )
        take_id = "take_" + hashlib.sha256(
            f"take:v1:{base_hash}:{cand_seed}:{arch['slug']}:{idx}".encode("utf-8")
        ).hexdigest()[:12]
        advice = (
            f"{arch['advice']}（{breakdown['shotCount']}ショット / "
            f"カメラ{breakdown['uniqueCameras']}種 / QA警告{breakdown['qaWarnings']}件）"
        )
        takes.append(
            {
                "id": take_id,
                "title": f"{arch['title']} #{idx + 1}",
                "baseHash": base_hash,
                "createdAt": timestamp,
                "score": score,
                "advice": advice,
                "kind": kind_tag,
                "seed": cand_seed,
                "parameters": dict(arch["params"]),
                "scoreBreakdown": breakdown,
                "tracks": tracks,
            }
        )

    takes.sort(key=lambda t: (-t["score"], t["id"]))
    return takes


def build_partial_merge_patch(
    take: dict,
    current_base_hash: str,
    *,
    layers: Iterable[str] = TRACK_NAMES,
) -> dict:
    """baseHash 一致を検証した上で、指定トラックのみの RFC6902 パッチを結合して返す。"""
    _validate_take_record(take)
    require(
        isinstance(current_base_hash, str) and bool(current_base_hash.strip()),
        "$.currentBaseHash",
        "current_base_hash が必要です",
    )
    requested = list(layers)
    require(bool(requested), "$.layers", "1つ以上のマージ対象トラックを指定してください")
    unknown = [ly for ly in requested if ly not in TRACK_NAMES]
    require(not unknown, "$.layers", f"未対応のトラック名が含まれています: {unknown}")

    requested_set = set(requested)
    ordered_layers = [ly for ly in _MERGE_TRACK_ORDER if ly in requested_set]

    if take["baseHash"] != current_base_hash:
        return {
            "ok": False,
            "needsRebase": True,
            "takeId": take["id"],
            "baseHash": take["baseHash"],
            "currentBaseHash": current_base_hash,
            "layers": ordered_layers,
            "patch": [],
            "opCount": 0,
            "message": "ベースシーンが変更されているためリベースが必要です（破壊的適用を防止しました）",
        }

    combined_ops: list[dict] = []
    for ly in ordered_layers:
        combined_ops.extend(copy.deepcopy(take["tracks"][ly]))

    return {
        "ok": True,
        "needsRebase": False,
        "takeId": take["id"],
        "baseHash": take["baseHash"],
        "currentBaseHash": current_base_hash,
        "layers": ordered_layers,
        "patch": combined_ops,
        "opCount": len(combined_ops),
    }


# ---------------------------------------------------------------------------
# 3. decisions.jsonl からの Bradley-Terry 好み較正
# ---------------------------------------------------------------------------


def _parse_accepted_flag(record: dict) -> bool | None:
    if isinstance(record.get("accepted"), bool):
        return record["accepted"]
    for key in ("action", "decision", "outcome"):
        val = record.get(key)
        if isinstance(val, str):
            norm = val.strip().lower()
            if norm in {"accept", "accepted", "approve", "approved", "keep", "yes"}:
                return True
            if norm in {"reject", "rejected", "dismiss", "dismissed", "discard", "no"}:
                return False
    return None


def append_decision(decisions_path: Path | str, record: dict) -> dict:
    """1件の採用/却下レコードを decisions.jsonl へ追記する。"""
    require(isinstance(record, dict), "$.record", "判断レコードは辞書が必要です")
    accepted = _parse_accepted_flag(record)
    require(accepted is not None, "$.record", "accept/reject の判断結果が必要です")
    path = Path(decisions_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = copy.deepcopy(record)
    entry.setdefault("ts", _utc_now_iso())
    entry.setdefault("action", "accept" if accepted else "reject")
    entry.setdefault("kind", "general")
    line = json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as fp:
        fp.write(line)
        fp.flush()
        os.fsync(fp.fileno())
    return entry


def load_decisions(decisions_path: Path | str) -> list[dict]:
    """`.cpu-render/decisions.jsonl` から有効な採用/却下レコードを読み込む。"""
    path = Path(decisions_path)
    if not path.is_file():
        return []
    records: list[dict] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        accepted = _parse_accepted_flag(obj)
        if accepted is None:
            continue
        kind = str(obj.get("kind") or obj.get("proposalKind") or "general")
        normalized = copy.deepcopy(obj)
        normalized["accepted"] = accepted
        normalized["action"] = "accept" if accepted else "reject"
        normalized["kind"] = kind
        records.append(normalized)
    return records


def _extract_decision_pairs(records: Sequence[dict]) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
    base_phi = parameter_features(CRITIC_BASE)
    pairs: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    for rec in records:
        params = rec.get("parameters")
        if params is None:
            continue
        try:
            phi = parameter_features(params)
        except Exception:
            continue
        outcome = 1.0 if rec["accepted"] else 0.0
        rec_weight = float(rec.get("weight", 1.0))
        if not (math.isfinite(rec_weight) and rec_weight > 0.0):
            rec_weight = 1.0

        compared = rec.get("comparedParameters")
        if isinstance(compared, list) and compared:
            valid_others = []
            for other in compared:
                try:
                    valid_others.append(parameter_features(other))
                except Exception:
                    continue
            if valid_others:
                per_w = rec_weight / len(valid_others)
                for other_phi in valid_others:
                    pairs.append((phi, other_phi, outcome, per_w))
                continue

        baseline = rec.get("baselineParameters")
        if baseline is not None:
            try:
                other_phi = parameter_features(baseline)
                pairs.append((phi, other_phi, outcome, rec_weight))
                continue
            except Exception:
                pass
        pairs.append((phi, base_phi, outcome, rec_weight))
    return pairs


def calibrate_preferences(decisions_path: Path | str, *, l2: float = 0.5) -> dict:
    """`decisions.jsonl` の採用/却下履歴から Bradley-Terry 好み重みと集計サマリを決定論的に算出する。"""
    records = load_decisions(decisions_path)
    count = len(records)
    accepted_count = sum(1 for r in records if r["accepted"])
    rejected_count = count - accepted_count
    accept_rate = round(accepted_count / count, 4) if count > 0 else 0.0

    kind_buckets: dict[str, dict[str, int]] = {}
    for rec in records:
        k = rec["kind"]
        st = kind_buckets.setdefault(k, {"accepted": 0, "rejected": 0})
        if rec["accepted"]:
            st["accepted"] += 1
        else:
            st["rejected"] += 1

    kind_stats: dict[str, dict] = {}
    kind_weights: dict[str, float] = {}
    ranked_kinds: list[dict] = []
    for k in sorted(kind_buckets.keys()):
        acc = kind_buckets[k]["accepted"]
        rej = kind_buckets[k]["rejected"]
        tot = acc + rej
        rate = round(acc / tot, 4) if tot > 0 else 0.0
        # Laplace スムージングで少数サンプルの極端な振れを防止 (範囲 [-0.5, +0.5])
        kw = round(((acc + 1.0) / (tot + 2.0)) - 0.5, 4)
        row = {
            "kind": k,
            "accepted": acc,
            "rejected": rej,
            "total": tot,
            "acceptRate": rate,
            "weight": kw,
        }
        kind_stats[k] = row
        kind_weights[k] = kw
        ranked_kinds.append(row)

    ranked_kinds.sort(key=lambda r: (-r["acceptRate"], -r["accepted"], r["kind"]))
    preferred_kinds = [r["kind"] for r in ranked_kinds if r["accepted"] > r["rejected"] or (r["accepted"] > 0 and r["acceptRate"] >= 0.5)]

    pairs = _extract_decision_pairs(records)
    if pairs:
        fit = fit_bradley_terry(pairs, l2=l2)
        weights_list = [round(float(w), 6) for w in fit["weights"]]
        fitted = True
        training = {
            "pairwiseCount": fit["pairwiseCount"],
            "pairwiseAccuracy": fit["pairwiseAccuracy"],
            "logLoss": fit["logLoss"],
            "randomBaselineLogLoss": fit["randomBaselineLogLoss"],
            "iterations": fit["iterations"],
            "converged": fit["converged"],
        }
    else:
        weights_list = [0.0 for _ in FEATURE_NAMES]
        fitted = False
        training = {
            "pairwiseCount": 0,
            "pairwiseAccuracy": 0.5,
            "logLoss": round(math.log(2.0), 5),
            "randomBaselineLogLoss": round(math.log(2.0), 5),
            "iterations": 0,
            "converged": False,
        }

    weights_by_feature = {
        name: weights_list[i] for i, name in enumerate(FEATURE_NAMES)
    }

    return {
        "version": 1,
        "method": "bradley_terry_l2",
        "fitted": fitted,
        "count": count,
        "acceptedCount": accepted_count,
        "rejectedCount": rejected_count,
        "acceptRate": accept_rate,
        "preferredKinds": preferred_kinds,
        "kindStats": kind_stats,
        "kindWeights": kind_weights,
        "featureNames": list(FEATURE_NAMES),
        "weights": weights_list,
        "weightsByFeature": weights_by_feature,
        "training": training,
    }
