"""完成MP4を実デコードし、配信条件・映像・音声・シーンの時間品質を監査する。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import hashlib
import html
import json
import math
import struct
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from frame_cache import intervals
from render import get_lib
from scene_io import read_json, require
from scene_output import staged_outputs

DEFAULTS = {
    "blackLevel": 2.0,
    "blackPixelFraction": 0.999,
    "whiteLevel": 254,
    "maxWhiteFraction": 0.15,
    "maxFlickerDelta": 0.30,
    "maxFlickerResidual": 0.12,
    "maxEdgeResidual": 0.08,
    "maxFootDriftMetres": 0.015,
    "maxAngularVelocityDegPerSecond": 1200.0,
    "maxSelfPenetrationMetres": 0.015,
    "maxDeadFaceSeconds": None,
    "targetLufs": -14.0,
    "loudnessToleranceLu": 0.5,
    "maxTruePeakDb": -1.0,
    "truePeakToleranceDb": 0.05,
}


def configuration(path=None):
    given = read_json(path) if path else {}
    allowed = {
        "thresholds",
        "allowedBlackRanges",
        "safeArea",
        "contactRanges",
        "verifyDeterminism",
        "requireAudio",
        "allowSilentAudio",
        "expected",
    }
    require(
        isinstance(given, dict) and not set(given) - allowed,
        "$.config",
        "未知の監査設定があります",
    )
    limits = given.get("thresholds", {})
    require(
        isinstance(limits, dict) and not set(limits) - DEFAULTS.keys(),
        "$.thresholds",
        "未知の閾値です",
    )
    require(
        all(
            (v is None and k == "maxDeadFaceSeconds")
            or (type(v) in (int, float) and math.isfinite(v))
            for k, v in limits.items()
        ),
        "$.thresholds",
        "閾値には有限の数値が必要です",
    )
    limits = DEFAULTS | limits
    require(
        0 <= limits["blackLevel"] <= 255 and 0 <= limits["whiteLevel"] <= 255,
        "$.thresholds",
        "画素の閾値は0〜255です",
    )
    for name in (
        "blackPixelFraction",
        "maxWhiteFraction",
        "maxFlickerDelta",
        "maxFlickerResidual",
        "maxEdgeResidual",
    ):
        require(0 <= limits[name] <= 1, "$.thresholds." + name, "割合は0〜1です")
    require(
        limits["maxEdgeResidual"] > 0,
        "$.thresholds.maxEdgeResidual",
        "正の閾値が必要です",
    )
    for name in (
        "maxFootDriftMetres",
        "maxAngularVelocityDegPerSecond",
        "maxSelfPenetrationMetres",
        "loudnessToleranceLu",
        "truePeakToleranceDb",
    ):
        require(limits[name] >= 0, "$.thresholds." + name, "閾値は0以上です")
    for name in ("verifyDeterminism", "requireAudio", "allowSilentAudio"):
        require(
            name not in given or type(given[name]) is bool,
            "$." + name,
            "真偽値が必要です",
        )
    ranges = given.get("allowedBlackRanges", [])
    check_ranges(ranges, "$.allowedBlackRanges")
    contacts = given.get("contactRanges", {})
    require(
        isinstance(contacts, dict),
        "$.contactRanges",
        "ノード名と左右の接地区間を指定してください",
    )
    for node, sides in contacts.items():
        require(
            isinstance(sides, dict) and set(sides) <= {"left", "right"},
            "$.contactRanges." + node,
            "left / right を指定してください",
        )
        for side, ranges in sides.items():
            check_ranges(ranges, "$.contactRanges." + node + "." + side)
    safe = given.get("safeArea")
    if safe is not None:
        require(
            isinstance(safe, list)
            and len(safe) == 4
            and all(type(x) in (int, float) and math.isfinite(x) for x in safe)
            and 0 <= safe[0] < safe[2] <= 1
            and 0 <= safe[1] < safe[3] <= 1,
            "$.safeArea",
            "正規化矩形 [左,上,右,下] が必要です",
        )
    expected = given.get("expected", {})
    require(
        isinstance(expected, dict)
        and not set(expected) - {"width", "height", "fps", "duration"},
        "$.expected",
        "width / height / fps / duration を指定してください",
    )
    require(
        all(
            type(v) in (int, float) and math.isfinite(v) and v > 0
            for v in expected.values()
        ),
        "$.expected",
        "期待値には正の有限値が必要です",
    )
    return {
        "verifyDeterminism": True,
        "requireAudio": True,
        "allowSilentAudio": False,
        **given,
        "thresholds": limits,
        "explicitThresholds": list(given.get("thresholds", {})),
    }


def check_ranges(ranges, path):
    require(isinstance(ranges, list), path, "半開区間の配列が必要です")
    last = 0
    for span in ranges:
        require(
            isinstance(span, list)
            and len(span) == 2
            and all(type(x) is int for x in span)
            and last <= span[0] < span[1],
            path,
            "0始まり・重複しない昇順の半開区間が必要です",
        )
        last = span[1]


def in_ranges(frame, ranges):
    return any(start <= frame < end for start, end in ranges)


def probe(path):
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


def faststart(path):
    """トップレベルatomをサイズで辿り、moovが最初のmdatより前にあるかを見る。"""
    atoms = []
    length = path.stat().st_size
    with path.open("rb") as stream:
        offset = 0
        while offset + 8 <= length:
            stream.seek(offset)
            size, kind = struct.unpack(">I4s", stream.read(8))
            header = 8
            if size == 1:
                raw = stream.read(8)
                require(len(raw) == 8, "$.input", "MP4 atomのサイズが欠けています")
                size = struct.unpack(">Q", raw)[0]
                header = 16
            elif size == 0:
                size = length - offset
            require(
                header <= size <= length - offset,
                "$.input",
                "MP4 atomのサイズが不正です",
            )
            atoms.append(kind)
            offset += size
    return (
        b"moov" in atoms
        and b"mdat" in atoms
        and atoms.index(b"moov") < atoms.index(b"mdat")
    )


class Report:
    def __init__(self, video, config):
        self.video = video
        self.config = config
        self.checks = []
        self.metrics = {}

    def add(self, code, passed, message, **details):
        self.checks.append(
            {
                "code": code,
                "status": "pass" if passed else "fail",
                "message": message,
                **details,
            }
        )

    def skipped(self, code, message):
        self.checks.append({"code": code, "status": "not_checked", "message": message})

    def frames(self, code, failed, message, **details):
        self.add(
            code, not failed, message, ranges=intervals(sorted(set(failed))), **details
        )

    def result(self):
        passed = all(c["status"] != "fail" for c in self.checks)
        return {
            "ok": passed,
            "kind": "master-check",
            "exitCode": 0 if passed else 3,
            "input": str(self.video),
            "checks": self.checks,
            "metrics": self.metrics,
            "thresholds": self.config["thresholds"],
        }


def metadata(report, info, project):
    streams = info.get("streams", [])
    videos = [s for s in streams if s["codec_type"] == "video"]
    audios = [s for s in streams if s["codec_type"] == "audio"]
    require(len(videos) == 1, "$.input", "映像ストリームが1本必要です")
    v = videos[0]
    fps = Fraction(v.get("avg_frame_rate", "0/1"))
    require(fps > 0, "$.input", "映像FPSが不正です")
    frames = int(v["nb_read_frames"])
    duration = float(v.get("duration", info["format"]["duration"]))
    report.metrics["video"] = {
        "width": v["width"],
        "height": v["height"],
        "fps": float(fps),
        "frames": frames,
        "duration": duration,
        "codec": v["codec_name"],
    }
    tags = {
        k: v.get(k)
        for k in ("color_primaries", "color_transfer", "color_space", "color_range")
    }
    report.add(
        "color_tags",
        tags
        == {
            "color_primaries": "bt709",
            "color_transfer": "bt709",
            "color_space": "bt709",
            "color_range": "tv",
        },
        "BT.709 / limited range の配信タグ",
        actual=tags,
    )
    report.add(
        "faststart", faststart(report.video), "moov atom が映像データより先にある"
    )
    report.add(
        "video_codec",
        v["codec_name"] == "h264" and v.get("pix_fmt") == "yuv420p",
        "H.264 / yuv420p の配信形式",
        actual={k: v.get(k) for k in ("codec_name", "profile", "pix_fmt")},
    )
    expected = dict(report.config.get("expected", {}))
    if project is not None:
        expected = {
            "width": project.w,
            "height": project.h,
            "fps": project.fps,
            "duration": project.frames / project.fps,
            **expected,
        }
        report.add(
            "frame_count",
            frames == project.frames,
            "シーンと完成動画のフレーム数",
            expected=project.frames,
            actual=frames,
        )
    for key, value in expected.items():
        actual = {
            "width": v["width"],
            "height": v["height"],
            "fps": float(fps),
            "duration": duration,
        }[key]
        tolerance = (
            0
            if key in ("width", "height")
            else (0.0001 if key == "fps" else 1 / float(fps))
        )
        report.add(
            "video_" + key,
            abs(actual - value) <= tolerance,
            "完成動画の " + key,
            expected=value,
            actual=actual,
        )
    report.add(
        "duration",
        abs(frames / float(fps) - duration) <= 1 / float(fps),
        "コマ数とストリームの尺が一致する",
    )
    if not audios:
        report.add(
            "audio_stream",
            not report.config["requireAudio"],
            "完成動画に音声ストリームがある",
        )
    else:
        report.add("audio_stream", len(audios) == 1, "音声ストリームが1本である")
        a = audios[0]
        report.add(
            "audio_format",
            a["codec_name"] == "aac"
            and a.get("profile") == "LC"
            and int(a["sample_rate"]) == 48000
            and a.get("channels") == 2,
            "AAC-LC / 48kHz / stereo",
            actual={
                k: a.get(k)
                for k in ("codec_name", "profile", "sample_rate", "channels")
            },
        )
        report.add(
            "audio_duration",
            abs(float(a.get("duration", duration)) - duration)
            <= max(1 / float(fps), 1024 / 48000),
            "映像と音声の尺が一致する",
        )
    return v, audios


def read_exact(stream, size):
    pieces = []
    remaining = size
    while remaining:
        part = stream.read(remaining)
        if not part:
            break
        pieces.append(part)
        remaining -= len(part)
    return b"".join(pieces)


def decode_video(report, video, project):
    width, height = video["width"], video["height"]
    cuts = {s["start"] for s in project.shots} if project is not None else {0}
    limits = report.config["thresholds"]
    black, white = [], []
    allowed = report.config.get("allowedBlackRanges", [])
    from temporal_quality import LuminanceMeter

    luminance_meter = LuminanceMeter(
        limits["maxFlickerDelta"], limits["maxFlickerResidual"]
    )
    try:
        lib = get_lib()
    except OSError:
        lib = None
    npix = width * height
    if lib is not None:
        high_a = np.empty(npix, np.float32)
        high_b = np.empty(npix, np.float32)
        prev_diff = np.empty(npix, np.float32)
        has_prev = False
        has_prev_diff = False
        max_edge_residual = 0.0
        edge_flagged = []
        black_frac_c = ct.c_double(0.0)
        white_frac_c = ct.c_double(0.0)
        rms_c = ct.c_double(-1.0)
        black_level = float(limits["blackLevel"])
        white_level = float(limits["whiteLevel"])
        max_edge_thresh = float(limits["maxEdgeResidual"])
        edge_meter = None
    else:
        edge_meter = FlickerMeter(limits["maxEdgeResidual"])
    count = 0
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(report.video),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    with tempfile.TemporaryFile() as decoder_stderr, subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=decoder_stderr
    ) as proc:
        try:
            while True:
                raw = read_exact(proc.stdout, npix * 3)
                if not raw:
                    break
                require(
                    len(raw) == npix * 3,
                    "$.input",
                    "デコード済みフレームが途中で切れました",
                )
                rgb = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
                if lib is not None:
                    if (
                        lib.audit_rgb_frame(
                            rgb.ctypes.data,
                            width,
                            height,
                            black_level,
                            white_level,
                            high_a.ctypes.data,
                            ct.byref(black_frac_c),
                            ct.byref(white_frac_c),
                        )
                        != 0
                    ):
                        raise MemoryError("映像品質監査バッファを確保できません")
                    black_frac = black_frac_c.value
                    white_frac = white_frac_c.value
                else:
                    black_frac = float((rgb.max(axis=2) <= limits["blackLevel"]).mean())
                    white_frac = float((rgb.min(axis=2) >= limits["whiteLevel"]).mean())
                declared_black = in_ranges(count, allowed)
                if project is not None and count < project.frames:
                    from diagnostics import target_scene

                    source, local = target_scene(project, count)
                    mastering = getattr(project, "mastering", None)
                    master_frame = count
                    if mastering is None:
                        mastering = getattr(source, "mastering", None)
                        master_frame = local
                    declared_black |= (
                        mastering is not None and mastering.factor(master_frame) == 0
                    )
                if (
                    black_frac >= limits["blackPixelFraction"]
                    and not declared_black
                ):
                    black.append(count)
                is_cut = (
                    count in cuts
                    or declared_black
                    or in_ranges(count - 1, allowed)
                    or in_ranges(count - 2, allowed)
                )
                if lib is not None:
                    if is_cut:
                        has_prev = False
                        has_prev_diff = False
                    if has_prev:
                        if (
                            lib.audit_edge_rms(
                                high_a.ctypes.data,
                                high_b.ctypes.data,
                                prev_diff.ctypes.data,
                                npix,
                                int(has_prev_diff),
                                ct.byref(rms_c),
                            )
                            != 0
                        ):
                            raise MemoryError("エッジフリッカー監査バッファを確保できません")
                        if has_prev_diff:
                            score = float(rms_c.value)
                            if score > max_edge_residual:
                                max_edge_residual = score
                            if score > max_edge_thresh:
                                edge_flagged.append(count)
                        has_prev_diff = True
                    high_a, high_b = high_b, high_a
                    has_prev = True
                else:
                    edge_meter.update(rgb, count, cut=is_cut)
                if white_frac > limits["maxWhiteFraction"]:
                    white.append(count)
                luminance_meter.update(rgb, count, cut=is_cut)
                count += 1
            exit_code = proc.wait()
            decoder_stderr.seek(0, 2)
            stderr_bytes = decoder_stderr.tell()
            decoder_stderr.seek(max(0, stderr_bytes - 4096))
            diagnostics = decoder_stderr.read().decode(errors="replace")
            if exit_code != 0:
                raise RuntimeError("動画のデコードに失敗しました: " + diagnostics)
        except BaseException:
            proc.kill()
            proc.wait()
            raise
    report.add(
        "decoded_frames",
        count == int(video["nb_read_frames"]),
        "全映像フレームをデコードした",
        actual=count,
    )
    report.add(
        "decode_errors",
        stderr_bytes == 0,
        "FFmpegのerror診断を検査した",
        exitCode=exit_code,
        stderrBytes=stderr_bytes,
        diagnostics=diagnostics,
    )
    report.frames(
        "black_frames", black, "宣言区間以外の黒フレーム", allowedRanges=allowed
    )
    report.frames("white_clipping", white, "白飛び面積率が閾値以下である")
    luma_result = luminance_meter.report()
    report.frames(
        "flicker",
        luma_result["flaggedFrames"],
        "空間位置に依存しない輝度分布の明滅",
        maximumResidual=luma_result["maximumResidual"],
        maximumMeanDelta=luma_result["maximumMeanDelta"],
        method=luma_result["residualMethod"],
    )
    if edge_meter is not None:
        edge_flagged = edge_meter.flagged
        max_edge_residual = edge_meter.maximum
    report.frames(
        "edge_flicker",
        edge_flagged,
        "輪郭の空間高周波成分の時間方向フリッカー",
        maximumResidual=max_edge_residual,
    )
    report.metrics["decodedFrames"] = count
    report.metrics["luminance"] = {
        "minimum": luma_result["minimumLuminance"],
        "maximum": luma_result["maximumLuminance"],
        "maximumMeanDelta": luma_result["maximumMeanDelta"],
        "maximumDistributionResidual": luma_result["maximumResidual"],
    }


def audio_quality(report, audios):
    if not audios:
        report.skipped("audio_loudness", "音声ストリームがありません")
        return
    from audio_master import decode, measure

    measurement = measure(decode(report.video))
    report.metrics["audio"] = measurement
    lufs, peak = measurement["integratedLufs"], measurement["truePeakDb"]
    limits = report.config["thresholds"]
    if peak is None:
        report.add(
            "audio_loudness",
            report.config["allowSilentAudio"],
            "デジタル無音を明示的に許可している",
        )
        report.add("audio_true_peak", True, "デジタル無音のトゥルーピーク", actual=None)
        return
    report.add(
        "audio_true_peak",
        peak <= limits["maxTruePeakDb"] + limits["truePeakToleranceDb"],
        "デコード音声のトゥルーピークが上限以下である",
        actual=peak,
    )
    if lufs is None:
        report.add(
            "audio_loudness",
            False,
            "統合LUFSを測定できません。400ms未満または絶対ゲート未通過です",
            actual=None,
        )
        return
    peak_limited = peak >= limits["maxTruePeakDb"] - limits["loudnessToleranceLu"]
    minimum = limits["targetLufs"] - limits["loudnessToleranceLu"]
    maximum = limits["targetLufs"] + limits["loudnessToleranceLu"]
    report.add(
        "audio_loudness",
        minimum <= lufs <= maximum or (lufs < minimum and peak_limited),
        "統合ラウドネスが目標内、またはトゥルーピーク優先である",
        actual=lufs,
        peakLimited=peak_limited and lufs < minimum,
    )


def motion_quality(report, project, *, manifest_hashes=None):
    from diagnostics import target_scene
    from motion import rotation_basis
    from shot_quality import face_quad
    from camera_motion import projected_bounds
    from body_proxy import body_proxy_for_model, measure_self_penetration, measure_pose_dynamics

    limits = report.config["thresholds"]
    prior = {}
    anchors = {}
    slip, angular, framing, safe, failed_ik, penetration = [], [], [], [], [], []
    contact_count = 0
    contact_required = False
    motion_count = 0
    penetration_count = 0
    framing_count = 0
    text_count = 0
    largest_drift = 0.0
    max_velocity = 0.0
    max_penetration = 0.0
    dynamics_worlds = {}
    dynamics_meta = {}
    seen_scenes = {}
    hashes = []
    explicit = report.config.get("contactRanges", {})
    matched_nodes = set()
    for frame in range(project.frames):
        scene, local = target_scene(project, frame)
        seen_scenes[str(scene.path)] = scene
        _, shot, camera, transforms, visible, active, _, _ = scene.frame_inputs(
            local, with_motion=False
        )
        reset = set()
        for node, motion in scene.choreos.items():
            if local in motion.resets:
                reset.add(node)
        for node, model in scene.node_models.items():
            if not visible[node]:
                continue
            world = transforms[node]
            posed = scene.pose(node, active[node], local)
            if posed is None:
                continue
            worlds, _, _ = posed
            spring = scene.springs.get(node)
            if spring is not None:
                worlds = spring.apply(local, worlds)
            bones = scene.bones(model)
            parents = {
                c: i
                for i in model.world
                for c in model.doc["nodes"][i].get("children", [])
            }
            token = (str(scene.path), node)
            rotations = []
            for name, spec in bones.items():
                i = spec["node"]
                matrix = (
                    worlds[i]
                    if i not in parents
                    else np.linalg.solve(worlds[parents[i]], worlds[i])
                )
                rotations.append(rotation_basis(matrix))
            if rotations:
                current = np.asarray(rotations)
                if (
                    token in prior
                    and prior[token][0] == frame - 1
                    and node not in reset
                ):
                    delta = np.einsum(
                        "nij,njk->nik", prior[token][1].transpose(0, 2, 1), current
                    )
                    velocity = (
                        float(
                            np.max(
                                np.degrees(
                                    np.arccos(
                                        np.clip(
                                            (np.trace(delta, axis1=1, axis2=2) - 1) / 2,
                                            -1,
                                            1,
                                        )
                                    )
                                )
                            )
                        )
                        * project.fps
                    )
                    max_velocity = max(max_velocity, velocity)
                    if velocity > limits["maxAngularVelocityDegPerSecond"]:
                        angular.append(frame)
                prior[token] = (frame, current)
                motion_count += 1
            motion = scene.choreos.get(node)
            if motion is not None and all(
                s + b in motion.skeleton.bones
                for s in ("left", "right")
                for b in ("UpperArm", "LowerArm", "Hand")
            ):
                proxy = getattr(motion.skeleton, "proxy", None) or body_proxy_for_model(model)
                pen_res = measure_self_penetration(proxy, motion.skeleton, worlds)
                penetration_count += 1
                if pen_res["maxDepth"] > max_penetration:
                    max_penetration = pen_res["maxDepth"]
                if pen_res["maxDepth"] > limits["maxSelfPenetrationMetres"]:
                    penetration.append(frame)
                dynamics_worlds.setdefault(token, []).append((local, worlds))
                tempo = scene.doc.get("timeline", {}).get("tempo", {}) if hasattr(scene, "doc") else {}
                bpm = float(tempo["bpm"]) if isinstance(tempo, dict) and isinstance(tempo.get("bpm"), (int, float)) else 120.0
                bpb = float(tempo["beatsPerBar"]) if isinstance(tempo, dict) and isinstance(tempo.get("beatsPerBar"), (int, float)) else 4.0
                dynamics_meta[token] = (node, motion.skeleton, proxy, float(scene.fps), bpm, bpb)
            needs_contacts = (
                motion is not None and motion.lock is not None
            ) or node in explicit
            if needs_contacts:
                contact_required = True
                matched_nodes.add(node)
                require(
                    motion is not None,
                    "$.contactRanges." + node,
                    "接地監査には振付の骨・足裏定義が必要です",
                )
                requests = motion.contact_requests(local)
                success = motion.contacts(local)
                for side in ("left", "right"):
                    requested = requests[side]
                    if side in explicit.get(node, {}):
                        requested = in_ranges(frame, explicit[node][side])
                    anchor_key = (token, side)
                    if not requested or node in reset:
                        anchors.pop(anchor_key, None)
                    if not requested:
                        continue
                    contact_count += 1
                    if requests[side] and not success[side]:
                        failed_ik.append(frame)
                    foot = (
                        world
                        @ worlds[motion.skeleton.bones[side + "Foot"]]
                        @ motion.skeleton.soles[side + "Foot"]
                    )
                    toe = (
                        world
                        @ worlds[motion.skeleton.bones[side + "Toes"]]
                        @ motion.skeleton.soles[side + "Toes"]
                    )
                    points = np.stack((foot[:3], toe[:3]))
                    anchor = anchors.setdefault(anchor_key, points)
                    drift = float(np.max(np.linalg.norm(points - anchor, axis=1)))
                    largest_drift = max(largest_drift, drift)
                    if drift > limits["maxFootDriftMetres"]:
                        slip.append(frame)
        overlays = getattr(scene, "overlays", None)
        if overlays is not None:
            for text in overlays.bounds(local):
                text_count += 1
                left, top, right, bottom = text["normalized"]
                area = report.config.get(
                    "safeArea",
                    (getattr(scene, "profile", None) or {}).get(
                        "textArea", text["safe"]
                    ),
                )
                if (
                    left < area[0]
                    or top < area[1]
                    or right > area[2]
                    or bottom > area[3]
                ):
                    safe.append(frame)
        subjects = shot.get("subjects", [])
        if subjects:
            _, _, _, _, batches, mvp, _ = scene.frame_geometry(local)
            for node in subjects:
                framing_count += 1
                model = scene.node_models.get(node)
                intent = shot.get("intent", shot.get("framing", ""))
                if isinstance(intent, dict):
                    intent = intent.get("framing", "")
                profile = getattr(scene, "profile", None)
                if profile and not intent:
                    intent = "full_body"
                if model is not None and scene.bones(model) and not intent:
                    expressions = scene.expression_inputs(node, local, camera)
                    _, pose, offset = scene.actor(
                        node, active[node], expressions, transforms[node], frame=local
                    )
                    placement = transforms[node].copy()
                    placement[:3, 3] += placement[:3, 1] * offset
                    quad = face_quad(model, placement, pose)
                    bound = (
                        projected_bounds(quad, mvp)
                        if quad is not None
                        else {"inside": True}
                    )
                else:
                    points = scene.subject_points(
                        batches, node, intent or "full_body", frame=local
                    )
                    bound = (
                        projected_bounds(points, mvp)
                        if len(points)
                        else {"inside": False}
                    )
                subject_area = (getattr(scene, "profile", None) or {}).get(
                    "subjectArea", [0, 0, 1, 1]
                )
                ndc = bound.get("ndc")
                within_area = True
                if ndc is not None:
                    left, bottom, right, top = ndc
                    rectangle = [
                        (left + 1) / 2,
                        (1 - top) / 2,
                        (right + 1) / 2,
                        (1 - bottom) / 2,
                    ]
                    within_area = (
                        rectangle[0] >= subject_area[0] - 1e-6
                        and rectangle[1] >= subject_area[1] - 1e-6
                        and rectangle[2] <= subject_area[2] + 1e-6
                        and rectangle[3] <= subject_area[3] + 1e-6
                    )
                if not bound["inside"] or not within_area:
                    framing.append(frame)
    if report.config["verifyDeterminism"] and manifest_hashes is None:
        workers = min(4, max(1, project.frames))
        if workers >= 2 and project.frames >= 8:
            def _hash_frame(idx):
                return hashlib.sha256(project.frame(idx)).hexdigest()

            with ThreadPoolExecutor(max_workers=workers) as pool:
                pending = []
                for idx in range(project.frames):
                    pending.append(pool.submit(_hash_frame, idx))
                    if len(pending) >= workers * 2:
                        hashes.append(pending.pop(0).result())
                for fut in pending:
                    hashes.append(fut.result())
        else:
            for idx in range(project.frames):
                hashes.append(hashlib.sha256(project.frame(idx)).hexdigest())
    elif manifest_hashes is not None:
        hashes = list(manifest_hashes)
    require(
        set(explicit) <= matched_nodes,
        "$.contactRanges",
        "接地区間を指定したノードが描画対象にありません",
    )
    report.frames(
        "foot_drift",
        slip,
        "接地区間の足首・つま先のワールド位置ドリフト",
        samples=contact_count,
        maximumMetres=largest_drift,
    )
    report.frames("foot_ik", failed_ik, "接地要求に対してIKが到達できる")
    if contact_required:
        report.add(
            "foot_contact_coverage",
            contact_count > 0,
            "接地を要求した振付に検査対象フレームがある",
            samples=contact_count,
        )
    if not contact_required:
        report.skipped(
            "foot_contact_coverage",
            "footLock または contactRanges が指定されていません",
        )
    for code, failed, message, samples, details in (
        (
            "joint_velocity",
            angular,
            "ボーンローカル回転の角速度",
            motion_count,
            {"maximumDegPerSecond": max_velocity},
        ),
        (
            "self_penetration",
            penetration,
            "ボディプロキシ基準の腕・手首の自己貫通深さ",
            penetration_count,
            {"maximumMetres": max_penetration},
        ),
        ("framing", framing, "顔または全身の指定領域が画面内にある", framing_count, {}),
        (
            "text_safe_area",
            safe,
            "縁取り・影を含むテロップがセーフエリア内にある",
            text_count,
            {},
        ),
    ):
        if samples:
            report.frames(code, failed, message, samples=samples, **details)
        else:
            report.skipped(code, "シーンに検査対象がありません")
    from score_quality import measure_dance_expressiveness

    pose_dynamics = {}
    node_counts = {}
    for token in dynamics_worlds:
        node_name = dynamics_meta[token][0]
        node_counts[node_name] = node_counts.get(node_name, 0) + 1
    for token, pairs in dynamics_worlds.items():
        node_name, skel_obj, proxy_obj, s_fps, s_bpm, s_bpb = dynamics_meta[token]
        key_name = (
            f"{Path(token[0]).name}:{node_name}"
            if node_counts[node_name] > 1
            else node_name
        )
        frame_idxs = [p[0] for p in pairs]
        seq = [p[1] for p in pairs]
        pose_dynamics[key_name] = measure_dance_expressiveness(
            skel_obj,
            seq,
            fps=s_fps,
            bpm=s_bpm,
            beats_per_bar=s_bpb,
            frame_indices=frame_idxs,
            proxy=proxy_obj,
        )
    report.metrics["motion"] = {
        "contactSamples": contact_count,
        "maxFootDriftMetres": largest_drift,
        "maxAngularVelocityDegPerSecond": max_velocity,
        "selfPenetrationSamples": penetration_count,
        "maxSelfPenetrationMetres": max_penetration,
        "poseDynamics": pose_dynamics,
    }
    from performance import measure_performance_expressiveness

    perf_metrics = {}
    for _, sc in sorted(seen_scenes.items()):
        for k, v in measure_performance_expressiveness(sc).items():
            perf_metrics[k] = v
    report.metrics["performance"] = perf_metrics
    max_dead_limit = report.config["thresholds"].get("maxDeadFaceSeconds")
    if max_dead_limit is not None and perf_metrics:
        dead_failed = [
            f"{k}:{v['maxDeadFaceSeconds']}s"
            for k, v in perf_metrics.items()
            if v["maxDeadFaceSeconds"] > max_dead_limit
        ]
        report.add(
            "performance_dead_face",
            not dead_failed,
            "連続デッドフェイス時間が閾値以内",
            limitSeconds=max_dead_limit,
            exceeded=dead_failed,
        )
    return hashes


def determinism(report, project, hashes, bakes, *, manifest_used=False, manifest_mp4_verified=None):
    if not report.config["verifyDeterminism"]:
        if manifest_used:
            raise ValueError("--manifest を指定したときは verifyDeterminism を無効にできません")
        report.skipped("determinism", "設定で再描画の照合を無効にしています")
        return
    from scene import open_project

    options = (
        {"profile": project.profile_name} if hasattr(project, "profile_name") else {}
    )
    again = open_project(project.path, bakes, **options)
    again.prepare_parallel()
    failed = []
    workers = min(4, max(1, project.frames))
    if workers >= 2 and project.frames >= 8:
        def _check_frame(idx):
            return idx, hashlib.sha256(again.frame(idx)).hexdigest()

        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = []
            for idx in reversed(range(project.frames)):
                pending.append(pool.submit(_check_frame, idx))
                if len(pending) >= workers * 2:
                    f, actual = pending.pop(0).result()
                    if actual != hashes[f]:
                        failed.append(f)
            for fut in pending:
                f, actual = fut.result()
                if actual != hashes[f]:
                    failed.append(f)
    else:
        for frame in reversed(range(project.frames)):
            actual = hashlib.sha256(again.frame(frame)).hexdigest()
            if actual != hashes[frame]:
                failed.append(frame)
    again.verify_assets()
    extra = {}
    if manifest_used:
        extra["manifestMp4Verified"] = bool(manifest_mp4_verified)
    report.frames(
        "determinism",
        failed,
        "独立に開き直し、逆順で全コマのRGB SHA-256を照合した",
        samples=project.frames,
        **extra,
    )


def html_report(report):
    rows = []
    for check in report["checks"]:
        details = {
            k: v for k, v in check.items() if k not in ("code", "status", "message")
        }
        rows.append(
            "<tr><td>"
            + html.escape(check["code"])
            + "</td><td>"
            + html.escape(check["status"])
            + "</td><td>"
            + html.escape(check["message"])
            + "</td><td><pre>"
            + html.escape(json.dumps(details, ensure_ascii=False, indent=2))
            + "</pre></td></tr>"
        )
    return (
        '<!doctype html><html lang="ja"><meta charset="utf-8"><title>完パケ監査</title><style>body{font:16px system-ui;margin:2rem;background:#151821;color:#e9edf4}table{border-collapse:collapse;width:100%}td,th{padding:.6rem;border:1px solid #526071;text-align:left}pre{white-space:pre-wrap}h1{font-size:1.5rem}</style><h1>完パケ監査 '
        + ("合格" if report["ok"] else "品質基準違反")
        + "</h1><p>"
        + html.escape(report["input"])
        + "</p><table><tr><th>検査</th><th>結果</th><th>内容</th><th>測定値・区間</th></tr>"
        + "".join(rows)
        + "</table></html>"
    )


def audit(video, *, scene=None, bakes=None, config=None, profile=None, manifest=None, _asset_paths=None, _asset_refs=None):
    video = Path(video).resolve()
    require(video.is_file(), "$.input", "完成MP4が見つかりません")
    with video.open("rb") as stream:
        video_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    settings = configuration(config)
    manifest_hashes = None
    manifest_mp4_verified = None
    if manifest is not None:
        manifest = Path(manifest)
        manifest_data = manifest.read_bytes()
        manifest_sha = hashlib.sha256(manifest_data).hexdigest()
        doc = read_json(manifest, manifest_data)
        rgb_list = doc.get("rgb_sha256")
        require(
            isinstance(rgb_list, list) and all(isinstance(h, str) and len(h) == 64 for h in rgb_list),
            "$.manifest",
            "マニフェストに有効な rgb_sha256 配列が必要です",
        )
        mp4_hash = doc.get("mp4_sha256")
        if mp4_hash is not None:
            require(
                isinstance(mp4_hash, str) and mp4_hash == video_hash,
                "$.manifest",
                "マニフェストの mp4_sha256 が監査対象の完成MP4と一致しません",
            )
            manifest_mp4_verified = True
        else:
            manifest_mp4_verified = False
        manifest_hashes = rgb_list
    project = None
    if scene is not None:
        from scene import open_project

        options = {"profile": profile} if profile is not None else {}
        project = open_project(Path(scene), bakes, **options)
        if _asset_paths is not None:
            _asset_paths.update((project.path.parent / p).resolve() for p in project.hashes)
        if _asset_refs is not None:
            _asset_refs.update((project.path.parent, p) for p in project.hashes)
        project.prepare_parallel()
    if project is None and manifest is not None:
        raise ValueError("--manifest は --scene と併せて指定してください")
    if project is not None and manifest_hashes is not None and not settings["verifyDeterminism"]:
        raise ValueError("--manifest を指定したときは verifyDeterminism を無効にできません")
    if project is not None:
        master = getattr(project, "mastering", None)
        audio = (
            master.spec.get("audio", {})
            if master is not None
            else getattr(project, "doc", {}).get("mastering", {}).get("audio", {})
        )
        for name in ("targetLufs", "maxTruePeakDb"):
            if name in audio and name not in settings["explicitThresholds"]:
                settings["thresholds"][name] = audio[name]
    report = Report(video, settings)
    info = probe(video)
    v, audios = metadata(report, info, project)
    frame_count = int(v["nb_read_frames"])
    ranges = settings.get("allowedBlackRanges", []) + [
        span
        for node in settings.get("contactRanges", {}).values()
        for side in node.values()
        for span in side
    ]
    require(
        all(end <= frame_count for _, end in ranges),
        "$.config",
        "監査区間が動画の尺を超えています",
    )
    decode_video(report, v, project)
    audio_quality(report, audios)
    if project is not None:
        if manifest_hashes is not None:
            require(
                len(manifest_hashes) == project.frames,
                "$.manifest",
                "マニフェストのコマ数がシーンと一致しません",
            )
        hashes = motion_quality(report, project, manifest_hashes=manifest_hashes)
        determinism(
            report,
            project,
            hashes,
            bakes,
            manifest_used=manifest_hashes is not None,
            manifest_mp4_verified=manifest_mp4_verified,
        )
        project.verify_assets()
    else:
        for name in (
            "foot_drift",
            "joint_velocity",
            "text_safe_area",
            "framing",
            "determinism",
        ):
            report.skipped(name, "--scene を指定すると検査します")
    with video.open("rb") as stream:
        require(
            hashlib.file_digest(stream, "sha256").hexdigest() == video_hash,
            "$.input",
            "監査中に完成動画が更新されました",
        )
    result = report.result()
    result["inputSha256"] = video_hash
    if manifest is not None:
        require(hashlib.sha256(manifest.read_bytes()).hexdigest() == manifest_sha,
                "$.manifest", "監査中にマニフェストが更新されました")
        result["manifestSha256"] = manifest_sha
    if project is not None:
        result["scene"] = {
            "path": str(project.path),
            "sha256": project.scene_hash,
            "profile": getattr(project, "profile_name", None),
        }
    return result


def run(args):
    paths = [args.out, args.html or args.out.with_suffix(".html")]
    sources = {
        Path(p).resolve()
        for p in (args.input, args.scene, args.config, args.manifest)
        if p is not None
    }
    asset_paths = set()
    asset_refs = set()
    result = audit(
        args.input,
        scene=args.scene,
        bakes=args.bakes,
        config=args.config,
        profile=args.profile,
        manifest=args.manifest,
        _asset_paths=asset_paths,
        _asset_refs=asset_refs,
    )
    sources.update(asset_paths)
    # 公開直前にも素材参照先の現在のリンク先を再解決し、開始時・終了時の両方を保護する。
    sources.update((base / rel).resolve() for base, rel in asset_refs)
    require(
        len({p.resolve() for p in paths}) == len(paths)
        and not sources & {p.resolve() for p in paths},
        "$.out",
        "出力同士または入力素材と出力が重複しています",
    )
    with staged_outputs(paths) as (json_path, html_path):
        json_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        html_path.write_text(html_report(result))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return result["exitCode"]


def configure_parser(parser):
    parser.add_argument("input", type=Path)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--profile")
    parser.add_argument("--bakes", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--html", type=Path)
    return parser


def main(argv=None):
    parser = configure_parser(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        ZeroDivisionError,
    ) as exc:
        print(
            json.dumps(
                {"ok": False, "path": getattr(exc, "path", "$"), "error": str(exc)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    sys.exit(main())
