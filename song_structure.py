"""楽曲音声から共通 Song Structure IR（拍グリッド・セクション・帯域エネルギー・ドロップ）を生成・検証する。"""

import argparse
import ctypes
import errno
import hashlib
import json
import math
import os
import select
import subprocess
import sys
import tempfile
import time
from bisect import bisect_right
from fractions import Fraction
from functools import cache
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator

from scene_io import require
from timeline import rational

RATE = 16000
N_FFT = 1024
HOP = 160  # 10 ms (100 Hz)
MIN_FPS = 0.25
MAX_AUDIO_SECONDS = 1800.0
MAX_FRAMES = int(MAX_AUDIO_SECONDS * 240)
MAX_INPUT_BYTES = 512 * 1024 * 1024  # 512 MiB
MAX_JSON_BYTES = 32 * 1024 * 1024  # 32 MiB
PROBE_BYTES = 1024 * 1024  # 1 MiB (-probesize と一致)
DECODE_TIMEOUT_SECONDS = 180.0
TRACK_NAMES = ("low", "mid", "high", "total", "onset")
_PLAYLIST_PREFIXES = (b"#extm3u", b"ffconcat", b"[playlist]", b"<asx", b"<?xml", b"<mpd", b"<smil")
_RENAME_EXCL_DARWIN = 0x00000004
_RENAME_NOREPLACE_LINUX = 1
_AT_FDCWD_LINUX = -100


@cache
def _validator():
    schema_path = Path(__file__).with_name("song_structure.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def _reject_duplicate_keys(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"JSON に重複キーが含まれています: {k}")
        obj[k] = v
    return obj


def _loads_strict_json(raw_bytes: bytes):
    try:
        return json.loads(
            raw_bytes.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"JSON の解析に失敗しました: {exc}") from exc


def _require_strict_int(value, path):
    require(type(value) is int, path, "厳密な整数(float不可)が必要です")
    return value


def _to_finite_float(value, path):
    require(
        isinstance(value, (int, float, np.number)) and not isinstance(value, bool),
        path,
        "数値が必要です",
    )
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(f"{path}: 数値が浮動小数点の範囲を超えています") from exc
    require(math.isfinite(num), path, "非有限値(NaN/Inf)は使用できません")
    return num


def _require_finite_tree(value, path="$"):
    """反復走査で任意 JSON ツリー内の全数値が有限であることを検証する（再帰上限を回避）。"""
    stack = [(value, path)]
    while stack:
        cur, cur_path = stack.pop()
        if isinstance(cur, bool) or cur is None or isinstance(cur, str):
            continue
        if isinstance(cur, (int, float)):
            _to_finite_float(cur, cur_path)
            continue
        if isinstance(cur, list):
            for idx in range(len(cur) - 1, -1, -1):
                stack.append((cur[idx], f"{cur_path}[{idx}]"))
        elif isinstance(cur, dict):
            for key, item in cur.items():
                stack.append((item, f"{cur_path}.{key}"))


def _read_json_bytes_bounded(path: Path, field_path: str) -> bytes:
    """サイズ上限付きで JSON ファイルを読み込む。"""
    try:
        with path.open("rb") as fp:
            data = fp.read(MAX_JSON_BYTES + 1)
    except OSError as exc:
        raise ValueError(f"{field_path}: ファイルを読み込めません: {path} ({exc})") from exc
    require(
        len(data) <= MAX_JSON_BYTES,
        field_path,
        f"JSON ファイルサイズが上限({MAX_JSON_BYTES // (1024 * 1024)} MiB)を超えています",
    )
    return data


def _rename_exclusive_atomic(src: Path, dst: Path):
    """OS レベルの排他的原子的リネーム（renamex_np / renameat2）を実行する。"""
    src_b = os.fsencode(src)
    dst_b = os.fsencode(dst)
    if sys.platform == "darwin":
        libc = ctypes.CDLL("libSystem.B.dylib", use_errno=True)
        fn = libc.renamex_np
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        rc = fn(src_b, dst_b, _RENAME_EXCL_DARWIN)
        if rc != 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err), str(src), None, str(dst))
        return
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        fn = getattr(libc, "renameat2", None)
        if fn is None:
            raise OSError(errno.ENOSYS, "renameat2 unavailable")
        fn.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        fn.restype = ctypes.c_int
        rc = fn(_AT_FDCWD_LINUX, src_b, _AT_FDCWD_LINUX, dst_b, _RENAME_NOREPLACE_LINUX)
        if rc != 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err), str(src), None, str(dst))
        return
    raise OSError(errno.EOPNOTSUPP, "exclusive atomic rename unavailable")


def _write_new_json_atomic(out: Path, doc):
    """新規出力専用の原子的JSON書き出し。サイズ上限と既存ファイル保護を厳格に維持する。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    require(
        len(payload) <= MAX_JSON_BYTES,
        "$.out",
        f"出力 JSON サイズ({len(payload)} bytes)が読み込み上限({MAX_JSON_BYTES} bytes)を超えています",
    )
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=out.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(payload)
            fp.flush()
            os.fsync(fp.fileno())
        # umask を尊重したパーミッションを設定
        cur_umask = os.umask(0)
        os.umask(cur_umask)
        tmp_path.chmod(0o666 & ~cur_umask)
        try:
            os.link(tmp_path, out)
        except FileExistsError as exc:
            raise ValueError(
                f"既存ファイル保護のため新しい出力先を指定してください: {out}"
            ) from exc
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV):
                raise
            # ハードリンク非対応 FS では完成済み一時ファイルの排他的原子的リネームのみ許可
            try:
                _rename_exclusive_atomic(tmp_path, out)
            except FileExistsError as exc2:
                raise ValueError(
                    f"既存ファイル保護のため新しい出力先を指定してください: {out}"
                ) from exc2
            except OSError as exc2:
                if exc2.errno == errno.EEXIST:
                    raise ValueError(
                        f"既存ファイル保護のため新しい出力先を指定してください: {out}"
                    ) from exc2
                raise ValueError(
                    f"このファイルシステムでは既存保護付き原子的公開を行えません: {out} ({exc2})"
                ) from exc2
    finally:
        tmp_path.unlink(missing_ok=True)


def validate_song_structure(doc):
    """Song Structure IR のスキーマ・有限値・厳密整数・小節整合・単調性・区間連続性を厳格検証する。"""
    require(
        isinstance(doc, dict) and doc.get("kind") == "song_structure_ir",
        "$.kind",
        "song_structure_ir 形式の JSON が必要です",
    )
    _require_finite_tree(doc)
    first_err = next(_validator().iter_errors(doc), None)
    if first_err is not None:
        path = ".".join(map(str, first_err.path)) or "$"
        raise ValueError(f"Song Structure IR スキーマ違反 ({path}): {first_err.message}")

    _require_strict_int(doc["schemaVersion"], "$.schemaVersion")
    frames = _require_strict_int(doc["frames"], "$.frames")
    fps = float(doc["fps"])
    require(1 <= frames <= MAX_FRAMES, "$.frames", f"frames は 1〜{MAX_FRAMES} の範囲で指定してください")
    expected_dur = frames / fps
    actual_dur = float(doc["durationSeconds"])
    require(
        abs(actual_dur - expected_dur) <= max(1e-6, 1e-6 * expected_dur),
        "$.durationSeconds",
        f"durationSeconds ({actual_dur}) が frames / fps ({expected_dur}) と一致しません",
    )
    beats_per_bar = _require_strict_int(doc["timeSignature"][0], "$.timeSignature[0]")
    _require_strict_int(doc["timeSignature"][1], "$.timeSignature[1]")

    first_beat_sec = float(doc["firstBeatSeconds"])
    require(
        first_beat_sec < expected_dur + 1e-6,
        "$.firstBeatSeconds",
        "firstBeatSeconds は曲長未満である必要があります",
    )

    prev_f = -1
    prev_pos = (-1, -1)
    downbeat_frame = {}
    for i, b in enumerate(doc["beats"]):
        b_idx = _require_strict_int(b["beatIndex"], f"$.beats[{i}].beatIndex")
        bar_idx = _require_strict_int(b["barIndex"], f"$.beats[{i}].barIndex")
        bib = _require_strict_int(b["beatInBar"], f"$.beats[{i}].beatInBar")
        f = _require_strict_int(b["frame"], f"$.beats[{i}].frame")
        require(b_idx == i, f"$.beats[{i}].beatIndex", "beatIndex は 0 始まりの連番が必要です")
        require(0 <= f < frames, f"$.beats[{i}].frame", "ビートフレームが範囲外です")
        require(f > prev_f, f"$.beats[{i}].frame", "ビートフレームは狭義単調増加が必要です")
        require(bib < beats_per_bar, f"$.beats[{i}].beatInBar", "beatInBar が拍子を超えています")
        require(
            b["isDownbeat"] is (bib == 0),
            f"$.beats[{i}].isDownbeat",
            "isDownbeat は beatInBar == 0 と一致する必要があります",
        )
        pos = (bar_idx, bib)
        if i == 0:
            require(bar_idx == 0 and bib == 0, "$.beats[0]", "先頭拍は barIndex=0, beatInBar=0 が必要です")
            expected_f0 = min(frames - 1, max(0, int(round(rational(first_beat_sec) * rational(fps)))))
            require(
                abs(f - expected_f0) <= 1,
                "$.beats[0].frame",
                f"先頭拍フレーム({f})が firstBeatSeconds ({first_beat_sec}s -> f={expected_f0}) と一致しません",
            )
        else:
            require(pos > prev_pos, f"$.beats[{i}].barIndex", "(barIndex, beatInBar) は狭義単調増加が必要です")
        if b["isDownbeat"]:
            downbeat_frame[bar_idx] = f
        prev_f = f
        prev_pos = pos

    secs = doc["sections"]
    require(
        _require_strict_int(secs[0]["startFrame"], "$.sections[0].startFrame") == 0,
        "$.sections[0].startFrame",
        "先頭セクションはフレーム0開始が必要です",
    )
    require(
        _require_strict_int(secs[0]["startBar"], "$.sections[0].startBar") == 0,
        "$.sections[0].startBar",
        "先頭セクションは startBar=0 が必要です",
    )
    for i, s in enumerate(secs):
        s_idx = _require_strict_int(s["index"], f"$.sections[{i}].index")
        sf = _require_strict_int(s["startFrame"], f"$.sections[{i}].startFrame")
        ef = _require_strict_int(s["endFrame"], f"$.sections[{i}].endFrame")
        sb = _require_strict_int(s["startBar"], f"$.sections[{i}].startBar")
        eb = _require_strict_int(s["endBar"], f"$.sections[{i}].endBar")
        require(s_idx == i, f"$.sections[{i}].index", "セクション index は連番が必要です")
        require(0 <= sf < ef <= frames, f"$.sections[{i}]", "セクション区間が不正です")
        require(0 <= sb < eb, f"$.sections[{i}].startBar", "startBar < endBar が必要です")
        require(
            float(s["meanEnergy"]) <= float(s["peakEnergy"]) + 1e-6,
            f"$.sections[{i}].meanEnergy",
            "meanEnergy は peakEnergy 以下である必要があります",
        )
        if i > 0:
            require(
                sf == secs[i - 1]["endFrame"],
                f"$.sections[{i}].startFrame",
                "セクション区間は隙間なく連続している必要があります",
            )
            require(
                sb == secs[i - 1]["endBar"],
                f"$.sections[{i}].startBar",
                "セクションの小節番号 (startBar/endBar) は連続している必要があります",
            )
            if sb in downbeat_frame:
                require(
                    sf == downbeat_frame[sb],
                    f"$.sections[{i}].startFrame",
                    f"startFrame({sf}) が小節 {sb} のダウンビート({downbeat_frame[sb]})と一致しません",
                )
    require(
        secs[-1]["endFrame"] == frames,
        "$.sections[-1].endFrame",
        "末尾セクションは総フレーム数で終わる必要があります",
    )

    total_bars = secs[-1]["endBar"]
    last_beat_bar = doc["beats"][-1]["barIndex"]
    require(
        total_bars > last_beat_bar,
        "$.sections[-1].endBar",
        f"末尾セクションの endBar({total_bars}) は最終拍の小節({last_beat_bar})より大きい必要があります",
    )
    prev_drop = -1
    for i, d in enumerate(doc["drops"]):
        df = _require_strict_int(d["frame"], f"$.drops[{i}].frame")
        db = _require_strict_int(d["barIndex"], f"$.drops[{i}].barIndex")
        require(0 <= df < frames, f"$.drops[{i}].frame", "ドロップフレームが範囲外です")
        require(df > prev_drop, f"$.drops[{i}].frame", "drops は狭義昇順が必要です")
        require(0 <= db < total_bars, f"$.drops[{i}].barIndex", "ドロップの barIndex が小節範囲外です")
        if db in downbeat_frame:
            require(
                df == downbeat_frame[db],
                f"$.drops[{i}].frame",
                f"ドロップフレーム({df})が小節 {db} のダウンビート({downbeat_frame[db]})と一致しません",
            )
        prev_drop = df

    es = doc["energySummary"]
    require(
        float(es["p25"]) <= float(es["p75"]) + 1e-6
        and float(es["p75"]) <= float(es["max"]) + 1e-6
        and float(es["mean"]) <= float(es["max"]) + 1e-6,
        "$.energySummary",
        "energySummary の順序 (p25 <= p75 <= max, mean <= max) が不正です",
    )

    prev_pb = -1
    for i, pf in enumerate(doc["phraseBoundaries"]):
        pfi = _require_strict_int(pf, f"$.phraseBoundaries[{i}]")
        require(0 <= pfi < frames, f"$.phraseBoundaries[{i}]", "フレーズ境界が範囲外です")
        require(pfi > prev_pb, f"$.phraseBoundaries[{i}]", "phraseBoundaries は狭義昇順が必要です")
        prev_pb = pfi

    for name in TRACK_NAMES:
        keys = doc["tracks"][name]
        prev_k = -1
        for j, item in enumerate(keys):
            kf = _require_strict_int(item["f"], f"$.tracks.{name}[{j}].f")
            require(0 <= kf < frames, f"$.tracks.{name}[{j}].f", "トラックキーが範囲外です")
            require(kf > prev_k, f"$.tracks.{name}[{j}].f", "トラックキーは狭義単調増加が必要です")
            prev_k = kf
        require(keys[0]["f"] == 0, f"$.tracks.{name}[0].f", "トラックはフレーム0から始まる必要があります")

    return doc


def decode_audio_safe(audio_path: Path):
    """入力音声を専用一時スナップショットへ複製・ハッシュしてから FFmpeg で 16 kHz mono float32 へデコードする。"""
    audio_path = Path(audio_path).resolve()
    require(audio_path.is_file(), "$.input", f"音声ファイルが見つかりません: {audio_path}")

    max_bytes = int(round(MAX_AUDIO_SECONDS * RATE)) * 4
    deadline = time.monotonic() + DECODE_TIMEOUT_SECONDS
    chunks = []
    total_bytes = 0

    with tempfile.TemporaryDirectory(prefix=".song-audio-") as tmp:
        snap = Path(tmp) / ("input" + (audio_path.suffix or ".bin"))
        hasher = hashlib.sha256()
        copied = 0
        first_chunk = True
        try:
            with audio_path.open("rb") as src_fp, snap.open("wb") as dst_fp:
                while True:
                    if time.monotonic() > deadline:
                        raise TimeoutError("音声スナップショットの読み込みがタイムアウトしました")
                    block = src_fp.read(PROBE_BYTES)
                    if not block:
                        break
                    if first_chunk:
                        first_chunk = False
                        stripped = block.lstrip(b"\xef\xbb\xbf").lstrip()
                        head = stripped[:128].lower()
                        if any(head.startswith(p) for p in _PLAYLIST_PREFIXES):
                            raise ValueError(
                                "プレイリスト/外部参照形式（m3u8/ffconcat/XML 等）の入力はセキュリティ上使用できません"
                            )
                        # XML コメント等で始まる DASH マニフェストを確実に拒否（末尾 NUL による回避不可・音声コンテナは '<' で始まらない）
                        if stripped.startswith(b"<"):
                            low_probe = stripped.lower()
                            if b"<mpd" in low_probe and (
                                b"dash:profile" in low_probe or b"mpeg:dash" in low_probe
                            ):
                                raise ValueError(
                                    "外部参照マニフェスト形式（DASH）の入力はセキュリティ上使用できません"
                                )
                    copied += len(block)
                    if copied > MAX_INPUT_BYTES:
                        raise ValueError(
                            f"入力音声ファイルが上限サイズ({MAX_INPUT_BYTES // (1024 * 1024)} MiB)を超えています"
                        )
                    hasher.update(block)
                    dst_fp.write(block)
        except OSError as exc:
            raise ValueError(f"音声ファイルを読み込めません: {audio_path} ({exc})") from exc
        source_sha = hasher.hexdigest()

        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-probesize",
            str(PROBE_BYTES),
            "-protocol_whitelist",
            "file",
            "-i",
            str(snap),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "pipe:1",
        ]
        with tempfile.TemporaryFile() as stderr_file:
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=stderr_file,
                )
            except OSError as exc:
                raise ValueError(f"ffmpeg の起動に失敗しました: {exc}") from exc

            try:
                fd = proc.stdout.fileno()
                while True:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        raise TimeoutError("音声のデコードがタイムアウトしました")
                    ready, _, _ = select.select([fd], [], [], rem)
                    if not ready:
                        raise TimeoutError("音声のデコードがタイムアウトしました")
                    data = os.read(fd, 65536)
                    if not data:
                        break
                    total_bytes += len(data)
                    if total_bytes > max_bytes:
                        raise ValueError("音声長が上限(30分)を超えています")
                    chunks.append(data)
                proc.stdout.close()
                rc = proc.wait(timeout=max(1.0, deadline - time.monotonic()))
            except (TimeoutError, subprocess.TimeoutExpired) as exc:
                raise ValueError("音声のデコードがタイムアウトしました") from exc
            finally:
                if proc.stdout is not None and not proc.stdout.closed:
                    proc.stdout.close()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            stderr_file.seek(0)
            stderr_data = stderr_file.read(4096)

    if rc != 0:
        msg = stderr_data.decode(errors="replace")[:400]
        raise ValueError("音声のデコードに失敗しました: " + msg)

    raw = b"".join(chunks)
    usable = (len(raw) // 4) * 4
    require(usable >= 4, "$.input", "空の音声データです")
    audio = np.frombuffer(raw[:usable], dtype="<f4").astype(np.float64)
    require(bool(np.isfinite(audio).all()), "$.input", "音声に非有限値が含まれています")
    return audio, source_sha


def _db_norm(power_arr):
    rms = np.sqrt(np.maximum(power_arr, 0.0))
    ref = float(np.percentile(rms, 95)) if rms.size else 0.0
    if ref <= 1e-7:
        return np.zeros_like(rms, dtype=np.float64)
    db = 20.0 * np.log10(np.maximum(rms / ref, 1e-6))
    return np.clip((db + 42.0) / 42.0, 0.0, 1.0)


def extract_multiband_100hz(audio: np.ndarray):
    """16 kHz 波形から 100 Hz (10 ms) ステップの帯域別エネルギーとオンセット包絡を算出する。"""
    n_samples = len(audio)
    n_steps = max(1, (n_samples + HOP - 1) // HOP)
    padded = np.pad(audio.astype(np.float64), (N_FFT // 2, N_FFT // 2 + HOP))
    win = np.hanning(N_FFT)
    win_norm = float(np.sum(win * win))
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / RATE)

    low_mask = (freqs >= 30.0) & (freqs < 180.0)
    mid_mask = (freqs >= 180.0) & (freqs < 2200.0)
    high_mask = (freqs >= 2200.0) & (freqs <= 7800.0)
    tot_mask = (freqs >= 30.0) & (freqs <= 7800.0)
    flux_w = np.where(low_mask, 1.5, np.where(mid_mask, 1.0, 0.8))

    low_p = np.zeros(n_steps, dtype=np.float64)
    mid_p = np.zeros(n_steps, dtype=np.float64)
    high_p = np.zeros(n_steps, dtype=np.float64)
    tot_p = np.zeros(n_steps, dtype=np.float64)
    onset = np.zeros(n_steps, dtype=np.float64)

    prev_log_mag = None
    block_size = 512
    for start in range(0, n_steps, block_size):
        end = min(n_steps, start + block_size)
        count = end - start
        starts = np.arange(start, end) * HOP
        idx = starts[:, None] + np.arange(N_FFT)[None, :]
        frames_mat = padded[idx] * win[None, :]
        spec = np.fft.rfft(frames_mat, n=N_FFT, axis=1)
        mag = np.abs(spec)
        power = (mag * mag) / (win_norm * N_FFT)
        low_p[start:end] = np.sum(power[:, low_mask], axis=1)
        mid_p[start:end] = np.sum(power[:, mid_mask], axis=1)
        high_p[start:end] = np.sum(power[:, high_mask], axis=1)
        tot_p[start:end] = np.sum(power[:, tot_mask], axis=1)

        log_mag = np.log1p(20.0 * mag)
        if prev_log_mag is None:
            diff = np.zeros_like(log_mag)
            if count > 1:
                diff[1:] = np.maximum(log_mag[1:] - log_mag[:-1], 0.0)
        else:
            diff = np.empty_like(log_mag)
            diff[0] = np.maximum(log_mag[0] - prev_log_mag, 0.0)
            if count > 1:
                diff[1:] = np.maximum(log_mag[1:] - log_mag[:-1], 0.0)
        prev_log_mag = log_mag[-1]
        onset[start:end] = np.sum(diff[:, tot_mask] * flux_w[tot_mask][None, :], axis=1)

    onset_ref = float(np.percentile(onset, 98)) if onset.size else 0.0
    if onset_ref > 1e-7:
        onset_norm = np.clip(onset / onset_ref, 0.0, 1.0)
    else:
        onset_norm = np.zeros_like(onset)

    return {
        "low": _db_norm(low_p),
        "mid": _db_norm(mid_p),
        "high": _db_norm(high_p),
        "total": _db_norm(tot_p),
        "onset": onset_norm,
    }


def estimate_tempo_and_offset(
    onset_100hz: np.ndarray,
    *,
    low_100hz=None,
    bpm_override=None,
    offset_override=None,
    beats_per_bar: int = 4,
):
    """100 Hz オンセット・低域包絡から決定論的に BPM、第1拍オフセット(秒)、ダウンビート由来を推定する。"""
    step_hz = RATE / HOP  # 100.0
    if bpm_override is not None:
        bpm = _to_finite_float(bpm_override, "$.bpm")
        require(30.0 <= bpm <= 300.0, "$.bpm", "bpm は 30〜300 の範囲で指定してください")
        bpm_source = "override"
    else:
        bpm_source = "estimated"
        x = np.asarray(onset_100hz, dtype=np.float64)
        if len(x) < 120 or float(np.max(x)) <= 1e-6:
            bpm = 120.0
            bpm_source = "fallback"
        else:
            centered = x - float(np.mean(x))
            n_fft = 1 << int(math.ceil(math.log2(max(2 * len(centered), 256))))
            spec = np.fft.rfft(centered, n=n_fft)
            ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: len(centered)]
            # 65..210 BPM の範囲を 100 Hz ラグで探索（128 BPM 中心の緩やかな音楽事前重み）
            min_lag = max(1, int(round(step_hz * 60.0 / 210.0)))
            max_lag = min(len(ac) - 2, int(round(step_hz * 60.0 / 65.0)))
            if max_lag <= min_lag:
                bpm = 120.0
                bpm_source = "fallback"
            else:
                best_lag = None
                best_score = -math.inf
                for lag in range(min_lag, max_lag + 1):
                    cand_bpm = 60.0 * step_hz / lag
                    prior = math.exp(-0.5 * ((math.log2(cand_bpm / 128.0)) / 0.55) ** 2)
                    # 2拍(=2*lag)を補強して倍テンポ誤検出を抑制
                    h2 = ac[2 * lag] if 2 * lag < len(ac) else 0.0
                    score = (float(ac[lag]) + 0.35 * float(h2)) * prior
                    if score > best_score:
                        best_score = score
                        best_lag = lag
                if best_lag is None or best_score <= 0.0:
                    bpm = 120.0
                    bpm_source = "fallback"
                else:
                    # 3点放物線補間後、全曲オンセット包絡で (bpm, 位相) を ±1.0 BPM / 0.04 BPM 刻みで微調整
                    y_m = float(ac[best_lag - 1])
                    y_0 = float(ac[best_lag])
                    y_p = float(ac[best_lag + 1])
                    denom = y_m - 2.0 * y_0 + y_p
                    delta = 0.5 * (y_m - y_p) / denom if abs(denom) > 1e-12 else 0.0
                    delta = max(-0.5, min(0.5, delta))
                    coarse_bpm = max(65.0, min(210.0, float(60.0 * step_hz / (best_lag + delta))))
                    bpm = coarse_bpm
                    dur_s = len(x) / step_hz
                    if dur_s >= 4.0:
                        best_fine = -1.0
                        best_bpm = coarse_bpm
                        for step_i in range(-25, 26):
                            cand = max(65.0, min(210.0, coarse_bpm + step_i * 0.04))
                            per = 60.0 / cand
                            for g in range(24):
                                phi = (g / 24.0) * per
                                nb = max(1, int((dur_s - phi) / per) + 1)
                                idxs = np.rint((phi + np.arange(nb) * per) * step_hz).astype(np.int64)
                                idxs = idxs[(idxs >= 0) & (idxs < len(x))]
                                val = float(np.mean(x[idxs])) if idxs.size else 0.0
                                if val > best_fine:
                                    best_fine = val
                                    best_bpm = cand
                        bpm = round(best_bpm, 3)

    period_sec = 60.0 / bpm
    if offset_override is not None:
        first_beat = _to_finite_float(offset_override, "$.offsetSec")
        require(first_beat >= 0.0, "$.offsetSec", "offset-sec は 0 以上で指定してください")
        downbeat_source = "override"
    else:
        n_env = len(onset_100hz)
        if n_env < 10 or float(np.max(onset_100hz)) <= 1e-6:
            first_beat = 0.0
            downbeat_source = "fallback"
        else:
            grid_n = 60
            best_phi = 0.0
            best_val = -1.0
            dur_s = n_env / step_hz
            for g in range(grid_n):
                phi = (g / grid_n) * period_sec
                n_beats = max(1, int((dur_s - phi) / period_sec) + 1)
                idx = np.rint((phi + np.arange(n_beats) * period_sec) * step_hz).astype(np.int64)
                idx = idx[(idx >= 0) & (idx < n_env)]
                val = float(np.mean(onset_100hz[idx])) if idx.size else 0.0
                if val > best_val:
                    best_val = val
                    best_phi = phi
            first_beat = round(float(best_phi), 4)
            downbeat_source = "fallback"
            # 低域 + オンセット強度から小節頭位相 (0..beats_per_bar-1) を推定（10% 以上有意差があるときのみシフト）
            n_all_beats = int((dur_s - first_beat) / period_sec) + 1
            if n_all_beats >= 2 * beats_per_bar:
                low_arr = (
                    np.asarray(low_100hz, dtype=np.float64)
                    if low_100hz is not None and len(low_100hz) == n_env
                    else np.asarray(onset_100hz, dtype=np.float64)
                )
                bar_scores = []
                for d in range(beats_per_bar):
                    ks = np.arange(d, n_all_beats, beats_per_bar)
                    idxs = np.rint((first_beat + ks * period_sec) * step_hz).astype(np.int64)
                    idxs = idxs[(idxs >= 0) & (idxs < n_env)]
                    if idxs.size:
                        sc = 0.6 * float(np.mean(low_arr[idxs])) + 0.4 * float(np.mean(onset_100hz[idxs]))
                    else:
                        sc = 0.0
                    bar_scores.append(sc)
                best_d = int(np.argmax(bar_scores))
                if bar_scores[best_d] > 1e-6:
                    if best_d != 0 and bar_scores[best_d] >= bar_scores[0] * 1.10:
                        shifted = first_beat + best_d * period_sec
                        if shifted < dur_s:
                            first_beat = round(float(shifted), 4)
                            downbeat_source = "estimated"
                    elif bar_scores[0] >= max(bar_scores[1:]) * 1.05:
                        downbeat_source = "estimated"

    return float(bpm), bpm_source, float(first_beat), downbeat_source


def _quantize_beats(
    bpm: float,
    first_beat_sec: float,
    fps: float,
    frames: int,
    onset_frame: np.ndarray,
    *,
    offset_explicit: bool = False,
    beats_per_bar: int = 4,
):
    """BeatGrid と同一の有理数時刻・丸め規則で拍を整数フレームに量子化し、音楽的小節番号を保持する。"""
    fps_q = rational(fps)
    period_q = Fraction(60) / rational(bpm)
    dur_q = Fraction(frames) / fps_q
    first_q = rational(first_beat_sec)
    first_f = int(round(first_q * fps_q))
    if offset_explicit:
        require(
            0 <= first_f < frames,
            "$.offsetSec",
            f"指定した第1拍オフセット({first_beat_sec}s)が出力フレーム範囲 [0, {frames}) の外です",
        )
    elif first_f >= frames:
        # 推定オフセットが極短尺 --frames の外に出た場合は firstBeatSeconds ごと 0.0 へフォールバック
        first_beat_sec = 0.0
        first_q = Fraction(0)

    beats = []
    last_frame = -1
    k = 0
    while True:
        t_k = first_q + k * period_q
        if t_k >= dur_q:
            break
        f = int(round(t_k * fps_q))
        if f >= frames:
            break
        if f <= last_frame:
            # 同一フレームをフレーム境界単位の有理数計算で直接スキップ（浮動小数点丸め停滞なし）
            next_boundary_t = Fraction(2 * last_frame + 1, 2) / fps_q
            k_jump = max(k + 1, math.floor((next_boundary_t - first_q) / period_q))
            while int(round((first_q + k_jump * period_q) * fps_q)) <= last_frame:
                k_jump += 1
            k = k_jump
            continue

        # フレーム f に丸められる全拍区間 [k, k_next - 1] を特定し、ダウンビートが含まれれば優先代表にする
        next_boundary_t = Fraction(2 * f + 1, 2) / fps_q
        k_next = max(k + 1, math.floor((next_boundary_t - first_q) / period_q))
        while int(round((first_q + k_next * period_q) * fps_q)) == f:
            k_next += 1
        chosen_k = k
        if k_next > k + 1:
            rem = k % beats_per_bar
            first_down = k if rem == 0 else k + (beats_per_bar - rem)
            if first_down < k_next:
                chosen_k = first_down

        last_frame = f
        b_idx = len(beats)
        bar_idx = chosen_k // beats_per_bar
        bib = chosen_k % beats_per_bar
        beats.append(
            {
                "beatIndex": b_idx,
                "barIndex": int(bar_idx),
                "beatInBar": int(bib),
                "frame": int(f),
                "isDownbeat": (bib == 0),
                "strength": round(float(onset_frame[f]), 4),
            }
        )
        k = k_next

    if not beats:
        first_beat_sec = 0.0
        beats.append(
            {
                "beatIndex": 0,
                "barIndex": 0,
                "beatInBar": 0,
                "frame": 0,
                "isDownbeat": True,
                "strength": round(float(onset_frame[0]), 4),
            }
        )
    return beats, first_beat_sec


def _segment_sections(beats, bands_frame, frames: int):
    """小節単位の前後窓特徴差ノベルティからセクション区間 [0, frames) を分割・分類する。

    beats[].barIndex と sections[].startBar/endBar・drops[].barIndex の小節番号は厳密に一致する。
    """
    downbeats = [b for b in beats if b["isDownbeat"]]
    bar_starts = [int(b["frame"]) for b in downbeats] if downbeats else [0]
    bar_indices = [int(b["barIndex"]) for b in downbeats] if downbeats else [0]
    n_bars = len(bar_starts)
    last_bar_end = max(bar_indices[-1] + 1, (int(beats[-1]["barIndex"]) + 1) if beats else 1)
    # 小節 0 がフレーム 0 より後から始まる場合でも、小節番号をずらさず区間 0 のみ先頭 0 からカバー
    eval_starts = [0, *bar_starts[1:]]
    eval_ends = [*bar_starts[1:], frames]

    bar_feats = np.zeros((n_bars, 5), dtype=np.float64)
    for i, (a, b) in enumerate(zip(eval_starts, eval_ends, strict=True)):
        bar_feats[i, 0] = float(np.mean(bands_frame["low"][a:b]))
        bar_feats[i, 1] = float(np.mean(bands_frame["mid"][a:b]))
        bar_feats[i, 2] = float(np.mean(bands_frame["high"][a:b]))
        bar_feats[i, 3] = float(np.mean(bands_frame["total"][a:b]))
        bar_feats[i, 4] = float(np.mean(bands_frame["onset"][a:b]))

    min_sec_bars = 4
    if n_bars >= 2 * min_sec_bars:
        win_r = min(4, max(2, n_bars // 6))
        novelty = np.zeros(n_bars, dtype=np.float64)
        for i in range(win_r, n_bars - win_r + 1):
            before = np.mean(bar_feats[i - win_r : i], axis=0)
            after = np.mean(bar_feats[i : i + win_r], axis=0)
            novelty[i] = float(np.linalg.norm(after - before))
        candidates = []
        for i in range(min_sec_bars, n_bars - min_sec_bars + 1):
            if (
                novelty[i] >= novelty[i - 1]
                and novelty[i] >= novelty[min(n_bars - 1, i + 1)]
                and novelty[i] > 0.12
            ):
                candidates.append((novelty[i], i))
        candidates.sort(key=lambda pair: (-pair[0], pair[1]))
        max_sections = max(2, min(32, n_bars // min_sec_bars))
        selected = [0, n_bars]
        for _, idx in candidates:
            if len(selected) - 1 >= max_sections:
                break
            if all(abs(idx - existing) >= min_sec_bars for existing in selected):
                selected.append(idx)
        boundaries = sorted(selected)
    else:
        boundaries = [0, n_bars]

    raw_secs = []
    for sec_idx, (sb_pos, eb_pos) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        sf = 0 if sb_pos == 0 else bar_starts[sb_pos]
        ef = bar_starts[eb_pos] if eb_pos < n_bars else frames
        sb = bar_indices[sb_pos]
        eb = bar_indices[eb_pos] if eb_pos < n_bars else last_bar_end
        tot_slice = bands_frame["total"][sf:ef]
        raw_secs.append(
            {
                "index": sec_idx,
                "startFrame": int(sf),
                "endFrame": int(ef),
                "startBar": int(sb),
                "endBar": int(eb),
                "meanEnergy": round(float(np.mean(tot_slice)), 4),
                "peakEnergy": round(float(np.max(tot_slice)), 4),
                "lowMean": round(float(np.mean(bands_frame["low"][sf:ef])), 4),
                "midMean": round(float(np.mean(bands_frame["mid"][sf:ef])), 4),
                "highMean": round(float(np.mean(bands_frame["high"][sf:ef])), 4),
            }
        )

    # 相対エネルギーと位置から役割ラベルを決定論的に割当
    energies = np.array([s["meanEnergy"] for s in raw_secs], dtype=np.float64)
    p70 = float(np.percentile(energies, 70)) if len(energies) > 1 else float(energies[0])
    p35 = float(np.percentile(energies, 35)) if len(energies) > 1 else float(energies[0])
    n_sec = len(raw_secs)
    labels = ["verse"] * n_sec
    for i, s in enumerate(raw_secs):
        e = s["meanEnergy"]
        if n_sec >= 2 and e >= p70 and e >= 0.45:
            labels[i] = "chorus"
    if n_sec >= 3 and labels[0] != "chorus" and raw_secs[0]["meanEnergy"] <= p70:
        labels[0] = "intro"
    if n_sec >= 3 and labels[-1] != "chorus" and raw_secs[-1]["meanEnergy"] <= p35 + 0.08:
        labels[-1] = "outro"
    for i in range(n_sec - 1):
        if labels[i] == "verse" and labels[i + 1] == "chorus":
            if raw_secs[i]["meanEnergy"] < raw_secs[i + 1]["meanEnergy"]:
                labels[i] = "pre_chorus"
    for i in range(1, n_sec - 1):
        if labels[i] == "verse" and i >= n_sec // 2 and raw_secs[i]["meanEnergy"] <= p35 + 0.05:
            labels[i] = "bridge"

    for i, s in enumerate(raw_secs):
        s["index"] = i
        s["label"] = labels[i]
    return raw_secs, eval_starts, eval_ends, bar_starts, bar_indices


def _detect_drops(eval_starts, eval_ends, bar_starts, bar_indices, bands_frame):
    """直前2小節とのエネルギー急上昇からドロップ（サビ爆発点）を検出する。"""
    n_bars = len(bar_starts)
    if n_bars < 3:
        return []
    bar_tot = np.array(
        [float(np.mean(bands_frame["total"][a:b])) for a, b in zip(eval_starts, eval_ends, strict=True)],
        dtype=np.float64,
    )
    bar_low = np.array(
        [float(np.mean(bands_frame["low"][a:b])) for a, b in zip(eval_starts, eval_ends, strict=True)],
        dtype=np.float64,
    )
    bar_hit = 0.65 * bar_tot + 0.35 * bar_low

    raw_drops = []
    for i in range(2, n_bars):
        prev_hit = float(np.mean(bar_hit[i - 2 : i]))
        contrast = float(bar_hit[i] - prev_hit)
        if contrast >= 0.12 and bar_tot[i] >= 0.65:
            raw_drops.append((contrast, i, float(bar_tot[i])))

    raw_drops.sort(key=lambda row: (-row[0], row[1]))
    chosen = []
    for contrast, pos_i, intensity in raw_drops:
        bar_num = bar_indices[pos_i]
        if all(abs(bar_num - c["barIndex"]) >= 4 for c in chosen):
            chosen.append(
                {
                    "frame": int(bar_starts[pos_i]),
                    "barIndex": int(bar_num),
                    "intensity": round(min(1.0, max(0.0, intensity)), 4),
                    "contrast": round(min(1.0, max(0.0, contrast)), 4),
                }
            )
    chosen.sort(key=lambda c: c["frame"])
    return chosen


def _compress_track(values: np.ndarray, tol: float = 0.015):
    """誤差 tol 以内で線形補間キーフレーム列 [{'f': int, 'v': float}] へ圧縮する。"""
    n = len(values)
    if n == 0:
        return [{"f": 0, "v": 0.0}]
    if n == 1:
        return [{"f": 0, "v": round(float(np.clip(values[0], 0.0, 1.0)), 4)}]

    # 反復的 Ramer-Douglas-Peucker（再帰深さ制限を回避）
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a <= 1:
            continue
        t = np.linspace(0.0, 1.0, b - a + 1)
        interp = values[a] * (1.0 - t) + values[b] * t
        errs = np.abs(values[a : b + 1] - interp)
        rel_idx = int(np.argmax(errs))
        if float(errs[rel_idx]) > tol:
            mid = a + rel_idx
            keep[mid] = True
            stack.append((a, mid))
            stack.append((mid, b))

    indices = np.nonzero(keep)[0]
    return [
        {"f": int(i), "v": round(float(np.clip(values[i], 0.0, 1.0)), 4)}
        for i in indices
    ]


def evaluate_track(keys, frame: int) -> float:
    """圧縮キーフレーム列を整数フレームで純関数評価する（真の O(log K)）。"""
    if not keys:
        return 0.0
    if frame <= keys[0]["f"]:
        return float(keys[0]["v"])
    if frame >= keys[-1]["f"]:
        return float(keys[-1]["v"])
    pos = bisect_right(keys, frame, key=lambda k: k["f"]) - 1
    k0 = keys[pos]
    k1 = keys[pos + 1]
    span = k1["f"] - k0["f"]
    if span <= 0:
        return float(k0["v"])
    alpha = (frame - k0["f"]) / span
    return float(k0["v"] * (1.0 - alpha) + k1["v"] * alpha)


def evaluate_energy_at(song_ir, frame: int):
    """Song Structure IR から任意整数フレームの5帯域エネルギーを純関数評価する。"""
    tracks = song_ir["tracks"]
    return {name: evaluate_track(tracks[name], frame) for name in TRACK_NAMES}


def _extract_phrase_boundaries(
    lyrics_path: Path,
    fps: float,
    frames: int,
    bpm: float,
    offset_sec: float = 0.0,
    beats_per_bar: int = 4,
):
    """公式 lyrics.json (cues / BeatGrid時刻) からフレーズ開始・終了の整数フレーム境界を抽出する。"""
    from lyrics import interval as lyrics_interval
    from lyrics import validate as validate_lyrics
    from timeline import BeatGrid

    lyrics_path = Path(lyrics_path).resolve()
    require(lyrics_path.is_file(), "$.lyrics", f"歌詞ファイルが見つかりません: {lyrics_path}")
    raw = _read_json_bytes_bounded(lyrics_path, "$.lyrics")
    sha = hashlib.sha256(raw).hexdigest()
    doc = _loads_strict_json(raw)
    require(isinstance(doc, dict), "$.lyrics", "lyrics.json の形式が不正です")

    grid = BeatGrid(
        {"bpm": bpm, "offsetSeconds": offset_sec, "beatsPerBar": int(beats_per_bar)},
        fps,
    )
    bounds = set()
    if "cues" in doc:
        cues = validate_lyrics(doc, grid, captions=False)
        for i, cue in enumerate(cues):
            start_s, end_s = lyrics_interval(cue, grid, f"$.cues[{i}]")
            for t_sec in (start_s, end_s):
                f_val = int(round(t_sec * grid.fps))
                if 0 <= f_val < frames:
                    bounds.add(f_val)
    elif "items" in doc:
        items = validate_lyrics(doc, grid, captions=True)
        for i, item in enumerate(items):
            start_s, end_s = lyrics_interval(item, grid, f"$.items[{i}]")
            for t_sec in (start_s, end_s):
                f_val = int(round(t_sec * grid.fps))
                if 0 <= f_val < frames:
                    bounds.add(f_val)
    else:
        raise ValueError("lyrics.json には cues（または captions の items）配列が必要です")
    return sorted(bounds), sha


def build_song_structure_from_audio(
    audio: np.ndarray,
    *,
    source_name: str,
    source_sha256: str,
    fps: float = 30.0,
    frames=None,
    bpm_override=None,
    offset_override=None,
    beats_per_bar: int = 4,
    audio_offset_sec: float = 0.0,
    phrase_boundaries=(),
    lyrics_sha256=None,
):
    """デコード済み 16 kHz 波形配列から Song Structure IR を決定論的に生成する。"""
    fps = _to_finite_float(fps, "$.fps")
    require(MIN_FPS <= fps <= 240.0, "$.fps", f"fps は [{MIN_FPS}, 240] の範囲で指定してください")
    require(
        type(beats_per_bar) is int and 2 <= beats_per_bar <= 12,
        "$.beatsPerBar",
        "beats_per_bar は 2〜12 の整数で指定してください",
    )
    ao = _to_finite_float(audio_offset_sec, "$.audioOffsetSec")
    require(ao >= 0.0, "$.audioOffsetSec", "audio_offset_sec は 0 以上で指定してください")
    if ao > 0.0:
        start_sample = int(round(ao * RATE))
        if start_sample < len(audio):
            audio = audio[start_sample:]
        else:
            audio = np.zeros(max(1, HOP), dtype=audio.dtype)
    duration_sec = float(len(audio)) / RATE
    require(duration_sec > 0.0, "$.audio", "音声長は正である必要があります")

    if frames is None:
        frames = max(1, round(duration_sec * fps))
    require(
        type(frames) is int and 1 <= frames <= MAX_FRAMES,
        "$.frames",
        f"frames は 1〜{MAX_FRAMES} の整数が必要です",
    )

    bands_100hz = extract_multiband_100hz(audio)
    bpm, bpm_source, first_beat, downbeat_source = estimate_tempo_and_offset(
        bands_100hz["onset"],
        low_100hz=bands_100hz["low"],
        bpm_override=bpm_override,
        offset_override=offset_override,
    )

    # 100 Hz 包絡(時刻 i * HOP / RATE)をフレーム時刻 f / fps へリサンプリング（音声長超過区間は 0.0）
    n_100 = len(bands_100hz["total"])
    t_100 = np.arange(n_100, dtype=np.float64) * (HOP / RATE)
    t_frames = np.arange(frames, dtype=np.float64) / fps
    bands_frame = {
        name: np.interp(t_frames, t_100, bands_100hz[name], left=0.0, right=0.0)
        for name in TRACK_NAMES
    }

    beats, resolved_first_beat = _quantize_beats(
        bpm,
        first_beat,
        fps,
        frames,
        bands_frame["onset"],
        offset_explicit=(offset_override is not None),
        beats_per_bar=beats_per_bar,
    )
    if resolved_first_beat != first_beat:
        downbeat_source = "fallback"
    sections, eval_starts, eval_ends, bar_starts, bar_indices = _segment_sections(
        beats, bands_frame, frames
    )
    drops = _detect_drops(eval_starts, eval_ends, bar_starts, bar_indices, bands_frame)

    clean_pb = []
    for i, pf in enumerate(phrase_boundaries):
        pfi = _require_strict_int(pf, f"$.phraseBoundaries[{i}]")
        if 0 <= pfi < frames:
            clean_pb.append(pfi)

    tot = bands_frame["total"]
    doc = {
        "schemaVersion": 1,
        "kind": "song_structure_ir",
        "sourceName": source_name,
        "sourceSha256": source_sha256,
        "lyricsSha256": lyrics_sha256,
        "fps": fps,
        "frames": int(frames),
        "durationSeconds": float(frames / fps),
        "bpm": float(bpm),
        "bpmSource": bpm_source,
        "downbeatSource": downbeat_source,
        "timeSignature": [beats_per_bar, 4],
        "firstBeatSeconds": float(resolved_first_beat),
        "beats": beats,
        "sections": sections,
        "drops": drops,
        "phraseBoundaries": sorted(set(clean_pb)),
        "energySummary": {
            "mean": round(float(np.mean(tot)), 4),
            "p25": round(float(np.percentile(tot, 25)), 4),
            "p75": round(float(np.percentile(tot, 75)), 4),
            "max": round(float(np.max(tot)), 4),
        },
        "tracks": {
            name: _compress_track(bands_frame[name])
            for name in TRACK_NAMES
        },
    }
    return validate_song_structure(doc)


def analyze_song_file(
    audio_path,
    *,
    fps: float = 30.0,
    frames=None,
    bpm_override=None,
    offset_override=None,
    beats_per_bar: int = 4,
    audio_offset_sec: float = 0.0,
    lyrics_path=None,
):
    """音声ファイルを安全にデコードして Song Structure IR を生成する（パラメータと歌詞構文はデコード前に検証）。"""
    fps_val = _to_finite_float(fps, "$.fps")
    require(MIN_FPS <= fps_val <= 240.0, "$.fps", f"fps は [{MIN_FPS}, 240] の範囲で指定してください")
    if frames is not None:
        require(
            type(frames) is int and 1 <= frames <= MAX_FRAMES,
            "$.frames",
            f"frames は 1〜{MAX_FRAMES} の整数が必要です",
        )
    if bpm_override is not None:
        b_val = _to_finite_float(bpm_override, "$.bpm")
        require(30.0 <= b_val <= 300.0, "$.bpm", "bpm は 30〜300 の範囲で指定してください")
    if offset_override is not None:
        o_val = _to_finite_float(offset_override, "$.offsetSec")
        require(o_val >= 0.0, "$.offsetSec", "offset-sec は 0 以上で指定してください")
    if lyrics_path is not None:
        lp = Path(lyrics_path).resolve()
        require(lp.is_file(), "$.lyrics", f"歌詞ファイルが見つかりません: {lyrics_path}")
        # デコード前にサイズ・JSON 構文・キー種別を事前チェック
        pre_doc = _loads_strict_json(_read_json_bytes_bounded(lp, "$.lyrics"))
        require(
            isinstance(pre_doc, dict) and ("cues" in pre_doc or "items" in pre_doc),
            "$.lyrics",
            "lyrics.json には cues（または captions の items）配列が必要です",
        )

    p = Path(audio_path).resolve()
    audio, sha = decode_audio_safe(p)

    doc = build_song_structure_from_audio(
        audio,
        source_name=p.name,
        source_sha256=sha,
        fps=fps_val,
        frames=frames,
        bpm_override=bpm_override,
        offset_override=offset_override,
        beats_per_bar=beats_per_bar,
        audio_offset_sec=audio_offset_sec,
    )
    if lyrics_path is not None:
        phrase_bounds, lyrics_sha = _extract_phrase_boundaries(
            Path(lyrics_path),
            fps_val,
            doc["frames"],
            doc["bpm"],
            doc["firstBeatSeconds"],
            beats_per_bar=beats_per_bar,
        )
        doc["phraseBoundaries"] = phrase_bounds
        doc["lyricsSha256"] = lyrics_sha
        validate_song_structure(doc)
    return doc


def load_song_structure(path: Path):
    """Song Structure IR JSON ファイルを厳格読み込み・検証して返す。"""
    p = Path(path).resolve()
    require(p.is_file(), "$.input", f"Song Structure IR が見つかりません: {p}")
    raw = _read_json_bytes_bounded(p, "$.input")
    return validate_song_structure(_loads_strict_json(raw))


def configure_parser(parser, parents=()):
    subs = parser.add_subparsers(dest="song_command", required=True)
    p_an = subs.add_parser(
        "analyze",
        parents=list(parents),
        help="楽曲音声から拍グリッド・セクション・帯域エネルギー(Song Structure IR)を解析",
    )
    p_an.add_argument("audio", type=Path, help="入力音声ファイル (wav/mp3/flac/m4a等)")
    p_an.add_argument("--fps", type=float, default=30.0, help="量子化フレームレート (既定 30.0)")
    p_an.add_argument("--frames", type=int, help="総フレーム数（省略時は音声長から自動計算）")
    p_an.add_argument("--bpm", type=float, help="既知の BPM で固定（省略時は自動推定）")
    p_an.add_argument("--offset-sec", type=float, help="第1拍オフセット秒を固定")
    p_an.add_argument("--lyrics", type=Path, help="任意の lyrics.json（フレーズ境界を統合）")
    p_an.add_argument("--out", type=Path, required=True, help="新規出力 JSON パス")

    p_val = subs.add_parser(
        "validate",
        parents=list(parents),
        help="Song Structure IR JSON のスキーマ・単調性・区間連続性を検証",
    )
    p_val.add_argument("input", type=Path, help="検証対象の song_ir.json")
    return parser


def run(args):
    if args.song_command == "analyze":
        out = args.out.resolve()
        require(not out.exists(), "$.out", f"既存ファイル保護のため新しい出力先を指定してください: {out}")
        doc = analyze_song_file(
            args.audio,
            fps=args.fps,
            frames=args.frames,
            bpm_override=args.bpm,
            offset_override=args.offset_sec,
            lyrics_path=args.lyrics,
        )
        _write_new_json_atomic(out, doc)
        result = {
            "ok": True,
            "out": str(out),
            "bpm": doc["bpm"],
            "bpmSource": doc["bpmSource"],
            "frames": doc["frames"],
            "beats": len(doc["beats"]),
            "sections": len(doc["sections"]),
            "drops": len(doc["drops"]),
        }
    elif args.song_command == "validate":
        doc = load_song_structure(args.input)
        result = {
            "ok": True,
            "input": str(args.input),
            "bpm": doc["bpm"],
            "frames": doc["frames"],
            "beats": len(doc["beats"]),
            "sections": len(doc["sections"]),
            "drops": len(doc["drops"]),
        }
    else:
        raise ValueError(f"未対応の song サブコマンドです: {args.song_command}")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


def main(argv=None):
    parser = configure_parser(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        print(
            json.dumps(
                {"ok": False, "path": getattr(exc, "path", "$"), "error": str(exc)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
