"""ボーカル音響特徴・歌詞注釈・カット切替から決定論的な歌唱演技レイヤー(Performance IR)を生成・適用・監査する。"""

import copy
import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator

from blink import rebase_scene
from expression import BLINK, LOOK, MOUTH
from lip_audio import HOP, RATE, analysis_windows, decode, energy_levels
from scene_io import read_json, require
from scene_output import staged_outputs

# MC IR（ライブMC）と共通の8感情語彙およびVRM 1.0標準Expression重み表
EMOTIONS = (
    "happy",
    "excited",
    "gentle",
    "surprised",
    "shy",
    "grateful",
    "cool",
    "neutral",
)

EMOTION_WEIGHTS = {
    "happy": {"happy": 0.62},
    "excited": {"happy": 0.78, "surprised": 0.24},
    "gentle": {"relaxed": 0.58, "happy": 0.26},
    "surprised": {"surprised": 0.68},
    "shy": {"relaxed": 0.42, "happy": 0.30},
    "grateful": {"happy": 0.50, "relaxed": 0.42},
    "cool": {"relaxed": 0.20, "angry": 0.16},
    "neutral": {},
}

EMOTION_PRESETS = ("happy", "angry", "sad", "relaxed", "surprised")


@lru_cache(maxsize=1)
def _validator():
    schema_path = Path(__file__).with_name("performance.schema.json")
    return Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8")))


def validate_performance(doc):
    """Performance IR JSON をスキーマおよび配列長整合性で検証する。"""
    errors = sorted(_validator().iter_errors(doc), key=lambda e: list(e.path))
    if errors:
        e = errors[0]
        path = ".".join(map(str, e.path)) or "$"
        raise ValueError(f"Performance IR スキーマ違反 ({path}): {e.message}")
    frames = int(doc["frames"])
    for name, arr in doc["features"].items():
        if len(arr) != frames:
            raise ValueError(
                f"features.{name} の長さ({len(arr)})が frames({frames})と一致しません"
            )
    mt = doc["motionTrack"]
    for name in (
        "chestPitchRad",
        "shoulderLiftRad",
        "headPitchRad",
        "headYawRad",
        "spineSwayRad",
        "cameraGazeWeight",
    ):
        if len(mt[name]) != frames:
            raise ValueError(
                f"motionTrack.{name} の長さ({len(mt[name])})が frames({frames})と一致しません"
            )
    return doc


def _gaussian_smooth(arr, sigma):
    """境界反射付きの決定論1Dガウス平滑化。"""
    x = np.asarray(arr, dtype=np.float64)
    if sigma <= 1e-6 or len(x) <= 2:
        return x.copy()
    radius = max(1, int(math.ceil(sigma * 3.0)))
    radius = min(radius, len(x) - 1)
    grid = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(x, (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _median_filter_1d(arr, width=5):
    x = np.asarray(arr, dtype=np.float64)
    if width <= 1 or len(x) < width:
        return x.copy()
    r = width // 2
    padded = np.pad(x, (r, r), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(padded, width)
    return np.median(win, axis=1)


def _estimate_f0_nsdf(windows, level, rate=RATE, fmin=95.0, fmax=920.0):
    """40ms窓列からFFTベースの正規化自己相関(NSDF)でF0(Hz)と有声信頼度を求める。"""
    n_win, size = windows.shape
    min_lag = max(2, int(rate / fmax))
    max_lag = min(size // 2, int(rate / fmin))
    f0 = np.zeros(n_win, dtype=np.float64)
    conf = np.zeros(n_win, dtype=np.float64)
    if n_win == 0 or max_lag <= min_lag:
        return f0, conf

    fft_n = 1
    while fft_n < size * 2:
        fft_n <<= 1

    # ブロック処理で高速・省メモリに正規化自己相関を算出
    for start in range(0, n_win, 512):
        blk = windows[start : start + 512]
        lvl = level[start : start + 512]
        active = np.flatnonzero(lvl >= 0.10)
        if not len(active):
            continue
        sub = blk[active]
        sub = sub - sub.mean(axis=1, keepdims=True)
        # 自己相関 r(tau)
        spec = np.fft.rfft(sub, fft_n, axis=1)
        acf = np.fft.irfft(spec * np.conj(spec), fft_n, axis=1)[:, : max_lag + 1]
        # 区間エネルギー和 m(tau) = sum_{j=0}^{N-1-tau} (x[j]^2 + x[j+tau]^2)
        sq = sub * sub
        csum = np.concatenate([np.zeros((len(sub), 1)), np.cumsum(sq, axis=1)], axis=1)
        total = csum[:, -1:]
        lags = np.arange(min_lag, max_lag + 1)
        m_tau = (total - csum[:, lags]) + csum[:, size - lags]
        nsdf = np.where(m_tau > 1e-12, 2.0 * acf[:, lags] / np.maximum(m_tau, 1e-12), 0.0)

        for idx_local, row in enumerate(nsdf):
            global_idx = start + int(active[idx_local])
            # 最初の十分な正のピーク（MPM 0.85 規則でオクターブ誤検出を抑制）
            peak_max = float(row.max())
            if peak_max < 0.38:
                continue
            thresh = max(0.38, peak_max * 0.84)
            # ローカルピーク探索
            if len(row) >= 3:
                is_peak = (row[1:-1] >= row[:-2]) & (row[1:-1] >= row[2:]) & (row[1:-1] >= thresh)
                peaks = np.flatnonzero(is_peak) + 1
            else:
                peaks = np.array([], dtype=int)
            if len(peaks):
                best = int(peaks[0])
            else:
                best = int(np.argmax(row))
            # 放物線補間でサブサンプル精度のラグを推定
            lag = float(lags[best])
            if 0 < best < len(row) - 1:
                y0, y1, y2 = float(row[best - 1]), float(row[best]), float(row[best + 1])
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-12:
                    shift = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
                    lag += float(shift)
            if lag > 0:
                f0[global_idx] = rate / lag
                conf[global_idx] = float(np.clip(row[best], 0.0, 1.0))
    return f0, conf


def _extract_vibrato(log_f0, voiced_mask, hop_sec=HOP / RATE):
    """有声区間のF0対数偏差から4.5〜7.5Hzのビブラート強度[0,1]を推定する。"""
    n = len(log_f0)
    vib = np.zeros(n, dtype=np.float64)
    if n < 32:
        return vib
    # 局所平均（約0.35秒窓）を差し引いた高周波F0揺らぎ
    valid = voiced_mask & (log_f0 > 0)
    if valid.sum() < 16:
        return vib
    idx = np.arange(n)
    filled = np.interp(idx, idx[valid], log_f0[valid])
    trend = _gaussian_smooth(filled, sigma=max(2.0, 0.14 / hop_sec))
    detrended = (filled - trend) * valid.astype(np.float64)
    # 0.48秒窓の短時間DFTで 4.5〜7.5Hz 帯域の振幅（半音換算）を評価
    win_len = max(24, int(round(0.48 / hop_sec)))
    if win_len > n:
        return vib
    freqs = np.fft.rfftfreq(win_len, d=hop_sec)
    band = (freqs >= 4.5) & (freqs <= 7.5)
    if not np.any(band):
        return vib
    hann = np.hanning(win_len)
    hann_sum = max(float(hann.sum()), 1e-8)
    half = win_len // 2
    step = 2
    for center in range(half, n - half, step):
        seg_valid = valid[center - half : center - half + win_len]
        if seg_valid.mean() < 0.70:
            continue
        seg = detrended[center - half : center - half + win_len] * hann
        amp_semitones = (2.0 * np.abs(np.fft.rfft(seg)) / hann_sum) * 12.0
        peak_st = float(amp_semitones[band].max())
        # 0.18半音〜0.85半音程度の揺らぎを [0, 1] へ写像
        strength = float(np.clip((peak_st - 0.16) / 0.55, 0.0, 1.0))
        vib[max(0, center - step // 2) : min(n, center + step - step // 2)] = strength
    return _gaussian_smooth(vib, sigma=max(1.0, 0.08 / hop_sec))


def extract_vocal_features(audio, fps, frames):
    """16kHzモノラル音声からフレーム同期の歌唱特徴量を決定論抽出する。"""
    fps = float(fps)
    frames = int(frames)
    windows = analysis_windows(audio)
    hop_sec = HOP / RATE
    n_win = len(windows)
    level = energy_levels(windows)
    f0_raw, conf = _estimate_f0_nsdf(windows, level)

    # 有声判定＆オクターブ飛び抑制メディアンフィルタ
    voiced_raw = (level >= 0.16) & (conf >= 0.44) & (f0_raw >= 95.0)
    log_f0 = np.where(voiced_raw, np.log2(np.maximum(f0_raw, 1.0)), 0.0)
    if voiced_raw.sum() >= 5:
        v_idx = np.flatnonzero(voiced_raw)
        log_f0_med = _median_filter_1d(log_f0[v_idx], width=5)
        log_f0[v_idx] = log_f0_med
        q15, q85 = np.percentile(log_f0_med, [15, 85])
        center_pitch = 0.5 * float(q15 + q85)
        spread = max(0.5 * float(q85 - q15), 0.25)  # 最低でも約3半音の半幅を基準にする
        pitch_norm_10ms = np.where(
            voiced_raw, np.clip((log_f0 - center_pitch) / spread, -1.0, 1.0), 0.0
        )
    else:
        pitch_norm_10ms = np.zeros(n_win, dtype=np.float64)

    vibrato_10ms = _extract_vibrato(log_f0, voiced_raw, hop_sec=hop_sec)

    # ボーカル単体 stem は固定閾値 0.18、2mix マスター音源（背景音が常時大きい場合）は適応閾値へ自動切替
    p15, p90 = (
        (float(np.percentile(level, 15)), float(np.percentile(level, 90)))
        if n_win
        else (0.0, 1.0)
    )
    if p15 > 0.45:
        phrase_thresh = p15 + 0.35 * max(p90 - p15, 0.05)
        active_10ms = level >= phrase_thresh
    else:
        active_10ms = (level >= 0.18) | voiced_raw
    min_gap = int(round(0.22 / hop_sec))
    min_phrase = int(round(0.14 / hop_sec))
    merged = active_10ms.copy()
    # 短いギャップを埋める
    i = 0
    while i < n_win:
        if not merged[i]:
            j = i
            while j < n_win and not merged[j]:
                j += 1
            if i > 0 and j < n_win and (j - i) < min_gap:
                merged[i:j] = True
            i = j
        else:
            i += 1
    # フレーズ一覧抽出
    phrases = []
    i = 0
    while i < n_win:
        if merged[i]:
            j = i
            while j < n_win and merged[j]:
                j += 1
            if (j - i) >= min_phrase:
                phrases.append((i, j))
            i = j
        else:
            i += 1

    # フレーズ直前ブレス（吸気ベルカーブ：発声開始 0.42s前〜0.06s前、中心 0.22s前）
    breath_10ms = np.zeros(n_win, dtype=np.float64)
    sustain_10ms = np.zeros(n_win, dtype=np.float64)
    for idx_p, (p_start, p_end) in enumerate(phrases):
        prev_end = phrases[idx_p - 1][1] if idx_p > 0 else 0
        gap_sec = (p_start - prev_end) * hop_sec
        if idx_p == 0 or gap_sec >= 0.20:
            dur_b = min(0.38, max(0.18, gap_sec * 0.85 if idx_p > 0 else 0.32))
            b_end = max(prev_end, p_start - int(round(0.04 / hop_sec)))
            b_start = max(prev_end, b_end - int(round(dur_b / hop_sec)))
            if b_end > b_start + 2:
                u = np.linspace(0.0, 1.0, b_end - b_start)
                bell = np.sin(math.pi * u) ** 1.5
                # 次のフレーズが強いほど深く吸う
                phrase_peak = float(level[p_start : min(p_end, p_start + 40)].max())
                amp_b = float(np.clip(0.45 + 0.55 * phrase_peak, 0.35, 1.0))
                breath_10ms[b_start:b_end] = np.maximum(
                    breath_10ms[b_start:b_end], bell * amp_b
                )
        # ロングトーン継続度（0.35秒以上の持続発声で 0→1 へ立ち上がる）
        run = 0
        for t in range(p_start, p_end):
            if level[t] >= 0.22:
                run += 1
            else:
                run = max(0, run - 2)
            held_sec = run * hop_sec
            if held_sec > 0.30:
                sustain_10ms[t] = float(np.clip((held_sec - 0.30) / 0.65, 0.0, 1.0))

    # オンセット・アクセント（RMSの正の立ち上がり）
    lvl_smooth = _gaussian_smooth(level, sigma=2.0)
    d_lvl = np.maximum(0.0, np.diff(lvl_smooth, prepend=lvl_smooth[0]))
    d_ref = max(float(np.percentile(d_lvl, 98)), 0.04) if len(d_lvl) else 0.04
    accent_10ms = np.clip((d_lvl / d_ref) * lvl_smooth, 0.0, 1.0)

    # 映像フレーム時刻へ決定論リサンプリング＋滑らかな整え
    frame_times = np.arange(frames, dtype=np.float64) / fps
    win_pos = frame_times / hop_sec
    valid_mask = win_pos < max(n_win, 1)

    def _sample(arr, sigma_sec=0.04, clamp_min=0.0, clamp_max=1.0):
        if n_win == 0:
            return np.zeros(frames, dtype=np.float64)
        smoothed = _gaussian_smooth(arr, sigma=max(0.5, sigma_sec / hop_sec))
        out = np.interp(win_pos, np.arange(n_win, dtype=np.float64), smoothed, left=0.0, right=0.0)
        out = np.where(valid_mask, out, 0.0)
        return np.clip(out, clamp_min, clamp_max)

    return {
        "rms": _sample(level, 0.045, 0.0, 1.0),
        "voiced": _sample(voiced_raw.astype(np.float64), 0.04, 0.0, 1.0),
        "pitchNorm": _sample(pitch_norm_10ms, 0.06, -1.0, 1.0),
        "vibrato": _sample(vibrato_10ms, 0.06, 0.0, 1.0),
        "breath": _sample(breath_10ms, 0.03, 0.0, 1.0),
        "sustain": _sample(sustain_10ms, 0.06, 0.0, 1.0),
        "accent": _sample(accent_10ms, 0.035, 0.0, 1.0),
        "phrases_count": len(phrases),
    }


def annotations_from_lyrics(lyrics_doc, duration):
    """lyrics.json からフレーズ単位の初期感情・強調注釈を決定論生成する。"""
    items = lyrics_doc.get("lines") or lyrics_doc.get("cues") or []
    annotations = []
    excited_words = ("!", "！", "GO", "JUMP", "YES", "最高", "輝", "未来", "星", "光", "FLY", "BOOM", "PANIC")
    gentle_words = ("そっと", "静か", "夜", "夢", "君", "きみ", "ありがと", "ずっと", "優し")
    cool_words = ("DATA", "LEAK", "ERROR", "SYSTEM", "BREAK", "CODE", "NOISE", "CYBER", "HACK")
    for row in items:
        start = float(row.get("start", row.get("startSeconds", 0.0)))
        end = float(row.get("end", row.get("endSeconds", start + 1.0)))
        if end <= start or start >= duration:
            continue
        end = min(end, duration)
        text = str(row.get("text", "")).strip()
        upper = text.upper()
        if any(w in text or w in upper for w in excited_words):
            emotion, intensity = "excited", 0.80
        elif any(w in upper for w in cool_words):
            emotion, intensity = "cool", 0.65
        elif any(w in text for w in gentle_words):
            emotion, intensity = "gentle", 0.65
        elif "?" in text or "？" in text:
            emotion, intensity = "surprised", 0.55
        else:
            emotion, intensity = "happy", 0.60
        annotations.append(
            {
                "start": round(start, 4),
                "end": round(end, 4),
                "emotion": emotion,
                "intensity": intensity,
                "note": text[:40],
            }
        )
    return annotations


def cut_frames_from_scene(scene_doc, fps, frames):
    """シーンJSONの shots からカット切替フレーム番号を抽出する。"""
    shots = scene_doc.get("shots", [])
    cuts = []
    for shot in shots[1:]:
        f = shot.get("start")
        if f is None:
            f = shot.get("startFrame")
        if isinstance(f, (int, float)):
            idx = int(round(f))
            if 0 < idx < frames:
                cuts.append(idx)
    return sorted(set(cuts))


def build_cut_gaze_envelope(cut_frames, fps, frames):
    """カット切替の先読み(0.15s前)〜着地(0.55s後)のカメラ目線強度エンベロープを生成する。"""
    env = np.zeros(frames, dtype=np.float64)
    lead = max(1, int(round(0.15 * fps)))
    hold = max(2, int(round(0.55 * fps)))
    for c in cut_frames:
        a = max(0, c - lead)
        b = min(frames, c + hold)
        if b <= a:
            continue
        for f in range(a, b):
            if f < c:
                u = (f - a) / max(1, c - a)
                w = u * u * (3.0 - 2.0 * u)
            else:
                u = (f - c) / max(1, b - c)
                w = 1.0 - (u * u * (3.0 - 2.0 * u))
            env[f] = max(env[f], float(w))
    return env


def _compress_keys(values, tol=0.004):
    """連続線形補間で誤差 tol 以内の冗長キーを省いた VRM Expression トラックへ圧縮する。"""
    arr = np.round(np.clip(values, 0.0, 1.0), 4)
    n = len(arr)
    if n == 0:
        return {"interpolation": "LINEAR", "keys": [{"frame": 0, "value": 0.0}]}
    if n == 1:
        return {"interpolation": "LINEAR", "keys": [{"frame": 0, "value": float(arr[0])}]}
    # 貪欲 Douglas-Peucker 風の線形近似でキー数を大幅に削減しつつ滑らかさを維持
    keep = {0, n - 1}
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a <= 1:
            continue
        seg = np.linspace(arr[a], arr[b], b - a + 1)
        err = np.abs(arr[a : b + 1] - seg)
        k = int(np.argmax(err))
        if float(err[k]) > tol:
            mid = a + k
            keep.add(mid)
            stack.append((a, mid))
            stack.append((mid, b))
    keys = [{"frame": int(f), "value": float(arr[f])} for f in sorted(keep)]
    return {"interpolation": "LINEAR", "keys": keys}


def build_performance(
    *,
    audio_path,
    fps=30.0,
    frames=None,
    annotations=None,
    lyrics_path=None,
    scene_path=None,
    default_emotion="happy",
):
    """ボーカル音声・任意注釈・任意シーンカットから Performance IR を構築する。"""
    audio_path = Path(audio_path)
    audio_bytes = audio_path.read_bytes()
    audio_sha = hashlib.sha256(audio_bytes).hexdigest()
    audio = decode(audio_path)
    duration = len(audio) / RATE
    fps = float(fps)
    scene_doc = None
    if scene_path is not None:
        scene_path = Path(scene_path)
        scene_doc = read_json(scene_path)
        if frames is None:
            frames = int(scene_doc.get("frames", 0)) or None
        if "fps" in scene_doc and fps <= 0:
            fps = float(scene_doc["fps"])
    if frames is None:
        frames = max(1, int(math.ceil(duration * fps)))
    frames = int(frames)

    feats = extract_vocal_features(audio, fps, frames)
    phrases_count = feats.pop("phrases_count")

    ann_list = []
    ann_sha = None
    if annotations is not None:
        ann_list = copy.deepcopy(annotations)
        ann_sha = hashlib.sha256(
            json.dumps(ann_list, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
    elif lyrics_path is not None:
        lyrics_doc = read_json(Path(lyrics_path))
        ann_list = annotations_from_lyrics(lyrics_doc, duration)
        ann_sha = hashlib.sha256(
            json.dumps(ann_list, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    cut_frames = cut_frames_from_scene(scene_doc, fps, frames) if scene_doc else []
    cut_gaze = build_cut_gaze_envelope(cut_frames, fps, frames)

    # 感情フレーム系列の合成（注釈がなければデフォルト感情＋音響ダイナミクス）
    emo_series = {name: np.zeros(frames, dtype=np.float64) for name in EMOTION_PRESETS}
    frame_times = np.arange(frames, dtype=np.float64) / fps
    emphasis_env = np.zeros(frames, dtype=np.float64)

    if ann_list:
        for ann in ann_list:
            emo = ann["emotion"]
            if emo not in EMOTIONS:
                raise ValueError(f"未知の感情タグです: {emo}")
            start = float(ann["start"])
            end = float(ann["end"])
            inten = float(ann.get("intensity", 0.75))
            mask = (frame_times >= start) & (frame_times < end)
            if np.any(mask):
                weights = EMOTION_WEIGHTS[emo]
                for preset, w in weights.items():
                    if preset in emo_series:
                        emo_series[preset][mask] = np.maximum(
                            emo_series[preset][mask], w * inten
                        )
            for t_emp in ann.get("emphasis", []):
                dist = np.abs(frame_times - float(t_emp))
                emphasis_env = np.maximum(emphasis_env, np.exp(-0.5 * (dist / 0.16) ** 2))
        # 注釈がない区間にも控えめな歌唱ベース感情を敷く
        covered = np.zeros(frames, dtype=bool)
        for ann in ann_list:
            covered |= (frame_times >= float(ann["start"])) & (frame_times < float(ann["end"]))
        base_w = EMOTION_WEIGHTS.get(default_emotion, {"happy": 0.45})
        for preset, w in base_w.items():
            if preset in emo_series:
                emo_series[preset][~covered] = np.maximum(
                    emo_series[preset][~covered], w * 0.45
                )
    else:
        base_w = EMOTION_WEIGHTS.get(default_emotion, {"happy": 0.55})
        for preset, w in base_w.items():
            if preset in emo_series:
                emo_series[preset][:] = w * 0.65

    rms = feats["rms"]
    voiced = feats["voiced"]
    pitch = feats["pitchNorm"]
    vibrato = feats["vibrato"]
    breath = feats["breath"]
    sustain = feats["sustain"]
    accent = np.clip(feats["accent"] + 0.65 * emphasis_env, 0.0, 1.0)

    # 音響特徴による生き生きとした表情変調（単調な固定表情＝デッドフェイスを排除）
    high_pitch = np.clip(pitch, 0.0, 1.0) * voiced
    low_pitch = np.clip(-pitch, 0.0, 1.0) * voiced
    sing_drive = np.clip(0.30 + 0.55 * rms + 0.25 * sustain + 0.20 * vibrato, 0.0, 1.0)

    # 笑顔・盛り上がりは発声強度・ロングトーン・カット目線で膨らみ、吸気時は一瞬すっと緩む
    emo_series["happy"] = np.clip(
        emo_series["happy"] * (0.45 + 0.65 * sing_drive)
        + 0.16 * accent
        + 0.12 * cut_gaze
        - 0.18 * breath,
        0.0,
        0.92,
    )
    # 高音ピーク・強調アクセントでは眉・目の力（surprised）を微加算
    emo_series["surprised"] = np.clip(
        emo_series["surprised"] * (0.50 + 0.50 * rms)
        + 0.24 * high_pitch * rms
        + 0.18 * accent * high_pitch,
        0.0,
        0.78,
    )
    # 吸気・低音・優しいロングトーンでは relaxed を微加算して呼吸感を出す
    emo_series["relaxed"] = np.clip(
        emo_series["relaxed"] * (0.55 + 0.45 * (1.0 - accent))
        + 0.22 * breath
        + 0.14 * low_pitch * sustain
        + 0.10 * vibrato * (1.0 - high_pitch),
        0.0,
        0.75,
    )
    emo_series["angry"] = np.clip(emo_series["angry"] * (0.5 + 0.5 * rms), 0.0, 0.65)
    emo_series["sad"] = np.clip(emo_series["sad"] * (0.5 + 0.5 * sustain), 0.0, 0.65)

    sigma_f = max(1.0, 0.07 * fps)
    expression_tracks = {}
    for preset in EMOTION_PRESETS:
        smoothed = _gaussian_smooth(emo_series[preset], sigma=sigma_f)
        if float(smoothed.max()) >= 0.01:
            expression_tracks[preset] = _compress_keys(smoothed, tol=0.006)

    # 歌唱モーション演技トラック（ラジアン単位・既存の振付へ安全に加算できる自然な振幅）
    # 1. 胸郭ピッチ：ブレス吸気で胸をわずかに張り（-X）、高音・ロングトーンで開く（-X）、アクセントで微前傾（+X）
    chest_pitch = (
        -0.060 * breath
        - 0.055 * high_pitch * (0.4 + 0.6 * sustain)
        + 0.035 * accent * (1.0 - high_pitch)
    )
    # 2. 肩リフト：フレーズ直前の吸気と高音の力みでわずかに肩が上がる
    shoulder_lift = 0.055 * breath + 0.032 * high_pitch * rms
    # 3. 頭部ピッチ：吸気時に少し引き（+X）、高音・ロングトーンで少し顎を上げる（-X）、ビートアクセントで軽い頷き
    head_pitch = (
        0.045 * breath
        - 0.075 * high_pitch * (0.5 + 0.5 * rms)
        + 0.040 * accent * (1.0 - high_pitch)
    )
    # 4. 頭部ヨー＆体幹スウェイ：ロングトーン・ビブラート時の感情的な微揺らぎ（完全静止を防ぐ）
    t_sec = frame_times
    gentle_wave = np.sin(t_sec * math.tau / 2.8)
    sustain_wave = np.sin(t_sec * math.tau / 1.9 + 0.7)
    head_yaw = (0.045 * sustain + 0.030 * vibrato + 0.015 * rms) * gentle_wave
    # カット目線が効いている区間は勝手な横振りヨーを抑えてカメラへ真っ直ぐ向ける
    head_yaw *= 1.0 - 0.85 * cut_gaze
    spine_sway = (0.032 * sustain + 0.018 * rms) * sustain_wave

    motion_sigma = max(1.2, 0.08 * fps)
    chest_pitch = np.clip(_gaussian_smooth(chest_pitch, motion_sigma), -0.14, 0.14)
    shoulder_lift = np.clip(_gaussian_smooth(shoulder_lift, motion_sigma), -0.02, 0.10)
    head_pitch = np.clip(_gaussian_smooth(head_pitch, motion_sigma), -0.16, 0.14)
    head_yaw = np.clip(_gaussian_smooth(head_yaw, motion_sigma), -0.14, 0.14)
    spine_sway = np.clip(_gaussian_smooth(spine_sway, motion_sigma), -0.09, 0.09)
    camera_gaze = np.clip(
        0.72 * cut_gaze + 0.25 * sustain * (1.0 - cut_gaze) * (rms >= 0.25),
        0.0,
        0.90,
    )

    def _r(arr, digits=4):
        return [round(float(v), digits) for v in arr]

    doc = {
        "version": 1,
        "fps": fps,
        "frames": frames,
        "source": {
            "audio": str(audio_path),
            "audioSha256": audio_sha,
            "lyrics": str(lyrics_path) if lyrics_path else None,
            "annotationsSha256": ann_sha,
            "scene": str(scene_path) if scene_path else None,
            "cutFrames": cut_frames,
        },
        "annotations": ann_list,
        "features": {
            "rms": _r(rms),
            "voiced": _r(voiced),
            "pitchNorm": _r(pitch),
            "vibrato": _r(vibrato),
            "breath": _r(breath),
            "sustain": _r(sustain),
            "accent": _r(accent),
            "cutGaze": _r(cut_gaze),
        },
        "expressionTracks": expression_tracks,
        "motionTrack": {
            "chestPitchRad": _r(chest_pitch, 5),
            "shoulderLiftRad": _r(shoulder_lift, 5),
            "headPitchRad": _r(head_pitch, 5),
            "headYawRad": _r(head_yaw, 5),
            "spineSwayRad": _r(spine_sway, 5),
            "cameraGazeWeight": _r(camera_gaze, 4),
            "danceAttenuation": {
                "enabled": True,
                "minScale": 0.25,
                "velocityThresholdDegPerSec": 180.0,
            },
        },
        "summary": {
            "durationSeconds": round(duration, 3),
            "phrasesDetected": phrases_count,
            "meanRms": round(float(rms.mean()), 4),
            "voicedRatio": round(float((voiced >= 0.5).mean()), 4),
            "breathFrames": int((breath >= 0.25).sum()),
            "sustainSeconds": round(float((sustain >= 0.35).sum()) / fps, 3),
            "vibratoFrames": int((vibrato >= 0.25).sum()),
            "cutCount": len(cut_frames),
            "expressionPresets": sorted(expression_tracks.keys()),
        },
    }
    return validate_performance(doc)


def _eval_track_array(spec, frames):
    """scene.json の expression トラック定義をフレーム配列へ展開する。"""
    if isinstance(spec, (int, float)):
        return np.full(frames, float(spec), dtype=np.float64)
    if isinstance(spec, dict) and "keys" in spec:
        keys = spec["keys"]
        kf = np.array([float(k["frame"]) for k in keys], dtype=np.float64)
        kv = np.array([float(k["value"]) for k in keys], dtype=np.float64)
        if spec.get("interpolation") == "STEP":
            idx = np.clip(np.searchsorted(kf, np.arange(frames), side="right") - 1, 0, len(kv) - 1)
            return kv[idx]
        return np.interp(np.arange(frames, dtype=np.float64), kf, kv)
    return np.zeros(frames, dtype=np.float64)


def apply_to_scene(
    perf_path,
    scene_path,
    *,
    node_name,
    out_scene_path,
    choreo_out_path=None,
    intensity=1.0,
    expression_scale=1.0,
):
    """Performance IR をシーンJSON（表情）と任意choreoJSON（演技レイヤー）へ非破壊適用する。"""
    perf_path = Path(perf_path).resolve()
    scene_path = Path(scene_path).resolve()
    out_scene_path = Path(out_scene_path).resolve()
    perf = validate_performance(read_json(perf_path))
    scene_doc = read_json(scene_path)
    nodes = scene_doc.get("nodes", {})
    require(node_name in nodes, f"$.nodes.{node_name}", f"ノードが見つかりません: {node_name}")

    rebased = copy.deepcopy(scene_doc)
    rebase_scene(rebased, scene_path.parent, out_scene_path.parent)
    frames = int(rebased.get("frames", perf["frames"]))
    node = rebased["nodes"][node_name]
    exprs = dict(node.get("expressions", {}))

    # 既存の口パク(MOUTH)・まばたき(BLINK)・視線(LOOK)は一切破壊せず、感情系のみ加算クランプ合成
    protected = set(MOUTH) | set(BLINK) | set(LOOK)
    applied_presets = []
    for preset, track in perf["expressionTracks"].items():
        if preset in protected:
            continue
        add_arr = _eval_track_array(track, frames) * float(expression_scale) * float(intensity)
        if preset in exprs:
            base_arr = _eval_track_array(exprs[preset], frames)
            merged = np.clip(base_arr + add_arr, 0.0, 1.0)
        else:
            merged = np.clip(add_arr, 0.0, 1.0)
        exprs[preset] = _compress_keys(merged, tol=0.005)
        applied_presets.append(preset)
    if exprs:
        node["expressions"] = exprs

    choreo_written = None
    if "choreo" in node and isinstance(node["choreo"], str):
        orig_choreo_path = (scene_path.parent / scene_doc["nodes"][node_name]["choreo"]).resolve()
        choreo_doc = read_json(orig_choreo_path)
        if choreo_out_path is None:
            choreo_out_path = out_scene_path.with_name(
                orig_choreo_path.stem + "_perf" + orig_choreo_path.suffix
            )
        else:
            choreo_out_path = Path(choreo_out_path).resolve()
        # sources / poseFiles / phrases の相対パスを出力先基準に張り替え
        updated_choreo = copy.deepcopy(choreo_doc)
        for src in updated_choreo.get("sources", {}).values():
            if isinstance(src, dict) and "file" in src:
                abs_src = (orig_choreo_path.parent / src["file"]).resolve()
                src["file"] = os.path.relpath(abs_src, choreo_out_path.parent)
        for k, v in list(updated_choreo.get("poseFiles", {}).items()):
            abs_p = (orig_choreo_path.parent / v).resolve()
            updated_choreo["poseFiles"][k] = os.path.relpath(abs_p, choreo_out_path.parent)
        for k, v in list(updated_choreo.get("phrases", {}).items()):
            abs_p = (orig_choreo_path.parent / v).resolve()
            updated_choreo["phrases"][k] = os.path.relpath(abs_p, choreo_out_path.parent)

        layers = [
            layer
            for layer in updated_choreo.get("layers", [])
            if layer.get("type") != "performance"
        ]
        perf_rel = os.path.relpath(perf_path, choreo_out_path.parent)
        layers.append(
            {
                "type": "performance",
                "file": perf_rel,
                "start": 0,
                "end": frames,
                "intensity": float(np.clip(intensity, 0.0, 1.0)),
                "fadeFrames": min(6, max(0, frames // 10)),
            }
        )
        updated_choreo["layers"] = layers
        node["choreo"] = os.path.relpath(choreo_out_path, out_scene_path.parent)
        choreo_written = choreo_out_path
        with staged_outputs([choreo_out_path, out_scene_path]) as (tmp_c, tmp_s):
            tmp_c.write_text(json.dumps(updated_choreo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp_s.write_text(json.dumps(rebased, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        with staged_outputs([out_scene_path]) as (tmp_s,):
            tmp_s.write_text(json.dumps(rebased, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "scene": str(out_scene_path),
        "choreo": str(choreo_written) if choreo_written else None,
        "node": node_name,
        "appliedExpressions": sorted(applied_presets),
        "performanceLayerAttached": choreo_written is not None,
    }


def measure_performance_expressiveness(scene_obj, *, node_filter=None):
    """シーン内のモデルノードからデッドフェイス・感情変化量・頭部マイクロムーブを計測する。"""
    fps = float(scene_obj.fps)
    frames = int(scene_obj.frames)
    results = {}
    emotion_set = set(EMOTION_PRESETS)

    node_map = getattr(scene_obj, "node_models", None)
    if node_map is None:
        node_map = getattr(scene_obj, "models", {})
    for key in sorted(str(k) for k in node_map):
        if node_filter and key != node_filter:
            continue
        emo_mat = np.zeros((frames, len(EMOTION_PRESETS)), dtype=np.float64)
        all_change = np.zeros(max(frames - 1, 0), dtype=np.float64)
        if key in scene_obj.expressions:
            prev_all = None
            for f in range(frames):
                vals = scene_obj.evaluated(
                    ("expressions", key), scene_obj.expressions[key].at(f), f
                )
                for j, p in enumerate(EMOTION_PRESETS):
                    emo_mat[f, j] = float(vals.get(p, 0.0))
                cur_vec = np.array([float(v) for _, v in sorted(vals.items())], dtype=np.float64)
                if prev_all is not None and len(cur_vec) == len(prev_all):
                    all_change[f - 1] = float(np.abs(cur_vec - prev_all).sum())
                prev_all = cur_vec

        emo_sum = emo_mat.sum(axis=1)
        emo_diff = np.abs(np.diff(emo_mat, axis=0)).sum(axis=1) if frames > 1 else np.zeros(0)
        # デッドフェイス判定：無表情(合計<0.05) または 感情変化なし(固定マネキン顔: 差分<0.001) が連続する区間
        if frames > 1:
            static_emo = np.r_[True, emo_diff < 0.001]
            dead_mask = (emo_sum < 0.05) | static_emo
        else:
            dead_mask = emo_sum < 0.05
        max_dead_run = 0
        run = 0
        for flag in dead_mask:
            if flag:
                run += 1
                if run > max_dead_run:
                    max_dead_run = run
            else:
                run = 0

        active_ratio = float((emo_sum >= 0.05).mean()) if frames else 0.0
        dynamic_range = float(emo_mat.std(axis=0).sum()) if frames else 0.0

        # 頭部マイクロムーブ計測（choreo ベイクが存在する場合）
        head_std_deg = None
        max_frozen_head_s = None
        if key in scene_obj.choreos and scene_obj.choreos[key].load() is not None:
            choreo = scene_obj.choreos[key]
            sk = choreo.skeleton
            head_bone = "head" if "head" in sk.bones else ("neck" if "neck" in sk.bones else None)
            if head_bone is not None:
                h_idx = sk.bones[head_bone]
                yaws, pitches = [], []
                for f in range(frames):
                    w = choreo.pose(f)[h_idx]
                    fwd = w[:3, 2]
                    nrm = float(np.linalg.norm(fwd))
                    if nrm > 1e-8:
                        fwd = fwd / nrm
                        yaws.append(math.degrees(math.atan2(float(fwd[0]), float(fwd[2]))))
                        pitches.append(math.degrees(math.asin(float(np.clip(fwd[1], -1.0, 1.0)))))
                if len(yaws) >= 2:
                    y_arr, p_arr = np.array(yaws), np.array(pitches)
                    head_std_deg = round(float(math.hypot(y_arr.std(), p_arr.std())), 3)
                    step_deg = np.hypot(np.diff(y_arr), np.diff(p_arr))
                    frozen_run = 0
                    max_frozen = 0
                    for d in step_deg:
                        if d < 0.05:
                            frozen_run += 1
                            if frozen_run > max_frozen:
                                max_frozen = frozen_run
                        else:
                            frozen_run = 0
                    max_frozen_head_s = round(max_frozen / fps, 3)

        max_dead_s = round(max_dead_run / fps, 3)
        # 0..100 総合歌唱演技表現スコア（固定マネキン顔には高点を与えない）
        dyn_gate = min(1.0, dynamic_range / 0.03)
        emo_pts = min(40.0, active_ratio * 45.0) * (0.25 + 0.75 * dyn_gate)
        dyn_pts = min(35.0, dynamic_range * 180.0)
        dead_penalty = min(25.0, max(0.0, max_dead_s - 1.5) * 4.0)
        head_pts = (
            min(25.0, head_std_deg * 3.0)
            if head_std_deg is not None
            else (25.0 * dyn_gate if active_ratio > 0 else 0.0)
        )
        score = round(float(np.clip(emo_pts + dyn_pts + head_pts - dead_penalty, 0.0, 100.0)), 2)

        results[key] = {
            "activeEmotionRatio": round(active_ratio, 4),
            "emotionDynamicRange": round(dynamic_range, 4),
            "maxDeadFaceSeconds": max_dead_s,
            "headMotionStdDeg": head_std_deg,
            "maxFrozenHeadSeconds": max_frozen_head_s,
            "expressionScore": score,
            "hasEmotionTracks": bool(
                key in scene_obj.expressions
                and any(p in scene_obj.expressions[key].tracks for p in emotion_set)
            ),
        }
    return results


def configure_parser(parser):
    subs = parser.add_subparsers(dest="performance_command", required=True)

    p_an = subs.add_parser("analyze", help="ボーカル音声から歌唱演技レイヤー(Performance IR)を生成")
    p_an.add_argument("audio", type=Path, help="ボーカルWAV/音声ファイル")
    p_an.add_argument("--fps", type=float, default=30.0)
    p_an.add_argument("--frames", type=int)
    p_an.add_argument("--scene", type=Path, help="カット時刻とフレーム数を参照するシーンJSON")
    p_an.add_argument("--lyrics", type=Path, help="初期感情注釈に使う lyrics.json")
    p_an.add_argument("--annotations", type=Path, help="明示的な感情・強調注釈JSON配列")
    p_an.add_argument("--default-emotion", default="happy", choices=EMOTIONS)
    p_an.add_argument("--out", type=Path, required=True)

    p_ap = subs.add_parser("apply", help="Performance IR をシーンJSON・振付JSONへ非破壊適用")
    p_ap.add_argument("performance", type=Path)
    p_ap.add_argument("--scene", type=Path, required=True)
    p_ap.add_argument("--node", required=True)
    p_ap.add_argument("--out", type=Path, required=True)
    p_ap.add_argument("--choreo-out", type=Path)
    p_ap.add_argument("--intensity", type=float, default=1.0)
    p_ap.add_argument("--expression-scale", type=float, default=1.0)

    p_au = subs.add_parser("audit", help="シーンのデッドフェイス・歌唱演技表現力を監査")
    p_au.add_argument("scene", type=Path)
    p_au.add_argument("--bakes", type=Path)
    p_au.add_argument("--node")
    p_au.add_argument("--max-dead-face", type=float, default=None, help="許容最大デッドフェイス秒数")


def run(args):
    cmd = args.performance_command
    if cmd == "analyze":
        ann = read_json(args.annotations) if args.annotations else None
        doc = build_performance(
            audio_path=args.audio,
            fps=args.fps,
            frames=args.frames,
            annotations=ann,
            lyrics_path=args.lyrics,
            scene_path=args.scene,
            default_emotion=args.default_emotion,
        )
        with staged_outputs([args.out]) as (tmp,):
            tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "ok": True,
                    "out": str(args.out),
                    "frames": doc["frames"],
                    "fps": doc["fps"],
                    "summary": doc["summary"],
                },
                ensure_ascii=False,
            )
        )
        return 0

    if cmd == "apply":
        res = apply_to_scene(
            args.performance,
            args.scene,
            node_name=args.node,
            out_scene_path=args.out,
            choreo_out_path=args.choreo_out,
            intensity=args.intensity,
            expression_scale=args.expression_scale,
        )
        print(json.dumps({"ok": True, **res}, ensure_ascii=False))
        return 0

    if cmd == "audit":
        from scene import open_project

        bakes = args.bakes or (args.scene.parent / ".cpu-render" / "bakes")
        proj = open_project(args.scene, bakes)
        scenes = getattr(proj, "scenes", None)
        if scenes is not None:
            metrics = {}
            for sc in scenes:
                metrics.update(
                    measure_performance_expressiveness(sc, node_filter=args.node)
                )
        else:
            metrics = measure_performance_expressiveness(proj, node_filter=args.node)
        failed = []
        if args.max_dead_face is not None:
            for k, m in metrics.items():
                if m["maxDeadFaceSeconds"] > args.max_dead_face:
                    failed.append({"node": k, "maxDeadFaceSeconds": m["maxDeadFaceSeconds"]})
        ok = not failed
        print(
            json.dumps(
                {"ok": ok, "nodes": metrics, "failed": failed},
                ensure_ascii=False,
            )
        )
        return 0 if ok else 3

    raise ValueError(f"未知のコマンドです: {cmd}")
