"""16 kHzのボーカルからエネルギーと母音のスペクトル包絡を求める。"""

import subprocess

import numpy as np

RATE = 16000
HOP = 160
VOWELS = ("aa", "ih", "ou", "ee", "oh")
# 日本語母音のF1/F2の代表値（Hz）。声道長によるずれは全候補に同じ範囲で許す。
FORMANTS = np.array([[690, 1540], [310, 2270], [360, 1320], [535, 1870], [550, 1100]])


def decode(path):
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode:
        raise ValueError(
            "音声を読めません: " + proc.stderr.decode(errors="replace")[:500]
        )
    audio = np.frombuffer(proc.stdout, dtype="<f4")
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("空または非有限値を含む音声です")
    return audio


def analysis_windows(audio):
    """音声時刻を中心にした40 ms窓を10 msずつずらす。"""
    size = 640
    padded = np.pad(audio.astype(np.float64), (size // 2, size // 2 - 1))
    return np.lib.stride_tricks.sliding_window_view(padded, size)[::HOP]


def energy_levels(windows):
    size = windows.shape[1]
    energy = np.sqrt(np.einsum("ij,ij->i", windows, windows) / size)
    ref = max(np.percentile(energy, 95), 1.0e-6)
    return np.clip((20 * np.log10(np.maximum(energy / ref, 1.0e-6)) + 44) / 38, 0, 1)


def features(audio):
    """10 msごとの開口量と5母音の相対コストを求める。"""
    windows = analysis_windows(audio)
    level = energy_levels(windows)
    window = np.hamming(windows.shape[1])
    freq = np.fft.rfftfreq(1024, 1 / RATE)
    costs = np.empty((len(windows), len(VOWELS)))
    # 有声区間では基本周波数の倍音を平均して、声道の共鳴を追う。
    for start in range(0, len(windows), 512):
        block = windows[start : start + 512]
        emphasized = block.copy()
        emphasized[:, 1:] -= 0.97 * block[:, :-1]
        spectrum = np.abs(np.fft.rfft(emphasized * window, 1024)) ** 2
        # LPCの自己相関法。解が特異になる無音は対角項で正則化する。
        order = 16
        corr = np.fft.irfft(spectrum, 1024)[:, : order + 1].copy()
        err = np.maximum(corr[:, 0] * 1.0001, 1.0e-12)
        coef = np.zeros((len(block), order + 1))
        coef[:, 0] = 1.0
        for k in range(1, order + 1):
            residual = (coef[:, :k] * corr[:, k:0:-1]).sum(axis=1)
            reflection = np.clip(-residual / err, -0.999, 0.999)
            coef[:, 1:k] += reflection[:, None] * coef[:, k - 1 : 0 : -1].copy()
            coef[:, k] = reflection
            err = np.maximum(err * (1 - reflection * reflection), 1.0e-12)
        envelope = -np.log(np.maximum(np.abs(np.fft.rfft(coef, 1024)), 1.0e-7))
        for i, row in enumerate(envelope):
            peaks = np.nonzero((row[1:-1] > row[:-2]) & (row[1:-1] >= row[2:]))[0] + 1
            candidates = freq[peaks[(freq[peaks] >= 170) & (freq[peaks] <= 3900)]]
            if len(candidates) < 2:
                costs[start + i] = 2.0
                continue
            f1, f2 = candidates[:2]
            log_ratio = np.log([f1, f2] / FORMANTS)
            shift = log_ratio.mean(axis=1).clip(-0.12, 0.24)
            distance = ((log_ratio - shift[:, None]) / [0.24, 0.22]) ** 2
            costs[start + i] = distance.sum(axis=1) + (shift / 0.23) ** 2
    return level, costs


def align_symbols(symbols, level, costs):
    """音素順を維持するViterbi強制整列。静音状態の自己遷移で歌い出しと休符を吸収する。"""
    if not symbols or not len(level):
        return np.full(len(level), -1, dtype=int)
    if len(symbols) > len(level):
        raise ValueError("歌詞の音素数が割り当てられた時間区間を超えています")
    # 歌詞の途中でもブレスを吸収する。状態は1つ進むか、任意の休止を飛ばせる。
    states = [-1]
    for s in symbols:
        states.extend([s, -1])
    states = np.array(states)
    # 逆追跡だけを1バイトずつ保存する。長尺でのメモリ上限を明示する。
    if len(level) * len(states) > 256_000_000:
        raise ValueError("歌詞が長すぎます。SRTでフレーズ単位に区切ってください")
    trace = np.zeros((len(level), len(states)), np.uint8)
    prev = np.full(len(states), np.inf)
    prev[0] = 0.0
    for t, (amp, cost) in enumerate(zip(level, costs)):
        vowel = np.minimum(cost - cost.min(), 8.0) + (1.0 - amp) * 5
        emissions = np.where(states >= 0, vowel[np.maximum(states, 0)], amp * 4)
        # -2 は唇を閉じる子音。強い発声に対しても短い閉口を許す。
        emissions[states == -2] = amp * 2.2
        choices = np.vstack(
            [prev, np.r_[np.inf, prev[:-1]], np.r_[np.inf, np.inf, prev[:-2]]]
        )
        choices[2, ::2] = np.inf
        move = np.argmin(choices, axis=0)
        prev = np.min(choices, axis=0) + emissions
        trace[t] = move
    state = len(states) - 1 if prev[-1] <= prev[-2] else len(states) - 2
    result = np.empty(len(level), int)
    for t in reversed(range(len(level))):
        result[t] = states[state]
        state -= int(trace[t, state])
    return result
