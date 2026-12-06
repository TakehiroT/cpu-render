"""MC音声のオフラインPA音響加工・歓声ベッド・crowdワンショット合成（48kHzステレオPCM）。"""

import math
import subprocess
import wave
from pathlib import Path

import numpy as np

from audio_master import RATE, measure
from mc_ir import SAMPLES_PER_FRAME


def apply_pa_voice_filter(wav_path, *, hall_wet=0.10):
    """HPF 85Hz -> 軽コンプ -> 薄めの自然なホール残響（過剰エコーを避け声の明瞭度を維持）を適用し 48kHz stereo float64 を返す。"""
    wet1 = round(hall_wet, 3)
    wet2 = round(hall_wet * 0.55, 3)
    af = (
        "highpass=f=85,"
        "acompressor=threshold=-16dB:ratio=2.0:attack=10:release=120:makeup=1.0dB,"
        f"aecho=0.92:0.90:24|58:{wet1}|{wet2}"
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(wav_path),
        "-af",
        af,
        "-ac",
        "2",
        "-ar",
        str(RATE),
        "-f",
        "f64le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode:
        raise RuntimeError("PA音響フィルタに失敗: " + proc.stderr.decode(errors="replace")[:400])
    return np.frombuffer(proc.stdout, "<f8").reshape(-1, 2).copy()


def _synth_crowd_noise(samples, seed, *, kind="bed"):
    """決定論的な客席環境音・歓声/拍手ワンショットを生成する（外部SE未配置時のフォールバック兼用）。"""
    rng = np.random.Generator(np.random.PCG64(seed))
    white = rng.standard_normal((samples, 2))
    # 簡易ローパス＋バンドパスで客席のざわめき/拍手帯域を作る
    kernel_len = 24 if kind == "bed" else (12 if kind == "clap" else 18)
    kernel = np.ones(kernel_len) / kernel_len
    shaped = np.column_stack([np.convolve(white[:, c], kernel, mode="same") for c in range(2)])
    t = np.arange(samples, dtype=np.float64) / RATE
    if kind == "bed":
        mod = 0.85 + 0.15 * np.sin(2.0 * math.pi * 0.25 * t)
        return shaped * mod[:, None] * 0.045
    if kind == "clap":
        # 複数の手拍子リズムを重ねて客席拍手感を出す
        pulses = np.maximum(0.0, np.sin(2.0 * math.pi * 3.8 * t)) ** 6
        env = np.minimum(1.0, t / 0.12) * np.exp(-t * 1.4)
        return shaped * (0.35 + 0.65 * pulses)[:, None] * env[:, None] * 0.22
    if kind == "cheer":
        env = np.minimum(1.0, t / 0.25) * np.exp(-np.maximum(0.0, t - 0.5) * 1.1)
        return shaped * env[:, None] * 0.26
    # laugh
    env = np.minimum(1.0, t / 0.15) * np.exp(-t * 2.0)
    return shaped * env[:, None] * 0.14


def build_mc_master_wav(cue_sheet, out_wav, *, target_lufs=-14.0, apply_pa=True, include_crowd=True):
    """音声キューシートから48kHzステレオのMC完成WAV（整数total_samples厳守・LUFS揃え）を合成する。"""
    total_samples = int(cue_sheet["total_samples"])
    assert total_samples % SAMPLES_PER_FRAME == 0
    seed = int(cue_sheet["seed"])

    voice_bus = np.zeros((total_samples, 2), dtype=np.float64)
    for item in cue_sheet["lines"]:
        wav_path = Path(item["wav"])
        if apply_pa:
            clip = apply_pa_voice_filter(wav_path)
        else:
            with wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate()
                sw = wf.getsampwidth()
                ch = wf.getnchannels()
                if sr != RATE or sw != 2 or ch not in (1, 2):
                    raise ValueError(
                        f"未対応のWAV形式です ({wav_path}): rate={sr} (要{RATE}), width={sw} (要2), ch={ch} (要1または2)"
                    )
                raw = np.frombuffer(wf.readframes(wf.getnframes()), "<i2").astype(np.float64) / 32768.0
                if ch == 1:
                    clip = np.column_stack([raw, raw])
                else:
                    clip = raw.reshape(-1, 2)
        start = int(item["start_sample"])
        length = min(len(clip), total_samples - start)
        if length > 0:
            voice_bus[start : start + length] += clip[:length]

    # 声バスを target_lufs に揃える
    stats = measure(voice_bus)
    if stats["integratedLufs"] is not None:
        gain_db = target_lufs - stats["integratedLufs"]
        gain = 10.0 ** (max(-18.0, min(18.0, gain_db)) / 20.0)
        voice_bus *= gain

    if include_crowd:
        # 客席ざわめきベッド（MC中は低め、冒頭・末尾は歓声接続用に少し上げる）
        bed = _synth_crowd_noise(total_samples, seed ^ 0xA11CE, kind="bed")
        t_sec = np.arange(total_samples, dtype=np.float64) / RATE
        dur_sec = total_samples / RATE
        bed_env = 1.0 + 0.8 * np.exp(-t_sec * 1.5) + 0.7 * np.exp(-np.maximum(0.0, dur_sec - t_sec) * 1.5)
        crowd_bus = bed * bed_env[:, None]

        # crowd ワンショット
        for idx, ev in enumerate(cue_sheet.get("crowd_events", [])):
            cue = ev["cue"]
            if cue == "none":
                continue
            start = int(ev["sample"])
            dur_samples = int(RATE * (2.0 if cue == "cheer" else 1.5))
            shot = _synth_crowd_noise(dur_samples, seed + 1000 + idx, kind=cue) * float(ev.get("scale", 1.0))
            length = min(dur_samples, total_samples - start)
            if length > 0:
                crowd_bus[start : start + length] += shot[:length]
        mixed = voice_bus + crowd_bus
    else:
        mixed = voice_bus
    # 最終ソフトリミッタ（-1.0 dBFS ≒ 0.891）
    peak = float(np.max(np.abs(mixed)))
    ceiling = 10.0 ** (-1.0 / 20.0)
    if peak > ceiling:
        mixed = np.tanh(mixed / ceiling) * ceiling

    pcm_i16 = np.clip(np.rint(mixed * 32767.0), -32768, 32767).astype("<i2")
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(pcm_i16.tobytes())
    final_stats = measure(mixed)
    return {
        "wav": str(out_wav),
        "samples": total_samples,
        "frames": total_samples // SAMPLES_PER_FRAME,
        "lufs": final_stats["integratedLufs"],
        "true_peak_db": final_stats["truePeakDb"],
    }
