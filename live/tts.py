"""ElevenLabs TTS アダプタ（48kHz PCM直接取得・1600サンプル整数倍パディング・WAV保存）。"""

import json
import math
import os
import urllib.request
import wave
from pathlib import Path

import numpy as np

from mc_ir import SAMPLE_RATE, SAMPLES_PER_FRAME

DEFAULT_VOICE_ID = "6lTZwABEwnQHIPVdSqjM"  # Sophia C
DEFAULT_MODEL_ID = "eleven_v4"


def load_api_key(env_paths=None):
    """環境変数または指定 .env から ELEVENLABS_API_KEY を読む（値はログに出さない）。"""
    key = os.environ.get("ELEVENLABS_API_KEY")
    if key:
        return key.strip()
    candidates = env_paths or [Path(".env"), Path("../.env")]
    for p in candidates:
        path = Path(p)
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("ELEVENLABS_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def pad_to_frame_boundary(pcm_i16):
    """モノラルまたはステレオ int16 PCM を 1600 サンプル（1コマ@30fps）の整数倍へ末尾無音パディングする。"""
    n = len(pcm_i16)
    rem = n % SAMPLES_PER_FRAME
    if rem == 0 and n > 0:
        return pcm_i16
    pad = SAMPLES_PER_FRAME - rem if n > 0 else SAMPLES_PER_FRAME
    if pcm_i16.ndim == 1:
        return np.concatenate([pcm_i16, np.zeros(pad, dtype=np.int16)])
    return np.vstack([pcm_i16, np.zeros((pad, pcm_i16.shape[1]), dtype=np.int16)])


def write_wav_48k(path, pcm_i16, channels=1):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(np.ascontiguousarray(pcm_i16, dtype="<i2").tobytes())
    return path


def synthesize_elevenlabs(
    text,
    out_wav,
    *,
    api_key=None,
    voice_id=DEFAULT_VOICE_ID,
    model_id=DEFAULT_MODEL_ID,
    previous_text=None,
    next_text=None,
    timeout=30.0,
):
    """ElevenLabs から 48kHz 16-bit mono PCM を取得し、1600サンプル整数倍の WAV を書き出す。"""
    key = api_key or load_api_key()
    if not key:
        raise RuntimeError("ELEVENLABS_API_KEY が見つかりません")
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=pcm_48000"
    payload = {
        "text": text,
        "model_id": model_id,
        "language_code": "ja",
        "voice_settings": {"stability": 0.45, "similarity_boost": 0.78},
    }
    if previous_text:
        payload["previous_text"] = previous_text
    if next_text:
        payload["next_text"] = next_text
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"xi-api-key": key, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    if len(raw) < 2 or len(raw) % 2 != 0:
        raise RuntimeError(f"ElevenLabs TTS の応答PCMが空または不正です (bytes={len(raw)}, text={text[:30]!r})")
    pcm = np.frombuffer(raw, dtype="<i2")
    padded = pad_to_frame_boundary(pcm)
    write_wav_48k(out_wav, padded, channels=1)
    return {"wav": str(out_wav), "samples": int(len(padded))}


def synthesize_dummy(text, out_wav, *, seconds=None):
    """オフライン検証用の合成音声（1600サンプル整数倍の48kHz WAV）。"""
    dur = seconds if seconds is not None else max(1.2, min(4.5, len(text) * 0.13))
    frames = max(1, round(dur * 30.0))
    n = frames * SAMPLES_PER_FRAME
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    # 発話風の包絡を持つ柔らかいトーン（lip_audioで反応するエネルギー変化あり）
    syllable = 0.5 + 0.5 * np.sin(2.0 * math.pi * 4.5 * t)
    sig = 0.18 * syllable * (np.sin(2.0 * math.pi * 340.0 * t) + 0.4 * np.sin(2.0 * math.pi * 680.0 * t))
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype("<i2")
    write_wav_48k(out_wav, pcm, channels=1)
    return {"wav": str(out_wav), "samples": int(n)}
