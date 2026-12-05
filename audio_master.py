"""48 kHz PCMのBS.1770統合ラウドネスと4倍補間トゥルーピークを測定する。"""

import math
import subprocess
from functools import lru_cache

import numpy as np

from scene_io import require

RATE = 48000
# ITU-R BS.1770-5、48 kHzのK-weighting係数。
K_FILTERS = (
    ([1.53512485958697, -2.69169618940638, 1.19839281085285], [1., -1.69065929318241, .73248077421585]),
    ([1., -2., 1.], [1., -1.99004745483398, .99007225036621]),
)
# Annex 2の48タップ、4位相補間。後半は表の対称性から構成する。
TP_FIRST = np.array([
    [.001708984375, -.0291748046875, -.0189208984375, -.00830078125],
    [.010986328125, .029296875, .0330810546875, .014892578125],
    [-.0196533203125, -.0517578125, -.0582275390625, -.026611328125],
    [.033203125, .089111328125, .1015625, .047607421875],
    [-.0594482421875, -.16650390625, -.2003173828125, -.102294921875],
    [.1373291015625, .465087890625, .77978515625, .97216796875],
])
TP_FILTER = np.concatenate([TP_FIRST, TP_FIRST[::-1, ::-1]], axis=0).T


def decode(path, offset_seconds=0, duration_seconds=None, *, allow_empty=False):
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0"]
    if offset_seconds:
        command += ["-ss", str(offset_seconds)]
    if duration_seconds is not None:
        command += ["-t", str(duration_seconds)]
    command += ["-ac", "2", "-ar", str(RATE), "-f", "f64le", "pipe:1"]
    process = subprocess.run(command, capture_output=True, check=False)
    if process.returncode:
        raise ValueError("音声をデコードできません: " + process.stderr.decode(errors="replace")[:500])
    pcm = np.frombuffer(process.stdout, "<f8").reshape(-1, 2)
    if (not len(pcm) and not allow_empty) or not np.isfinite(pcm).all():
        raise ValueError("音声が空か非有限値を含んでいます")
    return pcm


@lru_cache(maxsize=1)
def k_impulse():
    """安定したIIRを16384タップで打ち切る。残響は倍精度の丸めより小さい。"""
    response = np.zeros(16384)
    response[0] = 1
    for b, a in K_FILTERS:
        output = np.empty_like(response)
        y1 = y2 = x1 = x2 = 0.
        for i, value in enumerate(response):
            output[i] = b[0]*value + b[1]*x1 + b[2]*x2 - a[1]*y1 - a[2]*y2
            x2, x1, y2, y1 = x1, value, y1, output[i]
        response = output
    return response


def k_energy(pcm):
    impulse = k_impulse()
    size, block = 65536, 32768
    spectrum = np.fft.rfft(impulse, size)
    history = np.zeros((len(impulse)-1, pcm.shape[1]))
    energy = np.empty(len(pcm))
    for first in range(0, len(pcm), block):
        section = pcm[first:first+block]
        source = np.concatenate([history, section])
        filtered = np.fft.irfft(np.fft.rfft(source, size, axis=0) * spectrum[:, None], size, axis=0)
        valid = filtered[len(history):len(history)+len(section)]
        energy[first:first+len(section)] = np.sum(valid * valid, axis=1)
        history = source[-len(history):].copy()
    return energy


def db(value, factor):
    return factor*math.log10(value) if value > 0 else None


def true_peak(pcm):
    # 4つの位相を順番に畳み込み、4倍の音声全体を保持しない。
    peak = float(np.max(np.abs(pcm)))
    for channel in pcm.T:
        for phase in TP_FILTER:
            peak = max(peak, float(np.max(np.abs(np.convolve(channel, phase, mode="full")))))
    return peak


def measure(pcm, sample_rate=RATE):
    pcm = np.asarray(pcm, dtype=np.float64)
    if pcm.ndim == 1:
        pcm = pcm[:, None]
    if sample_rate != RATE or pcm.ndim != 2 or pcm.shape[1] not in (1, 2) or not len(pcm) or not np.isfinite(pcm).all():
        raise ValueError("48 kHzの有限なモノラルまたはステレオPCMが必要です")
    window, hop = 19200, 4800
    loudness = None
    if len(pcm) >= window:
        cumulative = np.concatenate([[0.], np.cumsum(k_energy(pcm))])
        starts = np.arange(0, len(pcm)-window+1, hop)
        powers = (cumulative[starts+window]-cumulative[starts])/window
        absolute = powers > 10 ** ((-70+.691)/10)
        if np.any(absolute):
            relative = float(np.mean(powers[absolute])) * .1
            admitted = powers[absolute & (powers > relative)]
            if len(admitted):
                loudness = -.691 + 10*math.log10(float(np.mean(admitted)))
    return {"integratedLufs": loudness, "truePeakDb": db(true_peak(pcm),20),
            "samplePeakDb": db(float(np.max(np.abs(pcm))),20),
            "seconds":len(pcm)/RATE, "sampleRate": RATE, "channels":pcm.shape[1]}


def validate(spec, duration):
    require(isinstance(spec, dict), "$.mastering.audio", "オブジェクトが必要です")
    allowed = {"targetLufs", "maxTruePeakDb", "fadeInSeconds", "fadeOutSeconds", "tailSeconds"}
    require(not set(spec)-allowed, "$.mastering.audio", "未知の音声マスタリング項目です")
    for name, default, low, high in (("targetLufs",-14,-40,-5), ("maxTruePeakDb",-1,-12,0),
                                    ("fadeInSeconds",0,0,duration), ("fadeOutSeconds",0,0,duration),
                                    ("tailSeconds",0,0,max(0,duration-.4))):
        value = spec.get(name,default)
        require(type(value) in (int,float) and math.isfinite(value) and low<=value<=high,
                "$.mastering.audio."+name, f"{low}〜{high}の有限値が必要です")


def program_pcm(project):
    length = round(project.frames / project.fps * RATE)
    pcm = np.zeros((length,2), np.float64)
    parts = getattr(project, "parts", None)
    if parts is None:
        parts = [(project, 0, project.frames)]
        starts = [0]
    else:
        starts = project.starts
    any_audio = False
    for start,(scene,first,last) in zip(starts, parts):
        if not scene.audio:
            continue
        any_audio = True
        audio = scene.doc["audio"]
        a = round(start / project.fps * RATE)
        b = round((start+last-first) / project.fps * RATE)
        decoded = decode(scene.audio, audio.get("offsetSeconds",0)+first/project.fps,
                         (last-first)/project.fps, allow_empty=True)
        count = min(b-a,len(decoded))
        pcm[a:a+count] = decoded[:count] * audio.get("volume",1)
    if not any_audio:
        raise ValueError("音声マスタリングにはaudio素材が必要です")
    return pcm


def encode_aac(pcm, path):
    process = subprocess.run(["ffmpeg","-nostdin","-y","-v","error","-f","f64le","-ar",str(RATE),
                              "-ac","2","-i","pipe:0","-c:a","aac","-profile:a","aac_low","-b:a","256k",
                              "-ar",str(RATE),"-ac","2","-fflags","+bitexact","-flags:a","+bitexact",str(path)],
                             input=np.ascontiguousarray(pcm,"<f8").tobytes(),capture_output=True,check=False)
    if process.returncode:
        raise ValueError("AACを書き出せません: "+process.stderr.decode(errors="replace")[:500])


def master_project(project, path, spec):
    duration = project.frames / project.fps
    validate(spec, duration)
    pcm = program_pcm(project)
    count = len(pcm)
    tail = round(spec.get("tailSeconds",0)*RATE)
    end = count-tail
    for direction,name in ((1,"fadeInSeconds"),(-1,"fadeOutSeconds")):
        size = min(end,round(spec.get(name,0)*RATE))
        if size:
            fade = np.linspace(0.,1.,size)
            if direction == 1:
                pcm[:size] *= fade[:,None]
            else:
                pcm[end-size:end] *= fade[::-1,None]
    if tail:
        pcm[end:] = 0
    before = measure(pcm)
    target, limit = spec.get("targetLufs",-14.), spec.get("maxTruePeakDb",-1.)
    peak_gain = limit-before["truePeakDb"]-.02 if before["truePeakDb"] is not None else 0.
    gain = min(0.,peak_gain)
    peak_limited = gain < 0
    if before["integratedLufs"] is not None:
        loud_gain = target-before["integratedLufs"]
        gain = min(loud_gain,peak_gain)
        peak_limited = gain < loud_gain-.15
    measured = None
    for attempt in range(5):
        encode_aac(pcm * 10**(gain/20),path)
        measured = measure(decode(path, duration_seconds=duration))
        if measured["truePeakDb"] is None:
            break
        peak_excess = measured["truePeakDb"]-limit
        if measured["integratedLufs"] is None:
            if peak_excess <= 0:
                break
            correction = -peak_excess-.03
            peak_limited = True
        else:
            loud_error = target-measured["integratedLufs"]
            if peak_excess <= 0 and (peak_limited or abs(loud_error) <= .15):
                break
            correction = min(loud_error, -peak_excess-.03)
            if correction < loud_error-.15:
                peak_limited = True
        gain += correction
    else:
        raise ValueError("AAC再測定が音声マスタリング基準に収まりません")
    return {"requestedLufs":target,"maxTruePeakDb":limit,"achievedLufs":measured["integratedLufs"],
            "achievedTruePeakDb":measured["truePeakDb"],"gainDb":gain,"peakLimited":peak_limited,
            "source":before,"decodedAac":measured,"tailSeconds":spec.get("tailSeconds",0)}
