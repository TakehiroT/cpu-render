"""ボーカル、歌詞と音素タイミングをVRM母音のExpressionトラックへ変換する。"""

import json
import math

import numpy as np

from blink import rebase_scene
from lip_audio import (
    HOP,
    RATE,
    VOWELS,
    align_symbols,
    analysis_windows,
    decode,
    energy_levels,
    features,
)
from lip_text import CLOSED, REST, lyric_symbols, phones, timing
from scene_io import read_json
from scene_output import staged_outputs


def labels_for(source, lyrics, level, costs, duration):
    if source is None and lyrics is None:
        labels = np.argmin(costs, axis=1)
        labels[level < 0.12] = REST
        return labels, "audio"
    rows = (
        timing(source)
        if source
        else [(0.0, duration, "text", lyrics.read_text().strip())]
    )
    labels = np.full(len(level), REST, int)
    for start, end, kind, value in rows:
        if end > duration + 0.025:
            raise ValueError("タイムスタンプの終了が音声の尺を超えています")
        a, b = (
            min(len(level), math.ceil(t * RATE / HOP - 1.0e-8)) for t in (start, end)
        )
        if a >= b:
            continue
        if kind == "phone":
            seq = phones(value)
            for i, symbol in enumerate(seq):
                labels[
                    a + (b - a) * i // len(seq) : a + (b - a) * (i + 1) // len(seq)
                ] = symbol
        else:
            labels[a:b] = align_symbols(lyric_symbols(value), level[a:b], costs[a:b])
    return labels, "alignment" if source else "lyrics"


def make_tracks(labels, level, frames, fps, attack, release, speed):
    """開口の先読みと閉口の減衰。両唇音の中心では前後の母音が混ざらない。"""
    centers = np.arange(frames) * RATE / (fps * HOP)
    index = np.rint(centers).astype(int).clip(0, len(labels) - 1)
    valid = centers < len(labels)
    target = np.zeros((frames, 5))
    for f, j in enumerate(index):
        if not valid[f] or labels[j] == CLOSED:
            continue
        # コマ中心の前後で最も近い母音を混ぜ、閉鎖音をまたぐ先読みを防ぐ。
        a = max(0, j - math.ceil(release * RATE / HOP))
        b = min(len(labels), j + math.ceil(attack * RATE / HOP) + 1)
        positions = np.arange(a, b)
        blocked = positions[labels[a:b] == CLOSED]
        before, after = blocked[blocked < j], blocked[blocked > j]
        if len(before):
            a = before[-1] + 1
        if len(after):
            b = after[0]
        positions = np.arange(a, b)
        distance = (positions - centers[f]) * HOP / RATE
        weight = np.maximum(
            0.0,
            1.0
            - np.abs(distance)
            / np.where(distance >= 0, max(attack, 0.01), max(release, 0.01)),
        )
        # マスク上の最大値を使い、短い開口をフレーム境界で落とさない。
        for v in range(5):
            mask = labels[a:b] == v
            if np.any(mask):
                target[f, v] = np.max(weight[mask] * level[a:b][mask])
    total = target.sum(axis=1, keepdims=True)
    target /= np.maximum(1.0, total)
    aperture = target.sum(axis=1)
    step = speed / fps
    for i in range(1, frames):
        aperture[i] = min(aperture[i], aperture[i - 1] + step)
    for i in range(frames - 2, -1, -1):
        aperture[i] = min(aperture[i], aperture[i + 1] + step)
    weights = target * (aperture / np.maximum(1.0e-10, target.sum(axis=1)))[:, None]
    tracks = {}
    for v, name in enumerate(VOWELS):
        values = np.round(weights[:, v], 6)
        # 連続する一定値は両端だけで同じ線形トラックを表せる。
        keep = np.r_[True, np.diff(values) != 0] | np.r_[np.diff(values) != 0, False]
        tracks[name] = {
            "interpolation": "LINEAR",
            "keys": [
                {"frame": int(f), "value": float(values[f])}
                for f in np.flatnonzero(keep)
            ],
        }
    return tracks


def weights_for(tracks, frames):
    from scene import Values

    values = Values(
        {name: tracks[name] for name in VOWELS if name in tracks},
        dict.fromkeys(VOWELS, 0.0),
        "$.expressions",
        frames,
    )
    return np.array(
        [
            [row[name] for name in VOWELS]
            for row in (values.at(frame) for frame in range(frames))
        ]
    )


def audit(tracks, audio, fps, frames, reference=None):
    level = energy_levels(analysis_windows(audio))
    duration = len(audio) / RATE
    times = np.arange(frames) / fps
    valid = times < duration
    times = times[valid]
    levels = np.interp(times * RATE / HOP, np.arange(len(level)), level)
    weights = weights_for(tracks, frames)[valid]
    aperture = weights.sum(axis=1)
    # 正のlagは、口が音声より遅れたコマ数。同じ窓で全候補を比較する。
    radius = min(round(fps * 0.3), (len(times) - 4) // 3)
    correlations = []
    if radius >= 0:
        end = len(times) - radius
        expected = levels[radius:end]
        for lag in range(-radius, radius + 1):
            observed = aperture[radius + lag : end + lag]
            if min(np.std(expected), np.std(observed)) > 1.0e-8:
                correlations.append(
                    (float(np.corrcoef(expected, observed)[0, 1]), -abs(lag), lag)
                )
    best = max(correlations) if correlations else None
    out = {
        "lagFrames": best[2] if best else None,
        "energyCorrelation": round(best[0], 6) if best else None,
    }
    if reference:
        truth = np.full(len(times), REST)
        for start, end, kind, value in timing(reference):
            if kind != "phone":
                raise ValueError("母音正解には単語ではなく音素境界が必要です")
            seq = phones(value)
            for n, v in enumerate(seq):
                dur = (end - start) / len(seq)
                truth[(times >= start + n * dur) & (times < start + (n + 1) * dur)] = v
        voiced = truth >= 0
        if not voiced.any():
            raise ValueError("比較区間に正解の母音がありません")
        predicted = np.where(aperture > 0.05, np.argmax(weights, axis=1), REST)
        out.update(
            vowelFrames=int(voiced.sum()),
            vowelAccuracy=float(np.mean(predicted[voiced] == truth[voiced])),
            byVowel={
                v: float(np.mean(predicted[truth == i] == i))
                for i, v in enumerate(VOWELS)
                if np.any(truth == i)
            },
        )
    return out


def run(args):
    if args.out.suffix.lower() != ".json":
        raise ValueError("出力先はJSONファイルを指定してください")
    sources = [args.audio, args.scene, args.alignment, args.lyrics]
    if any(p and p.resolve() == args.out.resolve() for p in sources):
        raise ValueError("入力ファイルと出力先は別にしてください")
    audio = decode(args.audio)
    scene = read_json(args.scene) if args.scene else None
    if scene is not None:
        if args.fps is not None or args.frames is not None or not args.node:
            raise ValueError(
                "--scene には --node を指定し、fpsと尺はシーンから読みます"
            )
        node = scene["nodes"].get(args.node, {})
        if "model" not in node:
            raise ValueError("表情を持つモデルノードを指定してください")
        fps, frames = scene["fps"], scene["frames"]
    else:
        if args.node:
            raise ValueError("--node は --scene と一緒に指定してください")
        fps = 24 if args.fps is None else args.fps
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fpsには正の有限値が必要です")
        frames = (
            args.frames
            if args.frames is not None
            else math.ceil(len(audio) * fps / RATE)
        )
    if not (math.isfinite(fps) and fps > 0 and isinstance(frames, int) and frames > 0):
        raise ValueError("fpsとフレーム数は正の有限値にしてください")
    if not all(
        math.isfinite(x) and x > 0 for x in (args.attack, args.release, args.max_speed)
    ):
        raise ValueError("アタック、リリース、最大開口速度には正の有限値が必要です")
    level, costs = features(audio)
    labels, mode = labels_for(
        args.alignment, args.lyrics, level, costs, len(audio) / RATE
    )
    tracks = make_tracks(
        labels, level, frames, fps, args.attack, args.release, args.max_speed
    )
    if scene is not None:
        from expression import ExpressionSet
        from gltf import Model

        model = Model((args.scene.parent / node["model"]).resolve())
        available = ExpressionSet(model).items
        for name, track in tracks.items():
            if name in available:
                node.setdefault("expressions", {})[name] = track
            elif any(k["value"] > 0 for k in track["keys"]):
                raise ValueError(
                    f"生成に必要な母音 {name} がモデルに定義されていません"
                )
        rebase_scene(scene, args.scene.resolve().parent, args.out.resolve().parent)
        result = scene
    else:
        result = {
            "version": 1,
            "generator": "cpu-render lipsync",
            "frames": frames,
            "fps": fps,
            "expressions": tracks,
        }
    with staged_outputs([args.out]) as files:
        files[0].write_text(
            json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
    print(
        json.dumps(
            {"ok": True, "mode": mode, "fps": fps, "frames": frames}, ensure_ascii=False
        )
    )


def run_audit(args):
    doc = read_json(args.track)
    tracks = (
        doc["nodes"][args.node].get("expressions", {})
        if args.node
        else doc["expressions"]
    )
    result = audit(
        tracks, decode(args.audio), doc["fps"], doc["frames"], args.reference
    )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
