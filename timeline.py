"""JSONポインタで指定した値を、有理数のフレーム時刻・音楽拍で評価する。"""

import hashlib
import json
import math
import re
from bisect import bisect_right
from fractions import Fraction
from itertools import pairwise

import numpy as np

from animation import slerp, unit
from scene_io import SceneError, read_json


def rational(value):
    if isinstance(value, bool):
        raise TypeError("時刻には数値を指定してください")
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"有理数が必要です: {value}") from exc


class BeatGrid:
    def __init__(self, spec, fps, audio_offset=0, beat_times=None):
        self.fps = rational(fps)
        self.bar = spec.get("beatsPerBar", 4)
        self.offset = rational(spec.get("offsetSeconds", 0)) - rational(audio_offset)
        self.positions = [Fraction(0)]
        self.seconds = [self.offset]
        bpm = rational(spec.get("bpm", 120))
        if bpm <= 0:
            raise ValueError("BPMには正の値が必要です")
        self.periods = [60 / bpm]
        if beat_times is not None:
            beats = [rational(t) + self.offset for t in beat_times]
            if len(beats) < 2 or any(a >= b for a, b in pairwise(beats)):
                raise ValueError("beats.jsonには昇順で2拍以上の秒時刻が必要です")
            self.positions = list(range(len(beats)))
            self.seconds = beats
            self.periods = [b - a for a, b in pairwise(beats)]
            self.periods.append(self.periods[-1])
        else:
            for change in spec.get("changes", []):
                pos = self.position(change["at"])
                bpm = rational(change["bpm"])
                if pos <= self.positions[-1] or bpm <= 0:
                    raise ValueError("テンポ変更は昇順の拍と正のBPMで指定してください")
                self.seconds.append(
                    self.seconds[-1] + (pos - self.positions[-1]) * self.periods[-1]
                )
                self.positions.append(pos)
                self.periods.append(60 / bpm)

    def position(self, value):
        m = re.fullmatch(
            r"([1-9]\d*):([1-9]\d*(?:\.\d+)?)(?:\+(\d+/[1-9]\d*))?", str(value)
        )
        if not m:
            raise ValueError(f"小節:拍の指定が不正です: {value}")
        beat = rational(m[2]) - 1 + rational(m[3] or 0)
        if beat >= self.bar:
            raise ValueError(f"拍が小節の外です: {value}")
        return (int(m[1]) - 1) * self.bar + beat

    def time(self, value):
        if type(value) is int:
            return Fraction(value) / self.fps
        if isinstance(value, str) and value.endswith("s"):
            return rational(value[:-1])
        beat = self.position(value)
        idx = max(0, bisect_right(self.positions, beat) - 1)
        return self.seconds[idx] + (beat - self.positions[idx]) * self.periods[idx]

    def beat(self, time):
        idx = max(0, bisect_right(self.seconds, time) - 1)
        return self.positions[idx] + (time - self.seconds[idx]) / self.periods[idx]


def cubic(a, b, t):
    u = 1.0 - t
    return 3 * u * u * t * a + 3 * u * t * t * b + t * t * t


def ease(spec, x):
    if spec == "step":
        return 0.0
    if spec == "easeInOut":
        return x * x * (3.0 - 2.0 * x)
    if spec == "linear":
        return x
    # Cubic Bezierの横座標を逆引きしてから縦座標を読む。端点は呼び出し側で厳密に扱う。
    lo, hi = 0.0, 1.0
    for _ in range(40):
        t = (lo + hi) * 0.5
        if cubic(spec[0], spec[2], t) < x:
            lo = t
        else:
            hi = t
    return cubic(spec[1], spec[3], (lo + hi) * 0.5)


def pointer(doc, text):
    if not text.startswith("/") or re.search(r"~(?![01])", text):
        raise ValueError(f"JSONポインタが不正です: {text}")
    cur = doc
    path = []
    for token in text[1:].split("/"):
        key = token.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, list) and re.fullmatch(r"0|[1-9]\d*", key):
            key = int(key)
        try:
            cur = cur[key]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"JSONポインタが既存の値を指していません: {text}") from exc
        path.append(key)
    return tuple(path), cur


def vector(value, shape):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or a.shape != shape or not np.isfinite(a).all():
        raise ValueError("キーの値には対象と同じ形の有限な数値またはベクトルが必要です")
    return a.astype(float)


class Channel:
    def __init__(self, base, spec, grid, rotation=False):
        self.rotation = rotation
        self.grid = grid
        self.base = vector(base, np.shape(base))
        self.times = []
        self.values = []
        self.eases = []
        for key in spec.get("keys", []):
            time = grid.time(key["t"])
            if self.times and time <= self.times[-1]:
                raise ValueError("変換後のキー時刻は昇順である必要があります")
            self.times.append(time)
            value = vector(key["v"], self.base.shape)
            self.values.append(unit(value) if rotation else value)
            self.eases.append(key.get("ease", "linear"))
        self.mod = spec.get("mod")
        self.span = (
            tuple(grid.time(t) for t in spec["range"]) if "range" in spec else None
        )
        if self.span and self.span[0] >= self.span[1]:
            raise ValueError("rangeは空でない開始・終了区間です")
        if self.mod:
            self.period = rational(self.mod.get("periodBeats", 1))
            if self.period <= 0:
                raise ValueError("periodBeatsは正の拍数です")
            amp = self.mod.get("amplitude", 1)
            self.amplitude = vector(
                amp, self.base.shape if isinstance(amp, list) else ()
            )
        if not self.times and not self.mod:
            raise ValueError("keysまたはmodが必要です")

    def signature(self):
        """ベイクに必要な数式と変換済み時刻。尺に比例するサンプル配列を作らない。"""
        grid = self.grid
        beat_map = (
            [
                [str(p), str(s), str(d)]
                for p, s, d in zip(grid.positions, grid.seconds, grid.periods)
            ]
            if self.mod
            else None
        )
        return [
            self.base.tolist(),
            [str(t) for t in self.times],
            [v.tolist() for v in self.values],
            self.eases,
            self.mod,
            beat_map,
            [str(t) for t in self.span] if self.span else None,
        ]

    def at(self, frame):
        t = Fraction(frame) / self.grid.fps
        result = self.base
        if self.span and not self.span[0] <= t < self.span[1]:
            return result.tolist()
        if self.times:
            i = bisect_right(self.times, t) - 1
            result = self.values[max(0, i)]
            if 0 <= i < len(self.times) - 1 and t != self.times[i]:
                u = float((t - self.times[i]) / (self.times[i + 1] - self.times[i]))
                weight = ease(self.eases[i], u)
                end = self.values[i + 1]
                result = (
                    slerp(result, end, weight)
                    if self.rotation
                    else result + (end - result) * weight
                )
        if self.mod:
            phase = float(
                (self.grid.beat(t) / self.period + rational(self.mod.get("phase", 0)))
                % 1
            )
            fn = self.mod["fn"]
            if fn == "wave":
                amount = math.sin(2 * math.pi * phase)
            elif fn == "strobe":
                amount = float(phase < self.mod.get("duty", 0.5))
            else:
                amount = math.exp(-self.mod.get("decay", 6) * phase)
            result = result + self.amplitude * amount
        return result.tolist()


def replace_at(value, path, new):
    if not path:
        return new
    index, rest = path[0], path[1:]
    result = value.copy()
    result[index] = replace_at(value[index], rest, new)
    return result


def _stable_digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _track_validation_target(validator, path, val_doc, sub_validators):
    """トップレベルにクロス依存がないスキーマでは対象セクション／要素だけに絞って厳密検証する。"""
    root_schema = validator.schema
    if not path or not isinstance(root_schema, dict) or any(
        k in root_schema
        for k in ("allOf", "anyOf", "oneOf", "dependentRequired", "dependentSchemas", "if", "then", "else")
    ):
        return validator, val_doc, path
    top = path[0]
    prop_schema = (root_schema.get("properties") or {}).get(top)
    if not isinstance(prop_schema, dict) or top not in val_doc:
        return validator, val_doc, path
    defs = root_schema.get("$defs", {})
    section = val_doc[top]
    if (
        len(path) >= 2
        and isinstance(section, dict)
        and isinstance(prop_schema.get("additionalProperties"), dict)
        and not any(
            k in prop_schema
            for k in (
                "required",
                "minProperties",
                "maxProperties",
                "dependentRequired",
                "dependentSchemas",
                "properties",
                "patternProperties",
                "allOf",
                "anyOf",
                "oneOf",
                "if",
            )
        )
    ):
        vkey = (top, "dict_item")
        sub_val = sub_validators.get(vkey)
        if sub_val is None:
            sub_val = validator.evolve(schema={"$defs": defs, **prop_schema["additionalProperties"]})
            sub_validators[vkey] = sub_val
        return sub_val, section[path[1]], path[2:]
    if (
        len(path) >= 2
        and isinstance(section, list)
        and isinstance(prop_schema.get("items"), dict)
        and not any(
            k in prop_schema
            for k in ("prefixItems", "contains", "uniqueItems", "allOf", "anyOf", "oneOf", "if")
        )
    ):
        vkey = (top, "list_item")
        sub_val = sub_validators.get(vkey)
        if sub_val is None:
            sub_val = validator.evolve(schema={"$defs": defs, **prop_schema["items"]})
            sub_validators[vkey] = sub_val
        return sub_val, section[path[1]], path[2:]
    vkey = (top, "section")
    sub_val = sub_validators.get(vkey)
    if sub_val is None:
        sub_val = validator.evolve(schema={"$defs": defs, **prop_schema})
        sub_validators[vkey] = sub_val
    return sub_val, section, path[1:]


class Timeline:
    def __init__(self, scene, validator):
        self.groups = {}
        self.channels = {}
        self.specs = {}
        spec = scene.doc["timeline"]
        tempo = spec.get("tempo", {})
        beats = None
        if "file" in tempo:
            if "bpm" in tempo or "changes" in tempo:
                raise ValueError(
                    "拍ファイルとテンポマップはどちらか一方を指定してください"
                )
            src = scene.asset(tempo["file"], "$.timeline.tempo.file")
            raw = src.read_bytes()
            if hashlib.sha256(raw).hexdigest() != scene.hashes[tempo["file"]]:
                raise ValueError("読み込み中に拍ファイルが更新されました")
            beats = read_json(src, raw)["beats"]
        self.grid = BeatGrid(
            tempo, scene.fps, scene.doc.get("audio", {}).get("offsetSeconds", 0), beats
        )
        sub_validators = {}
        resources = getattr(scene, "resources", None)
        for i, track in enumerate(spec["tracks"]):
            try:
                path, base = pointer(scene.doc, track["target"])
                fields = path[2:] if path[0] in {"nodes", "cameras"} else path[1:]
                if "keys" in fields or "interpolation" in fields:
                    raise ValueError("旧式のキー配列の内部は対象にできません")
                if any(
                    path[: len(p)] == p or p[: len(path)] == path for p in self.channels
                ):
                    raise ValueError("対象が別のトラックと重複しています")
                rotation = (
                    len(path) == 3 and path[0] == "nodes" and path[2] == "rotation"
                )
                self.channels[path] = Channel(base, track, self.grid, rotation)
                self.specs[path] = track
                channel = self.channels[path]
                # timeline 本体を除いた軽量コピーで対象値だけを検証し、密トラック時の O(K^2) スキーマ再走査を防ぐ
                val_doc = (
                    {k: v for k, v in scene.doc.items() if k != "timeline"}
                    if path[0] != "timeline"
                    else scene.doc
                )
                sub_validator, sub_doc, sub_path = _track_validation_target(
                    validator, path, val_doc, sub_validators
                )

                def _validate_bounds():
                    all_bounds = []
                    for value in channel.values or [channel.base]:
                        if channel.mod:
                            end = value + channel.amplitude
                            all_bounds.append(value)
                            all_bounds.append(end)
                            if channel.mod["fn"] == "wave":
                                all_bounds.append(value - channel.amplitude)
                        else:
                            all_bounds.append(value)
                    # 少数の場合は全一意値、大量キーの場合は端点・各軸最小/最大・非整数代表のみ検証して O(K) に抑える
                    if len(all_bounds) <= 32:
                        check_bounds = []
                        seen_keys = set()
                        for b in all_bounds:
                            k_b = b.tobytes()
                            if k_b not in seen_keys:
                                seen_keys.add(k_b)
                                check_bounds.append(b)
                    else:
                        arr_b = np.stack(all_bounds, axis=0)
                        candidates = [all_bounds[0], all_bounds[-1]]
                        if arr_b.ndim == 1:
                            candidates.append(all_bounds[int(np.argmin(arr_b))])
                            candidates.append(all_bounds[int(np.argmax(arr_b))])
                        else:
                            flat_b = arr_b.reshape(len(all_bounds), -1)
                            candidates.append(np.min(arr_b, axis=0))
                            candidates.append(np.max(arr_b, axis=0))
                            for col in range(flat_b.shape[1]):
                                candidates.append(all_bounds[int(np.argmin(flat_b[:, col]))])
                                candidates.append(all_bounds[int(np.argmax(flat_b[:, col]))])
                        # 非整数値が混ざる場合は代表1件も必ず検証（整数型フィールドへの float 混入を確実に弾く）
                        for b in all_bounds:
                            if not np.all(np.floor(b) == b):
                                candidates.append(b)
                                break
                        check_bounds = []
                        seen_keys = set()
                        for b in candidates:
                            k_b = b.tobytes()
                            if k_b not in seen_keys:
                                seen_keys.add(k_b)
                                check_bounds.append(b)
                    for bound in check_bounds:
                        problem = next(
                            sub_validator.iter_errors(
                                replace_at(sub_doc, sub_path, bound.tolist())
                            ),
                            None,
                        )
                        if problem:
                            raise ValueError(f"{track['target']}: {problem.message}")
                    return True

                if resources is not None:
                    cache_key = (
                        "timeline_track_valid",
                        path,
                        _stable_digest(track),
                        _stable_digest(sub_doc),
                    )
                    resources.get_or_load(cache_key, _validate_bounds)
                else:
                    _validate_bounds()
            except (KeyError, TypeError, ValueError) as exc:
                raise SceneError(f"$.timeline.tracks[{i}]", str(exc)) from exc
        self.used = set()
        self.clip_times = {}

    def bind(self, group, prefix, allowed):
        prefix = tuple(prefix)
        for path, channel in self.channels.items():
            if path[: len(prefix)] != prefix:
                continue
            relative = path[len(prefix) :]
            if relative and allowed(relative):
                self.groups.setdefault(group, []).append((relative, channel))
                self.used.add(path)

    def apply(self, group, value, frame):
        for path, channel in self.groups.get(group, ()):
            value = replace_at(value, path, channel.at(frame))
        return value

    def check(self):
        for path in self.channels.keys() - self.used:
            raise ValueError(
                f"描画パラメータを指定してください: {self.specs[path]['target']}"
            )

    def bind_scene(self, doc):
        self.bind("environment", (), lambda p: p[0] == "background")
        self.bind(
            "light",
            ("light",),
            lambda p: p[0] in {"direction", "color", "ambient", "diffuse"},
        )
        self.bind(
            "autoRim",
            ("autoRim",),
            lambda p: p[0]
            in {
                "color",
                "intensity",
                "elevation",
                "azimuth",
                "distance",
                "range",
                "innerConeAngle",
                "outerConeAngle",
            },
        )
        self.bind("pbr", ("pbr",), lambda p: p == ("intensity",))
        for name in doc["cameras"]:
            key = ("cameras", name)
            self.bind(
                key,
                key,
                lambda p: (
                    p[0]
                    not in {
                        "targetNode",
                        "targetBone",
                        "followRadius",
                        "keys",
                        "interpolation",
                    }
                    and p[:2] != ("shake", "seed")
                ),
            )
        for idx, light in enumerate(doc.get("lights", [])):
            self.bind(
                ("lights", light["id"]),
                ("lights", idx),
                lambda p: p[0] not in {"id", "type", "shadowMap"},
            )
        for name, node in doc["nodes"].items():
            root = ("nodes", name)
            self.bind(
                ("transform", name),
                root,
                lambda p: p[0] in {"translation", "scale", "rotation"},
            )
            self.bind(
                ("shape", name), root, lambda p: p[0] in {"color", "emission", "alpha"}
            )
            for prop in ("expressions", "lookAt"):
                self.bind((prop, name), root + (prop,), lambda p: True)
            for i in range(len(node.get("clips", []))):
                self.bind(
                    ("clip", name, i),
                    root + ("clips", i),
                    lambda p: p[0] in {"speed", "offsetSeconds"},
                )
        for name in ("volume", "volumeV3", "reflectors", "post", "shots"):
            self.bind(
                name,
                (name,),
                lambda p, name=name: (
                    (name != "shots" or "shadowBounds" in p)
                    and not any(
                        key in p
                        for key in (
                            "seed",
                            "shadowMap",
                            "samples",
                            "resolution",
                            "startFrame",
                            "keys",
                            "index",
                        )
                    )
                ),
            )
        self.check()
        for path, channel in self.channels.items():
            if (
                len(path) == 5
                and path[0] == "nodes"
                and path[2] == "clips"
                and path[4] == "speed"
            ):
                clip = doc["nodes"][path[1]]["clips"][path[3]]
                frames = range(clip["start"], clip["end"] - 1)
                speed = np.fromiter((channel.at(f) for f in frames), dtype=float)
                self.clip_times[path[1], path[3]] = np.r_[
                    0.0, np.cumsum(speed)
                ] / float(self.grid.fps)
