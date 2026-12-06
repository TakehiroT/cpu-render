"""共有トポロジーのCPUインスタンスを3バッチへまとめ、観客とペンライトを描く。"""
import numpy as np

from scene_draw import Batch, shape_material
from scene_io import require
from timeline import rational


def repeated_ids(indices, vertices, count):
    return np.ascontiguousarray((np.arange(count, dtype=np.uint32)[:, None, None] * vertices
                                + np.asarray(indices, np.uint32)[None]).reshape(-1, 3))


def _eval_scalar_track(spec_val, default, frame):
    """定数または {keys: [{frame, value}, ...], interpolation} を frame で評価する。"""
    from bisect import bisect_right

    if spec_val is None:
        return float(default)
    if isinstance(spec_val, (int, float)):
        return float(spec_val)
    keys = spec_val["keys"]
    mode = spec_val.get("interpolation", "LINEAR")
    t = float(frame)
    if t < keys[0]["frame"]:
        return float(keys[0]["value"])
    if t >= keys[-1]["frame"]:
        return float(keys[-1]["value"])
    kf = [k["frame"] for k in keys]
    idx = max(0, bisect_right(kf, t) - 1)
    a = keys[idx]
    if mode == "STEP" or idx + 1 >= len(keys):
        return float(a["value"])
    b = keys[idx + 1]
    if b["frame"] == a["frame"]:
        return float(b["value"])
    u = (t - a["frame"]) / (b["frame"] - a["frame"])
    return float(a["value"]) + (float(b["value"]) - float(a["value"])) * u


def _eval_scalar_track_array(spec_val, default, frames_arr):
    """各観客ごとのオフセット付きフレーム配列に対してトラックを一括評価する。"""
    if spec_val is None:
        return np.full(frames_arr.shape, float(default), dtype=np.float64)
    if isinstance(spec_val, (int, float)):
        return np.full(frames_arr.shape, float(spec_val), dtype=np.float64)
    keys = spec_val["keys"]
    mode = spec_val.get("interpolation", "LINEAR")
    kf = np.asarray([k["frame"] for k in keys], dtype=np.float64)
    kv = np.asarray([k["value"] for k in keys], dtype=np.float64)
    if mode == "STEP":
        idx = np.clip(np.searchsorted(kf, frames_arr, side="right") - 1, 0, len(kv) - 1)
        return kv[idx]
    return np.interp(frames_arr, kf, kv)


class Audience:
    def __init__(self, scene):
        self.spec = scene.doc["audience"]
        self.grid = scene.music_grid
        self.fps = float(scene.fps)
        spec = self.spec
        owners = {"audience-body", "audience-arms", "audience-penlights"}
        existing = set(scene.nodes)
        if scene.stage_effects is not None:
            existing.update(p.owner for p in scene.stage_effects.particles)
            existing.update(key + "-contact" for key, _, _ in scene.stage_effects.contacts)
        require(not owners & existing, "$.audience", "観客用の所有者名audience-body/arms/penlightsが重複しています")
        rows, columns = spec.get("rows", 8), spec.get("columns", 32)
        count = spec.get("count", rows * columns)
        require(count <= min(10000, rows * columns), "$.audience.count", "観客数はrows×columns以下かつ10000人以下にしてください")
        self.count = count
        self.reaction_delay = float(spec.get("reactionDelay", 0.0))
        self.participation = float(spec.get("participation", 1.0))
        self._frames = max(1, int(scene.frames))
        # waveRate キーフレームや reactionDelay 利用時の位相計算テーブルを初期化時に1回だけ構築
        self._wave_frame_grid = None
        self._beats_arr = None
        self._wave_cum_cycles = None
        has_keyed_rate = isinstance(spec.get("waveRate"), dict)
        if has_keyed_rate or self.reaction_delay > 0.0:
            n_f = self._frames + 1
            self._wave_frame_grid = np.arange(n_f, dtype=np.float64)
            beats = np.array([float(self.grid.beat(rational(f) / self.grid.fps)) for f in range(n_f)], dtype=np.float64)
            self._beats_arr = beats
            if has_keyed_rate:
                rates = _eval_scalar_track_array(spec.get("waveRate"), 0.5, self._wave_frame_grid)
                cycles = np.zeros(n_f, dtype=np.float64)
                cycles[0] = beats[0] * rates[0]
                if n_f > 1:
                    db = np.diff(beats)
                    mode = spec["waveRate"].get("interpolation", "LINEAR")
                    seg_r = rates[:-1] if mode == "STEP" else 0.5 * (rates[:-1] + rates[1:])
                    cycles[1:] = cycles[0] + np.cumsum(db * seg_r)
                self._wave_cum_cycles = cycles

        # 静的レイアウト・個体差テーブルは Resources にキャッシュ可能（不変データのみ）
        layout_key = (
            "audience-static",
            rows,
            columns,
            count,
            int(spec.get("seed", 0)),
            tuple(spec.get("spacing", [.55, .75])),
            int(spec.get("rowDirection", -1)),
            tuple(spec.get("origin", [0, 0, -5])),
            float(spec.get("height", 1.35)),
            tuple(tuple(c) for c in spec.get("palette", [[.1, .8, 1], [1, .1, .5], [.5, .2, 1]])),
            tuple(spec.get("color", [.012, .015, .025])),
            self.reaction_delay,
            self.participation,
        )

        def build_static():
            rng = np.random.Generator(np.random.PCG64(spec.get("seed", 0)))
            spacing = spec.get("spacing", [.55, .75])
            origins = np.column_stack(((np.arange(count) % columns - (columns - 1) * .5) * spacing[0],
                                       np.zeros(count), np.arange(count) // columns * spacing[1] * spec.get("rowDirection", -1)))
            origins += np.asarray(spec.get("origin", [0, 0, -5]))
            jitter = rng.uniform(-1, 1, (count, 2)) * min(spacing) * .12
            origins[:, [0, 2]] += jitter
            phases = rng.uniform(0, 2 * np.pi, count)
            heights = spec.get("height", 1.35) * rng.uniform(.9, 1.1, count)
            palette = np.asarray(spec.get("palette", [[.1, .8, 1], [1, .1, .5], [.5, .2, 1]]))
            colors = palette[rng.integers(0, len(palette), count)]
            # 個体差（省略時は従来乱数系列を乱さないよう遅延・参加率が必要な場合のみ追加消費）
            delays = rng.uniform(0.0, self.reaction_delay, count) if self.reaction_delay > 0.0 else None
            active_scale = (
                np.where(rng.uniform(0.0, 1.0, count) <= self.participation, 1.0, 0.2)
                if self.participation < 1.0
                else None
            )
            torso = np.array([[-.17, 0], [.17, 0], [.22, .68], [.13, .84], [-.13, .84], [-.22, .68]])
            angle = np.arange(9) * 2 * np.pi / 8
            head = np.column_stack((np.cos(angle[:8]) * .135, .965 + np.sin(angle[:8]) * .135))
            body = np.vstack([torso, head])
            ids = [[0, i, i + 1] for i in range(1, 5)] + [[6, 6 + i, 6 + i + 1] for i in range(1, 7)]
            body_ids = repeated_ids(ids, len(body), count)
            quad_ids = repeated_ids([[0, 1, 2], [0, 2, 3]], 4, count)
            body_uv = np.zeros((count * len(body), 2), np.float32)
            quad_uv = np.zeros((count * 4, 2), np.float32)
            body_color = np.asarray(spec.get("color", [.012, .015, .025]), np.float32)
            body_color_arr = np.tile([*body_color, 1], (count * len(body), 1)).astype(np.float32)
            arm_color_arr = np.tile([*body_color, 1], (count * 4, 1)).astype(np.float32)
            return (
                origins, phases, heights, colors, delays, active_scale,
                body, body_ids, quad_ids, body_uv, quad_uv, body_color_arr, arm_color_arr,
            )

        (
            self.origins, self.phases, self.heights, self.colors, self.delays, self.active_scale,
            self.body, self.body_ids, self.quad_ids, self.body_uv, self.quad_uv,
            self.body_color, self.arm_color,
        ) = scene.resource(layout_key, build_static)
        self.mat = shape_material("plane", [1, 1, 1], [0, 0, 0], 1)
        self.mat.mode = 1

    def _params_at(self, frame):
        spec = self.spec
        if self.delays is None:
            wave_rate = _eval_scalar_track(spec.get("waveRate"), 0.5, frame)
            amplitude = _eval_scalar_track(spec.get("amplitude"), 0.45, frame)
            strength = _eval_scalar_track(spec.get("strength"), 3.0, frame)
            return wave_rate, amplitude, strength
        delayed = np.maximum(0.0, float(frame) - self.delays * self.fps)
        wave_rate = _eval_scalar_track_array(spec.get("waveRate"), 0.5, delayed)
        amplitude = _eval_scalar_track_array(spec.get("amplitude"), 0.45, delayed)
        strength = _eval_scalar_track_array(spec.get("strength"), 3.0, delayed)
        return wave_rate, amplitude, strength

    def batches(self, frame, mvp):
        spec = self.spec
        beat = float(self.grid.beat(rational(frame) / self.grid.fps))
        wave_rate, amplitude, strength = self._params_at(frame)
        if self.active_scale is not None:
            amplitude = amplitude * self.active_scale
        right = mvp[0, :3].copy()
        right[1] = 0
        right /= max(1e-12, np.linalg.norm(right))
        up = np.array([0., 1., 0.])
        normal = np.cross(right, up)
        body = self.origins[:, None] + self.heights[:, None, None] * (
            self.body[None, :, :1] * right + self.body[None, :, 1:] * up)
        if self._wave_cum_cycles is not None:
            if self.delays is None:
                cycles = float(np.interp(float(frame), self._wave_frame_grid, self._wave_cum_cycles))
            else:
                delayed = np.maximum(0.0, float(frame) - self.delays * self.fps)
                cycles = np.interp(delayed, self._wave_frame_grid, self._wave_cum_cycles)
            phase = cycles * (2 * np.pi) + self.phases
        elif self.delays is not None and self._beats_arr is not None:
            # 数値指定とキーフレーム指定で一定 waveRate の位相遅延挙動を完全一致させる
            delayed = np.maximum(0.0, float(frame) - self.delays * self.fps)
            delayed_beat = np.interp(delayed, self._wave_frame_grid, self._beats_arr)
            phase = delayed_beat * (2 * np.pi) * wave_rate + self.phases
        else:
            phase = beat * 2 * np.pi * wave_rate + self.phases
        angle = np.sin(phase) * amplitude
        shoulder = self.origins + self.heights[:, None] * (.14 * right + .74 * up)
        axis = np.sin(angle)[:, None] * right + np.cos(angle)[:, None] * up
        hand = shoulder + axis * self.heights[:, None] * .5
        top = hand + axis * spec.get("penlightLength", .22)
        def quad(start, end, width):
            side = np.cos(angle)[:, None] * right - np.sin(angle)[:, None] * up
            side *= width
            return np.ascontiguousarray(np.stack([start - side, start + side, end + side, end - side], axis=1).reshape(-1, 3))
        body = np.ascontiguousarray(body.reshape(-1, 3))
        arm = quad(shoulder, hand, .035)
        lights = quad(hand, top, spec.get("penlightWidth", .018))
        pulse = .7 + .3 * np.cos(beat * 2 * np.pi + self.phases * .08)
        colors = np.ones((self.count, 4), np.float32)
        strength_col = strength[:, None] if isinstance(strength, np.ndarray) else strength
        colors[:, :3] = self.colors * pulse[:, None] * strength_col
        def batch(vertices, uv, color, ids, owner):
            return Batch(vertices, np.tile(normal, (len(vertices), 1)), uv, color, ids,
                         self.mat, False, owner)
        return [batch(body, self.body_uv, self.body_color, self.body_ids, "audience-body"),
                batch(arm, self.quad_uv, self.arm_color, self.quad_ids, "audience-arms"),
                batch(lights, self.quad_uv, np.repeat(colors, 4, axis=0), self.quad_ids, "audience-penlights")]

    def dependencies(self, frame):
        deps = [
            self.spec,
            float(self.grid.beat(rational(frame) / self.grid.fps)),
            _eval_scalar_track(self.spec.get("waveRate"), 0.5, frame),
            _eval_scalar_track(self.spec.get("amplitude"), 0.45, frame),
            _eval_scalar_track(self.spec.get("strength"), 3.0, frame),
        ]
        if self.reaction_delay > 0.0 or self._wave_cum_cycles is not None:
            deps.extend((frame, self.fps))
        return deps
