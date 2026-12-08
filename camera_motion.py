"""ショットの局所時刻からカメラ軌道・追従・拍同期シェイクを評価する。"""

import hashlib
import math
import struct
from functools import lru_cache

import numpy as np

from timeline import ease


class Rail:
    def __init__(self, kind, points):
        p = np.asarray(points, dtype=float)
        if kind == "bezier":
            if len(p) < 4 or (len(p) - 1) % 3:
                raise ValueError("ベジェ軌道には3n+1個の制御点が必要です")
            a, b, c, d = p[:-1:3], p[1::3], p[2::3], p[3::3]
            self.coeffs = np.stack(
                (a, 3 * (b - a), 3 * (a - 2 * b + c), d - a + 3 * (b - c)), axis=1
            )
        else:
            if len(p) < 2 or np.any(np.linalg.norm(np.diff(p, axis=0), axis=1) < 1e-9):
                raise ValueError("Catmull-Romの隣接点には異なる座標が必要です")
            ext = np.vstack((2 * p[0] - p[1], p, 2 * p[-1] - p[-2]))
            a, b, c, d = ext[:-3], ext[1:-2], ext[2:-1], ext[3:]
            dt = np.sqrt(np.linalg.norm(np.diff(ext, axis=0), axis=1))[:, None]
            x, y, z = dt[:-2], dt[1:-1], dt[2:]
            m = y * ((b - a) / x - (c - a) / (x + y) + (c - b) / y)
            n = y * ((c - b) / y - (d - b) / (y + z) + (d - c) / z)
            self.coeffs = np.stack(
                (b, m, 3 * (c - b) - 2 * m - n, 2 * (b - c) + m + n), axis=1
            )
        self.params = np.linspace(0, len(self.coeffs), 128 * len(self.coeffs) + 1)
        samples = self.point(self.params)
        self.lengths = np.r_[
            0.0, np.cumsum(np.linalg.norm(np.diff(samples, axis=0), axis=1))
        ]
        if self.lengths[-1] < 1e-9:
            raise ValueError("軌道の長さがゼロです")

    def point(self, t):
        index = np.minimum(np.asarray(t).astype(int), len(self.coeffs) - 1)
        u = np.expand_dims(t - index, -1)
        a, b, c, d = np.moveaxis(self.coeffs[index], -2, 0)
        return a + u * (b + u * (c + u * d))

    def at(self, progress):
        return self.point(
            np.interp(progress * self.lengths[-1], self.lengths, self.params)
        )


@lru_cache(maxsize=64)
def rail(kind, points):
    return Rail(kind, points)


def _hash_u64(seed, ix):
    """整数演算のみの決定的ハッシュ。[-1, 1] の float を返す。"""
    x = (int(seed) ^ ((int(ix) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x = (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF
    return (x / 9223372036854775807.5) - 1.0


def _value_noise_1d(seed, x):
    """quintic 補間の 1D value noise。t の純関数でチャンク境界を持たない。"""
    i0 = math.floor(x)
    u = x - i0
    s = u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
    v0 = _hash_u64(seed, i0)
    v1 = _hash_u64(seed, i0 + 1)
    return v0 + (v1 - v0) * s


def _fbm_1d(seed, t, base_hz, octaves, lacunarity, gain):
    total = 0.0
    amp = 1.0
    norm = 0.0
    freq = base_hz
    for k in range(octaves):
        oct_seed = struct.unpack(
            "<Q", hashlib.blake2s(struct.pack("<QI", seed & 0xFFFFFFFFFFFFFFFF, k), digest_size=8).digest()
        )[0]
        total += amp * _value_noise_1d(oct_seed, t * freq)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm if norm > 0 else 0.0


def _axis_seed(scene_seed, camera_id, axis):
    payload = f"{int(scene_seed)}:{camera_id}:{axis}".encode("utf-8")
    return struct.unpack("<Q", hashlib.blake2s(payload, digest_size=8).digest())[0]


def follow(frame, start, end, radius, sample):
    if frame != int(frame):
        first = int(frame)
        fraction = frame - first
        return ((1-fraction) * follow(first, start, end, radius, sample)
                + fraction * follow(min(first+1, end-1), start, end, radius, sample))
    frame = int(frame)
    indices = range(max(start, frame - radius), min(end, frame + radius + 1))
    weights = [radius + 1 - abs(f - frame) for f in indices]
    return np.average([sample(f) for f in indices], axis=0, weights=weights)


def smooth_track_gaussian(frame, start, end, window_frames, sample):
    """カット境界クランプ付きの対称二項ガウス平滑追従（既定9-tap、位相遅れゼロ・決定論）。"""
    if frame != int(frame):
        first = int(frame)
        fraction = frame - first
        return (
            (1.0 - fraction) * smooth_track_gaussian(first, start, end, window_frames, sample)
            + fraction * smooth_track_gaussian(min(first + 1, end - 1), start, end, window_frames, sample)
        )
    frame = int(frame)
    n = max(1, int(window_frames))
    if n % 2 == 0:
        n += 1
    half = n // 2
    weights = [math.comb(n - 1, k) for k in range(n)]
    pts = [sample(min(max(frame + (k - half), start), max(start, end - 1))) for k in range(n)]
    return np.average(pts, axis=0, weights=weights)


def lens_mm_to_fov_deg(lens_mm, sensor_width_mm=36.0, aspect=16.0 / 9.0):
    """焦点距離 (mm) とセンサー幅 (mm) から垂直 FOV (度) を算出する。"""
    sensor_h = float(sensor_width_mm) / max(1e-6, float(aspect))
    return math.degrees(2.0 * math.atan(sensor_h / (2.0 * max(1e-6, float(lens_mm)))))


def follow_advanced(frame, start, end, total_frames, fps, spec, sample, eye=None):
    """有限窓の非対称指数減衰 FIR + 2段 FIR ソフトデッドゾーンによる決定論的遅れフォロー。

    戻り値は (anchor_vec, pan_speed_mps)。任意フレームのランダムアクセスで完全一致する。
    """
    if frame != int(frame):
        first = int(frame)
        fraction = frame - first
        hi_excl = total_frames if spec.get("prestart", "sample") == "sample" else end
        second = min(first + 1, max(start, hi_excl - 1))
        a0, s0 = follow_advanced(first, start, end, total_frames, fps, spec, sample, eye)
        a1, s1 = follow_advanced(second, start, end, total_frames, fps, spec, sample, eye)
        return (1.0 - fraction) * a0 + fraction * a1, (1.0 - fraction) * s0 + fraction * s1

    frame = int(frame)
    kernel = spec.get("kernel", "exp_causal")
    prestart = spec.get("prestart", "sample")
    lo_bound = 0 if prestart == "sample" else start

    if kernel == "triangle":
        radius = max(0, round(float(spec.get("windowSeconds", 0.1)) * fps))
        anchor = follow(frame, lo_bound, total_frames if prestart == "sample" else end, radius, sample)
        prev = sample(max(lo_bound, frame - 1))
        curr = sample(frame)
        return np.asarray(anchor, dtype=float), float(np.linalg.norm(curr - prev) * fps)

    lag_cfg = spec.get("lagSeconds", {"pan": 0.27, "tilt": 0.37})
    if isinstance(lag_cfg, (int, float)):
        lag_pan = lag_tilt = float(lag_cfg)
    else:
        lag_pan = float(lag_cfg.get("pan", 0.27))
        lag_tilt = float(lag_cfg.get("tilt", 0.37))
    win_frames = max(1, round(float(spec.get("windowSeconds", 0.8)) * fps))
    anchor_frames = max(win_frames, round(float(spec.get("anchorSeconds", 1.5)) * fps))

    # 過去窓のサンプルをキャッシュ（sample 側が lru_cache のため安価）
    hist_start = max(lo_bound, frame - anchor_frames)
    pts = np.asarray([sample(f) for f in range(hist_start, frame + 1)], dtype=float)
    ages = np.arange(len(pts) - 1, -1, -1, dtype=float)

    def exp_avg(tau_sec):
        tau = max(1e-3, tau_sec * fps)
        mask = ages <= win_frames
        w = np.exp(-ages[mask] / tau)
        return np.average(pts[mask], axis=0, weights=w)

    fast_pan = exp_avg(lag_pan)
    fast_tilt = exp_avg(lag_tilt)
    fast = np.array([fast_pan[0], fast_tilt[1], fast_pan[2]], dtype=float)
    slow = np.mean(pts, axis=0)

    deadzone_deg = float(spec.get("deadzoneDeg", 0.8))
    if deadzone_deg > 0.0:
        d = fast - slow
        if eye is not None:
            dist = max(0.25, float(np.linalg.norm(np.asarray(eye, dtype=float) - slow)))
        else:
            dist = 2.5
        r = dist * math.tan(math.radians(deadzone_deg))
        d2 = float(np.dot(d, d))
        aim = slow + d * (d2 / (d2 + r * r)) if (d2 + r * r) > 1e-18 else slow
    else:
        aim = fast

    # パン速度推定（直近0.15秒の水平移動速度）
    speed_span = min(len(pts) - 1, max(1, round(0.15 * fps)))
    if speed_span > 0:
        delta = pts[-1] - pts[-1 - speed_span]
        pan_speed = float(math.hypot(delta[0], delta[2]) * fps / speed_span)
    else:
        pan_speed = 0.0
    return aim, pan_speed


def apply_handheld(eye, target, fov, frame, fps, spec, *, camera_id="", scene_seed=0, rig="shoulder", pan_speed=0.0):
    """回転主体の決定的ハンディカメラ揺れを適用する。"""
    t = float(frame) / float(fps)
    base_hz = float(spec.get("baseHz", 0.35))
    octaves = int(spec.get("octaves", 3))
    lacunarity = float(spec.get("lacunarity", 2.6))
    gain = float(spec.get("gain", 0.5))
    rig_scale = 0.3 if rig == "tripod" else 1.0
    fov_scale = (float(fov) / 35.0) if spec.get("fovScale", True) else 1.0
    speed_scale = 1.0 + float(spec.get("panSpeedGain", 0.15)) * min(float(pan_speed), 3.0)
    rot_mult = rig_scale * fov_scale * speed_scale

    amp_deg = spec.get("amplitudeDeg", {"pan": 0.25, "tilt": 0.18, "roll": 0.08})
    pan_deg = float(amp_deg.get("pan", 0.25)) * rot_mult * _fbm_1d(
        _axis_seed(scene_seed, camera_id, "pan"), t, base_hz, octaves, lacunarity, gain
    )
    tilt_deg = float(amp_deg.get("tilt", 0.18)) * rot_mult * _fbm_1d(
        _axis_seed(scene_seed, camera_id, "tilt"), t, base_hz, octaves, lacunarity, gain
    )
    # 位置揺れ（tripod は位置固定）
    eye_out = np.asarray(eye, dtype=float).copy()
    target_out = np.asarray(target, dtype=float).copy()
    amp_m = 0.0 if rig == "tripod" else float(spec.get("amplitudeMeters", 0.004)) * speed_scale
    if amp_m > 0.0:
        for i, axis in enumerate(("px", "py", "pz")):
            eye_out[i] += amp_m * _fbm_1d(
                _axis_seed(scene_seed, camera_id, axis), t, base_hz * 0.9, octaves, lacunarity, gain
            )

    # カメラ基準基底でパン・チルト回転を target へ適用
    forward = target_out - eye_out
    dist = float(np.linalg.norm(forward))
    if dist > 1e-9:
        fwd = forward / dist
        world_up = np.array([0.0, 1.0, 0.0])
        right = np.cross(fwd, world_up)
        rn = float(np.linalg.norm(right))
        if rn > 1e-9:
            right /= rn
            up = np.cross(right, fwd)
            # ロール相当の微小対角揺れも水平・垂直へ混ぜる（look_basis は Y-up 固定のため）
            roll_deg = float(amp_deg.get("roll", 0.08)) * rot_mult * _fbm_1d(
                _axis_seed(scene_seed, camera_id, "roll"), t, base_hz * 0.8, octaves, lacunarity, gain
            )
            yaw = math.radians(pan_deg)
            pitch = math.radians(tilt_deg + 0.2 * roll_deg)
            rotated = fwd + math.tan(yaw) * right + math.tan(pitch) * up
            rotated /= max(1e-12, float(np.linalg.norm(rotated)))
            target_out = eye_out + rotated * dist
    return eye_out, target_out


def move(eye, target, fov, motion, t):
    kind = motion["type"]
    t = ease(motion.get("ease", "linear"), t)
    if kind in ("catmullRom", "bezier"):
        path = rail(kind, tuple(tuple(p) for p in motion["points"]))
        return path.at(t), target, fov
    offset = eye - target
    if kind == "orbit":
        theta = math.radians(motion["degrees"]) * t
        c, s = math.cos(theta), math.sin(theta)
        return (
            target
            + np.array(
                [
                    c * offset[0] + s * offset[2],
                    offset[1],
                    c * offset[2] - s * offset[0],
                ]
            ),
            target,
            fov,
        )
    if kind == "crane":
        lift = np.array([0.0, motion["meters"] * t, 0.0])
        return eye + lift, target, fov
    distance = np.linalg.norm(offset)
    new_distance = distance - motion["meters"] * t
    if min(distance, new_distance) < 1e-6:
        raise ValueError("ドリーが注視点を通過します")
    if kind == "dolly_zoom":
        fov = math.degrees(
            2 * math.atan(math.tan(math.radians(fov) / 2) * distance / new_distance)
        )
    return target + offset * (new_distance / distance), target, fov


def evaluate(camera, frame, start, end, anchor=None, beat=0.0, *, fps=30.0, camera_id="", scene_seed=0, pan_speed=0.0):
    cam = dict(camera)
    eye, target = np.asarray(cam["eye"], dtype=float), np.asarray(cam["target"], dtype=float)
    cam.pop("targetNode", None)
    cam.pop("targetBone", None)
    cam.pop("followRadius", None)
    cam.pop("follow", None)
    rig = cam.pop("rig", "shoulder")
    handheld = cam.pop("handheld", None)
    if anchor is not None:
        target = anchor + target
    fov = cam.get("fov", 45.0)
    if "lensMm" in cam:
        fov = lens_mm_to_fov_deg(
            cam["lensMm"],
            cam.get("sensorWidthMm", 36.0),
            cam.get("_aspect", 16.0 / 9.0),
        )
    motion = cam.pop("motion", None)
    if motion:
        eye, target, fov = move(
            eye, target, fov, motion, (frame - start) / max(1, end - start - 1)
        )
    shake = cam.pop("shake", None)
    if shake:
        def jitter(at):
            seed = struct.pack("<Qq", shake.get("seed", 0), at)
            return np.asarray(struct.unpack("<III", hashlib.blake2s(seed, digest_size=12).digest()))
        first = int(frame)
        fraction = frame-first
        bits = jitter(first)
        if fraction:
            bits = bits + fraction * (jitter(first+1)-bits)
        scale = shake["meters"]
        if "beatDecay" in shake:
            scale *= math.exp(-shake["beatDecay"] * (float(beat) % 1))
        eye = eye + (np.asarray(bits) / 2147483647.5 - 1) * scale
    if handheld is not None:
        eye, target = apply_handheld(
            eye,
            target,
            fov,
            frame,
            fps,
            handheld,
            camera_id=camera_id,
            scene_seed=scene_seed,
            rig=rig,
            pan_speed=pan_speed,
        )
    return cam | {"eye": eye, "target": target, "fov": fov}


def projected_bounds(points, mvp):
    clip = np.asarray(points) @ mvp[:, :3].T + mvp[:, 3]
    inside = np.all(clip[:, 3] > 0) and np.all(abs(clip[:, :3]) <= clip[:, 3, None])
    valid = clip[:, 3] > 0
    if not valid.any():
        return {"inside": False, "ndc": None}
    ndc = clip[valid, :2] / clip[valid, 3, None]
    return {
        "inside": bool(inside),
        "ndc": [*ndc.min(axis=0).tolist(), *ndc.max(axis=0).tolist()],
    }
