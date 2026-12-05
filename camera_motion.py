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


def evaluate(camera, frame, start, end, anchor=None, beat=0.0):
    cam = dict(camera)
    eye, target = np.asarray(cam["eye"]), np.asarray(cam["target"])
    cam.pop("targetNode", None)
    cam.pop("targetBone", None)
    cam.pop("followRadius", None)
    if anchor is not None:
        target = anchor + target
    fov = cam["fov"]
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
