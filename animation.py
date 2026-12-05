"""時刻を直接指定してTRS・モーフ・埋め込みアニメーションを評価する。"""

import math

import numpy as np

from gltf import local_matrix


def unit(value):
    length = np.linalg.norm(value)
    if not np.isfinite(length) or length < 1e-12:
        raise ValueError("長さゼロの回転または方向です")
    return value / length


def quaternion(basis):
    """最も大きい成分から求めることで180度付近でも桁落ちを避ける（xyzw）。"""
    d = np.diag(basis)
    trace = sum(d)
    if trace > 0:
        w = math.sqrt(1 + trace) * 0.5
        return np.array(
            [
                basis[2, 1] - basis[1, 2],
                basis[0, 2] - basis[2, 0],
                basis[1, 0] - basis[0, 1],
                4 * w * w,
            ]
        ) / (4 * w)
    i = int(np.argmax(d))
    j, k = (i + 1) % 3, (i + 2) % 3
    v = math.sqrt(max(0.0, 1 + d[i] - d[j] - d[k])) * 0.5
    q = np.empty(4)
    q[i], q[j], q[k], q[3] = (
        v,
        (basis[j, i] + basis[i, j]) / (4 * v),
        (basis[k, i] + basis[i, k]) / (4 * v),
        (basis[k, j] - basis[j, k]) / (4 * v),
    )
    return q


def slerp(a, b, t):
    ax, ay, az, aw = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    na = math.sqrt(ax * ax + ay * ay + az * az + aw * aw)
    if not math.isfinite(na) or na < 1e-12:
        raise ValueError("長さゼロの回転または方向です")
    ax /= na; ay /= na; az /= na; aw /= na
    bx, by, bz, bw = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    nb = math.sqrt(bx * bx + by * by + bz * bz + bw * bw)
    if not math.isfinite(nb) or nb < 1e-12:
        raise ValueError("長さゼロの回転または方向です")
    bx /= nb; by /= nb; bz /= nb; bw /= nb
    cosine = ax * bx + ay * by + az * bz + aw * bw
    if cosine < 0.0:
        cosine = -cosine
        bx, by, bz, bw = -bx, -by, -bz, -bw
    tf = float(t)
    if cosine > 0.9995:
        rx = ax + tf * (bx - ax)
        ry = ay + tf * (by - ay)
        rz = az + tf * (bz - az)
        rw = aw + tf * (bw - aw)
        nr = math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw)
        if not math.isfinite(nr) or nr < 1e-12:
            raise ValueError("長さゼロの回転または方向です")
        return np.array((rx / nr, ry / nr, rz / nr, rw / nr), dtype=np.float64)
    if cosine > 1.0:
        cosine = 1.0
    elif cosine < -1.0:
        cosine = -1.0
    angle = math.acos(cosine)
    inv_sin = 1.0 / math.sin(angle)
    wa = math.sin((1.0 - tf) * angle) * inv_sin
    wb = math.sin(tf * angle) * inv_sin
    return np.array(
        (wa * ax + wb * bx, wa * ay + wb * by, wa * az + wb * bz, wa * aw + wb * bw),
        dtype=np.float64,
    )


class Track:
    def __init__(self, times, values, mode="LINEAR", rotation=False):
        self.times = np.asarray(times, dtype=float).reshape(-1)
        self.mode, self.rotation = mode, rotation
        if (
            not len(self.times)
            or not np.isfinite(self.times).all()
            or np.any(np.diff(self.times) <= 0)
        ):
            raise ValueError("キー時刻は有限かつ昇順で指定してください")
        if mode not in ("LINEAR", "STEP", "CUBICSPLINE"):
            raise ValueError(f"未知の補間方式 {mode}")
        if mode == "CUBICSPLINE" and len(self.times) < 2:
            raise ValueError("三次補間には2キー以上が必要です")
        self.values = np.asarray(values, dtype=float).reshape(
            len(self.times), 3 if mode == "CUBICSPLINE" else 1, -1
        )
        if not np.isfinite(self.values).all():
            raise ValueError("キー値は有限値で指定してください")
        if rotation and np.any(
            np.linalg.norm(self.values[:, self.middle], axis=1) < 1e-10
        ):
            raise ValueError("ゼロのクォータニオンです")

    @property
    def middle(self):
        return int(self.mode == "CUBICSPLINE")

    def at(self, t):
        j = int(np.searchsorted(self.times, t, side="right"))
        i = max(0, j - 1)
        a = self.values[i, self.middle]
        if not j or j == len(self.times) or self.mode == "STEP":
            return unit(a) if self.rotation else a
        duration = self.times[j] - self.times[i]
        u = (t - self.times[i]) / duration
        b = self.values[j, self.middle]
        if self.mode == "CUBICSPLINE":
            value = (
                (2 * u**3 - 3 * u**2 + 1) * a
                + (u**3 - 2 * u**2 + u) * duration * self.values[i, 2]
                + (-2 * u**3 + 3 * u**2) * b
                + (u**3 - u**2) * duration * self.values[j, 0]
            )
            return unit(value) if self.rotation else value
        return slerp(a, b, u) if self.rotation else (1 - u) * a + u * b


class Animation:
    def __init__(self, model, name):
        choices = [a for a in model.doc.get("animations", []) if a.get("name") == name]
        if len(choices) != 1:
            raise ValueError(f"アニメーション名が一意に見つかりません: {name}")
        animation = choices[0]
        self.nodes = model.doc["nodes"]
        self.order = list(model.world)
        self.parents = {
            child: i for i in self.order for child in self.nodes[i].get("children", [])
        }
        self.locals = {i: local_matrix(self.nodes[i]) for i in self.order}
        self.channels = {}
        self.duration = 0.0
        for channel in animation["channels"]:
            if "node" not in channel["target"]:
                continue
            i, path = channel["target"]["node"], channel["target"]["path"]
            sampler = animation["samplers"][channel["sampler"]]
            if (
                path not in ("weights", "rotation", "translation", "scale")
                or (i, path) in self.channels
            ):
                raise ValueError(f"不正なアニメーションチャンネル {i}/{path}")
            if "matrix" in self.nodes[i] and path != "weights":
                raise ValueError("matrixノードのTRSアニメーションは無効です")
            track = Track(
                model.accessor(sampler["input"]),
                model.accessor(sampler["output"]),
                sampler.get("interpolation", "LINEAR"),
                path == "rotation",
            )
            width = {"translation": 3, "scale": 3, "rotation": 4}.get(path)
            if path == "weights":
                mesh = model.doc["meshes"][self.nodes[i]["mesh"]]
                width = len(mesh["primitives"][0].get("targets", []))
            if track.values.shape[-1] != width:
                raise ValueError(f"チャンネル幅が不正です: {i}/{path}")
            self.channels[i, path] = track
            self.duration = max(self.duration, track.times[-1])

    def at(self, time):
        overrides = {}
        weights = {}
        for (i, path), track in self.channels.items():
            if path == "weights":
                weights[i] = track.at(time)
            else:
                overrides.setdefault(i, {})[path] = track.at(time)
        worlds = {}
        for i in self.order:
            mat = (
                local_matrix(self.nodes[i] | overrides[i])
                if i in overrides
                else self.locals[i]
            )
            worlds[i] = worlds[self.parents[i]] @ mat if i in self.parents else mat
        return worlds, weights
