"""ワールド座標の霧と有限な光束をCPU描画コアに渡す。"""

import ctypes as ct
from dataclasses import dataclass

import numpy as np

from scene_io import require

Vector = ct.c_double * 3


class Shaft(ct.Structure):
    _fields_ = (
        [(k, Vector) for k in ("start", "axis", "radiance")]
        + [(k, ct.c_double) for k in ("length", "radius", "surface")]
        + [
            ("shadow_u", Vector),
            ("shadow_v", Vector),
            ("grid_size", ct.c_int),
            ("layers", ct.c_int),
            ("map_size", ct.c_int),
            ("first_blocker", ct.c_double),
            ("coverage", ct.POINTER(ct.c_float)),
            ("depth", ct.POINTER(ct.c_float)),
        ]
    )


@dataclass
class ShaftShadow:
    u: np.ndarray
    v: np.ndarray
    first: float
    depth: np.ndarray
    coverage: np.ndarray

    @classmethod
    def from_depth(cls, basis, depth, length, radius):
        from render import get_lib

        # 深度マップの各サンプルは最初の遮蔽物の奥から寄与する。
        # 4×4サンプルの面積率を奥行き別に累積し、描画時は三線形補間する。
        depth_c = np.ascontiguousarray(depth, np.float32)
        if depth_c.ndim != 2 or depth_c.shape[0] != depth_c.shape[1]:
            raise ValueError("光束の深度マップは正方形で指定してください")
        size = len(depth_c)
        if size < 8 or size > 16384 or size % 4:
            raise ValueError("光束の深度マップの一辺は8〜16384の4の倍数です")
        n = size // 4
        layers = min(129, max(33, int(np.ceil(length / 0.04)) + 1))
        grid = np.empty((layers, n, n), dtype=np.float32)
        first = ct.c_double(0.0)
        ok = get_lib().build_shaft_coverage(
            depth_c.ctypes.data,
            size,
            float(length),
            layers,
            grid.ctypes.data,
            ct.byref(first),
        )
        if not ok:
            return None
        return cls(
            basis[0] * n / (2 * radius),
            -basis[1] * n / (2 * radius),
            float(first.value),
            depth_c,
            grid,
        )


class Fog(ct.Structure):
    _fields_ = [
        (k, Vector)
        for k in ("low", "high", "color", "eye", "ray_x", "ray_y", "ray_center")
    ] + [
        ("density", ct.c_double),
        ("depth_scale", ct.c_double),
        ("depth_bias", ct.c_double),
        ("count", ct.c_int),
        ("shafts", ct.POINTER(Shaft)),
        ("clip_normal", Vector),
        ("clip_distance", ct.c_double),
    ]

    @classmethod
    def compile(cls, spec, mvp, shadows=()):
        inv = np.linalg.inv(mvp)
        eye = inv[:3, 2] / inv[3, 2]
        # クリップw=1における視線。NDC深度から世界座標の距離を復元する。
        rays = inv[:3] - np.outer(eye, inv[3])
        shafts = []
        for i, item in enumerate(spec.get("shafts", [])):
            delta = np.subtract(item["end"], item["start"])
            length = float(np.linalg.norm(delta))
            shaft = Shaft(
                tuple(item["start"]),
                tuple(delta / length),
                tuple(item["radiance"]),
                length,
                item["radius"],
                item.get("surfaceStrength", 0),
            )
            shadow = shadows[i] if shadows else None
            if shadow is not None:
                shaft.shadow_u[:] = shadow.u
                shaft.shadow_v[:] = shadow.v
                shaft.layers, shaft.grid_size, _ = shadow.coverage.shape
                shaft.map_size = len(shadow.depth)
                shaft.first_blocker = shadow.first
                shaft.depth = shadow.depth.ctypes.data_as(ct.POINTER(ct.c_float))
                shaft.coverage = shadow.coverage.ctypes.data_as(ct.POINTER(ct.c_float))
            shafts.append(shaft)
        result = cls(
            *map(tuple, spec["bounds"]),
            tuple(spec["color"]),
            tuple(eye),
            *[tuple(rays[:, i]) for i in (0, 1, 3)],
            spec["density"],
            inv[3, 2],
            inv[3, 3],
            len(shafts),
            (Shaft * len(shafts))(*shafts),
        )
        result.shadow_buffers = shadows
        return result


def validate_volume(spec):
    low, high = spec["bounds"]
    require(
        np.all(np.less(low, high)),
        "$.volume.bounds",
        "霧の範囲は各軸で上限を下限より大きくしてください",
    )
    for i, shaft in enumerate(spec.get("shafts", [])):
        require(
            np.linalg.norm(np.subtract(shaft["end"], shaft["start"])) > 1e-8,
            f"$.volume.shafts[{i}]",
            "光束の始点と終点を離してください",
        )
