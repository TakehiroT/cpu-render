"""静止面で一度拡散反射した動的ライトをプローブの球面調和係数へ加える。"""

import ctypes as ct

import numpy as np

from animation import unit
from gi_probe import (
    _CUBE_FACES,
    _face_camera_matrix,
    _face_directions,
    _texel_solid_angles,
)
from ibl import IblMap, sh_basis
from lighting import pack_lights
from render import get_lib
from scene_draw import capture_opaque, look_basis


def combine_probes(maps):
    if len(maps) == 1:
        return maps[0]
    # 子には単体の記述子を保持する。複数プローブの参照を再帰的にたどらせない。
    array = (IblMap * len(maps))(*maps)
    root = IblMap.from_buffer_copy(maps[0])
    root.probes = ct.addressof(array)
    root.probe_count = len(maps)
    root._neighbors = array, maps
    return root


def surface_samples(batches, eye, size):
    # 視線方向、テクセルの立体角、余弦ローブの畳み込みは光源が動いても変わらない。
    omega = _texel_solid_angles(size)
    convolution = np.array([1, *([2 / 3] * 3), *([1 / 4] * 5)])
    # 放射輝度への変換の 1/π と余弦ローブ係数の π は相殺。金属と非照明材質は遮蔽だけに使う。
    points, normals, colors, weights = [], [], [], []
    for _, forward, up in _CUBE_FACES:
        mvp = _face_camera_matrix(eye, forward, up, 0.015, 150.0)
        pixels, _ = capture_opaque(batches, mvp, size, size, 1, diffuse_albedo=True)
        if pixels is None:
            raise ValueError("動的間接光の反射面を取得できません")
        valid = np.any(pixels["albedo"] > 0, axis=-1)
        rays = _face_directions(size, forward, up)[valid]
        # AOV の depth は視線方向の距離ではなく、カメラ前軸への投影長。
        distance = pixels["depth"][valid] / (rays @ forward)
        points.append(eye + rays * distance[:, None])
        normals.append(pixels["normal"][valid])
        colors.append(pixels["albedo"][valid])
        weights.append(sh_basis(rays) * omega[valid, None] * convolution)
    return tuple(
        np.ascontiguousarray(np.concatenate(a), np.float64) for a in (points, normals, colors, weights)
    )


class Bounce:
    def __init__(self, opaque, maps, size, fixed_lights, animated_sun, strength):
        self.maps = maps
        self.fixed_lights = fixed_lights
        self.animated_sun = animated_sun
        self.strength = strength
        self.samples = [
            surface_samples(opaque, np.asarray(m.probe_pos, dtype=float), min(size, 16)) for m in maps
        ]

    def evaluate(self, light):
        # 直接光のシャドウマップはこの後に生成する。拡散反射の入射側は遮蔽なしの近似。
        moving = [
            {**src, "shadowMap": 0}
            for src in light.get("lights", [])
            if src["id"] not in self.fixed_lights and src["intensity"] > 0
        ]
        if not moving and not self.animated_sun:
            return None
        descs, _, _ = pack_lights(moving, look_basis)
        lib = get_lib()
        result = []
        for base, (points, normals, colors, weights) in zip(self.maps, self.samples, strict=True):
            energy = np.zeros(points.shape, np.float32)
            if moving and len(points):
                error = lib.v4_bounce_lights(
                    ct.addressof(descs),
                    len(descs),
                    points.ctypes.data,
                    normals.ctypes.data,
                    len(points),
                    energy.ctypes.data,
                )
                if error:
                    raise ValueError("動的間接光の光源が不正です")
            if self.animated_sun:
                cosine = np.maximum(0, normals @ unit(np.asarray(light["direction"], dtype=float)))
                energy += cosine[:, None] * light["diffuse"] * light["color"] + light["ambient"]
            # 直列・並列・逆順とも同じ結果になるよう、ベイクの SH とミップ列は変更しない。
            sh = np.asarray(base._keep[0] + self.strength * (weights.T @ (colors * energy)), dtype=np.float32)
            updated = IblMap.from_buffer_copy(base)
            updated.sh = sh.ctypes.data
            updated._keep = sh, base
            result.append(updated)
        return combine_probes(result)
