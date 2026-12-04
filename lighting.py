"""シーンの追加ライト（point / spot / tube）を検査し、CPU描画コアへ渡す。"""

import ctypes as ct
import math

import numpy as np

from animation import unit
from scene_io import require

MAX_LIGHTS = 64
MAX_SHADOW_SPOTS = 2
SHADOW_NEAR = 0.05
SHADOW_MAX_OUTER = 80
TYPES = {"point": 0, "spot": 1, "tube": 2}
# 種類ごとの、キーフレームで動かせる値と既定値。
ANIMATED = {
    "point": {"position": [0, 0, 0]},
    "spot": {"position": [0, 0, 0], "target": [0, 0, 0]},
    "tube": {"start": [0, 0, 0], "end": [0, 0, 0]},
}
FIXED = ("id", "type", "range", "innerConeAngle", "outerConeAngle", "shadowMap", "radius")

Vector = ct.c_double * 3


class LightDesc(ct.Structure):
    _fields_ = [
        ("type", ct.c_int32),
        ("shadow_size", ct.c_int32),
        ("color", ct.c_float * 3),
        ("reserved", ct.c_float),
        ("pos", Vector),
        ("end", Vector),
        ("dir", Vector),
        ("range", ct.c_double),
        ("radius", ct.c_double),
        ("cos_inner", ct.c_double),
        ("cos_outer", ct.c_double),
        ("shadow_mvp", ct.c_double * 16),
        ("shadow_near", ct.c_double),
        ("shadow_far", ct.c_double),
        ("shadow_tan", ct.c_double),
        ("shadow", ct.c_void_p),
    ]


class SpotShadowJob(ct.Structure):
    _fields_ = [
        ("size", ct.c_int),
        ("mvp", ct.c_double * 16),
        ("out_depth", ct.c_void_p),
    ]


def defaults(spec):
    return {"color": [1, 1, 1], "intensity": 1.0} | ANIMATED[spec["type"]]


def fixed(spec):
    return {k: spec[k] for k in FIXED if k in spec}


def validate_lights(lights):
    """キーフレームに依らない条件を調べ、id順の(元の位置, 記述)を返す。"""
    require(len(lights) <= MAX_LIGHTS, "$.lights", f"ライトは{MAX_LIGHTS}灯までです")
    ids = [spec["id"] for spec in lights]
    require(len(set(ids)) == len(ids), "$.lights", "ライトのidが重複しています")
    shadows = 0
    for i, spec in enumerate(lights):
        path = f"$.lights[{i}]"
        if spec["type"] != "spot":
            continue
        inner = spec.get("innerConeAngle", 0)
        outer = spec.get("outerConeAngle", 45)
        require(
            inner < outer,
            path + ".innerConeAngle",
            "内側の角度は外側より小さくしてください",
        )
        if spec.get("shadowMap", 0):
            shadows += 1
            require(
                spec.get("range", 0) > SHADOW_NEAR,
                path + ".range",
                f"影を落とすスポットには{SHADOW_NEAR}より大きいrangeが必要です",
            )
            require(
                outer <= SHADOW_MAX_OUTER,
                path + ".outerConeAngle",
                f"影を落とすスポットの外側の角度は{SHADOW_MAX_OUTER}度までです",
            )
    require(
        shadows <= MAX_SHADOW_SPOTS,
        "$.lights",
        f"影を落とすスポットは{MAX_SHADOW_SPOTS}灯までです",
    )
    # 加算順をJSONの記述順から切り離すため、idの文字コード順に固定する。
    return sorted(enumerate(lights), key=lambda item: item[1]["id"])


def pack_lights(lights, look_basis):
    """id順のコマ別ライトを描画コアの配列にし、スポット影の描画ジョブを添えて返す。"""
    from render import get_lib

    lib = get_lib()
    if lib.light_desc_size() != ct.sizeof(LightDesc) or lib.max_lights() != MAX_LIGHTS:
        raise RuntimeError("libraster.so とライト記述子の定義が一致しません")
    if len(lights) > MAX_LIGHTS:
        raise ValueError(f"ライトは{MAX_LIGHTS}灯までです")
    descs = (LightDesc * len(lights))()
    depths = []
    for desc, light in zip(descs, lights, strict=True):
        kind = light["type"]
        desc.type = TYPES[kind]
        color = np.asarray(light["color"], dtype=float) * light["intensity"]
        if not (np.isfinite(color).all() and (color >= 0).all()):
            raise ValueError(f"ライト {light['id']} の色と強度は0以上の有限値です")
        desc.color[:] = tuple(color)
        desc.range = light.get("range", 0)
        if kind == "tube":
            start = np.asarray(light["start"], dtype=float)
            end = np.asarray(light["end"], dtype=float)
            if not np.linalg.norm(end - start) > 1e-9:
                raise ValueError(f"ライト {light['id']} の始点と終点が同じです")
            desc.pos[:] = tuple(start)
            desc.end[:] = tuple(end)
            desc.radius = light["radius"]
            continue
        position = np.asarray(light["position"], dtype=float)
        desc.pos[:] = tuple(position)
        if kind == "point":
            continue
        try:
            direction = unit(np.asarray(light["target"], dtype=float) - position)
        except ValueError as e:
            raise ValueError(f"ライト {light['id']} の位置と照らす先が同じです") from e
        outer = light.get("outerConeAngle", 45)
        desc.dir[:] = tuple(direction)
        desc.cos_inner = math.cos(math.radians(light.get("innerConeAngle", 0)))
        desc.cos_outer = math.cos(math.radians(outer))
        size = light.get("shadowMap", 0)
        if not size:
            continue
        # 円錐の外周まで収まる透視投影。画角は外側の角度に2度の余白を足す。
        tan = math.tan(math.radians(outer + 2))
        near, far = SHADOW_NEAR, float(light["range"])
        view = np.eye(4)
        view[:3, :3] = look_basis(-direction)
        view[:3, 3] = -view[:3, :3] @ position
        proj = np.array(
            [
                [1 / tan, 0, 0, 0],
                [0, 1 / tan, 0, 0],
                [0, 0, -(far + near) / (far - near), -2 * near * far / (far - near)],
                [0, 0, -1, 0],
            ]
        )
        mvp = np.ascontiguousarray(proj @ view, np.float64)
        depth = np.empty((size, size), np.float32)
        desc.shadow_size = size
        desc.shadow_mvp[:] = mvp.ravel()
        desc.shadow_near, desc.shadow_far, desc.shadow_tan = near, far, tan
        desc.shadow = depth.ctypes.data
        depths.append((size, mvp, depth))
    if len(depths) > MAX_SHADOW_SPOTS:
        raise ValueError(f"影を落とすスポットは{MAX_SHADOW_SPOTS}灯までです")
    jobs = (SpotShadowJob * len(depths))()
    for job, (size, mvp, depth) in zip(jobs, depths, strict=True):
        job.size = size
        job.mvp[:] = mvp.ravel()
        job.out_depth = depth.ctypes.data
    # 深度バッファは描画が終わるまで呼び出し側が保持する。
    return descs, jobs, depths
