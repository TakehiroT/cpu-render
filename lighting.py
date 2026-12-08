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
AUTO_RIM_ID = "__auto_rim__"
TYPES = {"point": 0, "spot": 1, "tube": 2, "area": 3}
# 種類ごとの、キーフレームで動かせる値と既定値。
ANIMATED = {
    "point": {"position": [0, 0, 0]},
    "spot": {"position": [0, 0, 0], "target": [0, 0, 0]},
    "tube": {"start": [0, 0, 0], "end": [0, 0, 0]},
    "area": {"position": [0, 0, 0], "target": [0, 0, 0]},
}
FIXED = (
    "id",
    "type",
    "range",
    "innerConeAngle",
    "outerConeAngle",
    "shadowMap",
    "radius",
    "width",
    "height",
    "right",
    "up",
)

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
        ("right", Vector),
        ("up", Vector),
        ("width", ct.c_double),
        ("height", ct.c_double),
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
        if kind == "area":
            width = float(light.get("width", 1.0))
            height = float(light.get("height", 1.0))
            if not (math.isfinite(width) and width > 0 and math.isfinite(height) and height > 0):
                raise ValueError(f"ライト {light['id']} の width/height は正の有限値です")
            desc.width = width
            desc.height = height
            if "right" in light and "up" in light:
                right_v = unit(np.asarray(light["right"], dtype=float))
                up_v = unit(np.asarray(light["up"], dtype=float))
                dir_v = unit(np.cross(right_v, up_v))
            else:
                target_v = np.asarray(light.get("target", position + np.array([0.0, -1.0, 0.0])), dtype=float)
                dir_v = unit(target_v - position)
                up_ref = np.array([0.0, 0.0, 1.0] if abs(float(dir_v[1])) > 0.99 else [0.0, 1.0, 0.0])
                right_v = unit(np.cross(dir_v, up_ref))
                up_v = unit(np.cross(right_v, dir_v))
            desc.dir[:] = tuple(dir_v)
            desc.right[:] = tuple(right_v)
            desc.up[:] = tuple(up_v)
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


def validate_auto_rim(spec, node_names, existing_lights=()):
    """カメラ相対オートリムライト設定を検証する。"""
    require(isinstance(spec, dict), "$.autoRim", "autoRim はオブジェクトが必要です")
    inner = float(spec.get("innerConeAngle", 20.0))
    outer = float(spec.get("outerConeAngle", 50.0))
    require(
        inner < outer,
        "$.autoRim.innerConeAngle",
        "autoRim の内側の角度は外側より小さくしてください",
    )
    target_node = spec.get("targetNode")
    if target_node is not None:
        require(
            target_node in node_names,
            "$.autoRim.targetNode",
            f"autoRim の targetNode が見つかりません: {target_node}",
        )
    if spec.get("enabled", True):
        require(
            len(existing_lights) < MAX_LIGHTS,
            "$.lights",
            f"autoRim を含めるとライト上限({MAX_LIGHTS})を超えます",
        )
        require(
            all(lt.get("id") != AUTO_RIM_ID for lt in existing_lights),
            "$.lights",
            f"autoRim 有効時は予約ライト id ({AUTO_RIM_ID}) を使用できません",
        )


def build_auto_rim_light(spec, eye, target, focus_pos=None):
    """カメラ位置・対象位置から被写体背後のカメラ相対リムスポットライトを純関数で生成する。"""
    if not spec.get("enabled", True):
        return None
    intensity = float(spec.get("intensity", 1.8))
    require(math.isfinite(intensity) and intensity >= 0.0, "$.autoRim.intensity", "autoRim.intensity は 0 以上の有限値が必要です")
    if intensity <= 0.0:
        return None

    eye_v = np.asarray(eye, dtype=float)
    aim_base = np.asarray(focus_pos if focus_pos is not None else target, dtype=float)
    offset = np.asarray(spec.get("targetOffset", [0.0, 0.0, 0.0]), dtype=float)
    aim_v = aim_base + offset

    # targetNode 指定時も「カメラ -> 対象」を背後方向とし、非注視カットでも確実に被写体背後へ配置する
    view_vec = aim_v - eye_v
    v_norm = float(np.linalg.norm(view_vec))
    if v_norm < 1e-9:
        view_vec = np.asarray(target, dtype=float) - eye_v
        v_norm = float(np.linalg.norm(view_vec))
        if v_norm < 1e-9:
            return None
    fwd = view_vec / v_norm

    up_ref = np.array([0.0, 1.0, 0.0], dtype=float)
    if abs(float(np.dot(fwd, up_ref))) > 0.999:
        up_ref = np.array([0.0, 0.0, 1.0], dtype=float)
    right = unit(np.cross(fwd, up_ref))
    up = unit(np.cross(right, fwd))

    az = math.radians(float(spec.get("azimuth", 30.0)))
    el = math.radians(float(spec.get("elevation", 28.0)))
    horiz = math.cos(az) * fwd + math.sin(az) * right
    rim_dir = unit(math.cos(el) * horiz + math.sin(el) * up)

    dist = float(spec.get("distance", 3.5))
    require(math.isfinite(dist) and dist >= 0.2, "$.autoRim.distance", "autoRim.distance は 0.2 以上の有限値が必要です")
    pos = aim_v + dist * rim_dir
    inner = float(spec.get("innerConeAngle", 20.0))
    outer = float(spec.get("outerConeAngle", 50.0))
    require(
        math.isfinite(inner) and math.isfinite(outer) and 0.0 <= inner < outer <= 89.0,
        "$.autoRim.innerConeAngle",
        "autoRim の内側の角度は外側より小さく (0 <= inner < outer <= 89) 指定してください",
    )
    rng = float(spec.get("range", dist * 4.0))
    require(math.isfinite(rng) and rng >= 0.0, "$.autoRim.range", "autoRim.range は 0 以上の有限値が必要です")
    color = [float(c) for c in spec.get("color", [0.85, 0.92, 1.0])]
    require(
        len(color) == 3 and all(math.isfinite(c) and c >= 0.0 for c in color),
        "$.autoRim.color",
        "autoRim.color は 0 以上の有限 3 要素配列が必要です",
    )
    return {
        "id": AUTO_RIM_ID,
        "type": "spot",
        "position": pos.tolist(),
        "target": aim_v.tolist(),
        "color": color,
        "intensity": intensity,
        "range": rng,
        "innerConeAngle": inner,
        "outerConeAngle": outer,
    }
