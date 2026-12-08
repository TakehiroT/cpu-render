"""反射平面ごとに鏡像バッファを用意し、描画コアへ渡す。"""

import ctypes as ct

import numpy as np

from scene_io import require
from volume import Fog

Vector = ct.c_double * 3
MAX_RIPPLES = 8


class RippleEvent(ct.Structure):
    _fields_ = [
        ("u", ct.c_float),
        ("v", ct.c_float),
        ("t0", ct.c_float),
        ("amplitude", ct.c_float),
        ("speed", ct.c_float),
        ("wavelength", ct.c_float),
        ("decay", ct.c_float),
        ("reserved", ct.c_float),
    ]


class Reflector(ct.Structure):
    _fields_ = [
        ("position", Vector),
        ("normal", Vector),
        ("tangent", Vector),
        ("bitangent", Vector),
        ("half_size", ct.c_double * 2),
        ("mirror_mvp", ct.c_double * 16),
        ("shadow_matrix", ct.c_float * 16),
        ("fog", ct.c_void_p),
        ("reflectivity", ct.c_float),
        ("roughness", ct.c_float),
        ("wetness", ct.c_float),
        ("puddle_coverage", ct.c_float),
        ("puddle_scale", ct.c_float),
        ("ripple_amplitude", ct.c_float),
        ("ripple_scale", ct.c_float),
        ("ripple_shift", ct.c_float),
        ("seed", ct.c_uint32),
        ("width", ct.c_int),
        ("height", ct.c_int),
        ("sharp", ct.c_void_p),
        ("glossy", ct.c_void_p),
        # ここから下は描画コアが導出する。
        ("active", ct.c_int),
        ("blurred", ct.c_void_p),
        ("plane", ct.c_double * 4),
        ("inv_w", ct.c_double * 4),
        ("depth_tolerance", ct.c_double),
        ("on_w", Vector),
        ("on_u", Vector),
        ("on_v", Vector),
        ("eye_u", ct.c_double),
        ("eye_v", ct.c_double),
        ("eye_h", ct.c_double),
        ("focal_px", ct.c_double),
        ("clip_t", Vector),
        ("clip_b", Vector),
        ("clip_n", Vector),
        # v2: 4層楕円3mm水たまり & リップルイベント拡張
        ("shape", ct.c_int),
        ("feather", ct.c_float),
        ("damp_width", ct.c_float),
        ("f0", ct.c_float),
        ("time", ct.c_float),
        ("num_ripples", ct.c_int),
        ("ripples", RippleEvent * MAX_RIPPLES),
    ]


def frame(spec):
    """法線・接線・従接線の正規直交基底を返す。接線は範囲の幅方向。"""
    normal = np.asarray(spec["normal"], dtype=float)
    normal = normal / np.linalg.norm(normal)
    if "tangent" in spec:
        guide = np.asarray(spec["tangent"], dtype=float)
    else:
        guide = np.array([0.0, 0.0, 1.0] if abs(normal[0]) > 0.9 else [1.0, 0.0, 0.0])
    tangent = guide - normal * (guide @ normal)
    tangent = tangent / np.linalg.norm(tangent)
    return normal, tangent, np.cross(normal, tangent)


def mirror_matrix(position, normal):
    """平面に関する鏡映。平面上の点は動かない。"""
    result = np.eye(4)
    result[:3, :3] -= 2 * np.outer(normal, normal)
    result[:3, 3] = 2 * (normal @ np.asarray(position, dtype=float)) * normal
    return result


def validate_reflectors(specs):
    for i, spec in enumerate(specs):
        path = f"$.reflectors[{i}]"
        normal = np.asarray(spec["normal"], dtype=float)
        require(np.linalg.norm(normal) > 1e-8, path + ".normal", "法線がゼロです")
        if "tangent" in spec:
            unit = normal / np.linalg.norm(normal)
            tangent = np.asarray(spec["tangent"], dtype=float)
            require(
                np.linalg.norm(tangent - unit * (tangent @ unit)) > 1e-8,
                path + ".tangent",
                "接線は法線と平行でない向きにしてください",
            )


_checked = False


def render_reflections(lib, params, specs, mvp, shadow_mvp, volume, shadows, time):
    """鏡像パスを描き、主パスが合成に使う反射面の配列を返す。

    戻り値は描画が終わるまで保持する。画面に入らない反射面は鏡像を描かない。
    """
    global _checked
    if not _checked:
        if lib.reflector_struct_size() != ct.sizeof(Reflector):
            raise RuntimeError("libraster.so と reflection.py の構造体が一致しません")
        _checked = True
    w, h = (params.out_width + 1) // 2, (params.out_height + 1) // 2
    array = (Reflector * len(specs))()
    keep = []  # 鏡像バッファと霧。描画コアは生ポインタで参照する
    for r, spec in zip(array, specs, strict=True):
        normal, tangent, bitangent = frame(spec)
        r.position[:] = spec["position"]
        r.normal[:] = normal
        r.tangent[:] = tangent
        r.bitangent[:] = bitangent
        r.half_size[:] = np.asarray(spec["size"], dtype=float) / 2
        mirror_mvp = mvp @ mirror_matrix(spec["position"], normal)
        r.mirror_mvp[:] = mirror_mvp.ravel()
        if shadow_mvp is not None:
            r.shadow_matrix[:] = (shadow_mvp @ np.linalg.inv(mirror_mvp)).ravel()
        if volume is not None:
            fog = Fog.compile(volume, mirror_mvp, shadows)
            fog.clip_normal[:] = normal
            fog.clip_distance = normal @ (np.asarray(spec["position"]) - np.asarray(fog.eye))
            keep.append(fog)
            r.fog = ct.addressof(fog)
        r.reflectivity = spec.get("reflectivity", 0.04)
        r.roughness = spec.get("roughness", 0.1)
        r.wetness = spec.get("wetness", 1.0)
        puddles = spec.get("puddles", {})
        r.puddle_coverage = puddles.get("coverage", 0.0)
        r.puddle_scale = puddles.get("scale", 1.0)
        r.seed = puddles.get("seed", 0)
        ripple = spec.get("ripple", {})
        r.ripple_amplitude = ripple.get("amplitude", 0.0)
        r.ripple_scale = ripple.get("scale", 0.25)
        # 流れの速さはm/s。ノイズ座標（波長単位）のずれに直す。
        r.ripple_shift = ripple.get("speed", 0.0) * time / r.ripple_scale
        r.shape = 1 if spec.get("shape") == "ellipse" else 0
        r.feather = float(spec.get("feather", 0.0))
        r.damp_width = float(spec.get("dampWidth", 0.0))
        r.f0 = float(spec.get("f0", 0.0))
        r.time = float(time)
        ripple_events = spec.get("rippleEvents", [])
        r.num_ripples = min(len(ripple_events), MAX_RIPPLES)
        for idx in range(r.num_ripples):
            ev = ripple_events[idx]
            r.ripples[idx].u = float(ev.get("u", 0.0))
            r.ripples[idx].v = float(ev.get("v", 0.0))
            r.ripples[idx].t0 = float(ev.get("t0", 0.0))
            r.ripples[idx].amplitude = float(ev.get("amplitude", 0.0))
            r.ripples[idx].speed = float(ev.get("speed", 0.8))
            r.ripples[idx].wavelength = float(ev.get("wavelength", 0.12))
            r.ripples[idx].decay = float(ev.get("decay", 1.5))
            r.ripples[idx].reserved = 0.0
        # 線形HDRのまま保持する。粗さがあるときだけ、ぼかした像の置き場も渡す。
        sharp = np.empty((h, w, 4), np.float32)
        keep.append(sharp)
        r.width, r.height = w, h
        r.sharp = sharp.ctypes.data
        if r.roughness > 0:
            glossy = np.empty((h, w, 4), np.float32)
            keep.append(glossy)
            r.glossy = glossy.ctypes.data
        if lib.render_reflection(ct.byref(params), ct.byref(r)) != 0:
            raise ValueError("描画コアへの頂点・三角形入力が不正です")
    return array, keep
