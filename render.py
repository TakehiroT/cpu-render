"""CPUラスタライザでローカルのGLBまたはVRMをPNGに描画する。"""

import argparse
import ctypes as ct
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

import mtoon
from gltf import Model


class Texture(ct.Structure):
    _fields_ = [
        ("pixels", ct.c_void_p),
        ("width", ct.c_int),
        ("height", ct.c_int),
        ("wrap_s", ct.c_int),
        ("wrap_t", ct.c_int),
        ("transformed", ct.c_int), ("uv_matrix", ct.c_float * 6),
        ("face_uv", ct.c_void_p),
        ("scale", ct.c_float * 2), ("angle", ct.c_float),
        ("mips", ct.c_void_p), ("mip_count", ct.c_int), ("filter_taps", ct.c_int),
    ]


class FaceLook(ct.Structure):
    _fields_ = [("center", ct.c_float * 3), ("basis", ct.c_float * 9),
                ("radius", ct.c_float * 3), ("normal_strength", ct.c_float),
                ("highlight_strength", ct.c_float), ("highlight_size", ct.c_float),
                ("role", ct.c_int), ("hair_depth", ct.c_void_p),
                ("hair_width", ct.c_int), ("hair_height", ct.c_int),
                ("shadow_offset", ct.c_float), ("shadow_softness", ct.c_float),
                ("shadow_opacity", ct.c_float), ("shadow_color", ct.c_float * 3),
                ("eye_other", ct.c_float * 3)]


class ToonStyle(ct.Structure):
    _fields_ = [
        ("role", ct.c_int),
        ("key", ct.c_float * 3), ("rim", ct.c_float * 3),
        ("gi_flatten", ct.c_float), ("specular", ct.c_float),
        ("roughness", ct.c_float), ("sdf", ct.c_float),
        ("iris_depth", ct.c_float), ("scatter", ct.c_float),
        ("fade", ct.c_float), ("spec_aa", ct.c_float),
        ("hair_reflection", ct.c_float), ("skin_transmission", ct.c_float),
    ]


class LightMap(ct.Structure):
    _fields_ = [
        ("pixels", ct.c_void_p), ("size", ct.c_int), ("axis", ct.c_int),
        ("offset", ct.c_float * 2), ("scale", ct.c_float * 2), ("gain", ct.c_float),
    ]


class Material(ct.Structure):
    _fields_ = [
        ("base", Texture),
        ("emission", Texture),
        ("shade", Texture),
        ("base_factor", ct.c_float * 4),
        ("emission_factor", ct.c_float * 3),
        ("shade_factor", ct.c_float * 3),
        ("shift", ct.c_float),
        ("toony", ct.c_float),
        ("cutoff", ct.c_float),
        ("mode", ct.c_int),
        ("double_sided", ct.c_int),
        *((name, Texture) for name in ("normal", "shift_tex", "matcap", "rim_tex", "outline_tex", "uv_mask")),
        ("normal_scale", ct.c_float), ("shift_tex_scale", ct.c_float),
        ("matcap_factor", ct.c_float * 3), ("rim_color", ct.c_float * 3),
        ("rim_mix", ct.c_float), ("rim_power", ct.c_float), ("rim_lift", ct.c_float),
        ("outline_color", ct.c_float * 3), ("outline_mix", ct.c_float),
        ("outline_width", ct.c_float), ("outline_mode", ct.c_int),
        ("uv_scroll", ct.c_float * 2), ("uv_rotation", ct.c_float),
        ("z_write", ct.c_int), ("queue", ct.c_int), ("has_face_uv", ct.c_int), ("mipmapped", ct.c_int),
        ("metal_rough", Texture), ("occlusion", Texture), ("occlusion_strength", ct.c_float), ("metallic", ct.c_float), ("roughness", ct.c_float), ("pbr", ct.c_int),
        ("face", FaceLook),
        ("layer_order", ct.c_int),
        ("depth_bias", ct.c_float),
        ("ao_receive", ct.c_float),
        ("anisotropy", ct.c_float),
        ("style", ct.POINTER(ToonStyle)), ("lightmap", ct.POINTER(LightMap)),
    ]


class Target(ct.Structure):
    _fields_ = [
        ("width", ct.c_int),
        ("height", ct.c_int),
        ("rgb", ct.c_void_p),
        ("depth", ct.c_void_p),
        ("ids", ct.c_void_p),
        ("light", ct.c_float * 3),
        ("light_color", ct.c_float * 3),
        ("ambient", ct.c_float),
        ("diffuse", ct.c_float),
        ("shadow", ct.c_void_p),
        ("shadow_size", ct.c_int),
        ("shadow_matrix", ct.c_float * 16),
        ("shadow_bias", ct.c_float),
        ("probe", ct.c_int),
        ("fog", ct.c_void_p),
        ("toon", ct.c_void_p),
        ("ao_capsules", ct.c_void_p),
        ("num_ao_capsules", ct.c_int),
        ("ao_strength", ct.c_float), ("softness", ct.c_float),
    ]


class BatchDesc(ct.Structure):
    _fields_ = [
        ("pos", ct.c_void_p),
        ("normal", ct.c_void_p),
        ("uv", ct.c_void_p),
        ("color", ct.c_void_p),
        ("indices", ct.c_void_p),
        ("n_verts", ct.c_int),
        ("n_tris", ct.c_int),
        ("first_id", ct.c_int),
        ("owner_idx", ct.c_int),
        ("mirrored", ct.c_int),
        ("mat", ct.POINTER(Material)),
        ("tangent", ct.c_void_p),
        ("uv_time", ct.c_float),
        ("normal_uv", ct.c_void_p),
        ("outline_normal", ct.c_void_p),
        ("outline_width", ct.c_void_p),
        ("source_vertices", ct.c_void_p),
        ("source_count", ct.c_int),
        ("source_group", ct.c_int),
    ]


class SurfaceBind(ct.Structure):
    _fields_ = [
        ("tri", ct.c_uint32),
        ("w0", ct.c_float),
        ("w1", ct.c_float),
        ("w2", ct.c_float),
        ("d", ct.c_float),
    ]


class CapsuleCollider(ct.Structure):
    _fields_ = [
        ("a", ct.c_double * 3),
        ("b", ct.c_double * 3),
        ("r", ct.c_double),
    ]


class ClothEdge(ct.Structure):
    _fields_ = [
        ("a", ct.c_uint32),
        ("b", ct.c_uint32),
        ("rest_len", ct.c_double),
    ]


class PostPixelOp(ct.Structure):
    _fields_ = [
        ("kind", ct.c_int32),
        ("i0", ct.c_int32),
        ("u0", ct.c_uint32),
        ("u1", ct.c_uint32),
        ("f0", ct.c_float),
        ("f1", ct.c_float),
        ("p0", ct.c_void_p),
        ("p1", ct.c_void_p),
        ("p2", ct.c_void_p),
    ]


class SceneRenderParams(ct.Structure):
    _fields_ = [
        ("out_width", ct.c_int),
        ("out_height", ct.c_int),
        ("ss", ct.c_int),
        ("background", ct.c_float * 3),
        ("light", ct.c_float * 3),
        ("light_color", ct.c_float * 3),
        ("ambient", ct.c_float),
        ("diffuse", ct.c_float),
        ("shadow", ct.c_void_p),
        ("shadow_size", ct.c_int),
        ("shadow_matrix", ct.c_float * 16),
        ("shadow_bias", ct.c_float),
        ("fog", ct.c_void_p),
        ("mvp", ct.c_double * 16),
        ("batches", ct.POINTER(BatchDesc)),
        ("num_batches", ct.c_int),
        ("num_owners", ct.c_int),
        ("do_blend", ct.c_int),
        ("probe_owner_idx", ct.c_int),
        ("out_rgb_u8", ct.c_void_p),
        ("out_owner_vis", ct.c_void_p),
        ("out_probe_hit", ct.c_void_p),
        ("out_full_depth", ct.c_void_p),
        ("out_full_ids", ct.c_void_p),
        ("out_full_rgb", ct.c_void_p),
        ("out_hdr", ct.c_void_p),
        ("karis", ct.c_int),
        ("lights", ct.c_void_p),
        ("num_lights", ct.c_int),
        ("reflectors", ct.c_void_p),
        ("num_reflectors", ct.c_int),
        ("out_depth", ct.c_void_p),
        ("environment", ct.c_void_p), ("environment_strength", ct.c_float), ("aov", ct.c_void_p),
        ("pixel_shading", ct.c_int),
        ("diffuse_albedo", ct.c_int),
        ("ao_capsules", ct.c_void_p),
        ("num_ao_capsules", ct.c_int),
        ("ao_strength", ct.c_float),
        ("scissor", ct.c_int * 4), ("softness", ct.c_float), ("spec_aa", ct.c_float),
        ("layer_exposure", ct.c_void_p),
    ]


class PlaceJob(ct.Structure):
    _fields_ = [
        ("n_verts", ct.c_int),
        ("identity_linear", ct.c_int),
        ("in_pos", ct.c_void_p),
        ("in_normal", ct.c_void_p),
        ("world", ct.c_void_p),
        ("inv_linear", ct.c_void_p),
        ("out_pos", ct.c_void_p),
        ("out_normal", ct.c_void_p),
    ]


class ShaftShadowJob(ct.Structure):
    _fields_ = [
        ("size", ct.c_int),
        ("layers", ct.c_int),
        ("length", ct.c_double),
        ("mvp", ct.c_double * 16),
        ("out_depth", ct.c_void_p),
        ("out_coverage", ct.c_void_p),
        ("out_first_blocker", ct.POINTER(ct.c_double)),
        ("out_has_blocker", ct.POINTER(ct.c_int)),
    ]


_LIB = None
_LIB_SHA256 = None
_LIB_LOAD_ERROR = None
_ORIG_CDLL = ct.CDLL


class VolumeCone(ct.Structure):
    _fields_ = [
        ("origin", ct.c_float * 3),
        ("dir", ct.c_float * 3),
        ("color", ct.c_float * 3),
        ("length", ct.c_float),
        ("tan_half", ct.c_float),
        ("intensity", ct.c_float),
        ("edge_softness", ct.c_float),
        ("axial_decay", ct.c_float),
        ("steps", ct.c_int32),
    ]


class CurlSmoke(ct.Structure):
    _fields_ = [
        ("box_min", ct.c_float * 3),
        ("box_max", ct.c_float * 3),
        ("color", ct.c_float * 3),
        ("rim_color", ct.c_float * 3),
        ("density", ct.c_float),
        ("scale", ct.c_float),
        ("speed", ct.c_float),
        ("time", ct.c_float),
        ("layer_weight", ct.c_float),
        ("octaves", ct.c_int32),
        ("steps", ct.c_int32),
        ("seed", ct.c_uint32),
    ]


def loaded_lib_sha256():
    """現在プロセスにロード済みの libraster.so のロード時 SHA-256 を返す。"""
    get_lib()
    return _LIB_SHA256


def load_native_lib(cdll=None):
    """ネイティブライブラリを共有ローダー＋指紋照合付きで返す（テストのCDLLモックも尊重）。"""
    if cdll is not None and cdll is not _ORIG_CDLL:
        return cdll(str(Path(__file__).with_name("libraster.so").resolve()))
    lib, _ = verify_loaded_lib()
    return lib


def verify_loaded_lib():
    """ロード済み libraster.so の指紋とディスク上のバイナリを照合し、一致すれば lib と指紋を返す。"""
    import hashlib

    lib = get_lib()
    lib_path = Path(__file__).with_name("libraster.so").resolve()
    with lib_path.open("rb") as fp:
        disk_sha = hashlib.file_digest(fp, "sha256").hexdigest()
    if disk_sha != _LIB_SHA256:
        raise RuntimeError(
            "ロード済みの libraster.so とディスク上の実装が一致しません。"
            "プロセスを再起動してください"
        )
    return lib, _LIB_SHA256


def get_lib():
    global _LIB, _LIB_SHA256, _LIB_LOAD_ERROR
    if _LIB_LOAD_ERROR is not None:
        raise RuntimeError(_LIB_LOAD_ERROR)
    if _LIB is None:
        import hashlib

        lib_path = Path(__file__).with_name("libraster.so").resolve()
        with lib_path.open("rb") as fp:
            sha_before = hashlib.file_digest(fp, "sha256").hexdigest()
        lib = ct.CDLL(str(lib_path))
        with lib_path.open("rb") as fp:
            sha_after = hashlib.file_digest(fp, "sha256").hexdigest()
        if sha_before != sha_after:
            _LIB_LOAD_ERROR = (
                "libraster.so の読み込み中にバイナリが更新されました。"
                "プロセスを再起動してください"
            )
            raise RuntimeError(_LIB_LOAD_ERROR)
        _LIB_SHA256 = sha_before
        lib.scene_params_layout_matches.argtypes = [ct.c_size_t] * 11
        lib.scene_params_layout_matches.restype = ct.c_int
        if not lib.scene_params_layout_matches(ct.sizeof(SceneRenderParams),
                                               SceneRenderParams.out_hdr.offset,
                                               SceneRenderParams.karis.offset, ct.sizeof(Material),
                                               ct.sizeof(Target), ct.sizeof(BatchDesc),
                                               SceneRenderParams.out_depth.offset, SceneRenderParams.environment.offset,
                                               Material.mipmapped.offset, Material.metal_rough.offset,
                                               SceneRenderParams.layer_exposure.offset):
            raise RuntimeError("描画パラメータの ABI が一致しません。make で再ビルドしてください")
        lib.generate_tangents.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_void_p]
        lib.generate_tangents.restype = ct.c_int
        lib.post_encode.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int,
                                    ct.c_int, ct.c_uint32, ct.c_uint32]
        lib.post_encode.restype = None
        lib.post_tone.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_float, ct.c_int]
        lib.post_tone.restype = None
        ptr, integer, scalar = ct.c_void_p, ct.c_int, ct.c_float
        lib.post_dof.argtypes = [ptr, ptr, integer, integer, scalar, scalar, scalar]
        lib.post_dof.restype = integer
        lib.post_dof_ex.argtypes = [
            ptr, ptr, integer, integer, scalar, scalar, scalar,
            integer, integer, scalar,
        ]
        lib.post_dof_ex.restype = integer
        lib.post_gtao.argtypes = [
            ptr, ptr, integer, integer, ptr, scalar, scalar, scalar, ptr, integer,
        ]
        lib.post_gtao.restype = integer
        lib.post_bloom.argtypes = [ptr, integer, integer, scalar, scalar, scalar]
        lib.post_bloom.restype = integer
        lib.meshopt_decode_buffer_view.argtypes = [
            ptr, ct.c_size_t, ct.c_size_t, ptr, ct.c_size_t, integer, integer,
        ]
        lib.meshopt_decode_buffer_view.restype = integer
        lib.post_volume_v3.argtypes = [
            ptr, ptr, integer, integer, ptr, ptr,
            ct.POINTER(VolumeCone), integer, ct.POINTER(CurlSmoke), integer,
        ]
        lib.post_volume_v3.restype = integer
        lib.post_flare.argtypes = [
            ptr, integer, integer,
            scalar, scalar, scalar, scalar, scalar, scalar, scalar,
            scalar, scalar, scalar, integer,
        ]
        lib.post_flare.restype = integer
        lib.post_lut.argtypes = [ptr, integer, integer, ptr, integer, ptr, ptr]
        lib.post_lut.restype = None
        lib.post_grade.argtypes = [ptr, integer, integer, ptr, ptr, ptr, scalar]
        lib.post_grade.restype = None
        lib.post_lens.argtypes = [ptr, integer, integer, ptr, scalar, scalar, scalar,
                                  ct.c_uint32, ct.c_uint32]
        lib.post_lens.restype = None
        lib.post_pixel_chain.argtypes = [
            ptr, ptr, integer, integer, ct.POINTER(PostPixelOp), integer,
            integer, integer, ct.c_uint32, ct.c_uint32,
        ]
        lib.post_pixel_chain.restype = None
        lib.draw.argtypes = [
            ct.POINTER(Target),
            ct.POINTER(Material),
            ct.c_void_p,
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_int,
        ]
        lib.draw.restype = None
        lib.fog_opaque.argtypes = [ct.POINTER(Target)]
        lib.fog_opaque.restype = None
        lib.render_depth_tiled.argtypes = [
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
            ct.POINTER(BatchDesc),
            ct.c_int,
            ct.c_void_p,
        ]
        lib.render_depth_tiled.restype = ct.c_int
        lib.render_scene_tiled.argtypes = [ct.POINTER(SceneRenderParams)]
        lib.render_scene_tiled.restype = ct.c_int
        lib.resolve_rgb.argtypes = [
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
        ]
        lib.resolve_rgb.restype = None
        lib.build_shaft_coverage.argtypes = [
            ct.c_void_p,
            ct.c_int,
            ct.c_double,
            ct.c_int,
            ct.c_void_p,
            ct.POINTER(ct.c_double),
        ]
        lib.build_shaft_coverage.restype = ct.c_int
        lib.compute_projected_bounds.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
        ]
        lib.compute_projected_bounds.restype = None
        lib.place_batch.argtypes = [ct.POINTER(PlaceJob), ct.c_int]
        lib.place_batch.restype = None
        lib.render_shaft_shadows_batch.argtypes = [
            ct.POINTER(BatchDesc),
            ct.c_int,
            ct.POINTER(ShaftShadowJob),
            ct.c_int,
        ]
        lib.render_shaft_shadows_batch.restype = ct.c_int
        lib.render_all_shadows.argtypes = [
            ct.POINTER(BatchDesc),
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.POINTER(ShaftShadowJob),
            ct.c_int,
        ]
        lib.render_all_shadows.restype = ct.c_int
        lib.render_shadows_with_spots.argtypes = [
            ct.POINTER(BatchDesc),
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.POINTER(ShaftShadowJob),
            ct.c_int,
            ct.c_void_p,
            ct.c_int,
        ]
        lib.render_shadows_with_spots.restype = ct.c_int
        lib.write_png_fast.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_int, ct.c_int]
        lib.write_png_fast.restype = ct.c_int
        lib.zlib_compress_fast.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.c_void_p,
            ct.c_size_t,
            ct.POINTER(ct.c_size_t),
        ]
        lib.zlib_compress_fast.restype = ct.c_int
        lib.audit_rgb_frame.argtypes = [
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_float,
            ct.c_float,
            ct.c_void_p,
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
        ]
        lib.audit_rgb_frame.restype = ct.c_int
        lib.audit_edge_rms.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.POINTER(ct.c_double),
        ]
        lib.audit_edge_rms.restype = ct.c_int
        lib.light_desc_size.restype = ct.c_int
        lib.max_lights.restype = ct.c_int
        lib.scene_params_size.restype = ct.c_int
        if lib.scene_params_size() != ct.sizeof(SceneRenderParams):
            raise RuntimeError("libraster.so と描画パラメータの定義が一致しません")
        lib.reflector_struct_size.argtypes = []
        lib.reflector_struct_size.restype = ct.c_int
        lib.render_reflection.argtypes = [ct.POINTER(SceneRenderParams), ct.c_void_p]
        lib.render_reflection.restype = ct.c_int
        lib.apply_surface_bind.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.POINTER(SurfaceBind), ct.c_int,
        ]
        lib.apply_surface_bind.restype = None
        lib.capsule_collider_size.argtypes = []
        lib.capsule_collider_size.restype = ct.c_int
        lib.cloth_edge_size.argtypes = []
        lib.cloth_edge_size.restype = ct.c_int
        lib.cloth_xpbd_step.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.POINTER(ClothEdge), ct.c_int, ct.c_int,
            ct.POINTER(CapsuleCollider), ct.c_int,
            ct.c_double, ct.c_double, ct.c_double,
            ct.c_double, ct.c_double, ct.c_double, ct.c_int,
        ]
        lib.cloth_xpbd_step.restype = ct.c_int
        lib.pbr_map_struct_size.argtypes = []
        lib.pbr_map_struct_size.restype = ct.c_int
        from ibl import IblMap
        if lib.pbr_map_struct_size() != ct.sizeof(IblMap):
            raise RuntimeError("環境マップのABIが一致しません")
        from v4 import bind_native
        bind_native(lib)
        lib.pbr_toksvig_roughness.argtypes = [ct.c_float, ct.c_float]
        lib.pbr_toksvig_roughness.restype = ct.c_float
        _LIB = lib
    return _LIB


def validate_dimensions(width, height, samples):
    if min(width, height, samples) < 1 or max(width, height) * samples > 16384:
        raise ValueError("サンプリング後の描画解像度の各辺は1〜16384です")


def save_png(path, rgb):
    arr = np.ascontiguousarray(rgb, np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("PNGにはRGBの3チャンネルが必要です")
    h, w = arr.shape[:2]
    if get_lib().write_png_fast(str(path).encode(), arr.ctypes.data, w, h) != 0:
        raise OSError(f"PNGの書き出しに失敗しました: {path}")


def compress_zlib_fast(raw):
    import zlib

    buf = np.frombuffer(raw, np.uint8)
    n = len(buf)
    if n < 131072:
        return zlib.compress(raw, 1)
    cap = n + n // 1000 + 128
    out = np.empty(cap, np.uint8)
    out_len = ct.c_size_t(0)
    rc = get_lib().zlib_compress_fast(
        buf.ctypes.data, n, out.ctypes.data, cap, ct.byref(out_len)
    )
    if rc == 0:
        return out[: out_len.value].tobytes()
    return zlib.compress(raw, 1)


def material(model, source, *, allow_blend=False, full_mtoon=False, mipmapped=False, physical=False, pbr_mtoon=False, legacy_mtoon=False, mip_cache=None, filter_taps=1):
    pbr = source.get("pbrMetallicRoughness", {})
    ext = source.get("extensions", {})
    toon = ext.get("VRMC_materials_mtoon", {})
    keep = []

    def texture(info, *, color=True):
        if info is None:
            return Texture(None, 0, 0, 10497, 10497)
        transform = None
        if full_mtoon and mtoon.EXTENSION in ext:
            transform = info.get("extensions", {}).get("KHR_texture_transform")
            if transform is not None:
                info = dict(info, texCoord=transform.get("texCoord", info.get("texCoord", 0)),
                            extensions={k:v for k,v in info.get("extensions", {}).items() if k != "KHR_texture_transform"})
        if full_mtoon and mtoon.EXTENSION in ext:
            # 座標セットはプリミティブ側、KHR変換はサンプラー側で適用する。
            info = dict(info, texCoord=0)
        pixels, s, t = model.texture(info)
        if pixels is None:
            return Texture(None, 0, 0, s, t)
        keep.append(pixels)
        h, w = pixels.shape[:2]
        result = Texture(pixels.ctypes.data, w, h, s, t)
        if mipmapped and max(w,h)>1:
            from mipmap import levels
            chain, descriptors = (levels(pixels, color) if mip_cache is None else mip_cache.get(pixels, color))
            result.filter_taps = filter_taps
            keep.extend([chain,descriptors])
            result.mips = ct.addressof(descriptors)
            result.mip_count = len(chain)
        result.scale[:] = (1, 1)
        if transform:
            x, y = transform.get("offset", (0, 0))
            sx, sy = transform.get("scale", (1, 1))
            angle = transform.get("rotation", 0)
            c, sn = math.cos(angle), math.sin(angle)
            result.uv_matrix[:] = (sx*c, -sy*sn, x, sx*sn, sy*c, y)
            result.scale[:] = (sx, sy)
            result.angle = angle
            result.transformed = 1
        return result

    alpha = source.get("alphaMode", "OPAQUE")
    if alpha not in ("OPAQUE", "MASK") and not (alpha == "BLEND" and allow_blend):
        raise ValueError("半透明合成は未対応です")
    strength = ext.get("KHR_materials_emissive_strength", {}).get(
        "emissiveStrength", 1.0
    )
    mat = Material(
        texture(pbr.get("baseColorTexture")),
        texture(source.get("emissiveTexture")),
        texture(toon.get("shadeMultiplyTexture")),
        tuple(pbr.get("baseColorFactor", [1] * 4)),
        tuple(strength * np.array(source.get("emissiveFactor", [0] * 3))),
        tuple(toon.get("shadeColorFactor", [0] * 3)),
        toon.get("shadingShiftFactor", 0),
        toon.get("shadingToonyFactor", 0.9),
        source.get("alphaCutoff", 0.5)
        if alpha == "MASK"
        else (-2 if alpha == "BLEND" else -1),
        2 if "VRMC_materials_mtoon" in ext else int("KHR_materials_unlit" in ext),
        int(source.get("doubleSided", False)),
    )
    is_toon = mtoon.EXTENSION in ext or legacy_mtoon
    use_pbr = physical and (pbr_mtoon if is_toon else "KHR_materials_unlit" not in ext)
    if use_pbr:
        mat.mode = 0
        mat.pbr = 1
        mat.metallic = pbr.get("metallicFactor", 1.)
        mat.roughness = pbr.get("roughnessFactor", 1.)
        mat.metal_rough = texture(pbr.get("metallicRoughnessTexture"), color=False)
        mat.occlusion = texture(source.get("occlusionTexture"), color=False)
        mat.occlusion_strength = source.get("occlusionTexture",{}).get("strength",1)
        mat.normal = texture(source.get("normalTexture"), color=False)
        mat.normal_scale = source.get("normalTexture",{}).get("scale",1)
    elif full_mtoon and mtoon.EXTENSION in ext:
        mat.mode = 3
        mat.normal = texture(source.get("normalTexture"), color=False)
        mat.normal_scale = source.get("normalTexture", {}).get("scale", 1)
        mat.shift_tex = texture(toon.get("shadingShiftTexture"), color=False)
        mat.shift_tex_scale = toon.get("shadingShiftTexture", {}).get("scale", 1)
        mat.matcap = texture(toon.get("matcapTexture"))
        mat.matcap_factor[:] = toon.get("matcapFactor", (1, 1, 1))
        mat.rim_tex = texture(toon.get("rimMultiplyTexture"))
        mat.rim_color[:] = toon.get("parametricRimColorFactor", (0, 0, 0))
        mat.rim_mix = toon.get("rimLightingMixFactor", 1)
        mat.rim_power = toon.get("parametricRimFresnelPowerFactor", 5)
        mat.rim_lift = toon.get("parametricRimLiftFactor", 0)
        mat.outline_mode = mtoon.OUTLINE_MODES[toon.get("outlineWidthMode", "none")]
        mat.outline_color[:] = toon.get("outlineColorFactor", (0, 0, 0))
        mat.outline_mix = toon.get("outlineLightingMixFactor", 1)
        mat.outline_width = toon.get("outlineWidthFactor", 0)
        mat.outline_tex = texture(toon.get("outlineWidthMultiplyTexture"), color=False)
        mat.uv_mask = texture(toon.get("uvAnimationMaskTexture"), color=False)
        mat.uv_scroll[:] = [toon.get("uvAnimationScroll" + axis + "SpeedFactor", 0) for axis in "XY"]
        mat.uv_rotation = toon.get("uvAnimationRotationSpeedFactor", 0)
        mat.z_write = bool(toon.get("transparentWithZWrite", False))
        mat.queue = (0 if mat.z_write else 19) + int(toon.get("renderQueueOffsetNumber", 0))
    # v2 extras.cpuRender マテリアルメタデータ（layerOrder, depthBias, aoReceive, anisotropy）
    cpu_render = (source.get("extras") or {}).get("cpuRender")
    if isinstance(cpu_render, dict):
        mat.layer_order = int(cpu_render.get("layerOrder", 0))
        mat.depth_bias = float(cpu_render.get("depthBias", 0.0))
        mat.ao_receive = float(cpu_render.get("aoReceive", 0.0))
        mat.anisotropy = float(cpu_render.get("anisotropy", 0.0))
    # ctypesには生ポインタを渡すため、ネイティブ呼び出しの間は画像を所有する。
    mat.mipmapped = bool(mipmapped)
    mat.images = keep
    return mat


class Raster:
    def __init__(self, w, h, *, depth_only=False):
        if min(w, h) < 1 or max(w, h) > 16384:
            raise ValueError("描画解像度の各辺は1〜16384です")
        self.depth = np.full((h, w), np.inf, np.float32)
        self.rgb = self.ids = None
        if not depth_only:
            self.rgb = np.empty((h, w, 3), np.float32)
            self.rgb[:] = [0.038, 0.054, 0.082]
            self.ids = np.full((h, w), -1, np.int32)
        self.target = Target(
            w,
            h,
            None if depth_only else self.rgb.ctypes.data,
            self.depth.ctypes.data,
            None if depth_only else self.ids.ctypes.data,
        )
        self.target.light[:] = (-0.38, 0.60, 0.704)
        self.target.light_color[:] = (1, 1, 1)
        self.target.ambient = 0.45
        self.target.diffuse = 0.55
        self.lib = get_lib()

    def draw(self, clip, normals, uv, colors, indices, mat, first_id=0, mirrored=False):
        vertices = np.ascontiguousarray(
            np.column_stack((clip, uv, normals, colors)), np.float32
        )
        indices = np.ascontiguousarray(indices, np.uint32)
        if (
            vertices.shape[1] != 13
            or indices.ndim != 2
            or indices.shape[1] != 3
            or not np.isfinite(vertices).all()
            or (indices.size and indices.max() >= len(vertices))
        ):
            raise ValueError("描画コアへの頂点・三角形入力が不正です")
        self.lib.draw(
            ct.byref(self.target),
            ct.byref(mat),
            vertices.ctypes.data,
            indices.ctypes.data,
            len(indices),
            first_id,
            int(mirrored),
        )


def camera(points, target, aspect, yaw, face, *, vertical_span=None):
    forward = np.array(
        [math.sin(math.radians(yaw)), 0.015, math.cos(math.radians(yaw))]
    )
    forward /= np.linalg.norm(forward)
    right = np.cross([0, 1, 0], forward)
    right /= np.linalg.norm(right)
    basis = np.array([right, np.cross(forward, right), forward])
    coords = (points - target) @ basis.T
    tan_y = math.tan(math.radians(24) / 2)
    if face or vertical_span is not None:
        distance = (0.49 if vertical_span is None else vertical_span) / (2 * tan_y)
    else:
        fit = np.maximum(
            abs(coords[:, 0]) / (tan_y * aspect), abs(coords[:, 1]) / tan_y
        )
        distance = float(np.max(coords[:, 2] + 1.10 * fit))
    depths = distance - coords[:, 2]
    near = max(0.01, float(depths.min()) * 0.8)
    far = max(near + 0.01, float(depths.max()) * 1.2)
    view = np.eye(4)
    view[:3, :3] = basis
    view[:3, 3] = -basis @ (target + distance * forward)
    proj = np.array(
        [
            [1 / (tan_y * aspect), 0, 0, 0],
            [0, 1 / tan_y, 0, 0],
            [0, 0, -(far + near) / (far - near), -2 * near * far / (far - near)],
            [0, 0, -1, 0],
        ]
    )
    return proj @ view


def resolve(raster, ss):
    if ss < 1 or raster.target.height % ss or raster.target.width % ss:
        raise ValueError("描画バッファの各辺はサンプリング倍率の倍数で指定してください")
    height, width = raster.target.height // ss, raster.target.width // ss
    out = np.empty((height, width, 3), np.uint8)
    get_lib().resolve_rgb(
        raster.rgb.ctypes.data, width, height, ss, out.ctypes.data
    )
    return out


def run(args):
    start = perf_counter()
    validate_dimensions(args.width, args.height, args.samples)
    if args.out.suffix.lower() != ".png" or (
        args.buffers and args.buffers.suffix.lower() != ".npz"
    ):
        raise ValueError("画像はPNG、バッファはNPZを指定してください")
    model = Model(args.model)
    model.preload_images()
    batches = list(model.primitives())
    points = np.concatenate([b[0] for b in batches])
    target = (points.min(axis=0) + points.max(axis=0)) / 2
    if args.face:
        rig = (
            model.doc.get("extensions", {})
            .get("VRMC_vrm", {})
            .get("humanoid", {})
            .get("humanBones", {})
        )
        if "head" not in rig:
            raise ValueError("顔寄りにはVRM 1.0のheadボーンが必要です")
        target = model.world[rig["head"]["node"]][:3, 3].copy()
        target[1] += 0.075
    mvp = camera(points, target, args.width / args.height, args.yaw, args.face)
    ss = args.samples
    mat_cache = {}
    descs = (BatchDesc * len(batches))()
    keep = []
    count = 0
    for idx, (pos, normal, uv, col, ids, mat_id, _, mirror) in enumerate(batches):
        if mat_id not in mat_cache:
            src = model.doc["materials"][mat_id] if mat_id is not None else {}
            mat_cache[mat_id] = material(model, src)
        mat = mat_cache[mat_id]
        pos_c = np.ascontiguousarray(pos, np.float64)
        nrm_c = np.ascontiguousarray(normal, np.float64)
        uv_c = np.ascontiguousarray(uv, np.float32)
        col_c = np.ascontiguousarray(col, np.float32)
        ids_c = np.ascontiguousarray(ids, np.uint32)
        keep.extend((pos_c, nrm_c, uv_c, col_c, ids_c))
        d = descs[idx]
        d.pos = pos_c.ctypes.data
        d.normal = nrm_c.ctypes.data
        d.uv = uv_c.ctypes.data
        d.color = col_c.ctypes.data
        d.indices = ids_c.ctypes.data
        d.n_verts = len(pos_c)
        d.n_tris = len(ids_c)
        d.first_id = count
        d.owner_idx = 0
        d.mirrored = int(mirror)
        d.mat = ct.pointer(mat)
        count += len(ids_c)

    rgb = np.empty((args.height, args.width, 3), np.uint8)
    full_ids = np.empty((args.height * ss, args.width * ss), np.int32)
    full_depth = (
        np.empty((args.height * ss, args.width * ss), np.float32)
        if args.buffers
        else None
    )
    params = SceneRenderParams()
    params.out_width = args.width
    params.out_height = args.height
    params.ss = ss
    params.background[:] = (0.038, 0.054, 0.082)
    params.light[:] = (-0.38, 0.60, 0.704)
    params.light_color[:] = (1.0, 1.0, 1.0)
    params.ambient = 0.45
    params.diffuse = 0.55
    params.mvp[:] = np.ascontiguousarray(mvp, np.float64).ravel()
    params.batches = descs
    params.num_batches = len(batches)
    params.num_owners = 1
    params.do_blend = 0
    params.probe_owner_idx = -1
    params.out_rgb_u8 = rgb.ctypes.data
    params.out_full_ids = full_ids.ctypes.data
    params.out_full_depth = full_depth.ctypes.data if full_depth is not None else 0
    if get_lib().render_scene_tiled(ct.byref(params)) != 0:
        raise ValueError("描画コアへの頂点・三角形入力が不正です")
    hit = full_ids >= 0
    if not np.any(hit):
        raise ValueError("描画範囲に三角形がありません")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_png(args.out, rgb)
    if args.buffers:
        args.buffers.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.buffers, triangle_id=full_ids, ndc_depth=full_depth
        )
    return {
        "model": args.model.name,
        "resolution": [args.width, args.height],
        "samples_per_pixel": ss**2,
        "mesh_nodes": len({b[6] for b in batches}),
        "primitives": len(batches),
        "triangles": count,
        "visible_triangle_ids": len(np.unique(full_ids[hit])),
        "covered_samples": int(hit.sum()),
        "seconds": round(perf_counter() - start, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1000)
    parser.add_argument("--height", type=int, default=1100)
    parser.add_argument(
        "--samples",
        type=int,
        choices=[1, 2, 3, 4],
        default=2,
        help="一辺のサブサンプル数",
    )
    parser.add_argument("--yaw", type=float, default=4)
    parser.add_argument("--face", action="store_true")
    parser.add_argument(
        "--buffers", type=Path, help="サブサンプルごとの三角形IDとNDC深度をNPZに保存"
    )
    args = parser.parse_args()
    print(json.dumps(run(args), ensure_ascii=False))
