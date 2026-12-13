"""静的建築セットのSH9間接光(GI)と視差補正ボックス反射プローブを決定論的にベイクする。"""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np

import ibl
from animation import unit
from scene_draw import draw_scene
from scene_output import staged_outputs

PROBE_VERSION = b"CRGIP01\0"

# OpenGL / cpu-render 右手座標系でのキューブマップ6面定義:
# (名前, 前方ベクトル forward, 上ベクトル up)
# カメラ基底: right = cross(forward, up), back = -forward
# 画素 (x, y) の視線: forward + nx * right + ny * up
# ここで nx = 2*(x+0.5)/S - 1, ny = 1 - 2*(y+0.5)/S
_CUBE_FACES: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...] = (
    ("+X", (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ("-X", (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ("+Y", (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
    ("-Y", (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    ("+Z", (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    ("-Z", (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
)


def _face_camera_matrix(
    eye: np.ndarray,
    forward: tuple[float, float, float],
    up: tuple[float, float, float],
    near: float,
    far: float,
) -> np.ndarray:
    """90度正方形FOVのキューブ面カメラのMVP行列を返す。"""
    fwd = unit(np.asarray(forward, dtype=np.float64))
    up_v = unit(np.asarray(up, dtype=np.float64))
    right = unit(np.cross(fwd, up_v))
    true_up = np.cross(right, fwd)
    back = -fwd
    basis = np.array([right, true_up, back], dtype=np.float64)
    view = np.eye(4, dtype=np.float64)
    view[:3, :3] = basis
    view[:3, 3] = -basis @ eye
    proj = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -(far + near) / (far - near), -2.0 * near * far / (far - near)],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    return proj @ view


def _texel_solid_angles(face_size: int) -> np.ndarray:
    """キューブ面の各テクセルの厳密な解析立体角 (face_size, face_size) を返す。"""
    edges = np.linspace(-1.0, 1.0, face_size + 1, dtype=np.float64)
    u0 = edges[:-1][None, :]
    u1 = edges[1:][None, :]
    v0 = edges[:-1][:, None]
    v1 = edges[1:][:, None]

    def _area(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.arctan2(x * y, np.sqrt(x * x + y * y + 1.0))

    return _area(u1, v1) - _area(u0, v1) - _area(u1, v0) + _area(u0, v0)


def _face_directions(face_size: int, forward: tuple[float, float, float], up: tuple[float, float, float]) -> np.ndarray:
    """キューブ面の各画素中心の正規化ワールド方向 (face_size, face_size, 3) を返す。"""
    fwd = unit(np.asarray(forward, dtype=np.float64))
    up_v = unit(np.asarray(up, dtype=np.float64))
    right = unit(np.cross(fwd, up_v))
    true_up = np.cross(right, fwd)
    axis = (np.arange(face_size, dtype=np.float64) + 0.5) / face_size
    nx = 2.0 * axis - 1.0
    ny = 1.0 - 2.0 * axis
    gx, gy = np.meshgrid(nx, ny)
    dirs = (
        fwd[None, None, :]
        + gx[:, :, None] * right[None, None, :]
        + gy[:, :, None] * true_up[None, None, :]
    )
    return dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)


def integrate_cubemap_sh9(faces: list[np.ndarray]) -> np.ndarray:
    """6面キューブマップ (+X,-X,+Y,-Y,+Z,-Z) からL2球面調和(SH9)拡散放射照度係数を積分する。

    Returns:
        shape (9, 3) の float32 配列（pbr::Map.sh 互換、コサインローブ重み適用済み）。
    """
    if len(faces) != 6:
        raise ValueError("キューブマップは6面必要です")
    face_size = int(faces[0].shape[0])
    if any(f.shape != (face_size, face_size, 3) for f in faces):
        raise ValueError("全キューブ面は同じ正方形RGB形状 (S, S, 3) である必要があります")
    omega = _texel_solid_angles(face_size)
    sh = np.zeros((9, 3), dtype=np.float64)
    for img, (_, fwd, up) in zip(faces, _CUBE_FACES):
        dirs = _face_directions(face_size, fwd, up)
        basis = ibl.sh_basis(dirs)
        sh += np.einsum("yxk,yxc,yx->kc", basis, np.asarray(img, dtype=np.float64), omega)
    # Ramamoorthi & Hanrahan (2001) コサインローブ係数 (ibl.py と完全一致)
    sh *= np.array([np.pi, *([2.0 * np.pi / 3.0] * 3), *([np.pi / 4.0] * 5)])[:, None]
    return np.ascontiguousarray(sh, dtype=np.float32)


def evaluate_sh9(sh: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """SH9係数 (9, 3) を法線ベクトル群 (..., 3) で評価して拡散放射照度を返す。"""
    n = np.asarray(normals, dtype=np.float64)
    n = n / np.maximum(1e-12, np.linalg.norm(n, axis=-1, keepdims=True))
    return ibl.sh_basis(n) @ np.asarray(sh, dtype=np.float64)


def sample_cubemap(faces: list[np.ndarray], dirs: np.ndarray) -> np.ndarray:
    """正規化方向ベクトル群 (..., 3) で6面キューブマップを双線形サンプリングする。"""
    d = np.asarray(dirs, dtype=np.float64)
    orig_shape = d.shape[:-1]
    v = d.reshape(-1, 3)
    v = v / np.maximum(1e-12, np.linalg.norm(v, axis=-1, keepdims=True))
    ax = np.abs(v[:, 0])
    ay = np.abs(v[:, 1])
    az = np.abs(v[:, 2])

    face_size = faces[0].shape[0]
    out = np.zeros((len(v), 3), dtype=np.float64)

    # 各面の支配軸と (nx, ny) への射影を _CUBE_FACES の基底と厳密一致させる
    dom_x = (ax >= ay) & (ax >= az)
    dom_y = (~dom_x) & (ay >= az)
    dom_z = (~dom_x) & (~dom_y)

    masks = [
        dom_x & (v[:, 0] >= 0),
        dom_x & (v[:, 0] < 0),
        dom_y & (v[:, 1] >= 0),
        dom_y & (v[:, 1] < 0),
        dom_z & (v[:, 2] >= 0),
        dom_z & (v[:, 2] < 0),
    ]

    for idx, (mask, (_, fwd, up)) in enumerate(zip(masks, _CUBE_FACES)):
        if not np.any(mask):
            continue
        sub = v[mask]
        f_vec = unit(np.asarray(fwd, dtype=np.float64))
        u_vec = unit(np.asarray(up, dtype=np.float64))
        r_vec = unit(np.cross(f_vec, u_vec))
        t_up = np.cross(r_vec, f_vec)
        denom = np.maximum(1e-12, sub @ f_vec)
        nx = (sub @ r_vec) / denom
        ny = (sub @ t_up) / denom
        px = np.clip((nx * 0.5 + 0.5) * face_size - 0.5, 0.0, face_size - 1.0)
        py = np.clip((0.5 - ny * 0.5) * face_size - 0.5, 0.0, face_size - 1.0)
        x0 = np.floor(px).astype(np.int64)
        y0 = np.floor(py).astype(np.int64)
        x1 = np.minimum(x0 + 1, face_size - 1)
        y1 = np.minimum(y0 + 1, face_size - 1)
        fx = (px - x0)[:, None]
        fy = (py - y0)[:, None]
        img = np.asarray(faces[idx], dtype=np.float64)
        c00 = img[y0, x0]
        c10 = img[y0, x1]
        c01 = img[y1, x0]
        c11 = img[y1, x1]
        out[mask] = (1.0 - fy) * ((1.0 - fx) * c00 + fx * c10) + fy * (
            (1.0 - fx) * c01 + fx * c11
        )

    return out.reshape(*orig_shape, 3)


def cubemap_to_equirectangular(faces: list[np.ndarray], height: int | None = None) -> np.ndarray:
    """6面キューブマップを正距円筒図法 (H, 2*H, 3) float64 へ変換する。"""
    face_size = faces[0].shape[0]
    h = int(height) if height is not None else max(32, face_size * 2)
    w = h * 2
    dirs = ibl.directions(w, h)
    return sample_cubemap(faces, dirs)


def _normalize_light_config(lights) -> dict:
    base = {
        "direction": [0.0, 1.0, 0.0],
        "color": [1.0, 1.0, 1.0],
        "ambient": 0.0,
        "diffuse": 0.0,
        "shadowMap": 0,
    }
    if lights is None:
        return base
    if isinstance(lights, dict):
        merged = dict(base)
        merged.update(lights)
        # プローブ撮影時の再帰反射を防ぐため reflectors は無効化
        merged.pop("reflectors", None)
        return merged
    if isinstance(lights, (list, tuple)):
        merged = dict(base)
        merged["lights"] = list(lights)
        return merged
    raise TypeError("lights には dict、list、または None を指定してください")


def _capture_cubemap_faces(
    batches,
    light_cfg: dict,
    probe_pos: np.ndarray,
    face_size: int,
    background: tuple[float, float, float],
    near: float,
    far: float,
) -> list[np.ndarray]:
    """cpu-render のネイティブラスタライザでプローブ位置から6面リニアHDRを描画する。"""
    faces: list[np.ndarray] = []
    bg = tuple(float(c) for c in background)
    env_lut = ibl.direct_lut()
    for _, fwd, up in _CUBE_FACES:
        mvp = _face_camera_matrix(probe_pos, fwd, up, near, far)
        hdr = np.empty((face_size, face_size, 3), dtype=np.float32)
        draw_scene(
            batches,
            mvp,
            face_size,
            face_size,
            1,
            bg,
            light_cfg,
            environment=env_lut,
            capture={"linear": hdr},
        )
        faces.append(np.maximum(0.0, hdr))
    return faces


def _hash_probe_inputs(
    batches,
    light_cfg: dict,
    probe_pos: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    face_size: int,
    width: int,
    samples: int,
    background: tuple[float, float, float],
    near: float,
    far: float,
    scene_key: str | bytes | None,
) -> str:
    h = hashlib.sha256()
    h.update(PROBE_VERSION)
    h.update(struct.pack("<IIIff", face_size, width, samples, float(near), float(far)))
    h.update(np.asarray(probe_pos, dtype="<f8").tobytes())
    h.update(np.asarray(box_min, dtype="<f8").tobytes())
    h.update(np.asarray(box_max, dtype="<f8").tobytes())
    h.update(np.asarray(background, dtype="<f8").tobytes())
    if scene_key is not None:
        h.update(b"KEY:")
        h.update(scene_key.encode("utf-8") if isinstance(scene_key, str) else bytes(scene_key))
        return h.hexdigest()

    h.update(b"CONTENT:")
    h.update(json.dumps(light_cfg, sort_keys=True, default=str).encode("utf-8"))
    h.update(struct.pack("<I", len(batches)))
    for b in batches:
        h.update(np.ascontiguousarray(b.pos, dtype="<f8").tobytes())
        h.update(np.ascontiguousarray(b.normal, dtype="<f8").tobytes())
        h.update(np.ascontiguousarray(b.uv, dtype="<f4").tobytes())
        h.update(np.ascontiguousarray(b.color, dtype="<f4").tobytes())
        h.update(np.ascontiguousarray(b.ids, dtype="<u4").tobytes())
        h.update(struct.pack("<B", int(bool(b.mirror))))
        mat = b.mat
        h.update(
            struct.pack(
                "<4f3f3ffif",
                *tuple(mat.base_factor),
                *tuple(mat.emission_factor),
                *tuple(mat.shade_factor),
                float(mat.metallic),
                int(mat.pbr),
                float(mat.roughness),
            )
        )
        for img in getattr(mat, "images", ()):
            if isinstance(img, np.ndarray):
                h.update(np.ascontiguousarray(img).tobytes())
    return h.hexdigest()


def _serialize_probe(
    sh: np.ndarray,
    mips: list[np.ndarray],
    width: int,
    levels: int,
    probe_pos: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    digest: str,
) -> bytes:
    header = (
        PROBE_VERSION
        + bytes.fromhex(digest)
        + struct.pack("<II", width, levels)
        + np.asarray(probe_pos, dtype="<f4").tobytes()
        + np.asarray(box_min, dtype="<f4").tobytes()
        + np.asarray(box_max, dtype="<f4").tobytes()
    )
    body = header + np.ascontiguousarray(sh, dtype="<f4").tobytes() + b"".join(
        np.ascontiguousarray(m, dtype="<f4").tobytes() for m in mips
    )
    return body + hashlib.sha256(body).digest()


def _deserialize_probe(blob: bytes, expected_digest: str) -> dict:
    min_header = len(PROBE_VERSION) + 32 + 8 + 36
    if len(blob) < min_header + 32:
        raise ValueError("GIプローブキャッシュが破損しています")
    if not blob.startswith(PROBE_VERSION):
        raise ValueError("GIプローブキャッシュのバージョンが一致しません")
    if hashlib.sha256(blob[:-32]).digest() != blob[-32:]:
        raise ValueError("GIプローブキャッシュのチェックサムが一致しません")
    stored_digest = blob[len(PROBE_VERSION) : len(PROBE_VERSION) + 32].hex()
    if stored_digest != expected_digest:
        raise ValueError("GIプローブキャッシュの識別子が一致しません")
    off = len(PROBE_VERSION) + 32
    width, levels = struct.unpack("<II", blob[off : off + 8])
    off += 8
    vecs = np.frombuffer(blob[off : off + 36], dtype="<f4").copy().reshape(3, 3)
    off += 36
    data = np.frombuffer(blob[off:-32], dtype="<f4")
    shapes = [(9, 3), *[((width >> i) + 2, (width >> i) + 2, 3) for i in range(levels)]]
    sizes = [math.prod(s) for s in shapes]
    if sum(sizes) != data.size or not np.isfinite(data).all():
        raise ValueError("GIプローブキャッシュの配列サイズが不正です")
    parts = [
        np.ascontiguousarray(arr.reshape(shape), dtype=np.float32)
        for arr, shape in zip(np.split(data, np.cumsum(sizes)[:-1]), shapes)
    ]
    return {
        "sh": parts[0],
        "mips": parts[1:],
        "width": int(width),
        "levels": int(levels),
        "box_min": vecs[1].astype(np.float64),
        "box_max": vecs[2].astype(np.float64),
        "probe_pos": vecs[0].astype(np.float64),
        "hash": expected_digest,
        "lut": ibl.direct_lut().table,
        "cache_hit": True,
    }


def bake_static_probe(
    batches,
    lights,
    probe_pos,
    box_min,
    box_max,
    *,
    face_size: int = 64,
    cache_dir: str | Path | None = None,
    scene_key: str | bytes | None = None,
    background: tuple[float, float, float] = (0.0, 0.0, 0.0),
    near: float = 0.05,
    far: float = 100.0,
    resolution: int | None = None,
    samples: int = 64,
    faces_override: list[np.ndarray] | None = None,
) -> dict:
    """静的建築セットと発光面からSH9拡散GIと八面体GGX反射プローブをベイクする。

    Returns:
        dict with keys:
            sh: (9, 3) float32 L2 SH irradiance coefficients
            mips: list of ((width>>i)+2, (width>>i)+2, 3) float32 octahedral GGX mips
            width: int octahedral base resolution (power of 2)
            levels: int mip level count
            box_min: (3,) float64 parallax box min
            box_max: (3,) float64 parallax box max
            probe_pos: (3,) float64 probe world position
            hash: str SHA-256 content hash
            lut: (32, 32, 2) float32 Split-Sum BRDF LUT
            cache_hit: bool whether loaded from cache_dir
    """
    if face_size < 4:
        raise ValueError("face_size は 4 以上を指定してください")
    width = int(resolution) if resolution is not None else int(face_size)
    if width < 4 or (width & (width - 1)) != 0:
        raise ValueError("resolution は 4 以上の 2 のべき乗で指定してください")
    if samples < 1:
        raise ValueError("samples は 1 以上を指定してください")

    p_pos = np.asarray(probe_pos, dtype=np.float64).reshape(3)
    b_min = np.asarray(box_min, dtype=np.float64).reshape(3)
    b_max = np.asarray(box_max, dtype=np.float64).reshape(3)
    if not np.all(b_max > b_min):
        raise ValueError("box_max は全軸で box_min より大きくしてください")

    light_cfg = _normalize_light_config(lights)
    digest = _hash_probe_inputs(
        batches,
        light_cfg,
        p_pos,
        b_min,
        b_max,
        face_size,
        width,
        samples,
        background,
        near,
        far,
        scene_key,
    )

    cache_path = Path(cache_dir) / f"{digest}.giprobe" if cache_dir is not None else None
    if cache_path is not None and cache_path.is_file():
        return _deserialize_probe(cache_path.read_bytes(), digest)

    if faces_override is not None:
        faces = [np.asarray(f, dtype=np.float32) for f in faces_override]
    else:
        faces = _capture_cubemap_faces(
            batches, light_cfg, p_pos, face_size, background, near, far
        )

    sh = integrate_cubemap_sh9(faces)
    levels = int(math.log2(width))

    # mip 0 (mirror, rough=0) はキューブマップから八面体格子へ直接サンプルして鮮鋭度を保つ
    oct_dirs = ibl.octahedral_grid(width)
    mip0 = np.ascontiguousarray(sample_cubemap(faces, oct_dirs), dtype=np.float32)

    mips: list[np.ndarray] = [mip0]
    if levels > 1:
        equirect = cubemap_to_equirectangular(faces, height=max(32, face_size * 2))
        pyramid = ibl.environment_pyramid(equirect)
        for i in range(1, levels):
            rough = i / (levels - 1)
            mip = ibl.prefilter(pyramid, width >> i, rough, samples)
            mips.append(np.ascontiguousarray(mip, dtype=np.float32))

    if cache_path is not None:
        blob = _serialize_probe(sh, mips, width, levels, p_pos, b_min, b_max, digest)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with staged_outputs([cache_path]) as staged:
            staged[0].write_bytes(blob)

    return {
        "sh": sh,
        "mips": mips,
        "width": width,
        "levels": levels,
        "box_min": b_min.copy(),
        "box_max": b_max.copy(),
        "probe_pos": p_pos.copy(),
        "hash": digest,
        "lut": ibl.direct_lut().table,
        "cache_hit": False,
    }


def probe_to_ibl_map(probe: dict, *, parallax=True) -> ibl.IblMap:
    """bake_static_probe の戻り値を pbr::Map / draw_scene 互換の ibl.IblMap へ変換する。"""
    sh = np.ascontiguousarray(probe["sh"], dtype=np.float32)
    mips = [np.ascontiguousarray(m, dtype=np.float32) for m in probe["mips"]]
    lut = np.ascontiguousarray(probe.get("lut", ibl.direct_lut().table), dtype=np.float32)
    pointers = (ct.c_void_p * len(mips))(*(m.ctypes.data for m in mips))
    desc = ibl.IblMap(
        sh.ctypes.data,
        pointers,
        int(probe["width"]),
        len(mips),
        lut.ctypes.data,
        ibl.LUT_SIZE,
    )
    if parallax:
        desc.box_min[:] = probe["box_min"]
        desc.box_max[:] = probe["box_max"]
        desc.probe_pos[:] = probe["probe_pos"]
        desc.has_box = 1
    desc._keep = (sh, mips, lut, pointers)
    return desc


def parallax_correct_direction(
    world_pos,
    reflect_dir,
    probe_pos,
    box_min,
    box_max,
) -> np.ndarray:
    """ボックス視差補正 (Lagarde & Zanuttini 2012) により反射ベクトルをプローブ基準方向へ変換する。"""
    p = np.asarray(world_pos, dtype=np.float64)
    r = np.asarray(reflect_dir, dtype=np.float64)
    r = r / np.maximum(1e-12, np.linalg.norm(r, axis=-1, keepdims=True))
    c = np.asarray(probe_pos, dtype=np.float64)
    bmin = np.asarray(box_min, dtype=np.float64)
    bmax = np.asarray(box_max, dtype=np.float64)

    inv_r = np.where(np.abs(r) > 1e-12, 1.0 / np.where(np.abs(r) > 1e-12, r, 1.0), np.inf)
    t1 = (bmax - p) * inv_r
    t2 = (bmin - p) * inv_r
    tmax = np.maximum(t1, t2)
    t_hit = np.min(tmax, axis=-1, keepdims=True)
    hit_pos = p + r * np.maximum(0.0, t_hit)
    corrected = hit_pos - c
    return corrected / np.maximum(1e-12, np.linalg.norm(corrected, axis=-1, keepdims=True))


def compute_toksvig_roughness(
    normal_rgba: np.ndarray,
    base_roughness: float | np.ndarray,
    *,
    mip_radius: int = 1,
) -> np.ndarray:
    """法線マップの局所平均長から Toksvig 粗さリフトを決定論的に計算する。

    高周波なヘアライン金属や大理石の床がグレージング角でチラつくのを防ぐため、
    法線分散 sigma_n^2 = (1 - |N_avg|) / |N_avg| をベース粗さへ物理的に加算する。

    Args:
        normal_rgba: (H, W, 3) または (H, W, 4) の uint8 接空間法線マップ（または [-1,1] float）。
        base_roughness: スカラーまたは (H, W) 配列のベース粗さ [0, 1]。
        mip_radius: 平均化する近傍サイズ（1 は 2x2 ブロック相当、2 は 4x4 相当）。

    Returns:
        shape (H, W) の float32 補正済み粗さマップ（常に [base_roughness, 1.0] の範囲）。
    """
    arr = np.asarray(normal_rgba)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("normal_rgba は (H, W, 3) または (H, W, 4) 配列が必要です")
    if arr.dtype == np.uint8:
        n = arr[..., :3].astype(np.float64) * (2.0 / 255.0) - 1.0
    else:
        n = arr[..., :3].astype(np.float64)
    n = n / np.maximum(1e-12, np.linalg.norm(n, axis=-1, keepdims=True))

    h, w = n.shape[:2]
    r_base = np.broadcast_to(np.asarray(base_roughness, dtype=np.float64), (h, w))
    r_base = np.clip(r_base, 0.0, 1.0)

    # 周期境界 (repeat wrap) で決定論的なボックス平均法線を計算
    k = max(1, int(mip_radius))
    if k == 1:
        # 2x2 近傍平均（標準ミップレベル1相当）
        n_avg = 0.25 * (
            n
            + np.roll(n, -1, axis=1)
            + np.roll(n, -1, axis=0)
            + np.roll(np.roll(n, -1, axis=0), -1, axis=1)
        )
    else:
        win = 2 * k
        acc = np.zeros_like(n)
        for dy in range(win):
            shifted_y = np.roll(n, -dy, axis=0)
            for dx in range(win):
                acc += np.roll(shifted_y, -dx, axis=1)
        n_avg = acc / float(win * win)

    len_n = np.clip(np.linalg.norm(n_avg, axis=-1), 1e-4, 1.0)
    # 均一法線マップで浮動小数点誤差により微小リフトが起きないよう閾値でゼロ丸め
    variance = np.where(len_n >= 1.0 - 1e-9, 0.0, (1.0 - len_n) / len_n)
    r_eff = np.sqrt(np.clip(r_base * r_base + variance, r_base * r_base, 1.0))
    return np.ascontiguousarray(r_eff, dtype=np.float32)
