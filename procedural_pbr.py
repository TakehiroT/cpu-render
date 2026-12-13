"""Blenderレスのベベル建築プリミティブ・トライプラナーUV・プロシージャルPBR 5種・デカール・Tripo GLB正規化。"""

from __future__ import annotations

import copy
import ctypes as ct
import math
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from animation import unit
from render import Material, material
from scene_draw import Batch, camera_matrix, draw_scene

VALID_PRIMITIVES = ("box", "cylinder", "plane", "sphere", "arch", "ring", "frame")
VALID_PRESETS = ("obsidian_marble", "brushed_metal", "concrete", "wood", "glass")
VALID_DECAL_KINDS = ("water_stain", "gaffer_x", "floor_sign", "custom")


@dataclass
class PrimitiveMesh:
    """ベベル建築プリミティブまたはデカールの決定論メッシュ。"""

    pos: np.ndarray        # (N, 3) float64
    normal: np.ndarray     # (N, 3) float64
    uv: np.ndarray         # (N, 2) float32 (ワールド空間トライプラナーUV)
    color: np.ndarray      # (N, 4) float32 (R=edge_wear, G=crevice_grime, B=ao_hint, A=1.0)
    ids: np.ndarray        # (M, 3) uint32
    tangent: np.ndarray    # (N, 4) float64

    def to_batch(self, mat=None, owner: str = "", mirror: bool = False) -> Batch:
        """scene_draw.Batch へ変換する。"""
        if mat is None:
            mat = material(
                None,
                {"pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.8, 0.8, 1.0]}},
                allow_blend=True,
                physical=True,
            )
        return Batch(
            pos=np.ascontiguousarray(self.pos, dtype=np.float64),
            normal=np.ascontiguousarray(self.normal, dtype=np.float64),
            uv=np.ascontiguousarray(self.uv, dtype=np.float32),
            color=np.ascontiguousarray(self.color, dtype=np.float32),
            ids=np.ascontiguousarray(self.ids, dtype=np.uint32),
            mat=mat,
            mirror=bool(mirror),
            owner=owner,
            tangent=np.ascontiguousarray(self.tangent, dtype=np.float64),
        )


def _compute_triplanar_uv_and_tangent(
    pos: np.ndarray,
    normal: np.ndarray,
    ids: np.ndarray,
    triplanar_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """三角形の支配法線軸ごとにワールド空間トライプラナーUVと接線空間を割り当てる。

    異なる投影軸の三角形が頂点を共有してもUVが引き伸ばされないよう、
    三角形単位で展開しつつ法線と曲率カラーを厳密に保持する。
    """
    p = pos[ids]  # (M, 3, 3)
    n = normal[ids]  # (M, 3, 3)
    e1 = p[:, 1] - p[:, 0]
    e2 = p[:, 2] - p[:, 0]
    face_n = np.cross(e1, e2)
    # 頂点法線平均と幾何法線が逆なら巻き順を反転して外向きを保証
    avg_n = n.mean(axis=1)
    flip = np.einsum("ij,ij->i", face_n, avg_n) < 0.0
    if np.any(flip):
        ids_fixed = ids.copy()
        ids_fixed[flip, 1], ids_fixed[flip, 2] = ids[flip, 2], ids[flip, 1]
        p = pos[ids_fixed]
        n = normal[ids_fixed]
        face_n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    else:
        ids_fixed = ids

    ref_n = np.where(
        np.linalg.norm(face_n, axis=-1, keepdims=True) > 1e-12,
        face_n,
        avg_n,
    )
    abs_n = np.abs(ref_n)
    dom = np.argmax(abs_n, axis=-1)  # 0:X, 1:Y, 2:Z

    m = len(ids_fixed)
    uv = np.empty((m, 3, 2), dtype=np.float32)
    t_axis = np.empty((m, 3), dtype=np.float64)

    mask_x = dom == 0
    if np.any(mask_x):
        uv[mask_x, :, 0] = p[mask_x, :, 2] * triplanar_scale
        uv[mask_x, :, 1] = p[mask_x, :, 1] * triplanar_scale
        t_axis[mask_x] = [0.0, 0.0, 1.0]

    mask_y = dom == 1
    if np.any(mask_y):
        uv[mask_y, :, 0] = p[mask_y, :, 0] * triplanar_scale
        uv[mask_y, :, 1] = p[mask_y, :, 2] * triplanar_scale
        t_axis[mask_y] = [1.0, 0.0, 0.0]

    mask_z = dom == 2
    if np.any(mask_z):
        uv[mask_z, :, 0] = p[mask_z, :, 0] * triplanar_scale
        uv[mask_z, :, 1] = p[mask_z, :, 1] * triplanar_scale
        t_axis[mask_z] = [1.0, 0.0, 0.0]

    out_pos = np.ascontiguousarray(p.reshape(-1, 3), dtype=np.float64)
    out_nrm = n.reshape(-1, 3)
    out_nrm = out_nrm / np.maximum(1e-12, np.linalg.norm(out_nrm, axis=-1, keepdims=True))
    out_nrm = np.ascontiguousarray(out_nrm, dtype=np.float64)
    out_uv = np.ascontiguousarray(uv.reshape(-1, 2), dtype=np.float32)

    # Gram-Schmidt 直交化で有効な接線ベクトル (tx, ty, tz, +1) を生成
    t_rep = np.repeat(t_axis, 3, axis=0)
    proj = np.einsum("ij,ij->i", t_rep, out_nrm)[:, None] * out_nrm
    tang = t_rep - proj
    t_len = np.linalg.norm(tang, axis=-1, keepdims=True)
    fallback = np.where(np.abs(out_nrm[:, 1:2]) < 0.9, [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    fb_tang = np.cross(fallback, out_nrm)
    tang = np.where(t_len > 1e-8, tang / np.maximum(1e-8, t_len), fb_tang / np.maximum(1e-8, np.linalg.norm(fb_tang, axis=-1, keepdims=True)))
    out_tan = np.ascontiguousarray(
        np.column_stack((tang, np.ones(len(out_pos), dtype=np.float64))),
        dtype=np.float64,
    )
    out_ids = np.ascontiguousarray(
        np.arange(len(out_pos), dtype=np.uint32).reshape(-1, 3),
        dtype=np.uint32,
    )
    return out_pos, out_nrm, out_uv, out_tan, out_ids, ids_fixed


def _finalize_primitive(
    pos: np.ndarray,
    normal: np.ndarray,
    color: np.ndarray,
    ids: np.ndarray,
    triplanar_scale: float,
) -> PrimitiveMesh:
    out_pos, out_nrm, out_uv, out_tan, out_ids, ids_fixed = _compute_triplanar_uv_and_tangent(
        pos, normal, ids, triplanar_scale
    )
    out_col = np.ascontiguousarray(color[ids_fixed].reshape(-1, 4), dtype=np.float32)
    return PrimitiveMesh(
        pos=out_pos,
        normal=out_nrm,
        uv=out_uv,
        color=out_col,
        ids=out_ids,
        tangent=out_tan,
    )


def _build_box(sx: float, sy: float, sz: float, bevel: float, bevel_segments: int, triplanar_scale: float) -> PrimitiveMesh:
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    if bevel <= 0.0:
        verts = []
        norms = []
        cols = []
        ids = []
        face_defs = [
            ((1, 0, 0), ((hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz))),
            ((-1, 0, 0), ((-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz), (-hx, -hy, -hz))),
            ((0, 1, 0), ((-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz))),
            ((0, -1, 0), ((-hx, -hy, hz), (-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz))),
            ((0, 0, 1), ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz))),
            ((0, 0, -1), ((hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz))),
        ]
        for nrm, pts in face_defs:
            base = len(verts)
            for pt in pts:
                verts.append(pt)
                norms.append(nrm)
                cols.append((0.25, 0.0, 1.0, 1.0))
            ids.append((base, base + 1, base + 2))
            ids.append((base, base + 2, base + 3))
        return _finalize_primitive(
            np.asarray(verts, np.float64),
            np.asarray(norms, np.float64),
            np.asarray(cols, np.float32),
            np.asarray(ids, np.uint32),
            triplanar_scale,
        )

    s = max(1, int(bevel_segments))
    r = min(float(bevel), 0.45 * min(sx, sy, sz))
    cx, cy, cz = hx - r, hy - r, hz - r
    n_grid = 2 * s + 1  # indices 0..n_grid

    def _axis_val(idx: int, core: float) -> tuple[float, float]:
        if idx <= s:
            return -core, -(s - idx) / s
        return core, (idx - (s + 1)) / s

    vmap: dict[tuple[int, int, int], int] = {}
    verts: list[tuple[float, float, float]] = []
    norms: list[tuple[float, float, float]] = []
    cols: list[tuple[float, float, float, float]] = []

    def _get_vert(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        if key in vmap:
            return vmap[key]
        px, dx = _axis_val(ix, cx)
        py, dy = _axis_val(iy, cy)
        pz, dz = _axis_val(iz, cz)
        dlen = math.sqrt(dx * dx + dy * dy + dz * dz)
        nx, ny, nz = dx / dlen, dy / dlen, dz / dlen
        vid = len(verts)
        vmap[key] = vid
        verts.append((px + r * nx, py + r * ny, pz + r * nz))
        norms.append((nx, ny, nz))
        wear = min(1.0, max(0.0, (dlen - 1.0) / (math.sqrt(3.0) - 1.0)))
        cols.append((wear, 0.0, 1.0, 1.0))
        return vid

    ids: list[tuple[int, int, int]] = []
    # 6つのトポロジー立方体面を (n_grid x n_grid) クワッドで敷き詰める -> 完全水密・2多様体
    for a in range(n_grid):
        for b in range(n_grid):
            # +X (ix = n_grid)
            q = (_get_vert(n_grid, a, b), _get_vert(n_grid, a + 1, b), _get_vert(n_grid, a + 1, b + 1), _get_vert(n_grid, a, b + 1))
            ids.extend([(q[0], q[1], q[2]), (q[0], q[2], q[3])])
            # -X (ix = 0)
            q = (_get_vert(0, a, b), _get_vert(0, a, b + 1), _get_vert(0, a + 1, b + 1), _get_vert(0, a + 1, b))
            ids.extend([(q[0], q[1], q[2]), (q[0], q[2], q[3])])
            # +Y (iy = n_grid)
            q = (_get_vert(a, n_grid, b), _get_vert(a, n_grid, b + 1), _get_vert(a + 1, n_grid, b + 1), _get_vert(a + 1, n_grid, b))
            ids.extend([(q[0], q[1], q[2]), (q[0], q[2], q[3])])
            # -Y (iy = 0)
            q = (_get_vert(a, 0, b), _get_vert(a + 1, 0, b), _get_vert(a + 1, 0, b + 1), _get_vert(a, 0, b + 1))
            ids.extend([(q[0], q[1], q[2]), (q[0], q[2], q[3])])
            # +Z (iz = n_grid)
            q = (_get_vert(a, b, n_grid), _get_vert(a + 1, b, n_grid), _get_vert(a + 1, b + 1, n_grid), _get_vert(a, b + 1, n_grid))
            ids.extend([(q[0], q[1], q[2]), (q[0], q[2], q[3])])
            # -Z (iz = 0)
            q = (_get_vert(a, b, 0), _get_vert(a, b + 1, 0), _get_vert(a + 1, b + 1, 0), _get_vert(a + 1, b, 0))
            ids.extend([(q[0], q[1], q[2]), (q[0], q[2], q[3])])

    return _finalize_primitive(
        np.asarray(verts, np.float64),
        np.asarray(norms, np.float64),
        np.asarray(cols, np.float32),
        np.asarray(ids, np.uint32),
        triplanar_scale,
    )


def _build_plane(sx: float, sz: float, triplanar_scale: float) -> PrimitiveMesh:
    hx, hz = sx * 0.5, sz * 0.5
    pos = np.array(
        [[-hx, 0.0, -hz], [-hx, 0.0, hz], [hx, 0.0, hz], [hx, 0.0, -hz]],
        dtype=np.float64,
    )
    nrm = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float64), (4, 1))
    col = np.tile(np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32), (4, 1))
    ids = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    return _finalize_primitive(pos, nrm, col, ids, triplanar_scale)


def _build_sphere(sx: float, sy: float, sz: float, triplanar_scale: float, n_lon: int = 32, n_lat: int = 16) -> PrimitiveMesh:
    rx, ry, rz = sx * 0.5, sy * 0.5, sz * 0.5
    verts = [(0.0, ry, 0.0)]
    norms = [(0.0, 1.0, 0.0)]
    cols = [(0.0, 0.0, 1.0, 1.0)]

    for i in range(1, n_lat):
        theta = math.pi * i / n_lat
        st, ct_ = math.sin(theta), math.cos(theta)
        for j in range(n_lon):
            phi = 2.0 * math.pi * j / n_lon
            ux, uy, uz = st * math.cos(phi), ct_, st * math.sin(phi)
            verts.append((rx * ux, ry * uy, rz * uz))
            nx, ny, nz = ux / rx, uy / ry, uz / rz
            nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
            norms.append((nx / nlen, ny / nlen, nz / nlen))
            cols.append((0.0, 0.0, 1.0, 1.0))

    south_idx = len(verts)
    verts.append((0.0, -ry, 0.0))
    norms.append((0.0, -1.0, 0.0))
    cols.append((0.0, 0.0, 1.0, 1.0))

    ids: list[tuple[int, int, int]] = []
    # 北極ファン
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        ids.append((0, 1 + jn, 1 + j))
    # 中間帯
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            ids.append((r0 + j, r0 + jn, r1 + jn))
            ids.append((r0 + j, r1 + jn, r1 + j))
    # 南極ファン
    last_row = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        ids.append((last_row + j, last_row + jn, south_idx))

    return _finalize_primitive(
        np.asarray(verts, np.float64),
        np.asarray(norms, np.float64),
        np.asarray(cols, np.float32),
        np.asarray(ids, np.uint32),
        triplanar_scale,
    )


def _build_cylinder(
    sx: float,
    sy: float,
    sz: float,
    bevel: float,
    bevel_segments: int,
    triplanar_scale: float,
    n_rad: int = 32,
) -> PrimitiveMesh:
    rx, hy, rz = sx * 0.5, sy * 0.5, sz * 0.5
    r_min = min(rx, rz)
    s = max(1, int(bevel_segments)) if bevel > 0.0 else 0
    b = min(float(bevel), 0.45 * min(r_min, hy)) if bevel > 0.0 else 0.0

    # (radial_scale_factor in [0,1], y, nr_dir, ny_dir, wear)
    profile: list[tuple[float, float, float, float, float]] = []
    if b > 0.0:
        inner_f = (r_min - b) / r_min
        # 下端ベベル (-pi/2 -> 0)
        for k in range(s + 1):
            ang = -0.5 * math.pi + 0.5 * math.pi * (k / s)
            rf = inner_f + (b / r_min) * math.cos(ang)
            yy = -hy + b + b * math.sin(ang)
            wear = 1.0 if 0 < k < s else 0.6
            profile.append((rf, yy, math.cos(ang), math.sin(ang), wear))
        # 上端ベベル (0 -> +pi/2)
        for k in range(s + 1):
            ang = 0.5 * math.pi * (k / s)
            rf = inner_f + (b / r_min) * math.cos(ang)
            yy = hy - b + b * math.sin(ang)
            wear = 1.0 if 0 < k < s else 0.6
            profile.append((rf, yy, math.cos(ang), math.sin(ang), wear))
    else:
        profile.append((1.0, -hy, 0.0, -1.0, 0.5))
        profile.append((1.0, -hy, 1.0, 0.0, 0.5))
        profile.append((1.0, hy, 1.0, 0.0, 0.5))
        profile.append((1.0, hy, 0.0, 1.0, 0.5))

    verts: list[tuple[float, float, float]] = []
    norms: list[tuple[float, float, float]] = []
    cols: list[tuple[float, float, float, float]] = []

    bot_center = 0
    verts.append((0.0, -hy, 0.0))
    norms.append((0.0, -1.0, 0.0))
    cols.append((0.0, 0.0, 1.0, 1.0))

    ring_starts: list[int] = []
    angles = [2.0 * math.pi * j / n_rad for j in range(n_rad)]
    for rf, yy, nr, ny, wear in profile:
        ring_starts.append(len(verts))
        for ang in angles:
            ca, sa = math.cos(ang), math.sin(ang)
            verts.append((rx * rf * ca, yy, rz * rf * sa))
            nx, nz = (nr * ca) / rx, (nr * sa) / rz
            nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
            norms.append((nx / nlen, ny / nlen, nz / nlen))
            cols.append((wear, 0.0, 1.0, 1.0))

    top_center = len(verts)
    verts.append((0.0, hy, 0.0))
    norms.append((0.0, 1.0, 0.0))
    cols.append((0.0, 0.0, 1.0, 1.0))

    ids: list[tuple[int, int, int]] = []
    # 底面ファン
    r0 = ring_starts[0]
    for j in range(n_rad):
        jn = (j + 1) % n_rad
        ids.append((bot_center, r0 + j, r0 + jn))
    # 側面・ベベル帯
    for k in range(len(ring_starts) - 1):
        # 鋭角円柱で同位置の法線分割リング間はスキップ（面積ゼロ面を作らない）
        if b == 0.0 and k in (0, 2):
            continue
        a0, a1 = ring_starts[k], ring_starts[k + 1]
        for j in range(n_rad):
            jn = (j + 1) % n_rad
            ids.append((a0 + j, a1 + j, a1 + jn))
            ids.append((a0 + j, a1 + jn, a0 + jn))
    # 天面ファン
    rl = ring_starts[-1]
    for j in range(n_rad):
        jn = (j + 1) % n_rad
        ids.append((top_center, rl + jn, rl + j))

    return _finalize_primitive(
        np.asarray(verts, np.float64),
        np.asarray(norms, np.float64),
        np.asarray(cols, np.float32),
        np.asarray(ids, np.uint32),
        triplanar_scale,
    )


def _beveled_rect_profile_2d(
    u_min: float,
    u_max: float,
    v_min: float,
    v_max: float,
    bevel: float,
    bevel_segments: int,
) -> list[tuple[float, float, float, float, float, float]]:
    """閉じた2D長方形（または4隅ベベル付き）のループを返す。

    Returns list of (u, v, nu, nv, wear, crevice) in CCW order.
    u_min 側を内側（crevice）、u_max 側を外側（wear）として曲率マスクを付与する。
    """
    half_u = 0.5 * (u_max - u_min)
    half_v = 0.5 * (v_max - v_min)
    b = min(float(bevel), 0.45 * min(half_u, half_v)) if bevel > 0.0 else 0.0
    s = max(1, int(bevel_segments)) if b > 0.0 else 0

    pts: list[tuple[float, float, float, float, float, float]] = []
    if b <= 0.0:
        # 4隅を反時計回りに並べる（u_max 側 = 外周、u_min 側 = 内周）
        corners = [
            (u_max, v_min, 0.7071, -0.7071, 0.8, 0.0),
            (u_max, v_max, 0.7071, 0.7071, 0.8, 0.0),
            (u_min, v_max, -0.7071, 0.7071, 0.2, 0.7),
            (u_min, v_min, -0.7071, -0.7071, 0.2, 0.7),
        ]
        return corners

    # 4隅の円弧中心と開始角 (CCW): 右下(-pi/2..0), 右上(0..pi/2), 左上(pi/2..pi), 左下(pi..3pi/2)
    corner_specs = [
        (u_max - b, v_min + b, -0.5 * math.pi, 0.0, 1.0, 0.0),
        (u_max - b, v_max - b, 0.0, 0.5 * math.pi, 1.0, 0.0),
        (u_min + b, v_max - b, 0.5 * math.pi, math.pi, 0.25, 0.75),
        (u_min + b, v_min + b, math.pi, 1.5 * math.pi, 0.25, 0.75),
    ]
    for cu, cv, a0, a1, wear, crev in corner_specs:
        for k in range(s + 1):
            ang = a0 + (a1 - a0) * (k / s)
            ca, sa = math.cos(ang), math.sin(ang)
            pts.append((cu + b * ca, cv + b * sa, ca, sa, wear, crev))
    return pts


def _build_ring(
    sx: float,
    sy: float,
    sz: float,
    bevel: float,
    bevel_segments: int,
    inner_radius: float,
    triplanar_scale: float,
    n_rad: int = 48,
) -> PrimitiveMesh:
    r_out_x, r_out_z = sx * 0.5, sz * 0.5
    ir = min(0.95, max(0.05, float(inner_radius)))
    r_min = min(r_out_x, r_out_z)
    u_min = r_min * ir
    u_max = r_min
    hy = sy * 0.5

    prof = _beveled_rect_profile_2d(u_min, u_max, -hy, hy, bevel, bevel_segments)
    n_prof = len(prof)
    verts: list[tuple[float, float, float]] = []
    norms: list[tuple[float, float, float]] = []
    cols: list[tuple[float, float, float, float]] = []

    sx_ratio = r_out_x / r_min
    sz_ratio = r_out_z / r_min

    for j in range(n_rad):
        ang = 2.0 * math.pi * j / n_rad
        ca, sa = math.cos(ang), math.sin(ang)
        for u, v, nu, nv, wear, crev in prof:
            verts.append((u * sx_ratio * ca, v, u * sz_ratio * sa))
            nx = (nu * ca) / sx_ratio
            ny = nv
            nz = (nu * sa) / sz_ratio
            nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
            norms.append((nx / nlen, ny / nlen, nz / nlen))
            cols.append((wear, crev, 1.0 - 0.3 * crev, 1.0))

    ids: list[tuple[int, int, int]] = []
    for j in range(n_rad):
        jn = (j + 1) % n_rad
        r0 = j * n_prof
        r1 = jn * n_prof
        for k in range(n_prof):
            kn = (k + 1) % n_prof
            ids.append((r0 + k, r1 + k, r1 + kn))
            ids.append((r0 + k, r1 + kn, r0 + kn))

    return _finalize_primitive(
        np.asarray(verts, np.float64),
        np.asarray(norms, np.float64),
        np.asarray(cols, np.float32),
        np.asarray(ids, np.uint32),
        triplanar_scale,
    )


def _build_frame(
    sx: float,
    sy: float,
    sz: float,
    bevel: float,
    bevel_segments: int,
    inner_radius: float,
    triplanar_scale: float,
) -> PrimitiveMesh:
    ox, oy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    ir = min(0.92, max(0.1, float(inner_radius)))
    ix, iy = ox * ir, oy * ir
    bar_w = min(ox - ix, oy - iy)

    # 断面は u in [0, bar_w] (0=内周, bar_w=外周), z in [-hz, hz]
    prof = _beveled_rect_profile_2d(0.0, bar_w, -hz, hz, bevel, bevel_segments)
    n_prof = len(prof)

    # 4隅のマイター断面（反時計回り: 右上, 左上, 左下, 右下）
    corners = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
    verts: list[tuple[float, float, float]] = []
    norms: list[tuple[float, float, float]] = []
    cols: list[tuple[float, float, float, float]] = []

    for sgx, sgy in corners:
        for u, z, nu, nz, wear, crev in prof:
            t = u / max(1e-12, bar_w)
            px = sgx * (ix + t * (ox - ix))
            py = sgy * (iy + t * (oy - iy))
            verts.append((px, py, z))
            # マイター隅での外向き法線
            nx = sgx * nu * 0.70710678
            ny = sgy * nu * 0.70710678
            nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
            norms.append((nx / nlen, ny / nlen, nz / nlen))
            cols.append((wear, crev, 1.0 - 0.35 * crev, 1.0))

    ids: list[tuple[int, int, int]] = []
    for c in range(4):
        cn = (c + 1) % 4
        r0 = c * n_prof
        r1 = cn * n_prof
        for k in range(n_prof):
            kn = (k + 1) % n_prof
            ids.append((r0 + k, r1 + k, r1 + kn))
            ids.append((r0 + k, r1 + kn, r0 + kn))

    return _finalize_primitive(
        np.asarray(verts, np.float64),
        np.asarray(norms, np.float64),
        np.asarray(cols, np.float32),
        np.asarray(ids, np.uint32),
        triplanar_scale,
    )


def _build_arch(
    sx: float,
    sy: float,
    sz: float,
    bevel: float,
    bevel_segments: int,
    arch_ratio: float,
    triplanar_scale: float,
    n_arc: int = 24,
) -> PrimitiveMesh:
    ox, oy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    ar = min(0.85, max(0.15, float(arch_ratio)))
    r_in = min(ox * ar, 0.42 * sy)
    y_spring = min(oy - r_in - max(0.08 * sy, 0.02), 0.1 * sy)
    y_spring = max(y_spring, -oy + 0.15 * sy)

    # 左脚底 -> 左スプリング点 -> 半円アーチ -> 右スプリング点 -> 右脚底
    in_pts: list[tuple[float, float]] = [(-r_in, -oy)]
    out_pts: list[tuple[float, float]] = [(-ox, -oy)]

    # アーチ半円 (theta = pi -> 0)
    for k in range(n_arc + 1):
        theta = math.pi * (1.0 - k / n_arc)
        ix_p = r_in * math.cos(theta)
        iy_p = y_spring + r_in * math.sin(theta)
        in_pts.append((ix_p, iy_p))
        # 対応する外周矩形上の点へ射影（左辺 -> 上辺 -> 右辺）
        if k == 0:
            out_pts.append((-ox, y_spring))
        elif k == n_arc:
            out_pts.append((ox, y_spring))
        else:
            # 中心 (0, y_spring) から方向 (cos, sin) で外周矩形 [-ox, ox] x [y_spring, oy] と交差
            ct_, st = math.cos(theta), math.sin(theta)
            tx = (ox / abs(ct_)) if abs(ct_) > 1e-8 else 1e9
            ty = ((oy - y_spring) / st) if st > 1e-8 else 1e9
            t_hit = min(tx, ty)
            out_pts.append((ct_ * t_hit, y_spring + st * t_hit))

    in_pts.append((r_in, -oy))
    out_pts.append((ox, -oy))

    min_thick = min(
        math.hypot(ox_p - ix_p, oy_p - iy_p)
        for (ix_p, iy_p), (ox_p, oy_p) in zip(in_pts, out_pts)
    )
    prof = _beveled_rect_profile_2d(0.0, min_thick, -hz, hz, bevel, bevel_segments)
    n_prof = len(prof)

    verts: list[tuple[float, float, float]] = []
    norms: list[tuple[float, float, float]] = []
    cols: list[tuple[float, float, float, float]] = []

    n_slices = len(in_pts)
    for s_idx in range(n_slices):
        ix_p, iy_p = in_pts[s_idx]
        ox_p, oy_p = out_pts[s_idx]
        dx, dy = ox_p - ix_p, oy_p - iy_p
        dlen = max(1e-12, math.hypot(dx, dy))
        ux, uy = dx / dlen, dy / dlen
        for u, z, nu, nz, wear, crev in prof:
            t = u / max(1e-12, min_thick)
            verts.append((ix_p + t * dx, iy_p + t * dy, z))
            nx, ny = ux * nu, uy * nu
            nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
            norms.append((nx / nlen, ny / nlen, nz / nlen))
            # アーチ内側天井は強めの入隅汚れ
            c_val = min(1.0, crev * (1.2 if 0 < s_idx < n_slices - 1 else 0.8))
            cols.append((wear, c_val, 1.0 - 0.35 * c_val, 1.0))

    ids: list[tuple[int, int, int]] = []
    for s_idx in range(n_slices - 1):
        r0 = s_idx * n_prof
        r1 = (s_idx + 1) * n_prof
        for k in range(n_prof):
            kn = (k + 1) % n_prof
            ids.append((r0 + k, r1 + k, r1 + kn))
            ids.append((r0 + k, r1 + kn, r0 + kn))

    # 左脚底面キャップ (s_idx = 0) と右脚底面キャップ (s_idx = n_slices - 1)
    for cap_slice in (0, n_slices - 1):
        r_base = cap_slice * n_prof
        cx_p = sum(verts[r_base + k][0] for k in range(n_prof)) / n_prof
        cy_p = -oy
        cz_p = sum(verts[r_base + k][2] for k in range(n_prof)) / n_prof
        c_idx = len(verts)
        verts.append((cx_p, cy_p, cz_p))
        norms.append((0.0, -1.0, 0.0))
        cols.append((0.0, 0.3, 0.9, 1.0))
        for k in range(n_prof):
            kn = (k + 1) % n_prof
            if cap_slice == 0:
                ids.append((c_idx, r_base + kn, r_base + k))
            else:
                ids.append((c_idx, r_base + k, r_base + kn))

    return _finalize_primitive(
        np.asarray(verts, np.float64),
        np.asarray(norms, np.float64),
        np.asarray(cols, np.float32),
        np.asarray(ids, np.uint32),
        triplanar_scale,
    )


def build_primitive(
    kind: str,
    *,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    bevel: float = 0.0,
    bevel_segments: int = 2,
    inner_radius: float = 0.7,
    arch_ratio: float = 0.5,
    triplanar_scale: float = 1.0,
) -> PrimitiveMesh:
    """ベベル建築プリミティブを生成する。

    Args:
        kind: "box" | "cylinder" | "plane" | "sphere" | "arch" | "ring" | "frame"
        scale: (sx, sy, sz) 実寸メートル
        bevel: 面取り半径 (m)。0以下でシャープエッジ
        bevel_segments: 面取りの円弧分割数 (>=1)
        inner_radius: ring / frame の内径比 (0.05..0.95)
        arch_ratio: arch の開口幅比 (0.15..0.85)
        triplanar_scale: ワールド空間トライプラナーUVの倍率 (1.0 = 1mあたり1リピート)
    """
    if kind not in VALID_PRIMITIVES:
        raise ValueError(f"未対応のプリミティブ種別です: {kind} (対応: {VALID_PRIMITIVES})")
    sx, sy, sz = (float(scale[0]), float(scale[1]), float(scale[2]))
    if min(sx, sy, sz) <= 0.0:
        raise ValueError("scale の各成分は正の値を指定してください")
    if bevel < 0.0:
        raise ValueError("bevel は 0 以上を指定してください")
    if triplanar_scale <= 0.0:
        raise ValueError("triplanar_scale は正の値を指定してください")

    if kind == "box":
        return _build_box(sx, sy, sz, bevel, bevel_segments, triplanar_scale)
    if kind == "plane":
        return _build_plane(sx, sz, triplanar_scale)
    if kind == "sphere":
        return _build_sphere(sx, sy, sz, triplanar_scale)
    if kind == "cylinder":
        return _build_cylinder(sx, sy, sz, bevel, bevel_segments, triplanar_scale)
    if kind == "ring":
        return _build_ring(sx, sy, sz, bevel, bevel_segments, inner_radius, triplanar_scale)
    if kind == "frame":
        return _build_frame(sx, sy, sz, bevel, bevel_segments, inner_radius, triplanar_scale)
    return _build_arch(sx, sy, sz, bevel, bevel_segments, arch_ratio, triplanar_scale)


def analytical_bevel_normals(
    pos: np.ndarray,
    normal: np.ndarray,
    half_extents: tuple[float, float, float],
    radius: float,
) -> np.ndarray:
    """頂点数を増やさずに box の面取り丸め法線を解析的に計算する。"""
    p = np.asarray(pos, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    he = np.asarray(half_extents, dtype=np.float64).reshape(3)
    if radius <= 0.0:
        return n / np.maximum(1e-12, np.linalg.norm(n, axis=-1, keepdims=True))
    r = min(float(radius), 0.49 * float(np.min(he)))
    inner = np.maximum(0.0, he - r)
    clamped = np.clip(p, -inner, inner)
    delta = p - clamped
    dlen = np.linalg.norm(delta, axis=-1, keepdims=True)
    n_unit = n / np.maximum(1e-12, np.linalg.norm(n, axis=-1, keepdims=True))
    out = np.where(dlen > 1e-12, delta / np.maximum(1e-12, dlen), n_unit)
    return np.ascontiguousarray(out, dtype=np.float64)


# ---------------------------------------------------------------------------
# 決定論タイリング可能プロシージャルノイズ ＆ PBR 5種プリセット
# ---------------------------------------------------------------------------


def _tileable_value_noise(size: int, freq_x: int, freq_y: int, seed: int) -> np.ndarray:
    """シームレスにタイリングする2Dバリューノイズ (size, size) float64 [0, 1]。"""
    fx = max(1, int(freq_x))
    fy = max(1, int(freq_y))
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    grid = rng.random((fy, fx), dtype=np.float64)

    u = (np.arange(size, dtype=np.float64) / size) * fx
    v = (np.arange(size, dtype=np.float64) / size) * fy
    x0 = np.floor(u).astype(np.int64) % fx
    y0 = np.floor(v).astype(np.int64) % fy
    x1 = (x0 + 1) % fx
    y1 = (y0 + 1) % fy
    tx = u - np.floor(u)
    ty = v - np.floor(v)
    # 5次エルミート平滑化 (C2連続)
    sx = tx * tx * tx * (tx * (tx * 6.0 - 15.0) + 10.0)
    sy = ty * ty * ty * (ty * (ty * 6.0 - 15.0) + 10.0)

    c00 = grid[y0[:, None], x0[None, :]]
    c10 = grid[y0[:, None], x1[None, :]]
    c01 = grid[y1[:, None], x0[None, :]]
    c11 = grid[y1[:, None], x1[None, :]]
    return (1.0 - sy[:, None]) * ((1.0 - sx[None, :]) * c00 + sx[None, :] * c10) + sy[:, None] * (
        (1.0 - sx[None, :]) * c01 + sx[None, :] * c11
    )


def _tileable_fbm(
    size: int,
    base_fx: int,
    base_fy: int,
    octaves: int,
    seed: int,
    persistence: float = 0.5,
) -> np.ndarray:
    acc = np.zeros((size, size), dtype=np.float64)
    amp = 1.0
    norm = 0.0
    for oct_i in range(octaves):
        fx = base_fx * (1 << oct_i)
        fy = base_fy * (1 << oct_i)
        acc += amp * _tileable_value_noise(size, fx, fy, seed + oct_i * 7919)
        norm += amp
        amp *= persistence
    return acc / max(1e-12, norm)


def _height_to_normal_rgba(height: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """周期境界ハイトマップから OpenGL 接空間法線マップ (H, W, 4) uint8 を生成する。"""
    h = np.asarray(height, dtype=np.float64)
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = -dy
    nz = np.ones_like(h)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx *= inv
    ny *= inv
    nz *= inv
    rgba = np.empty((*h.shape, 4), dtype=np.uint8)
    rgba[..., 0] = np.clip(np.rint((nx * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    rgba[..., 1] = np.clip(np.rint((ny * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    rgba[..., 2] = np.clip(np.rint((nz * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    rgba[..., 3] = 255
    return rgba


def _pack_rgba(rgb_float: np.ndarray, alpha: float | np.ndarray = 1.0) -> np.ndarray:
    h, w = rgb_float.shape[:2]
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., :3] = np.clip(np.rint(np.clip(rgb_float, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    a_arr = np.broadcast_to(np.asarray(alpha, dtype=np.float64), (h, w))
    out[..., 3] = np.clip(np.rint(np.clip(a_arr, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    return out


def _pack_metallic_roughness(roughness_map: np.ndarray, metallic_map: np.ndarray) -> np.ndarray:
    """glTF 2.0 準拠 (G=roughness, B=metallic) の RGBA uint8 テクスチャを生成する。"""
    h, w = roughness_map.shape
    out = np.full((h, w, 4), 255, dtype=np.uint8)
    out[..., 1] = np.clip(np.rint(np.clip(roughness_map, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(np.rint(np.clip(metallic_map, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    return out


def _pack_occlusion(ao_map: np.ndarray) -> np.ndarray:
    h, w = ao_map.shape
    vals = np.clip(np.rint(np.clip(ao_map, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., 0] = vals
    out[..., 1] = vals
    out[..., 2] = vals
    out[..., 3] = 255
    return out


@lru_cache(maxsize=64)
def _generate_pbr_preset_cached(
    preset: str,
    size: int,
    seed: int,
    tint: tuple[float, float, float] | None,
    roughness: float | None,
    metallic: float | None,
    wear: float,
) -> dict:
    u = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float64)[None, :]
    v = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float64)[:, None]

    if preset == "obsidian_marble":
        # 5th MV make_obsidian_marble_mat 準拠: 深紺オブシディアン＋繊細な金脈＋鏡面ラフネス変化
        base_col = np.array(tint if tint is not None else (0.048, 0.064, 0.105), dtype=np.float64)
        gold_col = np.array((0.82, 0.68, 0.36), dtype=np.float64)
        warp_x = _tileable_fbm(size, 4, 4, 4, seed + 101)
        warp_y = _tileable_fbm(size, 4, 4, 4, seed + 211)
        macro = _tileable_fbm(size, 3, 3, 3, seed + 307)
        micro = _tileable_fbm(size, 16, 16, 3, seed + 409)

        phase = (u * 2.0 + v * 3.0) + 1.35 * warp_x + 0.85 * warp_y
        vein_raw = 1.0 - np.abs(np.sin(math.pi * phase))
        vein_primary = np.power(np.clip(vein_raw, 0.0, 1.0), 14.0)
        vein_secondary = np.power(np.clip(1.0 - np.abs(np.sin(math.pi * (phase * 1.9 + 0.4))), 0.0, 1.0), 22.0) * 0.45
        vein = np.clip(vein_primary + vein_secondary, 0.0, 1.0)

        stone = base_col[None, None, :] * (0.78 + 0.42 * macro[..., None] + 0.08 * micro[..., None])
        rgb = stone * (1.0 - vein[..., None]) + gold_col[None, None, :] * vein[..., None]
        if wear > 0.0:
            rgb = rgb * (1.0 - 0.12 * wear * (1.0 - macro[..., None]))

        r_base = 0.16 if roughness is None else float(roughness)
        rough_map = np.clip(r_base + 0.08 * (macro - 0.5) + 0.16 * vein + 0.08 * wear * micro, 0.05, 0.95)
        m_base = 0.02 if metallic is None else float(metallic)
        metal_map = np.clip(m_base + 0.72 * vein, 0.0, 1.0)
        height = 0.5 * micro - 0.35 * vein + 0.15 * macro
        normal_rgba = _height_to_normal_rgba(height, strength=1.4)
        ao_map = np.clip(1.0 - 0.14 * vein - 0.06 * (1.0 - macro), 0.5, 1.0)
        mat_dict = {
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0,
            },
            "alphaMode": "OPAQUE",
            "preset": preset,
        }

    elif preset == "brushed_metal":
        base_col = np.array(tint if tint is not None else (0.84, 0.72, 0.48), dtype=np.float64)
        # U方向に引き伸ばした異方性ヘアライン傷
        streaks = _tileable_fbm(size, 4, 48, 3, seed + 503, persistence=0.55)
        fine = _tileable_value_noise(size, 8, 96, seed + 613)
        macro = _tileable_fbm(size, 3, 3, 2, seed + 709)
        hairline = 0.65 * streaks + 0.35 * fine

        rgb = base_col[None, None, :] * (0.88 + 0.22 * hairline[..., None] - 0.12 * wear * (1.0 - macro[..., None]))
        r_base = 0.24 if roughness is None else float(roughness)
        rough_map = np.clip(r_base + 0.12 * (hairline - 0.5) + 0.14 * wear * (1.0 - macro), 0.05, 0.95)
        m_base = 0.92 if metallic is None else float(metallic)
        metal_map = np.clip(np.full((size, size), m_base, dtype=np.float64) - 0.15 * wear * (1.0 - macro), 0.0, 1.0)
        normal_rgba = _height_to_normal_rgba(hairline, strength=1.8)
        ao_map = np.clip(0.92 + 0.08 * hairline, 0.6, 1.0)
        mat_dict = {
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0,
            },
            "alphaMode": "OPAQUE",
            "preset": preset,
            "anisotropy": 0.75,
        }

    elif preset == "concrete":
        base_col = np.array(tint if tint is not None else (0.46, 0.47, 0.49), dtype=np.float64)
        macro = _tileable_fbm(size, 4, 4, 4, seed + 809)
        grain = _tileable_fbm(size, 16, 16, 3, seed + 907)
        pores_raw = _tileable_value_noise(size, 32, 32, seed + 1013)
        pores = np.clip((0.18 - pores_raw) / 0.18, 0.0, 1.0)

        rgb = base_col[None, None, :] * (0.82 + 0.30 * macro[..., None] + 0.08 * (grain[..., None] - 0.5) - 0.24 * pores[..., None])
        r_base = 0.78 if roughness is None else float(roughness)
        rough_map = np.clip(r_base + 0.18 * (macro - 0.5) + 0.12 * pores + 0.08 * wear * grain, 0.2, 0.98)
        m_base = 0.0 if metallic is None else float(metallic)
        metal_map = np.full((size, size), np.clip(m_base, 0.0, 1.0), dtype=np.float64)
        height = 0.4 * macro + 0.3 * grain - 0.55 * pores
        normal_rgba = _height_to_normal_rgba(height, strength=2.2)
        ao_map = np.clip(1.0 - 0.35 * pores - 0.12 * (1.0 - macro), 0.35, 1.0)
        mat_dict = {
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0,
            },
            "alphaMode": "OPAQUE",
            "preset": preset,
        }

    elif preset == "wood":
        base_col = np.array(tint if tint is not None else (0.54, 0.37, 0.24), dtype=np.float64)
        n_planks = 4
        plank_id = np.floor(v * n_planks).astype(np.int64) % n_planks
        plank_local_v = (v * n_planks) - np.floor(v * n_planks)
        seam_dist = np.minimum(plank_local_v, 1.0 - plank_local_v)
        seam = np.clip((0.035 - seam_dist) / 0.035, 0.0, 1.0)

        rng = np.random.default_rng((seed + 1201) & 0xFFFFFFFF)
        plank_tone = rng.uniform(0.88, 1.12, size=n_planks)[plank_id]
        plank_shift = rng.uniform(0.0, 1.0, size=n_planks)[plank_id]

        warp = _tileable_fbm(size, 4, 8, 3, seed + 1307)
        ring_coord = (v * n_planks * 5.0 + 0.85 * warp + plank_shift * 3.0)
        rings = 0.5 + 0.5 * np.sin(2.0 * math.pi * ring_coord)
        fibers = _tileable_value_noise(size, 6, 64, seed + 1409)
        grain = 0.65 * rings + 0.35 * fibers

        rgb = (
            base_col[None, None, :]
            * plank_tone[..., None]
            * (0.76 + 0.38 * grain[..., None])
            * (1.0 - 0.55 * seam[..., None])
        )
        r_base = 0.58 if roughness is None else float(roughness)
        rough_map = np.clip(r_base + 0.14 * (1.0 - grain) + 0.28 * seam + 0.10 * wear * fibers, 0.15, 0.98)
        m_base = 0.0 if metallic is None else float(metallic)
        metal_map = np.full((size, size), np.clip(m_base, 0.0, 1.0), dtype=np.float64)
        height = 0.25 * grain - 0.85 * seam
        normal_rgba = _height_to_normal_rgba(height, strength=2.0)
        ao_map = np.clip(1.0 - 0.55 * seam - 0.08 * (1.0 - grain), 0.3, 1.0)
        mat_dict = {
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0,
            },
            "alphaMode": "OPAQUE",
            "preset": preset,
        }

    else:  # glass
        base_col = np.array(tint if tint is not None else (0.89, 0.94, 0.97), dtype=np.float64)
        r_base = 0.06 if roughness is None else float(np.clip(roughness, 0.02, 0.95))
        frost = _tileable_fbm(size, 16, 16, 3, seed + 1511)
        rgb = np.broadcast_to(base_col[None, None, :], (size, size, 3)).copy()
        rough_map = np.full((size, size), r_base, dtype=np.float64)
        if r_base > 0.1:
            rough_map = np.clip(rough_map + 0.04 * (frost - 0.5), 0.02, 0.98)
        m_base = 0.0 if metallic is None else float(metallic)
        metal_map = np.full((size, size), np.clip(m_base, 0.0, 1.0), dtype=np.float64)
        normal_rgba = _height_to_normal_rgba(frost, strength=0.35 * r_base)
        ao_map = np.ones((size, size), dtype=np.float64)
        mat_dict = {
            "pbrMetallicRoughness": {
                "baseColorFactor": [*base_col.tolist(), 0.18],
                "metallicFactor": float(m_base),
                "roughnessFactor": float(r_base),
            },
            "alphaMode": "BLEND",
            "preset": "glass",
            "ior": 1.52,
            "thickness": 0.02,
            "roughness": float(r_base),
            "tint": [float(c) for c in base_col],
            "transmission": 0.92,
        }

    albedo_rgba = _pack_rgba(rgb, alpha=0.18 if preset == "glass" else 1.0)
    mr_rgba = _pack_metallic_roughness(rough_map, metal_map)
    ao_rgba = _pack_occlusion(ao_map)

    for arr in (albedo_rgba, mr_rgba, normal_rgba, ao_rgba):
        arr.setflags(write=False)

    return {
        "preset": preset,
        "size": size,
        "seed": seed,
        "albedo": albedo_rgba,
        "metallic_roughness": mr_rgba,
        "normal": normal_rgba,
        "occlusion": ao_rgba,
        "material": mat_dict,
    }


def generate_pbr_preset(
    preset: str,
    *,
    size: int = 256,
    seed: int = 0,
    tint: tuple[float, float, float] | list[float] | None = None,
    roughness: float | None = None,
    metallic: float | None = None,
    wear: float = 0.15,
) -> dict:
    """決定論プロシージャル PBR 5種プリセットのテクスチャ群とマテリアル辞書を生成・メモ化する。"""
    if preset not in VALID_PRESETS:
        raise ValueError(f"未対応の PBR プリセットです: {preset} (対応: {VALID_PRESETS})")
    if size < 8 or size > 4096:
        raise ValueError("size は 8〜4096 の範囲で指定してください")
    tint_key = tuple(float(c) for c in tint) if tint is not None else None
    if tint_key is not None and len(tint_key) != 3:
        raise ValueError("tint は RGB の 3 成分で指定してください")
    r_key = float(roughness) if roughness is not None else None
    m_key = float(metallic) if metallic is not None else None
    w_key = float(np.clip(wear, 0.0, 1.0))

    cached = _generate_pbr_preset_cached(preset, int(size), int(seed), tint_key, r_key, m_key, w_key)
    return {
        "preset": cached["preset"],
        "size": cached["size"],
        "seed": cached["seed"],
        "albedo": cached["albedo"],
        "metallic_roughness": cached["metallic_roughness"],
        "normal": cached["normal"],
        "occlusion": cached["occlusion"],
        "material": copy.deepcopy(cached["material"]),
    }


def material_from_preset(preset_data: dict, *, mipmapped: bool = False,
                         mip_cache=None, filter_taps=1) -> Material:
    """generate_pbr_preset の戻り値から render.Material を直接構築する。"""
    textures = [
        np.ascontiguousarray(preset_data["albedo"], dtype=np.uint8),
        np.ascontiguousarray(preset_data["metallic_roughness"], dtype=np.uint8),
        np.ascontiguousarray(preset_data["normal"], dtype=np.uint8),
        np.ascontiguousarray(preset_data["occlusion"], dtype=np.uint8),
    ]
    model = SimpleNamespace(texture=lambda info: (textures[info["index"]], 10497, 10497))
    src = copy.deepcopy(preset_data["material"])
    pbr = src.setdefault("pbrMetallicRoughness", {})
    pbr["baseColorTexture"] = {"index": 0}
    pbr["metallicRoughnessTexture"] = {"index": 1}
    src["normalTexture"] = {"index": 2, "scale": 1.0}
    src["occlusionTexture"] = {"index": 3, "strength": 1.0}
    return material(model, src, allow_blend=True, mipmapped=mipmapped, physical=True,
                    mip_cache=mip_cache, filter_taps=filter_taps)


# ---------------------------------------------------------------------------
# 投影デカール (Zファイト防止法線オフセット付き)
# ---------------------------------------------------------------------------


def _generate_decal_texture(
    kind: str,
    size: int = 128,
    seed: int = 0,
    tint: tuple[float, float, float] | None = None,
) -> np.ndarray:
    u = np.linspace(-1.0, 1.0, size, dtype=np.float64)[None, :]
    v = np.linspace(-1.0, 1.0, size, dtype=np.float64)[:, None]

    if kind == "gaffer_x":
        col = np.array(tint if tint is not None else (0.92, 0.84, 0.18), dtype=np.float64)
        # X字のガッファーテープ (対角線2本、端にわずかな破れノイズ)
        d1 = np.abs(u - v) / math.sqrt(2.0)
        d2 = np.abs(u + v) / math.sqrt(2.0)
        l1 = np.abs(u + v) / math.sqrt(2.0)
        l2 = np.abs(u - v) / math.sqrt(2.0)
        noise = _tileable_value_noise(size, 16, 16, seed + 17)
        w = 0.14
        max_len = 0.82 + 0.04 * (noise - 0.5)
        bar1 = (d1 <= w) & (l1 <= max_len)
        bar2 = (d2 <= w) & (l2 <= max_len)
        alpha = np.where(bar1 | bar2, 0.94, 0.0)
        weave = 0.92 + 0.08 * _tileable_value_noise(size, 32, 32, seed + 31)
        rgb = col[None, None, :] * weave[..., None]
        return _pack_rgba(rgb, alpha)

    if kind == "water_stain":
        col = np.array(tint if tint is not None else (0.14, 0.16, 0.19), dtype=np.float64)
        fbm = _tileable_fbm(size, 4, 4, 4, seed + 53)
        radial = np.sqrt(u * u + v * v) + 0.35 * (fbm - 0.5)
        alpha = np.clip((0.75 - radial) / 0.55, 0.0, 1.0) ** 1.6 * 0.65
        rgb = np.broadcast_to(col[None, None, :], (size, size, 3))
        return _pack_rgba(rgb, alpha)

    if kind == "floor_sign":
        col = np.array(tint if tint is not None else (0.94, 0.94, 0.96), dtype=np.float64)
        # 枠線＋中央矢印のフロアサイン
        border = (np.maximum(np.abs(u), np.abs(v)) <= 0.90) & (np.maximum(np.abs(u), np.abs(v)) >= 0.78)
        shaft = (np.abs(u) <= 0.10) & (v >= -0.45) & (v <= 0.50)
        head = (v <= -0.10) & (v >= -0.60) & (np.abs(u) <= (v + 0.60) * 0.85)
        alpha = np.where(border | shaft | head, 0.92, 0.0)
        rgb = np.broadcast_to(col[None, None, :], (size, size, 3))
        return _pack_rgba(rgb, alpha)

    # custom: ソフトフェード矩形
    col = np.array(tint if tint is not None else (1.0, 1.0, 1.0), dtype=np.float64)
    edge = np.maximum(np.abs(u), np.abs(v))
    alpha = np.clip((1.0 - edge) / 0.1, 0.0, 1.0)
    rgb = np.broadcast_to(col[None, None, :], (size, size, 3))
    return _pack_rgba(rgb, alpha)


def build_decal_quad(
    center: tuple[float, float, float] | np.ndarray,
    normal: tuple[float, float, float] | np.ndarray,
    size: tuple[float, float] = (1.0, 1.0),
    *,
    up: tuple[float, float, float] | None = None,
    rotation_deg: float = 0.0,
    offset: float = 0.002,
    kind: str = "gaffer_x",
    texture_size: int = 128,
    seed: int = 0,
    tint: tuple[float, float, float] | None = None,
) -> tuple[PrimitiveMesh, np.ndarray]:
    """Zファイト防止の法線オフセット付き投影デカールクワッドとRGBAテクスチャを生成する。"""
    if kind not in VALID_DECAL_KINDS:
        raise ValueError(f"未対応のデカール種別です: {kind} (対応: {VALID_DECAL_KINDS})")
    if offset <= 0.0:
        raise ValueError("Zファイト防止のため offset は正の値 (> 0) を指定してください")
    w, h = float(size[0]), float(size[1])
    if w <= 0.0 or h <= 0.0:
        raise ValueError("size の幅・高さは正の値を指定してください")

    c = np.asarray(center, dtype=np.float64).reshape(3)
    n = unit(np.asarray(normal, dtype=np.float64).reshape(3))
    if up is None:
        ref = np.array([0.0, 0.0, 1.0] if abs(n[1]) > 0.99 else [0.0, 1.0, 0.0], dtype=np.float64)
    else:
        ref = np.asarray(up, dtype=np.float64).reshape(3)
    right = unit(np.cross(ref, n))
    bitan = unit(np.cross(n, right))

    if rotation_deg != 0.0:
        rad = math.radians(rotation_deg)
        cr, sr = math.cos(rad), math.sin(rad)
        right, bitan = cr * right + sr * bitan, -sr * right + cr * bitan

    origin = c + n * float(offset)
    hw, hh = 0.5 * w, 0.5 * h
    pos = np.array(
        [
            origin - hw * right - hh * bitan,
            origin + hw * right - hh * bitan,
            origin + hw * right + hh * bitan,
            origin - hw * right + hh * bitan,
        ],
        dtype=np.float64,
    )
    nrm = np.tile(n, (4, 1))
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    col = np.ones((4, 4), dtype=np.float32)
    ids = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    tan = np.tile(np.array([right[0], right[1], right[2], 1.0], dtype=np.float64), (4, 1))

    mesh = PrimitiveMesh(
        pos=np.ascontiguousarray(pos, dtype=np.float64),
        normal=np.ascontiguousarray(nrm, dtype=np.float64),
        uv=np.ascontiguousarray(uv, dtype=np.float32),
        color=np.ascontiguousarray(col, dtype=np.float32),
        ids=np.ascontiguousarray(ids, dtype=np.uint32),
        tangent=np.ascontiguousarray(tan, dtype=np.float64),
    )
    tex = _generate_decal_texture(kind, size=int(texture_size), seed=int(seed), tint=tint)
    return mesh, tex


def apply_decal_spec(spec: dict) -> dict:
    """JSON 形式のデカール仕様辞書からメッシュ・テクスチャ・Batch を構築する。"""
    center = spec.get("center", spec.get("position", (0.0, 0.0, 0.0)))
    normal = spec.get("normal", (0.0, 1.0, 0.0))
    size = spec.get("size", (1.0, 1.0))
    mesh, tex = build_decal_quad(
        center,
        normal,
        size,
        up=spec.get("up"),
        rotation_deg=float(spec.get("rotation", spec.get("rotationDeg", 0.0))),
        offset=float(spec.get("offset", 0.002)),
        kind=str(spec.get("kind", "gaffer_x")),
        texture_size=int(spec.get("textureSize", 128)),
        seed=int(spec.get("seed", 0)),
        tint=tuple(spec["tint"]) if "tint" in spec and spec["tint"] is not None else None,
    )
    model = SimpleNamespace(texture=lambda info: (tex, 33071, 33071))
    mat = material(
        model,
        {
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": float(spec.get("roughness", 0.65)),
            },
            "alphaMode": "BLEND",
            "doubleSided": False,
        },
        allow_blend=True,
        physical=True,
    )
    return {
        "mesh": mesh,
        "texture": tex,
        "material": mat,
        "batch": mesh.to_batch(mat=mat, owner=str(spec.get("id", "decal"))),
    }


# ---------------------------------------------------------------------------
# Tripo GLB 正規化ローダー ＆ コンタクトシート検査
# ---------------------------------------------------------------------------


def _clone_material(mat: Material) -> Material:
    cloned = type(mat).from_buffer_copy(mat)
    cloned.images = list(getattr(mat, "images", ()))
    return cloned


def normalize_glb_batches(
    batches: list[Batch],
    *,
    height_meters: float | None = None,
    ground_pivot: bool = True,
    roughness_range: tuple[float, float] | None = None,
    albedo_clamp: tuple[float, float] | None = None,
) -> list[Batch]:
    """Tripo 等の外部生成 GLB バッチ群を決定論的に実寸化・底面中心接地・質感クランプする。

    入力の Batch / NumPy 配列は変更せず、新しい Batch リストを返す。
    """
    if not batches:
        return []

    if height_meters is not None and float(height_meters) <= 0.0:
        raise ValueError("height_meters は正の値を指定してください")
    if roughness_range is not None:
        r_lo, r_hi = float(roughness_range[0]), float(roughness_range[1])
        if not (0.0 <= r_lo <= r_hi <= 1.0):
            raise ValueError("roughness_range は 0 <= min <= max <= 1 で指定してください")
    if albedo_clamp is not None:
        a_lo, a_hi = float(albedo_clamp[0]), float(albedo_clamp[1])
        if not (0.0 <= a_lo <= a_hi <= 1.0):
            raise ValueError("albedo_clamp は 0 <= min <= max <= 1 で指定してください")

    all_pos = np.concatenate([np.asarray(b.pos, dtype=np.float64) for b in batches], axis=0)
    bmin = all_pos.min(axis=0)
    bmax = all_pos.max(axis=0)
    extent = bmax - bmin

    scale = 1.0
    if height_meters is not None:
        if extent[1] <= 1e-12:
            raise ValueError("モデルの高さが 0 のため height_meters で正規化できません")
        scale = float(height_meters) / float(extent[1])

    cx = 0.5 * (float(bmin[0]) + float(bmax[0]))
    cz = 0.5 * (float(bmin[2]) + float(bmax[2]))
    min_y = float(bmin[1])

    out: list[Batch] = []
    for b in batches:
        pos = np.asarray(b.pos, dtype=np.float64).copy()
        if ground_pivot:
            pos[:, 0] = (pos[:, 0] - cx) * scale
            pos[:, 1] = (pos[:, 1] - min_y) * scale
            pos[:, 2] = (pos[:, 2] - cz) * scale
        else:
            pos *= scale

        nrm = np.asarray(b.normal, dtype=np.float64).copy()
        nrm = nrm / np.maximum(1e-12, np.linalg.norm(nrm, axis=-1, keepdims=True))

        mat = _clone_material(b.mat)
        if roughness_range is not None:
            r_lo, r_hi = float(roughness_range[0]), float(roughness_range[1])
            # スカラー粗さ係数を [r_lo, r_hi] へ線形リマップ
            mat.roughness = float(r_lo + np.clip(mat.roughness, 0.0, 1.0) * (r_hi - r_lo))
            if mat.metal_rough.pixels and mat.metal_rough.width > 0 and mat.metal_rough.height > 0:
                mr_src = np.ctypeslib.as_array(
                    (ct.c_uint8 * (mat.metal_rough.width * mat.metal_rough.height * 4)).from_address(
                        mat.metal_rough.pixels
                    )
                ).reshape(mat.metal_rough.height, mat.metal_rough.width, 4).copy()
                g = mr_src[..., 1].astype(np.float64) / 255.0
                g_remapped = r_lo + g * (r_hi - r_lo)
                mr_src[..., 1] = np.clip(np.rint(g_remapped * 255.0), 0, 255).astype(np.uint8)
                mat.metal_rough.pixels = mr_src.ctypes.data
                mat.roughness = 1.0
                mat.images.append(mr_src)

        if albedo_clamp is not None:
            a_lo, a_hi = float(albedo_clamp[0]), float(albedo_clamp[1])
            for c in range(3):
                mat.base_factor[c] = float(np.clip(mat.base_factor[c], a_lo, a_hi))
            if mat.base.pixels and mat.base.width > 0 and mat.base.height > 0:
                base_src = np.ctypeslib.as_array(
                    (ct.c_uint8 * (mat.base.width * mat.base.height * 4)).from_address(
                        mat.base.pixels
                    )
                ).reshape(mat.base.height, mat.base.width, 4).copy()
                lo_u8 = int(round(a_lo * 255.0))
                hi_u8 = int(round(a_hi * 255.0))
                base_src[..., :3] = np.clip(base_src[..., :3], lo_u8, hi_u8)
                mat.base.pixels = base_src.ctypes.data
                mat.images.append(base_src)

        out.append(
            Batch(
                pos=np.ascontiguousarray(pos, dtype=np.float64),
                normal=np.ascontiguousarray(nrm, dtype=np.float64),
                uv=b.uv.copy(),
                color=b.color.copy(),
                ids=b.ids.copy(),
                mat=mat,
                mirror=b.mirror,
                owner=b.owner,
                tangent=b.tangent.copy() if b.tangent is not None else None,
                normal_uv=b.normal_uv.copy() if b.normal_uv is not None else None,
                ground_y=float(pos[:, 1].min()) if ground_pivot else b.ground_y,
                slot=b.slot,
            )
        )
    return out


def render_contact_sheet(
    batches: list[Batch],
    *,
    tile_size: int = 128,
    views: int = 4,
    background: tuple[float, float, float] = (0.06, 0.07, 0.10),
) -> np.ndarray:
    """正規化済みバッチ群の多角度ターンテーブル検査コンタクトシート (H, W, 3) uint8 を描画する。"""
    if not batches:
        raise ValueError("batches が空です")
    if views not in (4,):
        raise ValueError("views は 4 (2x2 グリッド) を指定してください")

    all_pos = np.concatenate([b.pos for b in batches], axis=0)
    bmin = all_pos.min(axis=0)
    bmax = all_pos.max(axis=0)
    center = 0.5 * (bmin + bmax)
    radius = max(0.05, float(np.linalg.norm(bmax - bmin)) * 0.5)
    dist = radius / math.tan(math.radians(20.0)) * 1.15

    light = {
        "direction": [-0.35, 0.65, 0.67],
        "color": [1.0, 1.0, 1.0],
        "ambient": 0.35,
        "diffuse": 0.65,
        "shadowMap": 0,
    }
    angles_deg = (0.0, 90.0, 180.0, 270.0)
    tiles = []
    for deg in angles_deg:
        rad = math.radians(deg)
        eye = center + np.array([dist * math.sin(rad), radius * 0.25, dist * math.cos(rad)], dtype=np.float64)
        mvp = camera_matrix(eye, center, 40.0, 1.0, max(0.01, dist - radius * 3.0), dist + radius * 3.0)
        rgb, _ = draw_scene(batches, mvp, tile_size, tile_size, 1, background, light)
        tiles.append(rgb)

    top = np.concatenate([tiles[0], tiles[1]], axis=1)
    bot = np.concatenate([tiles[2], tiles[3]], axis=1)
    return np.ascontiguousarray(np.concatenate([top, bot], axis=0), dtype=np.uint8)
