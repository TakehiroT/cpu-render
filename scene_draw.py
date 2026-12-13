"""同じ深度バッファにシーン全体を描き、影と透明面を合成する。"""

import ctypes as ct
from dataclasses import dataclass
from itertools import pairwise, product

import numpy as np

from animation import unit
from lighting import pack_lights
from render import (
    BatchDesc,
    PlaceJob,
    SceneRenderParams,
    ShaftShadowJob,
    Target,
    get_lib,
    material,
    validate_dimensions,
)
from reflection import render_reflections
from volume import Fog, ShaftShadow


@dataclass
class UVSource:
    """面別UVの展開前の頂点に戻すための、プリミティブ別の対応表。"""

    group: object
    vertices: np.ndarray
    count: int


@dataclass
class Batch:
    pos: np.ndarray
    normal: np.ndarray
    uv: np.ndarray
    color: np.ndarray
    ids: np.ndarray
    mat: object
    mirror: bool
    owner: str
    tangent: np.ndarray | None = None
    normal_uv: np.ndarray | None = None
    ground_y: float | None = None
    slot: int | None = None
    outline_normal: np.ndarray | None = None
    outline_width: np.ndarray | None = None
    glass: dict | None = None
    mat_name: str = ""
    uv_source: UVSource | None = None

    def lowest_y(self):
        return self.ground_y if self.ground_y is not None else self.pos[:, 1].min()


def material_uv_batches(batch, faces):
    """複数UVのときだけ角を展開する。面番号と重心座標は全パスのクリップを通して保存される。"""
    if faces is None:
        yield batch
        return
    # 16ビット単位に分け、浮動小数点の頂点属性でも面番号を厳密に表せるようにする。
    # フルMToonが使わない頂点アルファにフラットな面番号を置く。鏡像と深度パスも同じ値を運ぶ。
    group = object()
    for start in range(0, len(batch.ids), 65536):
        end = min(start + 65536, len(batch.ids))
        corners = batch.ids[start:end].ravel()
        count = end - start
        mat = type(batch.mat).from_buffer_copy(batch.mat)
        mat.images = list(batch.mat.images)
        mat.has_face_uv = 1
        for name, coords in faces.items():
            data = coords[start:end]
            getattr(mat, name).face_uv = data.ctypes.data
            mat.images.append(data)
        uv = np.tile(np.array([[0, 0], [1, 0], [0, 1]], np.float32), (count, 1))
        colors = batch.color[corners].copy()
        colors[:, 3] = np.repeat(np.arange(count, dtype=np.float32), 3)
        ids = np.arange(len(corners), dtype=np.uint32).reshape(-1, 3)
        tangent = batch.tangent[corners] if batch.tangent is not None else None
        onrm = batch.outline_normal[corners] if batch.outline_normal is not None else None
        ow = batch.outline_width[corners] if batch.outline_width is not None else None
        yield Batch(batch.pos[corners], batch.normal[corners], uv, colors, ids, mat,
                    batch.mirror, batch.owner, tangent, ground_y=float(batch.lowest_y()), slot=batch.slot,
                    outline_normal=onrm, outline_width=ow, glass=batch.glass, mat_name=batch.mat_name,
                    uv_source=UVSource(group, corners, len(batch.pos)) if tangent is None else None)


def place_tangent(tangent, linear, flip):
    if tangent is None:
        return None
    out = tangent.copy()
    out[:, :3] = tangent[:, :3] @ linear.T
    if flip:
        out[:, 3] *= -1
    return out


def shape_material(name, color, emission, alpha):
    return material(
        None,
        {
            "pbrMetallicRoughness": {"baseColorFactor": [*color, alpha]},
            "emissiveFactor": emission,
            "alphaMode": "BLEND" if alpha < 1 else "OPAQUE",
            "doubleSided": name == "plane",
        },
        allow_blend=True,
    )


def shape(name, color, emission, alpha):
    faces = []
    if name == "plane":
        faces.append([[-0.5, 0, -0.5], [-0.5, 0, 0.5], [0.5, 0, 0.5], [0.5, 0, -0.5]])
    elif name == "box":
        for axis in range(3):
            for side in (-0.5, 0.5):
                face = np.full((4, 3), side)
                face[:, (axis + 1) % 3] = [-0.5, 0.5, 0.5, -0.5]
                face[:, (axis + 2) % 3] = [-0.5, -0.5, 0.5, 0.5]
                faces.append(face)
    else:
        angles = np.arange(32) * 2 * np.pi / 32

        def ring(y, r):
            return np.column_stack(
                [r * np.cos(angles), np.full(32, y), r * np.sin(angles)]
            )

        rings = (
            [ring(-0.5, 0.5), ring(0.5, 0.5)]
            if name == "cylinder"
            else [
                ring(-0.5 * np.cos(t), 0.5 * np.sin(t))
                for t in np.linspace(0, np.pi, 17)
            ]
        )
        for bottom, top in pairwise(rings):
            for i in range(32):
                j = (i + 1) % 32
                faces.append([bottom[i], top[i], top[j], bottom[j]])
        if name == "cylinder":
            faces.extend([rings[0], rings[-1]])
    vertices = []
    normals = []
    indices = []
    for face in faces:
        face = np.asarray(face)
        for j in range(1, len(face) - 1):
            tri = face[[0, j, j + 1]]
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            if np.linalg.norm(normal) < 1e-12:
                continue
            if np.dot(normal, tri.mean(axis=0)) < 0:
                tri = tri[::-1]
                normal = -normal
            indices.append(np.arange(len(vertices), len(vertices) + 3))
            vertices.extend(tri)
            normals.extend(
                [unit(p) for p in tri] if name == "sphere" else [unit(normal)] * 3
            )
    mat = shape_material(name, color, emission, alpha)
    n = len(vertices)
    return Batch(
        np.ascontiguousarray(vertices, np.float64),
        np.ascontiguousarray(normals, np.float64),
        np.zeros((n, 2), np.float32),
        np.ones((n, 4), np.float32),
        np.ascontiguousarray(indices, np.uint32),
        mat,
        False,
        "",
    )


def place(batch, world, owner):
    linear = world[:3, :3]
    inv_l = np.linalg.inv(linear)
    onrm = (
        np.ascontiguousarray(batch.outline_normal @ inv_l, np.float64)
        if batch.outline_normal is not None
        else None
    )
    return Batch(
        np.ascontiguousarray(batch.pos @ linear.T + world[:3, 3], np.float64),
        np.ascontiguousarray(batch.normal @ inv_l, np.float64),
        batch.uv,
        batch.color,
        batch.ids,
        batch.mat,
        batch.mirror ^ bool(np.linalg.det(linear) < 0),
        owner,
        place_tangent(batch.tangent, linear, np.linalg.det(linear) < 0),
        batch.normal_uv, slot=batch.slot,
        outline_normal=onrm, outline_width=batch.outline_width, glass=batch.glass, mat_name=batch.mat_name,
        uv_source=batch.uv_source,
    )


_EYE3 = np.eye(3, dtype=np.float64)
_ZERO3 = np.zeros(3, dtype=np.float64)


def place_many(batches, world, owner):
    if not batches:
        return []
    world_c = np.ascontiguousarray(world, np.float64)
    linear = world_c[:3, :3]
    identity_linear = bool(np.array_equal(linear, _EYE3))
    if identity_linear and np.array_equal(world_c[:3, 3], _ZERO3):
        return [
            Batch(
                np.ascontiguousarray(b.pos, np.float64),
                np.ascontiguousarray(b.normal, np.float64),
                b.uv,
                b.color,
                b.ids,
                b.mat,
                b.mirror,
                owner,
                b.tangent,
                b.normal_uv, slot=b.slot,
                outline_normal=b.outline_normal, outline_width=b.outline_width, glass=b.glass,
                mat_name=b.mat_name, uv_source=b.uv_source,
            )
            for b in batches
        ]
    inv_linear = (
        None
        if identity_linear
        else np.ascontiguousarray(np.linalg.inv(linear), np.float64)
    )
    flip = False if identity_linear else bool(np.linalg.det(linear) < 0)
    n = len(batches)
    jobs = (PlaceJob * n)()
    out_batches = []
    keep = []
    w_ptr = world_c.ctypes.data
    il_ptr = 0 if identity_linear else inv_linear.ctypes.data
    for i, b in enumerate(batches):
        ip = np.ascontiguousarray(b.pos, np.float64)
        inrm = np.ascontiguousarray(b.normal, np.float64)
        op = np.empty_like(ip)
        keep.append(ip)
        j = jobs[i]
        j.n_verts = len(ip)
        j.identity_linear = 1 if identity_linear else 0
        j.in_pos = ip.ctypes.data
        j.world = w_ptr
        j.inv_linear = il_ptr
        j.out_pos = op.ctypes.data
        if identity_linear:
            j.in_normal = 0
            j.out_normal = 0
            onrm = inrm
        else:
            onrm = np.empty_like(inrm)
            keep.append(inrm)
            j.in_normal = inrm.ctypes.data
            j.out_normal = onrm.ctypes.data
        onrm_out = (
            b.outline_normal
            if identity_linear or b.outline_normal is None
            else np.ascontiguousarray(b.outline_normal @ inv_linear, np.float64)
        )
        out_batches.append(
            Batch(op, onrm, b.uv, b.color, b.ids, b.mat, b.mirror ^ flip, owner,
                  b.tangent if identity_linear else place_tangent(b.tangent, linear, flip), b.normal_uv, slot=b.slot,
                  outline_normal=onrm_out, outline_width=b.outline_width, glass=b.glass, mat_name=b.mat_name,
                  uv_source=b.uv_source)
        )
    get_lib().place_batch(jobs, n)
    return out_batches


def _pack_batches(batches, uv_time=0):
    n = len(batches)
    descs = (BatchDesc * n)()
    owner_list = []
    owner_map = {}
    uv_groups = {}
    keep = []
    first = 0
    for i, b in enumerate(batches):
        oidx = owner_map.get(b.owner)
        if oidx is None:
            oidx = len(owner_list)
            owner_map[b.owner] = oidx
            owner_list.append(b.owner)
        pos = np.ascontiguousarray(b.pos, np.float64)
        normal = np.ascontiguousarray(b.normal, np.float64)
        uv = (
            b.uv
            if (b.uv.dtype == np.float32 and b.uv.flags.c_contiguous)
            else np.ascontiguousarray(b.uv, np.float32)
        )
        color = (
            b.color
            if (b.color.dtype == np.float32 and b.color.flags.c_contiguous)
            else np.ascontiguousarray(b.color, np.float32)
        )
        ids = (
            b.ids
            if (b.ids.dtype == np.uint32 and b.ids.flags.c_contiguous)
            else np.ascontiguousarray(b.ids, np.uint32)
        )
        keep.extend((pos, normal, uv, color, ids))
        d = descs[i]
        d.pos = pos.ctypes.data
        d.normal = normal.ctypes.data
        d.uv = uv.ctypes.data
        d.color = color.ctypes.data
        d.indices = ids.ctypes.data
        d.n_verts = len(pos)
        d.n_tris = len(ids)
        d.first_id = first
        d.owner_idx = oidx
        d.mirrored = int(b.mirror)
        d.mat = ct.pointer(b.mat)
        d.uv_time = uv_time
        if b.uv_source is not None and b.mat.style and b.mat.style.contents.hair_reflection > 0:
            source = b.uv_source
            vertices = np.ascontiguousarray(source.vertices, np.uint32)
            if vertices.shape != (len(pos),) or (vertices.size and vertices.max() >= source.count):
                raise ValueError("面別UVの元の頂点番号が不正です")
            keep.append(vertices)
            d.source_vertices = vertices.ctypes.data
            d.source_count = source.count
            d.source_group = uv_groups.setdefault((oidx, source.group, source.count), len(uv_groups))
        if b.tangent is not None:
            tangent = np.ascontiguousarray(b.tangent, np.float64)
            if tangent.shape != (len(pos), 4):
                raise ValueError("接線の頂点数または成分数が不正です")
            keep.append(tangent)
            d.tangent = tangent.ctypes.data
        if b.normal_uv is not None:
            normal_uv = np.ascontiguousarray(b.normal_uv, np.float32)
            if normal_uv.shape != (len(pos), 2):
                raise ValueError("法線マップのUVは頂点数分のVEC2が必要です")
            keep.append(normal_uv)
            d.normal_uv = normal_uv.ctypes.data
        if b.outline_normal is not None:
            onrm = np.ascontiguousarray(b.outline_normal, np.float64)
            if onrm.shape == (len(pos), 3):
                keep.append(onrm)
                d.outline_normal = onrm.ctypes.data
        if b.outline_width is not None:
            ow = np.ascontiguousarray(b.outline_width, np.float32).ravel()
            if len(ow) == len(pos):
                keep.append(ow)
                d.outline_width = ow.ctypes.data
        first += len(ids)
    return descs, owner_list, owner_map, keep


def look_basis(direction):
    z = unit(direction)
    up = [0, 0, 1] if abs(z[1]) > 0.9999 else [0, 1, 0]
    x = unit(np.cross(up, z))
    return np.array([x, np.cross(z, x), z])


def camera_matrix(eye, target, fov, aspect, near, far, *, roll_deg=0.0, lens_shift=(0.0, 0.0)):
    eye, target = np.asarray(eye, dtype=float), np.asarray(target, dtype=float)
    basis = look_basis(eye - target)
    if roll_deg:
        rad = np.deg2rad(float(roll_deg))
        c, s = float(np.cos(rad)), float(np.sin(rad))
        rx = c * basis[0] + s * basis[1]
        ry = -s * basis[0] + c * basis[1]
        basis = np.array([rx, ry, basis[2]])
    view = np.eye(4)
    view[:3, :3] = basis
    view[:3, 3] = -basis @ eye
    sy = 1 / np.tan(np.deg2rad(fov) / 2)
    sx_shift, sy_shift = float(lens_shift[0]), float(lens_shift[1])
    proj = np.array(
        [
            [sy / aspect, 0, -2.0 * sx_shift, 0],
            [0, sy, -2.0 * sy_shift, 0],
            [0, 0, -(far + near) / (far - near), -2 * near * far / (far - near)],
            [0, 0, -1, 0],
        ]
    )
    return proj @ view


AOV_DTYPE = np.dtype(
    [
        ("depth", np.float32),
        ("normal", np.float32, 3),
        ("albedo", np.float32, 3),
        ("batch", np.int32),
    ]
)


def composite_split_screen(
    panel_hdrs,
    *,
    mode="vertical",
    slash_angle_deg=15.0,
    divider_width_px=2.0,
    divider_color=(1.0, 1.0, 1.0),
):
    """2〜3枚のパネル HDR バッファを AA SDF マスクと境界線で合成する（決定論）。"""
    n = len(panel_hdrs)
    if n < 2 or n > 3:
        raise ValueError("splitScreen は 2〜3 パネルのみ対応します")
    h, w, _ = panel_hdrs[0].shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    # 各境界線の SDF（右が正）
    slope = (
        float(np.tan(np.deg2rad(float(slash_angle_deg))))
        if mode in ("diagonal_slash", "slash")
        else 0.0
    )
    cy = h * 0.5
    cuts = [w * (k / float(n)) for k in range(1, n)]
    out = np.asarray(panel_hdrs[0], dtype=np.float64).copy()
    div_mask = np.zeros((h, w), dtype=np.float64)
    half_div = max(0.0, float(divider_width_px) * 0.5)
    inv_norm = 1.0 / float(np.hypot(1.0, slope))
    for k, x_cut in enumerate(cuts):
        sdf = (xx - (x_cut + (yy - cy) * slope)) * inv_norm
        # 1px 幅のアンチエイリアス遷移
        t = np.clip(sdf + 0.5, 0.0, 1.0)
        out = out * (1.0 - t[..., None]) + np.asarray(panel_hdrs[k + 1], dtype=np.float64) * t[..., None]
        if half_div > 0.0:
            dm = np.clip(half_div + 0.5 - np.abs(sdf), 0.0, 1.0)
            div_mask = np.maximum(div_mask, dm)
    if half_div > 0.0:
        dcol = np.asarray(divider_color, dtype=np.float64).reshape(1, 1, 3)
        out = out * (1.0 - div_mask[..., None]) + dcol * div_mask[..., None]
    return np.ascontiguousarray(out, dtype=np.float32)


def capture_opaque(batches, mvp, w, h, samples, *, uv_time=0.0, with_depth=False, diffuse_albedo=False):
    """不透明面とマスク面の代表サンプルだけを取得する。深度は必要な場合のみ別途解決する。"""
    validate_dimensions(w, h, samples)
    descs, owners, _, _refs = _pack_batches(batches, uv_time)
    pixels = np.zeros((h, w), dtype=AOV_DTYPE)
    depth = np.ones((h, w), dtype=np.float32) if with_depth else None
    params = SceneRenderParams()
    params.out_width = w
    params.out_height = h
    params.ss = samples
    params.mvp[:] = np.ascontiguousarray(mvp, np.float64).ravel()
    params.batches = descs
    params.num_batches = len(batches)
    params.num_owners = max(1, len(owners))
    params.probe_owner_idx = -1
    params.aov = pixels.ctypes.data
    params.diffuse_albedo = diffuse_albedo
    if depth is not None:
        params.out_depth = depth.ctypes.data
    if get_lib().render_scene_tiled(ct.byref(params)) != 0:
        return None, None
    return pixels, depth


def apply_glass_refraction(hdr, bg_depth, glass_batches, mvp, w, h, *, exposure=None, glass_exposure=None):
    """1層厚さ画面空間屈折ガラスを背景 HDR 上に決定論合成する。"""
    if not glass_batches or hdr is None:
        return
    glass_aov, glass_depth = capture_opaque(glass_batches, mvp, w, h, 1, with_depth=True)
    if glass_aov is None:
        return
    hit = glass_aov["batch"] > 0
    if bg_depth is not None:
        hit &= glass_depth <= bg_depth + 1e-4
    if not np.any(hit):
        return
    bg = hdr.copy()
    ys, xs = np.nonzero(hit)
    g_nrm = glass_aov["normal"][ys, xs]
    g_z = np.maximum(0.1, glass_aov["depth"][ys, xs])
    g_batch_idx = glass_aov["batch"][ys, xs] - 1
    # ビュー空間法線近似（カメラ右・上方向への射影）
    rot_x = mvp[0, :3] / max(1e-9, float(np.linalg.norm(mvp[0, :3])))
    rot_y = mvp[1, :3] / max(1e-9, float(np.linalg.norm(mvp[1, :3])))
    rot_z = mvp[3, :3] / max(1e-9, float(np.linalg.norm(mvp[3, :3])))
    nx_v = g_nrm @ rot_x
    ny_v = g_nrm @ rot_y
    nz_v = np.clip(np.abs(g_nrm @ rot_z), 0.0, 1.0)
    for b_idx in np.unique(g_batch_idx):
        cfg = glass_batches[int(b_idx)].glass or {}
        ior = float(cfg.get("ior", 1.5))
        thickness = float(cfg.get("thickness", 0.04))
        transmission = float(cfg.get("transmission", 0.92))
        tint = np.asarray(cfg.get("tint", (0.94, 0.98, 1.0)), dtype=np.float32)
        sel = g_batch_idx == b_idx
        py = ys[sel]
        px = xs[sel]
        scale = (1.0 - 1.0 / max(1.01, ior)) * thickness * float(h) / g_z[sel]
        sx = np.clip(np.rint(px + nx_v[sel] * scale).astype(np.int32), 0, w - 1)
        sy = np.clip(np.rint(py - ny_v[sel] * scale).astype(np.int32), 0, h - 1)
        # 手前物体誤参照ガード
        if bg_depth is not None:
            bad = bg_depth[sy, sx] < glass_depth[py, px] - 1e-4
            sx = np.where(bad, px, sx)
            sy = np.where(bad, py, sy)
        refracted = bg[sy, sx] * tint
        if exposure is not None:
            # 屈折先の画素に掛かる露出で、屈折元の明るさが変わらないようにする。
            refracted *= (exposure[sy, sx] / exposure[py, px])[:, None]
        f0 = ((ior - 1.0) / (ior + 1.0)) ** 2
        fresnel = f0 + (1.0 - f0) * np.power(1.0 - nz_v[sel], 5.0)
        refl_col = np.array([0.85, 0.92, 1.0], dtype=np.float32)
        reflected = refl_col * fresnel[:, None]
        if exposure is not None and glass_exposure is not None:
            # 背後の物体に関係なく、反射はガラス面の露出を使う。
            reflected *= (glass_exposure[b_idx] / exposure[py, px])[:, None]
        out_c = refracted * (transmission * (1.0 - fresnel[:, None])) + reflected
        hdr[py, px] = out_c.astype(np.float32)


def submit(raster, batches, mvp, *, blend, probe=None):
    owners = []
    transparent = []
    first = 0
    for b in batches:
        owners.append((first, first + len(b.ids), b.owner))
        clip = b.pos @ mvp[:, :3].T + mvp[:, 3]
        raster.target.probe = (1 + int(b.owner == probe)) if probe is not None else 0
        if b.mat.cutoff != -2:
            raster.draw(clip, b.normal, b.uv, b.color, b.ids, b.mat, first, b.mirror)
        elif blend:
            transparent.append((b, clip, first))
        first += len(b.ids)
    if raster.target.fog:
        raster.lib.fog_opaque.argtypes = [ct.POINTER(Target)]
        raster.lib.fog_opaque.restype = None
        raster.lib.fog_opaque(ct.byref(raster.target))
    if transparent:
        # 遠い三角形から合成する。交差する半透明面では重心順の近似になる。
        depths = np.concatenate(
            [clip[b.ids, 3].mean(axis=1) for b, clip, _ in transparent]
        )
        groups = np.repeat(
            np.arange(len(transparent)), [len(b.ids) for b, _, _ in transparent]
        )
        starts = np.cumsum([0] + [len(b.ids) for b, _, _ in transparent])
        order = np.argsort(-depths, kind="stable")
        # 三角形IDは同じ所有ノードの範囲に維持する。
        for group in np.split(order, np.flatnonzero(np.diff(groups[order])) + 1):
            g = groups[group[0]]
            b, clip, first = transparent[g]
            raster.target.probe = (
                (1 + int(b.owner == probe)) if probe is not None else 0
            )
            raster.draw(
                clip,
                b.normal,
                b.uv,
                b.color,
                b.ids[group - starts[g]],
                b.mat,
                first,
                b.mirror,
            )
    return owners


def _prepare_shaft_shadow_jobs(spec):
    shafts = spec.get("shafts", [])
    active_specs = []
    for idx, beam in enumerate(shafts):
        size = beam.get("shadowMap", 0)
        if size:
            active_specs.append((idx, beam, size))
    if not active_specs:
        return None, [], len(shafts)
    n_jobs = len(active_specs)
    jobs = (ShaftShadowJob * n_jobs)()
    meta = []
    for j_idx, (idx, beam, size) in enumerate(active_specs):
        start = np.asarray(beam["start"], dtype=float)
        delta = np.asarray(beam["end"], dtype=float) - start
        length = float(np.linalg.norm(delta))
        basis = look_basis(-delta)
        radius = float(beam["radius"])
        mvp = np.eye(4)
        mvp[:3, :3] = basis * np.array([1 / radius, 1 / radius, -2 / length])[:, None]
        mvp[:3, 3] = -mvp[:3, :3] @ start
        mvp[2, 3] -= 1
        n = size // 4
        layers = min(129, max(33, int(np.ceil(length / 0.04)) + 1))
        depth_buf = np.empty((size, size), np.float32)
        cov_buf = np.empty((layers, n, n), np.float32)
        first = ct.c_double(0.0)
        has_blk = ct.c_int(0)
        job = jobs[j_idx]
        job.size = size
        job.layers = layers
        job.length = length
        job.mvp[:] = np.ascontiguousarray(mvp, np.float64).ravel()
        job.out_depth = depth_buf.ctypes.data
        job.out_coverage = cov_buf.ctypes.data
        job.out_first_blocker = ct.pointer(first)
        job.out_has_blocker = ct.pointer(has_blk)
        meta.append((idx, basis, n, radius, depth_buf, cov_buf, first, has_blk))
    return jobs, meta, len(shafts)


def _finalize_shaft_shadows(meta, n_shafts):
    shadows = [None] * n_shafts
    for idx, basis, n, radius, depth_buf, cov_buf, first, has_blk in meta:
        if has_blk.value:
            shadows[idx] = ShaftShadow(
                basis[0] * n / (2 * radius),
                -basis[1] * n / (2 * radius),
                float(first.value),
                depth_buf,
                cov_buf,
            )
    return shadows


def shaft_shadows(spec, batches, *, _packed=None):
    shafts = spec.get("shafts", [])
    if not shafts or not batches:
        return [None] * len(shafts)
    jobs, meta, n_shafts = _prepare_shaft_shadow_jobs(spec)
    if jobs is None:
        return [None] * n_shafts

    if _packed is not None:
        descs = _packed[0]
    else:
        descs, _, _, _array_refs = _pack_batches(batches)

    if get_lib().render_shaft_shadows_batch(descs, len(batches), jobs, len(jobs)) != 0:
        raise ValueError("描画コアへの頂点・三角形入力が不正です")
    return _finalize_shaft_shadows(meta, n_shafts)


_ORIG_SHAFT_SHADOWS = shaft_shadows


def draw_scene(
    batches,
    mvp,
    w,
    h,
    samples,
    background,
    light,
    subjects=(),
    *,
    post=None,
    frame=0,
    environment=None,
    environment_strength=1.0,
    capture=None,
    pixel_shading=False,
    scissor=None,
    ao_capsules=None,
    ao_strength=0.0,
    gtao=None,
    tier="scene",
    callouts=None,
    letterbox=None,
    hdr_only=False,
    return_hdr=False,
    aov_mattes_spec=None,
    out_mattes=None,
    volume_v3=None,
):
    validate_dimensions(w, h, samples)
    lib = get_lib()
    gains = glass_gains = None
    if capture is not None and "layer_exposure" in capture:
        gains = np.ascontiguousarray(capture["layer_exposure"], dtype=np.float32)
        if gains.shape != (len(batches) + 1,) or not np.all(np.isfinite(gains) & (gains > 0)):
            raise ValueError("背景と各バッチの露出倍率には正の有限値が必要です")
    glass_batches = [b for b in batches if b.glass is not None]
    if glass_batches:
        if gains is not None:
            is_glass = np.array([b.glass is not None for b in batches])
            glass_gains = gains[1:][is_glass]
            gains = np.concatenate((gains[:1], gains[1:][~is_glass]))
        batches = [b for b in batches if b.glass is None]
    descs, owner_list, owner_map, _array_refs = _pack_batches(batches, light.get("uvTime", 0))
    num_batches = len(batches)
    num_owners = len(owner_list)

    params = SceneRenderParams()
    if environment is not None:
        params.environment = ct.addressof(environment)
        params.environment_strength = environment_strength
    params.out_width = w
    params.out_height = h
    params.ss = samples
    params.background[:] = tuple(background)
    direction = unit(light["direction"])
    params.light[:] = tuple(direction)
    params.light_color[:] = tuple(light["color"])
    params.ambient = light["ambient"]
    params.diffuse = light["diffuse"]
    params.spec_aa = light.get("specularAA", 0.0)

    shadow_depth = None
    shadow_mvp_c = None
    size = light["shadowMap"]
    if size and batches:
        basis = np.ascontiguousarray(look_basis(direction), np.float64)
        if "shadowBounds" in light:
            world_low, world_high = np.asarray(light["shadowBounds"], dtype=float)
            if not (world_high > world_low).all():
                raise ValueError("影の固定範囲は各軸で上限を下限より大きくしてください")
            corners = np.array(list(product(*zip(world_low, world_high)))) @ basis.T
            low, high = corners.min(axis=0) - 0.02, corners.max(axis=0) + 0.02
            # 両端に1テクセルの余白を取り、投影中心を影マップの格子へそろえる。
            texel = (high[:2] - low[:2]) / (size - 2)
            center = np.round((high[:2] + low[:2]) / (2 * texel)) * texel
            low[:2], high[:2] = center - size * texel / 2, center + size * texel / 2
        else:
            pos_ptrs = (ct.c_void_p * num_batches)(*(descs[i].pos for i in range(num_batches)))
            counts = (ct.c_int * num_batches)(*(descs[i].n_verts for i in range(num_batches)))
            low = np.empty(3, np.float64)
            high = np.empty(3, np.float64)
            lib.compute_projected_bounds(
                pos_ptrs,
                counts,
                num_batches,
                basis.ctypes.data,
                low.ctypes.data,
                high.ctypes.data,
            )
            low -= 0.02
            high += 0.02
        scale = np.array([2, 2, -2]) / (high - low)
        shadow_mvp = np.eye(4)
        shadow_mvp[:3, :3] = scale[:, None] * basis
        shadow_mvp[:3, 3] = -scale * (high + low) / 2
        shadow_mvp_c = np.ascontiguousarray(shadow_mvp, np.float64)
        shadow_depth = np.empty((size, size), np.float32)
        params.shadow = shadow_depth.ctypes.data
        params.shadow_size = size
        params.softness = (light.get("shadowSoftness", 0.0) * 0.5 * size *
                           (high[2] - low[2]) / max(high[:2] - low[:2]))
        params.shadow_matrix[:] = (shadow_mvp @ np.linalg.inv(mvp)).ravel()
        params.shadow_bias = max(
            0.0001, 2 * np.max(high[:2] - low[:2]) / size / (high[2] - low[2])
        )

    spot_jobs = ()
    extra = light.get("lights")
    if extra and batches:
        light_descs, spot_jobs, _spot_depths = pack_lights(extra, look_basis)
        params.lights = ct.addressof(light_descs)
        params.num_lights = len(light_descs)

    def with_spots(shaft_jobs, n_sjobs):
        # スポット影は平行光・光束の影と同じ並列実行に載せる。
        if (
            lib.render_shadows_with_spots(
                descs,
                num_batches,
                size if shadow_depth is not None else 0,
                shadow_mvp_c.ctypes.data if shadow_depth is not None else 0,
                shadow_depth.ctypes.data if shadow_depth is not None else 0,
                shaft_jobs,
                n_sjobs,
                ct.addressof(spot_jobs),
                len(spot_jobs),
            )
            != 0
        ):
            raise ValueError("描画コアへの頂点・三角形入力が不正です")

    has_volume = "volume" in light and light["volume"]["density"] > 0
    fog = None
    shadows = ()
    if has_volume and batches and shaft_shadows is _ORIG_SHAFT_SHADOWS:
        shaft_jobs, shaft_meta, n_shafts = _prepare_shaft_shadow_jobs(light["volume"])
        n_sjobs = 0 if shaft_jobs is None else len(shaft_jobs)
        if len(spot_jobs):
            with_spots(shaft_jobs, n_sjobs)
        elif (shadow_depth is not None or n_sjobs > 0) and (
            lib.render_all_shadows(
                descs,
                num_batches,
                size if shadow_depth is not None else 0,
                shadow_mvp_c.ctypes.data if shadow_depth is not None else 0,
                shadow_depth.ctypes.data if shadow_depth is not None else 0,
                shaft_jobs,
                n_sjobs,
            )
            != 0
        ):
            raise ValueError("描画コアへの頂点・三角形入力が不正です")
        shadows = _finalize_shaft_shadows(shaft_meta, n_shafts)
        fog = Fog.compile(light["volume"], mvp, shadows)
        params.fog = ct.addressof(fog)
    else:
        if len(spot_jobs):
            with_spots(None, 0)
        elif shadow_depth is not None and (
            lib.render_depth_tiled(
                size,
                size,
                shadow_mvp_c.ctypes.data,
                descs,
                num_batches,
                shadow_depth.ctypes.data,
            )
            != 0
        ):
            raise ValueError("描画コアへの頂点・三角形入力が不正です")
        if has_volume:
            shadows = shaft_shadows(light["volume"], batches)
            fog = Fog.compile(light["volume"], mvp, shadows)
            params.fog = ct.addressof(fog)

    mvp_c = np.ascontiguousarray(mvp, np.float64)
    params.mvp[:] = mvp_c.ravel()
    params.batches = descs
    params.num_batches = num_batches
    params.num_owners = num_owners
    params.do_blend = 1
    params.probe_owner_idx = -1
    params.pixel_shading = 1 if pixel_shading else 0
    if scissor is not None:
        params.scissor[:] = tuple(int(v) for v in scissor)
    _ao_cap_arr = None
    if ao_capsules and ao_strength > 0.0:
        from render import CapsuleCollider
        _ao_cap_arr = (CapsuleCollider * len(ao_capsules))()
        for ci, cap in enumerate(ao_capsules):
            if isinstance(cap, CapsuleCollider):
                _ao_cap_arr[ci] = cap
            else:
                _ao_cap_arr[ci].a[:] = tuple(float(v) for v in cap["a"])
                _ao_cap_arr[ci].b[:] = tuple(float(v) for v in cap["b"])
                _ao_cap_arr[ci].r = float(cap["r"])
        params.ao_capsules = ct.addressof(_ao_cap_arr)
        params.num_ao_capsules = len(_ao_cap_arr)
        params.ao_strength = float(ao_strength)

    use_gtao = bool(gtao and gtao.get("enabled") and tier != "draft")
    needs_hdr_buf = (
        post is not None
        or bool(glass_batches)
        or use_gtao
        or bool(callouts)
        or bool(volume_v3)
        or hdr_only
        or return_hdr
    )
    needs_depth_buf = (
        (post is not None and post.needs_depth)
        or bool(glass_batches)
        or bool(callouts)
        or bool(volume_v3)
    )
    needs_internal_aov = use_gtao and (
        capture is None or "pixels" not in capture
    )

    rgb = np.empty((h, w, 3), np.uint8)
    owner_vis = np.zeros(max(1, num_owners), np.uint8)
    hdr = None
    depth = None
    if not needs_hdr_buf:
        params.out_rgb_u8 = rgb.ctypes.data
    else:
        hdr = np.zeros((h, w, 3), np.float32) if scissor is not None else np.empty((h, w, 3), np.float32)
        params.out_hdr = hdr.ctypes.data
        params.karis = post.karis if post is not None else 0
        if needs_depth_buf:
            depth = np.ones((h, w), np.float32) if scissor is not None else np.empty((h, w), np.float32)
            params.out_depth = depth.ctypes.data
    params.out_owner_vis = owner_vis.ctypes.data

    internal_aov = None
    if needs_internal_aov:
        internal_aov = np.zeros((h, w), dtype=AOV_DTYPE)
        params.aov = internal_aov.ctypes.data

    full_ids = None
    if (callouts or aov_mattes_spec) and batches:
        full_ids = np.full((h * samples, w * samples), -1, dtype=np.int32)
        params.out_full_ids = full_ids.ctypes.data

    if light.get("reflectors") and batches:
        # 鏡像パスは主パスの前に一度だけ描く。戻り値はバッファの所有者。
        reflectors, _reflection_refs = render_reflections(
            lib,
            params,
            light["reflectors"],
            mvp,
            shadow_mvp_c,
            light["volume"] if fog is not None else None,
            shadows,
            light.get("reflectorTime", 0.0),
        )
        params.reflectors = ct.addressof(reflectors)
        params.num_reflectors = len(reflectors)

    if capture is not None:
        if "pixels" in capture:
            params.aov = capture["pixels"].ctypes.data
        if gains is not None:
            params.layer_exposure = gains.ctypes.data
        if "linear" in capture and post is None:
            # ネイティブのHDR解決とRGB8書き込みは独立しており、同時に要求できる。
            params.out_hdr = capture["linear"].ctypes.data

    if lib.render_scene_tiled(ct.byref(params)) != 0:
        raise ValueError("描画コアへの頂点・三角形入力が不正です")

    params.aov = 0
    params.layer_exposure = 0
    params.out_full_ids = 0
    if capture is not None and "linear" in capture:
        if hdr is not None:
            np.copyto(capture["linear"], hdr)
        else:
            params.out_hdr = 0

    aov_buf = (
        capture["pixels"]
        if (capture is not None and "pixels" in capture)
        else internal_aov
    )
    # 1層屈折ガラス合成（リニア HDR 段、DOF/ブルーム前）
    if glass_batches and hdr is not None:
        exposure = gains[aov_buf["batch"]] if gains is not None and aov_buf is not None else None
        apply_glass_refraction(
            hdr, depth, glass_batches, mvp, w, h, exposure=exposure, glass_exposure=glass_gains
        )

    # 半解像度 2 スケール GTAO（scene ティアのみ）
    if use_gtao and hdr is not None and aov_buf is not None:
        inv_mvp = np.ascontiguousarray(np.linalg.inv(mvp), dtype=np.float64)
        recv_arr = np.ascontiguousarray(
            [float(getattr(b.mat, "ao_receive", 1.0)) for b in batches],
            dtype=np.float32,
        )
        lib.post_gtao(
            hdr.ctypes.data,
            aov_buf.ctypes.data,
            w,
            h,
            inv_mvp.ctypes.data,
            float(gtao.get("radiusSmall", 0.15)),
            float(gtao.get("radiusLarge", 0.60)),
            float(gtao.get("strength", 0.5)),
            recv_arr.ctypes.data if len(recv_arr) else 0,
            len(recv_arr),
        )

    # v3 ボリューメトリック演出: ムービングヘッド光円錐 & 多層 3D カールノイズ煙（リニア HDR・深度遮蔽）
    if volume_v3 and hdr is not None:
        from render import CurlSmoke, VolumeCone

        cones_raw = volume_v3.get("cones") or []
        smokes_raw = volume_v3.get("curlSmoke") or []
        if cones_raw or smokes_raw:
            inv_mvp_v3 = np.ascontiguousarray(np.linalg.inv(mvp), dtype=np.float64)
            eye_v3 = np.ascontiguousarray(volume_v3.get("eye", [0.0, 1.5, 4.0]), dtype=np.float64)
            c_arr = (VolumeCone * len(cones_raw))() if cones_raw else None
            for ci, cspec in enumerate(cones_raw):
                orig = cspec.get("origin", [0.0, 4.0, 0.0])
                if "direction" in cspec:
                    dv = np.asarray(cspec["direction"], dtype=np.float64)
                else:
                    tgt = np.asarray(cspec.get("target", [0.0, 0.0, 0.0]), dtype=np.float64)
                    dv = tgt - np.asarray(orig, dtype=np.float64)
                dn = max(1e-8, float(np.linalg.norm(dv)))
                dv = dv / dn
                col = cspec.get("color", [0.6, 0.85, 1.0])
                half_deg = float(cspec.get("angleDeg", 18.0))
                c_arr[ci] = VolumeCone(
                    (ct.c_float * 3)(float(orig[0]), float(orig[1]), float(orig[2])),
                    (ct.c_float * 3)(float(dv[0]), float(dv[1]), float(dv[2])),
                    (ct.c_float * 3)(float(col[0]), float(col[1]), float(col[2])),
                    float(cspec.get("length", 8.0)),
                    float(np.tan(np.deg2rad(np.clip(half_deg, 1.0, 80.0)))),
                    float(cspec.get("intensity", 1.2)),
                    float(cspec.get("edgeSoftness", 1.8)),
                    float(cspec.get("axialDecay", 0.6)),
                    int(cspec.get("steps", 12 if tier == "draft" else 20)),
                )
            s_arr = (CurlSmoke * len(smokes_raw))() if smokes_raw else None
            t_sec = float(volume_v3.get("time", 0.0))
            for si, sspec in enumerate(smokes_raw):
                bmin = sspec.get("boxMin", [-4.0, 0.0, -4.0])
                bmax = sspec.get("boxMax", [4.0, 3.0, 4.0])
                col = sspec.get("color", [0.55, 0.65, 0.85])
                rcol = sspec.get("rimColor", [0.95, 0.90, 1.0])
                s_arr[si] = CurlSmoke(
                    (ct.c_float * 3)(float(bmin[0]), float(bmin[1]), float(bmin[2])),
                    (ct.c_float * 3)(float(bmax[0]), float(bmax[1]), float(bmax[2])),
                    (ct.c_float * 3)(float(col[0]), float(col[1]), float(col[2])),
                    (ct.c_float * 3)(float(rcol[0]), float(rcol[1]), float(rcol[2])),
                    float(sspec.get("density", 0.18)),
                    float(sspec.get("scale", 0.65)),
                    float(sspec.get("speed", 0.35)),
                    t_sec,
                    float(sspec.get("layerWeight", 1.2)),
                    int(sspec.get("octaves", 1 if tier == "draft" else 2)),
                    int(sspec.get("steps", 10 if tier == "draft" else 18)),
                    int(sspec.get("seed", 0)),
                )
            lib.post_volume_v3(
                hdr.ctypes.data,
                depth.ctypes.data if depth is not None else 0,
                w,
                h,
                inv_mvp_v3.ctypes.data,
                eye_v3.ctypes.data,
                c_arr,
                len(cones_raw),
                s_arr,
                len(smokes_raw),
            )

    subject_mask = None
    aov_mattes = {}
    if (callouts or aov_mattes_spec) and full_ids is not None:
        total_tris = sum(int(descs[i].n_tris) for i in range(len(batches)))
        valid = (full_ids >= 0) & (full_ids < total_tris) if total_tris > 0 else None

        def _coverage_for(predicate):
            if total_tris <= 0 or valid is None:
                return np.zeros((h, w), dtype=np.float32)
            lut = np.zeros(total_tris, dtype=np.bool_)
            any_hit = False
            for i, b in enumerate(batches):
                if predicate(i, b):
                    lo = int(descs[i].first_id)
                    hi = lo + int(descs[i].n_tris)
                    lut[lo:hi] = True
                    any_hit = True
            if not any_hit:
                return np.zeros((h, w), dtype=np.float32)
            hit = np.zeros(full_ids.shape, dtype=np.bool_)
            hit[valid] = lut[full_ids[valid]]
            return hit.reshape(h, samples, w, samples).mean(axis=(1, 3), dtype=np.float32)

        if callouts:
            subj_set = set(subjects)
            subject_mask = _coverage_for(
                lambda _i, b: (b.owner in subj_set) if subj_set else True
            )
        if aov_mattes_spec:
            for m_name, m_cfg in aov_mattes_spec.items():
                nodes_set = set(m_cfg.get("nodes") or ())
                mats_toks = [str(t).lower() for t in (m_cfg.get("materials") or ())]
                slots_set = set(int(s) for s in (m_cfg.get("slots") or ()))

                def _match(_i, b, _ns=nodes_set, _mt=mats_toks, _ss=slots_set):
                    if _ns and b.owner not in _ns:
                        return False
                    if _ss and (b.slot is None or int(b.slot) not in _ss):
                        return False
                    if _mt:
                        mn = (b.mat_name or "").lower()
                        if not any(tok in mn for tok in _mt):
                            return False
                    return True

                aov_mattes[m_name] = _coverage_for(_match)
            if out_mattes is not None:
                out_mattes.update(aov_mattes)
    else:
        if callouts:
            subject_mask = np.zeros((h, w), dtype=np.float32)
        if aov_mattes_spec:
            for m_name in aov_mattes_spec:
                aov_mattes[m_name] = np.zeros((h, w), dtype=np.float32)
            if out_mattes is not None:
                out_mattes.update(aov_mattes)

    if capture is not None and subject_mask is not None:
        capture["subject"] = subject_mask

    if post is not None:
        from post import PostStack

        is_std_post = type(post) is PostStack and type(post).apply is PostStack.apply
        if is_std_post:
            kw = {
                "discard_hdr": not return_hdr and not hdr_only,
                "tier": tier,
                "callouts": callouts,
                "subject_mask": subject_mask,
                "aov_mattes": aov_mattes or None,
                "letterbox": None if hdr_only else letterbox,
                "hdr_only": hdr_only,
            }
        else:
            kw = {}
        if depth is None:
            post.apply(lib, hdr, rgb, frame, **kw)
        else:
            post.apply(lib, hdr, rgb, frame, depth, mvp, **kw)
        params.out_hdr = 0
        params.out_depth = 0
    elif hdr is not None and not hdr_only:
        if callouts:
            from text_overlay import composite_behind_subject_callout
            mask_arr = (
                subject_mask
                if subject_mask is not None
                else np.zeros((h, w), dtype=np.float32)
            )
            for co in callouts:
                if co.get("hdr_mode", True):
                    co_mask = (
                        aov_mattes.get(co["matte"], mask_arr)
                        if (aov_mattes and co.get("matte"))
                        else mask_arr
                    )
                    composite_behind_subject_callout(
                        hdr, depth, co_mask, co["tile"],
                        int(co.get("x", 0)), int(co.get("y", 0)),
                        z_text=co.get("z_text", 0.85),
                        hdr_gain=float(co.get("hdr_gain", 1.6)),
                        chroma_px=float(co.get("chroma_px", 4.0)),
                        hdr_mode=True,
                    )
        lib.post_encode(hdr.ctypes.data, rgb.ctypes.data, w, h, 0, 0, frame)
        if callouts:
            from text_overlay import composite_behind_subject_callout
            mask_arr = (
                subject_mask
                if subject_mask is not None
                else np.zeros((h, w), dtype=np.float32)
            )
            for co in callouts:
                if not co.get("hdr_mode", True):
                    co_mask = (
                        aov_mattes.get(co["matte"], mask_arr)
                        if (aov_mattes and co.get("matte"))
                        else mask_arr
                    )
                    composite_behind_subject_callout(
                        rgb, None, co_mask, co["tile"],
                        int(co.get("x", 0)), int(co.get("y", 0)),
                        chroma_px=float(co.get("chroma_px", 0.0)),
                        hdr_mode=False,
                    )
        if letterbox:
            from text_overlay import apply_letterbox
            np.copyto(
                rgb,
                apply_letterbox(
                    rgb,
                    aspect=letterbox.get("aspect"),
                    slit_open=letterbox.get("slitOpen"),
                    center_y=float(letterbox.get("centerY", 0.5)),
                    feather_px=float(letterbox.get("featherPx", 0.0)),
                ),
            )
    elif letterbox and not hdr_only:
        from text_overlay import apply_letterbox
        np.copyto(
            rgb,
            apply_letterbox(
                rgb,
                aspect=letterbox.get("aspect"),
                slit_open=letterbox.get("slitOpen"),
                center_y=float(letterbox.get("centerY", 0.5)),
                feather_px=float(letterbox.get("featherPx", 0.0)),
            ),
        )

    visible = {owner_list[i] for i in range(num_owners) if owner_vis[i] & 1}
    if any(b.mat.cutoff == -2 for b in batches):
        # 半透明が一切重ならないタイルで不透明可視が確定済みの被写体は、
        # probe モードでも寄与率 >= 1.0 >= (1/255)*ss^2 が数学的に保証されるため再描画不要。
        confirmed = {owner_list[i] for i in range(num_owners) if owner_vis[i] & 2}
        pending = (set(subjects) & owner_map.keys()) - confirmed
        if pending:
            # IDは一画素につき一枚しか残らない。透明物の奥にある被写体は寄与率で判定する。
            params.fog = 0
            params.shadow = 0
            params.lights = 0
            params.num_lights = 0
            params.reflectors = 0
            params.num_reflectors = 0
            params.out_rgb_u8 = 0
            params.out_owner_vis = 0
            hit = ct.c_int(0)
            params.out_probe_hit = ct.addressof(hit)
            for owner in pending:
                visible.discard(owner)
                hit.value = 0
                params.probe_owner_idx = owner_map[owner]
                if lib.render_scene_tiled(ct.byref(params)) != 0:
                    raise ValueError("描画コアへの頂点・三角形入力が不正です")
                if hit.value:
                    visible.add(owner)
    if return_hdr or hdr_only:
        return hdr, visible
    return rgb, visible
