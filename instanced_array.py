"""パラメトリック・インスタンス群アニメーション（217脚チェア沈降・リング崩壊・破片粉砕・レール開閉・Vフォーメーション）。

1つの基本形状または GLB バッチ群から数百〜数千インスタンスを毎フレーム決定論的に配置し、
同一マテリアルごとに単一 Batch へパッキングして最小ドローコールで高速描画する。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from scene_draw import Batch, place_tangent


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _rot_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return mz @ my @ mx


def evaluate_instance_transforms(spec: dict[str, Any], frame: float, fps: float = 30.0) -> list[np.ndarray]:
    """仕様とフレーム番号から各インスタンスの 4x4 ワールド変換行列リストを決定論的に生成する。"""
    preset = str(spec["preset"])
    origin = np.asarray(spec.get("origin", [0.0, 0.0, 0.0]), dtype=np.float64)
    item_scale = spec.get("itemScale", [1.0, 1.0, 1.0])
    if isinstance(item_scale, (int, float)):
        sx = sy = sz = float(item_scale)
    else:
        sx, sy, sz = float(item_scale[0]), float(item_scale[1]), float(item_scale[2])
    seed = int(spec.get("seed", 0))
    rng = np.random.default_rng(seed)

    start_f = float(spec.get("startFrame", 0.0))
    end_f = float(spec.get("endFrame", start_f + 60.0))
    stagger = float(spec.get("stagger", 0.0))
    amp = float(spec.get("amplitude", 1.0))
    mats: list[np.ndarray] = []

    if preset == "grid_wave":
        rows = max(1, int(spec.get("rows", 14)))
        cols = max(1, int(spec.get("cols", 16)))
        count_limit = int(spec.get("count", rows * cols))
        sp_x = float(spec.get("spacingX", 1.1))
        sp_z = float(spec.get("spacingZ", 1.1))
        sink_y = float(spec.get("sinkY", -1.5))
        wave_speed = float(spec.get("waveSpeed", 0.12))
        idx = 0
        for r in range(rows):
            for c in range(cols):
                if idx >= count_limit:
                    break
                x0 = (c - 0.5 * (cols - 1)) * sp_x
                z0 = (r - 0.5 * (rows - 1)) * sp_z
                dist = math.hypot(x0, z0)
                local_f = float(frame) - dist * stagger
                p = _smoothstep(start_f, end_f, local_f)
                wave = math.sin(dist * 0.65 - (float(frame) / max(1.0, fps)) * wave_speed * 2.0 * math.pi)
                y_off = sink_y * p + 0.08 * amp * wave * (1.0 - 0.5 * p)
                m = np.eye(4, dtype=np.float64)
                m[0, 0], m[1, 1], m[2, 2] = sx, sy, sz
                m[:3, 3] = origin + np.array([x0, y_off, z0], dtype=np.float64)
                mats.append(m)
                idx += 1

    elif preset == "ring_collapse":
        count = max(1, int(spec.get("count", 24)))
        radius = float(spec.get("radius", 4.5))
        gravity = float(spec.get("gravity", -9.81))
        for i in range(count):
            ang = 2.0 * math.pi * (i / float(count))
            local_t = max(0.0, (float(frame) - (start_f + i * stagger)) / max(1.0, fps))
            x0 = radius * math.cos(ang)
            z0 = radius * math.sin(ang)
            y_off = 0.5 * gravity * local_t * local_t * amp
            rot = _rot_xyz(local_t * 1.4 * amp, -ang, local_t * 0.9 * amp)
            m = np.eye(4, dtype=np.float64)
            m[:3, :3] = rot @ np.diag([sx, sy, sz])
            m[:3, 3] = origin + np.array([x0, y_off, z0], dtype=np.float64)
            mats.append(m)

    elif preset == "radial_shatter":
        count = max(1, int(spec.get("count", 64)))
        radius = float(spec.get("radius", 0.6))
        speed = float(spec.get("speed", 4.2)) * amp
        gravity = float(spec.get("gravity", -9.81))
        dirs = rng.normal(size=(count, 3))
        norms = np.maximum(1e-6, np.linalg.norm(dirs, axis=1, keepdims=True))
        dirs = dirs / norms
        speeds = speed * rng.uniform(0.55, 1.35, size=count)
        spins = rng.uniform(-5.0, 5.0, size=(count, 3))
        for i in range(count):
            local_t = max(0.0, (float(frame) - (start_f + (i % 8) * stagger)) / max(1.0, fps))
            pos = origin + dirs[i] * (radius + speeds[i] * local_t)
            pos[1] += 0.5 * gravity * local_t * local_t
            rot = _rot_xyz(*(spins[i] * local_t))
            m = np.eye(4, dtype=np.float64)
            m[:3, :3] = rot @ np.diag([sx, sy, sz])
            m[:3, 3] = pos
            mats.append(m)

    elif preset == "rail_gate":
        count = max(2, int(spec.get("count", 2)))
        closed_x = float(spec.get("closedOffset", 0.8))
        open_x = float(spec.get("openOffset", 3.6))
        sp_z = float(spec.get("spacingZ", 1.5))
        p = _smoothstep(start_f, end_f, float(frame))
        cur_x = closed_x + (open_x - closed_x) * p
        for i in range(count):
            side = -1.0 if (i % 2 == 0) else 1.0
            row = i // 2
            m = np.eye(4, dtype=np.float64)
            m[0, 0], m[1, 1], m[2, 2] = sx, sy, sz
            m[:3, 3] = origin + np.array([side * cur_x, 0.0, -row * sp_z], dtype=np.float64)
            mats.append(m)

    elif preset == "v_formation":
        count = max(1, int(spec.get("count", 9)))
        sp_x = float(spec.get("spacingX", 1.2))
        sp_z = float(spec.get("spacingZ", 1.1))
        for i in range(count):
            if i == 0:
                x0, z0 = 0.0, 0.0
            else:
                wing = (i + 1) // 2
                side = -1.0 if (i % 2 == 1) else 1.0
                x0 = side * wing * sp_x
                z0 = -wing * sp_z
            m = np.eye(4, dtype=np.float64)
            m[0, 0], m[1, 1], m[2, 2] = sx, sy, sz
            m[:3, 3] = origin + np.array([x0, 0.0, z0], dtype=np.float64)
            mats.append(m)

    else:
        raise ValueError(f"未対応の instancedArrays プリセットです: {preset}")

    return mats


def pack_instanced_batches(
    source_batches: list[Batch],
    transforms: list[np.ndarray],
    owner: str,
) -> list[Batch]:
    """複数インスタンスの同一ソース Batch を1ドローコールへ結合して高速描画可能にする。"""
    if not source_batches or not transforms:
        return []
    merged_out: list[Batch] = []
    for sb in source_batches:
        n_v = len(sb.pos)
        n_t = len(sb.ids)
        n_inst = len(transforms)
        pos_all = np.empty((n_v * n_inst, 3), dtype=np.float64)
        nrm_all = np.empty((n_v * n_inst, 3), dtype=np.float64)
        uv_all = np.tile(sb.uv, (n_inst, 1))
        col_all = np.tile(sb.color, (n_inst, 1))
        ids_all = np.empty((n_t * n_inst, 3), dtype=np.uint32)
        tan_all = (
            np.empty((n_v * n_inst, 4), dtype=np.float64)
            if sb.tangent is not None
            else None
        )
        onrm_all = (
            np.empty((n_v * n_inst, 3), dtype=np.float64)
            if sb.outline_normal is not None
            else None
        )
        ow_all = (
            np.ascontiguousarray(np.tile(sb.outline_width, n_inst), np.float32)
            if sb.outline_width is not None
            else None
        )
        for k, world in enumerate(transforms):
            lin = world[:3, :3]
            inv_l = np.linalg.inv(lin)
            flip = bool(np.linalg.det(lin) < 0)
            v0, v1 = k * n_v, (k + 1) * n_v
            t0, t1 = k * n_t, (k + 1) * n_t
            pos_all[v0:v1] = sb.pos @ lin.T + world[:3, 3]
            n_tr = sb.normal @ inv_l
            n_len = np.maximum(1e-12, np.linalg.norm(n_tr, axis=-1, keepdims=True))
            nrm_all[v0:v1] = n_tr / n_len
            tri_ids = sb.ids[:, [0, 2, 1]] if flip else sb.ids
            ids_all[t0:t1] = tri_ids + np.uint32(v0)
            if tan_all is not None:
                tan_all[v0:v1] = place_tangent(sb.tangent, lin, flip)
            if onrm_all is not None:
                on_tr = sb.outline_normal @ inv_l
                on_len = np.maximum(1e-12, np.linalg.norm(on_tr, axis=-1, keepdims=True))
                onrm_all[v0:v1] = on_tr / on_len
        merged_out.append(
            Batch(
                pos=np.ascontiguousarray(pos_all, np.float64),
                normal=np.ascontiguousarray(nrm_all, np.float64),
                uv=np.ascontiguousarray(uv_all, np.float32),
                color=np.ascontiguousarray(col_all, np.float32),
                ids=np.ascontiguousarray(ids_all, np.uint32),
                mat=sb.mat,
                mirror=sb.mirror,
                owner=owner,
                tangent=tan_all,
                normal_uv=np.tile(sb.normal_uv, (n_inst, 1)) if sb.normal_uv is not None else None,
                slot=sb.slot,
                outline_normal=np.ascontiguousarray(onrm_all, np.float64) if onrm_all is not None else None,
                outline_width=ow_all,
                glass=sb.glass,
                mat_name=sb.mat_name,
            )
        )
    return merged_out
