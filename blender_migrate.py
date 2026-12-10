#!/usr/bin/env python3
"""初回1回のみの .blend -> 永続マスター資産抽出・頂点誤差 <=0.1mm 検収ツール。

ランタイム描画では Blender を一切呼び出さず、以下の永続資産を凍結する:
1. Sophia マスター GLB (_OUTLINE_NORMAL / _OUTLINE_WIDTH / JOINTS_0,1 / EA_* / extras.cpuRender)
   + ポスト書き出し頂点インデックス空間で再計算した SurfaceDeform バインド (sophia_bind.json + .bin)
   + ゴールデン姿勢頂点リファレンス (golden_poses.npz) + ハッシュマニフェスト (bake_manifest.json)
2. 光学ダンスバンク (motion_bank.npz + motion_bank.json: ネイティブfps・半球連続quat・接地ラベル)
3. Blender AgX / Filmic 3D LUT (.cube)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

DEFAULT_BLENDER_BIN = "/Applications/Blender.app/Contents/MacOS/Blender"
BIND_RECORD_STRUCT = struct.Struct("<i4f")  # int32 tri, float32 w0, w1, w2, d


def resolve_blender_bin(blender_bin: str | Path | None = None) -> str:
    """None 省略時にデフォルト Blender パスまたは PATH 上の blender を自動解決する。"""
    if blender_bin is not None and str(blender_bin).strip():
        return str(blender_bin)
    if Path(DEFAULT_BLENDER_BIN).exists():
        return DEFAULT_BLENDER_BIN
    found = shutil.which("blender")
    return found if found else DEFAULT_BLENDER_BIN


def _quat_slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """半球連続 slerp (xyzw)。Blender 同梱 Python でも外部依存ゼロで動作する。"""
    ax, ay, az, aw = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    na = math.sqrt(ax * ax + ay * ay + az * az + aw * aw)
    if not math.isfinite(na) or na < 1e-12:
        raise ValueError("長さゼロのクォータニオンです")
    ax /= na; ay /= na; az /= na; aw /= na
    bx, by, bz, bw = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    nb = math.sqrt(bx * bx + by * by + bz * bz + bw * bw)
    if not math.isfinite(nb) or nb < 1e-12:
        raise ValueError("長さゼロのクォータニオンです")
    bx /= nb; by /= nb; bz /= nb; bw /= nb
    cosine = ax * bx + ay * by + az * bz + aw * bw
    if cosine < 0.0:
        cosine = -cosine
        bx, by, bz, bw = -bx, -by, -bz, -bw
    tf = float(t)
    if cosine > 0.9995:
        rx = ax + tf * (bx - ax)
        ry = ay + tf * (by - ay)
        rz = az + tf * (bz - az)
        rw = aw + tf * (bw - aw)
        nr = math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw)
        return np.array((rx / nr, ry / nr, rz / nr, rw / nr), dtype=np.float64)
    cosine = min(1.0, max(-1.0, cosine))
    angle = math.acos(cosine)
    inv_sin = 1.0 / math.sin(angle)
    wa = math.sin((1.0 - tf) * angle) * inv_sin
    wb = math.sin(tf * angle) * inv_sin
    return np.array(
        (wa * ax + wb * bx, wa * ay + wb * by, wa * az + wb * bz, wa * aw + wb * bw),
        dtype=np.float64,
    )


# Sophia 多層瞳レイヤー順 (強膜 0 -> 虹彩 1 -> 瞳孔/リム 2 -> ハイライト 3)
SOPHIA_EYE_LAYER_RULES: tuple[tuple[str, int, float], ...] = (
    ("sclera", 0, 0.0),
    ("white", 0, 0.0),
    ("iris", 1, -1.5e-4),
    ("pupil", 2, -3.0e-4),
    ("rim", 2, -3.0e-4),
    ("highlight", 3, -4.5e-4),
    ("_hl_", 3, -4.5e-4),
    ("star", 3, -4.5e-4),
    ("catchlight", 3, -4.5e-4),
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pure-Python SurfaceDeform バインド構築・評価・シリアライズ
# ---------------------------------------------------------------------------


def _triangle_normals(src_pos: np.ndarray, src_tris: np.ndarray) -> np.ndarray:
    v0 = src_pos[src_tris[:, 0]]
    v1 = src_pos[src_tris[:, 1]]
    v2 = src_pos[src_tris[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(n, axis=1, keepdims=True)
    safe = np.where(lens > 1e-12, lens, 1.0)
    n_hat = n / safe
    n_hat = np.where(lens > 1e-12, n_hat, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    return n_hat


def _closest_point_on_triangles_batch(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """1点 p (3,) から複数三角形 (M, 3) への最近傍点と重心座標 (w0, w1, w2) を厳密計算する。

    Ericson, *Real-Time Collision Detection*, Section 5.1.5 の Voronoi 領域分類をベクトル化実装。
    Returns:
        dist2: (M,) 二乗距離
        w0, w1, w2: (M,) 重心座標 (w0 + w1 + w2 == 1, 各 >= 0)
    """
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    m = a.shape[0]
    w0 = np.zeros(m, dtype=np.float64)
    w1 = np.zeros(m, dtype=np.float64)
    w2 = np.zeros(m, dtype=np.float64)
    assigned = np.zeros(m, dtype=bool)

    # Region A (vertex a)
    mask_a = (d1 <= 0.0) & (d2 <= 0.0)
    w0[mask_a] = 1.0
    assigned |= mask_a

    # Region B (vertex b)
    mask_b = (~assigned) & (d3 >= 0.0) & (d4 <= d3)
    w1[mask_b] = 1.0
    assigned |= mask_b

    # Region AB (edge ab)
    vc = d1 * d4 - d3 * d2
    mask_ab = (~assigned) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    denom_ab = np.where(mask_ab, d1 - d3, 1.0)
    v_ab = np.where(np.abs(denom_ab) > 1e-18, d1 / denom_ab, 0.0)
    v_ab = np.clip(v_ab, 0.0, 1.0)
    w0[mask_ab] = 1.0 - v_ab[mask_ab]
    w1[mask_ab] = v_ab[mask_ab]
    assigned |= mask_ab

    # Region C (vertex c)
    mask_c = (~assigned) & (d6 >= 0.0) & (d5 <= d6)
    w2[mask_c] = 1.0
    assigned |= mask_c

    # Region AC (edge ac)
    vb = d5 * d2 - d1 * d6
    mask_ac = (~assigned) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    denom_ac = np.where(mask_ac, d2 - d6, 1.0)
    v_ac = np.where(np.abs(denom_ac) > 1e-18, d2 / denom_ac, 0.0)
    v_ac = np.clip(v_ac, 0.0, 1.0)
    w0[mask_ac] = 1.0 - v_ac[mask_ac]
    w2[mask_ac] = v_ac[mask_ac]
    assigned |= mask_ac

    # Region BC (edge bc)
    va = d3 * d6 - d5 * d4
    mask_bc = (~assigned) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    denom_bc = np.where(mask_bc, (d4 - d3) + (d5 - d6), 1.0)
    v_bc = np.where(np.abs(denom_bc) > 1e-18, (d4 - d3) / denom_bc, 0.0)
    v_bc = np.clip(v_bc, 0.0, 1.0)
    w1[mask_bc] = 1.0 - v_bc[mask_bc]
    w2[mask_bc] = v_bc[mask_bc]
    assigned |= mask_bc

    # Inside triangle face
    mask_in = ~assigned
    if np.any(mask_in):
        denom = np.where(mask_in, va + vb + vc, 1.0)
        safe = np.where(np.abs(denom) > 1e-18, denom, 1.0)
        v = np.clip(vb / safe, 0.0, 1.0)
        w = np.clip(vc / safe, 0.0, 1.0)
        u = np.clip(1.0 - v - w, 0.0, 1.0)
        s = u + v + w
        s = np.where(s > 1e-18, s, 1.0)
        w0[mask_in] = u[mask_in] / s[mask_in]
        w1[mask_in] = v[mask_in] / s[mask_in]
        w2[mask_in] = w[mask_in] / s[mask_in]

    q = w0[:, None] * a + w1[:, None] * b + w2[:, None] * c
    diff = p - q
    dist2 = np.einsum("ij,ij->i", diff, diff)
    return dist2, w0, w1, w2


def compute_surface_binds(
    src_pos: np.ndarray,
    src_tris: np.ndarray,
    dst_pos: np.ndarray,
) -> dict[str, np.ndarray]:
    """ポスト書き出し頂点空間で最近傍三角形 SurfaceDeform バインド (tri, w0, w1, w2, d) を構築する。"""
    sp = np.asarray(src_pos, dtype=np.float64)
    st = np.asarray(src_tris, dtype=np.int32)
    dp = np.asarray(dst_pos, dtype=np.float64)
    if sp.ndim != 2 or sp.shape[1] != 3 or len(sp) == 0:
        raise ValueError(f"src_pos は (N, 3) の非空配列が必要です: {sp.shape}")
    if st.ndim != 2 or st.shape[1] != 3 or len(st) == 0:
        raise ValueError(f"src_tris は (M, 3) の非空配列が必要です: {st.shape}")
    if dp.ndim != 2 or dp.shape[1] != 3:
        raise ValueError(f"dst_pos は (K, 3) 配列が必要です: {dp.shape}")
    if not (np.isfinite(sp).all() and np.isfinite(dp).all()):
        raise ValueError("頂点座標に非有限値が含まれています")
    if int(st.min()) < 0 or int(st.max()) >= len(sp):
        raise ValueError("src_tris のインデックスが src_pos の範囲外です")

    n_dst = len(dp)
    tri_out = np.empty(n_dst, dtype=np.int32)
    w0_out = np.empty(n_dst, dtype=np.float32)
    w1_out = np.empty(n_dst, dtype=np.float32)
    w2_out = np.empty(n_dst, dtype=np.float32)
    d_out = np.empty(n_dst, dtype=np.float32)

    a = sp[st[:, 0]]
    b = sp[st[:, 1]]
    c = sp[st[:, 2]]
    n_hat = _triangle_normals(sp, st)

    # 三角形 AABB を使った高速候補枝刈り（大規模メッシュでも高速・厳密同一結果）
    tri_min = np.minimum(np.minimum(a, b), c)
    tri_max = np.maximum(np.maximum(a, b), c)
    centroids = (a + b + c) / 3.0
    use_prune = len(st) > 256

    for i in range(n_dst):
        p = dp[i]
        if use_prune:
            # 最近重心までの距離を上界として AABB 外の三角形を安全に除外
            c_dist2 = np.einsum("ij,ij->i", centroids - p, centroids - p)
            best_c = int(np.argmin(c_dist2))
            upper2 = float(c_dist2[best_c]) + 1e-12
            clamped = np.clip(p, tri_min, tri_max)
            box_d2 = np.einsum("ij,ij->i", clamped - p, clamped - p)
            cand = np.flatnonzero(box_d2 <= upper2)
            if len(cand) == 0:
                cand = np.array([best_c], dtype=np.int64)
            dist2, bw0, bw1, bw2 = _closest_point_on_triangles_batch(
                p, a[cand], b[cand], c[cand]
            )
            local_best = int(np.argmin(dist2))
            t_idx = int(cand[local_best])
            rw0, rw1, rw2 = float(bw0[local_best]), float(bw1[local_best]), float(bw2[local_best])
        else:
            dist2, bw0, bw1, bw2 = _closest_point_on_triangles_batch(p, a, b, c)
            t_idx = int(np.argmin(dist2))
            rw0, rw1, rw2 = float(bw0[t_idx]), float(bw1[t_idx]), float(bw2[t_idx])

        q = rw0 * a[t_idx] + rw1 * b[t_idx] + rw2 * c[t_idx]
        d_val = float(np.dot(p - q, n_hat[t_idx]))
        tri_out[i] = t_idx
        w0_out[i] = rw0
        w1_out[i] = rw1
        w2_out[i] = rw2
        d_out[i] = d_val

    return {
        "tri": tri_out,
        "w0": w0_out,
        "w1": w1_out,
        "w2": w2_out,
        "d": d_out,
    }


def eval_surface_binds(
    src_pos: np.ndarray,
    src_tris: np.ndarray,
    binds: Mapping[str, np.ndarray],
    *,
    return_normals: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """SurfaceDeform バインドを評価し p = w0*P0 + w1*P1 + w2*P2 + d*n_hat を返す。"""
    sp = np.asarray(src_pos, dtype=np.float64)
    st = np.asarray(src_tris, dtype=np.int32)
    tri = np.asarray(binds["tri"], dtype=np.int32)
    w0 = np.asarray(binds["w0"], dtype=np.float64)
    w1 = np.asarray(binds["w1"], dtype=np.float64)
    w2 = np.asarray(binds["w2"], dtype=np.float64)
    d = np.asarray(binds["d"], dtype=np.float64)

    n_hat = _triangle_normals(sp, st)[tri]
    p0 = sp[st[tri, 0]]
    p1 = sp[st[tri, 1]]
    p2 = sp[st[tri, 2]]
    out = (
        w0[:, None] * p0
        + w1[:, None] * p1
        + w2[:, None] * p2
        + d[:, None] * n_hat
    )
    if return_normals:
        return out, n_hat
    return out


def save_surface_binds(
    json_path: str | Path,
    binds_by_mesh: Mapping[str, Mapping[str, Any]],
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """SurfaceDeform バインド群を sophia_bind.json + .bin へ決定論シリアライズする。"""
    jpath = Path(json_path)
    jpath.parent.mkdir(parents=True, exist_ok=True)
    bpath = jpath.with_suffix(".bin")

    chunks: list[bytes] = []
    meshes_meta: dict[str, Any] = {}
    byte_offset = 0

    for mesh_name in sorted(binds_by_mesh.keys()):
        entry = binds_by_mesh[mesh_name]
        tri = np.asarray(entry["tri"], dtype=np.int32)
        w0 = np.asarray(entry["w0"], dtype=np.float32)
        w1 = np.asarray(entry["w1"], dtype=np.float32)
        w2 = np.asarray(entry["w2"], dtype=np.float32)
        d = np.asarray(entry["d"], dtype=np.float32)
        count = len(tri)
        rec_dtype = np.dtype(
            [("tri", "<i4"), ("w0", "<f4"), ("w1", "<f4"), ("w2", "<f4"), ("d", "<f4")]
        )
        buf = np.empty(count, dtype=rec_dtype)
        buf["tri"] = tri
        buf["w0"] = w0
        buf["w1"] = w1
        buf["w2"] = w2
        buf["d"] = d
        raw = buf.tobytes()
        chunks.append(raw)
        meshes_meta[mesh_name] = {
            "sourceMesh": entry.get("sourceMesh", ""),
            "vertexCount": count,
            "byteOffset": byte_offset,
            "byteLength": len(raw),
        }
        byte_offset += len(raw)

    bin_bytes = b"".join(chunks)
    bpath.write_bytes(bin_bytes)
    bin_sha = sha256_bytes(bin_bytes)

    doc = {
        "version": 1,
        "recordFormat": "<i4f",
        "recordSize": BIND_RECORD_STRUCT.size,
        "binFile": bpath.name,
        "binSha256": bin_sha,
        "meshes": meshes_meta,
        "metadata": metadata or {},
    }
    jpath.write_text(json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "json": str(jpath),
        "bin": str(bpath),
        "binSha256": bin_sha,
        "jsonSha256": sha256_file(jpath),
    }


def load_surface_binds(json_path: str | Path) -> dict[str, Any]:
    """sophia_bind.json + .bin を読み込み SHA-256 を検証して復元する。"""
    jpath = Path(json_path)
    doc = json.loads(jpath.read_text(encoding="utf-8"))
    bpath = jpath.parent / doc["binFile"]
    raw = bpath.read_bytes()
    actual_sha = sha256_bytes(raw)
    if "binSha256" in doc and actual_sha != doc["binSha256"]:
        raise ValueError(
            f"SurfaceDeform バイナリの SHA-256 不一致: expected={doc['binSha256']} actual={actual_sha}"
        )
    rec_dtype = np.dtype(
        [("tri", "<i4"), ("w0", "<f4"), ("w1", "<f4"), ("w2", "<f4"), ("d", "<f4")]
    )
    meshes: dict[str, dict[str, Any]] = {}
    for mesh_name, info in doc.get("meshes", {}).items():
        off = int(info["byteOffset"])
        blen = int(info["byteLength"])
        count = int(info["vertexCount"])
        arr = np.frombuffer(raw, dtype=rec_dtype, count=count, offset=off)
        if arr.nbytes != blen:
            raise ValueError(f"{mesh_name}: バイト長が一致しません ({arr.nbytes} != {blen})")
        meshes[mesh_name] = {
            "sourceMesh": info.get("sourceMesh", ""),
            "tri": arr["tri"].copy(),
            "w0": arr["w0"].copy(),
            "w1": arr["w1"].copy(),
            "w2": arr["w2"].copy(),
            "d": arr["d"].copy(),
        }
    return {
        "version": doc.get("version", 1),
        "metadata": doc.get("metadata", {}),
        "binSha256": actual_sha,
        "meshes": meshes,
    }


# ---------------------------------------------------------------------------
# 頂点忠実度検収ゲート (<= 0.1mm = 1e-4 m)
# ---------------------------------------------------------------------------


def verify_vertex_fidelity(
    ref_npz: str | Path | Mapping[str, np.ndarray] | np.ndarray,
    actual_verts: Mapping[str, np.ndarray] | np.ndarray,
    max_error_m: float = 1e-4,
) -> dict[str, Any]:
    """リファレンス頂点座標と実測頂点座標の最大誤差を <= max_error_m (既定 0.1mm) で検収する。"""
    if max_error_m < 0 or not math.isfinite(max_error_m):
        raise ValueError(f"max_error_m は非負の有限値が必要です: {max_error_m}")

    if isinstance(ref_npz, (str, Path)):
        with np.load(ref_npz) as data:
            ref_map = {k: np.asarray(data[k], dtype=np.float64) for k in data.files}
    elif isinstance(ref_npz, Mapping):
        ref_map = {k: np.asarray(v, dtype=np.float64) for k, v in ref_npz.items()}
    else:
        ref_map = {"default": np.asarray(ref_npz, dtype=np.float64)}

    if isinstance(actual_verts, Mapping):
        act_map = {k: np.asarray(v, dtype=np.float64) for k, v in actual_verts.items()}
    else:
        if len(ref_map) != 1:
            raise ValueError(
                f"ref_npz に複数ポーズ ({sorted(ref_map)}) があるため actual_verts も dict で指定してください"
            )
        only_key = next(iter(ref_map))
        act_map = {only_key: np.asarray(actual_verts, dtype=np.float64)}

    if not ref_map:
        raise ValueError("ref_npz に比較対象のポーズが含まれていません")

    poses_report: dict[str, dict[str, Any]] = {}
    overall_max = 0.0
    all_passed = True

    for pose_name in sorted(ref_map.keys()):
        if pose_name not in act_map:
            raise ValueError(f"actual_verts にポーズ '{pose_name}' がありません")
        r = ref_map[pose_name]
        a = act_map[pose_name]
        if r.shape != a.shape or r.ndim != 2 or r.shape[1] != 3:
            raise ValueError(
                f"ポーズ '{pose_name}' の頂点形状が一致しません: ref={r.shape}, actual={a.shape}"
            )
        if not (np.isfinite(r).all() and np.isfinite(a).all()):
            raise ValueError(f"ポーズ '{pose_name}' に非有限値が含まれています")

        errs = np.linalg.norm(a - r, axis=1)
        if len(errs) == 0:
            max_e = mean_e = p99_e = 0.0
            worst_i = -1
        else:
            worst_i = int(np.argmax(errs))
            max_e = float(errs[worst_i])
            mean_e = float(np.mean(errs))
            p99_e = float(np.percentile(errs, 99))
        passed = max_e <= max_error_m
        overall_max = max(overall_max, max_e)
        all_passed = all_passed and passed
        poses_report[pose_name] = {
            "vertex_count": int(len(errs)),
            "max_error_m": max_e,
            "mean_error_m": mean_e,
            "p99_error_m": p99_e,
            "worst_vertex": worst_i,
            "passed": passed,
        }

    return {
        "passed": all_passed,
        "max_error_m": overall_max,
        "threshold_m": float(max_error_m),
        "poses": poses_report,
    }


# ---------------------------------------------------------------------------
# 光学ダンスバンク (.motion_bank.npz + .json) I/O & 半球連続クォータニオン
# ---------------------------------------------------------------------------


def ensure_hemisphere_continuity(quats: np.ndarray) -> np.ndarray:
    """フレーム軸 (axis=0) に沿ってクォータニオンを正規化し、隣接フレームの符号を揃える (dot >= 0)。"""
    arr = np.asarray(quats, dtype=np.float64).copy()
    if arr.ndim < 2 or arr.shape[-1] != 4:
        raise ValueError(f"クォータニオン配列は (..., 4) 形状が必要です: {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("クォータニオン配列に非有限値が含まれています")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("長さゼロのクォータニオンが含まれています")
    arr /= norms
    for f in range(1, arr.shape[0]):
        dots = np.sum(arr[f] * arr[f - 1], axis=-1)
        flip = dots < 0.0
        if np.any(flip):
            if arr.ndim == 2:
                arr[f] = -arr[f]
            else:
                arr[f, flip] = -arr[f, flip]
    return arr


@dataclass
class MotionBankClip:
    name: str
    fps: float
    bones: list[str]
    rotations: np.ndarray  # (F, B, 4) float64 xyzw hemisphere-continuous
    hips_translation: np.ndarray  # (F, 3) float64 meters
    loop_range: tuple[int, int]
    foot_contacts: np.ndarray | None = None  # (F, 2) uint8 [left, right]
    euler_orders: dict[str, str] | None = None

    @property
    def frame_count(self) -> int:
        return int(self.rotations.shape[0])

    @property
    def step(self) -> float:
        return 1.0 / max(1e-6, float(self.fps))

    @property
    def duration(self) -> float:
        return max(0, self.frame_count - 1) * self.step

    def sample_frame(self, frame_float: float) -> tuple[np.ndarray, np.ndarray]:
        """浮動小数フレーム時刻で半球連続 slerp 回転 (B, 4) と線形 hips 位置 (3,) を返す。"""
        n = self.frame_count
        if n == 0:
            raise ValueError(f"クリップ '{self.name}' のフレーム数が 0 です")
        u = float(np.clip(frame_float, 0.0, float(n - 1)))
        f0 = int(math.floor(u))
        f1 = min(f0 + 1, n - 1)
        frac = u - f0
        if frac <= 1e-12 or f0 == f1:
            return self.rotations[f0].copy(), self.hips_translation[f0].copy()
        n_bones = len(self.bones)
        rots = np.empty((n_bones, 4), dtype=np.float64)
        r0 = self.rotations[f0]
        r1 = self.rotations[f1]
        for b in range(n_bones):
            rots[b] = _quat_slerp(r0[b], r1[b], frac)
        trans = (1.0 - frac) * self.hips_translation[f0] + frac * self.hips_translation[f1]
        return rots, trans

    def sample(self, time_sec: float) -> tuple[np.ndarray, np.ndarray]:
        return self.sample_frame(float(time_sec) * float(self.fps))


@dataclass
class MotionBank:
    meta: dict[str, Any]
    clips: dict[str, MotionBankClip]
    source_hash: str
    path: Path

    def clip(self, name: str | None = None) -> MotionBankClip:
        if name is None:
            if not self.clips:
                raise ValueError("モーションバンクにクリップがありません")
            return self.clips[next(iter(self.clips))]
        if name not in self.clips:
            raise KeyError(f"モーションバンクにクリップ '{name}' がありません: {sorted(self.clips)}")
        return self.clips[name]


def save_motion_bank(
    out_dir: str | Path,
    clips: Mapping[str, Mapping[str, Any]],
    *,
    source_blend: str | Path | None = None,
    blender_version: str = "",
    license_info: dict[str, Any] | None = None,
    bank_name: str = "motion_bank",
) -> dict[str, Any]:
    """モーションクリップ群をネイティブ fps・半球連続 quat・接地ラベル付きで保存する。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / f"{bank_name}.npz"
    json_path = out / f"{bank_name}.json"

    arrays: dict[str, np.ndarray] = {}
    clips_meta: dict[str, Any] = {}

    for clip_name in sorted(clips.keys()):
        c = clips[clip_name]
        fps = float(c["fps"])
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"{clip_name}: fps は正の有限値が必要です")
        bones = list(c["bones"])
        rots = ensure_hemisphere_continuity(c["rotations"]).astype(np.float32)
        hips = np.asarray(c["hips_translation"], dtype=np.float32)
        if rots.ndim != 3 or rots.shape[1] != len(bones) or rots.shape[2] != 4:
            raise ValueError(
                f"{clip_name}: rotations は (F, {len(bones)}, 4) が必要です: {rots.shape}"
            )
        n_frames = int(rots.shape[0])
        if hips.shape != (n_frames, 3) or not np.isfinite(hips).all():
            raise ValueError(
                f"{clip_name}: hips_translation は ({n_frames}, 3) の有限配列が必要です: {hips.shape}"
            )
        loop_range = c.get("loop_range")
        if loop_range is None:
            lr = [0, max(0, n_frames - 1)]
        else:
            lr = [int(loop_range[0]), int(loop_range[1])]

        prefix = f"clip__{clip_name}__"
        arrays[prefix + "rotations"] = rots
        arrays[prefix + "hips_translation"] = hips

        has_contacts = c.get("foot_contacts") is not None
        if has_contacts:
            fc = np.asarray(c["foot_contacts"], dtype=np.uint8)
            if fc.shape != (n_frames, 2):
                raise ValueError(f"{clip_name}: foot_contacts は ({n_frames}, 2) が必要です")
            arrays[prefix + "foot_contacts"] = fc

        clips_meta[clip_name] = {
            "fps": fps,
            "frames": n_frames,
            "bones": bones,
            "loop_range": lr,
            "has_foot_contacts": has_contacts,
            "euler_orders": dict(c.get("euler_orders") or {}),
        }

    np.savez(npz_path, **arrays)
    npz_sha = sha256_file(npz_path)

    meta = {
        "version": 1,
        "npzFile": npz_path.name,
        "npzSha256": npz_sha,
        "sourceBlend": str(source_blend) if source_blend else None,
        "sourceBlendSha256": (
            sha256_file(source_blend)
            if source_blend and Path(source_blend).is_file()
            else None
        ),
        "blenderVersion": blender_version,
        "license": license_info or {},
        "clips": clips_meta,
    }
    json_path.write_text(
        json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "npz": str(npz_path),
        "json": str(json_path),
        "sha256": npz_sha,
        "clips": sorted(clips_meta.keys()),
    }


def load_motion_bank(path: str | Path) -> MotionBank:
    """motion_bank.json (または .npz / 親ディレクトリ) を読み込み検証済み MotionBank を返す。"""
    p = Path(path)
    if p.is_dir():
        jpath = p / "motion_bank.json"
    elif p.suffix == ".npz":
        jpath = p.with_suffix(".json")
    else:
        jpath = p
    if not jpath.is_file():
        raise FileNotFoundError(f"モーションバンク定義が見つかりません: {jpath}")

    meta = json.loads(jpath.read_text(encoding="utf-8"))
    npz_path = jpath.parent / meta["npzFile"]
    if not npz_path.is_file():
        raise FileNotFoundError(f"モーションバンク配列が見つかりません: {npz_path}")

    actual_sha = sha256_file(npz_path)
    if "npzSha256" in meta and actual_sha != meta["npzSha256"]:
        raise ValueError(
            f"モーションバンク NPZ の SHA-256 不一致: expected={meta['npzSha256']} actual={actual_sha}"
        )

    clips: dict[str, MotionBankClip] = {}
    with np.load(npz_path) as data:
        for clip_name, info in meta.get("clips", {}).items():
            prefix = f"clip__{clip_name}__"
            rots = ensure_hemisphere_continuity(data[prefix + "rotations"])
            hips = np.asarray(data[prefix + "hips_translation"], dtype=np.float64)
            fc = (
                np.asarray(data[prefix + "foot_contacts"], dtype=np.uint8)
                if info.get("has_foot_contacts") and (prefix + "foot_contacts") in data
                else None
            )
            lr = info.get("loop_range", [0, max(0, len(rots) - 1)])
            clips[clip_name] = MotionBankClip(
                name=clip_name,
                fps=float(info["fps"]),
                bones=list(info["bones"]),
                rotations=rots,
                hips_translation=hips,
                loop_range=(int(lr[0]), int(lr[1])),
                foot_contacts=fc,
                euler_orders=dict(info.get("euler_orders") or {}),
            )

    combined_hash = sha256_bytes((jpath.read_bytes() + actual_sha.encode("ascii")))
    return MotionBank(meta=meta, clips=clips, source_hash=combined_hash, path=jpath)


# ---------------------------------------------------------------------------
# ベイクマニフェスト生成・検証
# ---------------------------------------------------------------------------


def write_bake_manifest(
    out_dir: str | Path,
    *,
    blend_path: str | Path | None = None,
    blender_version: str = "",
    script_text: str = "",
    glb_path: str | Path | None = None,
    bind_path: str | Path | None = None,
    golden_poses_path: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "bake_manifest.json"
    files: dict[str, dict[str, Any]] = {}
    for label, fpath in (
        ("glb", glb_path),
        ("bind", bind_path),
        ("golden_poses", golden_poses_path),
    ):
        if fpath is not None and Path(fpath).is_file():
            fp = Path(fpath)
            files[label] = {
                "file": fp.name,
                "sha256": sha256_file(fp),
                "bytes": fp.stat().st_size,
            }
    doc = {
        "version": 1,
        "blendPath": str(blend_path) if blend_path else None,
        "blendSha256": (
            sha256_file(blend_path)
            if blend_path and Path(blend_path).is_file()
            else None
        ),
        "blenderVersion": blender_version,
        "scriptSha256": sha256_bytes(script_text.encode("utf-8")) if script_text else None,
        "files": files,
        "extra": extra or {},
    }
    manifest_path.write_text(
        json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def verify_bake_manifest(manifest_path: str | Path) -> dict[str, Any]:
    mpath = Path(manifest_path)
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    results: dict[str, dict[str, Any]] = {}
    all_ok = True
    for label, info in doc.get("files", {}).items():
        fp = mpath.parent / info["file"]
        exists = fp.is_file()
        actual = sha256_file(fp) if exists else None
        matched = exists and (actual == info["sha256"])
        all_ok = all_ok and matched
        results[label] = {
            "file": info["file"],
            "exists": exists,
            "expected": info["sha256"],
            "actual": actual,
            "matched": matched,
        }
    return {"passed": all_ok, "manifest": str(mpath), "files": results}


# ---------------------------------------------------------------------------
# 埋め込みヘッドレス Blender スクリプト生成・実行
# ---------------------------------------------------------------------------


def build_sophia_export_script(config: dict[str, Any]) -> str:
    """Sophia-Master-R94-V5_10-Rest.blend 用の埋め込み Blender Python スクリプトを生成する。"""
    cfg_json = json.dumps(config, ensure_ascii=False, sort_keys=True)
    return f'''# Auto-generated by blender_migrate.py (Sophia Master Exporter)
import hashlib
import json
import math
import shutil
import struct
import sys
from pathlib import Path

import bpy
import numpy as np

CONFIG = json.loads({cfg_json!r})
OUT_DIR = Path(CONFIG["out_dir"])
OUT_DIR.mkdir(parents=True, exist_ok=True)
GLB_PATH = OUT_DIR / CONFIG.get("glb_name", "sophia_master_v5_10.glb")
BIND_JSON_PATH = OUT_DIR / CONFIG.get("bind_name", "sophia_bind.json")
GOLDEN_NPZ_PATH = OUT_DIR / CONFIG.get("golden_name", "golden_poses.npz")
MANIFEST_PATH = OUT_DIR / "bake_manifest.json"


def _sha256_file(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _infer_eye_layer(name):
    low = name.lower()
    if "donor_v87" not in low and "eye" not in low:
        return None
    for kw, order, bias in (
        ("sclera", 0, 0.0),
        ("white", 0, 0.0),
        ("iris", 1, -1.5e-4),
        ("pupil", 2, -3.0e-4),
        ("rim", 2, -3.0e-4),
        ("highlight", 3, -4.5e-4),
        ("_hl_", 3, -4.5e-4),
        ("star", 3, -4.5e-4),
        ("catchlight", 3, -4.5e-4),
    ):
        if kw in low:
            return order, bias
    return 0, 0.0


def _infer_ao_receive(name):
    low = name.lower()
    if any(k in low for k in ("face", "head", "eye", "brow", "lash", "mouth", "donor_v87", "iris", "_hl_")):
        return 0.0
    if any(k in low for k in ("body", "skin", "hair", "hand")):
        return 0.25
    return 1.0


def _bake_outline_attributes(obj):
    """Geometry Nodes アウトラインモディファイアから _OUTLINE_NORMAL / _OUTLINE_WIDTH を焼き込む。"""
    mesh = obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return
    # 頂点法線平均（位置一致頂点の平滑化法線）をオブジェクト空間で算出
    coords = np.empty(n_verts * 3, dtype=np.float64)
    normals = np.empty(n_verts * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", coords)
    mesh.vertices.foreach_get("normal", normals)
    coords = coords.reshape(n_verts, 3)
    normals = normals.reshape(n_verts, 3)

    # 空間ハッシュ（0.01mm 量子化）で UV/法線シーム重複頂点の法線を平滑化
    keys = np.round(coords * 1e5).astype(np.int64)
    acc = {{}}
    for idx in range(n_verts):
        k = (int(keys[idx, 0]), int(keys[idx, 1]), int(keys[idx, 2]))
        if k in acc:
            acc[k] += normals[idx]
        else:
            acc[k] = normals[idx].copy()
    smooth = np.empty_like(normals)
    for idx in range(n_verts):
        k = (int(keys[idx, 0]), int(keys[idx, 1]), int(keys[idx, 2]))
        v = acc[k]
        ln = float(np.linalg.norm(v))
        smooth[idx] = v / ln if ln > 1e-12 else normals[idx]

    # GN アウトライン幅を取得（Blender 5.2 interface.items_tree 対応、なければ既定 1.0）
    width_val = 1.0
    for mod in obj.modifiers:
        if mod.type == "NODES" and "outline" in mod.name.lower() and mod.node_group is not None:
            iface = getattr(mod.node_group, "interface", None)
            if iface is not None:
                for it in iface.items_tree:
                    if getattr(it, "in_out", None) != "INPUT":
                        continue
                    iname = str(getattr(it, "name", "")).lower()
                    if ("width" in iname or "thick" in iname) and "mode" not in iname:
                        try:
                            val = mod[it.identifier]
                            if isinstance(val, (int, float)) and val > 0:
                                width_val = float(val)
                                break
                        except Exception:
                            pass

    if "_OUTLINE_NORMAL" in mesh.attributes:
        mesh.attributes.remove(mesh.attributes["_OUTLINE_NORMAL"])
    attr_n = mesh.attributes.new(name="_OUTLINE_NORMAL", type="FLOAT_VECTOR", domain="POINT")
    attr_n.data.foreach_set("vector", smooth.astype(np.float32).ravel())

    if "_OUTLINE_WIDTH" in mesh.attributes:
        mesh.attributes.remove(mesh.attributes["_OUTLINE_WIDTH"])
    attr_w = mesh.attributes.new(name="_OUTLINE_WIDTH", type="FLOAT", domain="POINT")
    attr_w.data.foreach_set("value", np.full(n_verts, width_val, dtype=np.float32))


def _collect_cpu_render_extras():
    extras_by_node = {{}}
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE":
            bone_euler_orders = {{pb.name: pb.rotation_mode for pb in obj.pose.bones}}
            extras_by_node[obj.name] = {{"boneEulerOrders": bone_euler_orders}}
        elif obj.type == "MESH" and len(obj.data.polygons) > 0 and not obj.name.startswith("WGT-"):
            _bake_outline_attributes(obj)
            meta = {{"aoReceive": _infer_ao_receive(obj.name)}}
            eye_info = _infer_eye_layer(obj.name)
            if eye_info is not None:
                meta["layerOrder"] = eye_info[0]
                meta["depthBias"] = eye_info[1]
            extras_by_node[obj.name] = meta
    return extras_by_node


def _inject_glb_extras(glb_path, extras_by_node):
    """GLB の JSON チャンクへ extras.cpuRender を構造化辞書として直接注入する。

    Blender 5.2 の io_scene_gltf2 で export_extras=True 時に VRM Add-on の Image
    PointerProperty が deepcopy クラッシュする既知不具合を完全に回避する。
    """
    raw = Path(glb_path).read_bytes()
    magic, ver, _length = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF":
        raise ValueError("GLB ヘッダが不正です")
    off = 12
    jlen, jtype = struct.unpack_from("<II", raw, off)
    off += 8
    doc = json.loads(raw[off : off + jlen].decode("utf-8"))
    rest = raw[off + jlen :]

    for node in doc.get("nodes", []):
        nname = node.get("name", "")
        if nname in extras_by_node:
            ex = node.setdefault("extras", {{}})
            ex["cpuRender"] = extras_by_node[nname]

    new_json = json.dumps(doc, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8")
    pad = (-len(new_json)) % 4
    if pad:
        new_json += b" " * pad
    total_len = 12 + 8 + len(new_json) + len(rest)
    header = struct.pack("<4sIIII", magic, ver, total_len, len(new_json), jtype)
    Path(glb_path).write_bytes(header + new_json + rest)


def _collect_surface_deform_pairs():
    pairs = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        for mod in obj.modifiers:
            if mod.type == "SURFACE_DEFORM" and mod.target is not None:
                pairs.append((obj.name, mod.target.name))
    return pairs


def _apply_static_shrinkwraps():
    for obj in list(bpy.data.objects):
        if obj.type != "MESH":
            continue
        for mod in list(obj.modifiers):
            if mod.type == "SHRINKWRAP":
                bpy.context.view_layer.objects.active = obj
                try:
                    bpy.ops.object.modifier_apply(modifier=mod.name)
                except Exception:
                    pass


def _export_glb():
    bpy.ops.export_scene.gltf(
        filepath=str(GLB_PATH),
        export_format="GLB",
        export_draco_mesh_compression_enable=False,
        export_attributes=True,
        export_skins=True,
        export_all_influences=True,
        export_morph=True,
        export_morph_normal=True,
        export_extras=False,
        export_apply=False,
    )


def _evaluate_golden_poses():
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    meshes = sorted(
        [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.polygons) > 0 and not o.name.startswith("WGT-")],
        key=lambda o: o.name,
    )
    pose_defs = {{
        "rest": {{}},
        "arm_raise": {{"leftUpperArm": (0.0, 0.0, 0.6), "rightUpperArm": (0.0, 0.0, -0.6)}},
        "head_turn": {{"head": (0.15, 0.35, 0.0)}},
        "crouch": {{"spine": (0.2, 0.0, 0.0), "leftUpperLeg": (-0.35, 0.0, 0.0), "rightUpperLeg": (-0.35, 0.0, 0.0)}},
        "twist": {{"spine": (0.0, 0.25, 0.0), "chest": (0.0, 0.2, 0.0)}},
    }}
    out_poses = {{}}
    for pname, rots in pose_defs.items():
        if arm is not None:
            for pb in arm.pose.bones:
                pb.rotation_mode = "XYZ"
                pb.rotation_euler = (0.0, 0.0, 0.0)
                pb.location = (0.0, 0.0, 0.0)
            for bname, euler in rots.items():
                if bname in arm.pose.bones:
                    arm.pose.bones[bname].rotation_euler = euler
        deps = bpy.context.evaluated_depsgraph_get()
        deps.update()
        verts_all = []
        for obj in meshes:
            ev = obj.evaluated_get(deps)
            me = ev.to_mesh()
            n = len(me.vertices)
            co = np.empty(n * 3, dtype=np.float64)
            me.vertices.foreach_get("co", co)
            co = co.reshape(n, 3)
            mat = np.array(ev.matrix_world, dtype=np.float64)
            wco = (co @ mat[:3, :3].T) + mat[:3, 3]
            verts_all.append(wco)
            ev.to_mesh_clear()
        out_poses[pname] = np.vstack(verts_all) if verts_all else np.zeros((0, 3), dtype=np.float64)
    np.savez(GOLDEN_NPZ_PATH, **out_poses)


def _read_glb_meshes(glb_path):
    """依存ゼロで GLB から各ノードのポスト書き出し頂点配列と三角形配列を読み出す。"""
    raw = Path(glb_path).read_bytes()
    magic, _ver, _length = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF":
        raise ValueError("GLB ヘッダが不正です")
    off = 12
    jlen, jtype = struct.unpack_from("<II", raw, off)
    off += 8
    doc = json.loads(raw[off : off + jlen].decode("utf-8"))
    off += jlen
    blen, _btype = struct.unpack_from("<II", raw, off)
    off += 8
    blob = raw[off : off + blen]

    comp_dtype = {{5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}}
    type_cnt = {{"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}}

    def read_acc(idx):
        acc = doc["accessors"][idx]
        bv = doc["bufferViews"][acc["bufferView"]]
        dt = np.dtype(comp_dtype[acc["componentType"]])
        cnt = type_cnt[acc["type"]]
        byte_off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = bv.get("byteStride")
        n = acc["count"]
        if stride and stride != dt.itemsize * cnt:
            out = np.empty((n, cnt), dtype=dt)
            for i in range(n):
                out[i] = np.frombuffer(blob, dtype=dt, count=cnt, offset=byte_off + i * stride)
            return out.reshape(n) if cnt == 1 else out
        arr = np.frombuffer(blob, dtype=dt, count=n * cnt, offset=byte_off)
        return arr.reshape(n) if cnt == 1 else arr.reshape(n, cnt)

    meshes_out = {{}}
    for node in doc.get("nodes", []):
        if "mesh" not in node:
            continue
        mname = node.get("name", "")
        mesh = doc["meshes"][node["mesh"]]
        pos_list, tri_list = [], []
        v_off = 0
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) != 4:
                continue
            pos = read_acc(prim["attributes"]["POSITION"]).astype(np.float64)
            if "indices" in prim:
                tris = read_acc(prim["indices"]).astype(np.int32).reshape(-1, 3) + v_off
            else:
                tris = np.arange(len(pos), dtype=np.int32).reshape(-1, 3) + v_off
            pos_list.append(pos)
            tri_list.append(tris)
            v_off += len(pos)
        if pos_list:
            meshes_out[mname] = (np.vstack(pos_list), np.vstack(tri_list))
    return meshes_out


def main():
    sd_pairs = _collect_surface_deform_pairs()
    _apply_static_shrinkwraps()
    extras_by_node = _collect_cpu_render_extras()
    _export_glb()
    _inject_glb_extras(GLB_PATH, extras_by_node)
    _evaluate_golden_poses()

    # ポスト書き出し GLB 頂点空間で SurfaceDeform バインドを再計算（UV 分割ズレ防止）
    sys.path.insert(0, CONFIG["repo_root"])
    import blender_migrate as bm

    binds_by_mesh = {{}}
    if sd_pairs:
        mesh_data = _read_glb_meshes(GLB_PATH)
        for dst_name, src_name in sd_pairs:
            if dst_name in mesh_data and src_name in mesh_data:
                s_pos, s_tris = mesh_data[src_name]
                d_pos, _ = mesh_data[dst_name]
                b = bm.compute_surface_binds(s_pos, s_tris, d_pos)
                b["sourceMesh"] = src_name
                binds_by_mesh[dst_name] = b
    bm.save_surface_binds(
        BIND_JSON_PATH,
        binds_by_mesh,
        metadata={{"glbFile": GLB_PATH.name, "pairs": sd_pairs}},
    )
    bm.write_bake_manifest(
        OUT_DIR,
        blend_path=CONFIG.get("blend_path"),
        blender_version=bpy.app.version_string,
        script_text=Path(__file__).read_text(encoding="utf-8"),
        glb_path=GLB_PATH,
        bind_path=BIND_JSON_PATH,
        golden_poses_path=GOLDEN_NPZ_PATH,
        extra={{"surfaceDeformPairs": sd_pairs}},
    )


if __name__ == "__main__":
    main()
'''


def bind_all_mesh_expressions(gltf_doc: dict[str, Any]) -> dict[str, int]:
    """全メッシュ（15メッシュ同期リップシンク等）のシェイプキーを VRMC_vrm.expressions.preset へ自動バインドする。"""
    ext_existing = gltf_doc.get("extensions") or {}
    # VRM 0.x (extensions.VRM のみ) へ空や新規の VRMC_vrm を追加すると VRM 0.x 表情が読めなくなるため保護
    if "VRM" in ext_existing and "VRMC_vrm" not in ext_existing:
        return {}
    nodes = gltf_doc.get("nodes", [])
    meshes = gltf_doc.get("meshes", [])
    preset_map: dict[str, tuple[str, ...]] = {
        "aa": ("EA_aa", "aa", "Fcl_MTH_A", "vrc.v_aa"),
        "ih": ("EA_ih", "ih", "Fcl_MTH_I", "vrc.v_ih"),
        "ou": ("EA_ou", "ou", "Fcl_MTH_U", "vrc.v_ou"),
        "ee": ("EA_ee", "ee", "Fcl_MTH_E", "vrc.v_ee"),
        "oh": ("EA_oh", "oh", "Fcl_MTH_O", "vrc.v_oh"),
        "blink": ("EA_blink", "blink", "Fcl_EYE_Close"),
        "blinkLeft": ("EA_blink_L", "blinkLeft", "Fcl_EYE_Close_L"),
        "blinkRight": ("EA_blink_R", "blinkRight", "Fcl_EYE_Close_R"),
        "happy": ("EA_happy_eye", "EA_happy_mouth", "happy", "Fcl_ALL_Joy"),
        "angry": ("EA_angry_eye", "EA_angry_mouth", "angry", "Fcl_ALL_Angry"),
        "sad": ("EA_sad_eye", "EA_sad_mouth", "sad", "Fcl_ALL_Sorrow"),
        "relaxed": ("EA_relaxed_eye", "EA_relaxed_mouth", "relaxed", "Fcl_ALL_Fun"),
        "surprised": ("EA_surprised_eye", "EA_surprised_mouth", "surprised", "Fcl_ALL_Surprised"),
    }
    pending: dict[str, list[dict[str, Any]]] = {}
    for expr_name, aliases in preset_map.items():
        binds: list[dict[str, Any]] = []
        alias_low = {a.lower() for a in aliases}
        for nidx, nd in enumerate(nodes):
            midx = nd.get("mesh")
            if midx is None or not (0 <= midx < len(meshes)):
                continue
            tnames = meshes[midx].get("extras", {}).get("targetNames") or []
            for tidx, tname in enumerate(tnames):
                if str(tname).lower() in alias_low:
                    binds.append({"node": nidx, "index": tidx, "weight": 1.0})
        if binds:
            pending[expr_name] = binds

    if not pending:
        return {}

    ext = gltf_doc.setdefault("extensions", {})
    vrm = ext.setdefault("VRMC_vrm", {"specVersion": "1.0"})
    presets = vrm.setdefault("expressions", {}).setdefault("preset", {})
    bound_counts: dict[str, int] = {}
    for expr_name, binds in pending.items():
        existing = presets.get(expr_name)
        if isinstance(existing, dict):
            updated = dict(existing)
            updated["morphTargetBinds"] = binds
            presets[expr_name] = updated
        else:
            presets[expr_name] = {
                "morphTargetBinds": binds,
                "isBinary": False,
                "overrideBlink": "none",
                "overrideLookAt": "none",
                "overrideMouth": "none",
            }
        bound_counts[expr_name] = len(binds)
    return bound_counts


def migrate_sophia_master(
    blend_path: str | Path,
    out_dir: str | Path,
    blender_bin: str | Path | None = None,
    *,
    glb_name: str = "sophia_master_v5_10.glb",
    bind_name: str = "sophia_bind.json",
    golden_name: str = "golden_poses.npz",
    dry_run: bool = False,
    timeout: int = 600,
) -> dict[str, Any]:
    """Sophia-Master .blend から GLB + SurfaceDeform バインド + ゴールデン姿勢を抽出する。"""
    blender_bin = resolve_blender_bin(blender_bin)
    bpath = Path(blend_path)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    if not dry_run and not bpath.is_file():
        raise FileNotFoundError(f".blend ファイルが見つかりません: {bpath}")

    config = {
        "blend_path": str(bpath),
        "out_dir": str(odir),
        "repo_root": str(Path(__file__).resolve().parent),
        "glb_name": glb_name,
        "bind_name": bind_name,
        "golden_name": golden_name,
    }
    script_text = build_sophia_export_script(config)
    script_path = odir / "_migrate_sophia.py"
    script_path.write_text(script_text, encoding="utf-8")
    cmd = [str(blender_bin), "--background", str(bpath), "--python-exit-code", "1", "--python", str(script_path)]

    if dry_run:
        return {
            "dry_run": True,
            "command": cmd,
            "script_path": str(script_path),
            "script_sha256": sha256_bytes(script_text.encode("utf-8")),
            "blend_sha256": sha256_file(bpath) if bpath.is_file() else None,
        }

    subprocess.run(cmd, check=True, timeout=timeout)
    manifest_path = odir / "bake_manifest.json"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def build_motion_bank_export_script(config: dict[str, Any]) -> str:
    """nnn_moves_v018.blend 等の Action 群を motion_bank.npz/.json へ抽出する Blender スクリプトを生成する。"""
    cfg_json = json.dumps(config, ensure_ascii=False, sort_keys=True)
    return f'''# Auto-generated by blender_migrate.py (Motion Bank Exporter)
import json
import sys
from pathlib import Path

import bpy
import numpy as np

CONFIG = json.loads({cfg_json!r})
sys.path.insert(0, CONFIG["repo_root"])
import blender_migrate as bm


def _estimate_foot_contacts(arm, foot_bones, frame_start, frame_end, fps, height_thresh=0.06, speed_thresh=0.35):
    n = frame_end - frame_start + 1
    contacts = np.zeros((n, 2), dtype=np.uint8)
    prev = [None, None]
    for idx, f in enumerate(range(frame_start, frame_end + 1)):
        bpy.context.scene.frame_set(f)
        for s_idx, bname in enumerate(foot_bones):
            if bname not in arm.pose.bones:
                continue
            pb = arm.pose.bones[bname]
            pos = np.array(arm.matrix_world @ pb.head, dtype=np.float64)
            # Blender Z-up -> height is Z
            h = float(pos[2])
            spd = float(np.linalg.norm(pos - prev[s_idx]) * fps) if prev[s_idx] is not None else 0.0
            prev[s_idx] = pos
            if h <= height_thresh and spd <= speed_thresh:
                contacts[idx, s_idx] = 1
    return contacts


def main():
    scene = bpy.context.scene
    fps = float(scene.render.fps) / max(1e-6, float(scene.render.fps_base))
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is None:
        raise RuntimeError("Armature オブジェクトが見つかりません")

    target_actions = CONFIG.get("action_names")
    actions = list(bpy.data.actions)
    if target_actions is not None:
        wanted = set(target_actions)
        actions = [a for a in actions if a.name in wanted]

    bone_names = [pb.name for pb in arm.pose.bones]
    hips_name = next((n for n in bone_names if n.lower() in ("hips", "mixamorig:hips", "pelvis", "root")), bone_names[0])
    left_foot = next((n for n in bone_names if "foot" in n.lower() and ("l" in n.lower() or "left" in n.lower())), "")
    right_foot = next((n for n in bone_names if "foot" in n.lower() and ("r" in n.lower() or "right" in n.lower())), "")

    clips = {{}}
    for act in actions:
        if arm.animation_data is None:
            arm.animation_data_create()
        arm.animation_data.action = act
        f0 = int(round(act.frame_range[0]))
        f1 = int(round(act.frame_range[1]))
        n_frames = max(1, f1 - f0 + 1)
        rots = np.empty((n_frames, len(bone_names), 4), dtype=np.float64)
        hips_t = np.empty((n_frames, 3), dtype=np.float64)
        euler_orders = {{pb.name: pb.rotation_mode for pb in arm.pose.bones}}

        for idx, f in enumerate(range(f0, f0 + n_frames)):
            scene.frame_set(f)
            for bi, bname in enumerate(bone_names):
                pb = arm.pose.bones[bname]
                q = pb.matrix_basis.to_quaternion()  # Blender (w, x, y, z)
                rots[idx, bi] = (q.x, q.y, q.z, q.w)
            h_pb = arm.pose.bones[hips_name]
            h_world = arm.matrix_world @ h_pb.matrix.translation
            # Blender Z-up -> glTF Y-up: (x, z, -y)
            hips_t[idx] = (float(h_world.x), float(h_world.z), float(-h_world.y))

        contacts = _estimate_foot_contacts(arm, (left_foot, right_foot), f0, f0 + n_frames - 1, fps)
        clips[act.name] = {{
            "fps": fps,
            "bones": bone_names,
            "rotations": bm.ensure_hemisphere_continuity(rots),
            "hips_translation": hips_t,
            "loop_range": [0, n_frames - 1],
            "foot_contacts": contacts,
            "euler_orders": euler_orders,
        }}

    bm.save_motion_bank(
        CONFIG["out_dir"],
        clips,
        source_blend=CONFIG.get("blend_path"),
        blender_version=bpy.app.version_string,
        license_info=CONFIG.get("license_info"),
        bank_name=CONFIG.get("bank_name", "motion_bank"),
    )


if __name__ == "__main__":
    main()
'''


def migrate_motion_bank(
    blend_path: str | Path,
    out_dir: str | Path,
    action_names: list[str] | None = None,
    blender_bin: str | Path | None = None,
    *,
    bank_name: str = "motion_bank",
    license_info: dict[str, Any] | None = None,
    dry_run: bool = False,
    timeout: int = 600,
) -> dict[str, Any]:
    """光学ダンス .blend から全 Action (または指定 Action) を motion_bank.npz/.json へ抽出する。"""
    blender_bin = resolve_blender_bin(blender_bin)
    bpath = Path(blend_path)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    if not dry_run and not bpath.is_file():
        raise FileNotFoundError(f".blend ファイルが見つかりません: {bpath}")

    config = {
        "blend_path": str(bpath),
        "out_dir": str(odir),
        "repo_root": str(Path(__file__).resolve().parent),
        "action_names": list(action_names) if action_names is not None else None,
        "bank_name": bank_name,
        "license_info": license_info or {},
    }
    script_text = build_motion_bank_export_script(config)
    script_path = odir / "_migrate_motion_bank.py"
    script_path.write_text(script_text, encoding="utf-8")
    cmd = [str(blender_bin), "--background", str(bpath), "--python-exit-code", "1", "--python", str(script_path)]

    if dry_run:
        return {
            "dry_run": True,
            "command": cmd,
            "script_path": str(script_path),
            "script_sha256": sha256_bytes(script_text.encode("utf-8")),
            "blend_sha256": sha256_file(bpath) if bpath.is_file() else None,
        }

    subprocess.run(cmd, check=True, timeout=timeout)
    return json.loads((odir / f"{bank_name}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# AgX / Filmic 3D LUT (.cube) エクスポータ
# ---------------------------------------------------------------------------


def _analytic_agx_eval(rgb: np.ndarray, *, exposure: float = 0.0) -> np.ndarray:
    """Blender レス環境・単体テスト用の決定論 AgX 近似トーンマップ (sRGB [0, 1] 出力)。"""
    x = np.maximum(np.asarray(rgb, dtype=np.float64) * (2.0 ** exposure), 1e-10)
    # Inset matrix (AgX primaries)
    inset = np.array(
        [
            [0.842479062253094, 0.0784335999999992, 0.0792237451477643],
            [0.0423282422610123, 0.878468636469772, 0.0791661274605434],
            [0.0423756549057051, 0.0784336, 0.879142973793104],
        ],
        dtype=np.float64,
    )
    outset = np.linalg.inv(inset)
    v = np.maximum(x @ inset.T, 1e-10)
    # Log2 encoding [-12.47393, 4.026069] -> [0, 1]
    min_ev, max_ev = -12.47393, 4.026069
    v = np.clip((np.log2(v) - min_ev) / (max_ev - min_ev), 0.0, 1.0)
    # 6th-order AgX sigmoid approximation
    x2 = v * v
    x4 = x2 * x2
    y = (
        15.5 * x4 * x2
        - 40.14 * x4 * v
        + 31.96 * x4
        - 6.868 * x2 * v
        + 0.4298 * x2
        + 0.1191 * v
        - 0.00232
    )
    y = np.clip(y @ outset.T, 0.0, 1.0)
    return y


def _analytic_filmic_eval(rgb: np.ndarray, *, exposure: float = 0.0) -> np.ndarray:
    x = np.maximum(np.asarray(rgb, dtype=np.float64) * (2.0 ** exposure), 0.0)
    # Hable / ACES-like smooth filmic curve -> sRGB
    lin = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)


def build_view_transform_lut_script(config: dict[str, Any]) -> str:
    cfg_json = json.dumps(config, ensure_ascii=False, sort_keys=True)
    return f'''# Auto-generated by blender_migrate.py (View Transform 3D LUT Exporter)
import json
from pathlib import Path
import bpy
import numpy as np

CONFIG = json.loads({cfg_json!r})
size = int(CONFIG["size"])
out_path = Path(CONFIG["out_cube_path"])
out_path.parent.mkdir(parents=True, exist_ok=True)

scene = bpy.context.scene
scene.view_settings.view_transform = CONFIG["view_transform"]
scene.view_settings.look = CONFIG.get("look", "None")
scene.view_settings.exposure = float(CONFIG.get("exposure", 0.0))

# N^3 グリッドを Blender 画像として評価し OCIO 変換後ピクセルを .cube へ書き出す
grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
b_g, g_g, r_g = np.meshgrid(grid, grid, grid, indexing="ij")
samples = np.stack([r_g.ravel(), g_g.ravel(), b_g.ravel()], axis=1)
img = bpy.data.images.new("LUTSample", width=size * size, height=size, float_buffer=True)
rgba = np.ones((len(samples), 4), dtype=np.float32)
rgba[:, :3] = samples
img.pixels.foreach_set(rgba.ravel())
tmp_png = out_path.with_suffix(".tmp_lut.png")
img.filepath_raw = str(tmp_png)
img.file_format = "PNG"
img.save_render(str(tmp_png), scene=scene)
loaded = bpy.data.images.load(str(tmp_png))
out_px = np.empty(len(samples) * 4, dtype=np.float32)
loaded.pixels.foreach_get(out_px)
out_rgb = np.clip(out_px.reshape(-1, 4)[:, :3], 0.0, 1.0)
tmp_png.unlink(missing_ok=True)

lines = [
    f'TITLE "{{CONFIG["view_transform"]}} ({{CONFIG.get("look", "None")}})"',
    f"LUT_3D_SIZE {{size}}",
    "DOMAIN_MIN 0.0 0.0 0.0",
    "DOMAIN_MAX 1.0 1.0 1.0",
]
for r, g, b in out_rgb:
    lines.append(f"{{r:.6f}} {{g:.6f}} {{b:.6f}}")
out_path.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
'''


def export_view_transform_lut(
    out_cube_path: str | Path,
    *,
    view_transform: str = "AgX",
    look: str = "None",
    size: int = 33,
    exposure: float = 0.0,
    blender_bin: str | Path | None = None,
    dry_run: bool = False,
    fallback_analytic: bool = False,
    timeout: int = 120,
) -> dict[str, Any]:
    """Blender の AgX / Filmic 変換を 3D LUT (.cube) として凍結する。"""
    blender_bin = resolve_blender_bin(blender_bin)
    if size < 2 or size > 65:
        raise ValueError(f"LUT サイズは 2..65 の範囲で指定してください: {size}")
    out_path = Path(out_cube_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if fallback_analytic:
        grid = np.linspace(0.0, 1.0, size, dtype=np.float64)
        b_g, g_g, r_g = np.meshgrid(grid, grid, grid, indexing="ij")
        samples = np.stack([r_g.ravel(), g_g.ravel(), b_g.ravel()], axis=1)
        if view_transform.lower() == "agx":
            mapped = _analytic_agx_eval(samples, exposure=exposure)
        elif view_transform.lower() == "filmic":
            mapped = _analytic_filmic_eval(samples, exposure=exposure)
        else:
            raise ValueError(f"未知の view_transform です: {view_transform}")
        lines = [
            f'TITLE "{view_transform} ({look}) [analytic]"',
            f"LUT_3D_SIZE {size}",
            "DOMAIN_MIN 0.0 0.0 0.0",
            "DOMAIN_MAX 1.0 1.0 1.0",
        ]
        for r, g, b in mapped:
            lines.append(f"{r:.6f} {g:.6f} {b:.6f}")
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {
            "cube": str(out_path),
            "size": size,
            "view_transform": view_transform,
            "analytic": True,
            "sha256": sha256_file(out_path),
        }

    config = {
        "out_cube_path": str(out_path),
        "view_transform": view_transform,
        "look": look,
        "size": size,
        "exposure": exposure,
    }
    script_text = build_view_transform_lut_script(config)
    script_path = out_path.with_suffix(".export_lut.py")
    script_path.write_text(script_text, encoding="utf-8")
    cmd = [str(blender_bin), "--background", "--python-exit-code", "1", "--python", str(script_path)]
    if dry_run:
        return {
            "dry_run": True,
            "command": cmd,
            "script_path": str(script_path),
            "script_sha256": sha256_bytes(script_text.encode("utf-8")),
        }
    subprocess.run(cmd, check=True, timeout=timeout)
    return {
        "cube": str(out_path),
        "size": size,
        "view_transform": view_transform,
        "analytic": False,
        "sha256": sha256_file(out_path),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="blender_migrate.py",
        description="初回1回のみの .blend -> 永続マスター資産抽出 & <=0.1mm 頂点検収 CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sophia = sub.add_parser("sophia", help="Sophia マスター .blend を GLB + bind + golden へ抽出")
    p_sophia.add_argument("blend", help="入力 .blend パス")
    p_sophia.add_argument("-o", "--out-dir", required=True, help="出力ディレクトリ")
    p_sophia.add_argument("--blender", default=DEFAULT_BLENDER_BIN, help="Blender 実行ファイル")
    p_sophia.add_argument("--dry-run", action="store_true", help="Blender を起動せずスクリプトのみ生成")

    p_mb = sub.add_parser("motion-bank", help="光学ダンス .blend を motion_bank.npz/.json へ抽出")
    p_mb.add_argument("blend", help="入力 .blend パス")
    p_mb.add_argument("-o", "--out-dir", required=True, help="出力ディレクトリ")
    p_mb.add_argument("--actions", nargs="*", default=None, help="抽出対象の Action 名（省略時は全件）")
    p_mb.add_argument("--blender", default=DEFAULT_BLENDER_BIN, help="Blender 実行ファイル")
    p_mb.add_argument("--dry-run", action="store_true", help="Blender を起動せずスクリプトのみ生成")

    p_lut = sub.add_parser("lut", help="AgX / Filmic 3D LUT (.cube) を書き出す")
    p_lut.add_argument("-o", "--out", required=True, help="出力 .cube パス")
    p_lut.add_argument("--view-transform", default="AgX", choices=("AgX", "Filmic"))
    p_lut.add_argument("--look", default="None")
    p_lut.add_argument("--size", type=int, default=33)
    p_lut.add_argument("--exposure", type=float, default=0.0)
    p_lut.add_argument("--blender", default=DEFAULT_BLENDER_BIN)
    p_lut.add_argument("--analytic", action="store_true", help="Blender を使わず解析近似 LUT を生成")
    p_lut.add_argument("--dry-run", action="store_true")

    p_ver = sub.add_parser("verify", help="ゴールデン姿勢 NPZ またはマニフェストを検証")
    p_ver.add_argument("--ref", help="リファレンス golden_poses.npz")
    p_ver.add_argument("--actual", help="実測ポーズ .npz")
    p_ver.add_argument("--max-error-mm", type=float, default=0.1, help="許容最大誤差 [mm] (既定 0.1)")
    p_ver.add_argument("--manifest", help="bake_manifest.json のハッシュ検証")

    args = parser.parse_args(argv)

    if args.cmd == "sophia":
        res = migrate_sophia_master(args.blend, args.out_dir, blender_bin=args.blender, dry_run=args.dry_run)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "motion-bank":
        res = migrate_motion_bank(
            args.blend,
            args.out_dir,
            action_names=args.actions,
            blender_bin=args.blender,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "lut":
        res = export_view_transform_lut(
            args.out,
            view_transform=args.view_transform,
            look=args.look,
            size=args.size,
            exposure=args.exposure,
            blender_bin=args.blender,
            dry_run=args.dry_run,
            fallback_analytic=args.analytic,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "verify":
        if args.manifest:
            res = verify_bake_manifest(args.manifest)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0 if res["passed"] else 1
        if args.ref and args.actual:
            with np.load(args.actual) as act_data:
                act_map = {k: act_data[k] for k in act_data.files}
            res = verify_vertex_fidelity(args.ref, act_map, max_error_m=args.max_error_mm * 1e-3)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0 if res["passed"] else 1
        parser.error("verify には --manifest または (--ref と --actual) が必要です")

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
