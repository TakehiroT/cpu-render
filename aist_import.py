"""AIST++ SMPLモーション(.pkl / motions.zip)を標準ヒューマノイドBVHへ変換・インポートする。

注意:
  AIST Dance Video Database / AIST++ の利用規約上、研究・検証用途は無償ですが、
  商用製品・サービスでの利用には AIST との商用ライセンス契約が必要であり、
  元データの無断再配布は禁止されています。
  本モジュールは出力マニフェストに `LicenseRef-AIST-Research-Only` を自動記録します。
"""

from __future__ import annotations

import io
import json
import math
import os
import pickle
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from animation import quaternion, slerp
from gltf import local_matrix
from motion import axis_rotation

AIST_RESEARCH_LICENSE = "LicenseRef-AIST-Research-Only"

AIST_GENRE_INFO = {
    "gBR": ("break", "Break"),
    "gHO": ("house", "House"),
    "gJB": ("ballet_jazz", "Ballet Jazz"),
    "gJS": ("street_jazz", "Street Jazz"),
    "gKR": ("krump", "Krump"),
    "gLH": ("la_hiphop", "LA Hip-Hop"),
    "gLO": ("lock", "Lock"),
    "gMH": ("middle_hiphop", "Middle Hip-Hop"),
    "gPO": ("pop", "Pop"),
    "gWA": ("waack", "Waack"),
}

# SMPL 24関節の標準T-pose骨格（右手系 Y-up, +Z正面, +X=左, 単位 cm）
# (smpl_index, bvh_name, parent_smpl_index, offset_cm, end_site_offset_cm_or_None)
_SMPL_HIERARCHY = [
    (0, "Hips", None, (0.0, 0.0, 0.0), None),
    (1, "LeftUpLeg", 0, (9.0, -5.0, 0.0), None),
    (4, "LeftLeg", 1, (0.0, -40.0, 0.0), None),
    (7, "LeftFoot", 4, (0.0, -40.0, 0.0), None),
    (10, "LeftToeBase", 7, (0.0, -5.0, 13.0), (0.0, 0.0, 6.0)),
    (2, "RightUpLeg", 0, (-9.0, -5.0, 0.0), None),
    (5, "RightLeg", 2, (0.0, -40.0, 0.0), None),
    (8, "RightFoot", 5, (0.0, -40.0, 0.0), None),
    (11, "RightToeBase", 8, (0.0, -5.0, 13.0), (0.0, 0.0, 6.0)),
    (3, "Spine", 0, (0.0, 11.0, 0.0), None),
    (6, "Spine1", 3, (0.0, 13.0, 0.0), None),
    (9, "Spine2", 6, (0.0, 13.0, 0.0), None),
    (12, "Neck", 9, (0.0, 12.0, 0.0), None),
    (15, "Head", 12, (0.0, 10.0, 0.0), (0.0, 15.0, 0.0)),
    (13, "LeftShoulder", 9, (6.0, 8.0, 0.0), None),
    (16, "LeftArm", 13, (12.0, 0.0, 0.0), None),
    (18, "LeftForeArm", 16, (26.0, 0.0, 0.0), None),
    (20, "LeftHand", 18, (25.0, 0.0, 0.0), (10.0, 0.0, 0.0)),
    (14, "RightShoulder", 9, (-6.0, 8.0, 0.0), None),
    (17, "RightArm", 14, (-12.0, 0.0, 0.0), None),
    (19, "RightForeArm", 17, (-26.0, 0.0, 0.0), None),
    (21, "RightHand", 19, (-25.0, 0.0, 0.0), (-10.0, 0.0, 0.0)),
]

_CHILDREN: dict[int | None, list[tuple[int, str, tuple[float, float, float], tuple[float, float, float] | None]]] = {}
for _idx, _name, _parent, _off, _end in _SMPL_HIERARCHY:
    _CHILDREN.setdefault(_parent, []).append((_idx, _name, _off, _end))


def rodrigues(rotvec: np.ndarray) -> np.ndarray:
    """3次元軸角ベクトル（ラジアン）を 3x3 回転行列へ変換する。"""
    v = np.asarray(rotvec, dtype=np.float64)
    theta = float(np.linalg.norm(v))
    if theta < 1e-10:
        return np.eye(3, dtype=np.float64)
    kx, ky, kz = (v / theta).tolist()
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def matrix_to_zyx_degrees(R: np.ndarray) -> tuple[float, float, float]:
    """R = Rz(z) @ Ry(y) @ Rx(x) を満たすオイラー角 (z_deg, y_deg, x_deg) を返す。"""
    s_y = float(np.clip(-R[2, 0], -1.0, 1.0))
    y = math.asin(s_y)
    c_y = math.cos(y)
    if abs(c_y) > 1e-6:
        z = math.atan2(float(R[1, 0]), float(R[0, 0]))
        x = math.atan2(float(R[2, 1]), float(R[2, 2]))
    else:
        x = 0.0
        z = math.atan2(float(-R[0, 1]), float(R[1, 1]))
    return (math.degrees(z), math.degrees(y), math.degrees(x))


def _build_bvh_hierarchy() -> tuple[str, list[int]]:
    """BVH HIERARCHY 文字列と、出力チャンネル順に対応する SMPL 関節インデックス列を返す。"""
    lines = ["HIERARCHY"]
    order: list[int] = []

    def emit(smpl_idx: int, name: str, offset: tuple[float, float, float], end_site, depth: int):
        indent = "  " * depth
        kind = "ROOT" if depth == 0 else "JOINT"
        lines.append(f"{indent}{kind} {name}")
        lines.append(f"{indent}{{")
        lines.append(f"{indent}  OFFSET {offset[0]:.4f} {offset[1]:.4f} {offset[2]:.4f}")
        if depth == 0:
            lines.append(f"{indent}  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation")
        else:
            lines.append(f"{indent}  CHANNELS 3 Zrotation Yrotation Xrotation")
        order.append(smpl_idx)
        for child_idx, child_name, child_off, child_end in _CHILDREN.get(smpl_idx, []):
            emit(child_idx, child_name, child_off, child_end, depth + 1)
        if end_site is not None:
            lines.append(f"{indent}  End Site")
            lines.append(f"{indent}  {{")
            lines.append(f"{indent}    OFFSET {end_site[0]:.4f} {end_site[1]:.4f} {end_site[2]:.4f}")
            lines.append(f"{indent}  }}")
        lines.append(f"{indent}}}")

    root_idx, root_name, root_off, root_end = _CHILDREN[None][0]
    emit(root_idx, root_name, root_off, root_end, 0)
    return "\n".join(lines), order


def _geodesic_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """2つの 3x3 回転行列間の測地線角度 [deg] を返す。"""
    tr = float(np.trace(R_a.T @ R_b))
    c = float(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(c))


def _clamp_knee_matrix(R: np.ndarray) -> np.ndarray:
    """膝関節（SMPL index 4/5）の非物理的な横折れ・逆折れを解剖学的ヒンジ可動域へ制限する。"""
    rz, ry, rx = matrix_to_zyx_degrees(R)
    # SMPL 膝の主屈曲は +X 軸 (0°〜142°)。逆折れ(-6°未満)と横折れ/回旋(±12°超)を抑制
    rx_c = float(np.clip(rx, -6.0, 142.0))
    ry_c = float(np.clip(ry, -12.0, 12.0))
    rz_c = float(np.clip(rz, -12.0, 12.0))
    return (
        axis_rotation("Z", math.radians(rz_c))
        @ axis_rotation("Y", math.radians(ry_c))
        @ axis_rotation("X", math.radians(rx_c))
    )


def _clean_smpl_rotations_and_trans(
    poses: np.ndarray,
    trans_m: np.ndarray,
    *,
    fps: float = 60.0,
    spike_deg_per_60fps: float = 28.0,
) -> tuple[np.ndarray, np.ndarray]:
    """多視点SMPL推定のトラッキング飛び・膝の横折れ・高周波ジッターを修復・平滑化する。

    戻り値: (R_all: shape (N, 24, 3, 3), trans_clean: shape (N, 3))
    """
    n = len(poses)
    R_all = np.zeros((n, 24, 3, 3), dtype=np.float64)
    for f in range(n):
        for j in range(24):
            R = rodrigues(poses[f, j])
            if j in (4, 5):  # L_Knee, R_Knee
                R = _clamp_knee_matrix(R)
            R_all[f, j] = R

    # 1) 5フレーム窓の近傍基準からの逸脱角ベースのスパイク検出＋SLERP修復（1〜2フレーム連続飛びも捕捉）
    spike_thresh = float(spike_deg_per_60fps) * (60.0 / max(15.0, float(fps)))
    if n >= 5:
        for j in range(24):
            bad = np.zeros(n, dtype=bool)
            for f in range(1, n - 1):
                d_prev = _geodesic_deg(R_all[f - 1, j], R_all[f, j])
                d_next = _geodesic_deg(R_all[f, j], R_all[f + 1, j])
                d_skip = _geodesic_deg(R_all[f - 1, j], R_all[f + 1, j])
                if d_prev > spike_thresh and d_next > spike_thresh and d_skip < min(d_prev, d_next) * 0.9:
                    bad[f] = True
                elif f >= 2 and f <= n - 3:
                    # 2フレーム連続フリップ検出: f-2 と f+2 は近いのに f が両方から大きく逸脱
                    d_far = _geodesic_deg(R_all[f - 2, j], R_all[f + 2, j])
                    d_l2 = _geodesic_deg(R_all[f - 2, j], R_all[f, j])
                    d_r2 = _geodesic_deg(R_all[f, j], R_all[f + 2, j])
                    if min(d_l2, d_r2) > spike_thresh * 1.4 and d_far < min(d_l2, d_r2) * 0.75:
                        bad[f] = True
            # 連続する破損区間を前後正常フレームからSLERP補間
            f = 1
            while f < n - 1:
                if bad[f]:
                    end = f
                    while end < n - 1 and bad[end]:
                        end += 1
                    qa = quaternion(R_all[f - 1, j])
                    qb = quaternion(R_all[end, j])
                    span = end - (f - 1)
                    for k in range(f, end):
                        q = slerp(qa, qb, (k - (f - 1)) / float(span))
                        R_all[k, j] = local_matrix({"rotation": q})[:3, :3]
                    f = end
                else:
                    f += 1

    # 2) クォータニオン5点ガウシアン平滑化 [1, 4, 6, 4, 1]/16（自然な慣性曲線へ）
    weights = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
    if n >= 5:
        R_smooth = R_all.copy()
        for j in range(24):
            qs = np.array([quaternion(R_all[f, j]) for f in range(n)], dtype=np.float64)
            # 連続するクォータニオンの符号を揃える (q と -q は同一回転)
            for f in range(1, n):
                if float(np.dot(qs[f - 1], qs[f])) < 0.0:
                    qs[f] = -qs[f]
            for f in range(2, n - 2):
                q_avg = (
                    weights[0] * qs[f - 2]
                    + weights[1] * qs[f - 1]
                    + weights[2] * qs[f]
                    + weights[3] * qs[f + 1]
                    + weights[4] * qs[f + 2]
                )
                norm = float(np.linalg.norm(q_avg))
                if norm > 1e-8:
                    q_avg /= norm
                    R_m = local_matrix({"rotation": q_avg.tolist()})[:3, :3]
                    if j in (4, 5):
                        R_m = _clamp_knee_matrix(R_m)
                    R_smooth[f, j] = R_m
        R_all = R_smooth

    # 3) ルート平行移動のスパイク抑制＋5点ガウシアン平滑化
    trans_clean = trans_m.copy()
    if n >= 5:
        for axis in range(3):
            col = trans_clean[:, axis].copy()
            padded = np.pad(col, 2, mode="edge")
            trans_clean[:, axis] = np.convolve(padded, weights, mode="valid")

    return R_all, trans_clean


def smpl_motion_to_bvh_text(
    smpl_poses: np.ndarray,
    smpl_trans: np.ndarray,
    *,
    smpl_scaling: float = 1.0,
    source_fps: float = 60.0,
    target_fps: float = 30.0,
    max_frames: int | None = None,
    clean_motion: bool = True,
) -> tuple[str, int, float]:
    """SMPL (N, 72) 軸角列と (N, 3) 平行移動列を標準 BVH テキストへ変換する。"""
    poses = np.asarray(smpl_poses, dtype=np.float64)
    if poses.ndim == 2 and poses.shape[1] == 72:
        poses = poses.reshape(-1, 24, 3)
    elif poses.ndim != 3 or poses.shape[1:] != (24, 3):
        raise ValueError(f"smpl_poses の形状が不正です: {poses.shape}")
    trans = np.asarray(smpl_trans, dtype=np.float64)
    if trans.shape != (len(poses), 3):
        raise ValueError(f"smpl_trans の形状が不正です: {trans.shape}")

    scale = float(smpl_scaling) if abs(float(smpl_scaling)) > 1e-6 else 1.0
    trans_m = trans / scale

    stride = max(1, int(round(float(source_fps) / max(1.0, float(target_fps)))))
    out_fps = float(source_fps) / float(stride)
    poses = poses[::stride]
    trans_m = trans_m[::stride]
    if max_frames is not None and max_frames > 0:
        poses = poses[:max_frames]
        trans_m = trans_m[:max_frames]

    if len(poses) < 2:
        raise ValueError("モーションフレーム数が不足しています")

    if clean_motion:
        R_all, trans_m = _clean_smpl_rotations_and_trans(poses, trans_m, fps=out_fps)
    else:
        R_all = np.zeros((len(poses), 24, 3, 3), dtype=np.float64)
        for f in range(len(poses)):
            for j in range(24):
                R_all[f, j] = rodrigues(poses[f, j])

    # 水平開始位置を原点へ寄せ、基準腰高さを 95cm に正規化（単位: cm）
    origin_xz = np.array([trans_m[0, 0], 0.0, trans_m[0, 2]], dtype=np.float64)
    base_y = float(np.percentile(trans_m[:, 1], 10))
    trans_cm = (trans_m - origin_xz) * 100.0
    trans_cm[:, 1] = (trans_m[:, 1] - base_y) * 100.0 + 95.0

    hierarchy_txt, order = _build_bvh_hierarchy()
    frame_lines = [
        "MOTION",
        f"Frames: {len(poses)}",
        f"Frame Time: {1.0 / out_fps:.8f}",
    ]

    for f in range(len(poses)):
        vals = [f"{trans_cm[f, 0]:.4f}", f"{trans_cm[f, 1]:.4f}", f"{trans_cm[f, 2]:.4f}"]
        for j_idx in order:
            rz, ry, rx = matrix_to_zyx_degrees(R_all[f, j_idx])
            vals.append(f"{rz:.4f}")
            vals.append(f"{ry:.4f}")
            vals.append(f"{rx:.4f}")
        frame_lines.append(" ".join(vals))

    return hierarchy_txt + "\n" + "\n".join(frame_lines) + "\n", len(poses), out_fps


def _parse_genre(stem: str) -> tuple[str, str]:
    code = stem.split("_", 1)[0]
    if code in AIST_GENRE_INFO:
        return code, AIST_GENRE_INFO[code][0]
    return "unknown", "general"


_SAFE_PICKLE_ALLOWLIST = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("builtins", "slice"),
    ("builtins", "tuple"),
    ("builtins", "dict"),
    ("builtins", "list"),
    ("builtins", "set"),
    ("codecs", "encode"),
    ("_codecs", "encode"),
}


class _SafeNumpyUnpickler(pickle.Unpickler):
    """AIST++ SMPL .pkl 用の制限付きアンピクラ（NumPy 配列と基本型のみ許可し任意コード実行を遮断）。"""

    def find_class(self, module: str, name: str):
        if (module, name) in _SAFE_PICKLE_ALLOWLIST:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"安全でない pickle クラスを拒否しました: {module}.{name}"
        )


def _safe_load_aist_pickle(raw: bytes) -> dict:
    data = _SafeNumpyUnpickler(io.BytesIO(raw)).load()
    if not isinstance(data, dict):
        raise ValueError("AIST++ .pkl のルート要素は辞書である必要があります")
    return data


def _unique_bvh_stem(rel_key: str, stem: str, used_stems: set[str]) -> str:
    """サブディレクトリ間の同名衝突を避けつつ一意な出力ファイル名ステムを返す。"""
    cand = stem
    if cand in used_stems:
        parent_parts = [p for p in Path(rel_key).parent.parts if p not in ("", ".", "/")]
        if parent_parts:
            prefix = re.sub(r"[^A-Za-z0-9_-]", "_", "_".join(parent_parts))
            cand = f"{prefix}_{stem}"
    base = cand
    idx = 2
    while cand in used_stems:
        cand = f"{base}_{idx}"
        idx += 1
    used_stems.add(cand)
    return cand


def import_aist_motions(
    source_path: Path,
    out_dir: Path,
    *,
    genres: list[str] | None = None,
    per_genre: int = 3,
    target_fps: float = 60.0,
    max_seconds: float = 20.0,
    prefer_advanced: bool = True,
    license_id: str = AIST_RESEARCH_LICENSE,
) -> dict:
    """AIST++ の motions.zip または .pkl ディレクトリからジャンル別に厳選して BVH を書き出す。

    prefer_advanced=True（既定）では、ショーケース本気振付（`sFM`）を基礎反復（`sBM`）より優先して取り込む。
    """
    source_path = Path(source_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    wanted_genres: set[str] | None = None
    if genres:
        wanted_genres = set()
        for g in genres:
            gl = g.strip().lower()
            for code, (slug, _) in AIST_GENRE_INFO.items():
                if gl in (code.lower(), slug.lower()):
                    wanted_genres.add(code)
            if gl.startswith("g") and len(gl) == 3:
                wanted_genres.add("g" + gl[1:].upper())

    def _load_and_rank(raw_items: list[tuple[str, str, bytes]]) -> list[tuple[str, str, dict]]:
        """各候補の smpl_loss を読み、低損失（高品質）＋ sFM 優先順に並べる。"""
        ranked = []
        for rel_key, stem, raw in raw_items:
            data = _safe_load_aist_pickle(raw)
            loss = float(data.get("smpl_loss", 99.0))
            is_basic = 0 if (prefer_advanced and "_sFM_" in stem) else 1
            # 破綻がひどい sFM (loss > 2.6) よりクリーンなモーションを優先
            bad_fit = 1 if loss > 2.6 else 0
            ranked.append((bad_fit, is_basic, loss, rel_key, stem, data))
        ranked.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        return [(rel_key, stem, data) for _, _, _, rel_key, stem, data in ranked]

    selected_items: list[tuple[str, str, dict]] = []
    if source_path.is_file() and source_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(source_path, "r") as zf:
            names = sorted(
                n for n in zf.namelist()
                if n.endswith(".pkl") and not n.startswith("__MACOSX/") and not Path(n).name.startswith("._")
            )
            by_genre: dict[str, list[str]] = {}
            for n in names:
                code, _ = _parse_genre(Path(n).stem)
                if wanted_genres is not None and code not in wanted_genres:
                    continue
                by_genre.setdefault(code, []).append(n)
            for code in sorted(by_genre):
                # 品質比較のため sFM 全件 + sBM 先頭最大12件を読んで smpl_loss 昇順に厳選
                cands = sorted(by_genre[code], key=lambda x: (0 if "_sFM_" in x else 1, x))
                pool = cands if per_genre <= 0 else cands[: max(12, int(per_genre) * 4)]
                ranked = _load_and_rank([(n, Path(n).stem, zf.read(n)) for n in pool])
                take = ranked[: max(1, int(per_genre))] if per_genre > 0 else ranked
                selected_items.extend(take)
    elif source_path.is_dir():
        pkl_files = sorted(
            p for p in source_path.rglob("*.pkl") if not p.name.startswith("._")
        )
        by_genre_p: dict[str, list[Path]] = {}
        for p in pkl_files:
            code, _ = _parse_genre(p.stem)
            if wanted_genres is not None and code not in wanted_genres:
                continue
            by_genre_p.setdefault(code, []).append(p)
        for code in sorted(by_genre_p):
            cands_p = sorted(
                by_genre_p[code],
                key=lambda p: (0 if "_sFM_" in p.name else 1, str(p.relative_to(source_path))),
            )
            pool_p = cands_p if per_genre <= 0 else cands_p[: max(12, int(per_genre) * 4)]
            ranked_p = _load_and_rank(
                [(str(p.relative_to(source_path)), p.stem, p.read_bytes()) for p in pool_p]
            )
            take_p = ranked_p[: max(1, int(per_genre))] if per_genre > 0 else ranked_p
            selected_items.extend(take_p)
    elif source_path.is_file() and source_path.suffix.lower() == ".pkl":
        selected_items.append((source_path.name, source_path.stem, _safe_load_aist_pickle(source_path.read_bytes())))
    else:
        raise ValueError(f"AIST++ モーション入力（.zip / .pkl / フォルダ）が見つかりません: {source_path}")

    max_frames = int(round(max_seconds * target_fps)) if max_seconds > 0 else None
    clips_meta = []
    genre_counts: dict[str, int] = {}

    # 既存出力先がある場合、変換前に既存マニフェストを検証し、入力相対パスと出力名の対応および既存ライセンスを確認する
    prev_by_file: dict[str, dict] = {}
    prev_rel_to_stem: dict[str, str] = {}
    existing_bvhs: set[str] = set()
    if out_dir.exists():
        if not out_dir.is_dir():
            raise ValueError(f"出力先がディレクトリではありません: {out_dir}")
        existing_manifest_path = out_dir / "manifest.json"
        existing_bvhs = {p.name for p in out_dir.glob("*.bvh") if p.is_file()}
        if existing_manifest_path.exists():
            try:
                prev_doc = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"既存 manifest.json を読み込めません ({existing_manifest_path}): {exc}") from exc
            if not isinstance(prev_doc, dict):
                raise ValueError(f"既存 manifest.json のルートはオブジェクトである必要があります: {existing_manifest_path}")
            prev_clips_raw = prev_doc.get("clips", [])
            if not isinstance(prev_clips_raw, list):
                raise ValueError(f"既存 manifest.json の clips は配列である必要があります: {existing_manifest_path}")
            prev_default_lic = prev_doc.get("license")
            for item in prev_clips_raw:
                if not isinstance(item, dict) or "file" not in item:
                    continue
                rec = dict(item)
                if prev_default_lic and "license" not in rec:
                    rec["license"] = prev_default_lic
                prev_by_file[rec["file"]] = rec
                rel_p = rec.get("sourceRelPath")
                if isinstance(rel_p, str) and rel_p:
                    prev_rel_to_stem[rel_p] = Path(rec["file"]).stem
        # ライセンス不明の残存BVHに今回のライセンスを誤付与しないよう事前拒否
        untracked = sorted(existing_bvhs - set(prev_by_file.keys()))
        if untracked:
            raise ValueError(
                f"既存出力先に manifest.json 未登録（ライセンス不明）の BVH が存在します: {untracked}"
            )

    # 既存出力先の名前空間を予約し、別入力が既存BVH名を奪わないようにする
    reserved_stems: set[str] = {Path(fn).stem for fn in prev_by_file}
    assigned_stems: set[str] = set()

    # 既存出力先を再利用する際も、全変換が成功するまで既存BVH・マニフェストを書き換えない（原子ステージング＋ロールバック）
    with tempfile.TemporaryDirectory(dir=out_dir.parent, prefix=".aist_stage_") as stage_raw:
        stage_dir = Path(stage_raw)
        backup_dir = stage_dir / "_backup"
        backup_dir.mkdir()
        staged_bvh_names: list[str] = []

        for rel_key, stem, data in selected_items:
            poses = data["smpl_poses"]
            trans = data["smpl_trans"]
            scaling_raw = data.get("smpl_scaling", 1.0)
            scaling = float(np.asarray(scaling_raw).reshape(-1)[0]) if scaling_raw is not None else 1.0

            bvh_text, n_frames, out_fps = smpl_motion_to_bvh_text(
                poses,
                trans,
                smpl_scaling=scaling,
                source_fps=60.0,
                target_fps=target_fps,
                max_frames=max_frames,
            )
            code, slug = _parse_genre(stem)
            if rel_key in prev_rel_to_stem and prev_rel_to_stem[rel_key] not in assigned_stems:
                out_stem = prev_rel_to_stem[rel_key]
                assigned_stems.add(out_stem)
            else:
                occupied = reserved_stems | assigned_stems
                out_stem = _unique_bvh_stem(rel_key, stem, occupied)
                assigned_stems.add(out_stem)
                reserved_stems.add(out_stem)
            bvh_name = f"{out_stem}.bvh"
            (stage_dir / bvh_name).write_text(bvh_text, encoding="utf-8")
            staged_bvh_names.append(bvh_name)
            genre_counts[slug] = genre_counts.get(slug, 0) + 1
            clips_meta.append(
                {
                    "file": bvh_name,
                    "sourceStem": stem,
                    "sourceRelPath": rel_key,
                    "genreCode": code,
                    "genre": slug,
                    "frames": n_frames,
                    "fps": round(out_fps, 3),
                    "preset": "auto",
                    "license": license_id,
                    "tags": ["aist", slug],
                }
            )

        # 既存出力先に残存BVHがある場合、検証済み既存マニフェスト項目を引き継ぐ
        merged_clips = list(clips_meta)
        merged_genre_counts = dict(genre_counts)
        remaining_bvhs = existing_bvhs - set(staged_bvh_names)
        for fname in sorted(remaining_bvhs):
            rec = prev_by_file[fname]
            merged_clips.append(rec)
            g_r = rec.get("genre", "unknown")
            merged_genre_counts[g_r] = merged_genre_counts.get(g_r, 0) + 1

        manifest = {
            "schemaVersion": 1,
            "kind": "aist_bvh_manifest",
            "license": license_id,
            "licenseNotice": (
                "AIST Dance Video Database / AIST++ is free for academic/research use; "
                "commercial product/service use requires a commercial license from AIST."
            ),
            "preset": "auto",
            "clipCount": len(merged_clips),
            "genreCounts": merged_genre_counts,
            "clips": merged_clips,
        }
        staged_manifest = stage_dir / "manifest.json"
        staged_manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        # 公開対象パスに同名ディレクトリ等がないことを事前検査し、失敗時は置換済みファイルを全復元する
        out_dir.mkdir(parents=True, exist_ok=True)
        publish_names = [*staged_bvh_names, "manifest.json"]
        for name in publish_names:
            dest = out_dir / name
            if dest.exists() and dest.is_dir():
                raise IsADirectoryError(f"出力先に同名ディレクトリが存在します: {dest}")

        replaced: list[tuple[Path, Path | None]] = []
        try:
            for name in publish_names:
                src_p = stage_dir / name
                dest_p = out_dir / name
                bak_p: Path | None = None
                if dest_p.exists():
                    bak_p = backup_dir / name
                    os.replace(dest_p, bak_p)
                # 退避成功後・配置前に復元対象へ登録し、配置失敗時も確実にロールバック対象にする
                replaced.append((dest_p, bak_p))
                os.replace(src_p, dest_p)
        except Exception as pub_exc:
            unrestored: list[tuple[Path, Path, str]] = []
            for dest_p, bak_p in reversed(replaced):
                try:
                    if bak_p is not None and bak_p.exists():
                        os.replace(bak_p, dest_p)
                    elif dest_p.exists():
                        dest_p.unlink()
                except OSError as rb_exc:
                    if bak_p is not None and bak_p.exists():
                        unrestored.append((dest_p, bak_p, str(rb_exc)))
            if unrestored:
                recovery_dir = Path(tempfile.mkdtemp(dir=out_dir.parent, prefix=".aist_recovery_"))
                for _, bak_p, _ in unrestored:
                    try:
                        os.replace(bak_p, recovery_dir / bak_p.name)
                    except OSError:
                        pass
                raise RuntimeError(
                    f"公開失敗後の復元に一部失敗しました。未復元バックアップを {recovery_dir} に保全しました: {pub_exc}"
                ) from pub_exc
            raise

    return {
        "ok": True,
        "outDir": str(out_dir),
        "manifest": str(out_dir / "manifest.json"),
        "clipCount": len(clips_meta),
        "genreCounts": genre_counts,
        "license": license_id,
    }


__all__ = [
    "AIST_GENRE_INFO",
    "AIST_RESEARCH_LICENSE",
    "import_aist_motions",
    "matrix_to_zyx_degrees",
    "rodrigues",
    "smpl_motion_to_bvh_text",
]
