"""Depth/Normal/Albedo/ID/2D Motion Vector を連番書き出し・検証するフルAOVパイプライン。"""

import argparse
import ctypes as ct
import errno
import hashlib
import json
import math
import os
import sys
import tempfile
from bisect import bisect_right
from functools import cache
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator
from PIL import Image, UnidentifiedImageError

from diagnostics import PIXEL, Frame, stable_id, target_scene
from frame_cache import renderer_version
from render import Material, get_lib, save_png, verify_loaded_lib
from scene import open_project
from scene_draw import Batch, draw_scene
from scene_io import require
from sequence import Sequence

ALL_CHANNELS = (
    "rgb",
    "depth",
    "normal",
    "albedo",
    "objectId",
    "materialId",
    "motionVector",
)
VALID_FORMATS = ("npy", "png", "both")
VALID_DIRECTIONS = ("forward", "backward")

_ALPHA_BLEND_CUTOFF = -2.0
_OUTLINE_MODE = 4
_MV_STD_MODE = -1
_MV_MTOON_MODE = 5
_RENAME_EXCL_DARWIN = 0x4
_RENAME_NOREPLACE_LINUX = 1
_AT_FDCWD_LINUX = -100

_UNLIT_LIGHT = {
    "direction": [0.0, 1.0, 0.0],
    "color": [1.0, 1.0, 1.0],
    "ambient": 0.0,
    "diffuse": 0.0,
    "lights": [],
    "shadowMap": 0,
    "shadowBias": 0.001,
    "shadowNormalBias": 0.001,
    "shadowBlur": 0,
}


@cache
def _manifest_validator():
    schema_path = Path(__file__).with_name("aov_export.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def _reject_duplicate_keys(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"JSON に重複キーが含まれています: {k}")
        obj[k] = v
    return obj


def _loads_strict_json(raw_bytes: bytes):
    try:
        return json.loads(
            raw_bytes.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"JSON の解析に失敗しました: {exc}") from exc


def _to_finite_float(value, path):
    require(
        isinstance(value, (int, float, np.number)) and not isinstance(value, bool),
        path,
        "数値が必要です",
    )
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(f"{path}: 数値が浮動小数点の範囲を超えています") from exc
    require(math.isfinite(num), path, "非有限値(NaN/Inf)は使用できません")
    return num


def _require_finite_tree(value, path="$"):
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        _to_finite_float(value, path)
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _require_finite_tree(item, f"{path}[{idx}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _require_finite_tree(item, f"{path}.{key}")


def _expected_npy_spec(channel, height, width):
    specs = {
        "rgb": ("|u1", [height, width, 3]),
        "depth": ("<f4", [height, width]),
        "normal": ("<f4", [height, width, 3]),
        "albedo": ("<f4", [height, width, 3]),
        "objectId": ("<u4", [height, width]),
        "materialId": ("<u4", [height, width]),
        "motionVector": ("<f4", [height, width, 3]),
    }
    return specs[channel]


def validate_manifest_doc(doc):
    """aov_manifest.json の構造・有限値・範囲整合性を検証する。"""
    require(
        isinstance(doc, dict) and doc.get("kind") == "aov_sequence_manifest",
        "$.kind",
        "aov_sequence_manifest 形式の JSON が必要です",
    )
    _require_finite_tree(doc)
    errors = sorted(
        _manifest_validator().iter_errors(doc),
        key=lambda e: [str(p) for p in e.path],
    )
    if errors:
        e = errors[0]
        path = ".".join(map(str, e.path)) or "$"
        raise ValueError(f"AOV マニフェスト スキーマ違反 ({path}): {e.message}")
    start_f, end_f = doc["frameRange"]
    require(
        0 <= start_f < end_f <= doc["totalFrames"],
        "$.frameRange",
        "frameRange が totalFrames の範囲と整合しません",
    )
    require(
        len(doc["frames"]) == end_f - start_f,
        "$.frames",
        "frames 配列の長さが frameRange と一致しません",
    )
    for idx, rec in enumerate(doc["frames"]):
        require(
            int(rec["frame"]) == start_f + idx,
            f"$.frames[{idx}].frame",
            f"フレーム番号が連続していません: {rec['frame']} != {start_f + idx}",
        )
    return doc


def parse_channels(raw_values):
    """カンマ区切り・複数指定のチャンネル指定を正規化して順序付きタプルで返す。"""
    if not raw_values:
        return ALL_CHANNELS
    tokens = []
    for item in raw_values:
        for tok in str(item).split(","):
            name = tok.strip()
            if name:
                tokens.append(name)
    require(bool(tokens), "$.channels", "1つ以上のチャンネルを指定してください")
    for tok in tokens:
        require(
            tok == "all" or tok in ALL_CHANNELS,
            "$.channels",
            f"未対応のAOVチャンネルです: {tok}",
        )
    if "all" in tokens:
        return ALL_CHANNELS
    return tuple(dict.fromkeys(tokens))


def parse_formats(fmt):
    """出力フォーマット指定 ('npy' | 'png' | 'both') をタプルに変換する。"""
    require(
        fmt in VALID_FORMATS,
        "$.format",
        f"format は {', '.join(VALID_FORMATS)} から指定してください",
    )
    return ("npy", "png") if fmt == "both" else (fmt,)


def parse_frame_range(spec, total_frames):
    """'START:END' または 'FRAME' を half-open [start, end) に変換する。"""
    require(
        type(total_frames) is int and total_frames >= 1,
        "$.frames",
        "プロジェクトの総フレーム数が不正です",
    )
    if spec is None or str(spec).strip() == "":
        return 0, total_frames
    text = str(spec).strip()
    if ":" not in text:
        try:
            idx = int(text)
        except ValueError as exc:
            raise ValueError(f"フレーム指定が不正です: {text}") from exc
        require(0 <= idx < total_frames, "$.frames", f"フレーム番号が範囲外です: {idx}")
        return idx, idx + 1
    parts = text.split(":")
    require(
        len(parts) == 2,
        "$.frames",
        f"フレーム範囲は START:END 形式で指定してください: {text}",
    )
    try:
        start = 0 if parts[0].strip() == "" else int(parts[0].strip())
        end = total_frames if parts[1].strip() == "" else int(parts[1].strip())
    except ValueError as exc:
        raise ValueError(f"フレーム範囲に整数以外が含まれています: {text}") from exc
    require(
        0 <= start < end <= total_frames,
        "$.frames",
        f"フレーム範囲 [{start}, {end}) が総フレーム数 {total_frames} に対して不正です",
    )
    return start, end


def _ensure_project_bakes(project):
    scenes = list(project.scenes.values()) if isinstance(project, Sequence) else [project]
    for sc in scenes:
        for motion in sc.choreos.values():
            motion.bake()
        for node, spring in sc.springs.items():
            spring.bake(lambda frame, s=sc, n=node: s.spring_sample(n, frame))
        if sc.ibl:
            sc.ibl.bake()
        sc.prepare_parallel()


def _project_shot_key(project, frame):
    """ショット境界・シーケンスクリップ境界を識別する (clip_idx, shot_idx) を返す。"""
    starts = [int(s["start"]) for s in project.shots]
    shot_idx = max(0, bisect_right(starts, frame) - 1)
    if isinstance(project, Sequence):
        clip_idx, _, _ = project.locate(frame)
        return int(clip_idx), shot_idx
    return 0, shot_idx


def _clone_motion_material(orig_mat):
    """元材質のアルファ/MToon/UVアニメ/mipmap/face_uvを完全継承し、AOV albedoにvertex_colorのみを通す。"""
    mv_mat = Material.from_buffer_copy(orig_mat)
    mv_mat.mode = _MV_MTOON_MODE if int(orig_mat.mode) == 3 else _MV_STD_MODE
    mv_mat.pbr = 0
    mv_mat.style = None
    mv_mat.lightmap = None
    if hasattr(orig_mat, "images"):
        mv_mat.images = list(orig_mat.images)
    return mv_mat


def _index_surface_batches(batches):
    """不透明・マスク本体バッチに (orig_1based_idx, key, batch) を付与して返す。"""
    counts = {}
    indexed = []
    # ガラスは別パスで描くので、通常のAOVと同じバッチ番号を使う。
    surfaces = (batch for batch in batches if batch.glass is None)
    for orig_idx, batch in enumerate(surfaces, start=1):
        mat = batch.mat
        if mat.cutoff == _ALPHA_BLEND_CUTOFF or mat.mode == _OUTLINE_MODE:
            continue
        base_key = (batch.owner, batch.slot)
        seq = counts.get(base_key, 0)
        counts[base_key] = seq + 1
        indexed.append((orig_idx, (batch.owner, batch.slot, seq), batch))
    return indexed


def motion_samples(batches_cur, mvp_cur, batches_adj, width, height, samples, frame_index, uv_time):
    """現在の可視面に対応する隣接時刻のワールド位置を、書き出しと時間AAで共有する。"""
    cur_indexed = _index_surface_batches(batches_cur)
    if not cur_indexed:
        return None

    adj_map = {key: batch for _, key, batch in _index_surface_batches(batches_adj)}
    mv_batches = []
    matched_lut = [False]
    mv_to_orig = [0]

    for orig_idx, key, batch in cur_indexed:
        adj = adj_map.get(key)
        is_matched = (
            adj is not None
            and adj.pos.shape == batch.pos.shape
            and np.array_equal(adj.ids, batch.ids)
        )
        n_verts = len(batch.pos)
        if batch.color is not None and batch.color.shape == (n_verts, 4):
            mv_color = np.ascontiguousarray(batch.color.copy(), dtype=np.float32)
        else:
            mv_color = np.ones((n_verts, 4), dtype=np.float32)
        if is_matched:
            mv_color[:, :3] = np.asarray(adj.pos, dtype=np.float32)
        else:
            mv_color[:, :3] = np.asarray(batch.pos, dtype=np.float32)
        mv_mat = _clone_motion_material(batch.mat)
        mv_batches.append(
            Batch(
                batch.pos,
                batch.normal,
                batch.uv,
                mv_color,
                batch.ids,
                mv_mat,
                batch.mirror,
                batch.owner,
                None,
                None,
                ground_y=batch.ground_y,
                slot=batch.slot,
            )
        )
        matched_lut.append(is_matched)
        mv_to_orig.append(orig_idx)

    ss = int(samples)
    mv_pixels = np.zeros((height, width), PIXEL)
    mv_light = {**_UNLIT_LIGHT, "uvTime": float(uv_time)}
    draw_scene(
        mv_batches,
        mvp_cur,
        width,
        height,
        ss,
        [0.0, 0.0, 0.0],
        mv_light,
        frame=frame_index,
        capture={"pixels": mv_pixels},
    )

    return mv_pixels, matched_lut, mv_to_orig


def compute_motion_vectors(
    batches_cur,
    mvp_cur,
    batches_adj,
    mvp_adj,
    width,
    height,
    *,
    samples=1,
    frame_index=0,
    uv_time=0.0,
    orig_pixels=None,
    direction="forward",
    distortion=0.0,
):
    """C++ タイルラスタライザの透視補正補間で厳密な 2D 変位＋有効マスク (H, W, 3) [dx, dy, valid] を算出する。

    - forward: screen(t+1) - screen(t)
    - backward: screen(t) - screen(t-1)
    - valid: 1.0=有効計測, 0.0=背景/未マッチ/半透明/不一致/背面クリップ
    """
    flow = np.zeros((height, width, 3), dtype=np.float32)
    samples_out = motion_samples(batches_cur, mvp_cur, batches_adj, width, height,
                                 samples, frame_index, uv_time)
    if samples_out is None:
        return flow
    mv_pixels, matched_lut, mv_to_orig = samples_out
    ss = int(samples)
    lut = np.asarray(matched_lut, dtype=bool)
    orig_lut = np.asarray(mv_to_orig, dtype=np.int32)
    b_mv = mv_pixels["batch"]
    require(
        int(b_mv.min()) >= 0 and int(b_mv.max()) < len(lut),
        "$.motionVector",
        "モーションパスのバッチIDが想定範囲外です",
    )
    valid = (b_mv > 0) & lut[b_mv]
    if orig_pixels is not None:
        orig_b = orig_pixels["batch"]
        orig_d = orig_pixels["depth"]
        mv_d = mv_pixels["depth"]
        depth_tol = 1e-3 * np.maximum(1.0, np.abs(orig_d))
        valid = valid & (orig_lut[b_mv] == orig_b) & (np.abs(mv_d - orig_d) <= depth_tol)

    ys, xs = np.nonzero(valid)
    if len(xs) == 0:
        return flow

    p_adj = mv_pixels["albedo"][ys, xs].astype(np.float64)
    homo = np.concatenate([p_adj, np.ones((len(xs), 1), dtype=np.float64)], axis=1)
    clip = homo @ np.asarray(mvp_adj, dtype=np.float64).T
    cw = clip[:, 3]
    ok = (
        np.isfinite(cw)
        & (cw > 1e-6)
        & np.isfinite(clip[:, 0])
        & np.isfinite(clip[:, 1])
    )
    if not np.any(ok):
        return flow

    nx = clip[ok, 0] / cw[ok]
    ny = clip[ok, 1] / cw[ok]
    # capture_surface と同一のサブサンプル原点 ((ss - 1) // 2 + 0.5) / ss を使用
    sub_offset = ((ss - 1) // 2 + 0.5) / float(ss)
    x_adj = (nx + 1.0) * 0.5 * float(width)
    y_adj = (1.0 - ny) * 0.5 * float(height)
    x_cur = xs[ok].astype(np.float64) + sub_offset
    y_cur = ys[ok].astype(np.float64) + sub_offset

    if direction == "forward":
        dx = x_adj - x_cur
        dy = y_adj - y_cur
    else:
        dx = x_cur - x_adj
        dy = y_cur - y_adj

    fin = np.isfinite(dx) & np.isfinite(dy)
    if np.any(fin):
        ys_ok = ys[ok][fin]
        xs_ok = xs[ok][fin]
        flow[ys_ok, xs_ok, 0] = dx[fin].astype(np.float32)
        flow[ys_ok, xs_ok, 1] = dy[fin].astype(np.float32)
        flow[ys_ok, xs_ok, 2] = 1.0
    if distortion:
        display = np.empty_like(flow)
        get_lib().v4_lens_motion(
            display.ctypes.data, flow.ctypes.data, width, height, distortion, sub_offset,
            1 if direction == "forward" else -1,
        )
        return display
    return flow


def _linear_to_srgb_u8(arr):
    c = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
    srgb = np.where(
        c <= 0.0031308,
        12.92 * c,
        1.055 * np.power(np.maximum(c, 0.0), 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def _id_to_rgb_u8(id_map):
    """32-bit 安定IDから 32-bit xorshift-multiply で決定論的 RGB 色マップを生成する（背景0は黒）。"""
    ids = np.asarray(id_map, dtype=np.uint32)
    h, w = ids.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    nz = ids != 0
    if not np.any(nz):
        return out
    v = ids[nz].astype(np.uint64)
    x = ((v ^ (v >> 16)) * np.uint64(0x45D9F3B)) & np.uint64(0xFFFFFFFF)
    r = ((x & np.uint64(0xFF)) * np.uint64(200) // np.uint64(255) + np.uint64(55)).astype(
        np.uint8
    )
    g = (
        (((x >> np.uint64(8)) & np.uint64(0xFF)) * np.uint64(200) // np.uint64(255))
        + np.uint64(55)
    ).astype(np.uint8)
    b = (
        (((x >> np.uint64(16)) & np.uint64(0xFF)) * np.uint64(200) // np.uint64(255))
        + np.uint64(55)
    ).astype(np.uint8)
    out[nz, 0] = r
    out[nz, 1] = g
    out[nz, 2] = b
    return out


def visualize_channel_rgb(channel, data, *, hit_mask, depth_max=10.0, flow_range=32.0):
    """AOV チャンネル配列を外部コンポジタ/ControlNet 互換の uint8 RGB 画像へ変換する。"""
    if channel == "rgb":
        return np.ascontiguousarray(data, dtype=np.uint8)
    if channel == "depth":
        d = np.asarray(data, dtype=np.float32)
        inv = np.where(hit_mask & (d > 0.0), np.clip(1.0 - d / float(depth_max), 0.0, 1.0), 0.0)
        u8 = np.clip(np.rint(inv * 255.0), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(np.repeat(u8[..., None], 3, axis=2))
    if channel == "normal":
        n = np.asarray(data, dtype=np.float32)
        rgb = np.where(hit_mask[..., None], np.clip(n * 0.5 + 0.5, 0.0, 1.0), 0.0)
        return np.ascontiguousarray(np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8))
    if channel == "albedo":
        rgb = np.where(hit_mask[..., None], np.asarray(data, dtype=np.float32), 0.0)
        return np.ascontiguousarray(_linear_to_srgb_u8(rgb))
    if channel in ("objectId", "materialId"):
        return np.ascontiguousarray(_id_to_rgb_u8(data))
    if channel == "motionVector":
        scale = _to_finite_float(flow_range, "$.flowRange")
        require(scale > 0.0, "$.flowRange", "flow-range は正の数値が必要です")
        mv = np.asarray(data, dtype=np.float32)
        valid = mv[..., 2] > 0.5
        # RG 128-centered (R=dx, G=dy), B=255(有効) / 0(無効)。float64除算で極小flow_rangeの0丸めを防止
        xy = mv[..., :2].astype(np.float64)
        with np.errstate(over="ignore"):
            dx_n = np.clip(xy[..., 0] / scale, -1.0, 1.0)
            dy_n = np.clip(xy[..., 1] / scale, -1.0, 1.0)
        r = np.where(valid, np.clip(0.5 + dx_n * 0.5, 0.0, 1.0), 0.5)
        g = np.where(valid, np.clip(0.5 + dy_n * 0.5, 0.0, 1.0), 0.5)
        b = np.where(valid, 1.0, 0.0)
        rgb = np.stack([r, g, b], axis=-1)
        return np.ascontiguousarray(np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8))
    raise ValueError(f"未対応のAOVチャンネルです: {channel}")


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def _save_npy(path: Path, array: np.ndarray):
    arr = np.ascontiguousarray(array)
    if np.issubdtype(arr.dtype, np.floating):
        require(
            bool(np.isfinite(arr).all()),
            f"$.files.{path.name}",
            "書き出し配列に非有限値(NaN/Inf)が含まれています",
        )
    with path.open("wb") as fp:
        np.save(fp, arr, allow_pickle=False)
    return {
        "file": path.name,
        "dtype": arr.dtype.str,
        "shape": list(arr.shape),
        "sha256": _sha256_file(path),
    }


def _save_png(path: Path, rgb: np.ndarray):
    save_png(path, rgb)
    return {
        "file": path.name,
        "sha256": _sha256_file(path),
    }


def _get_atomic_rename_fn():
    """現在の OS で非置換の原子的ディレクトリ公開関数が利用可能か検証して返す。"""
    if sys.platform == "darwin":
        libc = ct.CDLL(None, use_errno=True)
        fn = getattr(libc, "renamex_np", None)
        if fn is not None:
            fn.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_uint]
            fn.restype = ct.c_int
            return "darwin", fn
    elif sys.platform.startswith("linux"):
        libc = ct.CDLL(None, use_errno=True)
        fn = getattr(libc, "renameat2", None)
        if fn is not None:
            fn.argtypes = [ct.c_int, ct.c_char_p, ct.c_int, ct.c_char_p, ct.c_uint]
            fn.restype = ct.c_int
            return "linux", fn
    raise RuntimeError(
        "既存ディレクトリの置換を禁止する原子的公開API(renamex_np/renameat2)が利用できない環境です"
    )


def _publish_new_dir_atomic(stage_dir: Path, out_dir: Path):
    """既存ディレクトリ(空ディレクトリ含む)を絶対に置換せず一括公開する。"""
    kind, fn = _get_atomic_rename_fn()
    stage_dir.chmod(0o755)
    old_b = os.fsencode(stage_dir)
    new_b = os.fsencode(out_dir)
    if kind == "darwin":
        rc = fn(old_b, new_b, _RENAME_EXCL_DARWIN)
    else:
        rc = fn(_AT_FDCWD_LINUX, old_b, _AT_FDCWD_LINUX, new_b, _RENAME_NOREPLACE_LINUX)
    if rc == 0:
        return
    err = ct.get_errno()
    if err in (errno.EEXIST, errno.ENOTEMPTY):
        raise ValueError(
            f"既存ディレクトリ保護のため新しい出力先を指定してください: {out_dir}"
        )
    raise OSError(err, os.strerror(err), str(stage_dir), None, str(out_dir))


def _remap_material_ids(project, frame_obj, multi_scene):
    """複数子シーンの Sequence 間で材質 ID が衝突しないよう子シーン識別子を含めて再マップする。"""
    mat_arr = frame_obj.channels["materialId"]
    if not multi_scene:
        return mat_arr, dict(frame_obj.materials)

    rel_scene = Path(os.path.relpath(frame_obj.scene.path, project.path.parent)).as_posix()
    remapped_arr = np.zeros_like(mat_arr)
    remapped_meta = {}
    for old_id, entry in frame_obj.materials.items():
        new_id = stable_id(["material", rel_scene, entry["node"], entry["slot"]])
        new_entry = {**entry, "scene": rel_scene}
        require(
            remapped_meta.setdefault(new_id, new_entry) == new_entry,
            "$.materials",
            "子シーン再マップ後に材質IDが衝突しました",
        )
        remapped_arr[mat_arr == old_id] = new_id
    return remapped_arr, remapped_meta


def export_aov_sequence(
    input_path,
    out_dir,
    *,
    channels=ALL_CHANNELS,
    frames_spec=None,
    fmt="both",
    direction="forward",
    reset_on_cut=True,
    flow_range=32.0,
    depth_max=10.0,
    profile=None,
    bakes=None,
):
    """Scene または Sequence からマルチチャンネル AOV シーケンス＋マニフェストを原子的に出力する。"""
    channels = parse_channels(channels if isinstance(channels, (list, tuple)) else [channels])
    formats = parse_formats(fmt)
    require(
        direction in VALID_DIRECTIONS,
        "$.direction",
        f"direction は {', '.join(VALID_DIRECTIONS)} を指定してください",
    )
    flow_range = _to_finite_float(flow_range, "$.flowRange")
    require(flow_range > 0.0, "$.flowRange", "flow-range は正の数値が必要です")
    depth_max = _to_finite_float(depth_max, "$.depthMax")
    require(depth_max > 0.0, "$.depthMax", "depth-max は正の数値が必要です")

    input_path = Path(input_path).resolve()
    out_dir = Path(out_dir).resolve()
    require(
        not out_dir.exists(),
        "$.outDir",
        f"出力先は新しいディレクトリを指定してください: {out_dir}",
    )

    _get_atomic_rename_fn()
    # ロード済みネイティブライブラリのバイナリ指紋とディスク上の実装を照合し、差し替えを検出
    _, loaded_sha = verify_loaded_lib()
    engine = renderer_version()

    project = open_project(input_path, bakes, profile=profile)
    _ensure_project_bakes(project)
    project.verify_assets()
    start_f, end_f = parse_frame_range(frames_spec, project.frames)
    pad = max(5, len(str(max(0, project.frames - 1))))
    multi_scene = isinstance(project, Sequence) and len(project.scenes) > 1

    want_motion = "motionVector" in channels
    geom_cache = {}

    def get_geom(f_idx):
        cached = geom_cache.get(f_idx)
        if cached is not None:
            return cached
        sc, local_f = target_scene(project, f_idx)
        geom = sc.frame_geometry(local_f)
        val = (sc, local_f, geom)
        geom_cache[f_idx] = val
        return val

    objects_all = {}
    materials_all = {}
    frame_records = []

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".aov-export-", dir=out_dir.parent) as tmp:
        stage_dir = Path(tmp)
        for f_idx in range(start_f, end_f):
            # 最大 2 フレーム分のみキャッシュ保持し、前方先読みした幾何を次フレームで再利用
            for k in [k for k in geom_cache if k < f_idx - 1]:
                del geom_cache[k]

            sc_cur, local_cur, geom_cur = get_geom(f_idx)
            frame_obj = Frame(project, f_idx, geometry=geom_cur, keep_raster=want_motion)

            for obj_id, node_name in frame_obj.objects.items():
                key = str(obj_id)
                require(
                    objects_all.setdefault(key, node_name) == node_name,
                    "$.objects",
                    "フレーム間で診断 objectId が衝突しました",
                )

            mat_arr, mat_meta = _remap_material_ids(project, frame_obj, multi_scene)
            for mat_id, mat_entry in mat_meta.items():
                key = str(mat_id)
                require(
                    materials_all.setdefault(key, mat_entry) == mat_entry,
                    "$.materials",
                    "フレーム間で診断 materialId が衝突しました",
                )

            motion_valid = False
            motion_reason = "not_requested"
            motion_arr = None
            if want_motion:
                adj_idx = f_idx + 1 if direction == "forward" else f_idx - 1
                if not (0 <= adj_idx < project.frames):
                    motion_arr = np.zeros(
                        (frame_obj.scene.h, frame_obj.scene.w, 3), dtype=np.float32
                    )
                    motion_reason = "boundary"
                else:
                    clip_cur, shot_cur = _project_shot_key(project, f_idx)
                    clip_adj, shot_adj = _project_shot_key(project, adj_idx)
                    sc_adj_probe, local_adj_probe = target_scene(project, adj_idx)
                    clip_discontinuous = (
                        clip_cur != clip_adj
                        or sc_cur is not sc_adj_probe
                        or abs(local_adj_probe - local_cur) != 1
                    )
                    shot_cut = reset_on_cut and (shot_cur != shot_adj)
                    if clip_discontinuous or shot_cut:
                        motion_arr = np.zeros(
                            (frame_obj.scene.h, frame_obj.scene.w, 3), dtype=np.float32
                        )
                        motion_reason = "shot_cut"
                    else:
                        _, _, geom_adj = get_geom(adj_idx)
                        adj_batches, adj_mvp = geom_adj[4], geom_adj[5]
                        motion_arr = compute_motion_vectors(
                            frame_obj.batches,
                            frame_obj.mvp,
                            adj_batches,
                            adj_mvp,
                            frame_obj.scene.w,
                            frame_obj.scene.h,
                            samples=frame_obj.scene.samples,
                            frame_index=frame_obj.index,
                            uv_time=frame_obj.light.get("uvTime", 0.0),
                            orig_pixels=frame_obj.raster_pixels,
                            direction=direction,
                            distortion=sc_cur.quality.distortion if sc_cur.quality else 0.0,
                        )
                        motion_valid = True
                        motion_reason = "ok"

            hit_mask = frame_obj.pixels["batch"] > 0
            hit_fraction = float(np.mean(hit_mask))
            depth_arr = frame_obj.channels["depth"]
            hit_depth = depth_arr[hit_mask & (depth_arr > 0.0)]
            depth_min_val = float(np.min(hit_depth)) if hit_depth.size else None
            depth_max_val = float(np.max(hit_depth)) if hit_depth.size else None

            motion_valid_frac = None
            motion_mean_px = None
            motion_max_px = None
            motion_clipped_px = None
            if motion_arr is not None:
                valid_px = motion_arr[..., 2] > 0.5
                motion_valid_frac = round(float(np.mean(valid_px)), 6)
                if motion_valid and np.any(valid_px):
                    dx_v = motion_arr[..., 0][valid_px]
                    dy_v = motion_arr[..., 1][valid_px]
                    mags = np.hypot(dx_v, dy_v)
                    motion_mean_px = float(np.mean(mags))
                    motion_max_px = float(np.max(mags))
                    clipped = (np.abs(dx_v) > flow_range) | (np.abs(dy_v) > flow_range)
                    motion_clipped_px = int(np.sum(clipped))
                elif motion_valid:
                    motion_clipped_px = 0

            channel_arrays = {
                "rgb": frame_obj.rgb,
                "depth": depth_arr,
                "normal": frame_obj.channels["normal"],
                "albedo": frame_obj.channels["albedo"],
                "objectId": frame_obj.channels["objectId"],
                "materialId": mat_arr,
            }
            if motion_arr is not None:
                channel_arrays["motionVector"] = motion_arr

            prefix = f"frame_{f_idx:0{pad}d}"
            file_entries = {}
            for ch in channels:
                arr = channel_arrays[ch]
                entry = {}
                if "npy" in formats:
                    entry["npy"] = _save_npy(stage_dir / f"{prefix}.{ch}.npy", arr)
                if "png" in formats:
                    rgb_vis = visualize_channel_rgb(
                        ch,
                        arr,
                        hit_mask=hit_mask,
                        depth_max=depth_max,
                        flow_range=flow_range,
                    )
                    entry["png"] = _save_png(stage_dir / f"{prefix}.{ch}.png", rgb_vis)
                file_entries[ch] = entry

            _, shot_idx = _project_shot_key(project, f_idx)
            frame_records.append(
                {
                    "frame": f_idx,
                    "shotIndex": shot_idx,
                    "camera": str(frame_obj.shot.get("camera", "")),
                    "mvp": np.asarray(frame_obj.mvp, dtype=np.float64).tolist(),
                    "motionValid": motion_valid,
                    "motionReason": motion_reason,
                    "stats": {
                        "hitFraction": round(hit_fraction, 6),
                        "depthMin": depth_min_val,
                        "depthMax": depth_max_val,
                        "motionValidFraction": motion_valid_frac,
                        "motionMeanPx": motion_mean_px,
                        "motionMaxPx": motion_max_px,
                        "motionClippedPixels": motion_clipped_px,
                    },
                    "files": file_entries,
                }
            )

        project.verify_assets()
        _, end_sha = verify_loaded_lib()
        require(
            renderer_version() == engine and end_sha == loaded_sha,
            "$.renderer",
            "AOV書き出し中にエンジン実装が更新されました。再実行してください",
        )

        motion_formula = (
            "screen(t+1) - screen(t)"
            if direction == "forward"
            else "screen(t) - screen(t-1)"
        )
        def _scene_fp(sc):
            bakes_fp = {}
            for node, bake in sorted(getattr(sc, "springs", {}).items()):
                rot = bake._pose_data()
                bakes_fp[node] = hashlib.sha256(
                    np.ascontiguousarray(rot).tobytes()
                ).hexdigest()
            return {
                "sceneSha256": sc.scene_hash,
                "profile": getattr(sc, "profile", None),
                "assets": dict(sorted(sc.hashes.items())),
                "springBakes": bakes_fp,
            }

        if isinstance(project, Sequence):
            fp_payload = {
                "kind": "sequence",
                "sequenceSha256": project.scene_hash,
                "assets": dict(sorted(project.hashes.items())),
                "scenes": {
                    str(name): _scene_fp(sc)
                    for name, sc in sorted(project.scenes.items())
                },
            }
        else:
            fp_payload = {
                "kind": "scene",
                **_scene_fp(project),
            }
        input_fp = hashlib.sha256(
            json.dumps(fp_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        manifest = {
            "version": 1,
            "kind": "aov_sequence_manifest",
            "renderer": engine,
            "sourceName": input_path.name,
            "sourceSha256": project.scene_hash,
            "inputFingerprint": input_fp,
            "width": int(project.w),
            "height": int(project.h),
            "fps": float(project.fps),
            "totalFrames": int(project.frames),
            "frameRange": [start_f, end_f],
            "channels": list(channels),
            "formats": list(formats),
            "encoding": {
                "depthMax": depth_max,
                "depthUnit": "view_z_meters",
                "normalSpace": "world_unit",
                "motionDirection": direction,
                "motionResetOnCut": bool(reset_on_cut),
                "motionFlowRange": flow_range,
                "motionUnit": "pixels",
                "motionYAxis": "down",
                "motionVectorChannels": ["dx_px", "dy_px", "valid"],
                "motionFormula": motion_formula,
                "motionPngEncoding": "rg_centered_128_b_valid",
            },
            "objects": dict(sorted(objects_all.items())),
            "materials": dict(sorted(materials_all.items())),
            "frames": frame_records,
        }
        validate_manifest_doc(manifest)
        (stage_dir / "aov_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        _publish_new_dir_atomic(stage_dir, out_dir)

    return {
        "ok": True,
        "outDir": str(out_dir),
        "manifest": str(out_dir / "aov_manifest.json"),
        "frames": len(frame_records),
        "frameRange": [start_f, end_f],
        "channels": list(channels),
        "formats": list(formats),
    }


def validate_aov_export(manifest_path):
    """aov_manifest.json と配下の全 AOV ファイルの内部整合性（SHA-256・形式・寸法・数値健全性）を検証する。

    注意: マニフェストと出力ファイルの内部整合性検査であり、暗号学的署名による真正性保証ではない。
    """
    manifest_path = Path(manifest_path).resolve()
    require(
        manifest_path.is_file(),
        "$.manifest",
        f"マニフェストが見つかりません: {manifest_path}",
    )
    try:
        raw = manifest_path.read_bytes()
    except OSError as exc:
        raise ValueError(f"マニフェストを読み込めません: {manifest_path} ({exc})") from exc
    doc = _loads_strict_json(raw)
    validate_manifest_doc(doc)

    root = manifest_path.parent
    width, height = int(doc["width"]), int(doc["height"])
    pad = max(5, len(str(max(0, int(doc["totalFrames"]) - 1))))
    checked_files = 0
    seen_files = set()
    expected_channels = set(doc["channels"])
    expected_formats = set(doc["formats"])
    known_object_ids = {int(k) for k in doc["objects"]}
    known_material_ids = {int(k) for k in doc["materials"]}
    start_f, end_f = int(doc["frameRange"][0]), int(doc["frameRange"][1])

    for idx, rec in enumerate(doc["frames"]):
        expected_frame = start_f + idx
        require(
            rec["frame"] == expected_frame,
            f"$.frames[{idx}].frame",
            "フレーム番号が連番ではありません",
        )
        require(
            set(rec["files"].keys()) == expected_channels,
            f"$.frames[{idx}].files",
            "フレームのチャンネル一覧がマニフェスト定義と一致しません",
        )
        for ch, fmt_map in rec["files"].items():
            require(
                set(fmt_map.keys()) == expected_formats,
                f"$.frames[{idx}].files.{ch}",
                "フォーマット一覧がマニフェスト定義と一致しません",
            )
            for fmt_name, meta in fmt_map.items():
                entry_path = f"$.frames[{idx}].files.{ch}.{fmt_name}"
                rel = meta["file"]
                expected_name = f"frame_{expected_frame:0{pad}d}.{ch}.{fmt_name}"
                require(
                    rel == expected_name,
                    entry_path,
                    f"ファイル名が規約 ({expected_name}) と一致しません: {rel}",
                )
                target = (root / rel).resolve()
                require(
                    target.is_relative_to(root) and target.is_file(),
                    entry_path,
                    f"AOV ファイルが見つからないか範囲外です: {rel}",
                )
                require(
                    target not in seen_files,
                    entry_path,
                    f"同一 AOV ファイルが重複参照されています: {rel}",
                )
                seen_files.add(target)
                actual_sha = _sha256_file(target)
                require(
                    actual_sha == meta["sha256"],
                    f"{entry_path}.sha256",
                    f"SHA-256 が一致しません: {rel}",
                )
                if fmt_name == "npy":
                    exp_dtype, exp_shape = _expected_npy_spec(ch, height, width)
                    require(
                        meta["dtype"] == exp_dtype and meta["shape"] == exp_shape,
                        entry_path,
                        f"メタデータの dtype/shape がチャンネル仕様と一致しません: {rel}",
                    )
                    try:
                        loaded = np.load(target, allow_pickle=False, mmap_mode="r")
                    except (OSError, ValueError, EOFError) as exc:
                        raise ValueError(
                            f"{entry_path}: .npy の読み込みに失敗しました: {rel} ({exc})"
                        ) from exc
                    if not isinstance(loaded, np.ndarray):
                        if hasattr(loaded, "close"):
                            loaded.close()
                        raise ValueError(
                            f"{entry_path}: 単一配列 .npy ではないファイルです: {rel}"
                        )
                    require(
                        loaded.dtype.str == exp_dtype and list(loaded.shape) == exp_shape,
                        entry_path,
                        f".npy 実データの dtype/shape がチャンネル仕様と一致しません: {rel}",
                    )
                    if np.issubdtype(loaded.dtype, np.floating):
                        require(
                            bool(np.isfinite(loaded).all()),
                            entry_path,
                            f".npy に非有限値(NaN/Inf)が含まれています: {rel}",
                        )
                    if ch == "objectId":
                        present = {int(v) for v in np.unique(loaded) if int(v) != 0}
                        require(
                            present <= known_object_ids,
                            entry_path,
                            f"objectId にマニフェスト未登録の ID が含まれています: {rel}",
                        )
                    elif ch == "materialId":
                        present = {int(v) for v in np.unique(loaded) if int(v) != 0}
                        require(
                            present <= known_material_ids,
                            entry_path,
                            f"materialId にマニフェスト未登録の ID が含まれています: {rel}",
                        )
                    elif ch == "motionVector":
                        v_ch = loaded[..., 2]
                        require(
                            bool(np.all((v_ch == 0.0) | (v_ch == 1.0))),
                            entry_path,
                            f"motionVector の valid チャンネルは 0.0 または 1.0 が必要です: {rel}",
                        )
                        if not rec["motionValid"]:
                            require(
                                bool(np.all(v_ch == 0.0)),
                                entry_path,
                                f"無効フレームに有効な motionVector 画素が含まれています: {rel}",
                            )
                elif fmt_name == "png":
                    try:
                        with Image.open(target) as im:
                            require(
                                im.format == "PNG",
                                entry_path,
                                f"PNG 形式ではありません: {rel}",
                            )
                            require(
                                im.mode == "RGB" and im.size == (width, height),
                                entry_path,
                                f"PNG のモードまたは寸法がマニフェストと一致しません: {rel}",
                            )
                            im.load()
                            if ch == "motionVector" and not rec["motionValid"]:
                                require(
                                    bool(np.all(np.asarray(im)[..., 2] == 0)),
                                    entry_path,
                                    f"無効フレームの motionVector PNG に有効画素が含まれています: {rel}",
                                )
                    except (OSError, UnidentifiedImageError) as exc:
                        raise ValueError(
                            f"{entry_path}: PNG のデコードに失敗しました: {rel} ({exc})"
                        ) from exc
                checked_files += 1

    return {
        "ok": True,
        "manifest": str(manifest_path),
        "frames": end_f - start_f,
        "checkedFiles": checked_files,
        "channels": doc["channels"],
        "formats": doc["formats"],
    }


def configure_parser(parser, parents=()):
    subs = parser.add_subparsers(dest="aov_command", required=True)
    p_exp = subs.add_parser(
        "export",
        parents=list(parents),
        help="Depth/Normal/Albedo/ID/2D Motion Vector を連番書き出し",
    )
    p_exp.add_argument("input", type=Path, help="シーンまたはシーケンス JSON")
    p_exp.add_argument("--out-dir", type=Path, required=True, help="新規出力ディレクトリ")
    p_exp.add_argument(
        "--channels",
        action="append",
        help="出力チャンネル（カンマ区切りまたは複数指定: rgb,depth,normal,albedo,objectId,materialId,motionVector,all）",
    )
    p_exp.add_argument(
        "--frames", help="出力フレーム範囲（例: 0:30, 12, :60）。省略時は全フレーム"
    )
    p_exp.add_argument(
        "--format", default="both", choices=VALID_FORMATS, help="出力形式 (npy|png|both)"
    )
    p_exp.add_argument(
        "--direction",
        default="forward",
        choices=VALID_DIRECTIONS,
        help="Motion Vector 方向 (forward=screen(t+1)-screen(t), backward=screen(t)-screen(t-1))",
    )
    p_exp.add_argument(
        "--no-reset-on-cut",
        action="store_true",
        help="同一シーン内のショット切替境界でも Motion Vector をゼロ化せず連続投影する",
    )
    p_exp.add_argument(
        "--flow-range",
        type=float,
        default=32.0,
        help="Motion Vector PNG の正規化上限 [px]（既定 32.0）",
    )
    p_exp.add_argument(
        "--depth-max",
        type=float,
        default=10.0,
        help="Depth PNG の固定遠方クリップ距離 [m]（時間一貫性維持のため既定 10.0）",
    )
    p_exp.add_argument("--profile", help="シーンに定義した出力プロファイル")
    p_exp.add_argument("--bakes", type=Path, help="ベイクディレクトリ")

    p_val = subs.add_parser(
        "validate",
        parents=list(parents),
        help="aov_manifest.json と出力連番AOVの整合性を検証",
    )
    p_val.add_argument("manifest", type=Path, help="aov_manifest.json のパス")

    p_warp = subs.add_parser(
        "warp",
        parents=list(parents),
        help="厳密 2D Motion Vector を用いた外部キーフレーム RGB の時間ワープと遮蔽マスク生成",
    )
    p_warp.add_argument("manifest", type=Path, help="Plan E の aov_manifest.json（motionVector .npy 必須）")
    p_warp.add_argument(
        "--keyframe",
        action="append",
        required=True,
        help="キーフレーム指定 FRAME:IMAGE_PATH（複数指定可）",
    )
    p_warp.add_argument(
        "--pair-manifest",
        type=Path,
        help="逆方向 motionDirection の aov_manifest.json（双方向フロー遮蔽検査・両方向伝播用）",
    )
    p_warp.add_argument(
        "--fb-threshold",
        type=float,
        default=1.5,
        help="双方向フロー整合の許容誤差 [px]（既定 1.5）",
    )
    p_warp.add_argument(
        "--fallback-rgb",
        action="store_true",
        help="遮蔽・無効画素に元レンダリングの rgb AOV を補填する（occlusion_mask は常に 255）",
    )
    p_warp.add_argument("--out-dir", type=Path, required=True, help="新規出力ディレクトリ")

    p_br = subs.add_parser(
        "bridge",
        parents=list(parents),
        help="16-bit PNG (Depth/Motion) + sidecar + DaVinci Fusion .comp コンポジットブリッジを生成",
    )
    p_br.add_argument("manifest", type=Path, help="Plan E の aov_manifest.json")
    p_br.add_argument("--out-dir", type=Path, required=True, help="新規出力ディレクトリ")
    p_br.add_argument("--flow-range", type=float, help="16-bit Motion PNG の正規化上限 [px]（省略時はマニフェスト値）")
    p_br.add_argument("--depth-max", type=float, help="16-bit Depth PNG の最大距離 [m]（省略時はマニフェスト値）")
    return parser


def run(args):
    if args.aov_command == "export":
        result = export_aov_sequence(
            args.input,
            args.out_dir,
            channels=args.channels or ALL_CHANNELS,
            frames_spec=args.frames,
            fmt=args.format,
            direction=args.direction,
            reset_on_cut=not args.no_reset_on_cut,
            flow_range=args.flow_range,
            depth_max=args.depth_max,
            profile=args.profile,
            bakes=args.bakes,
        )
    elif args.aov_command == "validate":
        result = validate_aov_export(args.manifest)
    elif args.aov_command == "warp":
        from aov_bridge import warp_aov_sequence

        result = warp_aov_sequence(
            args.manifest,
            args.keyframe,
            args.out_dir,
            pair_manifest_path=args.pair_manifest,
            fb_threshold_px=args.fb_threshold,
            fallback_rgb=args.fallback_rgb,
        )
    elif args.aov_command == "bridge":
        from aov_bridge import export_compositing_bridge

        result = export_compositing_bridge(
            args.manifest,
            args.out_dir,
            flow_range=args.flow_range,
            depth_max=args.depth_max,
        )
    else:
        raise ValueError(f"未対応の aov サブコマンドです: {args.aov_command}")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


def main(argv=None):
    parser = configure_parser(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        print(
            json.dumps(
                {"ok": False, "path": getattr(exc, "path", "$"), "error": str(exc)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
