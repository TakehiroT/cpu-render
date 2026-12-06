"""Plan E の AOV 連番に対する厳密 2D Motion Vector ワープと DaVinci Fusion コンポジットブリッジ。"""

import hashlib
import io
import json
import math
import re
import shutil
import struct
import tempfile
import zlib
from functools import cache
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator
from PIL import Image, UnidentifiedImageError

from aov_export import (
    _loads_strict_json,
    _publish_new_dir_atomic,
    validate_manifest_doc,
)
from scene_io import require

MAX_JSON_BYTES = 32 * 1024 * 1024
MAX_PNG_RAW_BYTES = 256 * 1024 * 1024  # 256 MiB 展開上限
DEPTH_MAX_HIT_CODE = 65534
DEPTH_BG_CODE = 65535
MOTION_ZERO_CODE = 32767
MOTION_MAX_CODE = 65534


@cache
def _bridge_schema_doc():
    schema_path = Path(__file__).with_name("aov_bridge.schema.json")
    return json.loads(schema_path.read_text(encoding="utf-8"))


@cache
def _validator_for(kind: str):
    doc = _bridge_schema_doc()
    target = "warpManifest" if kind == "aov_warp_manifest" else "bridgeManifest"
    sub = {
        "$schema": doc["$schema"],
        "$defs": doc["$defs"],
        "$ref": f"#/$defs/{target}",
    }
    return Draft202012Validator(sub)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json_bytes(path: Path, doc) -> str:
    raw = (json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    require(len(raw) <= MAX_JSON_BYTES, "$.out", "出力 JSON が上限サイズを超えています")
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def write_png_16(path: Path, array: np.ndarray) -> str:
    """RFC 2083 準拠の真の 16-bit グレースケール (H,W) または RGB (H,W,3) PNG を書き出す。"""
    arr = np.asarray(array)
    require(arr.dtype == np.uint16, "$.png16", "16-bit PNG には uint16 配列が必要です")
    if arr.ndim == 2:
        h, w = arr.shape
        require(h > 0 and w > 0, "$.png16", "幅と高さは正の整数が必要です")
        color_type = 0
        row_bytes = np.ascontiguousarray(arr, dtype=">u2").view(np.uint8).reshape(h, w * 2)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        h, w, _ = arr.shape
        require(h > 0 and w > 0, "$.png16", "幅と高さは正の整数が必要です")
        color_type = 2
        row_bytes = np.ascontiguousarray(arr, dtype=">u2").view(np.uint8).reshape(h, w * 3 * 2)
    else:
        raise ValueError(f"16-bit PNG の配列形状が不正です: {arr.shape}")

    raw = np.empty((h, 1 + row_bytes.shape[1]), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = row_bytes

    ihdr = struct.pack(">IIBBBBB", w, h, 16, color_type, 0, 0, 0)
    idat = zlib.compress(raw.tobytes(), level=6)
    data = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(data)
    return _sha256_bytes(data)


def read_png_16(path: Path) -> np.ndarray:
    """RFC 2083 の 16-bit グレースケール / RGB PNG を厳格検証して uint16 配列として読み込む。"""
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise ValueError(f"16-bit PNG を読み込めません: {path} ({exc})") from exc
    require(len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n", "$.png16", "PNG シグネチャが不正です")
    pos = 8
    w = h = color_type = None
    saw_ihdr = False
    saw_iend = False
    idat_parts = []
    try:
        while pos < len(data):
            require(pos + 12 <= len(data), "$.png16", "PNG チャンクヘッダが途中で切れています")
            length = struct.unpack(">I", data[pos : pos + 4])[0]
            require(pos + 12 + length <= len(data), "$.png16", "PNG チャンク本体が途中で切れています")
            tag = data[pos + 4 : pos + 8]
            payload = data[pos + 8 : pos + 8 + length]
            crc_actual = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
            crc_expected = zlib.crc32(tag + payload) & 0xFFFFFFFF
            require(crc_actual == crc_expected, "$.png16", f"PNG CRC 不一致: {tag!r}")
            pos += 12 + length
            if tag == b"IHDR":
                require(not saw_ihdr and not idat_parts, "$.png16", "IHDR は先頭に1回のみ必要です")
                require(len(payload) == 13, "$.png16", "IHDR 長が不正です")
                w, h, bit_depth, color_type, comp, flt, interlace = struct.unpack(">IIBBBBB", payload)
                require(w > 0 and h > 0, "$.png16", "PNG 寸法が不正です")
                require(bit_depth == 16 and color_type in (0, 2), "$.png16", "16-bit Gray/RGB PNG が必要です")
                require(comp == 0 and flt == 0 and interlace == 0, "$.png16", "未対応の PNG 圧縮/インターレースです")
                saw_ihdr = True
            elif tag == b"IDAT":
                require(saw_ihdr, "$.png16", "IHDR より前に IDAT が現れました")
                idat_parts.append(payload)
            elif tag == b"IEND":
                require(length == 0, "$.png16", "IEND 長が不正です")
                saw_iend = True
                break
    except struct.error as exc:
        raise ValueError(f"16-bit PNG の構造解析に失敗しました: {exc}") from exc

    require(saw_ihdr and saw_iend, "$.png16", "IHDR または IEND チャンクが欠落しています")
    ch = 1 if color_type == 0 else 3
    stride = 1 + w * ch * 2
    expected_bytes = h * stride
    require(expected_bytes <= MAX_PNG_RAW_BYTES, "$.png16", "PNG 展開サイズが上限を超えています")
    try:
        decomp = zlib.decompressobj()
        raw = decomp.decompress(b"".join(idat_parts), MAX_PNG_RAW_BYTES + 1)
        require(len(raw) <= MAX_PNG_RAW_BYTES and not decomp.unconsumed_tail, "$.png16", "PNG 展開サイズが上限を超えています")
        raw += decomp.flush()
    except zlib.error as exc:
        raise ValueError(f"16-bit PNG の IDAT 展開に失敗しました: {exc}") from exc
    require(len(raw) == expected_bytes, "$.png16", "IDAT サイズが解像度と一致しません")
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(h, stride)
    require(bool(np.all(buf[:, 0] == 0)), "$.png16", "未対応の PNG 行フィルタです")
    arr = np.frombuffer(np.ascontiguousarray(buf[:, 1:]).tobytes(), dtype=">u2").astype(np.uint16)
    return arr.reshape(h, w) if ch == 1 else arr.reshape(h, w, 3)


def encode_depth_u16(depth: np.ndarray, depth_max: float):
    """線形深度 [m] を 16-bit 符号なし整数へ量子化する（背景/非ヒット depth<=0 は 65535、ヒットは 0..65534）。"""
    require(depth_max > 0.0 and math.isfinite(depth_max), "$.depthMax", "depthMax は正の有限値が必要です")
    d = np.asarray(depth, dtype=np.float64)
    require(d.ndim == 2, "$.depth", "depth は 2 次元配列 (H, W) が必要です")
    hit = np.isfinite(d) & (d > 0.0)
    clipped = int(np.sum(hit & (d > depth_max)))
    norm = np.clip(np.where(hit, d / depth_max, 0.0), 0.0, 1.0)
    codes = np.rint(norm * DEPTH_MAX_HIT_CODE).astype(np.uint16)
    out = np.where(hit, codes, DEPTH_BG_CODE).astype(np.uint16)
    return out, clipped


def decode_depth_u16(u16: np.ndarray, scale: float, offset: float = 0.0) -> np.ndarray:
    """16-bit 深度コードを [m] へ復号する（背景コード 65535 は 0.0 に戻す）。"""
    arr = np.asarray(u16, dtype=np.uint16)
    is_bg = arr >= DEPTH_BG_CODE
    vals = (arr.astype(np.float64) / float(DEPTH_MAX_HIT_CODE)) * float(scale) + float(offset)
    return np.where(is_bg, 0.0, vals)


def encode_motion_u16(mv: np.ndarray, flow_range: float):
    """3ch Motion Vector (dx, dy, valid) を対称 16-bit RGB (中心 32767 = 厳密 0.0 px, B=valid*65535) へ量子化する。"""
    require(flow_range > 0.0 and math.isfinite(flow_range), "$.flowRange", "flowRange は正の有限値が必要です")
    arr = np.asarray(mv, dtype=np.float64)
    require(arr.ndim == 3 and arr.shape[2] == 3, "$.motionVector", "motionVector は (H, W, 3) が必要です")
    valid = np.isfinite(arr[..., 0]) & np.isfinite(arr[..., 1]) & (arr[..., 2] >= 0.5)
    clipped = int(np.sum(valid & ((np.abs(arr[..., 0]) > flow_range) | (np.abs(arr[..., 1]) > flow_range))))
    dx_norm = np.clip(np.where(valid, arr[..., 0] / flow_range, 0.0), -1.0, 1.0)
    dy_norm = np.clip(np.where(valid, arr[..., 1] / flow_range, 0.0), -1.0, 1.0)
    out = np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint16)
    out[..., 0] = np.where(valid, np.rint((dx_norm + 1.0) * MOTION_ZERO_CODE), MOTION_ZERO_CODE).astype(np.uint16)
    out[..., 1] = np.where(valid, np.rint((dy_norm + 1.0) * MOTION_ZERO_CODE), MOTION_ZERO_CODE).astype(np.uint16)
    out[..., 2] = np.where(valid, 65535, 0).astype(np.uint16)
    return out, clipped


def decode_motion_u16(u16: np.ndarray, flow_range: float) -> np.ndarray:
    """対称 16-bit RGB Motion PNG を (dx, dy, valid) float32 へ復号する（u16=32767 は厳密に 0.0）。"""
    arr = np.asarray(u16, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float32)
    valid = arr[..., 2] >= 32768.0
    dx = ((arr[..., 0] - float(MOTION_ZERO_CODE)) / float(MOTION_ZERO_CODE)) * float(flow_range)
    dy = ((arr[..., 1] - float(MOTION_ZERO_CODE)) / float(MOTION_ZERO_CODE)) * float(flow_range)
    out[..., 0] = np.where(valid, dx, 0.0)
    out[..., 1] = np.where(valid, dy, 0.0)
    out[..., 2] = np.where(valid, 1.0, 0.0)
    return out


def validate_bridge_manifest(doc):
    """aov_warp_manifest / aov_bridge_manifest を kind ごとに厳格検証する。"""
    require(isinstance(doc, dict), "$", "マニフェストは JSON オブジェクトが必要です")
    kind = doc.get("kind")
    require(
        kind in ("aov_warp_manifest", "aov_bridge_manifest"),
        "$.kind",
        f"未対応のマニフェスト種別です: {kind}",
    )
    first_err = next(_validator_for(kind).iter_errors(doc), None)
    if first_err is not None:
        path = ".".join(map(str, first_err.path)) or "$"
        raise ValueError(f"AOV Bridge マニフェスト スキーマ違反 ({path}): {first_err.message}")
    fr = doc["frameRange"]
    require(fr[0] < fr[1], "$.frameRange", "frameRange[0] < frameRange[1] が必要です")
    require(len(doc["frames"]) == fr[1] - fr[0], "$.frames", "frames 長が frameRange と一致しません")
    expected_passes = set(doc["passes"]) if kind == "aov_bridge_manifest" else None
    for idx, rec in enumerate(doc["frames"]):
        require(
            int(rec["frame"]) == fr[0] + idx,
            f"$.frames[{idx}].frame",
            f"フレーム番号が連続していません: {rec['frame']} != {fr[0] + idx}",
        )
        if expected_passes is not None:
            require(
                set(rec["files"].keys()) == expected_passes,
                f"$.frames[{idx}].files",
                "フレームのファイル一覧が宣言済み passes と一致しません",
            )
    return doc


def _masked_bilinear_sample(
    values_f64: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    tap_valid_mask: np.ndarray,
    *,
    obj_id_src=None,
    obj_id_target=None,
):
    """有効かつ同一 objectId のタップのみで重み正規化した双線形補間を行う（境界色漏れ・無効画素混入を完全遮断）。"""
    h, w = values_f64.shape[:2]
    cx = np.clip(sx, 0.0, w - 1.0)
    cy = np.clip(sy, 0.0, h - 1.0)
    x0 = np.floor(cx).astype(np.int64)
    y0 = np.floor(cy).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = cx - x0
    fy = cy - y0

    coords = ((y0, x0), (y0, x1), (y1, x0), (y1, x1))
    base_w = (
        (1.0 - fx) * (1.0 - fy),
        fx * (1.0 - fy),
        (1.0 - fx) * fy,
        fx * fy,
    )
    acc = np.zeros_like(values_f64, dtype=np.float64)
    w_sum = np.zeros((h, w), dtype=np.float64)
    for (yi, xi), bw in zip(coords, base_w, strict=True):
        ok = tap_valid_mask[yi, xi]
        if obj_id_src is not None and obj_id_target is not None:
            ok = ok & (obj_id_src[yi, xi] == obj_id_target)
        tw = np.where(ok, bw, 0.0)
        acc += tw[..., None] * values_f64[yi, xi]
        w_sum += tw

    has_valid_tap = w_sum > 1e-6
    safe_w = np.where(has_valid_tap, w_sum, 1.0)[..., None]
    return acc / safe_w, has_valid_tap


def warp_step_backward_gather(
    src_rgb: np.ndarray,
    src_valid: np.ndarray,
    mv_target: np.ndarray,
    *,
    mv_direction: str,
    step_sign: int,
    obj_id_src=None,
    obj_id_target=None,
    mv_pair_src=None,
    fb_threshold_px: float = 1.5,
    fallback_rgb=None,
):
    """厳密 2D Motion Vector による 1 ステップの backward-gather ワープと遮蔽マスク計算を行う。

    Plan E 規約:
    - backward MV: screen(t) - screen(t-1) -> t-1 から t へ集めるには (x - dx, y - dy) を参照 (step_sign=+1)
    - forward MV:  screen(t+1) - screen(t) -> t+1 から t へ集めるには (x + dx, y + dy) を参照 (step_sign=-1)
    - valid / objectId は最近傍判定＋4タップ全有効マスクにより、無効画素や別オブジェクトの色・フロー混入を防止する。
    """
    src_rgb_arr = np.asarray(src_rgb)
    src_valid_arr = np.asarray(src_valid, dtype=bool)
    mv_arr = np.asarray(mv_target, dtype=np.float64)
    require(
        src_rgb_arr.ndim == 3 and src_rgb_arr.shape[2] == 3,
        "$.srcRgb",
        "src_rgb は (H, W, 3) が必要です",
    )
    h, w, _ = src_rgb_arr.shape
    require(src_valid_arr.shape == (h, w), "$.srcValid", "src_valid の形状が一致しません")
    require(mv_arr.shape == (h, w, 3), "$.motionVector", "motionVector の形状が一致しません")
    require(bool(np.isfinite(mv_arr).all()), "$.motionVector", "motionVector に非有限値が含まれています")
    require(
        (mv_direction == "backward" and step_sign == 1)
        or (mv_direction == "forward" and step_sign == -1),
        "$.motionDirection",
        f"backward-gather 方向不整合: mv_direction={mv_direction}, step_sign={step_sign}",
    )
    if obj_id_src is not None and obj_id_target is not None:
        require(
            np.asarray(obj_id_src).shape == (h, w) and np.asarray(obj_id_target).shape == (h, w),
            "$.objectId",
            "objectId の形状が一致しません",
        )
    if mv_pair_src is not None:
        mv_pair_arr = np.asarray(mv_pair_src, dtype=np.float64)
        require(mv_pair_arr.shape == (h, w, 3), "$.pairMotionVector", "pair motionVector の形状が一致しません")
        require(bool(np.isfinite(mv_pair_arr).all()), "$.pairMotionVector", "pair motionVector に非有限値が含まれています")
    else:
        mv_pair_arr = None

    dx = mv_arr[..., 0]
    dy = mv_arr[..., 1]
    mv_valid = mv_arr[..., 2] >= 0.5

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    if step_sign == 1:
        sx = xx - dx
        sy = yy - dy
    else:
        sx = xx + dx
        sy = yy + dy

    eps = 1e-5
    in_bounds = (sx >= -eps) & (sx <= w - 1.0 + eps) & (sy >= -eps) & (sy <= h - 1.0 + eps)
    nx = np.clip(np.floor(sx + 0.5), 0, w - 1).astype(np.int64)
    ny = np.clip(np.floor(sy + 0.5), 0, h - 1).astype(np.int64)

    # 1) 転送元の valid マスク（最近傍）
    valid_out = mv_valid & in_bounds & src_valid_arr[ny, nx]

    # 2) objectId 一致検査（最近傍：背景露出・別オブジェクト跨ぎのゴースト遮断）
    if obj_id_src is not None and obj_id_target is not None:
        valid_out = valid_out & (obj_id_src[ny, nx] == obj_id_target)

    # 3) 双方向フロー整合検査（有効タップ限定双線形補間：シルエット外の 0 ベクトル混入を遮断）
    if mv_pair_arr is not None:
        pair_tap_valid = mv_pair_arr[..., 2] >= 0.5
        pair_vec, pair_has_tap = _masked_bilinear_sample(
            mv_pair_arr[..., :2],
            sx,
            sy,
            pair_tap_valid,
            obj_id_src=obj_id_src,
            obj_id_target=obj_id_target,
        )
        err = np.hypot(pair_vec[..., 0] - dx, pair_vec[..., 1] - dy)
        valid_out = valid_out & pair_tap_valid[ny, nx] & pair_has_tap & (err <= fb_threshold_px)

    # 4) 有効＋同一 objectId タップ限定の RGB 双線形補間（無効画素・未スタイライズ画素の混入を遮断）
    warped_f, rgb_has_tap = _masked_bilinear_sample(
        src_rgb_arr.astype(np.float64),
        sx,
        sy,
        src_valid_arr,
        obj_id_src=obj_id_src,
        obj_id_target=obj_id_target,
    )
    valid_out = valid_out & rgb_has_tap

    warped_u8 = np.clip(np.rint(warped_f), 0.0, 255.0).astype(np.uint8)
    if fallback_rgb is not None:
        fb_u8 = np.asarray(fallback_rgb, dtype=np.uint8)
        out_rgb = np.where(valid_out[..., None], warped_u8, fb_u8)
    else:
        out_rgb = np.where(valid_out[..., None], warped_u8, 0).astype(np.uint8)
    occ_u8 = np.where(valid_out, 0, 255).astype(np.uint8)
    return out_rgb, valid_out, occ_u8


def _parse_keyframe_specs(specs, start_f: int, end_f: int):
    require(bool(specs), "$.keyframes", "1つ以上の --keyframe FRAME:IMAGE を指定してください")
    parsed = {}
    for item in specs:
        text = str(item)
        require(":" in text, "$.keyframes", f"--keyframe は FRAME:IMAGE 形式で指定してください: {text}")
        f_str, p_str = text.split(":", 1)
        require(re.fullmatch(r"\d+", f_str.strip()) is not None, "$.keyframes", f"フレーム番号が不正です: {f_str}")
        f_num = int(f_str.strip())
        require(
            start_f <= f_num < end_f,
            "$.keyframes",
            f"キーフレーム {f_num} がマニフェスト範囲 [{start_f}, {end_f}) の外です",
        )
        require(f_num not in parsed, "$.keyframes", f"キーフレーム {f_num} が重複しています")
        img_path = Path(p_str).resolve()
        require(img_path.is_file(), "$.keyframes", f"キーフレーム画像が見つかりません: {img_path}")
        parsed[f_num] = img_path
    return parsed


def _load_validated_manifest_once(manifest_path: Path):
    """マニフェストを1回だけ読み込み、重複キー禁止JSON解析・ハッシュ計算・スキーマ検証を原子的に行う（TOCTOU排除）。"""
    mp = Path(manifest_path).resolve()
    require(mp.is_file(), "$.manifest", f"aov_manifest.json が見つかりません: {mp}")
    try:
        with mp.open("rb") as fp:
            raw = fp.read(MAX_JSON_BYTES + 1)
    except OSError as exc:
        raise ValueError(f"マニフェストを読み込めません: {mp} ({exc})") from exc
    require(len(raw) <= MAX_JSON_BYTES, "$.manifest", "マニフェストサイズが上限を超えています")
    sha = _sha256_bytes(raw)
    doc = validate_manifest_doc(_loads_strict_json(raw))
    return mp, doc, sha


def _read_verified_asset_bytes(base_dir: Path, entry: dict, label: str) -> bytes:
    """マニフェスト記載ファイルを1回だけ読み込み、使用直前のバイト列そのものに対して SHA-256 とパス境界を照合する。"""
    rel = entry["file"]
    expected_sha = entry["sha256"]
    base_resolved = base_dir.resolve()
    target = (base_resolved / rel).resolve()
    require(
        target.parent == base_resolved and target.is_file(),
        label,
        f"マニフェスト記載ファイルが基準ディレクトリ外または存在しません: {rel}",
    )
    try:
        data = target.read_bytes()
    except OSError as exc:
        raise ValueError(f"{label}: ファイルを読み込めません: {rel} ({exc})") from exc
    actual_sha = _sha256_bytes(data)
    require(
        actual_sha == expected_sha,
        label,
        f"SHA-256 がマニフェストと一致しません: {rel}",
    )
    return data


def _load_verified_npy(base_dir: Path, rec, channel: str, width: int, height: int):
    entry = rec["files"].get(channel, {}).get("npy")
    if entry is None:
        return None
    data = _read_verified_asset_bytes(base_dir, entry, f"$.frames[{rec['frame']}].{channel}")
    arr = np.load(io.BytesIO(data), allow_pickle=False)
    expected_shape = tuple(entry["shape"])
    require(
        arr.shape == expected_shape and arr.shape[:2] == (height, width),
        f"$.frames[{rec['frame']}].{channel}",
        f".npy 形状がマニフェストと一致しません: {arr.shape} != {expected_shape}",
    )
    if np.issubdtype(arr.dtype, np.floating):
        require(bool(np.isfinite(arr).all()), f"$.frames[{rec['frame']}].{channel}", ".npy に非有限値が含まれています")
    if channel == "motionVector":
        v_ch = arr[..., 2]
        require(
            bool(np.all((v_ch == 0.0) | (v_ch == 1.0))),
            f"$.frames[{rec['frame']}].motionVector",
            "motionVector valid チャンネルは 0.0 または 1.0 が必要です",
        )
        if not rec["motionValid"]:
            require(
                bool(np.all(v_ch == 0.0)),
                f"$.frames[{rec['frame']}].motionVector",
                "無効フレームに有効な motionVector が含まれています",
            )
    return arr


def _load_verified_rgb_png(base_dir: Path, rec, width: int, height: int):
    entry = rec["files"].get("rgb", {}).get("png")
    if entry is None:
        return None
    data = _read_verified_asset_bytes(base_dir, entry, f"$.frames[{rec['frame']}].rgb")
    with Image.open(io.BytesIO(data)) as im:
        require(im.format == "PNG" and im.size == (width, height), "$.rgb", "RGB PNG の形式または寸法が不正です")
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def warp_aov_sequence(
    manifest_path,
    keyframe_specs,
    out_dir,
    *,
    pair_manifest_path=None,
    fb_threshold_px: float = 1.5,
    fallback_rgb: bool = False,
):
    """Plan E の AOV 連番を使って外部キーフレーム RGB を厳密 2D Motion Vector ワープする。

    画像バッファはスプールにより O(1) フレーム分のメモリに抑え、メタデータのみフレーム数に比例する。
    """
    require(
        isinstance(fb_threshold_px, (int, float))
        and not isinstance(fb_threshold_px, bool)
        and math.isfinite(float(fb_threshold_px))
        and float(fb_threshold_px) > 0.0,
        "$.fbThresholdPx",
        "fb-threshold は正の有限値が必要です",
    )
    fb_threshold_px = float(fb_threshold_px)
    mp, doc, src_sha = _load_validated_manifest_once(Path(manifest_path))
    require(
        "motionVector" in doc["channels"] and "npy" in doc["formats"],
        "$.manifest",
        "aov warp には motionVector の .npy 出力を含む aov_manifest.json が必要です",
    )
    if fallback_rgb:
        require(
            "rgb" in doc["channels"] and "png" in doc["formats"],
            "$.fallbackRgb",
            "--fallback-rgb を使用するにはマニフェストに rgb の PNG 出力が必要です",
        )
    base_dir = mp.parent
    w, h = int(doc["width"]), int(doc["height"])
    start_f, end_f = int(doc["frameRange"][0]), int(doc["frameRange"][1])
    pad = max(4, len(str(max(0, end_f - 1))))
    primary_dir = doc["encoding"]["motionDirection"]
    frames_by_num = {int(rec["frame"]): rec for rec in doc["frames"]}
    primary_has_obj = "objectId" in doc["channels"] and "npy" in doc["formats"]

    pair_doc = None
    pair_sha = None
    pair_dir = None
    pair_frames = {}
    pair_has_obj = False
    if pair_manifest_path is not None:
        pmp, pair_doc, pair_sha = _load_validated_manifest_once(Path(pair_manifest_path))
        require(
            "motionVector" in pair_doc["channels"] and "npy" in pair_doc["formats"],
            "$.pairManifest",
            "pair-manifest には motionVector の .npy 出力が必要です",
        )
        require(
            int(pair_doc["width"]) == w
            and int(pair_doc["height"]) == h
            and pair_doc["frameRange"] == doc["frameRange"],
            "$.pairManifest",
            "pair-manifest の解像度またはフレーム範囲が主マニフェストと一致しません",
        )
        require(
            pair_doc["encoding"]["motionDirection"] != primary_dir,
            "$.pairManifest",
            f"pair-manifest は主マニフェスト ({primary_dir}) と逆方向の motionDirection が必要です",
        )
        # 同一シーン・子シーン/参照素材指紋・レンダラ・オブジェクト/材質・全フレーム MVP/共有チャンネルを厳格照合
        require(
            pair_doc["sourceSha256"] == doc["sourceSha256"]
            and pair_doc.get("inputFingerprint") == doc.get("inputFingerprint")
            and pair_doc["renderer"] == doc["renderer"]
            and pair_doc["objects"] == doc["objects"]
            and pair_doc["materials"] == doc["materials"],
            "$.pairManifest",
            "pair-manifest が主マニフェストと同一入力シーン/素材/レンダラの出力ではありません",
        )
        pair_dir = pmp.parent
        pair_frames = {int(rec["frame"]): rec for rec in pair_doc["frames"]}
        pair_has_obj = "objectId" in pair_doc["channels"] and "npy" in pair_doc["formats"]
        shared_static_ch = (set(doc["channels"]) & set(pair_doc["channels"])) - {"motionVector"}
        for f_num in range(start_f, end_f):
            r1, r2 = frames_by_num[f_num], pair_frames[f_num]
            require(
                r1["shotIndex"] == r2["shotIndex"]
                and r1["mvp"] == r2["mvp"]
                and r1["stats"]["hitFraction"] == r2["stats"]["hitFraction"]
                and r1["stats"]["depthMin"] == r2["stats"]["depthMin"]
                and r1["stats"]["depthMax"] == r2["stats"]["depthMax"],
                f"$.pairManifest.frames[{f_num}]",
                "pair-manifest のショット・カメラ MVP または深度統計が主マニフェストと一致しません",
            )
            for ch in shared_static_ch:
                # depth PNG は --depth-max などの可視化設定のみで変化するため生データ(.npy)のみ照合する
                fmt_keys = ("npy",) if ch == "depth" else ("npy", "png")
                for fmt_k in fmt_keys:
                    e1 = r1["files"].get(ch, {}).get(fmt_k)
                    e2 = r2["files"].get(ch, {}).get(fmt_k)
                    if e1 is not None and e2 is not None:
                        require(
                            e1["sha256"] == e2["sha256"],
                            f"$.pairManifest.frames[{f_num}].{ch}",
                            f"pair-manifest と主マニフェストで共有チャンネル {ch}({fmt_k}) の内容が一致しません",
                        )

    obj_id_enabled = primary_has_obj or pair_has_obj

    def _load_obj_id(frame_num: int):
        if primary_has_obj:
            return _load_verified_npy(base_dir, frames_by_num[frame_num], "objectId", w, h)
        if pair_has_obj:
            return _load_verified_npy(pair_dir, pair_frames[frame_num], "objectId", w, h)
        return None

    kf_paths = _parse_keyframe_specs(keyframe_specs, start_f, end_f)
    kf_frame_set = set(kf_paths.keys())

    bwd_src = (base_dir, frames_by_num) if primary_dir == "backward" else (
        (pair_dir, pair_frames) if pair_doc is not None else None
    )
    fwd_src = (base_dir, frames_by_num) if primary_dir == "forward" else (
        (pair_dir, pair_frames) if pair_doc is not None else None
    )

    first_kf = min(kf_frame_set)
    last_kf = max(kf_frame_set)
    if first_kf > start_f and fwd_src is None:
        raise ValueError(
            f"先頭キーフレーム({first_kf})より前のフレーム [{start_f}, {first_kf}) をワープするには "
            "forward 方向の AOV マニフェスト（または --pair-manifest）が必要です"
        )
    if last_kf < end_f - 1 and bwd_src is None:
        raise ValueError(
            f"末尾キーフレーム({last_kf})より後のフレーム ({last_kf}, {end_f - 1}] をワープするには "
            "backward 方向の AOV マニフェスト（または --pair-manifest）が必要です"
        )

    out_path = Path(out_dir).resolve()
    require(not out_path.exists(), "$.outDir", f"出力先は新しいディレクトリを指定してください: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stage_dir = Path(tempfile.mkdtemp(prefix=".aov-warp-", dir=out_path.parent))
    try:
        rgb_dir = stage_dir / "warped_rgb"
        occ_dir = stage_dir / "occlusion_mask"
        spool_kf_dir = stage_dir / ".spool_kf"
        spool_dir = stage_dir / ".spool_bwd"
        rgb_dir.mkdir()
        occ_dir.mkdir()
        spool_kf_dir.mkdir()

        # 検証済みキーフレームを 1 件ずつステージへスプールし、全件を RAM に保持しない
        kf_meta = []
        for f_num in sorted(kf_paths):
            p = kf_paths[f_num]
            try:
                raw_img = p.read_bytes()
                with Image.open(io.BytesIO(raw_img)) as im:
                    require(
                        im.size == (w, h),
                        "$.keyframes",
                        f"キーフレーム {f_num} の解像度 {im.size} が AOV ({w}x{h}) と一致しません",
                    )
                    require(
                        im.mode in ("RGB", "RGBA", "L", "P"),
                        "$.keyframes",
                        f"キーフレーム {f_num} は 8-bit RGB/RGBA/L 画像が必要です (現在: {im.mode})",
                    )
                    arr_kf = np.asarray(im.convert("RGB"), dtype=np.uint8)
            except (OSError, UnidentifiedImageError) as exc:
                raise ValueError(f"キーフレーム画像を読み込めません: {p} ({exc})") from exc
            np.save(spool_kf_dir / f"kf_{f_num}.npy", arr_kf)
            kf_meta.append(
                {
                    "frame": f_num,
                    "sourceName": p.name,
                    "sourceSha256": _sha256_bytes(raw_img),
                }
            )

        def _load_kf(f_num: int):
            return np.load(spool_kf_dir / f"kf_{f_num}.npy", allow_pickle=False)

        # 逆方向伝播 (forward MV で t+1 -> t) がある場合は画像バッファ O(1) でディスクへスプール
        bwd_dists = {}
        if fwd_src is not None:
            spool_dir.mkdir()
            f_dir, f_frames = fwd_src
            cur_rgb = None
            cur_valid = None
            cur_dist = None
            for f in range(end_f - 1, start_f - 1, -1):
                if f in kf_frame_set:
                    cur_rgb = _load_kf(f)
                    cur_valid = np.ones((h, w), dtype=bool)
                    cur_dist = 0
                elif cur_rgb is not None:
                    rec_t = f_frames[f]
                    mv_t = _load_verified_npy(f_dir, rec_t, "motionVector", w, h)
                    obj_next = _load_obj_id(f + 1)
                    obj_t = _load_obj_id(f)
                    mv_pair = (
                        _load_verified_npy(bwd_src[0], bwd_src[1][f + 1], "motionVector", w, h)
                        if bwd_src
                        else None
                    )
                    fb_img = _load_verified_rgb_png(base_dir, frames_by_num[f], w, h) if fallback_rgb else None
                    cur_rgb, cur_valid, _ = warp_step_backward_gather(
                        cur_rgb,
                        cur_valid,
                        mv_t,
                        mv_direction="forward",
                        step_sign=-1,
                        obj_id_src=obj_next,
                        obj_id_target=obj_t,
                        mv_pair_src=mv_pair,
                        fb_threshold_px=fb_threshold_px,
                        fallback_rgb=fb_img,
                    )
                    cur_dist += 1
                    np.save(spool_dir / f"rgb_{f}.npy", cur_rgb)
                    np.save(spool_dir / f"val_{f}.npy", cur_valid)
                    bwd_dists[f] = cur_dist

        # 順方向伝播を 1 フレームずつストリーミング処理しつつ逆方向スプールと統合
        cur_fwd_rgb = None
        cur_fwd_valid = None
        cur_fwd_dist = None
        frame_records = []
        for f in range(start_f, end_f):
            if f in kf_frame_set:
                out_rgb = _load_kf(f)
                valid = np.ones((h, w), dtype=bool)
                if bwd_src is not None:
                    cur_fwd_rgb = out_rgb
                    cur_fwd_valid = valid
                    cur_fwd_dist = 0
            else:
                has_fwd = False
                if bwd_src is not None and cur_fwd_rgb is not None:
                    b_dir, b_frames = bwd_src
                    rec_t = b_frames[f]
                    mv_t = _load_verified_npy(b_dir, rec_t, "motionVector", w, h)
                    obj_prev = _load_obj_id(f - 1)
                    obj_t = _load_obj_id(f)
                    mv_pair = (
                        _load_verified_npy(fwd_src[0], fwd_src[1][f - 1], "motionVector", w, h)
                        if fwd_src
                        else None
                    )
                    fb_img = _load_verified_rgb_png(base_dir, frames_by_num[f], w, h) if fallback_rgb else None
                    cur_fwd_rgb, cur_fwd_valid, _ = warp_step_backward_gather(
                        cur_fwd_rgb,
                        cur_fwd_valid,
                        mv_t,
                        mv_direction="backward",
                        step_sign=1,
                        obj_id_src=obj_prev,
                        obj_id_target=obj_t,
                        mv_pair_src=mv_pair,
                        fb_threshold_px=fb_threshold_px,
                        fallback_rgb=fb_img,
                    )
                    cur_fwd_dist += 1
                    has_fwd = True

                has_bwd = f in bwd_dists
                if has_fwd and has_bwd:
                    rgb_b = np.load(spool_dir / f"rgb_{f}.npy", allow_pickle=False)
                    val_b = np.load(spool_dir / f"val_{f}.npy", allow_pickle=False)
                    dist_b = bwd_dists[f]
                    both = cur_fwd_valid & val_b
                    only_a = cur_fwd_valid & (~val_b)
                    only_b = (~cur_fwd_valid) & val_b
                    valid = cur_fwd_valid | val_b
                    w_a = dist_b / float(cur_fwd_dist + dist_b)
                    blend = np.clip(
                        np.rint(w_a * cur_fwd_rgb.astype(np.float64) + (1.0 - w_a) * rgb_b.astype(np.float64)),
                        0.0,
                        255.0,
                    ).astype(np.uint8)
                    fb_u8 = _load_verified_rgb_png(base_dir, frames_by_num[f], w, h) if fallback_rgb else None
                    base_invalid = fb_u8 if fb_u8 is not None else np.zeros((h, w, 3), dtype=np.uint8)
                    out_rgb = np.where(
                        both[..., None],
                        blend,
                        np.where(only_a[..., None], cur_fwd_rgb, np.where(only_b[..., None], rgb_b, base_invalid)),
                    )
                elif has_fwd:
                    out_rgb, valid = cur_fwd_rgb, cur_fwd_valid
                elif has_bwd:
                    out_rgb = np.load(spool_dir / f"rgb_{f}.npy", allow_pickle=False)
                    valid = np.load(spool_dir / f"val_{f}.npy", allow_pickle=False)
                else:
                    raise ValueError(f"フレーム {f} に到達可能なキーフレーム伝播経路がありません")

            occ_u8 = np.where(valid, 0, 255).astype(np.uint8)
            rgb_rel = f"warped_rgb/warped_{f:0{pad}d}.png"
            occ_rel = f"occlusion_mask/occlusion_{f:0{pad}d}.png"
            rgb_buf = io.BytesIO()
            Image.fromarray(out_rgb, mode="RGB").save(rgb_buf, format="PNG")
            rgb_bytes = rgb_buf.getvalue()
            (stage_dir / rgb_rel).write_bytes(rgb_bytes)
            occ_buf = io.BytesIO()
            Image.fromarray(occ_u8, mode="L").save(occ_buf, format="PNG")
            occ_bytes = occ_buf.getvalue()
            (stage_dir / occ_rel).write_bytes(occ_bytes)

            val_frac = round(float(np.mean(valid)), 6)
            frame_records.append(
                {
                    "frame": f,
                    "isKeyframe": f in kf_frame_set,
                    "warpedRgb": rgb_rel,
                    "warpedRgbSha256": _sha256_bytes(rgb_bytes),
                    "occlusionMask": occ_rel,
                    "occlusionMaskSha256": _sha256_bytes(occ_bytes),
                    "validFraction": val_frac,
                    "occludedFraction": round(1.0 - val_frac, 6),
                }
            )

        if spool_dir.exists():
            shutil.rmtree(spool_dir)
        if spool_kf_dir.exists():
            shutil.rmtree(spool_kf_dir)

        warp_manifest = {
            "schemaVersion": 1,
            "kind": "aov_warp_manifest",
            "sourceManifestSha256": src_sha,
            "pairManifestSha256": pair_sha,
            "width": w,
            "height": h,
            "fps": float(doc["fps"]),
            "frameRange": [start_f, end_f],
            "motionDirection": primary_dir,
            "fbCheckEnabled": pair_doc is not None,
            "fbThresholdPx": fb_threshold_px,
            "objectIdCheckEnabled": obj_id_enabled,
            "fallbackRgb": bool(fallback_rgb),
            "backgroundPolicy": "non_hit_marked_occluded_except_keyframes",
            "keyframes": kf_meta,
            "frames": frame_records,
        }
        validate_bridge_manifest(warp_manifest)
        _write_json_bytes(stage_dir / "warp_manifest.json", warp_manifest)
        _publish_new_dir_atomic(stage_dir, out_path)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    return {
        "ok": True,
        "outDir": str(out_path),
        "manifest": str(out_path / "warp_manifest.json"),
        "frames": len(frame_records),
        "meanValidFraction": round(
            float(np.mean([r["validFraction"] for r in frame_records])), 6
        ),
    }


def _lua_escape(text: str) -> str:
    require("\x00" not in text, "$.fusionComp", "Fusion .comp 文字列に NUL 文字は含められません")
    return (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )


def generate_fusion_comp(
    *,
    width: int,
    height: int,
    fps: float,
    start_frame: int,
    end_frame_inclusive: int,
    passes: list[str],
    first_files: dict[str, str],
    flow_range_px: float = 32.0,
    motion_direction: str = "forward",
) -> str:
    """DaVinci Resolve / Blackmagic Fusion の .comp ノードグラフを相対 Comp: パスのみで生成する。

    motion16 は 32767 中心オフセット・Y-down・B=valid 符号化のため、Loader_Motion 直後に
    Custom ノード (DecodeMotion16) を挿入して [-1,+1] 復号・Y-up 反転・valid マスク後に
    VectorMotionBlur1 へ接続する。
    """
    length = end_frame_inclusive - start_frame + 1

    def _loader(name: str, rel_first: str, x_pos: int, y_pos: int) -> str:
        require(
            not rel_first.startswith("/")
            and "\\" not in rel_first
            and ".." not in Path(rel_first).parts,
            "$.fusionComp",
            f"相対パスのみ許可されます: {rel_first}",
        )
        comp_path = _lua_escape(f"Comp:{rel_first}")
        return (
            f"\t\t{name} = Loader {{\n"
            f"\t\t\tClips = {{\n"
            f"\t\t\t\tClip {{\n"
            f'\t\t\t\t\tID = "Clip1",\n'
            f'\t\t\t\t\tFilename = "{comp_path}",\n'
            f'\t\t\t\t\tFormatID = "PNGFormat",\n'
            f"\t\t\t\t\tStartFrame = {start_frame},\n"
            f"\t\t\t\t\tLength = {length},\n"
            f"\t\t\t\t\tLengthSetManually = true,\n"
            f"\t\t\t\t\tTrimIn = 0,\n"
            f"\t\t\t\t\tTrimOut = {length - 1},\n"
            f"\t\t\t\t\tGlobalStart = {start_frame},\n"
            f"\t\t\t\t\tGlobalEnd = {end_frame_inclusive},\n"
            f"\t\t\t\t}},\n"
            f"\t\t\t}},\n"
            f"\t\t\tViewInfo = OperatorInfo {{ Pos = {{ {x_pos}, {y_pos} }} }},\n"
            f"\t\t}},"
        )

    tools = []
    loader_map = {
        "beauty": ("Loader_Beauty", 0, 0),
        "motion16": ("Loader_Motion", 0, 80),
        "depth16": ("Loader_Depth", 0, 160),
        "normal": ("Loader_Normal", 0, 240),
        "albedo": ("Loader_Albedo", 0, 320),
        "objectId": ("Loader_ObjectID", 0, 400),
        "materialId": ("Loader_MaterialID", 0, 480),
    }
    for key, (tool_name, x_p, y_p) in loader_map.items():
        if key in passes and key in first_files:
            tools.append(_loader(tool_name, first_files[key], x_p, y_p))

    has_beauty = "beauty" in passes and "beauty" in first_files
    upstream = (
        "Loader_Beauty"
        if has_beauty
        else next(loader_map[k][0] for k in passes if k in first_files)
    )
    x_cursor = 220

    if "motion16" in passes and "motion16" in first_files:
        # 16-bit 対称符号化 (u16=32767 -> 0.0 px, B=valid) を Fusion の浮動小数点ベクトルへ復号
        # forward (screen(t+1)-screen(t)) / backward (screen(t)-screen(t-1)) ともに画面移動の正方向なので
        # 方向名による符号反転は行わず、Y-down -> Fusion Y-up の軸変換のみを共通適用する。
        r_expr = "((r1 - (32767/65535)) * (65535/32767)) * b1"
        g_expr = "-((g1 - (32767/65535)) * (65535/32767)) * b1"
        tools.append(
            "\t\tDecodeMotion16 = Custom {\n"
            "\t\t\tInputs = {\n"
            '\t\t\t\tImage1 = Input { SourceOp = "Loader_Motion", Source = "Output", },\n'
            f'\t\t\t\tRedExpression = Input {{ Value = "{_lua_escape(r_expr)}", }},\n'
            f'\t\t\t\tGreenExpression = Input {{ Value = "{_lua_escape(g_expr)}", }},\n'
            '\t\t\t\tBlueExpression = Input { Value = "0", },\n'
            '\t\t\t\tAlphaExpression = Input { Value = "b1", },\n'
            "\t\t\t},\n"
            f"\t\t\tViewInfo = OperatorInfo {{ Pos = {{ {x_cursor}, 80 }} }},\n"
            "\t\t},"
        )
        if has_beauty:
            x_cursor += 220
            tools.append(
                "\t\tVectorMotionBlur1 = VectorMotionBlur {\n"
                "\t\t\tInputs = {\n"
                f'\t\t\t\tInput = Input {{ SourceOp = "{upstream}", Source = "Output", }},\n'
                '\t\t\t\tVectors = Input { SourceOp = "DecodeMotion16", Source = "Output", },\n'
                "\t\t\t\tXChannel = Input { Value = 0, },\n"
                "\t\t\t\tYChannel = Input { Value = 1, },\n"
                f"\t\t\t\tScale = Input {{ Value = {round(float(flow_range_px), 4)}, }},\n"
                "\t\t\t},\n"
                f"\t\t\tViewInfo = OperatorInfo {{ Pos = {{ {x_cursor}, 0 }} }},\n"
                "\t\t},"
            )
            upstream = "VectorMotionBlur1"
        x_cursor += 220

    if has_beauty and "depth16" in passes and "depth16" in first_files:
        tools.append(
            "\t\tDepthBlur1 = DepthBlur {\n"
            "\t\t\tInputs = {\n"
            f'\t\t\t\tInput = Input {{ SourceOp = "{upstream}", Source = "Output", }},\n'
            '\t\t\t\tBlurImage = Input { SourceOp = "Loader_Depth", Source = "Output", },\n'
            "\t\t\t\tBlurSize = Input { Value = 0.0, },\n"
            "\t\t\t},\n"
            f"\t\t\tViewInfo = OperatorInfo {{ Pos = {{ {x_cursor}, 0 }} }},\n"
            "\t\t},"
        )
        upstream = "DepthBlur1"
        x_cursor += 220

    if has_beauty and "objectId" in passes and "objectId" in first_files:
        tools.append(
            "\t\tMatteControl1 = MatteControl {\n"
            "\t\t\tInputs = {\n"
            f'\t\t\t\tBackground = Input {{ SourceOp = "{upstream}", Source = "Output", }},\n'
            '\t\t\t\tForeground = Input { SourceOp = "Loader_ObjectID", Source = "Output", },\n'
            "\t\t\t\tMatteCombine = Input { Value = 0, },\n"
            "\t\t\t},\n"
            f"\t\t\tViewInfo = OperatorInfo {{ Pos = {{ {x_cursor}, 0 }} }},\n"
            "\t\t},"
        )
        upstream = "MatteControl1"
        x_cursor += 220

    pad = max(4, len(str(max(0, end_frame_inclusive))))
    saver_path = _lua_escape(f"Comp:render/comp_{start_frame:0{pad}d}.png")
    tools.append(
        "\t\tSaver1 = Saver {\n"
        "\t\t\tInputs = {\n"
        f'\t\t\t\tInput = Input {{ SourceOp = "{upstream}", Source = "Output", }},\n'
        f'\t\t\t\tClip = Input {{ Value = Clip {{ Filename = "{saver_path}", FormatID = "PNGFormat", }}, }},\n'
        "\t\t\t},\n"
        f"\t\t\tViewInfo = OperatorInfo {{ Pos = {{ {x_cursor}, 0 }} }},\n"
        "\t\t},"
    )

    tools_block = "\n".join(tools)
    return (
        "Composition {\n"
        f"\tCurrentTime = {start_frame},\n"
        f"\tRenderRange = {{ {start_frame}, {end_frame_inclusive} }},\n"
        f"\tGlobalRange = {{ {start_frame}, {end_frame_inclusive} }},\n"
        "\tPrefs = {\n"
        "\t\tComp = {\n"
        "\t\t\tFrameFormat = {\n"
        f"\t\t\t\tWidth = {width},\n"
        f"\t\t\t\tHeight = {height},\n"
        f"\t\t\t\tRate = {round(float(fps), 4)},\n"
        "\t\t\t},\n"
        "\t\t},\n"
        "\t},\n"
        "\tTools = ordered() {\n"
        f"{tools_block}\n"
        "\t},\n"
        "}\n"
    )


def validate_fusion_comp(comp_text: str):
    """生成された Fusion .comp の波括弧バランス・ツール配線・motion16復号・相対パス制約を検証する。"""
    require(comp_text.startswith("Composition {"), "$.fusionComp", "Composition { ヘッダがありません")
    require("\tTools = ordered() {" in comp_text, "$.fusionComp", "Tools = ordered() セクションがありません")

    depth = 0
    in_str = False
    escaped = False
    for ch in comp_text:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            require(depth >= 0, "$.fusionComp", "閉じ波括弧が過剰です")
    require(not in_str and depth == 0, "$.fusionComp", "Fusion .comp の波括弧または引用符が閉じていません")

    declared = set(re.findall(r"^\t\t([A-Za-z0-9_]+)\s*=\s*[A-Za-z0-9_]+\s*\{", comp_text, flags=re.MULTILINE))
    require(bool(declared), "$.fusionComp", "ツールが1つも定義されていません")
    for src_op in re.findall(r'SourceOp\s*=\s*"((?:\\.|[^"\\])*)"', comp_text):
        require(src_op in declared, "$.fusionComp", f"未定義の SourceOp を参照しています: {src_op}")

    # VectorMotionBlur がある場合は DecodeMotion16 経由で Loader_Motion から正しく接続されていることを検証
    if "VectorMotionBlur1" in declared:
        require("DecodeMotion16" in declared, "$.fusionComp", "VectorMotionBlur1 に DecodeMotion16 復号ノードがありません")
        tool_blocks = {}
        block_starts = list(
            re.finditer(r"^\t\t([A-Za-z0-9_]+)\s*=\s*[A-Za-z0-9_]+\s*\{", comp_text, flags=re.MULTILINE)
        )
        for idx, m in enumerate(block_starts):
            end_pos = block_starts[idx + 1].start() if idx + 1 < len(block_starts) else len(comp_text)
            tool_blocks[m.group(1)] = comp_text[m.start() : end_pos]
        vmb_block = tool_blocks.get("VectorMotionBlur1", "")
        dec_block = tool_blocks.get("DecodeMotion16", "")
        require(
            bool(re.search(r'Vectors\s*=\s*Input\s*\{\s*SourceOp\s*=\s*"DecodeMotion16"\s*,\s*Source\s*=\s*"Output"', vmb_block)),
            "$.fusionComp",
            "VectorMotionBlur1.Vectors は DecodeMotion16.Output に接続されている必要があります",
        )
        require(
            bool(re.search(r'Image1\s*=\s*Input\s*\{\s*SourceOp\s*=\s*"Loader_Motion"\s*,\s*Source\s*=\s*"Output"', dec_block)),
            "$.fusionComp",
            "DecodeMotion16.Image1 は Loader_Motion.Output に接続されている必要があります",
        )

    for fn in re.findall(r'Filename\s*=\s*"((?:\\.|[^"\\])*)"', comp_text):
        require(fn.startswith("Comp:"), "$.fusionComp", f"Filename は Comp: 相対パスが必要です: {fn}")
        rel = fn[len("Comp:") :]
        require(
            not rel.startswith("/")
            and "\\" not in rel
            and not re.match(r"^[A-Za-z]:", rel)
            and ".." not in Path(rel).parts,
            "$.fusionComp",
            f"Filename に不正なパスが含まれます: {fn}",
        )
    return True


def export_compositing_bridge(manifest_path, out_dir, *, flow_range=None, depth_max=None):
    """Plan E の AOV 連番から 16-bit PNG (Depth/Motion) + sidecar + DaVinci Fusion .comp を一括出力する。"""
    mp, doc, src_sha = _load_validated_manifest_once(Path(manifest_path))
    base_dir = mp.parent
    w, h = int(doc["width"]), int(doc["height"])
    start_f, end_f = int(doc["frameRange"][0]), int(doc["frameRange"][1])
    pad = max(4, len(str(max(0, end_f - 1))))
    channels = set(doc["channels"])
    formats = set(doc["formats"])
    enc = doc["encoding"]

    resolved_depth_max = float(enc["depthMax"] if depth_max is None else depth_max)
    resolved_flow_range = float(enc["motionFlowRange"] if flow_range is None else flow_range)
    require(
        math.isfinite(resolved_depth_max) and resolved_depth_max > 0.0,
        "$.depthMax",
        "depth-max は正の有限値が必要です",
    )
    require(
        math.isfinite(resolved_flow_range) and resolved_flow_range > 0.0,
        "$.flowRange",
        "flow-range は正の有限値が必要です",
    )

    out_path = Path(out_dir).resolve()
    require(not out_path.exists(), "$.outDir", f"出力先は新しいディレクトリを指定してください: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    has_depth16 = "depth" in channels and "npy" in formats
    has_motion16 = "motionVector" in channels and "npy" in formats
    passes = []
    if "rgb" in channels and "png" in formats:
        passes.append("beauty")
    if has_depth16:
        passes.append("depth16")
    if has_motion16:
        passes.append("motion16")
    for ch in ("normal", "albedo", "objectId", "materialId"):
        if ch in channels and "png" in formats:
            passes.append(ch)
    require(bool(passes), "$.manifest", "ブリッジ出力可能な AOV チャンネルがありません")

    stage_dir = Path(tempfile.mkdtemp(prefix=".aov-bridge-", dir=out_path.parent))
    try:
        for p_name in passes:
            (stage_dir / p_name).mkdir()
        # Saver1 の出力先 Comp:render/comp_<frame>.png が初回レンダーで失敗しないよう作成
        (stage_dir / "render").mkdir()

        frame_entries = []
        first_files = {}
        total_depth_clipped = 0
        total_motion_clipped = 0
        for rec in doc["frames"]:
            f = int(rec["frame"])
            files_out = {}
            if "beauty" in passes:
                rel = f"beauty/beauty_{f:0{pad}d}.png"
                data = _read_verified_asset_bytes(base_dir, rec["files"]["rgb"]["png"], f"$.frames[{f}].rgb")
                (stage_dir / rel).write_bytes(data)
                files_out["beauty"] = {"path": rel, "sha256": _sha256_bytes(data)}
            if has_depth16:
                rel = f"depth16/depth16_{f:0{pad}d}.png"
                d_npy = _load_verified_npy(base_dir, rec, "depth", w, h)
                u16, n_clip = encode_depth_u16(d_npy, resolved_depth_max)
                total_depth_clipped += n_clip
                digest = write_png_16(stage_dir / rel, u16)
                files_out["depth16"] = {"path": rel, "sha256": digest}
            if has_motion16:
                rel = f"motion16/motion16_{f:0{pad}d}.png"
                mv_npy = _load_verified_npy(base_dir, rec, "motionVector", w, h)
                u16, n_clip = encode_motion_u16(mv_npy, resolved_flow_range)
                total_motion_clipped += n_clip
                digest = write_png_16(stage_dir / rel, u16)
                files_out["motion16"] = {"path": rel, "sha256": digest}
            for ch in ("normal", "albedo", "objectId", "materialId"):
                if ch in passes:
                    rel = f"{ch}/{ch}_{f:0{pad}d}.png"
                    data = _read_verified_asset_bytes(base_dir, rec["files"][ch]["png"], f"$.frames[{f}].{ch}")
                    (stage_dir / rel).write_bytes(data)
                    files_out[ch] = {"path": rel, "sha256": _sha256_bytes(data)}

            if not first_files:
                first_files = {k: v["path"] for k, v in files_out.items()}
            frame_entries.append({"frame": f, "files": files_out})

        comp_text = generate_fusion_comp(
            width=w,
            height=h,
            fps=float(doc["fps"]),
            start_frame=start_f,
            end_frame_inclusive=end_f - 1,
            passes=passes,
            first_files=first_files,
            flow_range_px=resolved_flow_range,
            motion_direction=enc["motionDirection"],
        )
        validate_fusion_comp(comp_text)
        comp_path = stage_dir / "comp.comp"
        comp_bytes = comp_text.encode("utf-8")
        comp_path.write_bytes(comp_bytes)
        comp_sha = _sha256_bytes(comp_bytes)

        sidecar = {
            "depth16": (
                {
                    "bitDepth": 16,
                    "format": "uint16_gray_png",
                    "scale": resolved_depth_max,
                    "offset": 0.0,
                    "backgroundValue": DEPTH_BG_CODE,
                    "maxHitCode": DEPTH_MAX_HIT_CODE,
                    "unit": "view_z_meters",
                    "formula": "depth_m = (u16 / 65534) * scale + offset (65535=background)",
                }
                if has_depth16
                else None
            ),
            "motion16": (
                {
                    "bitDepth": 16,
                    "format": "uint16_rgb_png",
                    "direction": enc["motionDirection"],
                    "flowRangePx": resolved_flow_range,
                    "zeroCode": MOTION_ZERO_CODE,
                    "maxCode": MOTION_MAX_CODE,
                    "scale": 2.0 * resolved_flow_range,
                    "offset": -resolved_flow_range,
                    "unit": "pixels",
                    "yAxis": "down",
                    "formula": "px = ((u16 - 32767) / 32767) * flowRangePx",
                    "validChannel": "B (0=invalid, 65535=valid)",
                }
                if has_motion16
                else None
            ),
        }

        bridge_manifest = {
            "schemaVersion": 1,
            "kind": "aov_bridge_manifest",
            "sourceManifestSha256": src_sha,
            "width": w,
            "height": h,
            "fps": float(doc["fps"]),
            "frameRange": [start_f, end_f],
            "fusionComp": "comp.comp",
            "fusionCompSha256": comp_sha,
            "sidecarEncoding": sidecar,
            "clippedPixels": {
                "depth16": total_depth_clipped,
                "motion16": total_motion_clipped,
            },
            "passes": passes,
            "frames": frame_entries,
        }
        validate_bridge_manifest(bridge_manifest)
        _write_json_bytes(stage_dir / "bridge_manifest.json", bridge_manifest)
        _publish_new_dir_atomic(stage_dir, out_path)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    return {
        "ok": True,
        "outDir": str(out_path),
        "manifest": str(out_path / "bridge_manifest.json"),
        "fusionComp": str(out_path / "comp.comp"),
        "passes": passes,
        "frames": len(frame_entries),
        "clippedPixels": bridge_manifest["clippedPixels"],
    }
