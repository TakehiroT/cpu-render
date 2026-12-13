"""Radiance RGBE環境をSH9・GGXプリフィルタ・Split-Sum積分表に決定論的に変換する。"""

import ctypes as ct
import hashlib
import io
import math
import re
import struct
import threading
from pathlib import Path
from functools import lru_cache

import numpy as np
from PIL import Image
from scene_output import staged_outputs

VERSION = b"CRIBL04\0"
LUT_SIZE = 32


def read_hdr(data):
    stream = io.BytesIO(data)
    if stream.readline().strip() not in (b"#?RADIANCE", b"#?RGBE"):
        raise ValueError("Radiance RGBEのヘッダーがありません")
    header = []
    while line := stream.readline().strip():
        header.append(line)
    if b"FORMAT=32-bit_rle_rgbe" not in header:
        raise ValueError("対応形式は32-bit_rle_rgbeです")
    m = re.fullmatch(rb"([+-])Y (\d+) ([+-])X (\d+)", stream.readline().strip())
    if not m:
        raise ValueError("HDR解像度行はY・Xの順に指定してください")
    h, w = int(m[2]), int(m[4])
    if min(w, h) < 1 or w * h > 33554432:
        raise ValueError("HDRの画像寸法が範囲外です")
    image = np.empty((h, w, 4), np.uint8)

    def take(n):
        raw = stream.read(n)
        if len(raw) != n:
            raise ValueError("HDRの画素列が途切れています")
        return raw

    for row in image:
        lead = take(4)
        if 8 <= w <= 32767 and lead[:2] == b"\x02\x02" and not lead[2] & 128:
            if int.from_bytes(lead[2:], "big") != w:
                raise ValueError("HDR走査線の幅が一致しません")
            for channel in range(4):
                x = 0
                while x < w:
                    code = take(1)[0]
                    run = code - 128 if code > 128 else code
                    if run < 1 or x + run > w:
                        raise ValueError("不正なRGBEランレングスです")
                    row[x : x + run, channel] = (
                        take(1)[0] if code > 128 else np.frombuffer(take(run), np.uint8)
                    )
                    x += run
        else:
            x = shift = 0
            while x < w:
                pixel = lead if x == 0 else take(4)
                if pixel[:3] == b"\x01\x01\x01":
                    n = pixel[3] << shift
                    if x == 0 or x + n > w or shift > 24:
                        raise ValueError("旧式RGBE反復長が不正です")
                    row[x : x + n] = row[x - 1]
                    x += n
                    shift += 8
                else:
                    row[x] = np.frombuffer(pixel, np.uint8)
                    x += 1
                    shift = 0
    if m[1] == b"+":
        image = image[::-1]
    if m[3] == b"-":
        image = image[:, ::-1]
    exp = image[..., 3].astype(np.int16)
    return np.where(
        exp[..., None] > 0,
        np.ldexp(image[..., :3].astype(float), exp[..., None] - 136),
        0.0,
    )


def directions(w, h):
    y, x = np.mgrid[:h, :w]
    theta = (y + 0.5) * np.pi / h
    phi = ((x + 0.5) / w - 0.5) * 2 * np.pi
    return np.stack(
        (np.cos(phi) * np.sin(theta), np.cos(theta), np.sin(phi) * np.sin(theta)),
        axis=-1,
    )


def sh_basis(v):
    x, y, z = np.moveaxis(v, -1, 0)
    return np.stack(
        (
            np.full_like(x, 0.2820947918),
            0.4886025119 * y,
            0.4886025119 * z,
            0.4886025119 * x,
            1.092548431 * x * y,
            1.092548431 * y * z,
            0.3153915653 * (3 * z * z - 1),
            1.092548431 * x * z,
            0.5462742153 * (x * x - y * y),
        ),
        axis=-1,
    )


def sample(image, v):
    h, w = image.shape[:2]
    x = (np.arctan2(v[..., 2], v[..., 0]) / (2 * np.pi) + 0.5) * w - 0.5
    y = np.clip(np.arccos(np.clip(v[..., 1], -1, 1)) / np.pi * h - 0.5, 0, h - 1)
    x0 = np.floor(x).astype(int)
    y0 = y.astype(int)
    a = (x - x0)[..., None]
    b = (y - y0)[..., None]
    y1 = np.minimum(y0 + 1, h - 1)
    return (1 - b) * ((1 - a) * image[y0, x0 % w] + a * image[y0, (x0 + 1) % w]) + b * (
        (1 - a) * image[y1, x0 % w] + a * image[y1, (x0 + 1) % w]
    )


def half_vectors(count, rough):
    bits = np.arange(count, dtype=np.uint32)
    radical = np.zeros(count)
    for j in range(int(math.ceil(math.log2(count)))):
        radical += ((bits >> j) & 1) * 2.0 ** (-j - 1)
    phi = 2 * np.pi * np.arange(count) / count
    z = np.sqrt((1 - radical) / (1 + (rough**4 - 1) * radical))
    xy = np.sqrt(np.maximum(0.0, 1 - z * z))
    return np.stack((xy * np.cos(phi), xy * np.sin(phi), z), axis=-1)


def brdf_lut(count):
    """Smith可視法線分布からGGX半ベクトルを取り、F0係数とバイアスを積分する。"""
    uv = (np.arange(LUT_SIZE) + 0.5) / LUT_SIZE
    nv = uv[:, None]
    vx = np.sqrt(1 - nv * nv)
    seq = np.arange(count, dtype=np.uint32)
    reverse = np.zeros(count)
    for k in range(int(math.ceil(math.log2(count)))):
        reverse += ((seq >> k) & 1) * 2.0 ** (-k - 1)
    angle = 2 * np.pi * reverse
    radius = np.sqrt((seq + 0.5) / count)
    px = radius * np.cos(angle)
    py = radius * np.sin(angle)
    table = []
    for rough in uv:
        alpha = rough**2
        length = np.sqrt((alpha * vx) ** 2 + nv * nv)
        sx, sz = alpha * vx / length, nv / length
        # 伸長した視線の接平面基底はT1=(0,1,0), T2=(-sz,0,sx)。
        blend = 0.5 * (1 + sz)
        y = (1 - blend) * np.sqrt(np.maximum(0, 1 - px * px)) + blend * py
        height = np.sqrt(np.maximum(0, 1 - px * px - y * y))
        hx = alpha * (-sz * y + sx * height)
        hy = alpha * px
        hz = np.maximum(0, sx * y + sz * height)
        inv_length = 1 / np.sqrt(hx * hx + hy * hy + hz * hz)
        hx *= inv_length
        hz *= inv_length
        vh = np.maximum(0, vx * hx + nv * hz)
        nl = np.maximum(0, 2 * vh * hz - nv)
        lv = np.sqrt(nv * nv * (1 - alpha**2) + alpha**2)
        ll = np.sqrt(nl * nl * (1 - alpha**2) + alpha**2)
        weight = nl * (lv + nv) / np.maximum(1e-12, nl * lv + nv * ll)
        fc = (1 - vh) ** 5
        table.append(
            np.stack(
                ((weight * (1 - fc)).mean(axis=1), (weight * fc).mean(axis=1)), axis=-1
            )
        )
    return np.array(table)


def octahedral_grid(size):
    # 折り返し境界の外側1テクセルも隣の面から埋め、実行時は通常の双線形参照にする。
    axis = 2 * (np.arange(-1, size + 1) + 0.5) / size - 1
    u, v = np.meshgrid(axis, axis)

    def wrap(x, y):
        outside = abs(x) > 1
        return np.where(outside, np.sign(x) * 2 - x, x), np.where(outside, -y, y)

    u, v = wrap(u, v)
    v, u = wrap(v, u)
    y = 1 - abs(u) - abs(v)
    x = np.where(y < 0, np.copysign(1 - abs(v), u), u)
    z = np.where(y < 0, np.copysign(1 - abs(u), v), v)
    n = np.stack((x, y, z), axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def environment_pyramid(image):
    levels = [image]
    h, w = image.shape[:2]
    while min(w, h) > 1:
        w, h = max(1, w // 2), max(1, h // 2)
        levels.append(
            np.stack(
                [
                    np.asarray(
                        Image.fromarray(levels[-1][..., k].astype(np.float32)).resize(
                            (w, h), Image.Resampling.BOX
                        )
                    )
                    for k in range(3)
                ],
                axis=-1,
            )
        )
    return levels


def sample_footprints(levels, vectors, solid_angle):
    height, width = levels[0].shape[:2]
    sine = np.sqrt(np.maximum(1e-12, 1 - vectors[..., 1] ** 2))
    texel_angle = 2 * np.pi**2 * sine / (height * width)
    lod = np.clip(0.5 * np.log2(solid_angle / texel_angle), 0, len(levels) - 1)
    lo = lod.astype(int)
    result = np.zeros_like(vectors)
    for i, image in enumerate(levels):
        mask = (lo == i) | ((lo + 1 == i) & (lod > lo))
        if mask.any():
            blend = np.maximum(0, 1 - abs(lod[mask] - i))
            result[mask] += blend[:, None] * sample(image, vectors[mask])
    return result


def wide_lobe(levels, normals, roughness):
    # 広いローブは少数の重要度サンプルで鋭いHDR光源を取り逃がしやすい。
    # 低周波環境の各テクセルを立体角で重み付けし、広いローブ全体を直接積分する。
    image = next((im for im in levels if im.shape[1] <= 256), levels[-1])
    h, w = image.shape[:2]
    light = directions(w, h).reshape(-1, 3)
    edges = np.cos(np.arange(h + 1) * np.pi / h)
    omega = np.repeat((edges[:-1] - edges[1:]) * (2 * np.pi / w), w)
    energy = image.reshape(-1, 3)
    a2 = roughness**4
    batches = []
    for start in range(0, len(normals), 32):
        cosine = normals[start : start + 32] @ light.T
        denom = 1 + (a2 - 1) * (0.5 + 0.5 * cosine)
        weight = np.maximum(cosine, 0) * omega / (denom**2)
        batches.append((weight @ energy) / weight.sum(axis=1)[:, None])
    return np.concatenate(batches)


def prefilter(levels, size, rough, count):
    normals = octahedral_grid(size).reshape(-1, 3)
    if not rough:
        return sample(levels[0], normals).reshape(size + 2, size + 2, 3)
    if rough >= 0.3:
        return wide_lobe(levels, normals, rough).reshape(size + 2, size + 2, 3)
    # 鏡面に近い層ではHDRの小面積の光源を安定させるため投射サンプルを増やす。
    count *= 4
    half = half_vectors(count, rough)
    # V=NのGGX重要度サンプリングでは、半ベクトルから入射方向へのPDFはD/4。
    a2 = rough**4
    den = half[:, 2] ** 2 * (a2 - 1) + 1
    solid_angle = 4 * np.pi * den**2 / (count * a2)
    local = 2 * half[:, 2, None] * half - [0, 0, 1]
    weights = np.maximum(0, local[:, 2])
    result = []
    for start in range(0, len(normals), 128):
        n = normals[start : start + 128]
        t = np.cross(np.where(abs(n[:, 1, None]) < 0.999, [0, 1, 0], [1, 0, 0]), n)
        t /= np.linalg.norm(t, axis=1)[:, None]
        b = np.cross(n, t)
        l = (
            t[:, None, :] * local[:, 0, None]
            + b[:, None, :] * local[:, 1, None]
            + n[:, None, :] * local[:, 2, None]
        )
        result.append(
            (sample_footprints(levels, l, solid_angle) * weights[None, :, None]).sum(
                axis=1
            )
            / weights.sum()
        )
    return np.vstack(result).reshape(size + 2, size + 2, 3)


def bake_arrays(image, width, count):
    h, w = image.shape[:2]
    # 極付近も含め各緯度行の正確な立体角を使う。
    edges = np.cos(np.arange(h + 1) * np.pi / h)
    omega = (edges[:-1] - edges[1:]) * (2 * np.pi / w)
    sh = np.zeros((9, 3))
    # 高解像度入力でもSH基底の一時配列が画像全体に比例しないよう緯度帯で計算。
    phi = ((np.arange(w) + 0.5) / w - 0.5) * 2 * np.pi
    for y in range(0, h, 32):
        theta = (np.arange(y, min(y + 32, h)) + 0.5) * np.pi / h
        st = np.sin(theta)[:, None]
        d = np.stack(
            (
                st * np.cos(phi),
                np.broadcast_to(np.cos(theta)[:, None], (len(theta), w)),
                st * np.sin(phi),
            ),
            axis=-1,
        )
        sh += np.einsum(
            "yxk,yxc,y->kc",
            sh_basis(d),
            image[y : y + len(theta)],
            omega[y : y + len(theta)],
        )
    sh *= np.array([np.pi, *([2 * np.pi / 3] * 3), *([np.pi / 4] * 5)])[:, None]
    levels = int(math.log2(width))
    pyramid = environment_pyramid(image)
    mips = [
        prefilter(pyramid, width >> i, i / (levels - 1), count) for i in range(levels)
    ]
    return [sh, *mips, brdf_lut(4096)]


class Environment:
    def __init__(self, source, source_hash, settings, directory):
        self.source = source
        self.source_hash = source_hash
        self.width = settings.get("resolution", 64)
        self.samples = settings.get("samples", 128)
        options = struct.pack("<II", self.width, self.samples)
        self.identity = hashlib.sha256(
            VERSION + bytes.fromhex(source_hash) + options
        ).digest()
        self.path = Path(directory) / f"{self.identity.hex()}.ibl"
        self.arrays = None
        self.digest = None
        self._lock = threading.Lock()

    def read(self):
        blob = self.path.read_bytes()
        header = VERSION + self.identity
        if (
            not blob.startswith(header)
            or hashlib.sha256(blob[:-32]).digest() != blob[-32:]
        ):
            raise ValueError("IBLベイクの識別子またはチェックサムが一致しません")
        data = np.frombuffer(blob[len(header) : -32], dtype="<f4")
        levels = int(math.log2(self.width))
        shapes = [
            (9, 3),
            *[((self.width >> i) + 2, (self.width >> i) + 2, 3) for i in range(levels)],
            (LUT_SIZE, LUT_SIZE, 2),
        ]
        sizes = [math.prod(shape) for shape in shapes]
        if sum(sizes) != data.size or not np.isfinite(data).all():
            raise ValueError("IBLベイクの配列が不正です")
        self.digest = hashlib.sha256(blob).hexdigest()
        return [
            a.reshape(shape)
            for a, shape in zip(np.split(data, np.cumsum(sizes)[:-1]), shapes)
        ]

    def bake(self):
        raw = self.source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.source_hash:
            raise ValueError("読み込み中にHDRが更新されました")
        arrays = bake_arrays(read_hdr(raw), self.width, self.samples)
        body = (
            VERSION
            + self.identity
            + b"".join(np.asarray(a, dtype="<f4").tobytes() for a in arrays)
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with staged_outputs([self.path]) as staged:
            staged[0].write_bytes(body + hashlib.sha256(body).digest())
        self.arrays = None
        return {
            "status": "complete",
            "kind": "ibl",
            "key": self.identity.hex(),
            "path": str(self.path),
            "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
        }

    def native(self):
        arrays = self.arrays
        if arrays is None:
            with self._lock:
                arrays = self.arrays
                if arrays is None:
                    if not self.path.is_file():
                        raise ValueError(
                            f"IBLのベイクがありません。cpu-render bakeで生成してください: {self.path}"
                        )
                    arrays = self.read()
                    self.arrays = arrays
        sh, *mips, lut = arrays
        pointers = (ct.c_void_p * len(mips))(*(m.ctypes.data for m in mips))
        result = IblMap(
            sh.ctypes.data, pointers, self.width, len(mips), lut.ctypes.data, LUT_SIZE
        )
        result._keep = (arrays, pointers)
        return result


class IblMap(ct.Structure):
    _fields_ = [
        ("sh", ct.c_void_p),
        ("mips", ct.POINTER(ct.c_void_p)),
        ("width", ct.c_int),
        ("levels", ct.c_int),
        ("lut", ct.c_void_p),
        ("lut_size", ct.c_int),
        ("has_box", ct.c_int),
        ("box_min", ct.c_float * 3),
        ("box_max", ct.c_float * 3),
        ("probe_pos", ct.c_float * 3),
        ("probes", ct.c_void_p), ("probe_count", ct.c_int),
    ]


@lru_cache(maxsize=1)
def direct_lut():
    """環境画像を使わないシーンの、GGX多重散乱補償に必要な2次元表。"""
    table = np.ascontiguousarray(brdf_lut(4096), np.float32)
    descriptor = IblMap(None, None, 0, 0, table.ctypes.data, LUT_SIZE)
    descriptor.table = table
    return descriptor
