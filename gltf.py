"""埋め込みバッファのGLB / VRM 1.0を読み、既定姿勢の三角形を取り出す。"""

import ctypes as ct
import hashlib
import io
import json
import struct
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

DTYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
SIZES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

_LIB = None


class _SkinJob(ct.Structure):
    _fields_ = [
        ("n_verts", ct.c_int),
        ("num_joint_sets", ct.c_int),
        ("has_normal", ct.c_int),
        ("has_palette", ct.c_int),
        ("rest_pos", ct.c_void_p),
        ("rest_normal", ct.c_void_p),
        ("joints", ct.c_void_p),
        ("weights", ct.c_void_p),
        ("palette", ct.c_void_p),
        ("world", ct.c_void_p),
        ("out_pos", ct.c_void_p),
        ("out_normal", ct.c_void_p),
        ("rest_tangent", ct.c_void_p),
        ("out_tangent", ct.c_void_p),
        ("rest_outline_normal", ct.c_void_p),
        ("out_outline_normal", ct.c_void_p),
    ]


def _get_lib():
    global _LIB
    if _LIB is None:
        from render import load_native_lib

        lib = load_native_lib(cdll=ct.CDLL)
        check = getattr(lib, "skin_layout_matches", None)
        if check is not None:
            check.argtypes = [ct.c_size_t] * 3
            check.restype = ct.c_int
        if check is None or not check(ct.sizeof(_SkinJob), _SkinJob.rest_tangent.offset,
                                      _SkinJob.out_tangent.offset):
            raise ValueError("スキニングのABIが一致しません。makeでlibraster.soを再ビルドしてください")
        lib.skin_batch.argtypes = [ct.POINTER(_SkinJob), ct.c_int]
        lib.skin_batch.restype = None
        _LIB = lib
    return _LIB


def local_matrix(node):
    if "matrix" in node:
        return np.reshape(node["matrix"], (4, 4), order="F")
    rot = node.get("rotation")
    if rot is None:
        r00, r01, r02 = 1.0, 0.0, 0.0
        r10, r11, r12 = 0.0, 1.0, 0.0
        r20, r21, r22 = 0.0, 0.0, 1.0
    else:
        x, y, z, w = float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3])
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        xw, yw, zw = x * w, y * w, z * w
        r00, r01, r02 = 1.0 - 2.0 * (yy + zz), 2.0 * (xy - zw), 2.0 * (xz + yw)
        r10, r11, r12 = 2.0 * (xy + zw), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - xw)
        r20, r21, r22 = 2.0 * (xz - yw), 2.0 * (yz + xw), 1.0 - 2.0 * (xx + yy)
    scale = node.get("scale")
    if scale is not None:
        sx, sy, sz = float(scale[0]), float(scale[1]), float(scale[2])
        r00 *= sx; r01 *= sy; r02 *= sz
        r10 *= sx; r11 *= sy; r12 *= sz
        r20 *= sx; r21 *= sy; r22 *= sz
    tr = node.get("translation")
    if tr is None:
        tx, ty, tz = 0.0, 0.0, 0.0
    else:
        tx, ty, tz = float(tr[0]), float(tr[1]), float(tr[2])
    return np.array(
        (
            (r00, r01, r02, tx),
            (r10, r11, r12, ty),
            (r20, r21, r22, tz),
            (0.0, 0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )


class Model:
    def __init__(self, path):
        with path.open("rb") as stream:
            header = stream.read(20)
            digest = hashlib.sha256(header)
            magic, version, size, length, kind = struct.unpack("<4sIII4s", header)
            if (magic, version, kind) != (
                b"glTF",
                2,
                b"JSON",
            ) or size != path.stat().st_size:
                raise ValueError("GLB 2.0のヘッダーが不正です")
            document = stream.read(length)
            digest.update(document)
            self.doc = json.loads(document)
            header = stream.read(8)
            digest.update(header)
            length, kind = struct.unpack("<I4s", header)
            self.data = stream.read(length)
            digest.update(self.data)
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            self.source_hash = digest.hexdigest()
            if kind != b"BIN\0" or len(self.data) != length:
                raise ValueError("GLBのBINチャンクが不正です")
        buffers = self.doc.get("buffers", [])
        if not buffers or "uri" in buffers[0]:
            raise ValueError("バッファを内包するGLBが必要です")
        for binfo in buffers[1:]:
            if "uri" in binfo or binfo.get("byteLength", 0) < 0:
                raise ValueError("バッファを内包するGLBが必要です")
        size = buffers[0]["byteLength"]
        if not 0 <= size <= len(self.data) or len(self.data) - size > 3:
            raise ValueError("埋め込みバッファの長さが不正です")
        self._decoded_views = {}
        for view in self.doc.get("bufferViews", []):
            ext = view.get("extensions", {}).get("EXT_meshopt_compression")
            if ext is not None:
                c_off = ext.get("byteOffset", 0)
                c_len = ext["byteLength"]
                if (
                    ext.get("buffer", 0) != 0
                    or c_off < 0
                    or c_len < 1
                    or c_off + c_len > size
                ):
                    raise ValueError("EXT_meshopt_compression が埋め込みバッファの範囲外です")
                v_buf = view.get("buffer", 0)
                v_off = view.get("byteOffset", 0)
                v_len = view["byteLength"]
                if (
                    not 0 <= v_buf < len(buffers)
                    or v_off < 0
                    or v_len < 1
                    or v_off + v_len > buffers[v_buf]["byteLength"]
                ):
                    raise ValueError("圧縮 bufferView の出力長がターゲットバッファの範囲外です")
            else:
                start, length = view.get("byteOffset", 0), view["byteLength"]
                if view["buffer"] != 0 or start < 0 or length < 1 or start + length > size:
                    raise ValueError("bufferViewが埋め込みバッファの範囲外です")
        self.images = OrderedDict()
        self._use_fast_path = True
        self._prim_cache = None
        self._skin_inv_bind = {}
        self.world = {}

        def visit(i, parent):
            if type(i) is not int or not 0 <= i < len(self.doc["nodes"]):
                raise ValueError("ノード参照が範囲外です")
            if i in self.world:
                raise ValueError("シーン階層に重複するノードがあります")
            node = self.doc["nodes"][i]
            self.world[i] = parent @ local_matrix(node)
            for child in node.get("children", []):
                visit(child, self.world[i])

        for i in self.doc["scenes"][self.doc.get("scene", 0)]["nodes"]:
            visit(i, np.eye(4))

    def _resolve_view_bytes(self, view_id):
        view = self.doc["bufferViews"][view_id]
        ext = view.get("extensions", {}).get("EXT_meshopt_compression")
        if ext is None:
            return self.data, view.get("byteOffset", 0)
        buf = self._decoded_views.get(view_id)
        if buf is None:
            from render import get_lib

            mode_map = {"ATTRIBUTES": 0, "TRIANGLES": 1, "INDICES": 2}
            filt_map = {"NONE": 0, "OCTAHEDRAL": 1, "QUATERNION": 2, "EXPONENTIAL": 3}
            mode = mode_map.get(ext["mode"])
            filt = filt_map.get(ext.get("filter", "NONE"))
            if mode is None or filt is None:
                raise ValueError(f"未対応の EXT_meshopt_compression 指定です: {ext}")
            count = int(ext["count"])
            stride = int(ext["byteStride"])
            c_off = int(ext.get("byteOffset", 0))
            c_len = int(ext["byteLength"])
            src = np.frombuffer(self.data, dtype=np.uint8, count=c_len, offset=c_off)
            dst = np.empty(count * stride, dtype=np.uint8)
            rc = get_lib().meshopt_decode_buffer_view(
                dst.ctypes.data, count, stride, src.ctypes.data, c_len, mode, filt
            )
            if rc != 0:
                raise ValueError(f"EXT_meshopt_compression デコード失敗 (rc={rc})")
            buf = dst.tobytes()
            self._decoded_views[view_id] = buf
        return buf, 0

    def view_array(self, view_id, offset, count, width, dtype):
        view = self.doc["bufferViews"][view_id]
        item = np.dtype(dtype).itemsize
        stride = view.get("byteStride", item * width)
        if (
            offset < 0
            or count < 1
            or stride < width * item
            or offset + (count - 1) * stride + width * item > view["byteLength"]
        ):
            raise ValueError("アクセサがbufferViewの範囲外です")
        raw, base_off = self._resolve_view_bytes(view_id)
        return np.ndarray(
            (count, width),
            dtype,
            raw,
            base_off + offset,
            (stride, item),
        )

    def accessor(self, index):
        if not 0 <= index < len(self.doc["accessors"]):
            raise ValueError("アクセサ参照が範囲外です")
        a = self.doc["accessors"][index]
        dtype, width, n = DTYPES[a["componentType"]], SIZES[a["type"]], a["count"]
        if "bufferView" in a:
            values = self.view_array(
                a["bufferView"], a.get("byteOffset", 0), n, width, dtype
            )
        else:
            values = np.zeros((n, width), dtype=dtype)
        if "sparse" in a:
            sp = a["sparse"]
            ids = sp["indices"]
            rows = self.view_array(
                ids["bufferView"],
                ids.get("byteOffset", 0),
                sp["count"],
                1,
                DTYPES[ids["componentType"]],
            )
            repl = sp["values"]
            values = values.copy()
            values[rows[:, 0]] = self.view_array(
                repl["bufferView"], repl.get("byteOffset", 0), sp["count"], width, dtype
            )
        if a.get("normalized"):
            values = np.maximum(-1.0, values.astype(np.float32) / np.iinfo(dtype).max)
        return values

    def _decode_image(self, i):
        image = self.doc["images"][i]
        view = self.doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        with Image.open(
            io.BytesIO(memoryview(self.data)[start : start + view["byteLength"]])
        ) as decoded:
            if decoded.mode == "RGBA":
                return np.array(decoded, dtype=np.uint8, copy=True)
            with decoded.convert("RGBA") as rgba:
                return np.array(rgba, dtype=np.uint8, copy=True)

    def preload_images(self, indices=None):
        if indices is None:
            used = set()
            textures = self.doc.get("textures", [])
            for src in self.doc.get("materials", []):
                pbr = src.get("pbrMetallicRoughness", {})
                ext = src.get("extensions", {})
                toon = ext.get("VRMC_materials_mtoon", {})
                for info in (
                    pbr.get("baseColorTexture"),
                    pbr.get("metallicRoughnessTexture") if getattr(self,"pbr",False) else None,
                    src.get("normalTexture") if getattr(self,"pbr",False) else None,
                    src.get("occlusionTexture") if getattr(self,"pbr",False) else None,
                    src.get("emissiveTexture"),
                    toon.get("shadeMultiplyTexture"),
                ):
                    if info is not None:
                        used.add(textures[info["index"]]["source"])
            indices = used
        missing = [i for i in indices if i not in self.images]
        if len(missing) <= 1:
            for i in missing:
                self.images[i] = self._decode_image(i)
            return
        with ThreadPoolExecutor(max_workers=min(4, len(missing))) as pool:
            for i, pixels in zip(missing, pool.map(self._decode_image, missing)):
                self.images[i] = pixels

    def image(self, i):
        if i in self.images:
            return self.images[i]
        pixels = self._decode_image(i)
        self.images[i] = pixels
        return pixels

    def texture(self, info):
        if info is None:
            return None, 10497, 10497
        if info.get("texCoord", 0) != 0 or "KHR_texture_transform" in info.get(
            "extensions", {}
        ):
            raise ValueError("この描画器のテクスチャ座標は変換なしのTEXCOORD_0です")
        tex = self.doc["textures"][info["index"]]
        sampler = self.doc["samplers"][tex["sampler"]] if "sampler" in tex else {}
        return (
            self.image(tex["source"]),
            sampler.get("wrapS", 10497),
            sampler.get("wrapT", 10497),
        )

    def inverse_bind(self, skin):
        if "inverseBindMatrices" not in skin:
            return np.eye(4, dtype=np.float64)
        index = skin["inverseBindMatrices"]
        matrices = self.accessor(index)
        spec = self.doc["accessors"][index]
        n = len(skin["joints"])
        if spec["type"] != "MAT4" or spec["componentType"] != 5126 or len(matrices) < n:
            raise ValueError("逆バインド行列には関節数以上のFLOAT MAT4が必要です")
        return np.ascontiguousarray(
            matrices[:n].reshape(n, 4, 4).transpose(0, 2, 1), np.float64
        )

    def joint_weights(self, attr, n_vertices, n_joints):
        joints = {k[7:] for k in attr if k.startswith("JOINTS_")}
        weights = {k[8:] for k in attr if k.startswith("WEIGHTS_")}
        if joints != weights:
            raise ValueError("JOINTSとWEIGHTSは同じ番号の組で指定してください")
        for key in attr:
            if not key.startswith("JOINTS_"):
                continue
            j = self.accessor(attr[key])
            w = self.accessor(attr["WEIGHTS_" + key[7:]])
            if (
                j.shape != (n_vertices, 4)
                or w.shape != j.shape
                or j.dtype not in (np.uint8, np.uint16)
                or np.any(j >= n_joints)
                or not np.isfinite(w).all()
            ):
                raise ValueError("関節番号またはスキンウェイトの形状・値が不正です")
            yield j, w

    def _ensure_prim_cache(self):
        if self._prim_cache is not None:
            return self._prim_cache
        cache = []
        for node_id in self.world:
            node = self.doc["nodes"][node_id]
            if "mesh" not in node:
                continue
            mesh = self.doc["meshes"][node["mesh"]]
            skin_id = node.get("skin")
            if skin_id is not None and skin_id not in self._skin_inv_bind:
                skin = self.doc["skins"][skin_id]
                inv = self.inverse_bind(skin)
                self._skin_inv_bind[skin_id] = (skin["joints"], inv)
            default_weights = node.get("weights", mesh.get("weights", []))
            for prim in mesh["primitives"]:
                if prim.get("mode", 4) != 4:
                    raise ValueError("三角形リスト以外のプリミティブです")
                attr = prim["attributes"]
                pos = np.ascontiguousarray(self.accessor(attr["POSITION"]), np.float64)
                normal = (
                    np.ascontiguousarray(self.accessor(attr["NORMAL"]), np.float64)
                    if "NORMAL" in attr
                    else None
                )
                if (
                    pos.ndim != 2
                    or pos.shape[1] != 3
                    or (normal is not None and normal.shape != pos.shape)
                ):
                    raise ValueError("頂点と法線には同じ頂点数のVEC3が必要です")
                ids = (
                    self.accessor(prim["indices"]).ravel()
                    if "indices" in prim
                    else np.arange(len(pos))
                ).reshape(-1, 3)
                if (
                    not np.issubdtype(ids.dtype, np.integer)
                    or ids.min() < 0
                    or ids.max() >= len(pos)
                ):
                    raise ValueError("三角形インデックスが頂点範囲外です")
                ids_u32 = np.ascontiguousarray(ids, np.uint32)
                uv = (
                    np.ascontiguousarray(self.accessor(attr["TEXCOORD_0"]), np.float32)
                    if "TEXCOORD_0" in attr
                    else np.zeros((len(pos), 2), np.float32)
                )
                if uv.shape != (len(pos), 2):
                    raise ValueError("テクスチャ座標には頂点数分のVEC2が必要です")
                color = np.ones((len(pos), 4), np.float32)
                if "COLOR_0" in attr:
                    data = self.accessor(attr["COLOR_0"])
                    if data.shape not in ((len(pos), 3), (len(pos), 4)):
                        raise ValueError("頂点色の形状が不正です")
                    color[:, : data.shape[1]] = data
                outline_normal = None
                if "_OUTLINE_NORMAL" in attr:
                    on_data = np.ascontiguousarray(self.accessor(attr["_OUTLINE_NORMAL"]), np.float64)
                    if on_data.shape == pos.shape:
                        outline_normal = on_data
                outline_width = None
                if "_OUTLINE_WIDTH" in attr:
                    ow_data = np.ascontiguousarray(self.accessor(attr["_OUTLINE_WIDTH"]), np.float32).ravel()
                    if len(ow_data) == len(pos):
                        outline_width = ow_data
                cpu_render_extra = {}
                mesh_extra = (mesh.get("extras") or {}).get("cpuRender")
                if isinstance(mesh_extra, dict):
                    cpu_render_extra.update(mesh_extra)
                prim_extra = (prim.get("extras") or {}).get("cpuRender")
                if isinstance(prim_extra, dict):
                    cpu_render_extra.update(prim_extra)
                node_extra = (node.get("extras") or {}).get("cpuRender")
                if isinstance(node_extra, dict):
                    cpu_render_extra.update(node_extra)
                joint_arrays = []
                weight_arrays = []
                if skin_id is not None:
                    n_joints = len(self.doc["skins"][skin_id]["joints"])
                    for j, w in self.joint_weights(attr, len(pos), n_joints):
                        joint_arrays.append(np.ascontiguousarray(j, np.uint32))
                        weight_arrays.append(np.ascontiguousarray(w, np.float32))
                nsets = len(joint_arrays)
                j_ptrs = (ct.c_void_p * nsets)(*(a.ctypes.data for a in joint_arrays)) if nsets else None
                w_ptrs = (ct.c_void_p * nsets)(*(a.ctypes.data for a in weight_arrays)) if nsets else None
                targets = []
                for target in prim.get("targets", []):
                    tp = (
                        np.ascontiguousarray(self.accessor(target["POSITION"]), np.float64)
                        if "POSITION" in target
                        else None
                    )
                    tn = (
                        np.ascontiguousarray(self.accessor(target["NORMAL"]), np.float64)
                        if normal is not None and "NORMAL" in target
                        else None
                    )
                    if any(a is not None and a.shape != pos.shape for a in (tp, tn)):
                        raise ValueError("モーフの頂点数または成分数が不正です")
                    targets.append((tp, tn))
                item = {
                        "node_id": node_id,
                        "skin_id": skin_id,
                        "default_weights": default_weights,
                        "pos": pos,
                        "normal": normal,
                        "ids": ids_u32,
                        "uv": uv,
                        "color": color,
                        "mat_id": prim.get("material"),
                        "joint_arrays": joint_arrays,
                        "weight_arrays": weight_arrays,
                        "j_ptrs": j_ptrs,
                        "w_ptrs": w_ptrs,
                        "nsets": nsets,
                        "targets": targets,
                        "outline_normal": outline_normal,
                        "outline_width": outline_width,
                        "cpu_render": cpu_render_extra or None,
                        "mesh_name": mesh.get("name", ""),
                }
                if (getattr(self, "full_mtoon", False) or getattr(self,"pbr",False)) and item["mat_id"] is not None:
                    source = self.doc["materials"][item["mat_id"]]
                    if "VRMC_materials_mtoon" in source.get("extensions", {}) and getattr(self,"full_mtoon",False):
                        from mtoon import bind_tangents, face_coordinates
                        item["face_uv"] = face_coordinates(self, item, prim, source)
                        if "normalTexture" in source:
                            bind_tangents(self, item, prim)
                    elif getattr(self,"pbr",False) and "normalTexture" in source:
                        from mtoon import bind_tangents
                        bind_tangents(self,item,prim)
                cache.append(item)
        self._prim_cache = cache
        return cache

    def primitives(self, worlds=None, morphs=None, *, with_tangents=False, with_v2=False):
        if getattr(self, "_use_fast_path", False):
            yield from self._primitives_fast(worlds, morphs, with_tangents=with_tangents, with_v2=with_v2)
            return
        worlds = self.world if worlds is None else worlds
        for node_id, world in worlds.items():
            node = self.doc["nodes"][node_id]
            if "mesh" not in node:
                continue
            mesh = self.doc["meshes"][node["mesh"]]
            palette = None
            if "skin" in node:
                skin = self.doc["skins"][node["skin"]]
                joints = np.asarray([worlds[j] for j in skin["joints"]])
                palette = joints @ self.inverse_bind(skin)
            for prim in mesh["primitives"]:
                if prim.get("mode", 4) != 4:
                    raise ValueError("三角形リスト以外のプリミティブです")
                attr = prim["attributes"]
                pos = self.accessor(attr["POSITION"]).astype(np.float64)
                normal = (
                    self.accessor(attr["NORMAL"]).astype(np.float64)
                    if "NORMAL" in attr
                    else None
                )
                for weight, target in zip(
                    (morphs or {}).get(
                        node_id, node.get("weights", mesh.get("weights", []))
                    ),
                    prim.get("targets", []),
                ):
                    if weight:
                        if "POSITION" in target:
                            pos += weight * self.accessor(target["POSITION"])
                        if normal is not None and "NORMAL" in target:
                            normal += weight * self.accessor(target["NORMAL"])
                transform = world[None, :, :]
                if palette is not None:
                    transform = np.zeros((len(pos), 4, 4))
                    total = np.zeros(len(pos))
                    for j, weights in self.joint_weights(attr, len(pos), len(palette)):
                        for k in range(4):
                            transform += palette[j[:, k]] * weights[:, k, None, None]
                        total += weights.sum(axis=1)
                    valid = total > 0
                    transform[valid] /= total[valid, None, None]
                    transform[~valid] = world
                linear = transform[:, :3, :3]
                pos = np.einsum("nij,nj->ni", linear, pos) + transform[:, :3, 3]
                if normal is not None:
                    try:
                        normal = np.einsum("nji,nj->ni", np.linalg.inv(linear), normal)
                    except np.linalg.LinAlgError:
                        # glTFのゼロスケールで面が平面に潰れても、面積ベクトルは定義できる。
                        a, b, c = linear.transpose(2, 0, 1)
                        cofactor = np.stack(
                            (np.cross(b, c), np.cross(c, a), np.cross(a, b)), axis=2
                        )
                        normal = np.einsum("nij,nj->ni", cofactor, normal)
                        normal *= np.where(np.linalg.det(linear) < 0, -1, 1)[:, None]
                ids = (
                    self.accessor(prim["indices"]).ravel()
                    if "indices" in prim
                    else np.arange(len(pos))
                ).reshape(-1, 3)
                if (
                    not np.issubdtype(ids.dtype, np.integer)
                    or ids.min() < 0
                    or ids.max() >= len(pos)
                ):
                    raise ValueError("三角形インデックスが頂点範囲外です")
                uv = (
                    self.accessor(attr["TEXCOORD_0"])
                    if "TEXCOORD_0" in attr
                    else np.zeros((len(pos), 2))
                )
                color = np.ones((len(pos), 4))
                if "COLOR_0" in attr:
                    data = self.accessor(attr["COLOR_0"])
                    color[:, : data.shape[1]] = data
                if normal is None:
                    tri = pos[ids]
                    normal = np.repeat(
                        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
                        3,
                        axis=0,
                    )
                    pos, uv, color = (v[ids.ravel()] for v in (pos, uv, color))
                    ids = np.arange(len(pos)).reshape(-1, 3)
                normal /= np.maximum(
                    np.linalg.norm(normal, axis=1, keepdims=True), 1e-15
                )
                yield (
                    pos,
                    normal,
                    uv,
                    color,
                    ids,
                    prim.get("material"),
                    node_id,
                    np.linalg.det(world[:3, :3]) < 0 if palette is None else False,
                )

    def _primitives_fast(self, worlds=None, morphs=None, *, with_tangents=False, with_v2=False):
        worlds = self.world if worlds is None else worlds
        cache = self._ensure_prim_cache()
        if not cache:
            return []
        palettes = {}
        for skin_id, (joint_ids, inv_bind) in self._skin_inv_bind.items():
            joints = np.asarray([worlds[j] for j in joint_ids], dtype=np.float64)
            palettes[skin_id] = np.ascontiguousarray(joints @ inv_bind, dtype=np.float64)
        world_mats = {}
        n_prims = len(cache)
        jobs = (_SkinJob * n_prims)()
        out_tangents = []
        out_outline_normals = []
        out_positions = []
        out_normals = []
        keep_refs = []
        for idx, item in enumerate(cache):
            node_id = item["node_id"]
            w = world_mats.get(node_id)
            if w is None:
                w = np.ascontiguousarray(worlds[node_id], dtype=np.float64)
                world_mats[node_id] = w
            rest_pos = item["pos"]
            rest_normal = item["normal"]
            targets = item["targets"]
            geometry_morphed = False
            if targets:
                m_weights = (
                    morphs.get(node_id, item["default_weights"])
                    if morphs
                    else item["default_weights"]
                )
                active_morph = False
                for weight, (tp, tn) in zip(m_weights, targets):
                    if weight:
                        geometry_morphed |= tp is not None or tn is not None
                        if not active_morph:
                            rest_pos = rest_pos.copy()
                            if rest_normal is not None:
                                rest_normal = rest_normal.copy()
                            active_morph = True
                        if tp is not None:
                            rest_pos += weight * tp
                        if rest_normal is not None and tn is not None:
                            rest_normal += weight * tn
                if active_morph:
                    keep_refs.append((rest_pos, rest_normal))
            n = len(rest_pos)
            out_pos = np.empty((n, 3), dtype=np.float64)
            out_norm = (
                np.empty((n, 3), dtype=np.float64) if rest_normal is not None else None
            )
            out_positions.append(out_pos)
            out_normals.append(out_norm)
            skin_id = item["skin_id"]
            pal = palettes[skin_id] if skin_id is not None else None
            job = jobs[idx]
            tangent = item.get("tangent") if with_tangents else None
            out_tangent = None
            if tangent is not None:
                if geometry_morphed and item.get("morph_tangents", False):
                    from mtoon import generate_corner_tangents
                    corners = generate_corner_tangents(item, rest_pos, rest_normal)
                    tangent = tangent.copy()
                    tangent[:len(corners)] = corners
                    keep_refs.append(tangent)
                for weight, delta in zip((morphs or {}).get(node_id, item["default_weights"]), item["tangent_targets"]):
                    if weight and delta is not None:
                        if tangent is item["tangent"]:
                            tangent = tangent.copy()
                            keep_refs.append(tangent)
                        tangent[:, :3] += weight * delta
                out_tangent = np.empty_like(tangent)
                job.rest_tangent = tangent.ctypes.data
                job.out_tangent = out_tangent.ctypes.data
            out_tangents.append(out_tangent)
            rest_onrm = item.get("outline_normal") if with_v2 else None
            out_onrm = None
            if rest_onrm is not None:
                out_onrm = np.empty((n, 3), dtype=np.float64)
                job.rest_outline_normal = rest_onrm.ctypes.data
                job.out_outline_normal = out_onrm.ctypes.data
            out_outline_normals.append(out_onrm)
            job.n_verts = n
            job.num_joint_sets = item["nsets"]
            job.has_normal = 1 if rest_normal is not None else 0
            job.has_palette = 1 if pal is not None else 0
            job.rest_pos = rest_pos.ctypes.data
            job.rest_normal = rest_normal.ctypes.data if rest_normal is not None else 0
            job.joints = ct.addressof(item["j_ptrs"]) if item["j_ptrs"] is not None else 0
            job.weights = ct.addressof(item["w_ptrs"]) if item["w_ptrs"] is not None else 0
            job.palette = pal.ctypes.data if pal is not None else 0
            job.world = w.ctypes.data
            job.out_pos = out_pos.ctypes.data
            job.out_normal = out_norm.ctypes.data if out_norm is not None else 0
        _get_lib().skin_batch(jobs, n_prims)
        results = []
        for idx, item in enumerate(cache):
            pos = out_positions[idx]
            normal = out_normals[idx]
            uv = item["uv"]
            color = item["color"]
            ids = item["ids"]
            w = world_mats[item["node_id"]]
            mirrored = item["skin_id"] is None and np.linalg.det(w[:3, :3]) < 0
            if normal is None:
                tri = pos[ids]
                normal = np.repeat(
                    np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
                    3,
                    axis=0,
                )
                if mirrored and with_tangents:
                    normal *= -1
                flat = ids.ravel()
                pos, uv, color = pos[flat], uv[flat], color[flat]
                ids = np.arange(len(pos), dtype=np.uint32).reshape(-1, 3)
                normal /= np.maximum(
                    np.linalg.norm(normal, axis=1, keepdims=True), 1e-15
                )
            tangent = out_tangents[idx]
            out_onrm = out_outline_normals[idx]
            ow = item.get("outline_width")
            if normal is not None and out_onrm is not None and len(out_onrm) != len(pos):
                _flat_ids = item["ids"].ravel()
                out_onrm = out_onrm[_flat_ids] if (_flat_ids.size and int(_flat_ids.max()) < len(out_onrm)) else None
            if ow is not None and len(ow) != len(pos):
                _flat_ids = item["ids"].ravel()
                ow = ow[_flat_ids] if (_flat_ids.size and int(_flat_ids.max()) < len(ow)) else None
            row = (
                pos,
                normal,
                uv,
                color,
                ids,
                item["mat_id"],
                item["node_id"],
                mirrored,
            )
            if with_tangents:
                row = row + (tangent, item.get("normal_uv"), item.get("face_uv"))
            if with_v2:
                row = row + (out_onrm, ow, item.get("cpu_render"))
            results.append(row)
        return results
