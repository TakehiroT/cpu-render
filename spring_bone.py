"""VRM SpringBoneをモーションテイク単位でベイクし、描画時は回転配列を読むだけにする。"""

import ctypes as ct
import hashlib
import json
import math
import os
import platform
import struct
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from animation import slerp
from frame_cache import fingerprint
from gltf import _get_lib, local_matrix

FORMAT = 1
MAGIC = b"CPUSBAKE"
LIMITS = {"substeps": (1, 16), "prerollFrames": (0, 600)}
# VRMの係数は60Hzで1回進める前提で調整されている。既定の刻みはそこへ最も近づける。
REFERENCE_HZ = 60
# VRM 0.x は末端ボーンの先に7cmの仮想ボーンを置く。
LEAF_TAIL = 0.07
# 入力モーションの評価と積分結果を左右するソース。変わればベイクし直す。
SOURCES = (
    "spring_bone.hpp",
    "spring_bone.py",
    "body_proxy.py",
    "motion.py",
    "animation.py",
    "gltf.py",
    "scene.py",
    "dance_take.py",
)


class _Joint(ct.Structure):
    _fields_ = [
        ("node", ct.c_int),
        ("center", ct.c_int),
        ("first_collider", ct.c_int),
        ("num_colliders", ct.c_int),
        ("iterations", ct.c_int),
        ("stiffness", ct.c_double),
        ("gravity_power", ct.c_double),
        ("drag", ct.c_double),
        ("hit_radius", ct.c_double),
        ("gravity_dir", ct.c_double * 3),
        ("rest_t", ct.c_double * 3),
        ("rest_q", ct.c_double * 4),
        ("rest_s", ct.c_double * 3),
        ("tail", ct.c_double * 3),
    ]


class _Collider(ct.Structure):
    _fields_ = [
        ("node", ct.c_int),
        ("capsule", ct.c_int),
        ("radius", ct.c_double),
        ("offset", ct.c_double * 3),
        ("tail", ct.c_double * 3),
    ]


class _Sim(ct.Structure):
    _fields_ = [
        ("n_nodes", ct.c_int),
        ("n_drivers", ct.c_int),
        ("n_joints", ct.c_int),
        ("n_colliders", ct.c_int),
        ("substeps", ct.c_int),
        ("channels", ct.c_int),
        ("fps", ct.c_double),
        ("parent", ct.c_void_p),
        ("driver", ct.c_void_p),
        ("joint_of", ct.c_void_p),
        ("rest_local", ct.c_void_p),
        ("joints", ct.POINTER(_Joint)),
        ("colliders", ct.POINTER(_Collider)),
        ("collider_ids", ct.c_void_p),
    ]


_API = None
_IMPLEMENTATION = None


def _api():
    global _API
    if _API is None:
        lib = _get_lib()
        lib.spring_physics_version.restype = ct.c_int
        if lib.spring_physics_version() != 5:
            raise ValueError("SpringBoneのライブラリ版が一致しません。makeを実行してください")
        lib.spring_state_size.argtypes = [ct.POINTER(_Sim)]
        lib.spring_state_size.restype = ct.c_int
        lib.spring_init.argtypes = [ct.POINTER(_Sim), ct.c_void_p, ct.c_void_p]
        lib.spring_init.restype = ct.c_int
        lib.spring_advance.argtypes = [
            ct.POINTER(_Sim),
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
        ]
        lib.spring_advance.restype = ct.c_int
        _API = lib
    return _API


def implementation():
    """物理実装版。積分コアの版番号と、結果を左右するソースの内容から決める。"""
    global _IMPLEMENTATION
    if _IMPLEMENTATION is None:
        root = Path(__file__).parent
        _IMPLEMENTATION = fingerprint(
            [
                FORMAT,
                _api().spring_physics_version(),
                platform.system(),
                platform.machine(),
                hashlib.sha256((root / "libraster.so").read_bytes()).hexdigest(),
                [
                    (name, hashlib.sha256((root / name).read_bytes()).hexdigest())
                    for name in SOURCES
                ],
            ]
        )
    return _IMPLEMENTATION


def options(spec, fps):
    """シーン・テイクの指定を既定値で埋め、範囲を確かめる。"""
    given = {} if spec is True else spec
    if not isinstance(given, dict) or set(given) - (set(LIMITS) | {"resetFrames", "bodyColliders"}):
        raise ValueError("SpringBoneの指定項目が不正です")
    body = given.get("bodyColliders")
    if "bodyColliders" in given:
        allowed_body = {
            "springs",
            "legRadiusRatio",
            "hipRadiusRatio",
            "upperBody",
            "armRadiusScale",
            "torsoRadiusScale",
            "headRadiusScale",
        }
        if not isinstance(body, dict) or set(body) - allowed_body:
            raise ValueError("bodyColliders の指定項目が不正です")
        names = body.get("springs")
        if (not isinstance(names, list) or not names or
                any(not isinstance(name, str) or not name for name in names) or
                len(names) != len(set(names))):
            raise ValueError("bodyColliders.springs には対象の揺れ物名を一意に指定してください")
        for name in ("legRadiusRatio", "hipRadiusRatio"):
            if name in body and (type(body[name]) not in (int, float) or not 0 < body[name] <= 1):
                raise ValueError(f"bodyColliders.{name} は0より大きく1以下の比率です")
        if "upperBody" in body and type(body["upperBody"]) is not bool:
            raise ValueError("bodyColliders.upperBody は真偽値で指定してください")
        for name in ("armRadiusScale", "torsoRadiusScale", "headRadiusScale"):
            if name in body and (type(body[name]) not in (int, float) or not 0 < body[name] <= 1.5):
                raise ValueError(f"bodyColliders.{name} は0より大きく1.5以下の倍率です")
    result = {
        "substeps": min(LIMITS["substeps"][1], max(1, math.floor(REFERENCE_HZ / fps + 0.5))),
        "prerollFrames": 60,
    } | given
    for name, (low, high) in LIMITS.items():
        if type(result[name]) is not int or not low <= result[name] <= high:
            raise ValueError(f"{name} は {low}〜{high} の整数で指定してください")
    if body and "substeps" not in given:
        result["substeps"] = max(4, result["substeps"])
    resets = result.get("resetFrames", [])
    if not isinstance(resets, list) or any(type(f) is not int or f < 1 for f in resets) or resets != sorted(set(resets)):
        raise ValueError("resetFrames は1以上のフレーム番号を昇順で指定してください")
    return result


def bake_key(model_hash, spec, fps, frames, motion):
    """成果物のアドレス。カメラ・照明・解像度など描画側の入力は含めない。"""
    return fingerprint(
        ["spring-bone-bake", implementation(), model_hash, spec, fps, frames, motion]
    )


def _vector(value, default):
    if value is None:
        return np.array(default, dtype=float)
    if isinstance(value, dict):
        # VRM 0.x はUnityの左手系で書かれているため、glTFの右手系へZを反転する。
        return np.array(
            [value.get("x", 0), value.get("y", 0), -value.get("z", 0)], dtype=float
        )
    return np.array(value, dtype=float)


def _link(node, tail, spec, colliders, center, legacy, group):
    gravity = _vector(spec.get("gravityDir"), [0, -1, 0])
    size = np.linalg.norm(gravity)
    return {
        "node": node,
        "tail": tail,
        "group": group,
        "stiffness": float(spec.get("stiffiness" if legacy else "stiffness", 1.0)),
        "gravityPower": float(spec.get("gravityPower", 0.0)),
        "gravityDir": gravity / size if size > 1e-12 else gravity,
        "dragForce": float(spec.get("dragForce", 0.5)),
        "hitRadius": float(spec.get("hitRadius", 0.0)),
        "colliders": colliders,
        "center": center,
    }


def _vrm1(ext):
    colliders = []
    for item in ext.get("colliders", []):
        # 拡張コライダ(VRMC_springBone_extended_collider)は、仕様が必須とする
        # 球・カプセルの代替形状で衝突させる。
        shape = item["shape"]
        kind = "capsule" if "capsule" in shape else "sphere"
        if kind not in shape:
            raise ValueError("SpringBoneコライダは球またはカプセルです")
        data = shape[kind]
        colliders.append(
            {
                "node": item["node"],
                "capsule": kind == "capsule",
                "radius": float(data.get("radius", 0.0)),
                "offset": _vector(data.get("offset"), [0, 0, 0]),
                "tail": _vector(data.get("tail"), [0, 0, 0]),
            }
        )
    groups = [g["colliders"] for g in ext.get("colliderGroups", [])]
    links = []
    for spring in ext.get("springs", []):
        ids = list(
            dict.fromkeys(c for g in spring.get("colliderGroups", []) for c in groups[g])
        )
        joints = spring["joints"]
        for joint, tail in zip(joints, joints[1:]):
            links.append(
                _link(
                    joint["node"],
                    ("node", tail["node"]),
                    joint,
                    ids,
                    spring.get("center"),
                    False,
                    spring.get("name", ""),
                )
            )
    return links, colliders


def _vrm0(doc, ext):
    colliders = []
    groups = []
    for group in ext.get("colliderGroups", []):
        ids = []
        for item in group.get("colliders", []):
            ids.append(len(colliders))
            colliders.append(
                {
                    "node": group["node"],
                    "capsule": False,
                    "radius": float(item.get("radius", 0.0)),
                    "offset": _vector(item.get("offset", {}), None),
                    "tail": np.zeros(3),
                }
            )
        groups.append(ids)
    links = []
    nodes = doc["nodes"]
    for group in ext.get("boneGroups", []):
        ids = list(
            dict.fromkeys(c for g in group.get("colliderGroups", []) for c in groups[g])
        )
        center = group.get("center")
        center = None if center is None or center < 0 else center
        pending = list(reversed(group.get("bones", [])))
        while pending:
            node = pending.pop()
            children = nodes[node].get("children", [])
            pending.extend(reversed(children))
            if children:
                tail = ("node", children[0])
            else:
                offset = np.array(nodes[node].get("translation", [0, 0, 0]), float)
                size = np.linalg.norm(offset)
                if size < 1e-12:
                    continue
                tail = ("local", offset / size * LEAF_TAIL)
            links.append(_link(node, tail, group, ids, center, True, group.get("comment", "")))
    return links, colliders


def definition(doc):
    """VRM 1.0 と 0.x の拡張を同じ形（関節リンクとコライダ）にそろえる。"""
    ext = doc.get("extensions", {})
    if "VRMC_springBone" in ext:
        return _vrm1(ext["VRMC_springBone"])
    legacy = ext.get("VRM", {}).get("secondaryAnimation")
    if legacy:
        return _vrm0(doc, legacy)
    return [], []


def body_capsules(model, spec):
    """レスト姿勢の左右脚と腰幅から、各ボーンに追従するカプセルを構築する。"""
    extensions = model.doc.get("extensions", {})
    humanoid = extensions.get("VRMC_vrm", {}).get("humanoid", {}).get("humanBones", {})
    if not humanoid:
        humanoid = {b["bone"]: b for b in extensions.get("VRM", {}).get("humanoid", {}).get("humanBones", [])}

    def capsule(owner, start, end, ratio):
        try:
            node = humanoid[owner]["node"]
            world = model.world[node]
            a, b = [np.linalg.solve(world, model.world[humanoid[k]["node"]][:, 3])[:3]
                    for k in (start, end)]
        except KeyError as exc:
            raise ValueError(f"脚・腰カプセルに必要なボーンがありません: {exc}") from exc
        # 軸長と半径は配置ノードのローカル単位。実行時に姿勢・縮尺を適用する。
        radius = float(np.linalg.norm(b - a)) * ratio
        if not radius > 0 or not np.isfinite(radius):
            raise ValueError(f"脚・腰カプセルの長さが不正です: {start}, {end}")
        return {"node": node, "capsule": True, "offset": a, "tail": b, "radius": radius}

    result = [capsule("hips", "leftUpperLeg", "rightUpperLeg", spec.get("hipRadiusRatio", 0.32))]
    for side in ("left", "right"):
        for start, end in (("UpperLeg", "LowerLeg"), ("LowerLeg", "Foot")):
            bone = side + start
            result.append(capsule(bone, bone, side + end, spec.get("legRadiusRatio", 0.13)))
    if spec.get("upperBody"):
        from body_proxy import spring_upper_body_colliders

        result.extend(spring_upper_body_colliders(model, spec))
    return result


class Rig:
    """モデルのSpringBone定義を、積分コアと描画時の姿勢合成が使う配列にする。"""

    def __init__(self, model, body=None):
        self.channels = 7 if body else 4
        links, colliders = definition(model.doc)
        if body:
            names = set(body["springs"])
            missing = names.difference(link["group"] for link in links)
            if missing:
                raise ValueError(f"bodyColliders.springs に未知の名前があります: {sorted(missing)}")
            capsules = body_capsules(model, body)
            ids = list(range(len(colliders), len(colliders) + len(capsules)))
            colliders.extend(capsules)
            for link in links:
                if link["group"] in names:
                    link["colliders"] = link["colliders"] + ids
                    link["body"] = True
        unique = {}
        for link in links:
            unique.setdefault(link["node"], link)
        if not unique:
            raise ValueError("モデルにSpringBoneの関節がありません")
        nodes = model.doc["nodes"]
        order = list(model.world)
        parent = {c: i for i in order for c in nodes[i].get("children", [])}
        used = [c for link in unique.values() for c in link["colliders"]]
        inputs = (
            set(unique)
            | {link["center"] for link in unique.values() if link["center"] is not None}
            | {colliders[c]["node"] for c in used}
        )
        referenced = inputs | {
            link["tail"][1] for link in unique.values() if link["tail"][0] == "node"
        }
        if not referenced <= set(order):
            raise ValueError("SpringBoneがシーン階層にないノードを参照しています")
        # 関節とその子孫は積分結果で動く。それ以外は入力モーションがそのまま決める。
        affected = set()
        for i in order:
            if i in unique or parent.get(i) in affected:
                affected.add(i)
        needed = set()

        def need(i):
            if i in needed:
                return
            needed.add(i)
            if i in affected:
                need(parent.get(i, -1))

        # 鎖の末端は静止時の長さを測るだけなら毎コマの入力に含めない。
        for i in inputs:
            need(i)
        # -1 はモデル全体の配置（ルートの親）を表す。
        # 物理で動く親、基準点、コライダを使用側より先に解く。
        # 循環参照がある場合は親子順を優先し、未解決の参照にはサブステップの初期姿勢を使う。
        parents = {n: {parent.get(n, -1)} if n in affected else set() for n in needed}
        refs = {n: set() for n in needed}
        for n, link in unique.items():
            refs[n].update(colliders[c]["node"] for c in link["colliders"])
            if link["center"] is not None:
                refs[n].add(link["center"])
            refs[n].discard(n)
        sim_nodes = []
        pending = set(needed)
        while pending:
            ready = sorted(n for n in pending if parents[n].isdisjoint(pending))
            if not ready:
                raise ValueError("SpringBoneの親子階層が循環しています")
            n = next((n for n in ready if refs[n].isdisjoint(pending)), ready[0])
            sim_nodes.append(n)
            pending.remove(n)
        index = {n: k for k, n in enumerate(sim_nodes)}
        self.drivers = [n for n in sim_nodes if n not in unique]
        self.driver_parents = [parent[n] if n in affected else None for n in self.drivers]
        driver_index = {n: k for k, n in enumerate(self.drivers)}
        self.joints = [n for n in sim_nodes if n in unique]
        count = len(sim_nodes)
        self._parent = np.full(count, -1, np.int32)
        self._driver = np.full(count, -1, np.int32)
        self._joint_of = np.full(count, -1, np.int32)
        self._rest = np.zeros((count, 16))
        for k, n in enumerate(sim_nodes):
            self._driver[k] = driver_index.get(n, -1)
            if n in affected:
                self._parent[k] = index[parent.get(n, -1)]
                self._rest[k] = local_matrix(nodes[n]).ravel()
        self._colliders = (_Collider * max(1, len(used)))()
        slot = {}
        for c in dict.fromkeys(used):
            item = colliders[c]
            slot[c] = len(slot)
            target = self._colliders[slot[c]]
            target.node = index[item["node"]]
            target.capsule = int(item["capsule"])
            target.radius = item["radius"]
            target.offset[:] = item["offset"]
            target.tail[:] = item["tail"]
        self._n_colliders = len(slot)
        self._joints = (_Joint * len(self.joints))()
        ids = []
        self.rest = {}
        for j, n in enumerate(self.joints):
            link = unique[n]
            node = nodes[n]
            if "matrix" in node:
                raise ValueError("matrix指定のノードはSpringBoneの関節にできません")
            rotation = np.array(node.get("rotation", [0, 0, 0, 1]), float)
            size = np.linalg.norm(rotation)
            if size < 1e-10:
                raise ValueError("SpringBone関節の既定回転がゼロです")
            rotation /= size
            translation = np.array(node.get("translation", [0, 0, 0]), float)
            scale = np.array(node.get("scale", [1, 1, 1]), float)
            self.rest[n] = (translation, scale)
            if link["tail"][0] == "node":
                tail = link["tail"][1]
                step = tail
                while step is not None and step != n:
                    step = parent.get(step)
                if step is None:
                    raise ValueError("SpringBoneの関節は鎖の順に子孫である必要があります")
                tail = np.linalg.solve(model.world[n], model.world[tail])[:3, 3]
            else:
                tail = link["tail"][1]
            self._joint_of[index[n]] = j
            target = self._joints[j]
            target.node = index[n]
            target.center = -1 if link["center"] is None else index[link["center"]]
            target.iterations = 4 if link.get("body") else 1
            target.first_collider = len(ids)
            target.num_colliders = len(link["colliders"])
            ids.extend(slot[c] for c in link["colliders"])
            target.stiffness = link["stiffness"]
            target.gravity_power = link["gravityPower"]
            target.drag = link["dragForce"]
            target.hit_radius = link["hitRadius"]
            target.gravity_dir[:] = link["gravityDir"]
            target.rest_t[:] = translation
            target.rest_q[:] = rotation
            target.rest_s[:] = scale
            target.tail[:] = tail
        self._ids = np.array(ids or [0], np.int32)
        joint_index = {n: j for j, n in enumerate(self.joints)}
        self.rest_local = {i: local_matrix(nodes[i]) for i in order if i in affected}
        # 描画時に姿勢を組み直す順（親が先）。関節でない子孫は入力の相対姿勢を保つ。
        self.affected = [
            (i, parent.get(i), joint_index.get(i)) for i in order if i in affected
        ]

    def simulation(self, fps, substeps):
        sim = _Sim()
        sim.n_nodes = len(self._parent)
        sim.n_drivers = len(self.drivers)
        sim.n_joints = len(self.joints)
        sim.n_colliders = self._n_colliders
        sim.substeps = substeps
        sim.channels = self.channels
        sim.fps = fps
        sim.parent = self._parent.ctypes.data
        sim.driver = self._driver.ctypes.data
        sim.joint_of = self._joint_of.ctypes.data
        sim.rest_local = self._rest.ctypes.data
        sim.joints = self._joints
        sim.colliders = self._colliders
        sim.collider_ids = self._ids.ctypes.data
        return sim

    def driver_matrices(self, placement, worlds):
        return np.array([
            np.linalg.solve(worlds[p], worlds[n]) if p is not None
            else placement if n < 0 else placement @ worlds[n]
            for n, p in zip(self.drivers, self.driver_parents)
        ])


def _check(status):
    if status:
        raise ValueError(
            {
                1: "SpringBoneの積分入力が不正です",
                2: "SpringBoneの基準ノードの行列を反転できません",
                3: "SpringBoneの積分が有限値に収まりませんでした",
            }.get(status, "SpringBoneの積分に失敗しました")
        )


def pack(header, *arrays):
    """ヘッダーJSONと配列を並べ、末尾にSHA-256を付ける。時刻など実行ごとに変わる値は入れない。"""
    head = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    head += b" " * (-(len(MAGIC) + 8 + len(head)) % 8)
    body = b"".join(
        [MAGIC, struct.pack("<II", FORMAT, len(head)), head, *(a.tobytes() for a in arrays)]
    )
    return body + hashlib.sha256(body).digest()


def unpack(data):
    start = len(MAGIC) + 8
    if len(data) < start + 32 or data[: len(MAGIC)] != MAGIC:
        return None
    version, length = struct.unpack_from("<II", data, len(MAGIC))
    body = len(data) - 32
    if (
        version != FORMAT
        or start + length > body
        or hashlib.sha256(memoryview(data)[:body]).digest() != data[body:]
    ):
        return None
    try:
        header = json.loads(data[start : start + length])
    except ValueError:
        return None
    return header, memoryview(data)[start + length : body]


def publish(path, data):
    """同じフォルダの一時ファイルへ書き切ってから置き換える。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def _read(path):
    try:
        return unpack(path.read_bytes())
    except OSError:
        return None


class Bake:
    """1体・1テイクぶんのSpringBone。キーは入力だけで決まり、成果物は使うときに読む。"""

    def __init__(self, model, key, spec, fps, frames, store):
        self.rig = Rig(model, spec.get("bodyColliders"))
        self.key, self.spec = key, spec
        self.fps, self.frames = fps, frames
        self.resets = tuple(spec.get("resetFrames", ()))
        if self.resets and self.resets[-1] >= frames:
            raise ValueError("SpringBoneのリセットが尺の外です")
        self.path = Path(store) / f"{key}.sbake"
        self.partial = Path(store) / f"{key}.partial"
        self._rotations = None
        self._lock = threading.Lock()

    def _header(self, **extra):
        return {
            "key": self.key,
            "frames": self.frames,
            "fps": self.fps,
            "joints": self.rig.joints,
            **self.spec,
            **extra,
        }

    def _load(self):
        loaded = _read(self.path)
        size = self.frames * len(self.rig.joints) * self.rig.channels * 4
        if loaded is None or loaded[0] != self._header() or len(loaded[1]) != size:
            return None
        return np.frombuffer(loaded[1], "<f4").reshape(self.frames, -1, self.rig.channels)

    def _pose_data(self):
        if self._rotations is None:
            with self._lock:
                if self._rotations is None:
                    rotations = self._load()
                    if rotations is None:
                        raise ValueError(
                            "SpringBoneのベイクがありません。先に `cpu-render bake` を"
                            f"実行してください: {self.path}"
                        )
                    self._rotations = rotations
        return self._rotations

    def rotations(self):
        return self._pose_data()[:, :, :4]

    def pose_sample(self, frame):
        """整数姿勢を保持し、サブフレームはカットを越えず最短弧で補間する。"""
        first = int(frame)
        if not 0 <= frame < self.frames:
            raise ValueError("SpringBoneの評価時刻が尺の外です")
        values = self._pose_data()
        fraction = frame - first
        second = min(first + 1, self.frames - 1)
        if not fraction or second == first or second in self.resets:
            return values[first]
        a, b = values[first], values[second]
        quat = np.array([slerp(x[:4], y[:4], fraction) for x, y in zip(a, b)])
        if self.rig.channels == 4:
            return quat
        return np.column_stack((quat, a[:, 4:] + fraction * (b[:, 4:] - a[:, 4:])))

    def sample(self, frame):
        return self.pose_sample(frame)[:, :4]

    def apply(self, frame, worlds):
        """入力モーションの姿勢に、ベイク済みの関節回転を重ねる。"""
        pose = self.pose_sample(frame).astype(np.float64)
        rotations = pose[:, :4]
        rotations /= np.linalg.norm(rotations, axis=1, keepdims=True)
        posed = dict(worlds)
        for node, parent, joint in self.rig.affected:
            if joint is not None:
                translation, scale = self.rig.rest[node]
                if self.rig.channels == 7:
                    translation = translation + pose[joint, 4:]
                local = local_matrix(
                    {
                        "translation": translation,
                        "rotation": rotations[joint],
                        "scale": scale,
                    }
                )
            else:
                try:
                    local = np.linalg.solve(worlds[parent], worlds[node])
                except np.linalg.LinAlgError:
                    local = self.rig.rest_local[node]
            posed[node] = local if parent is None else posed[parent] @ local
        return posed

    def _resume(self, state_size):
        loaded = _read(self.partial)
        if loaded is None:
            return None
        header, payload = loaded
        done = header.get("done")
        if (
            type(done) is not int
            or not 0 < done < self.frames
            or header != self._header(done=done)
            or len(payload) != state_size * 8 + done * len(self.rig.joints) * self.rig.channels * 4
        ):
            return None
        state = np.frombuffer(payload[: state_size * 8], "<f8").copy()
        rotations = np.frombuffer(payload[state_size * 8 :], "<f4")
        return state, done, rotations.reshape(done, -1, self.rig.channels)

    def bake_in_memory(self, sample):
        """ディスクへ書き出さず、preroll + resetFrames を含めて bake() と同一の計算をメモリ上で完結させる。"""
        began = time.perf_counter()
        api = _api()
        sim = self.rig.simulation(self.fps, self.spec["substeps"])
        joints = len(self.rig.joints)

        def drivers(frame):
            return self.rig.driver_matrices(*sample(frame))

        def advance(previous, block, count, hold, out):
            _check(
                api.spring_advance(
                    ct.byref(sim),
                    state.ctypes.data,
                    previous.ctypes.data,
                    block.ctypes.data,
                    count,
                    hold,
                    None if out is None else out.ctypes.data,
                )
            )

        rotations = np.zeros((self.frames, joints, self.rig.channels), "<f4")
        state = np.zeros(api.spring_state_size(ct.byref(sim)))

        def reset(driver):
            _check(api.spring_init(ct.byref(sim), driver.ctypes.data, state.ctypes.data))
            advance(driver, driver, self.spec["prerollFrames"], 1, None)

        done = 0
        previous = np.ascontiguousarray(drivers(0))
        reset(previous)
        max_block = 1000
        while done < self.frames:
            boundary = next((f for f in self.resets if f > done), self.frames)
            count = min(boundary - done, max_block)
            block = np.ascontiguousarray([drivers(f) for f in range(done, done + count)])
            if done in self.resets:
                previous = np.ascontiguousarray(block[0])
                reset(previous)
            out = rotations[done : done + count]
            advance(previous, block, count, 0, out)
            previous = np.ascontiguousarray(block[-1])
            done += count
        with self._lock:
            self._rotations = rotations
        return {
            "key": self.key,
            "frames": self.frames,
            "joints": joints,
            "status": "in_memory",
            "seconds": round(time.perf_counter() - began, 3),
        }

    def bake(self, sample, *, checkpoint_frames=1000, max_frames=None):
        """sample(frame) -> (配置行列, ノード行列) を先頭から順に積分する。

        途中経過は checkpoint_frames ごとに保存し、次回はそこから続ける。
        """
        began = time.perf_counter()
        report = {
            "key": self.key,
            "path": str(self.path),
            "frames": self.frames,
            "joints": len(self.rig.joints),
        }

        def finish(status, done):
            return report | {
                "status": status,
                "frames_done": done,
                "seconds": round(time.perf_counter() - began, 3),
            }

        if checkpoint_frames < 1 or (max_frames is not None and max_frames < 1):
            raise ValueError("チェックポイント間隔と上限コマ数は1以上です")
        if self._load() is not None:
            return finish("reused", self.frames)
        api = _api()
        sim = self.rig.simulation(self.fps, self.spec["substeps"])
        joints = len(self.rig.joints)

        def drivers(frame):
            return self.rig.driver_matrices(*sample(frame))

        def advance(previous, block, count, hold, out):
            _check(
                api.spring_advance(
                    ct.byref(sim),
                    state.ctypes.data,
                    previous.ctypes.data,
                    block.ctypes.data,
                    count,
                    hold,
                    None if out is None else out.ctypes.data,
                )
            )

        rotations = np.zeros((self.frames, joints, self.rig.channels), "<f4")
        def reset(driver):
            _check(api.spring_init(ct.byref(sim), driver.ctypes.data, state.ctypes.data))
            advance(driver, driver, self.spec["prerollFrames"], 1, None)

        resumed = self._resume(api.spring_state_size(ct.byref(sim)))
        if resumed is not None:
            state, done, rotations[:done] = resumed
            previous = np.ascontiguousarray(drivers(done - 1))
        else:
            done = 0
            previous = np.ascontiguousarray(drivers(0))
            state = np.zeros(api.spring_state_size(ct.byref(sim)))
            reset(previous)
        budget = self.frames if max_frames is None else max_frames
        while done < self.frames and budget > 0:
            boundary = next((f for f in self.resets if f > done), self.frames)
            count = min(checkpoint_frames, boundary - done, budget)
            block = np.ascontiguousarray(
                [drivers(f) for f in range(done, done + count)]
            )
            if done in self.resets:
                previous = np.ascontiguousarray(block[0])
                reset(previous)
            out = rotations[done : done + count]
            advance(previous, block, count, 0, out)
            previous = np.ascontiguousarray(block[-1])
            done += count
            budget -= count
            if done < self.frames:
                publish(
                    self.partial,
                    pack(self._header(done=done), state, rotations[:done]),
                )
        if done < self.frames:
            return finish("partial", done)
        publish(self.path, pack(self._header(), rotations))
        self.partial.unlink(missing_ok=True)
        return finish("resumed" if resumed is not None else "baked", done)
