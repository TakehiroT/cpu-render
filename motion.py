"""BVHを順運動学で評価し、VRMヒューマノイドに転送する。"""

from collections import Counter
import hashlib
import re

import numpy as np

from animation import quaternion, slerp
from gltf import local_matrix


def axis_rotation(axis, angle):
    i = "XYZ".index(axis)
    j, k = (i + 1) % 3, (i + 2) % 3
    c, s = np.cos(angle), np.sin(angle)
    mat = np.eye(3)
    mat[j, j], mat[j, k], mat[k, j], mat[k, k] = c, -s, s, c
    return mat


class BVH:
    def __init__(self, path, position_mode="absolute", *, spherical=False):
        if position_mode not in ("absolute", "offset"):
            raise ValueError("BVH位置チャンネルの方式が不正です")
        self.position_mode = position_mode
        self.spherical = spherical
        self._rotation_keys = {}
        source = path.read_bytes()
        self.source_hash = hashlib.sha256(source).hexdigest()
        hierarchy, motion = re.split(r"(?m)^\s*MOTION\s*$", source.decode(), maxsplit=1)
        tokens = iter(hierarchy.split())
        self.joints = []
        self.width = 0

        def expect(value):
            if next(tokens, None) != value:
                raise ValueError(f"BVH階層に {value} が必要です")

        def joint(parent, name):
            expect("{")
            expect("OFFSET")
            offset = np.array([float(next(tokens)) for _ in range(3)])
            expect("CHANNELS")
            channels = [next(tokens) for _ in range(int(next(tokens)))]
            if any(
                c not in {a + b for a in "XYZ" for b in ("position", "rotation")}
                for c in channels
            ):
                raise ValueError("未知のBVHチャンネルです")
            self.joints.append((parent, name, offset, self.width, channels))
            self.width += len(channels)
            for entry in tokens:
                if entry == "}":
                    return
                if entry == "JOINT":
                    joint(name, next(tokens))
                elif entry == "End":
                    expect("Site")
                    expect("{")
                    expect("OFFSET")
                    for _ in range(3):
                        float(next(tokens))
                    expect("}")
                else:
                    raise ValueError(f"未知のBVH要素 {entry}")
            raise ValueError("BVHの階層が閉じていません")

        expect("HIERARCHY")
        expect("ROOT")
        joint(None, next(tokens))
        if next(tokens, None) is not None or len({j[1] for j in self.joints}) != len(
            self.joints
        ):
            raise ValueError("BVHルートまたはボーン名が重複しています")
        lines = motion.strip().splitlines()
        count = int(lines[0].removeprefix("Frames:"))
        self.step = float(lines[1].removeprefix("Frame Time:"))
        self.frames = np.loadtxt(lines[2:], ndmin=2)
        if (
            self.frames.shape != (count, self.width)
            or not np.isfinite(self.frames).all()
            or not np.isfinite(self.step)
            or self.step <= 0
        ):
            raise ValueError("BVHのフレーム数・チャンネル数・時間が不正です")

    def bind_pose(self):
        worlds = {}
        for parent, name, offset, _, _ in self.joints:
            local = np.eye(4)
            local[:3, 3] = offset
            worlds[name] = worlds[parent] @ local if parent else local
        return worlds

    def pose(self, index):
        frame = int(index)
        frac = index - frame
        if index < 0 or index > len(self.frames) - 1:
            raise ValueError("BVHの評価時刻が範囲外です")
        if self.spherical and frac:
            return self.interpolate_pose(frame, frac)
        row = self.frames[frame]
        if frac:
            delta = self.frames[frame + 1] - row
            for _, _, _, start, channels in self.joints:
                for i, c in enumerate(channels, start):
                    if c.endswith("rotation"):
                        delta[i] = (delta[i] + 180) % 360 - 180
            row = row + frac * delta
        worlds = {}
        for parent, name, local in self.local_transforms(row):
            worlds[name] = worlds[parent] @ local if parent else local
        return worlds

    def local_transforms(self, row):
        for parent, name, offset, start, channels in self.joints:
            local = np.eye(4)
            local[:3, 3] = offset
            for c, v in zip(channels, row[start : start + len(channels)]):
                if c.endswith("rotation"):
                    local[:3, :3] = local[:3, :3] @ axis_rotation(c[0], np.deg2rad(v))
                else:
                    # このBVHプロファイルの位置チャンネルは親座標系での関節位置。
                    axis = "XYZ".index(c[0])
                    local[axis, 3] = v + (
                        offset[axis] if self.position_mode == "offset" else 0
                    )
            yield parent, name, local

    def rotation_key(self, frame):
        if frame not in self._rotation_keys:
            key = [(local[:3, 3], quaternion(local[:3, :3]))
                   for _, _, local in self.local_transforms(self.frames[frame])]
            if len(self._rotation_keys) >= 4:
                del self._rotation_keys[next(iter(self._rotation_keys))]
            self._rotation_keys[frame] = key
        return self._rotation_keys[frame]

    def interpolate_pose(self, frame, fraction):
        # 同じ姿勢に複数のオイラー角がある。整数キーの実姿勢を局所空間で補間する。
        first, second = self.rotation_key(frame), self.rotation_key(frame + 1)
        worlds = {}
        for joint, (p, a), (q, b) in zip(self.joints, first, second):
            parent, name = joint[:2]
            local = local_matrix({"translation": p + fraction * (q - p),
                                  "rotation": slerp(a, b, fraction)})
            worlds[name] = worlds[parent] @ local if parent else local
        return worlds



def align_vectors(a, b):
    if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-10:
        raise ValueError("長さゼロのボーンを方向合わせに使えません")
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    x, y, z = v
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    c = np.dot(a, b)
    if c < -1 + 1e-10:
        ortho = np.cross(a, np.eye(3)[np.argmin(abs(a))])
        ortho /= np.linalg.norm(ortho)
        return 2 * np.outer(ortho, ortho) - np.eye(3)
    return np.eye(3) + skew + skew @ skew / (1 + c)


BONES = {k.lower(): k for k in ("Hips", "Spine", "Chest", "Neck", "Head")}
CHAINS = [
    ("Shoulder", "UpperArm", "LowerArm", "Hand"),
    ("UpperLeg", "LowerLeg", "Foot", "Toes"),
]
for side, suffix in (("left", "L"), ("right", "R")):
    for chain in CHAINS:
        BONES.update({side + k: k + "_" + suffix for k in chain})


def _bone_name_key(name):
    return re.sub(r"[^a-z0-9]", "", name.rsplit(":", 1)[-1].lower())


def humanoid_mapping(names, target_bones, preset="auto"):
    """対応名が一意なボーンだけを使う。明示マップは呼び出し側で優先する。"""
    aliases = {k: [k] for k in target_bones}
    actor = {"hips": "Hip", "spine": "Waist", "chest": "Spine01",
             "upperChest": "Spine02", "neck": "NeckTwist01", "head": "Head"}
    mocap = {"hips": "Hips", "spine": "Spine", "chest": "Spine1", "upperChest": "Spine2"}
    limb = {"Shoulder": ("Clavicle", "Shoulder"), "UpperArm": ("Upperarm", "Arm"),
            "LowerArm": ("Forearm", "ForeArm"), "Hand": ("Hand", "Hand"),
            "UpperLeg": ("Thigh", "UpLeg"), "LowerLeg": ("Calf", "Leg"),
            "Foot": ("Foot", "Foot"), "Toes": ("ToeBase", "ToeBase")}
    for side, short in (("left", "L"), ("right", "R")):
        for part, (cc, other) in limb.items():
            actor[side + part] = short + "_" + cc
            mocap[side + part] = side.title() + other
        for finger, cc in (("Thumb", "Thumb"), ("Index", "Index"), ("Middle", "Mid"),
                           ("Ring", "Ring"), ("Little", "Pinky")):
            segments = ("Metacarpal", "Proximal", "Distal") if finger == "Thumb" else ("Proximal", "Intermediate", "Distal")
            for number, segment in enumerate(segments, 1):
                actor[side + finger + segment] = f"{short}_{cc}{number}"
    for key in aliases:
        if preset == "actorcore":
            aliases[key] = []
        elif key in BONES:
            aliases[key].append(BONES[key])
        if preset != "actorcore" and key in mocap:
            aliases[key].append(mocap[key])
        if key in actor:
            aliases[key].append("CC_Base_" + actor[key])
    index = {}
    for name in names:
        index.setdefault(_bone_name_key(name), []).append(name)
    mapping = {}
    for key, candidates in aliases.items():
        for alias in candidates:
            matched = index.get(_bone_name_key(alias), [])
            if len(matched) > 1:
                raise ValueError(f"ボーン {alias} が重複しています。mapping で明示してください")
            if matched:
                mapping[key] = matched[0]
                break
    return mapping


class HumanoidAnimation:
    """外部GLBのアニメーションをBVHと同じ時刻指定でリターゲットする。"""
    def __init__(self, model, name, fps):
        from animation import Animation
        self.animation = Animation(model, name)
        self.step = 1 / fps
        self.frames = range(int(np.ceil(self.animation.duration * fps)) + 1)
        self.source_hash = model.source_hash
        self.model = model
        standard = model.doc.get("extensions", {}).get("VRMC_vrm", {}).get("humanoid", {}).get("humanBones", {})
        raw = [(i, model.doc["nodes"][i].get("name")) for i in model.world]
        raw = [(i, name) for i, name in raw if name]
        # 自動対応はVRM定義を優先し、明示対応には元のノード名も提供する。
        standard_keys = {_bone_name_key(name) for name in standard}
        standard_nodes = {spec["node"] for spec in standard.values()}
        self.mapping_names = list(standard) + [
            name for i, name in raw
            if i not in standard_nodes and _bone_name_key(name) not in standard_keys
        ]
        self.names = {name: i for i, name in raw}
        self.names.update({name: spec["node"] for name, spec in standard.items()})
        self.ambiguous = {
            name for name, count in Counter(name for _, name in raw).items()
            if count > 1 and name not in standard
        }

    def validate_mapping(self, mapping):
        conflicts = self.ambiguous.intersection(mapping.values())
        if conflicts:
            raise ValueError(f"リターゲット元GLBの使用ボーン名が重複しています: {sorted(conflicts)}")
        nodes = [self.names[name] for name in mapping.values()]
        if len(set(nodes)) != len(nodes):
            raise ValueError("リターゲット元GLBの同じノードが複数ボーンに指定されています")

    def bind_pose(self):
        return {name: self.model.world[i] for name, i in self.names.items()}

    def pose(self, frame):
        worlds, _ = self.animation.at(min(self.animation.duration, frame * self.step))
        return {name: worlds[i] for name, i in self.names.items()}


def rotation_basis(matrix, *, preserve_reflection=False):
    basis = matrix[:3, :3]
    # 鏡映を常にX軸へ割り当てる。等しい特異値のSVD符号軸に依存させない。
    mirrored = np.linalg.det(basis) < 0
    if mirrored:
        basis = basis * [-1, 1, 1]
    lengths = np.linalg.norm(basis, axis=0)
    if min(lengths) < 1e-10:
        raise ValueError("縮尺ゼロのボーンには転送できません")
    normalized = basis / lengths
    if (
        np.allclose(normalized.T @ normalized, np.eye(3), atol=1e-12, rtol=0)
        and np.linalg.det(normalized) > 0
    ):
        result = normalized
    else:
        u, singular, vt = np.linalg.svd(basis)
        if min(singular) < 1e-10:
            raise ValueError("縮尺ゼロのボーンには転送できません")
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
        result = u @ vt
    return result * [-1, 1, 1] if preserve_reflection and mirrored else result


class Retarget:
    def __init__(self, model, reference, mapping=None, *, normalized=False):
        self.normalized = normalized
        self.mapping = BONES if mapping is None else mapping
        bones = model.doc["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]
        self.nodes = {key: bones[key]["node"] for key in self.mapping}
        self.parent = {
            c: i for i in model.world for c in model.doc["nodes"][i].get("children", [])
        }
        self.locals = {i: local_matrix(model.doc["nodes"][i]) for i in model.world}
        self.rest = model.world
        dst = {k: model.world[i][:3, 3] for k, i in self.nodes.items()}
        src = {k: reference[n][:3, 3] for k, n in self.mapping.items()}

        def heading(p):
            x, _, z = p["leftUpperLeg"] - p["rightUpperLeg"]
            return np.arctan2(z, x)

        def leg(p):
            return sum(
                np.linalg.norm(p[a] - p[b])
                for a, b in (
                    ("leftUpperLeg", "leftLowerLeg"),
                    ("leftLowerLeg", "leftFoot"),
                )
            )

        self.yaw = axis_rotation("Y", heading(src) - heading(dst))
        if min(leg(src), leg(dst)) < 1e-10:
            raise ValueError("脚長がゼロで縮尺を推定できません")
        self.scale = leg(dst) / leg(src)
        align = {k: np.eye(3) for k in self.mapping}
        for side in ("left", "right"):
            for first, second in (
                ("UpperArm", "LowerArm"),
                ("LowerArm", "Hand"),
                ("UpperLeg", "LowerLeg"),
                ("LowerLeg", "Foot"),
                ("Foot", "Toes"),
            ):
                a, b = side + first, side + second
                if a not in dst or b not in dst:
                    continue
                align[a] = align_vectors(dst[b] - dst[a], self.yaw @ (src[b] - src[a]))
            if side + "Hand" in align and side + "LowerArm" in align:
                align[side + "Hand"] = align[side + "LowerArm"]
        rotation = rotation_basis if normalized else lambda m: m[:3, :3]
        self.calibration = {
            k: rotation(reference[name]).T
            @ self.yaw.T
            @ align[k]
            @ model.world[self.nodes[k]][:3, :3]
            for k, name in self.mapping.items()
        }

    def pose(self, source, hip_origin):
        rotation = rotation_basis if self.normalized else lambda m: m[:3, :3]
        rotations = {
            self.nodes[k]: self.yaw @ rotation(source[name]) @ self.calibration[k]
            for k, name in self.mapping.items()
        }
        worlds = {}
        for i, local in self.locals.items():
            world = worlds[self.parent[i]] @ local if i in self.parent else local.copy()
            if i in rotations:
                world[:3, :3] = rotations[i]
            if i == self.nodes["hips"]:
                world[:3, 3] = self.rest[i][:3, 3] + self.scale * (
                    self.yaw @ (source[self.mapping["hips"]][:3, 3] - hip_origin)
                )
            worlds[i] = world
        return worlds
