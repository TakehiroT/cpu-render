"""BVHを順運動学で評価し、SophiaのVRMヒューマノイドに転送する。"""

import hashlib
import re

import numpy as np

from gltf import local_matrix


def axis_rotation(axis, angle):
    i = "XYZ".index(axis)
    j, k = (i + 1) % 3, (i + 2) % 3
    c, s = np.cos(angle), np.sin(angle)
    mat = np.eye(3)
    mat[j, j], mat[j, k], mat[k, j], mat[k, k] = c, -s, s, c
    return mat


class BVH:
    def __init__(self, path, position_mode="absolute"):
        if position_mode not in ("absolute", "offset"):
            raise ValueError("BVH位置チャンネルの方式が不正です")
        self.position_mode = position_mode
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

    def pose(self, index):
        frame = int(index)
        frac = index - frame
        if index < 0 or index > len(self.frames) - 1:
            raise ValueError("BVHの評価時刻が範囲外です")
        row = self.frames[frame]
        if frac:
            delta = self.frames[frame + 1] - row
            for _, _, _, start, channels in self.joints:
                for i, c in enumerate(channels, start):
                    if c.endswith("rotation"):
                        delta[i] = (delta[i] + 180) % 360 - 180
            row = row + frac * delta
        worlds = {}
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


class Retarget:
    def __init__(self, model, reference, mapping=None):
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
        self.calibration = {
            k: reference[name][:3, :3].T
            @ self.yaw.T
            @ align[k]
            @ model.world[self.nodes[k]][:3, :3]
            for k, name in self.mapping.items()
        }

    def pose(self, source, hip_origin):
        rotations = {
            self.nodes[k]: self.yaw @ source[name][:3, :3] @ self.calibration[k]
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
