"""複数人の配置と水平回避をフレーム番号だけから決める。"""
import hashlib
from pathlib import Path

import numpy as np

from animation import unit
from gltf import local_matrix
from scene_io import require


def motion_signature(scene, key):
    """回避の相手とその祖先の運動・表示状態も物理ベイクの入力に含める。"""
    spec = scene.doc.get("formation")
    if spec is None:
        return None
    current = key
    while current not in spec["members"]:
        current = scene.nodes[current].get("parent")
        if current is None:
            return None
    owner = current
    involved = set()
    for member in spec["members"]:
        current = member
        while current is not None and current in scene.nodes:
            involved.add(current)
            current = scene.nodes[current].get("parent")
    sources = {name: {field: scene.nodes[name][field] for field in ("translation", "rotation", "scale", "visible")
                      if field in scene.nodes[name]} for name in sorted(involved)}
    tracks = []
    if scene.timeline:
        for name in sorted(involved):
            for path, channel in scene.timeline.groups.get(("transform", name), ()):
                tracks.append([name, path, channel.signature()])
    # 物理入力の位置は回避アルゴリズムでも変わる。非対象ノードの既存キーは保つ。
    implementation = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return [implementation, owner, spec, sources, tracks]


class Formation:
    def __init__(self, scene):
        from scene import Values

        self.scene = scene
        self.spec = scene.doc["formation"]
        self.members = self.spec["members"]
        self.names = sorted(self.members)
        self.positions = {}
        self.owners = {}
        for name in self.names:
            require(name in scene.node_models, "$.formation.members." + name,
                    "フォーメーションにはモデルノードを指定してください")
            self.positions[name] = Values(self.members[name], {"position": [0, 0, 0]},
                                          "$.formation.members." + name, scene.frames)
            parent = scene.nodes[name].get("parent")
            while parent is not None:
                require(parent not in self.members, "$.formation.members",
                        "メンバー同士を親子にできません")
                parent = scene.nodes[parent].get("parent")
            look = self.members[name].get("lookAt")
            if look is not None:
                require("lookAt" not in scene.nodes[name], "$.formation.members." + name,
                        "ノードのlookAtと同時には指定できません")
                scene.bind_expressions(name, {"lookAt": {"target": "camera"}},
                                       "$.formation.members." + name)
                if look != "camera":
                    target = look["node"]
                    require(target in scene.nodes and target != name, "$.formation.members." + name + ".lookAt",
                            "注視する別ノードを指定してください")
                    bone = look.get("bone")
                    require(bone is None or (target in scene.node_models and bone in scene.bones(scene.node_models[target])),
                            "$.formation.members." + name + ".lookAt.bone", "注視先のボーンが存在しません")
                    scene.look_targets[name] = (target, bone)
        for name in scene.nodes:
            current = name
            while current is not None:
                if current in self.members:
                    self.owners[name] = current
                    break
                current = scene.nodes[current].get("parent")

    def apply(self, frame, transforms, visible):
        positions = np.array([transforms[name][:3, 3] + self.positions[name].at(frame)["position"]
                              for name in self.names])
        avoidance = self.spec.get("avoidance", {})
        if avoidance is not False:
            center = min(float(frame), self.scene.frames-1.)
            low, high = max(0., center-.5), min(self.scene.frames-1., center+.5)
            velocities = self.desired(high) - self.desired(low)
            radius = np.array([self.members[name].get("radius", avoidance.get("radius", .45)) for name in self.names])
            pairs = [(i, j) for i in range(len(self.names)) for j in range(i + 1, len(self.names))
                     if visible[self.names[i]] and visible[self.names[j]]]
            for _ in range(avoidance.get("iterations", 32)):
                maximum = 0.
                for i, j in pairs:
                    delta = positions[j, [0, 2]] - positions[i, [0, 2]]
                    length = float(np.linalg.norm(delta))
                    overlap = radius[i] + radius[j] - length
                    maximum = max(maximum, overlap)
                    if overlap > 0:
                        velocity = velocities[j, [0, 2]] - velocities[i, [0, 2]]
                        speed = float(np.linalg.norm(velocity))
                        # 交差軌道では進行方向に直交して譲り、中心を越えた瞬間の左右反転を防ぐ。
                        side = np.array([-velocity[1], velocity[0]]) / speed if speed > 1e-12 else np.array([1., 0.])
                        axis = delta + side * overlap
                        norm = float(np.linalg.norm(axis))
                        axis = axis / norm if norm > 1e-12 else side
                        correction = axis * (overlap * .5 + 1e-9)
                        positions[i, [0, 2]] -= correction
                        positions[j, [0, 2]] += correction
                if maximum < 1e-7:
                    break
        corrections = {name: positions[i] - transforms[name][:3, 3] for i, name in enumerate(self.names)}
        result = dict(transforms)
        for name, owner in self.owners.items():
            result[name] = transforms[name].copy()
            result[name][:3, 3] += corrections[owner]
        return result

    def desired(self, frame):
        transforms = {}
        for name in self.scene.order:
            values = self.scene.evaluated(("transform", name), self.scene.transforms[name].at(frame), frame)
            if self.scene.timeline and any(path[0] == "rotation" for path, _ in self.scene.timeline.groups.get(("transform", name), ())):
                values = values | {"rotation": unit(np.asarray(values["rotation"], dtype=float))}
            world = local_matrix(values)
            parent = self.scene.nodes[name].get("parent")
            transforms[name] = transforms[parent] @ world if parent is not None else world
        return np.array([transforms[name][:3, 3] + self.positions[name].at(frame)["position"] for name in self.names])

    def dependencies(self, frame):
        return [self.spec, {name: values.at(frame)["position"].tolist() for name, values in self.positions.items()}]
