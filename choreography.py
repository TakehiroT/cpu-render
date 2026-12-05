"""拍で指定した人体モーションを合成し、ランダムアクセスできる姿勢列にベイクする。"""

import hashlib
import math
import os
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator

from animation import slerp
from frame_cache import fingerprint
from gltf import Model, local_matrix
from motion import BVH, HumanoidAnimation, align_vectors, rotation_basis
from scene_io import location, read_json, require
from spring_bone import pack, publish, unpack
from timeline import BeatGrid, rational


def quaternion(basis):
    """最も大きい成分から求めることで180度付近でも桁落ちを避ける（xyzw）。"""
    d = np.diag(basis)
    trace = sum(d)
    if trace > 0:
        w = math.sqrt(1 + trace) * 0.5
        return np.array(
            [
                basis[2, 1] - basis[1, 2],
                basis[0, 2] - basis[2, 0],
                basis[1, 0] - basis[0, 1],
                4 * w * w,
            ]
        ) / (4 * w)
    i = int(np.argmax(d))
    j, k = (i + 1) % 3, (i + 2) % 3
    v = math.sqrt(max(0.0, 1 + d[i] - d[j] - d[k])) * 0.5
    q = np.empty(4)
    q[i], q[j], q[k], q[3] = (
        v,
        (basis[j, i] + basis[i, j]) / (4 * v),
        (basis[k, i] + basis[i, k]) / (4 * v),
        (basis[k, j] - basis[j, k]) / (4 * v),
    )
    return q


class Skeleton:
    def __init__(self, model):
        self.order = list(model.world)
        self.parents = {
            c: i for i in self.order for c in model.doc["nodes"][i].get("children", [])
        }
        self.bones = {
            k: v["node"]
            for k, v in model.doc["extensions"]["VRMC_vrm"]["humanoid"][
                "humanBones"
            ].items()
        }
        self.names = {i: k for k, i in self.bones.items()}
        self.rest = {i: local_matrix(model.doc["nodes"][i]) for i in self.order}
        self.joints = [i for i in self.order if i in self.names]
        # 足裏の判定点をバインド姿勢の床から骨ローカル座標へ移す。足首の高さはモデルごとに異なる。
        self.soles = {}
        for name in ("leftFoot", "leftToes", "rightFoot", "rightToes"):
            if name in self.bones:
                bind = model.world[self.bones[name]]
                point = bind[:, 3].copy()
                point[1] = 0
                self.soles[name] = np.linalg.solve(bind, point)

    def local(self, worlds, i):
        parent = self.parents.get(i)
        return (
            worlds[i] if parent is None else np.linalg.solve(worlds[parent], worlds[i])
        )

    def blend(self, a, b, weights):
        result = {}
        for i in self.order:
            parent = self.parents.get(i)
            name = self.names.get(i)
            if name is None:
                local = self.rest[i]
            else:
                weight = weights(name)
                if weight == 0 or weight == 1:
                    local = self.local(b if weight else a, i)
                else:
                    first, second = self.local(a, i), self.local(b, i)
                    q = slerp(
                        quaternion(rotation_basis(first)),
                        quaternion(rotation_basis(second)),
                        weight,
                    )
                    local = local_matrix(
                        {
                            "rotation": q,
                            "translation": (1 - weight) * first[:3, 3]
                            + weight * second[:3, 3],
                            "scale": (1 - weight)
                            * np.linalg.norm(first[:3, :3], axis=0)
                            + weight * np.linalg.norm(second[:3, :3], axis=0),
                        }
                    )
            result[i] = local if parent is None else result[parent] @ local
        return result

    def rotate_branch(self, worlds, joint, rotation):
        pivot = worlds[joint][:3, 3]
        change = np.eye(4)
        change[:3, :3], change[:3, 3] = rotation, pivot - rotation @ pivot
        affected = {joint}
        for i in self.order:
            if i == joint or self.parents.get(i) in affected:
                worlds[i] = change @ worlds[i]
                affected.add(i)

    def plant(self, worlds, side, ankle, orientation):
        hip, knee, foot = [
            self.bones[side + k] for k in ("UpperLeg", "LowerLeg", "Foot")
        ]
        a, b, c = [worlds[i][:3, 3].copy() for i in (hip, knee, foot)]
        upper, lower = np.linalg.norm(b - a), np.linalg.norm(c - b)
        distance = np.linalg.norm(ankle - a)
        if min(upper, lower, distance) < 1e-8:
            return False
        axis = (ankle - a) / distance
        if distance > upper + lower + 1e-6 or distance < abs(upper - lower) - 1e-6:
            return False
        bend = (b - a) - axis * np.dot(b - a, axis)
        if np.linalg.norm(bend) < 1e-8:
            bend = np.eye(3)[np.argmin(abs(axis))]
            bend -= axis * np.dot(bend, axis)
        along = (upper**2 - lower**2 + distance**2) / (2 * distance)
        target = (
            a
            + along * axis
            + math.sqrt(max(0.0, upper**2 - along**2)) * bend / np.linalg.norm(bend)
        )
        self.rotate_branch(worlds, hip, align_vectors(b - a, target - a))
        self.rotate_branch(
            worlds, knee, align_vectors(worlds[foot][:3, 3] - target, ankle - target)
        )
        self.rotate_branch(worlds, foot, orientation @ rotation_basis(worlds[foot]).T)
        return True


def upper_weight(name):
    if name == "hips" or name.endswith(("Leg", "Foot", "Toes")):
        return 0.0
    return {"spine": 0.3, "chest": 0.7}.get(name, 1.0)


class Choreography:
    def __init__(self, scene, key, filename, motion_clip):
        path = scene.asset(filename, f"$.nodes.{key}.choreo")
        source_bytes = path.read_bytes()
        require(
            hashlib.sha256(source_bytes).hexdigest() == scene.hashes[filename],
            filename,
            "読み込み中に振付が更新されました",
        )
        self.doc = read_json(path, source_bytes)
        schema = read_json(Path(__file__).with_name("choreo.schema.json"))
        err = next(Draft202012Validator(schema).iter_errors(self.doc), None)
        require(err is None, err.json_path if err else "$", err.message if err else "")
        self.frames, self.fps = scene.frames, scene.fps
        self.skeleton = Skeleton(scene.node_models[key])
        self.grid = scene.timeline.grid if scene.timeline else BeatGrid({}, self.fps)
        self.sources = {}
        hashes = {}
        model = scene.node_models[key]
        for name, spec in self.doc["sources"].items():
            with location(f"$.sources.{name}"):
                rel = os.path.relpath(path.parent / spec["file"], scene.path.parent)
                asset = scene.asset(rel, f"$.sources.{name}.file")
                if spec.get("animation"):
                    source = HumanoidAnimation(
                        Model(asset), spec["animation"], self.fps
                    )
                else:
                    source = BVH(asset, spec.get("positionMode", "absolute"))
                require(
                    source.source_hash == scene.hashes[rel],
                    f"$.sources.{name}",
                    "読み込み中に素材が更新されました",
                )
                self.sources[name] = motion_clip(
                    model, {"preset": "auto", **spec, "ground": False}, source
                )
                hashes[name] = source.source_hash
        self.tracks = {}
        for kind in ("base", "upper"):
            segments = []
            for j, entry in enumerate(self.doc.get(kind, [])):
                label = f"$.{kind}[{j}]"
                with location(label):
                    require(
                        entry["source"] in self.sources, label, "未定義のモーションです"
                    )
                    start, end = (self.frame(entry[k]) for k in ("start", "end"))
                    require(
                        0 <= start < end <= self.frames, label, "区間が尺の外か空です"
                    )
                    fade = rational(entry.get("crossfadeBeats", 0))
                    if segments:
                        prev = segments[-1]
                        require(
                            start > prev[0] and end > prev[1],
                            label,
                            "区間は昇順で指定してください",
                        )
                        require(
                            len(segments) < 2 or start >= segments[-2][1],
                            label,
                            "3重の重なりです",
                        )
                        overlapping_frames = prev[1] > start
                        overlap = self.grid.beat(self.grid.time(prev[2]["end"])) - self.grid.beat(self.grid.time(entry["start"]))
                        require(
                            (not overlapping_frames and not fade)
                            or (
                                overlapping_frames
                                and fade > 0
                                and abs(overlap - fade)
                                <= self.beat(start + 1) - self.beat(start)
                            ),
                            label,
                            "重なりとクロスフェード拍数が一致しません",
                        )
                    else:
                        require(not fade, label, "先頭区間はクロスフェードできません")
                    segments.append((start, end, entry))
            self.tracks[kind] = segments
        self.resets = [self.frame(x) for x in self.doc.get("resetAt", [])]
        require(
            all(0 < f < self.frames for f in self.resets)
            and self.resets == sorted(set(self.resets)),
            "$.resetAt",
            "リセット位置は尺内の昇順で指定してください",
        )
        self.lock = self.doc.get("footLock")
        if self.lock is not None:
            for side in ("left", "right"):
                require(
                    all(
                        side + p in self.skeleton.bones
                        for p in ("UpperLeg", "LowerLeg", "Foot", "Toes")
                    ),
                    "$.footLock",
                    "両脚・足首・つま先が必要です",
                )
        self.beats = [self.beat(f) for f in range(self.frames + 1)]
        self.placement = lambda f: scene.frame_inputs(f, with_motion=False)[3][key]
        chain = scene.spring_motion(key) if self.lock is not None else None
        sources = (
            "motion.py",
            "animation.py",
            "choreography.py",
            "scene.py",
            "timeline.py",
            "gltf.py",
        )
        version = [
            hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
            for n in sources
        ]
        self.key = fingerprint(
            [
                version,
                model.source_hash,
                self.fps,
                self.doc,
                hashes,
                [str(x) for x in self.beats],
                chain,
            ]
        )
        self.path = Path(scene.bakes) / (self.key + ".choreo")
        self.header = {
            "type": "choreo",
            "key": self.key,
            "frames": self.frames,
            "fps": self.fps,
            "joints": self.skeleton.joints,
        }
        self.data = None
        self.contact_flags = None

    def beat(self, f):
        return self.grid.beat(rational(f) / self.grid.fps)

    def frame(self, spec):
        return int(round(self.grid.time(spec) * self.grid.fps))

    def sampled(self, segment, frame):
        start, end, entry = segment
        clip = self.sources[entry["source"]]
        span = self.beats[end] - self.beats[start]
        progress = (self.beats[frame] - self.beats[start]) / span
        start_time = clip.first * clip.bvh.step
        end_time = clip.last * clip.bvh.step
        if isinstance(clip.bvh, HumanoidAnimation):
            duration = clip.bvh.animation.duration
            start_time, end_time = min(start_time, duration), min(end_time, duration)
        worlds, _ = clip.at(float(progress) * (end_time - start_time), False)
        return worlds

    def evaluate(self, frame, offsets):
        sk = self.skeleton
        worlds = None
        for kind, segments in self.tracks.items():
            active = [(j, s) for j, s in enumerate(segments) if s[0] <= frame < s[1]]
            track = None
            for j, segment in active:
                pose = self.sampled(segment, frame)
                if kind == "base":
                    if j not in offsets:
                        delta = np.zeros(3)
                        if track is not None:
                            hip = sk.bones["hips"]
                            delta = track[hip][:3, 3] - pose[hip][:3, 3]
                            delta[1] = 0
                        offsets[j] = delta
                    if np.any(offsets[j]):
                        affected = {sk.bones["hips"]}
                        for node in sk.order:
                            if node in affected or sk.parents.get(node) in affected:
                                pose[node][:3, 3] += offsets[j]
                                affected.add(node)
                if track is None:
                    track = pose
                else:
                    start = segment[0]
                    stop = segments[j - 1][1]
                    mix = float(
                        (self.beats[frame] - self.beats[start])
                        / (self.beats[stop] - self.beats[start])
                    )
                    track = sk.blend(track, pose, lambda name: mix)
            if kind == "base":
                worlds = track if track is not None else self.rest
            elif track is not None:
                worlds = sk.blend(worlds, track, upper_weight)
        return worlds

    def load(self):
        if self.data is None and self.path.exists():
            decoded = unpack(self.path.read_bytes())
            if decoded and decoded[0] == self.header:
                size = self.frames * len(self.skeleton.joints) * 12
                if len(decoded[1]) == size * 8 + self.frames * 4:
                    self.data = np.frombuffer(decoded[1], "<f8", count=size).reshape(
                        self.frames, -1, 3, 4
                    )
                    self.contact_flags = np.frombuffer(
                        decoded[1], np.uint8, offset=size * 8
                    ).reshape(self.frames, 2, 2)
        return self.data

    def pose(self, frame):
        if self.load() is None:
            raise ValueError(
                "振付ベイクがありません。cpu-render bake を実行してください"
            )
        sk = self.skeleton
        animated = dict(zip(sk.joints, self.data[frame]))
        worlds = {}
        for i in sk.order:
            if i in animated:
                mat = np.eye(4)
                mat[:3] = animated[i]
            else:
                parent = sk.parents.get(i)
                mat = sk.rest[i] if parent is None else worlds[parent] @ sk.rest[i]
            worlds[i] = mat
        return worlds

    def contact_requests(self, frame):
        if self.load() is None:
            raise ValueError("接地判定には振付ベイクが必要です")
        return dict(zip(("left", "right"), map(bool, self.contact_flags[frame, :, 0])))

    def contacts(self, frame):
        if self.load() is None:
            raise ValueError("接地判定には振付ベイクが必要です")
        return dict(zip(("left", "right"), map(bool, self.contact_flags[frame, :, 1])))

    def digest(self, frame):
        if self.load() is None:
            raise ValueError(
                "振付ベイクがありません。cpu-render bake を実行してください"
            )
        return hashlib.sha256(self.data[frame]).hexdigest()

    def bake(self):
        report = {
            "key": self.key,
            "path": str(self.path),
            "frames": self.frames,
            "type": "choreo",
        }
        if self.load() is not None:
            return report | {"status": "reused"}
        sk = self.skeleton
        self.rest = {}
        for i in sk.order:
            parent = sk.parents.get(i)
            self.rest[i] = (
                sk.rest[i] if parent is None else self.rest[parent] @ sk.rest[i]
            )
        result = np.empty((self.frames, len(sk.joints), 3, 4), "<f8")
        flags = np.zeros((self.frames, 2, 2), np.uint8)
        offsets, contacts, previous = {}, {}, {}
        for f in range(self.frames):
            worlds = self.evaluate(f, offsets)
            if self.lock is not None:
                worlds = dict(worlds)
                mat = self.placement(f)
                inv = np.linalg.inv(mat)
                if f in self.resets:
                    contacts.clear()
                    previous.clear()
                for index, side in enumerate(("left", "right")):
                    foot, toe = [worlds[sk.bones[side + p]] for p in ("Foot", "Toes")]
                    heel_point = (mat @ foot @ sk.soles[side + "Foot"])[:3]
                    toe_point = (mat @ toe @ sk.soles[side + "Toes"])[:3]
                    point = toe_point if toe_point[1] < heel_point[1] else heel_point
                    speed = np.linalg.norm(point - previous.get(side, point)) * self.fps
                    contact = point[1] <= self.lock.get("floor", 0) + self.lock.get(
                        "height", 0.055
                    ) and speed <= self.lock.get("maxSpeed", 0.35)
                    flags[f, index, 0] = contact
                    previous[side] = point.copy()
                    if contact:
                        target = contacts.setdefault(side, mat @ foot)
                        local = inv @ target
                        contact = sk.plant(
                            worlds, side, local[:3, 3], rotation_basis(local)
                        )
                    flags[f, index, 1] = contact
                    if not contact:
                        contacts.pop(side, None)
            result[f] = [worlds[i][:3] for i in sk.joints]
        publish(self.path, pack(self.header, result, flags))
        self.data, self.contact_flags = result, flags
        return report | {"status": "baked"}
