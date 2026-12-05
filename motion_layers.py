"""上半身の歌唱ポーズと手続きトラックを振付ベイク中に評価する。"""

import hashlib
import math
import os
from bisect import bisect_right
from pathlib import Path

import numpy as np

from animation import quaternion, slerp
from gltf import local_matrix
from motion import axis_rotation, rotation_basis
from scene_io import read_json, require
from timeline import ease

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
CURL = {
    "open": (0, 0, 0, 0, 0),
    "fist": (0.55, 1, 1, 1, 1),
    "point": (0.45, 0, 1, 1, 1),
    "peace": (0.45, 0, 0, 1, 1),
    "mic_hold": (0.5, 0.62, 0.72, 0.82, 0.88),
}


class MotionLayers:
    def __init__(self, choreography, scene, node, script_path):
        self.motion, self.scene, self.node = choreography, scene, node
        self.sk = choreography.skeleton
        self.tracks, self.poses, self.hashes = [], {}, {}
        self.performances = {}
        self.camera_input = None
        pose_specs = choreography.doc.get("poseFiles", {})
        for i, entry in enumerate(choreography.doc.get("layers", [])):
            path = f"$.layers[{i}]"
            start, end = (choreography.frame(entry[n]) for n in ("start", "end"))
            require(
                0 <= start < end <= choreography.frames,
                path,
                "レイヤー区間が範囲外です",
            )
            times, values = [], []
            weight = entry.get("intensity", 1.0)
            if isinstance(weight, list):
                for value in weight:
                    t = choreography.frame(value["at"])
                    require(
                        start <= t <= end and (not times or t > times[-1]),
                        path,
                        "強度キーを区間内の昇順で指定してください",
                    )
                    times.append(t)
                    values.append(value["value"])
            else:
                times.append(start)
                values.append(weight)
            keys = []
            if entry["type"] == "poses":
                for mark in entry["keys"]:
                    t = choreography.frame(mark["at"])
                    require(
                        start <= t <= end and (not keys or t > keys[-1][0]),
                        path,
                        "ポーズキーを区間内の昇順で指定してください",
                    )
                    name = mark["pose"]
                    if name not in self.poses:
                        if name in pose_specs:
                            rel = os.path.relpath(
                                script_path.parent / pose_specs[name], scene.path.parent
                            )
                            filename = scene.asset(rel, path)
                        else:
                            filename = Path(__file__).with_name("poses") / (
                                name + ".json"
                            )
                        data = filename.read_bytes()
                        self.hashes[name] = hashlib.sha256(data).hexdigest()
                        raw = read_json(filename, data)
                        require(
                            isinstance(raw, dict) and raw,
                            path,
                            "ポーズの回転辞書が必要です",
                        )
                        pose = {}
                        for bone, q in raw.items():
                            require(
                                bone != "hips"
                                and not bone.endswith(("Leg", "Foot", "Toes")),
                                path,
                                "歌唱ポーズには上半身ボーンを指定してください",
                            )
                            if bone not in self.sk.bones and name in pose_specs:
                                raise ValueError(f"モデルにないポーズボーン: {bone}")
                            v = np.asarray(q, dtype=float)
                            require(
                                v.shape == (4,)
                                and np.isfinite(v).all()
                                and np.linalg.norm(v) > 0.000001,
                                path,
                                "ポーズ回転はxyzwで指定してください",
                            )
                            if bone in self.sk.bones:
                                pose[bone] = v / np.linalg.norm(v)
                        require(bool(pose), path, "モデルにポーズのボーンがありません")
                        self.poses[name] = pose
                    keys.append((t, name, mark.get("ease", "linear")))
            if entry["type"] == "performance":
                from performance import validate_performance

                rel = os.path.relpath(
                    script_path.parent / entry["file"], scene.path.parent
                )
                filename = scene.asset(rel, path)
                data = filename.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                self.hashes[f"performance:{i}"] = digest
                perf_doc = validate_performance(read_json(filename, data))
                self.performances[i] = perf_doc
                if any(
                    v > 1e-4 for v in perf_doc["motionTrack"]["cameraGazeWeight"]
                ):
                    self.camera_input = [
                        scene.doc["cameras"],
                        scene.doc["shots"],
                        scene.doc.get("timeline", {}),
                        scene.spring_motion(node),
                    ]
                keys = [i]
            if entry["type"] == "gaze" and entry["mode"] == "camera":
                # 縦横のプロファイル間で姿勢を共有するため、台本のカメラ位置を使う。
                self.camera_input = [
                    scene.doc["cameras"],
                    scene.doc["shots"],
                    scene.doc.get("timeline", {}),
                    scene.spring_motion(node),
                ]
            self.tracks.append((entry, start, end, times, values, keys))

    def rotate_local(self, worlds, bone, rotation):
        if bone not in self.sk.bones:
            return
        node = self.sk.bones[bone]
        basis = rotation_basis(worlds[node], preserve_reflection=True)
        self.sk.rotate_branch(worlds, node, basis @ rotation @ basis.T)

    def apply(self, worlds, f, *, after_ik, dance_velocity_deg_s=0.0):
        for spec, start, end, times, values, keys in self.tracks:
            kind = spec["type"]
            if kind != "performance" and (kind in ("gaze", "fingers")) != after_ik:
                continue
            if not start <= f < end:
                continue
            strength = float(np.interp(f, times, values))
            fade = spec.get("fadeFrames", 0)
            if fade:
                strength *= min(1.0, (f - start + 1) / fade, (end - f) / fade)
            if strength == 0:
                continue
            if kind == "performance":
                self.performance(
                    worlds,
                    f,
                    self.performances[keys[0]],
                    strength,
                    after_ik=after_ik,
                    dance_velocity_deg_s=dance_velocity_deg_s,
                )
            elif kind == "poses":
                self.key_pose(worlds, f, keys, strength)
            elif kind == "bounce":
                phase = float(
                    self.motion.beats[f] - self.motion.beats[start]
                ) / spec.get("periodBeats", 1.0)
                wave = 0.5 - 0.5 * math.cos(2 * math.pi * phase)
                if spec.get("wave") == "pulse":
                    wave = (1 - abs(2 * (phase % 1) - 1)) ** 2
                height = strength * spec.get("metres", 0.023) * wave
                for node in self.sk.order:
                    worlds[node] = worlds[node].copy()
                    worlds[node][1, 3] += height
                for bone, angle in (("spine", 0.045), ("neck", -0.025)):
                    self.rotate_local(
                        worlds, bone, axis_rotation("X", angle * wave * strength)
                    )
            elif kind == "breath":
                phase = (f - start) / self.motion.fps / spec.get("periodSeconds", 3.6)
                wave = math.sin(phase * math.tau) * strength
                self.rotate_local(worlds, "chest", axis_rotation("X", -0.025 * wave))
                for side, sign in (("left", 1), ("right", -1)):
                    self.rotate_local(
                        worlds,
                        side + "Shoulder",
                        axis_rotation("Z", sign * 0.025 * wave),
                    )
            elif kind == "fingers":
                self.fingers(worlds, spec, strength)
            else:
                self.gaze(worlds, f, spec, strength)

    def key_pose(self, worlds, f, keys, strength):
        from choreography import upper_weight

        j = bisect_right([x[0] for x in keys], f)
        start, one, curve = keys[max(0, j - 1)]
        end, two, _ = keys[min(j, len(keys) - 1)]
        fraction = ease(curve, (f - start) / (end - start)) if end != start else 0
        a, b = self.poses[one], self.poses[two]
        identity = [0, 0, 0, 1]
        for node in self.sk.joints:
            name = self.sk.names[node]
            if name not in a and name not in b:
                continue
            weight = strength * upper_weight(name)
            if name not in a:
                desired, weight = b[name], weight * fraction
            elif name not in b:
                desired, weight = a[name], weight * (1 - fraction)
            else:
                desired = slerp(a[name], b[name], fraction)
            if weight == 0:
                continue
            rest = rotation_basis(self.sk.rest[node], preserve_reflection=True)
            current = rotation_basis(
                self.sk.local(worlds, node), preserve_reflection=True
            )
            target = rest @ local_matrix({"rotation": desired})[:3, :3]
            q = slerp(identity, quaternion(current.T @ target), weight)
            self.rotate_local(worlds, name, local_matrix({"rotation": q})[:3, :3])

    def fingers(self, worlds, spec, strength):

        for side in ("left", "right"):
            if spec.get("side", "both") not in (side, "both"):
                continue
            for finger, curl in zip(FINGERS, CURL[spec["pose"]]):
                segments = (
                    ("Metacarpal", "Proximal", "Distal")
                    if finger == "Thumb"
                    else ("Proximal", "Intermediate", "Distal")
                )
                for segment in segments:
                    name = side + finger + segment
                    if name not in self.sk.bones:
                        continue
                    i = self.sk.bones[name]
                    current = rotation_basis(
                        self.sk.local(worlds, i), preserve_reflection=True
                    )
                    sign = 1 if side == "right" else -1
                    target = rotation_basis(
                        self.sk.rest[i], preserve_reflection=True
                    ) @ axis_rotation("Z", sign * curl * 1.15)
                    q = slerp([0, 0, 0, 1], quaternion(current.T @ target), strength)
                    self.rotate_local(
                        worlds, name, local_matrix({"rotation": q})[:3, :3]
                    )

    def gaze(self, worlds, f, spec, strength):
        bone = "neck" if "neck" in self.sk.bones else "head"
        if bone not in self.sk.bones:
            return
        if spec["mode"] == "camera":
            _, _, cam, world, *_ = self.scene.frame_inputs(f, with_motion=False)
            head = world[self.node] @ worlds[self.sk.bones[bone]]
            target = np.linalg.solve(head, np.append(cam["eye"], 1))[:3]
            yaw = math.atan2(target[0], target[2])
            pitch = -math.atan2(target[1], math.hypot(target[0], target[2]))
        elif spec["mode"] == "scan":
            yaw = math.radians(24) * math.sin(
                (f / self.motion.fps) * math.tau / spec.get("periodSeconds", 4)
            )
            pitch = 0.0
        else:
            yaw = math.radians(spec.get("degrees", 20))
            pitch = math.radians(spec.get("pitchDegrees", 0))
        self.rotate_local(
            worlds,
            bone,
            axis_rotation("Y", strength * np.clip(yaw, -0.55, 0.55))
            @ axis_rotation("X", strength * np.clip(pitch, -0.25, 0.25)),
        )

    def performance(
        self, worlds, f, perf_doc, strength, *, after_ik, dance_velocity_deg_s=0.0
    ):
        mt = perf_doc["motionTrack"]
        n = int(perf_doc["frames"])
        idx = min(max(int(f), 0), n - 1)
        atten_cfg = mt["danceAttenuation"]
        scale = float(strength)
        if atten_cfg.get("enabled", True):
            thresh = float(atten_cfg.get("velocityThresholdDegPerSec", 180.0))
            min_scale = float(atten_cfg.get("minScale", 0.25))
            # ダンスの上半身角速度が高い区間は加算モーションを自動減衰しキレを保つ
            ratio = float(np.clip(dance_velocity_deg_s / max(thresh, 1e-3), 0.0, 1.0))
            smooth_r = ratio * ratio * (3.0 - 2.0 * ratio)
            scale *= 1.0 - (1.0 - min_scale) * smooth_r

        if not after_ik:
            chest_p = float(mt["chestPitchRad"][idx]) * scale
            sh_lift = float(mt["shoulderLiftRad"][idx]) * scale
            sway = float(mt["spineSwayRad"][idx]) * scale
            if abs(sway) > 1e-6:
                self.rotate_local(worlds, "spine", axis_rotation("Z", sway))
            if abs(chest_p) > 1e-6:
                target_bone = "upperChest" if "upperChest" in self.sk.bones else "chest"
                self.rotate_local(worlds, target_bone, axis_rotation("X", chest_p))
            if abs(sh_lift) > 1e-6:
                for side, sign in (("left", 1.0), ("right", -1.0)):
                    self.rotate_local(
                        worlds,
                        side + "Shoulder",
                        axis_rotation("Z", sign * sh_lift),
                    )
        else:
            head_p = float(mt["headPitchRad"][idx]) * scale
            head_y = float(mt["headYawRad"][idx]) * scale
            gaze_w = float(mt["cameraGazeWeight"][idx]) * float(strength)
            head_bone = "head" if "head" in self.sk.bones else "neck"
            if (abs(head_p) > 1e-6 or abs(head_y) > 1e-6) and head_bone in self.sk.bones:
                self.rotate_local(
                    worlds,
                    head_bone,
                    axis_rotation("Y", head_y) @ axis_rotation("X", head_p),
                )
            if gaze_w > 1e-4:
                self.gaze(worlds, f, {"mode": "camera"}, gaze_w)
