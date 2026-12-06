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

# 臨界減衰バネの半減期定数: (1 + u) * exp(-u) = 0.5 -> u ≈ 1.67834699
_SPRING_HALFLIFE_K = 1.67834699


def _spring_step(x: float, v: float, target: float, halflife_s: float, dt: float):
    """初速ゼロから固定目標へ移動する場合にオーバーシュートゼロ・無条件安定な臨界減衰バネの解析1ステップ更新。"""
    if halflife_s <= 1e-6:
        return float(target), 0.0
    w = _SPRING_HALFLIFE_K / float(halflife_s)
    e = math.exp(-w * dt)
    j0 = x - target
    j1 = v + j0 * w
    nx = target + e * (j0 + j1 * dt)
    nv = e * (v - j1 * w * dt)
    return float(nx), float(nv)


class MotionLayers:
    def __init__(self, choreography, scene, node, script_path):
        self.motion, self.scene, self.node = choreography, scene, node
        self.sk = choreography.skeleton
        self.tracks, self.poses, self.hashes = [], {}, {}
        self.performances = {}
        self._gaze_states = {}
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
            if entry["type"] == "gaze" and entry["mode"] == "timeline":
                t_items = []
                uses_cam = False
                for tk in entry.get("targets", []):
                    tf = choreography.frame(tk["at"])
                    require(
                        start <= tf <= end and (not t_items or tf >= t_items[-1][0]),
                        path + ".targets",
                        "視線ターゲット時刻を区間内の昇順で指定してください",
                    )
                    if tk["kind"] in ("camera", "offset"):
                        uses_cam = True
                    t_items.append((tf, tk))
                require(bool(t_items), path + ".targets", "timelineモードにはtargetsが1件以上必要です")
                nod_items = [
                    (
                        choreography.frame(nd["at"]),
                        float(nd.get("deg", -5.0)),
                        int(nd.get("downFrames", 5)),
                        int(nd.get("upFrames", 9)),
                    )
                    for nd in entry.get("nods", [])
                ]
                # world ターゲットのみでも俳優配置(spring_motion)を参照するため常にベイクキーへ含める
                if uses_cam:
                    self.camera_input = [
                        scene.doc["cameras"],
                        scene.doc["shots"],
                        scene.doc.get("timeline", {}),
                        scene.spring_motion(node),
                    ]
                elif self.camera_input is None:
                    self.camera_input = [scene.spring_motion(node)]
                keys = [i, t_items, nod_items]
            self.tracks.append((entry, start, end, times, values, keys))

    def reset_state(self):
        """bake先頭やresetAtで臨界減衰バネの内部状態を初期化する。"""
        self._gaze_states.clear()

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
                # 強度ゼロ区間中に古い視線バネ状態が残らないようニュートラルへ減衰更新する
                if kind == "gaze" and spec.get("mode") == "timeline" and keys:
                    track_id = keys[0]
                    st = self._gaze_states.get(track_id)
                    if st is not None:
                        dt = 1.0 / float(self.motion.fps)
                        h_half = float(spec.get("headHalflife", 0.14))
                        n_half = float(spec.get("neckHalflife", 0.25))
                        st["hy"], st["hy_v"] = _spring_step(st["hy"], st["hy_v"], 0.0, h_half, dt)
                        st["hp"], st["hp_v"] = _spring_step(st["hp"], st["hp_v"], 0.0, h_half, dt)
                        st["ny"], st["ny_v"] = _spring_step(st["ny"], st["ny_v"], 0.0, n_half, dt)
                        st["np"], st["np_v"] = _spring_step(st["np"], st["np_v"], 0.0, n_half, dt)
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
                self.gaze(worlds, f, spec, strength, keys=keys)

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

    def gaze(self, worlds, f, spec, strength, keys=None):
        if spec["mode"] == "timeline":
            self._gaze_timeline(worlds, f, spec, strength, keys)
            return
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

    def _gaze_timeline(self, worlds, f, spec, strength, keys):
        """Opus §2-1: 臨界減衰バネ + neck/head配分 + 文末頷き付きの連続視線トラック。"""
        has_neck = "neck" in self.sk.bones
        has_head = "head" in self.sk.bones
        if not has_neck and not has_head:
            return
        ref_bone = "head" if has_head else "neck"
        track_id, t_items, nod_items = keys
        # 現在フレームで有効なターゲットを検索
        j = bisect_right([t[0] for t in t_items], f) - 1
        tk = t_items[max(0, j)][1]
        tk_w = float(tk.get("weight", 1.0)) * float(strength)

        # 目標 yaw / pitch（X軸正=下向き、X軸負=上向き）
        kind = tk["kind"]
        if kind == "camera":
            _, _, cam, world, *_ = self.scene.frame_inputs(f, with_motion=False)
            head_w = world[self.node] @ worlds[self.sk.bones[ref_bone]]
            rel = np.linalg.solve(head_w, np.append(cam["eye"], 1.0))[:3]
            raw_yaw = math.atan2(rel[0], rel[2])
            raw_pitch = -math.atan2(rel[1], math.hypot(rel[0], rel[2]))
        elif kind == "world":
            _, _, _, world, *_ = self.scene.frame_inputs(f, with_motion=False)
            head_w = world[self.node] @ worlds[self.sk.bones[ref_bone]]
            pt = tk.get("point", [0.0, 1.5, 3.0])
            rel = np.linalg.solve(head_w, np.append(pt, 1.0))[:3]
            raw_yaw = math.atan2(rel[0], rel[2])
            raw_pitch = -math.atan2(rel[1], math.hypot(rel[0], rel[2]))
        else:  # "offset": カメラ正面基準または現在姿勢基準の角度オフセット
            _, _, cam, world, *_ = self.scene.frame_inputs(f, with_motion=False)
            head_w = world[self.node] @ worlds[self.sk.bones[ref_bone]]
            rel = np.linalg.solve(head_w, np.append(cam["eye"], 1.0))[:3]
            base_yaw = math.atan2(rel[0], rel[2])
            base_pitch = -math.atan2(rel[1], math.hypot(rel[0], rel[2]))
            raw_yaw = base_yaw + math.radians(float(tk.get("yawDeg", 0.0)))
            raw_pitch = base_pitch - math.radians(float(tk.get("pitchDeg", 0.0)))

        max_yaw = math.radians(float(spec.get("maxYawDeg", 20.0)))
        max_up = math.radians(float(spec.get("maxPitchUpDeg", 6.0)))
        max_dn = math.radians(float(spec.get("maxPitchDownDeg", 11.5)))
        goal_yaw = float(np.clip(raw_yaw, -max_yaw, max_yaw)) * tk_w
        goal_pitch = float(np.clip(raw_pitch, -max_up, max_dn)) * tk_w

        dt = 1.0 / float(self.motion.fps)
        h_half = float(spec.get("headHalflife", 0.14))
        n_half = float(spec.get("neckHalflife", 0.25))
        st = self._gaze_states.get(track_id)
        if st is None:
            st = {
                "hy": goal_yaw, "hy_v": 0.0,
                "hp": goal_pitch, "hp_v": 0.0,
                "ny": goal_yaw, "ny_v": 0.0,
                "np": goal_pitch, "np_v": 0.0,
            }
        else:
            st["hy"], st["hy_v"] = _spring_step(st["hy"], st["hy_v"], goal_yaw, h_half, dt)
            st["hp"], st["hp_v"] = _spring_step(st["hp"], st["hp_v"], goal_pitch, h_half, dt)
            st["ny"], st["ny_v"] = _spring_step(st["ny"], st["ny_v"], goal_yaw, n_half, dt)
            st["np"], st["np_v"] = _spring_step(st["np"], st["np_v"], goal_pitch, n_half, dt)
        self._gaze_states[track_id] = st

        # 文末の頷きエンベロープ（downFramesで下げ、upFramesで戻す）
        nod_pitch = 0.0
        for at_f, deg, dn_f, up_f in nod_items:
            if at_f <= f < at_f + dn_f + up_f:
                d = f - at_f
                if d < dn_f:
                    u = (d + 1) / float(dn_f)
                    env = u * u * (3.0 - 2.0 * u)
                else:
                    u = (d - dn_f + 1) / float(up_f)
                    env = 1.0 - u * u * (3.0 - 2.0 * u)
                nod_pitch += -math.radians(deg) * env * float(strength)

        ys_n, ys_h = spec.get("yawSplit", [0.4, 0.6])
        ps_n, ps_h = spec.get("pitchSplit", [0.5, 0.5])
        if has_neck and has_head:
            self.rotate_local(
                worlds,
                "neck",
                axis_rotation("Y", st["ny"] * float(ys_n))
                @ axis_rotation("X", st["np"] * float(ps_n)),
            )
            self.rotate_local(
                worlds,
                "head",
                axis_rotation("Y", st["hy"] * float(ys_h))
                @ axis_rotation("X", st["hp"] * float(ps_h) + nod_pitch),
            )
        else:
            self.rotate_local(
                worlds,
                ref_bone,
                axis_rotation("Y", st["hy"]) @ axis_rotation("X", st["hp"] + nod_pitch),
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
