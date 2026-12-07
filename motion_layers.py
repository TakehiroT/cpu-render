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

# 手指ダイナミクス用の解剖学的手形（Thumb, Index, Middle, Ring, Little の curl と splay）
HAND_SHAPES = {
    "relaxed": ((0.22, 0.18, 0.28, 0.38, 0.48), 0.08),
    "graceful": ((0.26, 0.08, 0.36, 0.44, 0.12), 0.16),
    "open_splay": ((0.10, 0.04, 0.07, 0.11, 0.14), 0.24),
    "soft_fist": ((0.52, 0.66, 0.76, 0.84, 0.90), 0.02),
    "fist": ((0.64, 0.92, 0.98, 1.00, 1.00), 0.00),
    "point": ((0.55, 0.04, 0.92, 0.96, 0.98), 0.05),
    "claw": ((0.36, 0.46, 0.54, 0.62, 0.68), 0.14),
}

# ジャンル別の手首スナップ・手のひら返し・手形プロファイル
# (wrist_snap_gain, forearm_roll_deg, base_shape, high_speed_shape, hit_shape, raised_shape)
HAND_STYLE_PROFILES = {
    "natural": (0.85, 18.0, "relaxed", "graceful", "soft_fist", "graceful"),
    "lock": (1.10, 26.0, "soft_fist", "graceful", "fist", "point"),
    "pop": (1.05, 20.0, "relaxed", "claw", "open_splay", "claw"),
    "waack": (1.00, 30.0, "graceful", "open_splay", "graceful", "open_splay"),
    "idol": (0.90, 22.0, "graceful", "open_splay", "soft_fist", "graceful"),
    "hiphop": (0.95, 20.0, "soft_fist", "relaxed", "fist", "relaxed"),
    "auto": (0.90, 20.0, "graceful", "relaxed", "soft_fist", "graceful"),
}


def _axis_angle_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    """単位ベクトル axis 周りの角度 angle [rad] 回転行列を返す。"""
    if abs(angle) < 1e-9:
        return np.eye(3, dtype=np.float64)
    kx, ky, kz = float(axis[0]), float(axis[1]), float(axis[2])
    c, s = math.cos(angle), math.sin(angle)
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def _norm_vec(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-7 else fallback.copy()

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
        self._hand_states = {}
        self._hand_anatomy = None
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
        self._hand_states.clear()

    def _build_hand_anatomy(self) -> dict:
        """モデルのバインドT-poseから左右の手首・全指の解剖学的ローカル軸を自動導出する。

        Unity軸・Blender VRM 1.0軸などリグ座標系の違いに依存せず、
        常に掌屈(flex_axis)・手のひら法線(palm_axis)・長手捻り(twist_axis)を厳密に特定する。
        """
        rest_world: dict[int, np.ndarray] = {}
        for idx in self.sk.order:
            local = self.sk.rest[idx]
            parent = self.sk.parents.get(idx)
            rest_world[idx] = rest_world[parent] @ local if parent is not None else local.copy()

        anatomy = {}
        for side in ("left", "right"):
            hand_name = side + "Hand"
            if hand_name not in self.sk.bones:
                continue
            hand_idx = self.sk.bones[hand_name]
            hand_w = rest_world[hand_idx]
            hand_pos = hand_w[:3, 3]
            sign_x = 1.0 if side == "left" else -1.0

            # 指先方向 (bone_dir): Hand -> MiddleProximal（無ければ LowerArm -> Hand）
            mid_name = side + "MiddleProximal"
            arm_name = side + "LowerArm"
            if mid_name in self.sk.bones:
                bone_dir = _norm_vec(
                    rest_world[self.sk.bones[mid_name]][:3, 3] - hand_pos,
                    np.array([sign_x, 0.0, 0.0]),
                )
            elif arm_name in self.sk.bones:
                bone_dir = _norm_vec(
                    hand_pos - rest_world[self.sk.bones[arm_name]][:3, 3],
                    np.array([sign_x, 0.0, 0.0]),
                )
            else:
                bone_dir = np.array([sign_x, 0.0, 0.0])

            # 親指側方向 (radial_dir): LittleProximal -> IndexProximal
            idx_name = side + "IndexProximal"
            lit_name = side + "LittleProximal"
            if idx_name in self.sk.bones and lit_name in self.sk.bones:
                radial_dir = _norm_vec(
                    rest_world[self.sk.bones[idx_name]][:3, 3]
                    - rest_world[self.sk.bones[lit_name]][:3, 3],
                    np.array([0.0, 0.0, 1.0]),
                )
            else:
                radial_dir = np.array([0.0, 0.0, 1.0])

            # 手のひら法線 (palm_dir): T-poseで下(-Y)を向く
            if side == "left":
                palm_dir = _norm_vec(np.cross(bone_dir, radial_dir), np.array([0.0, -1.0, 0.0]))
            else:
                palm_dir = _norm_vec(np.cross(radial_dir, bone_dir), np.array([0.0, -1.0, 0.0]))
            # 掌屈軸 (flex_axis): 右手則で bone_dir を palm_dir 側へ回す軸
            flex_dir = _norm_vec(np.cross(bone_dir, palm_dir), np.array([0.0, 0.0, -sign_x]))
            # 直交化
            palm_dir = _norm_vec(np.cross(flex_dir, bone_dir), palm_dir)

            hand_r = rotation_basis(hand_w, preserve_reflection=True)
            forearm_twist = None
            if arm_name in self.sk.bones:
                arm_w = rest_world[self.sk.bones[arm_name]]
                arm_r = rotation_basis(arm_w, preserve_reflection=True)
                arm_dir = _norm_vec(hand_pos - arm_w[:3, 3], bone_dir)
                forearm_twist = arm_r.T @ arm_dir
            side_info = {
                "forearm_twist": forearm_twist,
                "hand": {
                    "flex": hand_r.T @ flex_dir,
                    "palm": hand_r.T @ palm_dir,
                    "twist": hand_r.T @ bone_dir,
                },
                "fingers": {},
            }

            for finger in FINGERS:
                segments = (
                    ("Metacarpal", "Proximal", "Distal")
                    if finger == "Thumb"
                    else ("Proximal", "Intermediate", "Distal")
                )
                for seg in segments:
                    bname = side + finger + seg
                    if bname not in self.sk.bones:
                        continue
                    b_idx = self.sk.bones[bname]
                    b_r = rotation_basis(rest_world[b_idx], preserve_reflection=True)
                    side_info["fingers"][bname] = {
                        "flex": b_r.T @ flex_dir,
                        "palm": b_r.T @ palm_dir,
                        "twist": b_r.T @ bone_dir,
                    }
            anatomy[side] = side_info
        return anatomy

    def rotate_local(self, worlds, bone, rotation):
        if bone not in self.sk.bones:
            return
        node = self.sk.bones[bone]
        basis = rotation_basis(worlds[node], preserve_reflection=True)
        self.sk.rotate_branch(worlds, node, basis @ rotation @ basis.T)

    def apply(self, worlds, f, *, after_ik, dance_velocity_deg_s=0.0):
        for track_idx, (spec, start, end, times, values, keys) in enumerate(self.tracks):
            kind = spec["type"]
            if kind != "performance" and (kind in ("gaze", "fingers", "hand_dynamics")) != after_ik:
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
            elif kind == "hand_dynamics":
                self.hand_dynamics(worlds, f, spec, strength, track_id=track_idx)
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

    def hand_dynamics(self, worlds, f, spec, strength, *, track_id=0):
        """前腕の加速度・高さ・ビートに連動する手首スナップ、手のひら返し、生きた手指造形。"""
        style = str(spec.get("style", "auto")).lower()
        if style not in HAND_STYLE_PROFILES:
            style = "auto"
        snap_gain, roll_deg_max, base_sh, fast_sh, hit_sh, raised_sh = HAND_STYLE_PROFILES[style]
        wrist_snap_w = float(spec.get("wristSnap", 1.0)) * snap_gain
        wrist_roll_w = float(spec.get("wristRoll", 1.0))
        finger_w = float(spec.get("fingerStrength", 1.0))

        dt = 1.0 / max(1.0, float(self.motion.fps))
        beat = float(self.motion.beats[f]) if f < len(self.motion.beats) else f * dt * 2.0
        hips_idx = self.sk.bones.get("hips")
        chest_idx = self.sk.bones.get("chest") or hips_idx
        chest_y = float(worlds[chest_idx][1, 3]) if chest_idx is not None else 1.25
        hips_pos = worlds[hips_idx][:3, 3] if hips_idx is not None else np.zeros(3)

        if self._hand_anatomy is None:
            self._hand_anatomy = self._build_hand_anatomy()
        for s_idx, side in enumerate(("left", "right")):
            if side not in self._hand_anatomy:
                continue
            hand_name = side + "Hand"
            hand_idx = self.sk.bones[hand_name]
            hand_w = worlds[hand_idx]
            hand_pos = hand_w[:3, 3] - hips_pos
            hand_r = rotation_basis(hand_w, preserve_reflection=True)
            anat = self._hand_anatomy[side]
            h_axes = anat["hand"]

            # ワールド空間での現在の手のひら法線・親指方向・指先方向
            palm_w = hand_r @ h_axes["palm"]
            flex_w = hand_r @ h_axes["flex"]
            twist_w = hand_r @ h_axes["twist"]
            radial_w = _norm_vec(np.cross(palm_w, twist_w), flex_w)

            key = (track_id, side)
            st = self._hand_states.get(key)
            if st is None or f != st["last_f"] + 1:
                init_curls, init_splay = HAND_SHAPES[base_sh]
                st = {
                    "last_f": f,
                    "pos": hand_pos.copy(),
                    "vel": np.zeros(3, dtype=np.float64),
                    "flex": 0.0,
                    "flex_v": 0.0,
                    "dev": 0.0,
                    "dev_v": 0.0,
                    "roll": 0.0,
                    "roll_v": 0.0,
                    "curls": list(init_curls),
                    "curls_v": [0.0] * 5,
                    "splay": float(init_splay),
                    "splay_v": 0.0,
                    "shape": base_sh,
                    "shape_hold_s": 0.0,
                }
                self._hand_states[key] = st
                vel = np.zeros(3, dtype=np.float64)
                acc = np.zeros(3, dtype=np.float64)
            else:
                vel = (hand_pos - st["pos"]) / dt
                acc = (vel - st["vel"]) / dt
                st["pos"] = hand_pos.copy()
                st["vel"] = vel.copy()
                st["last_f"] = f

            speed = float(np.linalg.norm(vel))
            acc_mag = float(np.linalg.norm(acc))

            # 1) 既存モーキャプの指・手首がすでに動いているかを判定し、本物の人間モーションを壊さない
            existing_finger_deg = 0.0
            f_samples = 0
            for finger in ("Index", "Middle", "Ring"):
                bname = side + finger + "Proximal"
                if bname in self.sk.bones:
                    bi = self.sk.bones[bname]
                    r_rest = rotation_basis(self.sk.rest[bi], preserve_reflection=True)
                    r_cur = rotation_basis(self.sk.local(worlds, bi), preserve_reflection=True)
                    tr_val = float(np.clip((np.trace(r_rest.T @ r_cur) - 1.0) * 0.5, -1.0, 1.0))
                    existing_finger_deg += math.degrees(math.acos(tr_val))
                    f_samples += 1
            coexist = 1.0
            if f_samples > 0:
                mean_f_deg = existing_finger_deg / float(f_samples)
                # 既に自然な指の曲げ(> 14度)が収録済みなら過剰上書きをほぼゼロへ抑える
                coexist = float(np.clip(1.0 - (mean_f_deg - 6.0) / 14.0, 0.0, 1.0))

            # 2) 手首の純粋な慣性フォロースルー（人工サイン波なし・前腕ねじりなし）
            acc_palm = float(np.dot(acc, palm_w))
            acc_rad = float(np.dot(acc, radial_w))
            decel = max(0.0, -float(np.dot(vel, acc)) / max(0.25, speed))

            target_flex = float(np.clip(-acc_palm * 0.010 * wrist_snap_w, -0.22, 0.22))
            target_dev = float(np.clip(acc_rad * 0.005 * wrist_snap_w, -0.10, 0.10))

            hand_world_y = float(hand_w[1, 3])
            raised = float(np.clip((hand_world_y - (chest_y - 0.15)) / 0.45, 0.0, 1.0))
            sign_side = 1.0 if side == "left" else -1.0

            st["flex"], st["flex_v"] = _spring_step(st["flex"], st["flex_v"], target_flex, 0.11, dt)
            st["dev"], st["dev_v"] = _spring_step(st["dev"], st["dev_v"], target_dev, 0.12, dt)

            wrist_eff = strength * coexist
            if wrist_eff > 1e-4:
                R_wrist = (
                    _axis_angle_mat(h_axes["flex"], st["flex"] * wrist_eff)
                    @ _axis_angle_mat(h_axes["palm"], st["dev"] * wrist_eff)
                )
                self.rotate_local(worlds, hand_name, R_wrist)

            # 3) 波打ちオーバーラップ付き手指造形（指なしモーキャプ時に棒パーを解消）
            if finger_w <= 1e-4 or coexist <= 1e-4:
                continue

            # ヒステリシス付き手形遷移（パカパカ切替を防ぎ、最低0.45秒は自然な余韻を保持）
            st["shape_hold_s"] += dt
            is_hit = decel > 5.0 or acc_mag > 16.0
            desired_shape = base_sh
            if is_hit:
                desired_shape = hit_sh
            elif raised > 0.72 and speed < 1.3:
                desired_shape = raised_sh
            elif speed > 1.75:
                desired_shape = fast_sh
            if desired_shape != st["shape"] and (st["shape_hold_s"] >= 0.45 or is_hit):
                st["shape"] = desired_shape
                st["shape_hold_s"] = 0.0

            tgt_curls, tgt_splay = HAND_SHAPES[st["shape"]]
            splay_offsets = (0.0, 0.75, 0.10, -0.35, -0.80)
            finger_halflives = (0.15, 0.14, 0.165, 0.19, 0.215)
            seg_scales = {
                "Metacarpal": 0.40,
                "Proximal": 0.85,
                "Intermediate": 0.96,
                "Distal": 0.65,
            }

            for fi, finger in enumerate(FINGERS):
                tgt_c = float(np.clip(tgt_curls[fi], 0.0, 1.0))
                st["curls"][fi], st["curls_v"][fi] = _spring_step(
                    st["curls"][fi], st["curls_v"][fi], tgt_c, finger_halflives[fi], dt
                )
            st["splay"], st["splay_v"] = _spring_step(st["splay"], st["splay_v"], float(tgt_splay), 0.17, dt)

            eff_s = float(np.clip(strength * finger_w * coexist, 0.0, 1.0))
            for fi, finger in enumerate(FINGERS):
                curl = st["curls"][fi]
                segments = (
                    ("Metacarpal", "Proximal", "Distal")
                    if finger == "Thumb"
                    else ("Proximal", "Intermediate", "Distal")
                )
                for seg in segments:
                    bname = side + finger + seg
                    if bname not in self.sk.bones or bname not in anat["fingers"]:
                        continue
                    f_axes = anat["fingers"][bname]
                    ang_flex = curl * seg_scales[seg] * 1.02 * eff_s
                    R_f = _axis_angle_mat(f_axes["flex"], ang_flex)
                    if finger == "Thumb" and seg == "Metacarpal":
                        R_f = _axis_angle_mat(f_axes["palm"], sign_side * curl * 0.44 * eff_s) @ R_f
                    elif finger != "Thumb" and seg == "Proximal":
                        R_f = _axis_angle_mat(
                            f_axes["palm"], sign_side * splay_offsets[fi] * st["splay"] * eff_s
                        ) @ R_f
                    self.rotate_local(worlds, bname, R_f)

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
