"""拍で指定した人体モーションを合成し、ランダムアクセスできる姿勢列にベイクする。"""

import hashlib
import math
import os
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator

from animation import quaternion, slerp
from frame_cache import fingerprint
from gltf import Model, local_matrix
from motion import BVH, HumanoidAnimation, align_vectors, rotation_basis
from scene_io import location, read_json, require
from spring_bone import pack, publish, unpack
from timeline import rational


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
        from body_proxy import body_proxy_for_model

        self.proxy = body_proxy_for_model(model)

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
                    first_scale = np.linalg.norm(first[:3, :3], axis=0)
                    second_scale = np.linalg.norm(second[:3, :3], axis=0)
                    # rotation_basis と同じX軸へ鏡映を割り当て、TRSの符号を残す。
                    first_scale[0] = np.copysign(
                        first_scale[0], np.linalg.det(first[:3, :3])
                    )
                    second_scale[0] = np.copysign(
                        second_scale[0], np.linalg.det(second[:3, :3])
                    )
                    local = local_matrix(
                        {
                            "rotation": q,
                            "translation": (1 - weight) * first[:3, 3]
                            + weight * second[:3, 3],
                            "scale": (1 - weight) * first_scale + weight * second_scale,
                        }
                    )
            result[i] = local if parent is None else result[parent] @ local
        return result

    def translate_body(self, worlds, offset):
        moving = {self.bones["hips"]}
        for node in self.order:
            if node in moving or self.parents.get(node) in moving:
                worlds[node][:3, 3] += offset
                moving.add(node)

    def rotate_branch(self, worlds, joint, rotation):
        pivot = worlds[joint][:3, 3]
        change = np.eye(4)
        change[:3, :3], change[:3, 3] = rotation, pivot - rotation @ pivot
        affected = {joint}
        for i in self.order:
            if i == joint or self.parents.get(i) in affected:
                worlds[i] = change @ worlds[i]
                affected.add(i)

    def settle_pelvis(self, worlds, targets):
        # 両足の到達球の交差に腰を収める。後から片脚だけを直して反対側の軸足を外さない。
        spheres = []
        for side, target in targets.items():
            hip, knee, ankle = [
                worlds[self.bones[side + n]][:3, 3]
                for n in ("UpperLeg", "LowerLeg", "Foot")
            ]
            reach = np.linalg.norm(knee - hip) + np.linalg.norm(ankle - knee)
            spheres.append((hip - target[:3, 3], reach))
        move = np.zeros(3)
        for _ in range(16):
            changed = False
            for delta, reach in spheres:
                v = delta + move
                distance = np.linalg.norm(v)
                if distance > reach + 1e-8:
                    move -= v * ((distance - reach) / distance)
                    changed = True
            if not changed:
                break
        if np.any(move):
            for i, matrix in worlds.items():
                pose = matrix.copy()
                pose[:3, 3] += move
                worlds[i] = pose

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


def _warp_progress(progress: float, beat_map) -> float:
    """拍ごとの区分単調3次エルミート(PCHIP)補間で、音楽の拍とモーションの拍を滑らかに一致させる。"""
    p = max(0.0, min(1.0, float(progress)))
    if not beat_map or len(beat_map) < 2:
        return p
    xs = [float(pt[0]) for pt in beat_map]
    ys = [float(pt[1]) for pt in beat_map]
    if p <= xs[0]:
        return ys[0]
    if p >= xs[-1]:
        return ys[-1]
    n = len(xs)
    hs = [xs[i + 1] - xs[i] for i in range(n - 1)]
    ds = [(ys[i + 1] - ys[i]) / max(1e-12, hs[i]) for i in range(n - 1)]
    # Fritsch-Carlson 単調勾配（オーバーシュート・逆再生を完全に防ぐ）
    m = [0.0] * n
    m[0] = ds[0]
    m[-1] = ds[-1]
    for i in range(1, n - 1):
        if ds[i - 1] * ds[i] <= 0.0:
            m[i] = 0.0
        else:
            w1 = 2.0 * hs[i] + hs[i - 1]
            w2 = hs[i] + 2.0 * hs[i - 1]
            m[i] = (w1 + w2) / (w1 / ds[i - 1] + w2 / ds[i])
    # 区間検索
    lo = 0
    for i in range(n - 1):
        if xs[i] <= p <= xs[i + 1]:
            lo = i
            break
    h = max(1e-12, hs[lo])
    t = (p - xs[lo]) / h
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return float(max(0.0, min(1.0, h00 * ys[lo] + h10 * h * m[lo] + h01 * ys[lo + 1] + h11 * h * m[lo + 1])))


def _quintic_smoothstep(u: float) -> float:
    t = max(0.0, min(1.0, float(u)))
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def upper_weight(name):
    if name == "hips" or name.endswith(("Leg", "Foot", "Toes")):
        return 0.0
    return {"spine": 0.3, "chest": 0.7}.get(name, 1.0)


def _smooth_clearance_arms(sk, result, clearance_frames, resets):
    """コライダー回避が働いた腕区間だけゼロ位相ガウシアン平滑化し、押し出し境界のカクつきを消す。"""
    n_frames = len(result)
    joint_idx = {node: idx for idx, node in enumerate(sk.joints)}
    weights = (0.10, 0.20, 0.40, 0.20, 0.10)
    bounds = [0] + [r for r in resets if 0 < r < n_frames] + [n_frames]

    def _mat4(f, node):
        m = np.eye(4)
        m[:3] = result[f, joint_idx[node]]
        return m

    for side in ("left", "right"):
        active = clearance_frames.get(side)
        if not active or not all(side + p in sk.bones for p in ("UpperArm", "LowerArm", "Hand")):
            continue
        arm_nodes = [sk.bones[side + p] for p in ("UpperArm", "LowerArm", "Hand")]
        ua_parent = sk.parents.get(arm_nodes[0])
        if ua_parent is None or ua_parent not in joint_idx:
            continue
        # UpperArm配下の全ジョイント（前腕・手首・指）をトポロジカル順で集める
        sub_set = {arm_nodes[0]}
        sub_nodes = []
        for node in sk.joints:
            if node in sub_set or sk.parents.get(node) in sub_set:
                sub_set.add(node)
                sub_nodes.append(node)
        if any(sk.parents.get(n) not in joint_idx for n in sub_nodes):
            continue

        for lo, hi in zip(bounds, bounds[1:]):
            seg_active = [f for f in active if lo <= f < hi]
            if not seg_active or hi - lo < 3:
                continue
            target_set = {
                max(lo, min(hi - 1, f + d))
                for f in seg_active
                for d in (-2, -1, 0, 1, 2)
            }
            needed = {
                max(lo, min(hi - 1, f + d))
                for f in target_set
                for d in (-2, -1, 0, 1, 2)
            }
            # 必要フレームのローカル変換をキャッシュ
            locals_by_f = {}
            quats_by_f = {}
            trs_by_f = {}
            for f in needed:
                w_cache = {n: _mat4(f, n) for n in sub_nodes}
                w_cache[ua_parent] = _mat4(f, ua_parent)
                loc_map = {}
                for n in sub_nodes:
                    p = sk.parents[n]
                    loc_map[n] = np.linalg.solve(w_cache[p], w_cache[n])
                locals_by_f[f] = loc_map
                q_map = {}
                t_map = {}
                for n in arm_nodes:
                    lm = loc_map[n]
                    q_map[n] = quaternion(rotation_basis(lm))
                    sc = np.linalg.norm(lm[:3, :3], axis=0)
                    sc[0] = np.copysign(sc[0], np.linalg.det(lm[:3, :3]))
                    t_map[n] = (lm[:3, 3].copy(), sc)
                quats_by_f[f] = q_map
                trs_by_f[f] = t_map

            # 1パスゼロ位相ガウシアンで腕ボーンのローカル回転を滑らかに連続化
            next_q = dict(quats_by_f)
            for f in target_set:
                idxs = [max(lo, min(hi - 1, f + d)) for d in (-2, -1, 0, 1, 2)]
                q_out_map = {}
                for n in arm_nodes:
                    q0 = quats_by_f[f][n]
                    acc = np.zeros(4, dtype=np.float64)
                    for w, j in zip(weights, idxs):
                        qj = quats_by_f[j][n]
                        if float(qj @ q0) < 0.0:
                            qj = -qj
                        acc += w * qj
                    an = float(np.linalg.norm(acc))
                    q_out_map[n] = (acc / an) if an > 1e-8 else q0
                next_q[f] = q_out_map

            def _apply_q_map(f, q_map):
                w_out = {ua_parent: _mat4(f, ua_parent)}
                loc_map = locals_by_f[f]
                for n in sub_nodes:
                    p = sk.parents[n]
                    if n in q_map:
                        trans, sc = trs_by_f[f][n]
                        lm = local_matrix({"rotation": q_map[n], "translation": trans, "scale": sc})
                    else:
                        lm = loc_map[n]
                    w_out[n] = w_out[p] @ lm
                return w_out

            for f in sorted(target_set):
                w_smooth = _apply_q_map(f, next_q[f])
                for n in sub_nodes:
                    result[f, joint_idx[n]] = w_smooth[n][:3]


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
        self.grid = scene.music_grid
        self.sources = {}
        self.travel = {}
        self.in_place = set()
        hashes = {}
        model = scene.node_models[key]
        for name, spec in self.doc["sources"].items():
            with location(f"$.sources.{name}"):
                if "phrase" in spec:
                    from phrase_motion import PhraseClip
                    rel = os.path.relpath(path.parent / spec["phrase"], scene.path.parent)
                    asset = scene.asset(rel, f"$.sources.{name}.phrase")
                    clip = PhraseClip(self.skeleton, asset, spec)
                    require(clip.source_hash == scene.hashes[rel], f"$.sources.{name}", "読み込み中に採取フレーズが更新されました")
                    self.sources[name] = clip
                    if not clip.has_root_translation:
                        self.in_place.add(name)
                    hashes[name] = clip.source_hash
                    continue
                if "authored" in spec:
                    from move_library import MOVES
                    require(spec["authored"]["move"] in MOVES, f"$.sources.{name}.authored.move", "未登録の自前ムーブです")
                    self.sources[name] = spec
                    self.in_place.add(name)
                    hashes[name] = fingerprint(spec)
                    continue
                rel = os.path.relpath(path.parent / spec["file"], scene.path.parent)
                asset = scene.asset(rel, f"$.sources.{name}.file")
                if spec.get("animation"):
                    source = HumanoidAnimation(
                        Model(asset), spec["animation"], self.fps
                    )
                else:
                    source = BVH(asset, spec.get("positionMode", "absolute"), spherical=True)
                require(
                    source.source_hash == scene.hashes[rel],
                    f"$.sources.{name}",
                    "読み込み中に素材が更新されました",
                )
                self.sources[name] = motion_clip(
                    model, {"preset": "auto", **spec, "ground": False}, source
                )
                if spec.get("inPlace"):
                    clip = self.sources[name]
                    name_hip = clip.mapping["hips"]
                    motion = source.pose(clip.last)[name_hip][:3, 3] - clip.origin
                    delta = clip.rig.scale * (clip.rig.yaw @ motion)
                    delta[1] = 0
                    self.travel[name] = delta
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
                    require(
                        kind == "upper" or "fadeFrames" not in entry, label,
                        "fadeFrames は上半身トラックで指定してください",
                    )
                    if "beatMap" in entry:
                        bm = entry["beatMap"]
                        require(
                            bm[0][0] == 0
                            and bm[-1][0] == 1
                            and all(
                                bm[k][0] < bm[k + 1][0] and bm[k][1] <= bm[k + 1][1]
                                for k in range(len(bm) - 1)
                            ),
                            label + ".beatMap",
                            "beatMap は入力が厳密増加・出力が非減少の [0,?]〜[1,?] で指定してください",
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
        self.stage_center = self.doc.get("stageCenter")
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
        from motion_layers import MotionLayers

        self.layers = MotionLayers(self, scene, key, path)
        if "formation" in scene.doc:
            self.placement = lambda f: scene.frame_inputs(f, with_motion=False)[3][key]
        else:
            # 対象ノードと祖先チェーンだけの変換を直接評価し、シーン内全ノード評価の無駄を省く。
            ancestors = []
            cur = key
            while cur is not None:
                ancestors.append(cur)
                cur = scene.nodes[cur].get("parent")
            ancestors.reverse()
            from animation import unit as _unit

            def _eval_ancestors(f, _anc=ancestors, _scene=scene):
                world = None
                for k in _anc:
                    trs = _scene.evaluated(
                        ("transform", k), _scene.transforms[k].at(f), f
                    )
                    if _scene.timeline and any(
                        path[0] == "rotation"
                        for path, _ in _scene.timeline.groups.get(("transform", k), ())
                    ):
                        with location(f"$.nodes.{k}.rotation@{f}"):
                            trs["rotation"] = _unit(
                                np.asarray(trs["rotation"], dtype=float)
                            )
                    local = local_matrix(trs)
                    world = local if world is None else world @ local
                return world

            if all(scene._is_transform_static(k) for k in ancestors):
                _cached = [None]

                def _static_placement(f, _c=_cached, _ev=_eval_ancestors):
                    if _c[0] is None:
                        _c[0] = _ev(0)
                    return _c[0]

                self.placement = _static_placement
            else:
                self.placement = _eval_ancestors
        chain = scene.spring_motion(key) if self.lock is not None else None
        sources = (
            "motion.py",
            "animation.py",
            "choreography.py",
            "scene.py",
            "timeline.py",
            "motion_layers.py",
            "gltf.py",
            "move_library.py",
            "phrase_motion.py",
            "body_proxy.py",
            "performance.py",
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
                self.layers.hashes,
                self.layers.camera_input,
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
        raw_progress = float((self.beats[frame] - self.beats[start]) / span)
        progress = _warp_progress(raw_progress, entry.get("beatMap"))
        from phrase_motion import PhraseClip
        if isinstance(clip, PhraseClip):
            return clip.at(progress)
        if isinstance(clip, dict):
            from move_library import evaluate
            return evaluate(self.skeleton, clip["authored"], progress, clip["beats"])
        start_time = clip.first * clip.bvh.step
        end_time = clip.last * clip.bvh.step
        if isinstance(clip.bvh, HumanoidAnimation):
            duration = clip.bvh.animation.duration
            start_time, end_time = min(start_time, duration), min(end_time, duration)
        worlds, _ = clip.at(float(progress) * (end_time - start_time), False)
        if entry["source"] in self.travel:
            self.skeleton.translate_body(worlds, -self.travel[entry["source"]] * float(progress))
        return worlds

    def evaluate(self, frame, offsets):
        sk = self.skeleton
        worlds = None
        for kind, segments in self.tracks.items():
            active = [(j, s) for j, s in enumerate(segments) if s[0] <= frame < s[1]]
            track = None
            for j, segment in active:
                pose = self.sampled(segment, frame)
                fade_frames = segment[2].get("fadeFrames", 0)
                if fade_frames:
                    edge = min(frame - segment[0], segment[1] - frame) / fade_frames
                    if edge < 1:
                        # ジェスチャーの入り・抜けを、その時刻に踊っているベースへ接続する。
                        weight = edge * edge * (3 - 2 * edge)
                        pose = sk.blend(worlds, pose, lambda name: weight)
                if kind == "base":
                    if j not in offsets:
                        delta = np.zeros(3)
                        if (
                            track is not None
                            and segment[2]["source"] not in self.travel
                        ):
                            prev_src = segments[j - 1][2]["source"] if j > 0 else None
                            if (
                                segment[2]["source"] in self.in_place
                                and prev_src in self.in_place
                            ):
                                # 連続するその場振付同士では先行区間の到達基準オフセットのみを引き継ぎ、揺れ差分を累積させない
                                delta = offsets.get(j - 1, np.zeros(3)).copy()
                            else:
                                hip = sk.bones["hips"]
                                delta = track[hip][:3, 3] - pose[hip][:3, 3]
                                delta[1] = 0
                                if self.stage_center:
                                    rate = float(self.stage_center.get("returnRate", 0.35))
                                    max_r = float(self.stage_center.get("maxRadius", 0.45))
                                    delta = delta * max(0.0, 1.0 - rate)
                                    horiz = math.hypot(float(delta[0]), float(delta[2]))
                                    if horiz > max_r and horiz > 1e-8:
                                        delta[0] *= max_r / horiz
                                        delta[2] *= max_r / horiz
                        offsets[j] = delta
                    if np.any(offsets[j]):
                        sk.translate_body(pose, offsets[j])
                if track is None:
                    track = pose
                else:
                    start = segment[0]
                    stop = segments[j - 1][1]
                    u = float(
                        (self.beats[frame] - self.beats[start])
                        / (self.beats[stop] - self.beats[start])
                    )
                    # C2連続5次スムースステップで切り替え開始・終了の速度折れ(ロボット感)を解消
                    mix = _quintic_smoothstep(u)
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
                    poses = np.frombuffer(decoded[1], "<f8", count=size).reshape(
                        self.frames, -1, 3, 4
                    )
                    self.contact_flags = np.frombuffer(
                        decoded[1], np.uint8, offset=size * 8
                    ).reshape(self.frames, 2, 2)
                    self.data = poses
        return self.data

    def pose(self, frame):
        if self.load() is None:
            raise ValueError(
                "振付ベイクがありません。cpu-render bake を実行してください"
            )
        first = int(frame)
        require(0 <= frame < self.frames, "$.frame", "振付の評価時刻が尺の外です")
        fraction = frame - first
        second = min(first + 1, self.frames - 1)
        if fraction and first != second and second not in self.resets:
            return self.skeleton.blend(
                self.pose(first), self.pose(second), lambda name: fraction
            )
        sk = self.skeleton
        animated = dict(zip(sk.joints, self.data[first]))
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
        if frame != int(frame):
            pose = self.pose(frame)
            return hashlib.sha256(
                np.asarray([pose[i][:3] for i in self.skeleton.joints], "<f8")
            ).hexdigest()
        return hashlib.sha256(self.data[int(frame)]).hexdigest()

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
        offsets, contacts, previous, releasing = {}, {}, {}, {}
        last_leg_delta = {}
        clearance_state = {}
        clearance_frames = {"left": set(), "right": set()}
        prev_upper_rot = {}
        upper_probe_bones = tuple(
            b
            for b in ("spine", "chest", "leftUpperArm", "rightUpperArm")
            if b in sk.bones
        )
        for f in range(self.frames):
            worlds = self.evaluate(f, offsets)
            dance_vel_deg_s = 0.0
            if self.layers.performances and upper_probe_bones:
                if f in self.resets:
                    prev_upper_rot.clear()
                cur_upper_rot = {
                    b: rotation_basis(sk.local(worlds, sk.bones[b]))
                    for b in upper_probe_bones
                }
                if prev_upper_rot:
                    max_ang = 0.0
                    for b, r_cur in cur_upper_rot.items():
                        r_prev = prev_upper_rot.get(b)
                        if r_prev is not None:
                            tr = float(np.trace(r_prev.T @ r_cur))
                            ang = math.degrees(
                                math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5)))
                            )
                            if ang > max_ang:
                                max_ang = ang
                    dance_vel_deg_s = max_ang * self.fps
                prev_upper_rot = cur_upper_rot
            if self.layers.tracks:
                worlds = dict(worlds)
                self.layers.apply(
                    worlds,
                    f,
                    after_ik=False,
                    dance_velocity_deg_s=dance_vel_deg_s,
                )
            if self.lock is not None:
                worlds = dict(worlds)
                raw_before_lock = {k: v.copy() for k, v in worlds.items()}
                mat = self.placement(f)
                inv = np.linalg.inv(mat)
                if f in self.resets:
                    contacts.clear()
                    previous.clear()
                    releasing.clear()
                    last_leg_delta.clear()
                release_frames = int(self.lock.get("releaseFrames", 5))
                base_height = float(self.lock.get("height", 0.055))
                base_speed = float(self.lock.get("maxSpeed", 0.35))
                floor_y = float(self.lock.get("floor", 0))
                for index, side in enumerate(("left", "right")):
                    foot, toe = [worlds[sk.bones[side + p]] for p in ("Foot", "Toes")]
                    heel_point = (mat @ foot @ sk.soles[side + "Foot"])[:3]
                    toe_point = (mat @ toe @ sk.soles[side + "Toes"])[:3]
                    points = np.stack((heel_point, toe_point))
                    speeds = (
                        np.linalg.norm(points - previous.get(side, points), axis=1)
                        * self.fps
                    )
                    # ヒステリシス付き接地判定（閾値付近での1コマチャタリングを防止）
                    was_planted = side in contacts
                    h_lim = floor_y + (base_height * 1.25 if was_planted else base_height)
                    v_lim = base_speed * 1.30 if was_planted else base_speed
                    contact = bool(
                        np.any((points[:, 1] <= h_lim) & (speeds <= v_lim))
                    )
                    flags[f, index, 0] = contact
                    previous[side] = points
                    if contact:
                        contacts.setdefault(side, (mat @ foot, mat @ toe))
                        releasing.pop(side, None)
                    else:
                        prev_anchor = contacts.pop(side, None)
                        if prev_anchor is not None and release_frames > 0 and side in last_leg_delta:
                            releasing[side] = {"deltas": last_leg_delta[side], "age": 0}
                targets = {side: inv @ anchor for side, (anchor, _) in contacts.items()}
                sk.settle_pelvis(worlds, targets)
                for index, side in enumerate(("left", "right")):
                    if side not in targets:
                        continue
                    target = targets[side]
                    planted = sk.plant(
                        worlds, side, target[:3, 3], rotation_basis(target)
                    )
                    flags[f, index, 1] = planted
                    if not planted:
                        last_leg_delta.pop(side, None)
                    if planted:
                        toe_node = sk.bones[side + "Toes"]
                        orientation = rotation_basis(inv @ contacts[side][1])
                        sk.rotate_branch(
                            worlds,
                            toe_node,
                            orientation @ rotation_basis(worlds[toe_node]).T,
                        )
                        # 最終接地コマでの各脚ボーンのIK補正回転差分を保存（離地時の慣性減衰に使用）
                        deltas = {}
                        for part in ("UpperLeg", "LowerLeg", "Foot", "Toes"):
                            bnode = sk.bones[side + part]
                            r_raw = rotation_basis(sk.local(raw_before_lock, bnode))
                            r_ik = rotation_basis(sk.local(worlds, bnode))
                            deltas[bnode] = quaternion(r_raw.T @ r_ik)
                        last_leg_delta[side] = deltas
                # 離地直後の脚IK差分を5次スムースステップでゼロへ減衰（IK到達外スナップを起こさない慣性リリース）
                ident_q = np.array([0.0, 0.0, 0.0, 1.0])
                for side in list(releasing):
                    info = releasing[side]
                    info["age"] += 1
                    if info["age"] > release_frames:
                        releasing.pop(side, None)
                        continue
                    t_rel = info["age"] / float(release_frames + 1)
                    keep = 1.0 - _quintic_smoothstep(t_rel)
                    if keep <= 1e-4:
                        releasing.pop(side, None)
                        continue
                    deltas = info["deltas"]
                    for part in ("UpperLeg", "LowerLeg", "Foot", "Toes"):
                        bnode = sk.bones[side + part]
                        if bnode not in deltas:
                            continue
                        dq = slerp(ident_q, deltas[bnode], keep)
                        local_rot = local_matrix({"rotation": dq})[:3, :3]
                        parent = sk.parents.get(bnode)
                        p_basis = rotation_basis(worlds[parent]) if parent is not None else np.eye(3)
                        cur_basis = rotation_basis(sk.local(worlds, bnode))
                        world_delta = p_basis @ cur_basis @ local_rot @ cur_basis.T @ p_basis.T
                        sk.rotate_branch(worlds, bnode, world_delta)
            if self.layers.tracks:
                self.layers.apply(
                    worlds,
                    f,
                    after_ik=True,
                    dance_velocity_deg_s=dance_vel_deg_s,
                )
            if f in self.resets:
                clearance_state.clear()
            if sk.proxy is not None and all(
                s + b in sk.bones
                for s in ("left", "right")
                for b in ("UpperArm", "LowerArm", "Hand")
            ):
                from body_proxy import resolve_arm_clearances

                worlds = dict(worlds)
                active_sides = resolve_arm_clearances(sk, worlds, sk.proxy, margin=0.015, state=clearance_state)
                if active_sides:
                    for side in active_sides:
                        clearance_frames[side].add(f)
            result[f] = [worlds[i][:3] for i in sk.joints]
        if any(clearance_frames.values()) and self.frames >= 3:
            _smooth_clearance_arms(sk, result, clearance_frames, self.resets)
        publish(self.path, pack(self.header, result, flags))
        self.contact_flags = flags
        self.data = result
        return report | {"status": "baked"}
