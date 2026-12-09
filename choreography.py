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


# Opus §1-1 部位カスケード（体幹→肩→上腕→前腕→手首→指のオーバーラッピング・アクション）
_CASCADE_CORE_BONES = frozenset({"hips", "spine", "chest", "upperChest"})


def _cascade_offset_f(name: str) -> float:
    if name in ("hips", "spine"):
        return -2.0
    if name in ("chest", "upperChest"):
        return -1.0
    if name.endswith("Shoulder"):
        return 0.0
    if name.endswith("UpperArm"):
        return 1.0
    if name.endswith("LowerArm"):
        return 2.0
    if name.endswith("Hand"):
        return 3.0
    if any(f in name for f in ("Thumb", "Index", "Middle", "Ring", "Little")):
        return 4.0
    if name in ("neck", "head"):
        return 0.5
    return 0.0


def _cubic_smoothstep(u: float) -> float:
    t = max(0.0, min(1.0, float(u)))
    return t * t * (3.0 - 2.0 * t)


def _cascade_weight(name: str, local_f: float, n_frames: float) -> float:
    """クロスフェード区間 [0..n_frames] 内でボーン階層ごとの遅延付き smoothstep (ピーク係数1.5) を返す。"""
    n_total = max(1.0, float(n_frames))
    # 部位順を配置できない極短重なりでは共通 smoothstep へフォールバックし、終端到達を保証する
    if n_total < 6.0:
        return _cubic_smoothstep(local_f / n_total)
    n_bone = min(n_total, max(4.0, round(n_total * 0.6))) if name in _CASCADE_CORE_BONES else n_total
    off = _cascade_offset_f(name)
    if off > 0.0:
        delay = min(off * 0.75, n_bone * 0.45)
        n_eff = max(1.0, n_bone - delay)
        u = (local_f - delay) / n_eff
    elif off < 0.0:
        u = (local_f - off * 0.5) / n_bone
    else:
        u = local_f / n_bone
    return _cubic_smoothstep(u)


def _match_damping_scale(bone_name: str, rules: dict) -> float:
    if bone_name in rules:
        return float(rules[bone_name])
    for suffix in ("Shoulder", "UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot", "Toes"):
        if bone_name.endswith(suffix):
            key = suffix[0].lower() + suffix[1:]
            if key in rules:
                return float(rules[key])
    if any(f in bone_name for f in ("Thumb", "Index", "Middle", "Ring", "Little")):
        if "fingers" in rules:
            return float(rules["fingers"])
    return 1.0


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
                if asset.name.endswith(("motion_bank.json", "motion_bank.npz")):
                    source = MotionBankSource(asset, clip_name=spec.get("animation"), model=model)
                elif spec.get("animation"):
                    source = HumanoidAnimation(
                        Model(asset), spec["animation"], self.fps
                    )
                else:
                    source = BVH(asset, spec.get("positionMode", "absolute"), spherical=True)
                require(
                    getattr(source, "file_hash", source.source_hash) == scene.hashes[rel],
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
                    if clip.mirror:
                        delta = delta.copy()
                        delta[0] = -delta[0]
                    delta[1] = 0
                    self.travel[name] = delta
                hashes[name] = (
                    f"{source.source_hash}:mirror"
                    if spec.get("mirror")
                    else source.source_hash
                )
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
        self._seg_cache = {}

    def beat(self, f):
        return self.grid.beat(rational(f) / self.grid.fps)

    def frame(self, spec):
        return int(round(self.grid.time(spec) * self.grid.fps))

    def _raw_sampled(self, segment, frame):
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
        if entry.get("loop") and end_time > start_time:
            # シームレスループ: loopPhase は素材のサンプル間隔(bvh.step)、経過フレーム adv はシーン FPS で秒換算
            clip_dt = max(1e-6, float(clip.bvh.step))
            period_t = max(clip_dt, end_time - start_time)
            phase_t = float(entry.get("loopPhase", 0)) * clip_dt
            freeze = max(0, int(entry.get("loopFreezeIn", 0)))
            local_f = max(0.0, float(frame - start))
            if freeze > 0 and local_f < freeze:
                adv = local_f * 0.5
            else:
                adv = freeze * 0.5 + max(0.0, local_f - freeze)
            adv_t = adv / float(self.fps)
            rel_t = (phase_t + adv_t) % period_t
            worlds, _ = clip.at(rel_t, False)
            # 先に末尾側の進行分移動補正を済ませてから先頭姿勢(進捗0)とブレンドする
            if entry["source"] in self.travel:
                self.skeleton.translate_body(
                    worlds,
                    -self.travel[entry["source"]] * (rel_t / period_t),
                )
            seam_t = min(3.0 * clip_dt, period_t * 0.25)
            if period_t > 4.0 * clip_dt and rel_t > period_t - seam_t:
                w_seam = _cubic_smoothstep((rel_t - (period_t - seam_t)) / seam_t)
                head_worlds, _ = clip.at(0.0, False)
                worlds = self.skeleton.blend(worlds, head_worlds, lambda _name, _w=w_seam: _w)
            return worlds
        worlds, _ = clip.at(float(progress) * (end_time - start_time), False)
        if entry["source"] in self.travel:
            self.skeleton.translate_body(worlds, -self.travel[entry["source"]] * float(progress))
        return worlds

    def _build_processed_segment(self, seg_key, segment):
        """セグメント全体のゼロ位相ローパス振幅ダンピング / rootYScale / あご上げソフトクランプを一括計算する。"""
        start, end, entry = segment
        n = end - start
        raw = [self._raw_sampled(segment, start + k) for k in range(n)]
        if n <= 1:
            return raw
        sk = self.skeleton
        damping = entry.get("damping") or {}
        bone_rules = damping.get("bones") or {}
        win = int(damping.get("windowFrames", 20))
        root_xz_scale = float(damping.get("rootXZ", 1.0))
        root_y_scale = float(entry.get("rootYScale", 1.0))
        chin_clamp_deg = damping.get("chinUpClampDeg")
        hip_node = sk.bones.get("hips")

        # 対象ボーンのローカル回転列を抽出し、半球符号を揃えて移動平均 q_lp を算出
        damped_local_rots = {}
        for i in sk.joints:
            bname = sk.names[i]
            s = _match_damping_scale(bname, bone_rules)
            if s >= 0.999:
                continue
            qs = np.empty((n, 4), dtype=np.float64)
            for k in range(n):
                q = quaternion(rotation_basis(sk.local(raw[k], i)))
                if k > 0 and float(np.dot(q, qs[k - 1])) < 0.0:
                    q = -q
                qs[k] = q
            out_q = np.empty_like(qs)
            for k in range(n):
                lo, hi = max(0, k - win), min(n, k + win + 1)
                q_mean = np.mean(qs[lo:hi], axis=0)
                nrm = float(np.linalg.norm(q_mean))
                q_lp = q_mean / nrm if nrm > 1e-9 else qs[k]
                out_q[k] = slerp(q_lp, qs[k], s)
            damped_local_rots[i] = out_q

        # root XZ / Y のダンピング
        hip_pos = None
        if hip_node is not None and (root_xz_scale < 0.999 or abs(root_y_scale - 1.0) > 1e-6):
            raw_hip = np.array([raw[k][hip_node][:3, 3] for k in range(n)], dtype=np.float64)
            hip_pos = raw_hip.copy()
            if root_xz_scale < 0.999:
                for k in range(n):
                    lo, hi = max(0, k - win), min(n, k + win + 1)
                    lp_xz = np.mean(raw_hip[lo:hi, [0, 2]], axis=0)
                    hip_pos[k, 0] = lp_xz[0] + root_xz_scale * (raw_hip[k, 0] - lp_xz[0])
                    hip_pos[k, 2] = lp_xz[1] + root_xz_scale * (raw_hip[k, 2] - lp_xz[1])
            if abs(root_y_scale - 1.0) > 1e-6:
                base_y = float(np.median(raw_hip[:, 1]))
                hip_pos[:, 1] = base_y + root_y_scale * (raw_hip[:, 1] - base_y)

        # 前向き運動学で再構築 + あご上げソフトクランプ
        out = []
        head_node = sk.bones.get("head")
        for k in range(n):
            if damped_local_rots or hip_pos is not None:
                worlds = {}
                for i in sk.order:
                    parent = sk.parents.get(i)
                    if i in damped_local_rots or (i == hip_node and hip_pos is not None):
                        loc = sk.local(raw[k], i)
                        rot_q = damped_local_rots[i][k] if i in damped_local_rots else quaternion(rotation_basis(loc))
                        scale_v = np.linalg.norm(loc[:3, :3], axis=0)
                        scale_v[0] = np.copysign(scale_v[0], np.linalg.det(loc[:3, :3]))
                        trans_v = loc[:3, 3].copy()
                        if i == hip_node and hip_pos is not None and parent is None:
                            trans_v = hip_pos[k]
                        local = local_matrix({"rotation": rot_q, "translation": trans_v, "scale": scale_v})
                    else:
                        local = sk.local(raw[k], i)
                    worlds[i] = local if parent is None else worlds[parent] @ local
                if hip_node is not None and hip_pos is not None and sk.parents.get(hip_node) is not None:
                    delta = hip_pos[k] - worlds[hip_node][:3, 3]
                    sk.translate_body(worlds, delta)
            else:
                worlds = {i: m.copy() for i, m in raw[k].items()}

            if chin_clamp_deg is not None and head_node is not None:
                from motion import axis_rotation

                basis = rotation_basis(worlds[head_node], preserve_reflection=True)
                fwd_y = float(np.clip(basis[1, 2], -1.0, 1.0))
                up_rad = math.asin(fwd_y)
                if up_rad > 0.0:
                    lim = math.radians(float(chin_clamp_deg))
                    target_up = lim * math.tanh(up_rad / max(1e-6, lim))
                    excess = up_rad - target_up
                    if excess > 1e-6:
                        sk.rotate_branch(worlds, head_node, basis @ axis_rotation("X", excess) @ basis.T)
            out.append(worlds)
        return out

    def sampled(self, segment, frame, seg_key=None):
        start, _, entry = segment
        if entry.get("damping") or "rootYScale" in entry:
            key = seg_key if seg_key is not None else id(entry)
            cached = self._seg_cache.get(key)
            if cached is None:
                cached = self._build_processed_segment(key, segment)
                self._seg_cache[key] = cached
            idx = max(0, min(len(cached) - 1, int(frame - start)))
            return {i: m.copy() for i, m in cached[idx].items()}
        return self._raw_sampled(segment, frame)

    def evaluate(self, frame, offsets):
        sk = self.skeleton
        worlds = None
        for kind, segments in self.tracks.items():
            active = [(j, s) for j, s in enumerate(segments) if s[0] <= frame < s[1]]
            track = None
            for j, segment in active:
                pose = self.sampled(segment, frame, seg_key=(kind, j))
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
                    if segment[2].get("cascade"):
                        local_f = float(frame - start)
                        n_fade = max(1.0, float(stop - start))
                        track = sk.blend(
                            track,
                            pose,
                            lambda name, _lf=local_f, _nf=n_fade: _cascade_weight(name, _lf, _nf),
                        )
                    else:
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
        floor_bias_curve = None
        prev_upper_rot = {}
        upper_probe_bones = tuple(
            b
            for b in ("spine", "chest", "leftUpperArm", "rightUpperArm")
            if b in sk.bones
        )
        self.layers.reset_state()

        def _evict_expired_seg_cache(cur_frame):
            if not self._seg_cache:
                return
            expired = [
                k
                for k in self._seg_cache
                if isinstance(k, tuple)
                and len(k) == 2
                and k[0] in self.tracks
                and self.tracks[k[0]][k[1]][1] <= cur_frame
            ]
            for k in expired:
                del self._seg_cache[k]

        try:
            # groundSnap が有効なときは全フレームの足裏高さを事前サンプリングし、
            # 毎フレーム上下に歪めず「緩やかな定数床オフセット」だけを静かに差し引く
            if self.lock is not None and self.lock.get("groundSnap"):
                floor_y0 = float(self.lock.get("floor", 0))
                raw_min_ys = np.zeros(self.frames, dtype=np.float64)
                tmp_offsets = {}
                for ff in range(self.frames):
                    _evict_expired_seg_cache(ff)
                    w0 = self.evaluate(ff, tmp_offsets)
                    m0 = self.placement(ff)
                    ys0 = [
                        float((m0 @ w0[sk.bones[s_side + s_part]] @ sk.soles[s_side + s_part])[1])
                        for s_side in ("left", "right")
                        for s_part in ("Foot", "Toes")
                        if (s_side + s_part) in sk.bones and (s_side + s_part) in sk.soles
                    ]
                    raw_min_ys[ff] = (min(ys0) - floor_y0) if ys0 else 0.0
                self._seg_cache.clear()
                # 各ベースセグメント区間ごとに下位5%点（靴底がめり込まないギリギリの床面）を定数オフセットとし、
                # 浮遊感と靴底めり込みの両方を防ぎつつ元ダンスの上下バウンスを100%無傷に保つ
                curve = np.full(self.frames, float(np.percentile(raw_min_ys, 5)), dtype=np.float64)
                for seg_s, seg_e, _ in self.tracks.get("base", []):
                    lo, hi = max(0, seg_s), min(self.frames, seg_e)
                    if hi > lo:
                        seg_bias = float(np.percentile(raw_min_ys[lo:hi], 5))
                        seg_bias = float(np.clip(seg_bias, -0.03, 0.25))
                        curve[lo:hi] = seg_bias
                # セグメント境界の段差を 15 フレーム移動平均で完全に滑らか化
                if self.frames >= 15:
                    k_w = 15
                    pad_c = np.pad(curve, k_w // 2, mode="edge")
                    curve = np.convolve(pad_c, np.ones(k_w) / k_w, mode="valid")
                floor_bias_curve = curve

            for f in range(self.frames):
                if f in self.resets:
                    self.layers.reset_state()
                # 評価を終えた区間の加工姿勢キャッシュを逐次解放し、長尺ベイクのメモリ肥大を防ぐ
                _evict_expired_seg_cache(f)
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
                    if floor_bias_curve is not None:
                        bias = float(floor_bias_curve[f])
                        if abs(bias) > 1e-6:
                            # self.rest を共有参照したまま書き換えないよう複製し、ステージ補正量をモデル座標へ変換
                            worlds = {k: v.copy() for k, v in worlds.items()}
                            delta_model = inv[:3, :3] @ np.array([0.0, -bias, 0.0])
                            sk.translate_body(worlds, delta_model)
                            raw_before_lock = {k: v.copy() for k, v in worlds.items()}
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
        finally:
            self._seg_cache.clear()
        if any(clearance_frames.values()) and self.frames >= 3:
            _smooth_clearance_arms(sk, result, clearance_frames, self.resets)
        publish(self.path, pack(self.header, result, flags))
        self.contact_flags = flags
        self.data = result
        return report | {"status": "baked"}


# ---------------------------------------------------------------------------
# Phase A: .motion_bank ローダー & 決定論的芝居モーション評価パイプライン
# ---------------------------------------------------------------------------

_DEFAULT_PARENT_MAP = {
    "hips": None,
    "spine": "hips",
    "chest": "spine",
    "upperChest": "chest",
    "neck": "upperChest",
    "head": "neck",
    "leftShoulder": "upperChest",
    "leftUpperArm": "leftShoulder",
    "leftLowerArm": "leftUpperArm",
    "leftHand": "leftLowerArm",
    "rightShoulder": "upperChest",
    "rightUpperArm": "rightShoulder",
    "rightLowerArm": "rightUpperArm",
    "rightHand": "rightLowerArm",
    "leftUpperLeg": "hips",
    "leftLowerLeg": "leftUpperLeg",
    "leftFoot": "leftLowerLeg",
    "leftToes": "leftFoot",
    "rightUpperLeg": "hips",
    "rightLowerLeg": "rightUpperLeg",
    "rightFoot": "rightLowerLeg",
    "rightToes": "rightFoot",
}


class MotionBankSource:
    """blender_migrate の .motion_bank (.json/.npz) を BVH 互換インターフェースで公開するアダプタ。"""

    def __init__(self, path, clip_name=None, parent_map=None, model=None):
        from blender_migrate import load_motion_bank

        self.bank = load_motion_bank(path)
        self.clip = self.bank.clip(clip_name)
        self.file_hash = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self.source_hash = f"{self.bank.source_hash}:{self.clip.name}"
        self.step = self.clip.step
        self.frames = np.arange(self.clip.frame_count, dtype=np.int64)
        self._bones = list(self.clip.bones)
        self._bone_index = {b: i for i, b in enumerate(self._bones)}
        self._model = model
        self._model_nodes = {}
        self._model_parents = {}
        self._model_rest = {}
        self._model_order = []
        if model is not None:
            self._model_order = list(model.world)
            self._model_parents = {
                c: i
                for i in self._model_order
                for c in model.doc["nodes"][i].get("children", [])
            }
            self._model_rest = {
                i: local_matrix(model.doc["nodes"][i]) for i in self._model_order
            }
            scene_nodes = set(self._model_order)
            name_to_idx = {
                model.doc["nodes"][i].get("name"): i
                for i in self._model_order
                if model.doc["nodes"][i].get("name")
            }
            # Prioritize real skin joints within the selected scene
            for skin in model.doc.get("skins", []):
                for j in skin.get("joints", []):
                    if j in scene_nodes:
                        jname = model.doc["nodes"][j].get("name")
                        if jname:
                            name_to_idx[jname] = j
            # Also map VRM 1.0 humanoid canonical bone names (e.g. leftUpperLeg)
            vrm_hb = (
                model.doc.get("extensions", {})
                .get("VRMC_vrm", {})
                .get("humanoid", {})
                .get("humanBones", {})
            )
            for hname, hinfo in vrm_hb.items():
                nidx = hinfo.get("node") if isinstance(hinfo, dict) else None
                if isinstance(nidx, int) and nidx in scene_nodes:
                    name_to_idx.setdefault(hname, nidx)
            lower_to_idx = {k.lower(): v for k, v in name_to_idx.items()}
            self._model_nodes = {}
            for b in self._bones:
                if b in name_to_idx:
                    self._model_nodes[b] = name_to_idx[b]
                elif b.lower() in lower_to_idx:
                    self._model_nodes[b] = lower_to_idx[b.lower()]
            self._idx_to_bone = {i: b for b, i in self._model_nodes.items()}
        pmap = dict(_DEFAULT_PARENT_MAP)
        if parent_map:
            pmap.update(parent_map)
        self.joints = []
        for b in self._bones:
            p = pmap.get(b)
            if p not in self._bone_index:
                p = None
            self.joints.append((p, b, np.zeros(3, dtype=np.float64), 0, ()))
        self._hips_name = next(
            (b for b in self._bones if b.lower() in ("hips", "pelvis", "root")),
            self._bones[0] if self._bones else "hips",
        )

    def bind_pose(self):
        if self._model is not None and self._model_nodes:
            return {
                b: self._model.world[self._model_nodes[b]].copy()
                if b in self._model_nodes
                else np.eye(4, dtype=np.float64)
                for b in self._bones
            }
        return {b: np.eye(4, dtype=np.float64) for b in self._bones}

    def pose(self, index):
        rots, hips_t = self.clip.sample_frame(float(index))
        if self._model is not None and self._model_nodes:
            worlds_idx = {}
            for i in self._model_order:
                local = self._model_rest[i]
                bname = self._idx_to_bone.get(i)
                if bname is not None:
                    bi = self._bone_index[bname]
                    delta = local_matrix({"rotation": rots[bi]})
                    local = local @ delta
                parent = self._model_parents.get(i)
                w = local if parent is None else worlds_idx[parent] @ local
                if bname == self._hips_name:
                    w = w.copy()
                    w[:3, 3] = hips_t
                worlds_idx[i] = w
            return {
                b: worlds_idx[self._model_nodes[b]]
                if b in self._model_nodes
                else np.eye(4, dtype=np.float64)
                for b in self._bones
            }
        worlds = {}
        for parent, name, _, _, _ in self.joints:
            bi = self._bone_index[name]
            trans = hips_t if name == self._hips_name else np.zeros(3, dtype=np.float64)
            local = local_matrix({"rotation": rots[bi], "translation": trans})
            worlds[name] = worlds[parent] @ local if parent in worlds else local
        return worlds


def quat_multiply(a, b):
    """glTF xyzw クォータニオンのハミルトン積 a * b を返す。"""
    ax, ay, az, aw = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx, by, bz, bw = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    q = np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def euler_to_matrix(angles_deg, order="XYZ"):
    """固定オイラー角順 (例: 'XYZ', 'YXZ', 'ZYX') から 3x3 回転行列を構築する。"""
    from motion import axis_rotation

    if len(order) != 3 or set(order) != {"X", "Y", "Z"}:
        raise ValueError(f"不正な Euler 回転順です: {order}")
    ang = np.asarray(angles_deg, dtype=np.float64)
    if ang.shape != (3,) or not np.isfinite(ang).all():
        raise ValueError(f"angles_deg は有限な3成分が必要です: {angles_deg}")
    axis_val = {"X": math.radians(float(ang[0])), "Y": math.radians(float(ang[1])), "Z": math.radians(float(ang[2]))}
    mat = np.eye(3, dtype=np.float64)
    for ax in order:
        mat = mat @ axis_rotation(ax, axis_val[ax])
    return mat


def euler_to_quaternion(angles_deg, order="XYZ"):
    """固定オイラー角順から正規化 xyzw クォータニオンを構築する。"""
    q = quaternion(euler_to_matrix(angles_deg, order=order))
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def scale_root_translation_xy(hips_translation, scale_xy, *, origin=None, up_axis="Y"):
    """rootScaleXY による水平ルート移動ダンピング（上下バウンス軸は完全無傷で維持）。

    up_axis='Y' (glTF 既定) では水平軸 (X, Z) をスケールし Y バウンスを保持する。
    up_axis='Z' (Blender Z-up) では水平軸 (X, Y) をスケールし Z バウンスを保持する。
    """
    arr = np.asarray(hips_translation, dtype=np.float64).copy()
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"hips_translation は (F, 3) 配列が必要です: {arr.shape}")
    if len(arr) == 0:
        return arr
    if isinstance(scale_xy, (tuple, list, np.ndarray)):
        sx, sy = float(scale_xy[0]), float(scale_xy[1])
    else:
        sx = sy = float(scale_xy)
    ref = arr[0].copy() if origin is None else np.asarray(origin, dtype=np.float64)
    if up_axis.upper() == "Y":
        ax0, ax1 = 0, 2
    elif up_axis.upper() == "Z":
        ax0, ax1 = 0, 1
    else:
        raise ValueError(f"up_axis は 'Y' または 'Z' を指定してください: {up_axis}")
    arr[:, ax0] = ref[ax0] + sx * (arr[:, ax0] - ref[ax0])
    arr[:, ax1] = ref[ax1] + sy * (arr[:, ax1] - ref[ax1])
    return arr


def _copy_pose(pose):
    if "rotations" in pose:
        out = {
            "rotations": {b: np.asarray(q, dtype=np.float64).copy() for b, q in pose["rotations"].items()},
        }
        if "hips_translation" in pose:
            out["hips_translation"] = np.asarray(pose["hips_translation"], dtype=np.float64).copy()
        return out
    return {b: np.asarray(q, dtype=np.float64).copy() for b, q in pose.items()}


def quintic_crossfade_poses(pose_a, pose_b, frame_in_fade, fade_frames=9):
    """5次スムースステップ (6u^5 - 15u^4 + 10u^3) + 半球連続 slerp で 2 姿勢をクロスフェードする。"""
    n_fade = max(1, int(fade_frames))
    u = float(frame_in_fade) / float(max(1, n_fade - 1)) if n_fade > 1 else 1.0
    w = _quintic_smoothstep(u)
    structured = "rotations" in pose_a or "rotations" in pose_b
    ra = pose_a["rotations"] if structured else pose_a
    rb = pose_b["rotations"] if structured else pose_b
    bones = sorted(set(ra.keys()) | set(rb.keys()))
    ident = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    rots = {}
    for b in bones:
        qa = np.asarray(ra.get(b, ident), dtype=np.float64)
        qb = np.asarray(rb.get(b, ident), dtype=np.float64)
        rots[b] = slerp(qa, qb, w)
    if not structured:
        return rots
    out = {"rotations": rots}
    if "hips_translation" in pose_a or "hips_translation" in pose_b:
        ta = np.asarray(pose_a.get("hips_translation", np.zeros(3)), dtype=np.float64)
        tb = np.asarray(pose_b.get("hips_translation", np.zeros(3)), dtype=np.float64)
        out["hips_translation"] = (1.0 - w) * ta + w * tb
    return out


def crossfade_clip_sequence(segments, *, fade_frames=9):
    """複数クリップの姿勢列を境界 fade_frames (既定 9f) の 5 次半球連続 slerp で連結する。"""
    if not segments:
        return []
    out = [_copy_pose(p) for p in segments[0]]
    for seg in segments[1:]:
        if not seg:
            continue
        k_fade = min(int(fade_frames), len(out), len(seg))
        if k_fade <= 0:
            out.extend(_copy_pose(p) for p in seg)
            continue
        tail_start = len(out) - k_fade
        for k in range(k_fade):
            out[tail_start + k] = quintic_crossfade_poses(
                out[tail_start + k], seg[k], k, fade_frames=k_fade
            )
        out.extend(_copy_pose(p) for p in seg[k_fade:])
    return out


def apply_acting_overlays(poses, overlays, *, fps=30.0, default_order="XYZ"):
    """部位別オイラー芝居加算レイヤー (spine, chest, head 等、固定 Euler 順) を適用する。"""
    n_frames = len(poses)
    out = [_copy_pose(p) for p in poses]
    if not overlays or n_frames == 0:
        return out

    for ov in overlays:
        bone = ov["bone"]
        start = max(0, int(ov.get("start", 0)))
        end = min(n_frames, int(ov.get("end", n_frames)))
        if start >= end:
            continue
        order = ov.get("order", default_order)
        wave = ov.get("wave", "constant")
        fade_f = max(0, int(ov.get("fadeFrames", 0)))
        angles = np.asarray(ov.get("anglesDeg", [0.0, 0.0, 0.0]), dtype=np.float64)
        end_angles = np.asarray(ov.get("endAnglesDeg", angles), dtype=np.float64)
        phase = float(ov.get("phase", 0.0))
        period_f = float(ov.get("periodFrames", 0.0))
        if period_f <= 0.0:
            freq_hz = float(ov.get("freqHz", 0.5))
            period_f = float(fps) / max(1e-6, freq_hz)

        span = max(1, end - start - 1)
        for f in range(start, end):
            local_f = f - start
            # 縁の 5 次フェードイン・アウト
            env = 1.0
            if fade_f > 0:
                if local_f < fade_f:
                    env = min(env, _quintic_smoothstep((local_f + 1) / float(fade_f + 1)))
                rem = (end - 1) - f
                if rem < fade_f:
                    env = min(env, _quintic_smoothstep((rem + 1) / float(fade_f + 1)))

            if wave == "constant":
                deg = angles * env
            elif wave == "sine":
                s = math.sin(2.0 * math.pi * (local_f / period_f) + phase)
                deg = angles * (s * env)
            elif wave == "ramp":
                u = _quintic_smoothstep(local_f / float(span))
                deg = ((1.0 - u) * angles + u * end_angles) * env
            elif wave == "pulse":
                s = 0.5 * (1.0 - math.cos(2.0 * math.pi * (local_f / float(max(1, end - start)))))
                deg = angles * (s * env)
            else:
                raise ValueError(f"未知の actingOverlay wave です: {wave}")

            dq = euler_to_quaternion(deg, order=order)
            rots = out[f]["rotations"] if "rotations" in out[f] else out[f]
            q_base = rots.get(bone, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
            q_new = quat_multiply(q_base, dq)
            if float(np.dot(q_new, q_base)) < 0.0:
                q_new = -q_new
            rots[bone] = q_new
    return out


def apply_bounce_preserving_grounding(
    poses,
    foot_heights,
    *,
    floor_y=0.0,
    percentile=5.0,
    smooth_window=15,
    anti_sink=True,
):
    """上下バウンスを無傷に保ちつつ床浮遊と靴底めり込み (anti-sink) を防ぐ接地補正。

    foot_heights: (F, 2) または (F,) の各フレーム最小足裏高さ [m]。
    Returns:
        (grounded_poses, applied_y_offsets)
    """
    n = len(poses)
    out = [_copy_pose(p) for p in poses]
    if n == 0:
        return out, np.zeros(0, dtype=np.float64)

    fh = np.asarray(foot_heights, dtype=np.float64)
    min_y = np.min(fh, axis=-1) if fh.ndim > 1 else fh.copy()
    if len(min_y) != n:
        raise ValueError(f"foot_heights の長さが poses と一致しません: {len(min_y)} != {n}")

    raw_excess = min_y - float(floor_y)
    base_bias = float(np.percentile(raw_excess, percentile))
    bias_curve = np.full(n, base_bias, dtype=np.float64)
    if smooth_window > 1 and n >= smooth_window:
        k = int(smooth_window)
        pad = np.pad(bias_curve, k // 2, mode="edge")
        bias_curve = np.convolve(pad, np.ones(k) / k, mode="valid")[:n]

    # 基準オフセット差し引き後、床より沈むフレームだけ anti-sink で持ち上げる
    offsets = -bias_curve
    if anti_sink:
        post_y = min_y + offsets
        sink = np.maximum(0.0, float(floor_y) - post_y)
        offsets = offsets + sink

    for f in range(n):
        if "hips_translation" in out[f]:
            out[f]["hips_translation"][1] += offsets[f]
    return out, offsets


def solve_two_bone_foot_lock_ik(
    hip_pos,
    knee_pos,
    ankle_pos,
    target_ankle,
    *,
    upper_len=None,
    lower_len=None,
):
    """2ボーン解析 IK（余弦定理）で骨長と膝曲げ面を維持しつつ足首を target_ankle へ固定する。"""
    a = np.asarray(hip_pos, dtype=np.float64)
    b = np.asarray(knee_pos, dtype=np.float64)
    c = np.asarray(ankle_pos, dtype=np.float64)
    t = np.asarray(target_ankle, dtype=np.float64)

    l1 = float(np.linalg.norm(b - a)) if upper_len is None else float(upper_len)
    l2 = float(np.linalg.norm(c - b)) if lower_len is None else float(lower_len)
    vec = t - a
    dist = float(np.linalg.norm(vec))
    if min(l1, l2, dist) < 1e-8:
        return b.copy(), c.copy(), np.eye(3), np.eye(3)

    # 到達可能範囲へクランプ（特異点での NaN 防止）
    min_d = abs(l1 - l2) + 1e-6
    max_d = (l1 + l2) - 1e-6
    clamped_dist = min(max(dist, min_d), max_d)
    axis = vec / dist
    eff_target = a + axis * clamped_dist

    bend = (b - a) - axis * float(np.dot(b - a, axis))
    bend_n = float(np.linalg.norm(bend))
    if bend_n < 1e-8:
        bend = np.eye(3)[int(np.argmin(np.abs(axis)))]
        bend = bend - axis * float(np.dot(bend, axis))
        bend_n = float(np.linalg.norm(bend))
    bend_dir = bend / max(bend_n, 1e-12)

    along = (l1 * l1 - l2 * l2 + clamped_dist * clamped_dist) / (2.0 * clamped_dist)
    perp = math.sqrt(max(0.0, l1 * l1 - along * along))
    new_knee = a + along * axis + perp * bend_dir
    new_ankle = eff_target

    r_hip = align_vectors(b - a, new_knee - a)
    rotated_lower = r_hip @ (c - b)
    r_knee = align_vectors(rotated_lower, new_ankle - new_knee)
    return new_knee, new_ankle, r_hip, r_knee


def apply_foot_lock_ik(
    leg_positions,
    contact_flags,
    *,
    floor_y=0.0,
    blend_frames=4,
):
    """接地区間の 2 ボーン解析足ロック IK + 3〜4f 境界 5 次ブレンドを適用する。

    leg_positions: {"left": {"hip": (F,3), "knee": (F,3), "ankle": (F,3)}, "right": ...}
    contact_flags: (F, 2) bool/uint8 [left, right]
    Returns:
        locked_legs: 同構造の補正後関節座標（骨長維持・境界滑らか接続）
    """
    flags = np.asarray(contact_flags, dtype=bool)
    n_frames = len(flags)
    bf = max(1, int(blend_frames))
    result = {}

    for s_idx, side in enumerate(("left", "right")):
        if side not in leg_positions:
            continue
        hips = np.asarray(leg_positions[side]["hip"], dtype=np.float64).copy()
        knees = np.asarray(leg_positions[side]["knee"], dtype=np.float64).copy()
        ankles = np.asarray(leg_positions[side]["ankle"], dtype=np.float64).copy()
        c = flags[:, s_idx]

        # 連続接地区間 [s, e) ごとにアンカー位置を決定し、境界 blend_frames で 5 次ブレンド
        out_knees = knees.copy()
        out_ankles = ankles.copy()
        f = 0
        while f < n_frames:
            if not c[f]:
                f += 1
                continue
            seg_s = f
            while f < n_frames and c[f]:
                f += 1
            seg_e = f
            anchor = ankles[seg_s].copy()
            anchor[1] = max(anchor[1], float(floor_y))

            # 接地区間内はアンカー固定、境界前後 bf フレームは 5 次ブレンドでポップを消す
            lo = max(0, seg_s - bf)
            hi = min(n_frames, seg_e + bf)
            for k in range(lo, hi):
                if seg_s <= k < seg_e:
                    # 接地開始の立ち上がりブレンド
                    in_w = _quintic_smoothstep((k - seg_s + 1) / float(bf)) if (k - seg_s) < bf else 1.0
                    w = in_w
                elif k < seg_s:
                    # 接地直前の予兆ブレンドは行わない（空中足を引っ張らない）
                    continue
                else:
                    # 離地後の 3〜4f 慣性リリースブレンド
                    age = k - seg_e + 1
                    w = 1.0 - _quintic_smoothstep(age / float(bf + 1))
                if w <= 1e-6:
                    continue
                target = (1.0 - w) * ankles[k] + w * anchor
                nk, na, _, _ = solve_two_bone_foot_lock_ik(hips[k], knees[k], ankles[k], target)
                out_knees[k] = nk
                out_ankles[k] = na

        result[side] = {"hip": hips, "knee": out_knees, "ankle": out_ankles}
    return result


def apply_tanh_hair_sway(
    head_rotations,
    hair_bones,
    *,
    fps=30.0,
    max_deg=12.5,
    stiffness=18.0,
    damping=6.0,
    gain=0.45,
    preroll_frames=32,
    lock_bones=None,
):
    """頭部角速度に追従する 2 次バネ減衰ツインテ揺れ + tanh ソフトクランプ (既定上限 12.5°)。

    theta' = max_deg * tanh(theta / max_deg) により極端な首振りでも必ず |angle| < max_deg を保証。
    lock_bones (例: ('Hair_L_1', 'Hair_R_1')) に含まれるボーンは完全固定 (0.0° / 単位四元数) とする。
    """
    head_q = np.asarray(head_rotations, dtype=np.float64)
    n_frames = len(head_q)
    dt = 1.0 / max(1e-6, float(fps))
    lim = float(max_deg)
    locked = set(lock_bones or ())
    bones = list(hair_bones)

    angles_out = {b: np.zeros((n_frames, 3), dtype=np.float64) for b in bones}
    rots_out = {b: np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (n_frames, 1)) for b in bones}
    if n_frames == 0 or not bones:
        return {"angles_deg": angles_out, "rotations": rots_out}

    # 頭のフレーム間角速度 [deg/s] をクォータニオン差分から決定論算出
    ang_vel = np.zeros((n_frames, 3), dtype=np.float64)
    for f in range(1, n_frames):
        q0 = head_q[f - 1]
        q1 = head_q[f]
        if float(np.dot(q0, q1)) < 0.0:
            q1 = -q1
        q0_inv = np.array([-q0[0], -q0[1], -q0[2], q0[3]], dtype=np.float64)
        dq = quat_multiply(q0_inv, q1)
        sin_half = float(np.linalg.norm(dq[:3]))
        if sin_half > 1e-10:
            half_ang = math.atan2(sin_half, max(-1.0, min(1.0, float(dq[3]))))
            axis = dq[:3] / sin_half
            ang_vel[f] = axis * (math.degrees(2.0 * half_ang) / dt)

    pre = max(0, int(preroll_frames))
    for b_idx, bone in enumerate(bones):
        if bone in locked:
            continue
        # 連鎖深さに応じてわずかに位相・減衰を変える（決定論）
        depth_scale = 1.0 + 0.12 * b_idx
        theta = np.zeros(3, dtype=np.float64)
        vel = np.zeros(3, dtype=np.float64)
        # カット頭プリロール（先頭フレームの静止状態から収束）
        for _ in range(pre):
            acc = -stiffness * theta - damping * vel
            vel += acc * dt
            theta += vel * dt
        for f in range(n_frames):
            # 頭が動いた反対方向へ慣性で遅れて揺れる
            drive = -gain * depth_scale * ang_vel[f]
            acc = drive - stiffness * theta - damping * vel
            vel += acc * dt
            theta += vel * dt
            clamped = lim * np.tanh(theta / max(1e-6, lim))
            angles_out[bone][f] = clamped
            rots_out[bone][f] = euler_to_quaternion(clamped, order="XYZ")

    return {"angles_deg": angles_out, "rotations": rots_out}


def evaluate_acting_pipeline(
    clip_segments,
    *,
    fps=30.0,
    fade_frames=9,
    root_scale_xy=1.0,
    up_axis="Y",
    acting_overlays=None,
    foot_heights=None,
    floor_y=0.0,
    leg_positions=None,
    contact_flags=None,
    foot_lock_blend_frames=4,
    hair_sway=None,
):
    """固定評価順の決定論的芝居モーション評価パイプライン。

    評価順:
      1. 各クリップの rootScaleXY 水平移動ダンピング
      2. 境界 fade_frames (既定 9f) の 5 次半球連続 slerp クロスフェード
      3. actingOverlays 部位別オイラー芝居加算レイヤー
      4. バウンス保持接地 / anti-sink + 2ボーン解析足ロック IK (3〜4f 境界ブレンド)
      5. tanh ソフトクランプ二次髪揺れ (max_deg=12.5, lockBones 対応)
    """
    # 1. rootScaleXY
    scaled_segments = []
    for seg in clip_segments:
        copied = [_copy_pose(p) for p in seg]
        if copied and "hips_translation" in copied[0]:
            hips_arr = np.array([p["hips_translation"] for p in copied], dtype=np.float64)
            hips_scaled = scale_root_translation_xy(hips_arr, root_scale_xy, up_axis=up_axis)
            for k, p in enumerate(copied):
                p["hips_translation"] = hips_scaled[k]
        scaled_segments.append(copied)

    # 2. 9f 5次半球連続 slerp クロスフェード
    poses = crossfade_clip_sequence(scaled_segments, fade_frames=fade_frames)

    # 3. 部位別オイラー芝居加算
    if acting_overlays:
        poses = apply_acting_overlays(poses, acting_overlays, fps=fps)

    # 4. バウンス保持接地 / anti-sink + 2ボーン解析足ロック IK
    grounding_offsets = None
    if foot_heights is not None:
        poses, grounding_offsets = apply_bounce_preserving_grounding(
            poses, foot_heights, floor_y=floor_y, anti_sink=True
        )
    locked_legs = None
    if leg_positions is not None and contact_flags is not None:
        locked_legs = apply_foot_lock_ik(
            leg_positions, contact_flags, floor_y=floor_y, blend_frames=foot_lock_blend_frames
        )

    # 5. tanh ソフトクランプ二次髪揺れ
    hair_result = None
    if hair_sway:
        head_bone = hair_sway.get("headBone", "head")
        ident = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        head_rots = np.array(
            [
                (p["rotations"] if "rotations" in p else p).get(head_bone, ident)
                for p in poses
            ],
            dtype=np.float64,
        )
        hair_result = apply_tanh_hair_sway(
            head_rots,
            hair_sway.get("bones", ()),
            fps=fps,
            max_deg=float(hair_sway.get("maxDeg", 12.5)),
            stiffness=float(hair_sway.get("stiffness", 18.0)),
            damping=float(hair_sway.get("damping", 6.0)),
            gain=float(hair_sway.get("gain", 0.45)),
            preroll_frames=int(hair_sway.get("prerollFrames", 32)),
            lock_bones=hair_sway.get("lockBones"),
        )
        for f, p in enumerate(poses):
            rots = p["rotations"] if "rotations" in p else p
            for hb, q_seq in hair_result["rotations"].items():
                rots[hb] = q_seq[f]

    return {
        "poses": poses,
        "grounding_offsets": grounding_offsets,
        "locked_legs": locked_legs,
        "hair": hair_result,
    }
