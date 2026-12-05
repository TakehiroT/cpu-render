"""VRM実メッシュから衣装厚み込みボディプロキシを決定論的に構築し、自己貫通計測・腕クリアランス押し出し・SpringBone上半身コライダーを提供する。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from motion import align_vectors, axis_rotation, rotation_basis


@dataclass(frozen=True)
class CapsuleSpec:
    name: str
    bone: str
    local_a: tuple[float, float, float]
    local_b: tuple[float, float, float]
    radius: float


@dataclass(frozen=True)
class SphereSpec:
    name: str
    bone: str
    local_center: tuple[float, float, float]
    radius: float


@dataclass(frozen=True)
class BodyProxy:
    source_hash: str
    torso: tuple[CapsuleSpec, ...]
    torso_spheres: tuple[SphereSpec, ...]
    head_spheres: tuple[SphereSpec, ...]
    legs: tuple[CapsuleSpec, ...]
    arms: tuple[CapsuleSpec, ...]
    hand_radius: float
    forearm_radius: float
    upper_arm_radius: float
    chest_front_depth: float
    leg_length: float


def _point_segment_vec(p: np.ndarray, a: np.ndarray, b: np.ndarray):
    px, py, pz = float(p[0]), float(p[1]), float(p[2])
    ax, ay, az = float(a[0]), float(a[1]), float(a[2])
    abx = float(b[0]) - ax
    aby = float(b[1]) - ay
    abz = float(b[2]) - az
    denom = abx * abx + aby * aby + abz * abz
    if denom > 1e-12:
        t = ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / denom
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
    else:
        t = 0.0
    cx = ax + t * abx
    cy = ay + t * aby
    cz = az + t * abz
    dx = px - cx
    dy = py - cy
    dz = pz - cz
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    return dist, np.array((dx, dy, dz), dtype=np.float64), np.array((cx, cy, cz), dtype=np.float64), t


def _collect_bone_vertices(model):
    """選択中シーンのスキンメッシュ頂点を、描画と同じスキニング変換でバインド姿勢の主要ジョイントごとに集計する。"""
    doc = model.doc
    nodes = doc.get("nodes", [])
    skins = doc.get("skins", [])
    meshes = doc.get("meshes", [])
    by_node: dict[int, list[np.ndarray]] = {}
    if not skins or not meshes:
        return by_node
    for node_idx in model.world:
        node = nodes[node_idx]
        if "mesh" not in node or "skin" not in node:
            continue
        skin = skins[node["skin"]]
        joints = skin.get("joints", [])
        if not joints:
            continue
        # 描画(gltf.py)と同じスキニング行列パレット: joint_world @ inverseBindMatrix
        inv_bind = model.inverse_bind(skin)
        palette = np.empty((len(joints), 4, 4), dtype=np.float64)
        for ji, jnode in enumerate(joints):
            jw = model.world.get(jnode)
            if jw is None:
                palette[ji] = np.eye(4, dtype=np.float64)
            else:
                ib = inv_bind[ji] if inv_bind.ndim == 3 else inv_bind
                palette[ji] = jw @ ib
        for prim in meshes[node["mesh"]].get("primitives", []):
            attrs = prim.get("attributes", {})
            if not all(k in attrs for k in ("POSITION", "JOINTS_0", "WEIGHTS_0")):
                continue
            pos = np.asarray(model.accessor(attrs["POSITION"]), dtype=np.float64)
            j_arr = np.asarray(model.accessor(attrs["JOINTS_0"]))
            w_arr = np.asarray(model.accessor(attrs["WEIGHTS_0"]), dtype=np.float64)
            if pos.ndim != 2 or pos.shape[1] != 3 or len(pos) == 0:
                continue
            w_sum = np.sum(w_arr, axis=1, keepdims=True)
            w_norm = np.where(w_sum > 1e-12, w_arr / np.where(w_sum > 1e-12, w_sum, 1.0), 0.0)
            j_clipped = np.clip(j_arr.astype(np.int64), 0, len(joints) - 1)
            # スキニング後のワールド座標（頂点ごとに4ボーン加重合成）
            mats = palette[j_clipped]  # (N, 4, 4, 4)
            blended_r = np.einsum("nk,nkij->nij", w_norm, mats[:, :, :3, :3])
            blended_t = np.einsum("nk,nki->ni", w_norm, mats[:, :, :3, 3])
            world_pos = np.einsum("nij,nj->ni", blended_r, pos) + blended_t
            best_col = np.argmax(w_norm, axis=1)
            best_w = w_norm[np.arange(len(w_norm)), best_col]
            best_j = j_clipped[np.arange(len(j_clipped)), best_col]
            valid = best_w >= 0.45
            if not np.any(valid):
                continue
            valid_j = best_j[valid]
            valid_p = world_pos[valid]
            for ji in np.unique(valid_j):
                ji_int = int(ji)
                if 0 <= ji_int < len(joints):
                    jnode = int(joints[ji_int])
                    by_node.setdefault(jnode, []).append(valid_p[valid_j == ji])
    return {k: np.concatenate(v, axis=0) for k, v in by_node.items() if v}


def _humanoid_bones(doc):
    ext = doc.get("extensions", {})
    vrm1 = ext.get("VRMC_vrm", {}).get("humanoid", {}).get("humanBones", {})
    if vrm1:
        return {k: v["node"] for k, v in vrm1.items()}
    vrm0 = ext.get("VRM", {}).get("humanoid", {}).get("humanBones", [])
    if vrm0:
        return {b["bone"]: b["node"] for b in vrm0}
    return {}


def _segment_percentile_radius(points: np.ndarray, a: np.ndarray, b: np.ndarray, pct: float, lo: float, hi: float):
    if points is None or len(points) < 8:
        return None
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-10:
        dists = np.linalg.norm(points - a, axis=1)
    else:
        t_raw = ((points - a) @ ab) / denom
        in_band = (t_raw >= -0.15) & (t_raw <= 1.15)
        pts = points[in_band] if int(np.sum(in_band)) >= 8 else points
        t = np.clip(((pts - a) @ ab) / denom, 0.0, 1.0)
        closest = a[None, :] + t[:, None] * ab[None, :]
        dists = np.linalg.norm(pts - closest, axis=1)
    r = float(np.percentile(dists, pct))
    return float(np.clip(r, lo, hi))


def body_proxy_for_model(model) -> BodyProxy:
    """VRMモデルの実メッシュからボディプロキシを構築（モデルインスタンスにキャッシュ）。"""
    cached = getattr(model, "_body_proxy", None)
    if cached is not None:
        return cached

    bones = _humanoid_bones(model.doc)
    verts_by_node = _collect_bone_vertices(model)

    def bpos(name: str) -> np.ndarray:
        return model.world[bones[name]][:3, 3].astype(np.float64)

    def to_local(owner: str, world_pt: np.ndarray) -> tuple[float, float, float]:
        inv = np.linalg.inv(model.world[bones[owner]])
        p = inv[:3, :3] @ world_pt + inv[:3, 3]
        return (float(p[0]), float(p[1]), float(p[2]))

    def verts_for(*names: str):
        chunks = [
            verts_by_node[bones[n]]
            for n in names
            if n in bones and bones[n] in verts_by_node
        ]
        return np.concatenate(chunks, axis=0) if chunks else None

    # 基準スケール（脚長 or 胴長）
    leg_length = 0.80
    if all(b in bones for b in ("leftUpperLeg", "leftLowerLeg", "leftFoot")):
        leg_length = float(
            np.linalg.norm(bpos("leftLowerLeg") - bpos("leftUpperLeg"))
            + np.linalg.norm(bpos("leftFoot") - bpos("leftLowerLeg"))
        )
    torso_len = 0.45
    if all(b in bones for b in ("hips", "chest")):
        torso_len = max(0.15, float(np.linalg.norm(bpos("chest") - bpos("hips"))))

    def make_capsule(name, owner, start_bone, end_bone, fallback_r, mesh_bones, pct=90.0, lo=0.025, hi=0.28):
        if not all(b in bones for b in (owner, start_bone, end_bone)):
            return None
        wa, wb = bpos(start_bone), bpos(end_bone)
        pts = verts_for(*mesh_bones)
        r = _segment_percentile_radius(pts, wa, wb, pct, lo, hi)
        if r is None:
            r = fallback_r
        return CapsuleSpec(
            name=name,
            bone=owner,
            local_a=to_local(owner, wa),
            local_b=to_local(owner, wb),
            radius=float(r),
        )

    # 肩幅の半値（上胸・胴体の横幅が肩関節より外に膨らんで自然な腕下げを誤検出しないよう上限を把握）
    shoulder_half = 0.14
    if "leftUpperArm" in bones and "rightUpperArm" in bones:
        shoulder_half = max(
            0.09,
            0.5 * float(np.linalg.norm(bpos("leftUpperArm") - bpos("rightUpperArm"))),
        )

    torso_list = []
    torso_spheres = []
    # 胴体カプセル: hips->spine, spine->chest, chest->neck
    if all(b in bones for b in ("hips", "spine")):
        c = make_capsule(
            "hips_spine", "hips", "hips", "spine",
            torso_len * 0.40, ("hips", "spine"), pct=84.0, lo=0.06, hi=min(0.18, shoulder_half * 1.45),
        )
        if c:
            torso_list.append(c)
    if all(b in bones for b in ("spine", "chest")):
        c = make_capsule(
            "spine_chest", "spine", "spine", "chest",
            torso_len * 0.36, ("spine", "chest"), pct=82.0, lo=0.065, hi=min(0.14, shoulder_half * 1.08),
        )
        if c:
            torso_list.append(c)
    elif all(b in bones for b in ("hips", "chest")):
        c = make_capsule(
            "hips_chest", "hips", "hips", "chest",
            torso_len * 0.38, ("hips", "chest"), pct=82.0, lo=0.065, hi=min(0.14, shoulder_half * 1.08),
        )
        if c:
            torso_list.append(c)
    if all(b in bones for b in ("chest", "neck")):
        c = make_capsule(
            "chest_neck", "chest", "chest", "neck",
            torso_len * 0.32, ("chest", "upperChest", "neck"), pct=78.0, lo=0.055, hi=min(0.12, shoulder_half * 0.92),
        )
        if c:
            torso_list.append(c)

    # 胸・バスト・ジャケット前面のZ張り出しカプセル/球（横幅を膨らませずに胸〜上胸前面の衣装厚みを再現）
    chest_front_depth = 0.115
    chest_owner = "chest" if "chest" in bones else ("upperChest" if "upperChest" in bones else None)
    if chest_owner is not None:
        cp = bpos(chest_owner)
        ucp = bpos("upperChest") if "upperChest" in bones else cp
        c_pts = verts_for("chest", "upperChest")
        fwd_bind = np.array([0.0, 0.0, 1.0])
        if "leftUpperArm" in bones and "rightUpperArm" in bones and "hips" in bones:
            up_b = (ucp if "upperChest" in bones else cp) - bpos("hips")
            if np.linalg.norm(up_b) > 1e-6:
                up_b /= np.linalg.norm(up_b)
                lr_b = bpos("leftUpperArm") - bpos("rightUpperArm")
                fb = np.cross(lr_b, up_b)
                if np.linalg.norm(fb) > 1e-6:
                    fwd_bind = fb / np.linalg.norm(fb)
        if c_pts is not None and len(c_pts) >= 16:
            rel_c = c_pts - ucp[None, :]
            z_proj = rel_c @ fwd_bind
            z_front = float(np.clip(np.percentile(z_proj, 92.0), 0.075, 0.19))
            chest_front_depth = z_front
            r_front = float(min(0.090, shoulder_half * 0.80))
            offset_fwd = max(0.0, z_front - r_front)
        else:
            r_front = float(min(0.085, shoulder_half * 0.78))
            offset_fwd = 0.035
            chest_front_depth = r_front + offset_fwd
        if "upperChest" in bones and "chest" in bones:
            torso_list.append(
                CapsuleSpec(
                    "chest_front",
                    "chest",
                    to_local("chest", cp + fwd_bind * offset_fwd),
                    to_local("chest", ucp + fwd_bind * offset_fwd),
                    r_front,
                )
            )
        else:
            torso_spheres.append(
                SphereSpec("chest_front", chest_owner, to_local(chest_owner, cp + fwd_bind * offset_fwd), r_front)
            )

    # 頭部球＋左右ヘッドホン/耳横クリアランス球
    head_spheres = []
    if "head" in bones:
        hw = bpos("head")
        h_pts = verts_for("head")
        up = np.array([0.0, 1.0, 0.0])
        if "neck" in bones:
            d = hw - bpos("neck")
            if np.linalg.norm(d) > 1e-6:
                up = d / np.linalg.norm(d)
        if h_pts is not None and len(h_pts) >= 16:
            # 顔・頭部の中心（ヘッドボーンより上にある本体頂点で中央値を取る）
            above = h_pts[h_pts[:, 1] >= hw[1] - 0.02]
            core_pts = above if len(above) >= 16 else h_pts
            center = np.median(core_pts, axis=0)
            dists = np.linalg.norm(core_pts - center, axis=1)
            hr = float(np.clip(np.percentile(dists, 80.0), 0.08, 0.135))
            head_spheres.append(SphereSpec("head_center", "head", to_local("head", center), hr))
            # 左右の張り出し（ヘッドホン・サイド髪）
            side_x = float(np.clip(np.percentile(np.abs(core_pts[:, 0] - center[0]), 90.0), hr * 0.75, 0.18))
            r_side = float(np.clip(hr * 0.62, 0.055, 0.085))
            off_side = max(0.02, side_x - r_side * 0.7)
            for sname, sgn in (("head_left", 1.0), ("head_right", -1.0)):
                sc = center + np.array([sgn * off_side, 0.0, 0.0])
                head_spheres.append(SphereSpec(sname, "head", to_local("head", sc), r_side))
        else:
            hr = torso_len * 0.32
            center = hw + up * (hr * 0.6)
            head_spheres.append(SphereSpec("head_center", "head", to_local("head", center), hr))
            for sname, sgn in (("head_left", 1.0), ("head_right", -1.0)):
                sc = center + np.array([sgn * hr * 0.65, 0.0, 0.0])
                head_spheres.append(SphereSpec(sname, "head", to_local("head", sc), hr * 0.60))

    # 脚カプセル
    legs_list = []
    for side in ("left", "right"):
        c1 = make_capsule(
            f"{side}_thigh", f"{side}UpperLeg", f"{side}UpperLeg", f"{side}LowerLeg",
            leg_length * 0.095, (f"{side}UpperLeg",), pct=85.0, lo=0.045, hi=0.14,
        )
        c2 = make_capsule(
            f"{side}_shin", f"{side}LowerLeg", f"{side}LowerLeg", f"{side}Foot",
            leg_length * 0.075, (f"{side}LowerLeg",), pct=85.0, lo=0.035, hi=0.11,
        )
        if c1:
            legs_list.append(c1)
        if c2:
            legs_list.append(c2)

    # 腕カプセル＆手半径
    arms_list = []
    ua_radii, fa_radii, h_radii = [], [], []
    for side in ("left", "right"):
        c1 = make_capsule(
            f"{side}_upper_arm", f"{side}UpperArm", f"{side}UpperArm", f"{side}LowerArm",
            torso_len * 0.14, (f"{side}UpperArm",), pct=85.0, lo=0.032, hi=0.095,
        )
        c2 = make_capsule(
            f"{side}_lower_arm", f"{side}LowerArm", f"{side}LowerArm", f"{side}Hand",
            torso_len * 0.12, (f"{side}LowerArm",), pct=85.0, lo=0.028, hi=0.085,
        )
        if c1:
            arms_list.append(c1)
            ua_radii.append(c1.radius)
        if c2:
            arms_list.append(c2)
            fa_radii.append(c2.radius)
        if f"{side}Hand" in bones:
            hp = verts_for(f"{side}Hand")
            if hp is not None and len(hp) >= 8:
                hw = bpos(f"{side}Hand")
                hr_val = float(np.clip(np.percentile(np.linalg.norm(hp - hw, axis=1), 75.0), 0.028, 0.065))
                h_radii.append(hr_val)

    proxy = BodyProxy(
        source_hash=getattr(model, "source_hash", ""),
        torso=tuple(torso_list),
        torso_spheres=tuple(torso_spheres),
        head_spheres=tuple(head_spheres),
        legs=tuple(legs_list),
        arms=tuple(arms_list),
        hand_radius=float(np.mean(h_radii)) if h_radii else 0.036,
        forearm_radius=float(np.mean(fa_radii)) if fa_radii else 0.040,
        upper_arm_radius=float(np.mean(ua_radii)) if ua_radii else 0.048,
        chest_front_depth=float(chest_front_depth),
        leg_length=leg_length,
    )
    model._body_proxy = proxy
    return proxy


def _eval_capsule(cap: CapsuleSpec, bones, worlds):
    w = worlds[bones[cap.bone]]
    a = w[:3, :3] @ np.asarray(cap.local_a, dtype=np.float64) + w[:3, 3]
    b = w[:3, :3] @ np.asarray(cap.local_b, dtype=np.float64) + w[:3, 3]
    return a, b, cap.radius


def _eval_sphere(sph: SphereSpec, bones, worlds):
    w = worlds[bones[sph.bone]]
    c = w[:3, :3] @ np.asarray(sph.local_center, dtype=np.float64) + w[:3, 3]
    return c, sph.radius


def evaluate_obstacles(proxy: BodyProxy, skeleton, worlds):
    """胴体・頭・太もも障害物をワールド座標へ展開する。"""
    bones = skeleton.bones
    capsules = []
    for cap in (*proxy.torso, *proxy.legs):
        if cap.bone in bones:
            a, b, r = _eval_capsule(cap, bones, worlds)
            capsules.append((cap.name, a, b, r))
    spheres = []
    for sph in (*proxy.torso_spheres, *proxy.head_spheres):
        if sph.bone in bones:
            c, r = _eval_sphere(sph, bones, worlds)
            spheres.append((sph.name, c, r))
    return capsules, spheres


def _min_clearance_point(p: np.ndarray, probe_r: float, capsules, spheres, skip_names=()):
    """点(半径probe_r)と障害物群との最小クリアランス(負なら貫通深さ)と最悪障害物名を返す。"""
    px, py, pz = float(p[0]), float(p[1]), float(p[2])
    worst = float("inf")
    worst_name = ""
    for name, a, b, r in capsules:
        if skip_names and name in skip_names:
            continue
        ax, ay, az = float(a[0]), float(a[1]), float(a[2])
        abx = float(b[0]) - ax
        aby = float(b[1]) - ay
        abz = float(b[2]) - az
        denom = abx * abx + aby * aby + abz * abz
        if denom > 1e-12:
            t = ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / denom
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
        else:
            t = 0.0
        dx = px - (ax + t * abx)
        dy = py - (ay + t * aby)
        dz = pz - (az + t * abz)
        clr = math.sqrt(dx * dx + dy * dy + dz * dz) - (r + probe_r)
        if clr < worst:
            worst = clr
            worst_name = name
    for name, c, r in spheres:
        if skip_names and name in skip_names:
            continue
        dx = px - float(c[0])
        dy = py - float(c[1])
        dz = pz - float(c[2])
        clr = math.sqrt(dx * dx + dy * dy + dz * dz) - (r + probe_r)
        if clr < worst:
            worst = clr
            worst_name = name
    return worst, worst_name


def measure_self_penetration(proxy: BodyProxy, skeleton, worlds):
    """左右の手首・前腕・肘と胴体・頭・太もも・反対側腕との自己貫通深さを計測する（単位m）。"""
    bones = skeleton.bones
    capsules, spheres = evaluate_obstacles(proxy, skeleton, worlds)
    max_depth = 0.0
    violations = []

    arm_segs = {}
    for side in ("left", "right"):
        if all(side + s in bones for s in ("UpperArm", "LowerArm", "Hand")):
            sh = worlds[bones[side + "UpperArm"]][:3, 3]
            el = worlds[bones[side + "LowerArm"]][:3, 3]
            wr = worlds[bones[side + "Hand"]][:3, 3]
            arm_segs[side] = (sh, el, wr)
            # プローブ点: 手首、前腕2点、肘（肘は chest_neck 隣接を除く）
            probes = [
                (f"{side}_hand", wr, proxy.hand_radius, ()),
                (f"{side}_forearm_hi", el * 0.35 + wr * 0.65, proxy.forearm_radius * 0.9, ()),
                (f"{side}_forearm_lo", el * 0.70 + wr * 0.30, proxy.forearm_radius * 0.85, ("chest_neck",)),
                (f"{side}_elbow", el, proxy.upper_arm_radius * 0.8, ("chest_neck",)),
            ]
            for pname, pt, pr, skip in probes:
                clr, oname = _min_clearance_point(pt, pr, capsules, spheres, skip_names=skip)
                if clr < 0.0:
                    depth = -clr
                    if depth > max_depth:
                        max_depth = depth
                    violations.append((pname, oname, depth))

    # 左右手首・前腕と反対側腕カプセルとの交差貫通も計測する
    arm_caps_by_side = {"left": [], "right": []}
    for cap in proxy.arms:
        if cap.bone in bones:
            a, b, r = _eval_capsule(cap, bones, worlds)
            cap_side = "left" if cap.name.startswith("left_") else ("right" if cap.name.startswith("right_") else "")
            if cap_side in arm_caps_by_side:
                arm_caps_by_side[cap_side].append((cap.name, a, b, r))

    if "left" in arm_segs and "right" in arm_segs:
        for side, other in (("left", "right"), ("right", "left")):
            _, el, wr = arm_segs[side]
            other_caps = arm_caps_by_side[other]
            if not other_caps:
                continue
            cross_probes = [
                (f"{side}_hand", wr, proxy.hand_radius),
                (f"{side}_forearm_hi", el * 0.35 + wr * 0.65, proxy.forearm_radius * 0.85),
                (f"{side}_forearm_lo", el * 0.70 + wr * 0.30, proxy.forearm_radius * 0.80),
            ]
            for pname, pt, pr in cross_probes:
                clr, oname = _min_clearance_point(pt, pr, other_caps, ())
                if clr < 0.0:
                    depth = -clr
                    if depth > max_depth:
                        max_depth = depth
                    violations.append((pname, oname, depth))
        l_wr, r_wr = arm_segs["left"][2], arm_segs["right"][2]
        dist = float(np.linalg.norm(l_wr - r_wr))
        clr = dist - (proxy.hand_radius * 1.8)
        if clr < 0.0:
            depth = -clr
            if depth > max_depth:
                max_depth = depth
            violations.append(("left_hand", "right_hand", depth))

    return {"maxDepth": max_depth, "violations": violations}


def measure_pose_dynamics(skeleton, worlds_seq, proxy: BodyProxy | None = None):
    """モーション列のAポーズ滞留率・hips水平/垂直レンジ・骨盤ロールレンジを計測する。"""
    bones = skeleton.bones
    n = len(worlds_seq)
    if n == 0:
        return {"aPoseFraction": 0.0, "hipsHorizontalRange": 0.0, "hipsVerticalRange": 0.0, "pelvisRollDegRange": 0.0}

    a_pose_frames = 0
    hips_pos = []
    pelvis_rolls = []

    has_arms = all(
        s + b in bones for s in ("left", "right") for b in ("UpperArm", "LowerArm", "Hand")
    )
    has_hips = "hips" in bones and "spine" in bones

    for w in worlds_seq:
        if has_hips:
            hp = w[bones["hips"]][:3, 3]
            hips_pos.append(hp)
            if "leftUpperLeg" in bones and "rightUpperLeg" in bones:
                hip_vec = w[bones["leftUpperLeg"]][:3, 3] - w[bones["rightUpperLeg"]][:3, 3]
                horiz = math.hypot(float(hip_vec[0]), float(hip_vec[2]))
                roll = math.degrees(math.atan2(float(hip_vec[1]), max(1e-6, horiz)))
                pelvis_rolls.append(roll)
        if has_arms:
            down = np.array([0.0, -1.0, 0.0])
            if "chest" in bones and "hips" in bones:
                trunk = w[bones["hips"]][:3, 3] - w[bones["chest"]][:3, 3]
                tn = float(np.linalg.norm(trunk))
                if tn > 1e-6:
                    down = trunk / tn
            both_a = True
            for side in ("left", "right"):
                sh = w[bones[side + "UpperArm"]][:3, 3]
                el = w[bones[side + "LowerArm"]][:3, 3]
                wr = w[bones[side + "Hand"]][:3, 3]
                u = el - sh
                f = wr - el
                un, fn = float(np.linalg.norm(u)), float(np.linalg.norm(f))
                if un < 1e-6 or fn < 1e-6:
                    both_a = False
                    break
                u /= un
                f /= fn
                # Aポーズ: 下向きから12〜40度（Z=-65度付近）かつ肘の曲げが22度未満
                elev_deg = math.degrees(math.acos(float(np.clip(u @ down, -1.0, 1.0))))
                elbow_deg = math.degrees(math.acos(float(np.clip(u @ f, -1.0, 1.0))))
                if not (8.0 <= elev_deg <= 42.0 and elbow_deg <= 22.0):
                    both_a = False
                    break
            if both_a:
                a_pose_frames += 1

    hips_h_range = 0.0
    hips_v_range = 0.0
    if hips_pos:
        arr = np.asarray(hips_pos, dtype=np.float64)
        hips_h_range = float(math.hypot(np.ptp(arr[:, 0]), np.ptp(arr[:, 2])))
        hips_v_range = float(np.ptp(arr[:, 1]))
    roll_range = float(np.ptp(pelvis_rolls)) if pelvis_rolls else 0.0
    leg_len = proxy.leg_length if proxy is not None else 0.80
    return {
        "aPoseFraction": a_pose_frames / n,
        "hipsHorizontalRange": hips_h_range,
        "hipsHorizontalLegRatio": hips_h_range / max(0.1, leg_len),
        "hipsVerticalRange": hips_v_range,
        "pelvisRollDegRange": roll_range,
    }


def _push_point_outside(p: np.ndarray, probe_r: float, margin: float, capsules, spheres, prefer_dir: np.ndarray):
    """点(半径probe_r)を全障害物の外(表面+margin)へ連続的に反復押し出しする（軸反転ジャンプを防止）。"""
    out = p.copy()
    pdir_n = float(np.linalg.norm(prefer_dir))
    pdir = (prefer_dir / pdir_n) if pdir_n > 1e-6 else np.array([0.0, 0.0, 1.0])
    for _ in range(6):
        moved = False
        for _, a, b, r in capsules:
            dist, diff, closest, _ = _point_segment_vec(out, a, b)
            target_r = r + probe_r + margin
            if dist < target_r:
                if dist > 1e-6:
                    raw_n = diff / dist
                    # カプセル中心軸付近では法線が180度反転しやすいため、prefer方向へ滑らかに寄せる
                    center_ratio = min(1.0, dist / max(1e-5, 0.45 * target_r))
                    w_pref = (1.0 - center_ratio) * (1.0 - center_ratio) * 0.75
                    n = raw_n * (1.0 - w_pref) + pdir * w_pref
                    nn = float(np.linalg.norm(n))
                    n = (n / nn) if nn > 1e-6 else pdir
                else:
                    n = pdir
                out = closest + n * target_r
                moved = True
        for _, c, r in spheres:
            diff = out - c
            dist = float(np.linalg.norm(diff))
            target_r = r + probe_r + margin
            if dist < target_r:
                if dist > 1e-6:
                    raw_n = diff / dist
                    center_ratio = min(1.0, dist / max(1e-5, 0.45 * target_r))
                    w_pref = (1.0 - center_ratio) * (1.0 - center_ratio) * 0.75
                    n = raw_n * (1.0 - w_pref) + pdir * w_pref
                    nn = float(np.linalg.norm(n))
                    n = (n / nn) if nn > 1e-6 else pdir
                else:
                    n = pdir
                out = c + n * target_r
                moved = True
        if not moved:
            break
    return out


def _solve_arm_ik_swivel(
    skeleton,
    worlds,
    side: str,
    goal: np.ndarray,
    base_pole: np.ndarray,
    capsules,
    spheres,
    proxy: BodyProxy,
    margin: float,
    *,
    prev_bend: np.ndarray | None = None,
):
    """2-bone腕IKを時間的一貫性付きスイベル探索（粗探索＋0.5度細探索）で解き、肘ポップを防ぐ。"""
    bones = skeleton.bones
    upper, lower, hand = (bones[side + s] for s in ("UpperArm", "LowerArm", "Hand"))
    a = worlds[upper][:3, 3].copy()
    b0 = worlds[lower][:3, 3].copy()
    c0 = worlds[hand][:3, 3].copy()
    l1 = float(np.linalg.norm(b0 - a))
    l2 = float(np.linalg.norm(c0 - b0))
    delta = goal - a
    dist = float(np.linalg.norm(delta))
    if min(l1, l2, dist) < 1e-6:
        c_wr, _ = _min_clearance_point(c0, proxy.hand_radius, capsules, spheres)
        c_el, _ = _min_clearance_point(b0, proxy.upper_arm_radius * 0.8, capsules, spheres, skip_names=("chest_neck",))
        return float(min(c_wr, c_el))
    dist = float(np.clip(dist, abs(l1 - l2) + 1e-5, (l1 + l2) * 0.995))
    axis = delta / float(np.linalg.norm(delta))
    clamped_goal = a + axis * dist
    c_wr_goal, _ = _min_clearance_point(clamped_goal, proxy.hand_radius, capsules, spheres)
    along = (l1 * l1 - l2 * l2 + dist * dist) / (2.0 * dist)
    perp_r = math.sqrt(max(0.0, l1 * l1 - along * along))

    # 基準 bend ベクトル
    bend0 = base_pole - axis * float(base_pole @ axis)
    bn = float(np.linalg.norm(bend0))
    if bn < 1e-6:
        bend0 = np.cross(axis, np.array([0.0, 1.0, 0.0]))
        bn = float(np.linalg.norm(bend0))
        if bn < 1e-6:
            bend0 = np.array([1.0 if side == "left" else -1.0, 0.0, 0.0])
            bn = 1.0
    bend0 /= bn
    ortho = np.cross(axis, bend0)

    prev_proj = None
    if prev_bend is not None:
        pb = prev_bend - axis * float(prev_bend @ axis)
        pbn = float(np.linalg.norm(pb))
        if pbn > 1e-6:
            prev_proj = pb / pbn

    def eval_angle(deg: float):
        rad = math.radians(deg)
        bend = math.cos(rad) * bend0 + math.sin(rad) * ortho
        elbow = a + along * axis + perp_r * bend
        p1 = elbow * 0.35 + clamped_goal * 0.65
        p2 = elbow * 0.70 + clamped_goal * 0.30
        c1, _ = _min_clearance_point(p1, proxy.forearm_radius * 0.9, capsules, spheres)
        c2, _ = _min_clearance_point(p2, proxy.forearm_radius * 0.85, capsules, spheres, skip_names=("chest_neck",))
        c3, _ = _min_clearance_point(elbow, proxy.upper_arm_radius * 0.8, capsules, spheres, skip_names=("chest_neck",))
        min_clr = min(c_wr_goal, c1, c2, c3)
        deficit = max(0.0, margin - min_clr)
        score = -deficit * 60.0 - abs(deg) * 0.0008
        if prev_proj is not None:
            # 前フレームの肘極方向との一貫性を強く優遇し、コライダー境界での肘ポップ振動を抑える
            ang_diff = math.acos(float(np.clip(bend @ prev_proj, -1.0, 1.0)))
            score -= ang_diff * 0.14
        return score, elbow, min_clr

    best_deg = 0.0
    best_score, best_elbow, best_min_clr = eval_angle(0.0)
    # 粗探索（6度刻み）→ 細探索（±3°, ±1.5°, ±0.5°）で滑らかに連続収束
    for a_deg in (6, 12, 18, 24, 30, 38, 46, 54, 64):
        for s in (1.0, -1.0):
            deg = s * float(a_deg)
            sc, el_c, mc = eval_angle(deg)
            if sc > best_score:
                best_score, best_elbow, best_min_clr, best_deg = sc, el_c, mc, deg
    for step in (2.5, 1.0, 0.4):
        center = best_deg
        for s in (-1.0, 1.0):
            deg = center + s * step
            sc, el_c, mc = eval_angle(deg)
            if sc > best_score:
                best_score, best_elbow, best_min_clr, best_deg = sc, el_c, mc, deg

    if best_elbow is None:
        return float(best_min_clr)
    skeleton.rotate_branch(worlds, upper, align_vectors(b0 - a, best_elbow - a))
    b1 = worlds[lower][:3, 3]
    c1 = worlds[hand][:3, 3]
    skeleton.rotate_branch(worlds, lower, align_vectors(c1 - b1, clamped_goal - b1))
    wr_final = worlds[hand][:3, 3]
    c_wr_final, _ = _min_clearance_point(wr_final, proxy.hand_radius, capsules, spheres)
    return float(min(best_min_clr, c_wr_final))


def resolve_arm_clearances(
    skeleton,
    worlds,
    proxy: BodyProxy,
    *,
    margin: float = 0.018,
    state: dict | None = None,
):
    """全モーション共通の後段安全網：腕・前腕・手が胴体/頭/脚に貫通していれば滑らかに表面外へ押し出しIK再解決する。"""
    bones = skeleton.bones
    capsules, spheres = evaluate_obstacles(proxy, skeleton, worlds)
    if not capsules and not spheres:
        return

    # 胸のワールド基底（外側・前側・下側の目安）
    fwd = np.array([0.0, 0.0, 1.0])
    left_dir = np.array([1.0, 0.0, 0.0])
    down_dir = np.array([0.0, -1.0, 0.0])
    if "leftUpperArm" in bones and "rightUpperArm" in bones and "hips" in bones and "chest" in bones:
        l_sh = worlds[bones["leftUpperArm"]][:3, 3]
        r_sh = worlds[bones["rightUpperArm"]][:3, 3]
        up = worlds[bones["chest"]][:3, 3] - worlds[bones["hips"]][:3, 3]
        if float(np.linalg.norm(up)) > 1e-6:
            up /= float(np.linalg.norm(up))
            down_dir = -up
        across = l_sh - r_sh
        across = across - up * float(across @ up)
        if float(np.linalg.norm(across)) > 1e-6:
            left_dir = across / float(np.linalg.norm(across))
            fwd = np.cross(left_dir, up)
            if float(np.linalg.norm(fwd)) > 1e-6:
                fwd /= float(np.linalg.norm(fwd))
    torso_basis = np.column_stack((left_dir, -down_dir, fwd))

    prev_poles = state.setdefault("prev_elbow_poles", {}) if state is not None else None
    prev_offsets = state.setdefault("prev_wrist_offsets", {}) if state is not None else None
    active_sides = set()
    soft_margin = margin * 1.8

    for side, sgn in (("left", 1.0), ("right", -1.0)):
        if not all(side + s in bones for s in ("UpperArm", "LowerArm", "Hand")):
            continue
        sh = worlds[bones[side + "UpperArm"]][:3, 3]
        el = worlds[bones[side + "LowerArm"]][:3, 3]
        wr = worlds[bones[side + "Hand"]][:3, 3]
        orig_wr = wr.copy()

        c_wr, o_wr = _min_clearance_point(wr, proxy.hand_radius, capsules, spheres)
        c_f1, o_f1 = _min_clearance_point(el * 0.35 + wr * 0.65, proxy.forearm_radius * 0.9, capsules, spheres)
        c_f2, o_f2 = _min_clearance_point(el * 0.70 + wr * 0.30, proxy.forearm_radius * 0.85, capsules, spheres, skip_names=("chest_neck",))
        c_el, o_el = _min_clearance_point(el, proxy.upper_arm_radius * 0.8, capsules, spheres, skip_names=("chest_neck",))
        min_all, _ = min((c_wr, o_wr), (c_f1, o_f1), (c_f2, o_f2), (c_el, o_el), key=lambda x: x[0])

        prev_off_local = prev_offsets.get(side) if prev_offsets is not None else None
        prev_off_norm = float(np.linalg.norm(prev_off_local)) if prev_off_local is not None else 0.0

        if min_all >= soft_margin and prev_off_norm <= 1e-4:
            if prev_poles is not None:
                v = el - sh
                vn = float(np.linalg.norm(v))
                if vn > 1e-6:
                    prev_poles[side] = torso_basis.T @ (v / vn)
            continue

        active_sides.add(side)
        # 障害物名の切り替わりによる段差を防ぐため、押し出し優先方向は連続な一定基底にする
        prefer = sgn * left_dir * 0.66 + fwd * 0.66 + (-down_dir) * 0.24
        prefer /= float(np.linalg.norm(prefer))

        if min_all < soft_margin:
            new_wr = _push_point_outside(wr, proxy.hand_radius, margin, capsules, spheres, prefer)
            if min_all > 0.0 and soft_margin > 1e-6:
                t = max(0.0, min(1.0, (soft_margin - min_all) / soft_margin))
                smooth_t = t * t * (3.0 - 2.0 * t)
                new_wr = wr + (new_wr - wr) * smooth_t
        else:
            new_wr = wr.copy()

        # 前フレームの押し出しオフセットから急にゼロへ戻らず、解除時は滑らかに減衰させてカクつきを防ぐ
        if prev_off_local is not None and prev_off_norm > 1e-4:
            prev_wr = orig_wr + (torso_basis @ prev_off_local)
            delta_off = new_wr - prev_wr
            step_len = float(np.linalg.norm(delta_off))
            # 解除（戻り）方向や緩やかな変化では1フレームの移動量を制限（貫通回避の押し出し時は必要量を確保）
            max_step = 0.032 if min_all >= 0.0 else 0.075
            if step_len > max_step:
                cand_wr = prev_wr + delta_off * (max_step / step_len)
                # 制限後も貫通が残る場合だけ表面外へ押し出す
                c_cand, _ = _min_clearance_point(cand_wr, proxy.hand_radius, capsules, spheres)
                new_wr = cand_wr if c_cand >= 0.0 else _push_point_outside(cand_wr, proxy.hand_radius, margin * 0.5, capsules, spheres, prefer)

        cur_pole = el - sh
        if float(np.linalg.norm(cur_pole)) < 1e-5:
            cur_pole = sgn * left_dir + down_dir * 0.6 + fwd * 0.35
        prev_bend_w = (torso_basis @ prev_poles[side]) if (prev_poles is not None and side in prev_poles) else None
        rem_clr = _solve_arm_ik_swivel(
            skeleton, worlds, side, new_wr, cur_pole, capsules, spheres, proxy, margin, prev_bend=prev_bend_w
        )
        cur_wr = new_wr
        for _ in range(5):
            if rem_clr >= 0.0:
                break
            push_step = max(margin - rem_clr, 0.010) * 1.15
            cur_wr = cur_wr + prefer * push_step
            cur_wr = _push_point_outside(cur_wr, proxy.hand_radius, margin, capsules, spheres, prefer)
            rem_clr = _solve_arm_ik_swivel(
                skeleton, worlds, side, cur_wr, cur_pole, capsules, spheres, proxy, margin, prev_bend=prev_bend_w
            )
        if prev_poles is not None:
            v_after = worlds[bones[side + "LowerArm"]][:3, 3] - worlds[bones[side + "UpperArm"]][:3, 3]
            vn = float(np.linalg.norm(v_after))
            if vn > 1e-6:
                prev_poles[side] = torso_basis.T @ (v_after / vn)
        if prev_offsets is not None:
            final_off = torso_basis.T @ (worlds[bones[side + "Hand"]][:3, 3] - orig_wr)
            prev_offsets[side] = final_off if float(np.linalg.norm(final_off)) > 1e-4 else np.zeros(3)

    # 左右腕同士の交差（手首同士の分離 → 左手首・前腕と最終右腕カプセルの交差回避）
    if all(s + b in bones for s in ("left", "right") for b in ("UpperArm", "LowerArm", "Hand")):
        # 1. 左右手首同士が近すぎる場合は先に滑らかに左右へ離す
        l_wr = worlds[bones["leftHand"]][:3, 3]
        r_wr = worlds[bones["rightHand"]][:3, 3]
        diff = l_wr - r_wr
        dist = float(np.linalg.norm(diff))
        min_sep = proxy.hand_radius * 1.85 + margin * 0.5
        if dist < min_sep:
            active_sides.update(("left", "right"))
            axis = (diff / dist) if dist > 1e-6 else left_dir
            t_sep = max(0.0, min(1.0, (min_sep - dist) / max(1e-5, min_sep * 0.35)))
            push = 0.5 * (min_sep - dist) * (t_sep * t_sep * (3.0 - 2.0 * t_sep))
            for side, sign_d in (("left", 1.0), ("right", -1.0)):
                sh = worlds[bones[side + "UpperArm"]][:3, 3]
                el = worlds[bones[side + "LowerArm"]][:3, 3]
                wr = worlds[bones[side + "Hand"]][:3, 3]
                goal = _push_point_outside(wr + axis * (sign_d * push), proxy.hand_radius, margin, capsules, spheres, axis * sign_d)
                prev_b = (torso_basis @ prev_poles[side]) if (prev_poles is not None and side in prev_poles) else None
                _solve_arm_ik_swivel(skeleton, worlds, side, goal, el - sh, capsules, spheres, proxy, margin, prev_bend=prev_b)
        # 2. 最終右腕カプセルに対して左手首・前腕（上位・下位）の交差を滑らかな帯域＋時間減衰で分離する
        r_arm_caps = []
        for cap in proxy.arms:
            if cap.bone in bones and cap.name.startswith("right_"):
                a, b, r = _eval_capsule(cap, bones, worlds)
                r_arm_caps.append((cap.name, a, b, r))
        prev_cross = state.setdefault("prev_cross_offset", {}) if state is not None else None
        if r_arm_caps:
            l_sh = worlds[bones["leftUpperArm"]][:3, 3]
            l_el = worlds[bones["leftLowerArm"]][:3, 3]
            l_wr = worlds[bones["leftHand"]][:3, 3]
            orig_l_wr = l_wr.copy()
            c_lw, _ = _min_clearance_point(l_wr, proxy.hand_radius, r_arm_caps, ())
            c_lf1, _ = _min_clearance_point(l_el * 0.35 + l_wr * 0.65, proxy.forearm_radius * 0.85, r_arm_caps, ())
            c_lf2, _ = _min_clearance_point(l_el * 0.70 + l_wr * 0.30, proxy.forearm_radius * 0.80, r_arm_caps, ())
            min_cross = min(c_lw, c_lf1, c_lf2)
            cross_band = margin * 2.5
            prev_c_local = prev_cross.get("left") if prev_cross is not None else None
            prev_c_norm = float(np.linalg.norm(prev_c_local)) if prev_c_local is not None else 0.0
            if min_cross < cross_band or prev_c_norm > 1e-4:
                active_sides.add("left")
                all_caps = capsules + r_arm_caps
                pref_l = left_dir * 0.65 + fwd * 0.76
                pref_l /= float(np.linalg.norm(pref_l))
                if min_cross < cross_band:
                    cur_goal = _push_point_outside(l_wr, proxy.hand_radius, margin, all_caps, spheres, pref_l)
                    if min_cross > 0.0 and cross_band > 1e-6:
                        tc = max(0.0, min(1.0, (cross_band - min_cross) / cross_band))
                        stc = tc * tc * (3.0 - 2.0 * tc)
                        cur_goal = l_wr + (cur_goal - l_wr) * stc
                    elif min_cross < 0.0 and float(np.linalg.norm(cur_goal - l_wr)) < abs(min_cross):
                        cur_goal = _push_point_outside(
                            l_wr + pref_l * (margin - min_cross) * 1.05,
                            proxy.hand_radius,
                            margin,
                            all_caps,
                            spheres,
                            pref_l,
                        )
                else:
                    cur_goal = l_wr.copy()
                # 前フレームの腕交差オフセットから急変しないよう移動速度を制限（解除時のスナップを消す）
                if prev_c_local is not None and prev_c_norm > 1e-4:
                    prev_goal = orig_l_wr + (torso_basis @ prev_c_local)
                    d_cross = cur_goal - prev_goal
                    d_len = float(np.linalg.norm(d_cross))
                    max_c_step = 0.035 if min_cross >= 0.0 else 0.065
                    if d_len > max_c_step:
                        cur_goal = prev_goal + d_cross * (max_c_step / d_len)
                prev_l = (torso_basis @ prev_poles["left"]) if (prev_poles is not None and "left" in prev_poles) else None
                rem_l = _solve_arm_ik_swivel(skeleton, worlds, "left", cur_goal, l_el - l_sh, all_caps, spheres, proxy, margin, prev_bend=prev_l)
                for _ in range(4):
                    l_el_now = worlds[bones["leftLowerArm"]][:3, 3]
                    l_wr_now = worlds[bones["leftHand"]][:3, 3]
                    c_now = min(
                        rem_l,
                        _min_clearance_point(l_wr_now, proxy.hand_radius, r_arm_caps, ())[0],
                        _min_clearance_point(l_el_now * 0.35 + l_wr_now * 0.65, proxy.forearm_radius * 0.85, r_arm_caps, ())[0],
                        _min_clearance_point(l_el_now * 0.70 + l_wr_now * 0.30, proxy.forearm_radius * 0.80, r_arm_caps, ())[0],
                    )
                    if c_now >= 0.0:
                        break
                    step_push = min(0.045, max(margin - c_now, 0.010) * 1.10)
                    cur_goal = _push_point_outside(
                        cur_goal + pref_l * step_push,
                        proxy.hand_radius,
                        margin,
                        all_caps,
                        spheres,
                        pref_l,
                    )
                    rem_l = _solve_arm_ik_swivel(skeleton, worlds, "left", cur_goal, l_el_now - l_sh, all_caps, spheres, proxy, margin, prev_bend=prev_l)
                if prev_cross is not None:
                    final_c = torso_basis.T @ (worlds[bones["leftHand"]][:3, 3] - orig_l_wr)
                    prev_cross["left"] = final_c if float(np.linalg.norm(final_c)) > 1e-4 else np.zeros(3)

    # 腕間分離IKを含めた最終姿勢から次フレーム用の肘極方向を保存する
    if prev_poles is not None:
        for side in ("left", "right"):
            if not all(side + b in bones for b in ("UpperArm", "LowerArm")):
                continue
            v_final = worlds[bones[side + "LowerArm"]][:3, 3] - worlds[bones[side + "UpperArm"]][:3, 3]
            vn = float(np.linalg.norm(v_final))
            if vn > 1e-6:
                prev_poles[side] = torso_basis.T @ (v_final / vn)
    return active_sides


def surface_anchor_radius(proxy: BodyProxy, target: str) -> float:
    """ジェスチャの表面相対オフセット用に、胸前面・頭・ヘッドホンの実プロキシ半径を返す。"""
    if target == "chest":
        rs = [c.radius for c in proxy.torso if "chest" in c.name]
        return max(proxy.chest_front_depth, max(rs) if rs else 0.11)
    if target == "head":
        rs = [s.radius for s in proxy.head_spheres if s.name == "head_center"]
        return rs[0] if rs else 0.11
    if target == "head_side":
        side_x = [abs(s.local_center[0]) + s.radius for s in proxy.head_spheres if s.name != "head_center"]
        return max(side_x) if side_x else 0.14
    return 0.11


def apply_clavicle_coupling(skeleton, worlds, local_axes):
    """上腕の挙上・前方移動に応じて鎖骨(leftShoulder/rightShoulder)へ自然に角度を逃がし、2-bone IKで元の手首位置を保つ。"""
    bones = skeleton.bones
    if "chest" not in bones or "hips" not in bones:
        return
    chest_basis = rotation_basis(worlds[bones["chest"]], preserve_reflection=True) @ local_axes[bones["chest"]]
    up_w = chest_basis[:, 1]
    fwd_w = chest_basis[:, 2]
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        sh_name, ua_name, la_name, ha_name = (
            side + "Shoulder",
            side + "UpperArm",
            side + "LowerArm",
            side + "Hand",
        )
        if not all(b in bones for b in (sh_name, ua_name, la_name)):
            continue
        sh_n, ua_n, la_n = bones[sh_name], bones[ua_name], bones[la_name]
        arm_vec = worlds[la_n][:3, 3] - worlds[ua_n][:3, 3]
        an = float(np.linalg.norm(arm_vec))
        if an < 1e-6:
            continue
        arm_dir = arm_vec / an
        # 下向き(-up_w)からの挙上角（Aポーズで約25度、水平90度、頭上160度）
        elev_deg = math.degrees(math.acos(float(np.clip(arm_dir @ (-up_w), -1.0, 1.0))))
        # 55度を超えた分の30%を鎖骨Z挙上へ（最大18度）
        sh_lift = float(np.clip((elev_deg - 55.0) * 0.30, 0.0, 18.0))
        # 前方成分に応じた鎖骨Y前方スイング（最大10度）
        fwd_amt = float(np.clip(arm_dir @ fwd_w, 0.0, 1.0))
        sh_fwd = float(np.clip(fwd_amt * 10.0, 0.0, 10.0))
        if sh_lift < 0.5 and sh_fwd < 0.5:
            continue
        orig_el = worlds[la_n][:3, 3].copy()
        orig_wr = worlds[bones[ha_name]][:3, 3].copy() if ha_name in bones else None
        rot_local = (
            axis_rotation("Z", math.radians(sgn * sh_lift))
            @ axis_rotation("Y", math.radians(-sgn * sh_fwd))
        )
        sh_world_rot = chest_basis @ rot_local @ chest_basis.T
        skeleton.rotate_branch(worlds, sh_n, sh_world_rot)
        skeleton.rotate_branch(worlds, ua_n, sh_world_rot.T)
        # 鎖骨の回転で肩関節が移動した分の手首ズレを2-bone IKで復元する
        if orig_wr is not None:
            ha_n = bones[ha_name]
            a = worlds[ua_n][:3, 3].copy()
            b = worlds[la_n][:3, 3].copy()
            c = worlds[ha_n][:3, 3].copy()
            l1 = float(np.linalg.norm(b - a))
            l2 = float(np.linalg.norm(c - b))
            delta = orig_wr - a
            dist = float(np.linalg.norm(delta))
            if min(l1, l2, dist) > 1e-6 and abs(l1 - l2) + 1e-4 < dist < (l1 + l2) * 0.995:
                axis = delta / dist
                bend = (orig_el - a) - axis * float((orig_el - a) @ axis)
                bn = float(np.linalg.norm(bend))
                if bn > 1e-6:
                    bend /= bn
                    along = (l1 * l1 - l2 * l2 + dist * dist) / (2.0 * dist)
                    target_el = a + along * axis + math.sqrt(max(0.0, l1 * l1 - along * along)) * bend
                    skeleton.rotate_branch(worlds, ua_n, align_vectors(b - a, target_el - a))
                    b1, c1 = worlds[la_n][:3, 3], worlds[ha_n][:3, 3]
                    skeleton.rotate_branch(worlds, la_n, align_vectors(c1 - b1, orig_wr - b1))


def spring_upper_body_colliders(model, spec=None):
    """BodyProxyからSpringBone用の上半身（胴体・胸前面・頭・両腕）コライダ配列をボーンローカル単位で生成する。"""
    spec = spec or {}
    proxy = body_proxy_for_model(model)
    bones = _humanoid_bones(model.doc)
    torso_scale = float(spec.get("torsoRadiusScale", 0.95))
    head_scale = float(spec.get("headRadiusScale", 0.95))
    arm_scale = float(spec.get("armRadiusScale", 0.85))

    def local_radius(node_idx: int, world_r: float) -> float:
        # spring_bone.hpp と同じ max_scale(world) で除算し、実行時スケール再乗算後に実ワールド半径と一致させる
        bone_scale = float(np.max(np.linalg.norm(model.world[node_idx][:3, :3], axis=0)))
        return float(world_r / bone_scale) if bone_scale > 1e-12 else float(world_r)

    colliders = []
    for cap in proxy.torso:
        if cap.bone in bones:
            ni = bones[cap.bone]
            colliders.append({
                "node": ni,
                "capsule": True,
                "offset": np.asarray(cap.local_a, dtype=np.float64),
                "tail": np.asarray(cap.local_b, dtype=np.float64),
                "radius": local_radius(ni, cap.radius * torso_scale),
            })
    for sph in proxy.torso_spheres:
        if sph.bone in bones:
            ni = bones[sph.bone]
            colliders.append({
                "node": ni,
                "capsule": False,
                "offset": np.asarray(sph.local_center, dtype=np.float64),
                "tail": np.zeros(3, dtype=np.float64),
                "radius": local_radius(ni, sph.radius * torso_scale),
            })
    for sph in proxy.head_spheres:
        if sph.bone in bones:
            ni = bones[sph.bone]
            colliders.append({
                "node": ni,
                "capsule": False,
                "offset": np.asarray(sph.local_center, dtype=np.float64),
                "tail": np.zeros(3, dtype=np.float64),
                "radius": local_radius(ni, sph.radius * head_scale),
            })
    for cap in proxy.arms:
        if cap.bone in bones:
            ni = bones[cap.bone]
            colliders.append({
                "node": ni,
                "capsule": True,
                "offset": np.asarray(cap.local_a, dtype=np.float64),
                "tail": np.asarray(cap.local_b, dtype=np.float64),
                "radius": local_radius(ni, cap.radius * arm_scale),
            })
    return colliders
