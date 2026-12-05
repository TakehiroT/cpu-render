"""MITの自前ダンス語彙。外部クリップ・重み・購入モーションを含まない。"""

# 各レシピ: 横揺れm、沈みm、脚振幅deg、腕上げdeg、肘曲げdeg、胸ひねりdeg。
# 独立した数式フレーズを共通のヒューマノイド評価器で再生する。
_RECIPES = [
    ("idle", "rhythm", 0, 0.008, 0, 0, 12, 0),
    ("beat_bounce", "rhythm", 0.004, 0.025, 5, 7, 22, 3),
    ("weight_shift", "rhythm", 0.035, 0.016, 3, 4, 15, 9),
    ("step_touch", "rhythm", 0.03, 0.022, 12, 14, 24, 4),
    ("side_step", "rhythm", 0.045, 0.018, 16, 18, 20, 7),
    ("march", "rhythm", 0.012, 0.02, 22, 20, 35, 4),
    ("heel_tap", "rhythm", 0.018, 0.015, 10, 9, 18, 2),
    ("toe_tap", "rhythm", 0.015, 0.018, 14, 11, 23, 3),
    ("hip_sway", "rhythm", 0.045, 0.02, 4, 5, 14, 16),
    ("shoulder_groove", "rhythm", 0.012, 0.016, 5, 19, 27, 12),
    ("cross_step", "rhythm", 0.025, 0.022, 18, 10, 30, 10),
    ("rock_step", "rhythm", 0.02, 0.026, 20, 22, 28, 11),
    ("quarter_turn", "dynamic", 0.012, 0.022, 8, 27, 22, 16),
    ("half_turn", "dynamic", 0.018, 0.028, 12, 35, 28, 22),
    ("jump_pulse", "dynamic", 0, 0.02, 14, 52, 18, 3),
    ("chorus_open", "dynamic", 0.025, 0.03, 16, 65, 15, 8),
    ("chorus_pump", "dynamic", 0.02, 0.028, 20, 72, 55, 6),
    ("power_v", "dynamic", 0.018, 0.022, 10, 96, 10, 5),
    ("diagonal_reach", "dynamic", 0.025, 0.02, 9, 80, 12, 18),
    ("finish_pose", "dynamic", 0.008, 0.012, 2, 40, 35, 9),
    ("camera_point", "idol", 0.012, 0.015, 4, 35, 12, 5),
    ("wink_wave", "idol", 0.02, 0.018, 7, 80, 45, 8),
    ("double_wave", "idol", 0.012, 0.018, 5, 82, 48, 5),
    ("heart_offer", "idol", 0.008, 0.015, 3, 45, 52, 2),
    ("hand_on_heart", "idol", 0.012, 0.018, 4, 20, 62, 8),
    ("listen_headphones", "idol", 0.01, 0.014, 4, 76, 72, 9),
    ("mic_sing", "idol", 0.018, 0.018, 6, 38, 84, 7),
    ("peace_sign", "idol", 0.015, 0.016, 5, 65, 70, 10),
    ("finger_point_up", "idol", 0.014, 0.02, 7, 110, 8, 5),
    ("palm_present", "idol", 0.018, 0.016, 4, 30, 42, 12),
    ("small_clap", "idol", 0.012, 0.02, 5, 38, 45, 4),
    ("bow", "idol", 0, 0.012, 3, 5, 14, 0),
    ("shy_sway", "idol", 0.02, 0.015, 3, 16, 42, 13),
    ("salute", "idol", 0.012, 0.016, 4, 72, 78, 8),
    ("ribbon_wave", "idol", 0.026, 0.022, 8, 88, 32, 17),
    ("outro_thanks", "idol", 0.01, 0.014, 3, 36, 28, 5),
]
MOVES = {
    name: dict(
        category=category,
        beats=4,
        sway=sway,
        bounce=bounce,
        leg=leg,
        arm=arm,
        elbow=elbow,
        twist=twist,
    )
    for name, category, sway, bounce, leg, arm, elbow, twist in _RECIPES
}


HANDS = {
    "camera_point": {"pose": "point", "side": "right"},
    "finger_point_up": {"pose": "point", "side": "right"},
    "peace_sign": {"pose": "peace", "side": "right"},
    "mic_sing": {"pose": "mic_hold", "side": "right"},
    "double_wave": {"pose": "open", "side": "both"},
    "wink_wave": {"pose": "open", "side": "right"},
    "chorus_pump": {"pose": "fist", "side": "both"},
}


def evaluate(skeleton, spec, progress, beats):
    """レスト局所軸へ数式を適用。開始・終端は共通ニュートラルに滑らかに接続する。"""
    import math
    import numpy as np
    from motion import axis_rotation, rotation_basis

    name = spec["move"]
    recipe = MOVES[name]
    p = max(0.0, min(1.0, float(progress)))
    envelope = math.sin(math.pi * p) ** 2
    phase = math.tau * p * max(1.0, float(beats) / 2)
    swing = math.sin(phase)
    strength = spec.get("intensity", 0.7)
    activity = strength * envelope
    mirrored = spec.get("mirror", False)
    rotations = {}

    def set_rotation(bone, x=0.0, y=0.0, z=0.0):
        if mirrored:
            if bone.startswith("left"):
                bone = "right" + bone[4:]
            elif bone.startswith("right"):
                bone = "left" + bone[5:]
            y, z = -y, -z
        rotations[bone] = (
            axis_rotation("X", math.radians(x))
            @ axis_rotation("Y", math.radians(y))
            @ axis_rotation("Z", math.radians(z))
        )

    turn = spec.get("turnDegrees", {"quarter_turn": 90, "half_turn": 180}.get(name, 0))
    # 接地した足の向きを大角度で解放しない。予備動作で離地してから回し、正面で着地する。
    turn_lift = 0.0
    turn_activity = activity
    if turn:
        rise = min(1.0, p / 0.2, (1 - p) / 0.2)
        turn_lift = rise * rise * (3 - 2 * rise)
        turn_phase = max(0.0, min(1.0, (p - 0.22) / 0.56))
        turn_activity = strength * math.sin(math.pi * turn_phase) ** 2
    set_rotation("hips", y=turn_activity * turn)
    set_rotation(
        "chest",
        x=(18 * activity if name == "bow" else 0),
        y=recipe["twist"] * swing * activity,
    )
    set_rotation("spine", z=-3 * swing * activity)
    for side, sign in (("left", 1), ("right", -1)):
        one_side = name in (
            "camera_point",
            "wink_wave",
            "peace_sign",
            "salute",
            "finger_point_up",
            "mic_sing",
            "hand_on_heart",
            "palm_present",
            "diagonal_reach",
        )
        amount = 0.25 if one_side and side == "left" else 1.0
        raise_arm = recipe["arm"] * envelope * (0.65 + 0.35 * strength) * amount
        if name == "camera_point":
            raise_arm = 65 * envelope * (0.9 + 0.1 * strength) * amount
        set_rotation(
            side + "UpperArm",
            x=(5 * activity * amount if name == "camera_point" else 0),
            y=(
                -sign * 75 * activity * amount
                if name in ("camera_point", "heart_offer")
                else sign * 8 * swing * activity
            ),
            z=sign * (-65 + raise_arm),
        )
        set_rotation(side + "LowerArm", y=-sign * recipe["elbow"] * activity * amount)
        set_rotation(side + "Hand", x=12 * swing * activity if "wave" in name else 0)
        set_rotation(side + "UpperLeg", x=sign * recipe["leg"] * swing * activity)
        set_rotation(side + "LowerLeg", x=-abs(recipe["leg"] * swing * activity) * 0.5)
        set_rotation(side + "Foot", x=abs(recipe["leg"] * swing * activity) * 0.25)
        controlled = name in (
            "listen_headphones",
            "heart_offer",
            "shy_sway",
            "small_clap",
        ) or (
            side == "right"
            and name
            in (
                "peace_sign",
                "mic_sing",
                "hand_on_heart",
                "salute",
                "wink_wave",
                "palm_present",
            )
        )
        if controlled:
            set_rotation(side + "UpperArm", z=-65 * sign)
            set_rotation(side + "LowerArm")
    root = np.array(
        [
            recipe["sway"] * swing * activity
            + spec.get("step", 0) * envelope * strength,
            -recipe["bounce"] * (1 - math.cos(phase)) * activity,
            0.0,
        ]
    )
    root[0] += 0.03 * spec.get("weightShift", 0) * activity
    root[1] += 0.14 * turn_lift
    if name == "jump_pulse":
        root[1] += 0.075 * activity * max(0.0, swing) ** 2
    if mirrored:
        root[0] = -root[0]
    cache = getattr(skeleton, "authored_bind", None)
    if cache is None:
        bind = {}
        for node in skeleton.order:
            parent = skeleton.parents.get(node)
            bind[node] = (
                skeleton.rest[node]
                if parent is None
                else bind[parent] @ skeleton.rest[node]
            )

        # VRMが持つボーンの局所軸（Yが長手方向等）に依存しない人体基底。
        def position(bone):
            return bind[skeleton.bones[bone]][:3, 3]

        upper = "head" if "head" in skeleton.bones else "chest"
        up = position(upper) - position("hips")
        up /= np.linalg.norm(up)
        if "leftUpperArm" in skeleton.bones and "rightUpperArm" in skeleton.bones:
            across = position("leftUpperArm") - position("rightUpperArm")
        else:
            across = np.array([1.0, 0.0, 0.0])
        across -= up * np.dot(across, up)
        across /= np.linalg.norm(across)
        chirality = np.sign(np.linalg.det(bind[skeleton.bones["hips"]][:3, :3]))
        basis = np.column_stack((across, up, np.cross(across, up) * chirality))
        local_axes = {
            i: rotation_basis(bind[i], preserve_reflection=True).T @ basis
            for i in skeleton.order
        }
        shift_axes = {}
        for node in skeleton.order:
            parent = skeleton.parents.get(node)
            shift_axes[node] = (
                basis
                if parent is None
                else np.linalg.solve(bind[parent][:3, :3], basis)
            )
        cache = skeleton.authored_bind = basis, local_axes, shift_axes
    basis, local_axes, shift_axes = cache
    worlds = {}
    for node in skeleton.order:
        local = skeleton.rest[node].copy()
        bone = skeleton.names.get(node)
        if bone in rotations:
            axis = local_axes[node]
            local[:3, :3] = local[:3, :3] @ axis @ rotations[bone] @ axis.T
        if bone == "hips":
            # 骨盤の親のレスト基底へモデル座標の変位を戻す。
            local[:3, 3] += shift_axes[node] @ root
        parent = skeleton.parents.get(node)
        worlds[node] = local if parent is None else worlds[parent] @ local
    if envelope > 1e-12:
        _gesture_arms(skeleton, worlds, name, envelope, mirrored, local_axes)
    return worlds


def _gesture_arms(sk, worlds, name, weight, mirrored, local_axes):
    """手の意味を頭/胸からの距離で指定し、体格と局所軸が異なるVRMへ渡す。"""
    import numpy as np
    from motion import align_vectors, rotation_basis

    bones = sk.bones
    if "chest" not in bones or "head" not in bones:
        return
    chest, head = (worlds[bones[b]][:3, 3] for b in ("chest", "head"))
    basis = (
        rotation_basis(worlds[bones["chest"]], preserve_reflection=True)
        @ local_axes[bones["chest"]]
    )
    size = max(0.1, float(np.linalg.norm(head - chest))) / 0.29
    targets = {}
    # 基準座標: X=キャラクター左、Y=上、Z=前。頭/胸の周囲に手を置く。
    if name == "listen_headphones":
        targets = {
            side: (head, [sign * 0.105, 0.005, 0.015])
            for side, sign in (("left", 1), ("right", -1))
        }
    elif name == "peace_sign":
        targets = {"right": (head, [-0.16, 0.015, 0.09])}
    elif name == "mic_sing":
        targets = {"right": (head, [-0.065, -0.08, 0.12])}
    elif name == "hand_on_heart":
        targets = {"right": (chest, [-0.025, 0.02, 0.09])}
    elif name == "heart_offer":
        targets = {
            side: (chest, [sign * 0.085, 0.02, 0.28])
            for side, sign in (("left", 1), ("right", -1))
        }
    elif name == "salute":
        targets = {"right": (head, [-0.10, 0.06, 0.055])}
    elif name == "wink_wave":
        targets = {"right": (head, [-0.23, 0.06, 0.045])}
    elif name == "shy_sway":
        targets = {
            side: (chest, [sign * 0.075, -0.075, 0.13])
            for side, sign in (("left", 1), ("right", -1))
        }
    elif name == "small_clap":
        targets = {
            side: (chest, [sign * 0.04, 0.005, 0.25])
            for side, sign in (("left", 1), ("right", -1))
        }
    elif name == "palm_present":
        targets = {"right": (chest, [-0.27, 0.025, 0.20])}
    for side, (origin, offset) in targets.items():
        offset = np.asarray(offset, float) * size
        if mirrored:
            side = "left" if side == "right" else "right"
            offset[0] *= -1
        names = [side + suffix for suffix in ("UpperArm", "LowerArm", "Hand")]
        if not all(bone in bones for bone in names):
            continue
        upper, lower, hand = (bones[bone] for bone in names)
        a, b, c = (worlds[node][:3, 3].copy() for node in (upper, lower, hand))
        before = dict(worlds)
        goal = origin + basis @ offset
        lengths = np.linalg.norm(b - a), np.linalg.norm(c - b)
        delta = goal - a
        distance = float(np.linalg.norm(delta))
        if min(*lengths, distance) < 1e-8:
            continue
        distance = np.clip(
            distance, abs(lengths[0] - lengths[1]) + 1e-6, sum(lengths) * 0.995
        )
        axis = delta / np.linalg.norm(delta)
        goal = a + axis * distance
        pole = basis @ np.array([1 if side == "left" else -1, -0.65, 0.35])
        bend = pole - axis * np.dot(axis, pole)
        bend /= np.linalg.norm(bend)
        along = (lengths[0] ** 2 - lengths[1] ** 2 + distance**2) / (2 * distance)
        target_elbow = (
            a + along * axis + np.sqrt(max(0.0, lengths[0] ** 2 - along**2)) * bend
        )

        def rotate(node, before_vector, after_vector):
            sk.rotate_branch(worlds, node, align_vectors(before_vector, after_vector))

        rotate(upper, b - a, target_elbow - a)
        b, c = (worlds[node][:3, 3] for node in (lower, hand))
        rotate(lower, c - b, goal - b)
        # 全IKを先に解き、骨長が確定した局所回転同士を補間する。
        # 肩だけを部分回転してから肘を解くと、途中でgoalが肘の近傍を横切り軸が急変する。
        blended = sk.blend(
            before,
            worlds,
            lambda bone: (
                weight
                if bone.startswith(side) and not bone.endswith(("Leg", "Foot", "Toes"))
                else 0.0
            ),
        )
        worlds.clear()
        worlds.update(blended)
