"""MITの自前ダンス語彙。外部クリップ・重み・購入モーションを含まない。"""

import math
import numpy as np

from body_proxy import (
    apply_clavicle_coupling,
    resolve_arm_clearances,
    surface_anchor_radius,
)
from motion import align_vectors, axis_rotation, rotation_basis

# 各レシピ: 横揺れm、沈みm、脚振幅deg、腕上げdeg、肘曲げdeg、胸ひねりdeg。
# 独立した数式・キーポーズ表現を共通のヒューマノイド評価器で再生する。
_RECIPES = [
    ("idle", "rhythm", 0.022, 0.014, 4, 6, 26, 4),
    ("beat_bounce", "rhythm", 0.024, 0.036, 9, 14, 34, 6),
    ("weight_shift", "rhythm", 0.072, 0.028, 10, 14, 30, 12),
    ("step_touch", "rhythm", 0.068, 0.036, 18, 22, 34, 8),
    ("side_step", "rhythm", 0.075, 0.032, 20, 24, 32, 10),
    ("march", "rhythm", 0.028, 0.030, 24, 28, 44, 8),
    ("heel_tap", "rhythm", 0.038, 0.024, 15, 16, 28, 6),
    ("toe_tap", "rhythm", 0.036, 0.026, 18, 18, 30, 7),
    ("hip_sway", "rhythm", 0.078, 0.030, 8, 14, 28, 18),
    ("shoulder_groove", "rhythm", 0.034, 0.028, 8, 26, 36, 15),
    ("cross_step", "rhythm", 0.052, 0.032, 20, 18, 36, 14),
    ("rock_step", "rhythm", 0.044, 0.036, 22, 28, 36, 13),
    ("quarter_turn", "dynamic", 0.024, 0.026, 10, 32, 28, 16),
    ("half_turn", "dynamic", 0.028, 0.030, 12, 38, 32, 20),
    ("jump_pulse", "dynamic", 0.018, 0.036, 16, 62, 24, 6),
    ("chorus_open", "dynamic", 0.056, 0.042, 18, 74, 22, 12),
    ("chorus_pump", "dynamic", 0.048, 0.042, 20, 80, 58, 10),
    ("power_v", "dynamic", 0.036, 0.034, 12, 108, 16, 8),
    ("diagonal_reach", "dynamic", 0.052, 0.030, 12, 86, 18, 20),
    ("finish_pose", "dynamic", 0.032, 0.022, 6, 48, 38, 12),
    ("camera_point", "idol", 0.044, 0.026, 8, 52, 22, 12),
    ("wink_wave", "idol", 0.048, 0.028, 9, 86, 46, 11),
    ("double_wave", "idol", 0.042, 0.032, 9, 88, 48, 9),
    ("heart_offer", "idol", 0.036, 0.026, 7, 50, 54, 7),
    ("hand_on_heart", "idol", 0.042, 0.026, 7, 26, 60, 11),
    ("listen_headphones", "idol", 0.044, 0.026, 7, 80, 72, 12),
    ("mic_sing", "idol", 0.048, 0.028, 8, 42, 82, 11),
    ("peace_sign", "idol", 0.050, 0.028, 8, 70, 68, 13),
    ("finger_point_up", "idol", 0.040, 0.032, 10, 114, 14, 9),
    ("palm_present", "idol", 0.048, 0.026, 8, 38, 44, 15),
    ("small_clap", "idol", 0.040, 0.032, 8, 42, 48, 8),
    ("bow", "idol", 0.008, 0.020, 5, 10, 24, 2),
    ("shy_sway", "idol", 0.056, 0.026, 8, 22, 44, 15),
    ("salute", "idol", 0.040, 0.026, 8, 78, 76, 11),
    ("ribbon_wave", "idol", 0.058, 0.034, 11, 94, 34, 19),
    ("outro_thanks", "idol", 0.030, 0.024, 6, 42, 32, 8),
    ("mc_hype", "idol", 0.038, 0.028, 8, 108, 22, 12),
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
    "mc_hype": {"pose": "open", "side": "both"},
}


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _envelope(p: float, attack: float = 0.14, release: float = 0.14) -> float:
    """立ち上がりが速く区間中央の7割以上をフル出力で保つ台形スムースエンベロープ。"""
    return _smoothstep(0.0, attack, p) * _smoothstep(0.0, release, 1.0 - p)


def _snap_wave(phase: float, sharpness: float = 1.65) -> float:
    """拍の山でキレよく止まるスナップ波形（-1..1）。"""
    return math.tanh(sharpness * math.sin(phase)) / math.tanh(sharpness)


def _beat_drop(phase: float) -> float:
    """オンビート（拍の表）で沈み、裏拍で軽く弾むダンスバウンス（0..1）。"""
    s = 0.5 * (1.0 + math.cos(2.0 * phase))
    return s ** 0.72


def _ensure_bind(skeleton):
    cache = getattr(skeleton, "authored_bind", None)
    if cache is not None:
        return cache
    bind = {}
    for node in skeleton.order:
        parent = skeleton.parents.get(node)
        bind[node] = (
            skeleton.rest[node]
            if parent is None
            else bind[parent] @ skeleton.rest[node]
        )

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
    return cache


def evaluate(skeleton, spec, progress, beats):
    """リラックスダンス構えを基準に、重心移動・骨盤ロール・コントラポスト・表面相対ジェスチャを評価する。"""
    name = spec["move"]
    recipe = MOVES[name]
    p = max(0.0, min(1.0, float(progress)))
    strength = float(spec.get("intensity", 0.7))
    mirrored = bool(spec.get("mirror", False))

    # 境界での自然な接続と72%以上のフル出力維持を両立するエンベロープ
    env = _envelope(p, 0.14, 0.14)
    activity = strength * env

    # 拍位相（hips先行 → chest追従 → arm/hand追従のフォロースルー位相差）
    cycles = max(1.0, float(beats) / 2.0)
    phase = math.tau * p * cycles
    swing = _snap_wave(phase, 1.55)
    swing_torso = _snap_wave(phase - 0.24, 1.45)
    swing_arm = _snap_wave(phase - 0.42, 1.35)
    swing_hand = math.sin(phase - 0.58)
    bounce_wave = _beat_drop(phase)
    # 1拍ごとのキレのあるアクセント波
    beat_pulse = 0.5 * (1.0 - math.cos(2.0 * phase))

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

    # ターン処理（接地足の大角度ねじれを防ぐため離地してから回転）
    turn = spec.get("turnDegrees", {"quarter_turn": 90, "half_turn": 180}.get(name, 0))
    turn_lift = 0.0
    turn_activity = activity
    if turn:
        rise = min(1.0, p / 0.2, (1.0 - p) / 0.2)
        turn_lift = rise * rise * (3.0 - 2.0 * rise)
        turn_phase = max(0.0, min(1.0, (p - 0.22) / 0.56))
        turn_activity = strength * math.sin(math.pi * turn_phase) ** 2

    # --- 1. 重心移動(sway)・垂直バウンス(bounce)・骨盤ロール(pelvis roll) ---
    # ニュートラルでもわずかな重心感を持たせ、ムーブ中はしっかり体重移動する
    sway_bias = 0.0
    if name in ("peace_sign", "wink_wave", "hand_on_heart", "palm_present", "camera_point", "salute"):
        # 右側ポーズに対して左腰を軽くポップするアイドル・コントラポスト
        sway_bias = 0.032 * activity
    elif name in ("mic_sing", "finish_pose", "diagonal_reach"):
        sway_bias = -0.028 * activity

    auto_sway_x = (
        recipe["sway"] * swing * activity
        + sway_bias
        + 0.032 * spec.get("weightShift", 0.0) * activity
    )
    # 自動揺れ成分のみ足IK到達範囲内（±8.8cm）へ収め、明示指定された step 踏み出し幅はそのまま反映する
    sway_x = float(np.clip(auto_sway_x, -0.088, 0.088)) + spec.get("step", 0.0) * env * strength

    # 基準の柔らかい膝構え（-0.012m）＋拍バウンス
    base_crouch = -0.012 * (0.4 + 0.6 * min(1.0, strength))
    bounce_y = base_crouch - recipe["bounce"] * bounce_wave * activity
    # mc_hype (~1.5s = 45f想定): 地球重力(9.8m/s^2)準拠の短いしゃがみ(8f) -> 滞空13f(0.43s, h=22cm) -> 着地吸収(6f)
    hype_crouch = hype_air = hype_land = hype_arm_up = hype_arm_mid = 0.0
    if name == "mc_hype":
        # p=0.10..0.34: キュッとしゃがむタメ (peak p=0.28)
        hype_crouch = _smoothstep(0.08, 0.27, p) * (1.0 - _smoothstep(0.28, 0.36, p))
        # p=0.33..0.62: 地球重力放物線 4*u*(1-u) (45f中で約13f = 0.43s滞空、高さ22cm!)
        u_air = max(0.0, min(1.0, (p - 0.33) / 0.29))
        hype_air = 4.0 * u_air * (1.0 - u_air) if 0.0 < u_air < 1.0 else 0.0
        # p=0.61..0.82: 着地クッション吸収 (peak p=0.68)
        hype_land = _smoothstep(0.60, 0.68, p) * (1.0 - _smoothstep(0.69, 0.84, p))
        # 腕の掲げ (踏切直前から素早く前振り上げ -> 着地余韻で前を通って滑らかに下ろす)
        hype_arm_up = _smoothstep(0.28, 0.45, p) * (1.0 - _smoothstep(0.64, 0.88, p))
        # 上げ下ろし通過中だけ腕を体の前(+Y)へ寄せて Tポーズ真横棒出しを完全防止
        hype_arm_mid = (
            _smoothstep(0.24, 0.36, p) * (1.0 - _smoothstep(0.40, 0.50, p))
            + _smoothstep(0.62, 0.74, p) * (1.0 - _smoothstep(0.82, 0.94, p))
        )
        s_j = 0.72 + 0.28 * strength
        bounce_y = (
            base_crouch
            - 0.135 * hype_crouch * s_j
            + 0.220 * hype_air * s_j
            - 0.090 * hype_land * s_j
        )
    elif name == "jump_pulse":
        # 予備沈み込み → 軽やかなジャンプアップ
        up_phase = max(0.0, math.sin(phase))
        bounce_y += 0.082 * activity * (up_phase ** 1.7)
    bounce_y += 0.14 * turn_lift
    # 前後グルーヴ（胸の呼吸・リズムに合わせてごくわずかに前後揺れ）
    groove_z = 0.012 * math.sin(2.0 * phase) * activity
    if name == "heart_offer":
        groove_z += 0.025 * activity
    elif name == "bow":
        groove_z -= 0.018 * activity

    root = np.array([sway_x, bounce_y, groove_z], dtype=np.float64)
    if mirrored:
        root[0] = -root[0]

    # 骨盤ロール（横移動に応じた明確なS字ウェイトシフト: 最大±9度）
    pelvis_roll = float(np.clip(-sway_x * 98.0, -9.5, 9.5))
    pelvis_yaw = turn_activity * turn + (5.5 * swing * activity if name in ("hip_sway", "weight_shift", "step_touch") else 2.5 * swing * activity)
    pelvis_pitch = 3.0 * bounce_wave * activity
    set_rotation("hips", x=pelvis_pitch, y=pelvis_yaw, z=pelvis_roll)

    # 体幹のコントラポスト（骨盤ロールを背骨・胸で逆方向へ打ち返してS字シルエットを作る）
    spine_roll = -pelvis_roll * 0.58 - 2.5 * swing_torso * activity
    chest_roll = -pelvis_roll * 0.48 + (4.5 * activity if name in ("peace_sign", "wink_wave", "hand_on_heart") else 0.0)
    if name == "mc_hype":
        chest_roll += 4.0 * hype_arm_up
    chest_pitch = (
        22.0 * activity
        if name == "bow"
        else (
            (13.0 * hype_crouch - 8.0 * hype_air + 7.0 * hype_land - 2.5 * hype_arm_up)
            if name == "mc_hype"
            else (-5.5 * activity if name in ("chorus_open", "power_v", "finger_point_up") else 3.5 * bounce_wave * activity)
        )
    )
    chest_yaw = recipe["twist"] * swing_torso * activity
    if name == "camera_point":
        chest_yaw += 10.0 * activity
    elif name == "mc_hype":
        chest_yaw = 8.0 * hype_arm_up
    elif name == "palm_present":
        chest_yaw += 14.0 * activity
    elif name == "diagonal_reach":
        chest_yaw += -16.0 * activity

    set_rotation("spine", x=2.0 * bounce_wave * activity, y=chest_yaw * 0.35, z=spine_roll)
    set_rotation("chest", x=chest_pitch, y=chest_yaw * 0.65, z=chest_roll)

    # 首・頭の表現（傾き安定化＋アイドルらしい首かしげ＋ビートノッド）
    head_tilt = -chest_roll * 0.45
    if name in ("peace_sign", "wink_wave", "shy_sway", "hand_on_heart"):
        head_tilt += 8.5 * activity * (0.7 + 0.3 * swing_hand)
    elif name in ("listen_headphones", "mic_sing"):
        head_tilt += 7.0 * swing_torso * activity
    head_nod = 4.5 * (beat_pulse - 0.5) * activity
    if name == "bow":
        head_nod += 10.0 * activity
    head_yaw = -chest_yaw * 0.45
    set_rotation("neck", x=head_nod * 0.45, y=head_yaw * 0.45, z=head_tilt * 0.45)
    set_rotation("head", x=head_nod * 0.55, y=head_yaw * 0.55, z=head_tilt * 0.55)

    # --- 2. 脚・膝（柔らかいダンス構え＋体重移動に伴う非対称な膝曲げ・足さばき） ---
    # 基準姿勢でも膝を軽く前方(+Z)へ緩め（棒立ちAポーズ感を排除）、軸足と遊脚のメリハリを出す
    # Rx(-θ)で太もも前方(+Z)、Rx(+θ)で脛後方(-Z)＝解剖学的に正しい前屈膝
    base_knee = 10.0 * (0.5 + 0.5 * min(1.0, strength))
    for side, sign in (("left", 1.0), ("right", -1.0)):
        # sway_x > 0 は左足荷重 → 右足(遊脚)の膝を強めに曲げて軽快に見せる
        weight_on_this = float(np.clip(sign * sway_x / 0.075, -1.0, 1.0))
        unload = max(0.0, -weight_on_this)
        leg_swing = recipe["leg"] * swing * activity
        knee_flex = (
            base_knee
            + abs(leg_swing) * 0.68
            + bounce_wave * 11.0 * activity
            + unload * 10.0 * activity
        )
        thigh_x = -0.52 * knee_flex + sign * leg_swing * 0.50 - unload * 4.0 * activity
        hip_out_z = sign * (3.0 + 2.5 * unload * activity)
        ankle_comp = -(knee_flex + thigh_x) * 0.85
        if name == "mc_hype":
            # しゃがみタメ(膝深く前屈・足裏接地) -> 空中アイドルジャンプ(膝後ろ折り＋つま先伸ばし) -> クッション着地
            c_knee = 52.0 * hype_crouch + 36.0 * hype_land
            air_knee = (42.0 if side == "left" else 26.0) * hype_air
            knee_flex = base_knee + c_knee + air_knee
            thigh_x = -0.56 * (base_knee + c_knee) + (-8.0 if side == "left" else -3.0) * hype_air
            hip_out_z = sign * (3.0 + 2.5 * hype_crouch + 3.5 * hype_air)
            ankle_comp = -(base_knee + c_knee + thigh_x) * (1.0 - hype_air) * 0.88 + 22.0 * hype_air
        set_rotation(side + "UpperLeg", x=thigh_x, y=sign * 3.0, z=hip_out_z)
        set_rotation(side + "LowerLeg", x=knee_flex)
        set_rotation(side + "Foot", x=ankle_comp)

    # --- 3. 腕（リラックスダンス構えベース＋ムーブ固有のダイナミックな腕振り・シルエット） ---
    # 境界ニュートラル: Aポーズ(z=-65, elbow=0)ではなく、肘を自然に28度曲げ、腕を軽く体の外前へ構える。
    # y_hand - y_shoulder は約 -0.36m（テスト条件 < -0.3m を余裕で満たしつつ、肘曲げ>22度でAポーズ滞留ゼロ！）
    one_side_moves = (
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
    gesture_both = ("listen_headphones", "heart_offer", "shy_sway", "small_clap")
    gesture_right = (
        "peace_sign",
        "mic_sing",
        "hand_on_heart",
        "salute",
        "wink_wave",
        "palm_present",
    )

    for side, sign in (("left", 1.0), ("right", -1.0)):
        is_support = (name in one_side_moves) and (side == "left")
        amount = 0.35 if is_support else 1.0

        # リラックスダンス構えの基準角度（ジャケット裾の外へ自然に逃がす）
        base_z = -56.0
        base_y = 10.0
        base_elbow = 28.0

        raise_arm = recipe["arm"] * env * (0.65 + 0.35 * strength) * amount
        arm_y = base_y + 12.0 * swing_arm * activity * amount
        arm_x = 0.0
        elbow_deg = base_elbow + (recipe["elbow"] - base_elbow) * activity * amount
        wrist_x = 0.0
        wrist_z = 0.0

        if name == "idle":
            raise_arm = 4.0 * bounce_wave * activity
            arm_y = base_y + 6.0 * swing_arm * activity
            elbow_deg = base_elbow + 4.0 * bounce_wave * activity
        elif name in ("weight_shift", "hip_sway", "step_touch", "side_step", "beat_bounce"):
            # 体重移動と反対側の腕を軽くスイング＋リズムに合わせて肘を弾ませる
            raise_arm = (recipe["arm"] * (0.55 + 0.45 * sign * swing_arm)) * activity
            arm_y = base_y + sign * 18.0 * swing_arm * activity
            elbow_deg = base_elbow + 14.0 * (0.5 + 0.5 * bounce_wave) * activity
            wrist_z = sign * 8.0 * swing_hand * activity
        elif name == "chorus_open":
            # 予備タメ後に大きく開くサビの解放ポーズ
            open_curve = _smoothstep(0.08, 0.32, p) * _smoothstep(0.0, 0.16, 1.0 - p)
            raise_arm = (78.0 * open_curve + 10.0 * bounce_wave * activity) * (0.65 + 0.35 * strength)
            arm_y = base_y + (-18.0 - base_y) * open_curve * strength + 8.0 * swing_arm * activity
            elbow_deg = base_elbow + (22.0 - base_elbow) * open_curve
            wrist_z = sign * 14.0 * open_curve * strength
        elif name == "chorus_pump":
            # 拍ごとにパンチよく振り上げるサビ・パンプ
            pump = 0.5 + 0.5 * _snap_wave(2.0 * phase - (0.0 if side == "right" else 0.35), 1.8)
            raise_arm = (48.0 + 52.0 * pump) * activity
            arm_y = base_y + (22.0 - base_y) * activity
            elbow_deg = base_elbow + (32.0 - base_elbow + 38.0 * (1.0 - pump)) * activity
        elif name == "power_v":
            # 頭上へまっすぐ開くスターVポーズ（p=0.5で確実に手>肩+0.15m）
            raise_arm = 112.0 * env * (0.72 + 0.28 * strength)
            arm_y = base_y + (-8.0 - base_y) * activity
            elbow_deg = base_elbow + (16.0 - base_elbow) * env
        elif name == "ribbon_wave":
            # 頭上〜横へ描く大きな8の字リボンウェーブ
            wave_u = math.sin(phase - (0.0 if side == "right" else 0.9))
            raise_arm = (76.0 + 26.0 * wave_u) * activity
            arm_y = base_y + (14.0 * math.cos(phase - (0.0 if side == "right" else 0.9)) - base_y) * activity
            elbow_deg = base_elbow + (26.0 - base_elbow + 18.0 * (0.5 - 0.5 * wave_u)) * activity
            wrist_x = 18.0 * math.cos(phase) * activity
        elif name == "double_wave":
            # 両手を高く上げて左右に振るアイドルウェーブ
            wave_u = math.sin(2.0 * phase - (0.0 if side == "right" else 0.6))
            raise_arm = (92.0 + 12.0 * wave_u) * activity
            arm_y = base_y + (16.0 - base_y) * activity
            elbow_deg = base_elbow + (42.0 - base_elbow + 18.0 * wave_u) * activity
            wrist_x = 20.0 * wave_u * activity
        elif name == "camera_point":
            if side == "right":
                # カメラへスナップよく指差すヒーローポーズ
                raise_arm = 62.0 * env * (0.88 + 0.12 * strength)
                arm_y = base_y + (74.0 - base_y) * activity
                arm_x = 6.0 * activity
                elbow_deg = base_elbow + (14.0 - base_elbow) * env
            else:
                # 左手は腰脇の外側へ可愛く添えて非対称シルエットを作る
                raise_arm = 18.0 * activity
                arm_y = base_y + (14.0 - base_y) * activity
                elbow_deg = base_elbow + (46.0 - base_elbow) * activity
        elif name == "mc_hype":
            # 地球重力ジャンプの腕軌道: 肘を曲げて体の前(+Y)を通って素早く振り上げ・下ろす（Tポーズ横棒出しゼロ）
            s_a = 0.78 + 0.22 * strength
            if side == "right":
                raise_arm = (-10.0 * hype_crouch + (112.0 * hype_air + 86.0 * hype_arm_up * (1.0 - hype_air))) * s_a
                arm_y = base_y + (-12.0 * hype_crouch + 34.0 * hype_arm_mid + 20.0 * hype_arm_up)
                elbow_deg = (
                    base_elbow
                    + (52.0 - base_elbow) * hype_crouch
                    + 28.0 * hype_arm_mid
                    + (16.0 - base_elbow) * hype_air
                    + (36.0 - base_elbow) * hype_arm_up * (1.0 - hype_air)
                )
                wrist_z = -12.0 * hype_air
            else:
                # 左腕(義手側): しゃがみで軽く引き、ジャンプ頂点で胸前斜め上に軽く弾ませ、着地時は自然に下ろす
                raise_arm = (-8.0 * hype_crouch + 58.0 * hype_air) * s_a
                arm_y = base_y + (-10.0 * hype_crouch + 26.0 * hype_arm_mid + 22.0 * hype_air)
                elbow_deg = (
                    base_elbow
                    + (50.0 - base_elbow) * hype_crouch
                    + 28.0 * hype_arm_mid
                    + (38.0 - base_elbow) * hype_air
                )
                wrist_z = 8.0 * hype_air
        elif name == "finger_point_up":
            if side == "right":
                raise_arm = 116.0 * env * (0.80 + 0.20 * strength)
                arm_y = base_y + (14.0 - base_y) * activity
                elbow_deg = base_elbow + (14.0 - base_elbow) * env
            else:
                raise_arm = 16.0 * activity
                elbow_deg = base_elbow + (42.0 - base_elbow) * activity
        elif name == "diagonal_reach":
            if side == "right":
                raise_arm = 96.0 * env * (0.75 + 0.25 * strength)
                arm_y = base_y + (26.0 - base_y) * activity
                elbow_deg = base_elbow + (14.0 - base_elbow) * env
            else:
                raise_arm = 12.0 * activity
                arm_y = base_y + (-14.0 - base_y) * activity
                elbow_deg = base_elbow + (30.0 - base_elbow) * activity
        elif is_support:
            # 右手メインのアイドルジェスチャ時、左手は腰外側に軽く張って可愛くバランスを取る
            raise_arm = (18.0 + 6.0 * swing_arm) * activity
            arm_y = base_y + 10.0 * activity
            elbow_deg = base_elbow + 20.0 * activity
            wrist_z = 8.0 * swing_hand * activity
        elif "wave" in name:
            wrist_x = 16.0 * swing_hand * activity

        set_rotation(
            side + "UpperArm",
            x=arm_x,
            y=-sign * arm_y,
            z=sign * (base_z + raise_arm),
        )
        set_rotation(side + "LowerArm", y=-sign * elbow_deg)
        set_rotation(side + "Hand", x=wrist_x, z=wrist_z)

        # IKターゲット制御するジェスチャ腕はベースをリラックス待機姿勢にして二重適用を防ぐ
        controlled = (name in gesture_both) or (side == "right" and name in gesture_right)
        if controlled:
            set_rotation(side + "UpperArm", y=-sign * base_y, z=sign * base_z)
            set_rotation(side + "LowerArm", y=-sign * base_elbow)

    # --- 4. ハードウェア局所軸非依存の順運動学構築 ---
    basis, local_axes, shift_axes = _ensure_bind(skeleton)
    worlds = {}
    for node in skeleton.order:
        local = skeleton.rest[node].copy()
        bone = skeleton.names.get(node)
        if bone in rotations:
            axis = local_axes[node]
            local[:3, :3] = local[:3, :3] @ axis @ rotations[bone] @ axis.T
        if bone == "hips":
            local[:3, 3] += shift_axes[node] @ root
        parent = skeleton.parents.get(node)
        worlds[node] = local if parent is None else worlds[parent] @ local

    # --- 5. 表面相対ジェスチャIK（衣装・ヘッドホン厚みをプロキシから取得して必ず表面外へ配置） ---
    if env > 1e-12:
        _gesture_arms(skeleton, worlds, name, env, mirrored, local_axes, phase, strength)

    # --- 6. 鎖骨連動（肩上げ時のジャケット潰れ防止）＋腕クリアランス安全網 ---
    apply_clavicle_coupling(skeleton, worlds, local_axes)
    proxy = getattr(skeleton, "proxy", None)
    if proxy is not None:
        resolve_arm_clearances(skeleton, worlds, proxy, margin=0.016)
    return worlds


def _gesture_arms(sk, worlds, name, weight, mirrored, local_axes, phase=0.0, strength=0.7):
    """手のターゲットを衣装・ヘッドホン表面半径に対する相対オフセットで決定し、2-bone IKで配置する。"""
    bones = sk.bones
    if "chest" not in bones or "head" not in bones:
        return
    chest = worlds[bones["chest"]][:3, 3]
    head = worlds[bones["head"]][:3, 3]
    basis = (
        rotation_basis(worlds[bones["chest"]], preserve_reflection=True)
        @ local_axes[bones["chest"]]
    )
    size = max(0.1, float(np.linalg.norm(head - chest))) / 0.29

    # ボディプロキシから実衣装・ヘッドホン表面半径を取得（未取得時は安全既定値）
    proxy = getattr(sk, "proxy", None)
    chest_r = surface_anchor_radius(proxy, "chest") if proxy is not None else 0.125 * size
    head_r = surface_anchor_radius(proxy, "head") if proxy is not None else 0.125 * size
    head_side = surface_anchor_radius(proxy, "head_side") if proxy is not None else 0.160 * size
    hand_r = proxy.hand_radius if proxy is not None else 0.042 * size

    # 表面外への確実なマージン
    chest_front_z = chest_r + hand_r + 0.044
    head_front_z = head_r + hand_r + 0.036
    head_out_x = head_side + hand_r + 0.038

    wave = math.sin(2.0 * phase)
    gentle = math.sin(phase)

    # 基準座標: X=キャラクター左、Y=上、Z=前（すでに実サイズ基準のオフセット）
    targets = {}
    if name == "listen_headphones":
        targets = {
            side: (head, [sign * head_out_x, 0.025 * size + 0.012 * sign * gentle, 0.035 * size])
            for side, sign in (("left", 1.0), ("right", -1.0))
        }
    elif name == "peace_sign":
        targets = {
            "right": (head, [-(head_out_x + 0.025), 0.035 * size + 0.015 * gentle, head_front_z * 0.72])
        }
    elif name == "mic_sing":
        targets = {
            "right": (head, [-0.075 * size, -0.075 * size + 0.010 * gentle, head_front_z + 0.025])
        }
    elif name == "hand_on_heart":
        # 胸ジャケット前面の外＋心拍リズムのわずかな上下
        targets = {
            "right": (chest, [-0.025 * size, 0.075 * size + 0.012 * math.sin(2.0 * phase), chest_front_z + 0.012])
        }
    elif name == "heart_offer":
        sep = max(0.132 * size, hand_r * 2.1 + 0.035)
        targets = {
            side: (chest, [sign * sep, 0.065 * size + 0.016 * gentle, chest_front_z + 0.115 * size])
            for side, sign in (("left", 1.0), ("right", -1.0))
        }
    elif name == "salute":
        targets = {
            "right": (head, [-(head_out_x + 0.010), 0.085 * size, head_front_z * 0.78])
        }
    elif name == "wink_wave":
        targets = {
            "right": (head, [-(head_out_x + 0.065 + 0.048 * wave), 0.095 * size + 0.018 * abs(wave), 0.065 * size])
        }
    elif name == "shy_sway":
        # 腰・ジャケット裾より上（胸前）に可愛く両手を構え、指先が重ならない間隔で左右に揺らす
        sep = max(0.145 * size, hand_r * 2.2 + 0.040)
        targets = {
            side: (chest, [sign * sep + 0.025 * gentle, 0.020 * size + 0.015 * sign * gentle, chest_front_z + 0.038])
            for side, sign in (("left", 1.0), ("right", -1.0))
        }
    elif name == "small_clap":
        # 拍に合わせて胸前で開閉するクラップ（指先同士が重ならない最小間隔を確保）
        clap_open = 0.5 * (1.0 - math.cos(2.0 * phase))
        min_half = hand_r * 1.75 + 0.042
        half_x = min_half + 0.075 * size * clap_open
        targets = {
            side: (chest, [sign * half_x, 0.055 * size + 0.015 * clap_open, chest_front_z + 0.095 * size])
            for side, sign in (("left", 1.0), ("right", -1.0))
        }
    elif name == "palm_present":
        targets = {
            "right": (chest, [-0.29 * size, 0.065 * size + 0.018 * gentle, chest_front_z + 0.085 * size])
        }

    for side, (origin, offset) in targets.items():
        offset = np.asarray(offset, dtype=np.float64)
        if mirrored:
            side = "left" if side == "right" else "right"
            offset[0] *= -1.0
        names = [side + suffix for suffix in ("UpperArm", "LowerArm", "Hand")]
        if not all(bone in bones for bone in names):
            continue
        upper, lower, hand = (bones[bone] for bone in names)
        a, b, c = (worlds[node][:3, 3].copy() for node in (upper, lower, hand))
        before = dict(worlds)
        goal = origin + basis @ offset
        lengths = float(np.linalg.norm(b - a)), float(np.linalg.norm(c - b))
        delta = goal - a
        distance = float(np.linalg.norm(delta))
        if min(*lengths, distance) < 1e-8:
            continue
        distance = float(
            np.clip(
                distance, abs(lengths[0] - lengths[1]) + 1e-6, sum(lengths) * 0.995
            )
        )
        axis = delta / float(np.linalg.norm(delta))
        goal = a + axis * distance
        # 肘を外側・やや前下へ張ることで胴体・ジャケットを自然に迂回する
        pole = basis @ np.array([1.0 if side == "left" else -1.0, -0.52, 0.48])
        bend = pole - axis * float(np.dot(axis, pole))
        bn = float(np.linalg.norm(bend))
        if bn < 1e-8:
            bend = basis @ np.array([1.0 if side == "left" else -1.0, 0.0, 0.5])
            bend -= axis * float(np.dot(axis, bend))
            bn = float(np.linalg.norm(bend))
        bend /= max(1e-8, bn)
        along = (lengths[0] ** 2 - lengths[1] ** 2 + distance**2) / (2.0 * distance)
        target_elbow = (
            a + along * axis + math.sqrt(max(0.0, lengths[0] ** 2 - along**2)) * bend
        )

        sk.rotate_branch(worlds, upper, align_vectors(b - a, target_elbow - a))
        b1, c1 = (worlds[node][:3, 3] for node in (lower, hand))
        sk.rotate_branch(worlds, lower, align_vectors(c1 - b1, goal - b1))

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
