"""動画フレーズ採取の2D投影・固定骨長foreshortening・3D事前分布・時間滑らかさを統合するフレーズ全体軌跡最適化ソルバー。"""

import math
import numpy as np

from animation import quaternion

# 主要ボーンのMediaPipeランドマーク対（video_phrase.BODYと一致）
OPTIMIZE_BONES = {
    "leftUpperArm": (11, 13),
    "leftLowerArm": (13, 15),
    "rightUpperArm": (12, 14),
    "rightLowerArm": (14, 16),
    "leftUpperLeg": (23, 25),
    "leftLowerLeg": (25, 27),
    "rightUpperLeg": (24, 26),
    "rightLowerLeg": (26, 28),
}

# 対称ペア（左右の固定骨長を統一して片側遮蔽時の伸縮を抑える）
SYMMETRIC_PAIRS = (
    ("leftUpperArm", "rightUpperArm"),
    ("leftLowerArm", "rightLowerArm"),
    ("leftUpperLeg", "rightUpperLeg"),
    ("leftLowerLeg", "rightLowerLeg"),
)

SCALE_ANCHOR_PAIRS = (
    (11, 23),
    (12, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
)


def _build_pentadiagonal(weights, lam_vel, lam_acc):
    """対称正定値5対角行列 diag(w) + lam_vel*D1^T D1 + lam_acc*D2^T D2 の3対角(d0, d1, d2)を O(N) で構築する。"""
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-4)
    n = len(w)
    d0 = w.copy()
    d1 = np.zeros(max(n - 1, 0), dtype=np.float64)
    d2 = np.zeros(max(n - 2, 0), dtype=np.float64)
    if n >= 2 and lam_vel:
        d0[0] += lam_vel
        d0[-1] += lam_vel
        if n > 2:
            d0[1:-1] += 2.0 * lam_vel
        d1 -= lam_vel
    if n >= 3 and lam_acc:
        d0[0] += lam_acc
        d0[-1] += lam_acc
        if n == 3:
            d0[1] += 4.0 * lam_acc
        else:
            d0[1] += 5.0 * lam_acc
            d0[-2] += 5.0 * lam_acc
            if n > 4:
                d0[2:-2] += 6.0 * lam_acc
        d1[0] -= 2.0 * lam_acc
        d1[-1] -= 2.0 * lam_acc
        if n > 3:
            d1[1:-1] -= 4.0 * lam_acc
        d2 += lam_acc
    return d0, d1, d2


class _PentadiagonalSolver:
    """対称正定値5対角行列の O(N) LDL^T 帯分解を保持し、複数右辺・反復で再利用する。"""

    def __init__(self, weights, lam_vel, lam_acc):
        self.w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-4)
        self.n = len(self.w)
        d0, d1, d2 = _build_pentadiagonal(self.w, lam_vel, lam_acc)
        diag = np.empty(self.n, dtype=np.float64)
        l1 = np.zeros(max(self.n - 1, 0), dtype=np.float64)
        l2 = np.zeros(max(self.n - 2, 0), dtype=np.float64)
        for i in range(self.n):
            v = d0[i]
            if i >= 1:
                v -= (l1[i - 1] ** 2) * diag[i - 1]
            if i >= 2:
                v -= (l2[i - 2] ** 2) * diag[i - 2]
            diag[i] = max(v, 1e-12)
            if i + 1 < self.n:
                s1 = d1[i]
                if i >= 1:
                    s1 -= l1[i - 1] * l2[i - 1] * diag[i - 1]
                l1[i] = s1 / diag[i]
            if i + 2 < self.n:
                l2[i] = d2[i] / diag[i]
        self.diag = diag
        self.l1 = l1
        self.l2 = l2

    def solve_weighted(self, target):
        """(diag(w) + lam_vel*G1 + lam_acc*G2) x = w * target を O(N) 前進・後退代入で解く。"""
        n = self.n
        if n <= 1:
            return np.asarray(target, dtype=np.float64).copy()
        y = self.w * np.asarray(target, dtype=np.float64)
        l1, l2, diag = self.l1, self.l2, self.diag
        for i in range(1, n):
            v = y[i] - l1[i - 1] * y[i - 1]
            if i >= 2:
                v -= l2[i - 2] * y[i - 2]
            y[i] = v
        y /= diag
        for i in range(n - 2, -1, -1):
            v = y[i] - l1[i] * y[i + 1]
            if i + 2 < n:
                v -= l2[i] * y[i + 2]
            y[i] = v
        return y


def _solve_trajectory_1d(target, weights, lam_vel, lam_acc):
    """重み付きデータ項＋1次/2次平滑化項の凸二次問題を O(N) 5対角帯解法で厳密に解く。"""
    if len(target) <= 1:
        return np.asarray(target, dtype=np.float64).copy()
    return _PentadiagonalSolver(weights, lam_vel, lam_acc).solve_weighted(target)


def _estimate_screen_scale_and_lengths(body, screen, aspect, observed_mask=None):
    """各フレームの画面/ワールド投影スケールと、クリップ全体で不変な左右対称3D骨長を求める。"""
    n = len(body)
    # 画面座標を等方 (+X右, +Y上) へ変換
    sxy = np.stack([screen[:, :, 0] * aspect, -screen[:, :, 1]], axis=-1)
    bxy = body[:, :, :2]
    vis = np.clip(screen[:, :, 3], 0.0, 1.0)
    obs = np.ones(n, dtype=bool) if observed_mask is None else np.asarray(observed_mask, dtype=bool)

    # 各フレームの投影スケール s_t = ||delta_screen_xy|| / ||delta_world_xy||
    num = np.zeros(n, dtype=np.float64)
    den = np.zeros(n, dtype=np.float64)
    for a, b in SCALE_ANCHOR_PAIRS:
        w = np.minimum(vis[:, a], vis[:, b])
        num += w * np.linalg.norm(sxy[:, b] - sxy[:, a], axis=-1)
        den += w * np.linalg.norm(bxy[:, b] - bxy[:, a], axis=-1)
    valid = obs & (num > 1e-4) & (den > 1e-4)
    if not np.any(valid):
        valid = (num > 1e-4) & (den > 1e-4)
    if not np.any(valid):
        return None, None, sxy, vis
    raw_scale = np.where(valid, num / np.maximum(den, 1e-6), np.nan)
    idx = np.arange(n)
    scale = np.interp(idx, idx[valid], raw_scale[valid])
    scale_w = np.where(obs, 1.0, 1e-4)
    scale = _solve_trajectory_1d(scale, scale_w, lam_vel=2.0, lam_acc=12.0)
    scale = np.maximum(scale, 1e-4)

    # クリップ全体で不変な3D骨長（実測の高信頼度フレームの3D長中央値と2D最大投影長の整合）
    lengths = {}
    lower_bounds = {}
    for name, (a, b) in OPTIMIZE_BONES.items():
        w = np.minimum(vis[:, a], vis[:, b])
        d3 = np.linalg.norm(body[:, b] - body[:, a], axis=-1)
        d2_m = np.linalg.norm(sxy[:, b] - sxy[:, a], axis=-1) / scale
        good = obs & (w >= 0.45)
        if not np.any(good):
            good = obs if np.any(obs) else np.ones(n, dtype=bool)
        l3 = float(np.median(d3[good]))
        # 2D投影長は常に真の3D長以下であるべきなので92パーセンタイルを下限に保つ
        l2_hi = float(np.percentile(d2_m[good], 92))
        lb = max(l2_hi * 1.02, 1e-3)
        lower_bounds[name] = lb
        lengths[name] = max(l3, lb)

    # 左右対称化後も、左右それぞれの2D投影長下限を必ず満たす共通骨長にする
    for left_name, right_name in SYMMETRIC_PAIRS:
        avg = 0.5 * (lengths[left_name] + lengths[right_name])
        common = max(avg, lower_bounds[left_name], lower_bounds[right_name])
        lengths[left_name] = common
        lengths[right_name] = common

    return scale, lengths, sxy, vis


def _project_unit_with_z_cap(d, z_cap):
    """方向ベクトル列を単位球へ正規化した後、|z| > z_cap の要素のみ制約内へ再投影する（上限内は不変）。"""
    out = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6)
    cap = np.clip(np.asarray(z_cap, dtype=np.float64), 0.0, 1.0)
    over = np.abs(out[:, 2]) > cap
    if np.any(over):
        out = out.copy()
        z_new = np.where(out[over, 2] >= 0.0, cap[over], -cap[over])
        xy_target = np.sqrt(np.maximum(0.0, 1.0 - z_new * z_new))
        xy_cur = out[over, :2]
        xy_norm = np.linalg.norm(xy_cur, axis=-1, keepdims=True)
        safe_dir = np.where(xy_norm > 1e-8, xy_cur / np.maximum(xy_norm, 1e-8), np.array([[1.0, 0.0]]))
        out[over, :2] = safe_dir * xy_target[:, None]
        out[over, 2] = z_new
    return out


def optimize_bone_directions(
    body,
    screen,
    aspect=1.0,
    *,
    observed_mask=None,
    w_2d=3.2,
    w_3d=1.0,
    lam_vel=0.65,
    lam_acc=3.8,
    iterations=5,
):
    """2D画面方向整合＋片側幾何学的Z上限キャップ＋3D事前分布＋時間滑らかさで全フレームのボーン方向軌跡を最適化する。"""
    n = len(body)
    if n < 2 or screen is None:
        return None
    obs = np.ones(n, dtype=bool) if observed_mask is None else np.asarray(observed_mask, dtype=bool)
    scale, lengths, sxy, vis = _estimate_screen_scale_and_lengths(
        body, screen, aspect, observed_mask=obs
    )
    if scale is None:
        return None

    optimized = {}

    for name, (a, b) in OPTIMIZE_BONES.items():
        bone_len = lengths[name]
        w_vis = np.minimum(vis[:, a], vis[:, b])
        # 遮蔽で可視性が落ちた関節や欠測補間コマほどデータ重みを下げて前後軌道で滑らかに埋める
        conf = np.clip((w_vis - 0.20) / 0.75, 0.04, 1.0) ** 2
        conf = np.where(obs, conf, 0.0)

        # 3Dワールド単位方向（MediaPipe由来）
        v3 = body[:, b] - body[:, a]
        n3 = np.linalg.norm(v3, axis=-1, keepdims=True)
        u3 = v3 / np.maximum(n3, 1e-6)
        u3_xy_norm = np.linalg.norm(u3[:, :2], axis=-1)

        # 高精度な2D画面投影ベクトル（等方メートル換算）
        d2_m = (sxy[:, b] - sxy[:, a]) / scale[:, None]
        d2_norm = np.linalg.norm(d2_m, axis=-1)
        s_dir = np.where(
            (d2_norm > 1e-4)[:, None],
            d2_m / np.maximum(d2_norm[:, None], 1e-6),
            u3[:, :2] / np.maximum(u3_xy_norm[:, None], 1e-6),
        )
        # 画面上で実際に長く伸びている比率（92%基準骨長で割った幾何学的下限）
        r2_lower = np.clip(d2_norm / bone_len, 0.0, 0.995)
        # 片側制約：2D投影長が3DのXY長より大きい場合のみ XY を広げ（過大なZ誇張だけを切り落とす）、
        # 逆に骨長過大評価で Z を無理やり膨らませることは絶対にしない。
        r_xy_tgt = np.maximum(u3_xy_norm, r2_lower)
        # 画面上である程度長さがあるフレームは高精度な2D方向角を採用
        dir_weight = np.clip((d2_norm / bone_len - 0.12) / 0.28, 0.0, 1.0)
        p_xy = (
            dir_weight[:, None] * (r_xy_tgt[:, None] * s_dir)
            + (1.0 - dir_weight[:, None]) * u3[:, :2]
        )

        # Z の片側上限キャップ：画面上で伸びきっているのに MediaPipe が誇張した Z のみ抑える
        z_max_geom = np.sqrt(np.maximum(0.0, 1.0 - r_xy_tgt * r_xy_tgt))
        z_cap = np.where(obs, np.maximum(z_max_geom, np.abs(u3[:, 2]) * 0.65), 1.0)
        z_sign = np.where(u3[:, 2] >= 0.0, 1.0, -1.0)
        z_target = z_sign * np.minimum(np.abs(u3[:, 2]), z_cap)

        d = _project_unit_with_z_cap(
            np.column_stack([p_xy[:, 0], p_xy[:, 1], z_target]), z_cap
        )

        w_xy = conf * (w_2d + w_3d)
        tgt_x = (w_2d * p_xy[:, 0] + w_3d * u3[:, 0]) / (w_2d + w_3d)
        tgt_y = (w_2d * p_xy[:, 1] + w_3d * u3[:, 1]) / (w_2d + w_3d)
        w_z = conf * 1.6

        # 反復中に変わらない帯行列の LDL^T 分解を1回だけ計算して全反復で再利用する
        anchor_xy = np.where(obs, 0.35, 1e-4)
        anchor_z = np.where(obs, 0.45, 1e-4)
        tot_xy = w_xy + anchor_xy
        tot_z = w_z + anchor_z
        solver_xy = _PentadiagonalSolver(tot_xy, lam_vel, lam_acc)
        solver_z = _PentadiagonalSolver(tot_z, lam_vel * 1.4, lam_acc * 1.8)
        inv_xy = 1.0 / np.maximum(tot_xy, 1e-4)
        inv_z = 1.0 / np.maximum(tot_z, 1e-4)

        for _ in range(iterations):
            dx = solver_xy.solve_weighted((w_xy * tgt_x + anchor_xy * d[:, 0]) * inv_xy)
            dy = solver_xy.solve_weighted((w_xy * tgt_y + anchor_xy * d[:, 1]) * inv_xy)
            dz = solver_z.solve_weighted((w_z * z_target + anchor_z * d[:, 2]) * inv_z)
            d = _project_unit_with_z_cap(np.column_stack([dx, dy, dz]), z_cap)

        optimized[name] = d * bone_len

    # 体幹・頭部方向も 2D/3D 整合＆両耳中点ベースで滑らかに最適化
    hip_mid = 0.5 * (body[:, 23] + body[:, 24])
    sh_mid = 0.5 * (body[:, 11] + body[:, 12])
    torso_3d = sh_mid - hip_mid
    obs_idx = obs if np.any(obs) else np.ones(n, dtype=bool)
    torso_len = max(float(np.median(np.linalg.norm(torso_3d[obs_idx], axis=-1))), 1e-3)
    torso_u3 = torso_3d / np.maximum(np.linalg.norm(torso_3d, axis=-1, keepdims=True), 1e-6)

    hip_s = 0.5 * (sxy[:, 23] + sxy[:, 24])
    sh_s = 0.5 * (sxy[:, 11] + sxy[:, 12])
    torso_2d_raw = sh_s - hip_s
    t2_n = np.linalg.norm(torso_2d_raw, axis=-1, keepdims=True)
    torso_2d_dir = torso_2d_raw / np.maximum(t2_n, 1e-6)
    t_xy_norm = np.linalg.norm(torso_u3[:, :2], axis=-1, keepdims=True)
    torso_2d = torso_2d_dir * t_xy_norm
    t_vis = np.minimum(np.minimum(vis[:, 11], vis[:, 12]), np.minimum(vis[:, 23], vis[:, 24]))
    t_conf = np.where(obs, np.clip((t_vis - 0.2) / 0.75, 0.05, 1.0) ** 2, 0.0)
    solver_t_xy = _PentadiagonalSolver(t_conf * 2.5, 0.9, 4.5)
    tx = solver_t_xy.solve_weighted(0.70 * torso_2d[:, 0] + 0.30 * torso_u3[:, 0])
    ty = solver_t_xy.solve_weighted(0.70 * torso_2d[:, 1] + 0.30 * torso_u3[:, 1])
    # MediaPipeの体幹は単眼バイアスで前後(Z)へ過度に倒れやすいため、穏やかな直立正則化(0.72)を掛ける
    tz = _solve_trajectory_1d(torso_u3[:, 2] * 0.72, t_conf * 1.5, 1.4, 6.0)
    torso_opt = np.column_stack([tx, ty, tz])
    torso_opt /= np.maximum(np.linalg.norm(torso_opt, axis=-1, keepdims=True), 1e-6)
    optimized["spine"] = torso_opt * torso_len
    optimized["chest"] = torso_opt * torso_len

    # 頭部：両耳の中点(7, 8)は頭蓋中心と一致するため、前方に突き出た鼻(0)の45°前傾バイアスを解消する。
    # 耳のvisibilityが0.25未満のフレームでは 3D・2D・confidence のすべてを統一して鼻(0)へフォールバックする。
    ear_vis = np.minimum(vis[:, 7], vis[:, 8])
    use_ears = ear_vis >= 0.25
    ear_mid = 0.5 * (body[:, 7] + body[:, 8])
    head_raw = np.where(use_ears[:, None], ear_mid - sh_mid, body[:, 0] - sh_mid)
    head_len = max(float(np.median(np.linalg.norm(head_raw[obs_idx], axis=-1))), 1e-3)
    head_u3 = head_raw / np.maximum(np.linalg.norm(head_raw, axis=-1, keepdims=True), 1e-6)
    ear_s = 0.5 * (sxy[:, 7] + sxy[:, 8])
    head_2d_pt = np.where(use_ears[:, None], ear_s, sxy[:, 0])
    head_2d_raw = head_2d_pt - sh_s
    h2_n = np.linalg.norm(head_2d_raw, axis=-1, keepdims=True)
    head_2d = (head_2d_raw / np.maximum(h2_n, 1e-6)) * np.linalg.norm(head_u3[:, :2], axis=-1, keepdims=True)
    head_vis = np.where(use_ears, ear_vis, vis[:, 0])
    h_conf = np.where(obs, np.clip((head_vis - 0.2) / 0.75, 0.05, 1.0) ** 2, 0.0)
    solver_h_xy = _PentadiagonalSolver(h_conf * 2.0, 0.9, 4.5)
    hx = solver_h_xy.solve_weighted(0.60 * head_2d[:, 0] + 0.40 * head_u3[:, 0])
    hy = solver_h_xy.solve_weighted(0.60 * head_2d[:, 1] + 0.40 * head_u3[:, 1])
    hz = _solve_trajectory_1d(head_u3[:, 2] * 0.78, h_conf * 1.2, 1.4, 6.0)
    head_opt = np.column_stack([hx, hy, hz])
    head_opt /= np.maximum(np.linalg.norm(head_opt, axis=-1, keepdims=True), 1e-6)
    optimized["neck"] = head_opt * head_len
    optimized["head"] = head_opt * head_len

    # 体幹基底（rootRotation）：肩ベクトル X（2D水平角度整合）と最適化済み体幹 Y から正規直交基底を再構成
    sh_vec = body[:, 11] - body[:, 12]
    sh_u3 = sh_vec / np.maximum(np.linalg.norm(sh_vec, axis=-1, keepdims=True), 1e-6)
    sh_2d_raw = sxy[:, 11] - sxy[:, 12]
    s2_n = np.linalg.norm(sh_2d_raw, axis=-1, keepdims=True)
    sh_2d = (sh_2d_raw / np.maximum(s2_n, 1e-6)) * np.linalg.norm(sh_u3[:, :2], axis=-1, keepdims=True)
    sh_conf = np.where(obs, np.clip((np.minimum(vis[:, 11], vis[:, 12]) - 0.2) / 0.75, 0.05, 1.0) ** 2, 0.0)
    solver_sh_xy = _PentadiagonalSolver(sh_conf * 2.5, 0.9, 4.5)
    sx = solver_sh_xy.solve_weighted(0.65 * sh_2d[:, 0] + 0.35 * sh_u3[:, 0])
    sy = solver_sh_xy.solve_weighted(0.65 * sh_2d[:, 1] + 0.35 * sh_u3[:, 1])
    sz = _solve_trajectory_1d(sh_u3[:, 2], sh_conf * 1.5, 1.4, 6.0)
    sh_opt = np.column_stack([sx, sy, sz])
    sh_opt /= np.maximum(np.linalg.norm(sh_opt, axis=-1, keepdims=True), 1e-6)

    root_quats = []
    for f in range(n):
        x = sh_opt[f].copy()
        y = torso_opt[f].copy()
        y = y - x * float(np.dot(x, y))
        ny = float(np.linalg.norm(y))
        if ny > 1e-6:
            y /= ny
        else:
            y = np.array([0.0, 1.0, 0.0])
        z = np.cross(x, y)
        nz = float(np.linalg.norm(z))
        if nz > 1e-6:
            z /= nz
            y = np.cross(z, x)
            rot = np.column_stack((x, y, z))
        else:
            rot = np.eye(3)
        root_quats.append(quaternion(rot).tolist())

    return {
        "bones": optimized,
        "rootRotations": root_quats,
        "boneLengths": {k: round(float(v), 4) for k, v in lengths.items()},
    }
