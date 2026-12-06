"""ペアワイズ選好のBradley-Terry校正とリファレンスMVショット統計距離による審美クリティック。"""

import hashlib
import json
import math
import os
import select
import subprocess
import tempfile
import time
from functools import cache
from itertools import pairwise
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator

from frame_cache import fingerprint
from scene_io import read_json, require

PARAMETERS = (
    "yawDegrees",
    "distance",
    "elevation",
    "lightGain",
    "lightYawDegrees",
    "motionOffsetFrames",
)
LOW = np.array([-35.0, 0.75, -0.16, 0.65, -30.0, -6.0], dtype=np.float64)
HIGH = np.array([35.0, 1.35, 0.16, 1.35, 30.0, 6.0], dtype=np.float64)
BASE = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)

FEATURE_NAMES = (
    "yawNorm",
    "distanceNorm",
    "elevationNorm",
    "lightGainNorm",
    "lightYawNorm",
    "motionOffsetNorm",
    "absYawNorm",
    "absElevationNorm",
    "absLightYawNorm",
)

CUT_BINS = ("fast_lt1s", "brisk_1_2p5s", "medium_2p5_5s", "long_ge5s")
SHOT_SIZES = ("closeup", "bust", "medium", "full")
CHOICE_OUTCOME = {"A": 1.0, "B": 0.0, "tie": 0.5}
MAX_VIDEO_SECONDS = 3600.0


@cache
def _validators_by_kind():
    schema_path = Path(__file__).with_name("aesthetic_critic.schema.json")
    root = json.loads(schema_path.read_text(encoding="utf-8"))
    by_kind = {}
    for branch in root["oneOf"]:
        kind = branch["properties"]["kind"]["const"]
        by_kind[kind] = Draft202012Validator(branch)
    return by_kind


def _to_finite_float(value, path):
    """bool を除外しつつ巨大整数による OverflowError も含めて有限 float に変換する。"""
    require(
        isinstance(value, (int, float, np.number)) and not isinstance(value, bool),
        path,
        "数値が必要です",
    )
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(f"{path}: 数値が浮動小数点の範囲を超えています") from exc
    require(math.isfinite(num), path, "非有限値(NaN/Inf)は使用できません")
    return num


def _require_finite_tree(value, path="$"):
    """JSON木に含まれる全数値が有限(NaN/Inf/オーバーフローなし)であることを再帰的に検証する。"""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        _to_finite_float(value, path)
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _require_finite_tree(item, f"{path}[{idx}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _require_finite_tree(item, f"{path}.{key}")


def _require_distribution(dist, keys, path):
    total = sum(float(dist[k]) for k in keys)
    require(
        math.isfinite(total) and total > 1e-9,
        path,
        f"確率分布の合計は正である必要があります ({total:.4f})",
    )


def validate_critic(doc):
    """審美クリティックモデル JSON をスキーマ・有限性・次元整合性で検証する。"""
    if not isinstance(doc, dict) or doc.get("kind") != "aesthetic_critic":
        raise ValueError("審美クリティック JSON (kind='aesthetic_critic') が必要です")
    _require_finite_tree(doc)
    errors = sorted(
        _validators_by_kind()["aesthetic_critic"].iter_errors(doc),
        key=lambda e: [str(p) for p in e.path],
    )
    if errors:
        e = errors[0]
        path = ".".join(map(str, e.path)) or "$"
        raise ValueError(f"審美クリティック スキーマ違反 ({path}): {e.message}")
    require(
        len(doc["featureNames"]) == len(doc["weights"]),
        "$.weights",
        "featureNames と weights の長さが一致しません",
    )
    return doc


def validate_style_profile(doc):
    """リファレンス MV スタイルプロファイル JSON をスキーマ・有限性・分布合計で検証する。"""
    if not isinstance(doc, dict) or doc.get("kind") != "mv_style_profile":
        raise ValueError("スタイルプロファイル JSON (kind='mv_style_profile') が必要です")
    _require_finite_tree(doc)
    errors = sorted(
        _validators_by_kind()["mv_style_profile"].iter_errors(doc),
        key=lambda e: [str(p) for p in e.path],
    )
    if errors:
        e = errors[0]
        path = ".".join(map(str, e.path)) or "$"
        raise ValueError(f"スタイルプロファイル スキーマ違反 ({path}): {e.message}")
    _require_distribution(doc["cutDurationHistogram"], CUT_BINS, "$.cutDurationHistogram")
    if doc.get("shotSizeDistribution") is not None:
        _require_distribution(
            doc["shotSizeDistribution"], SHOT_SIZES, "$.shotSizeDistribution"
        )
    return doc


def _file_sha256(path: Path) -> str:
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def _read_json_with_sha(path: Path):
    """JSON ファイルをバイト列で1回だけ読み込み、同一バイト列の解析結果と SHA-256 を返す。"""
    p = Path(path)
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise ValueError(f"ファイルを読み込めません: {p} ({exc})") from exc
    digest = hashlib.sha256(raw).hexdigest()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"JSON の解析に失敗しました: {p} ({exc})") from exc
    return doc, digest


def _feature_importance(feature_names, weights):
    return sorted(
        [
            {"feature": name, "weight": round(float(w), 6), "absWeight": round(abs(float(w)), 6)}
            for name, w in zip(feature_names, weights, strict=True)
        ],
        key=lambda row: (-row["absWeight"], row["feature"]),
    )


def parameter_features(params):
    """演出パラメータ辞書または6要素配列から9次元の正規化特徴ベクトルを返す。"""
    if isinstance(params, dict):
        vals = []
        for k in PARAMETERS:
            require(k in params, f"$.parameters.{k}", f"必須パラメータ {k} がありません")
            vals.append(_to_finite_float(params[k], f"$.parameters.{k}"))
        raw = np.array(vals, dtype=np.float64)
    else:
        require(
            isinstance(params, (list, tuple, np.ndarray)),
            "$.parameters",
            "演出パラメータは辞書または6要素配列で指定してください",
        )
        require(
            len(params) == len(PARAMETERS),
            "$.parameters",
            "演出パラメータは6要素が必要です",
        )
        vals = [_to_finite_float(v, f"$.parameters[{idx}]") for idx, v in enumerate(params)]
        raw = np.array(vals, dtype=np.float64)
    half_span = np.maximum(0.5 * (HIGH - LOW), 1e-6)
    mid = 0.5 * (HIGH + LOW)
    norm = np.clip((raw - mid) / half_span, -1.5, 1.5)
    # 中心からのズレ大きさ(正面寄り vs アングル付き、水平 vs 煽り/俯瞰)を非線形特徴として加える
    abs_feats = np.array([abs(norm[0]), abs(norm[2]), abs(norm[4])], dtype=np.float64)
    return np.concatenate([norm, abs_feats])


def _sigmoid(z):
    """オーバーフローせずに厳密なロジスティック関数 1 / (1 + exp(-z)) を計算する。"""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def fit_bradley_terry(pairs, *, l2=0.5, max_iter=60, tol=1e-8):
    """ペア選好 (phi_a, phi_b, outcome_a_wins, sample_weight) から L2 正則化 Bradley-Terry 重みを厳密凸最適化する。

    返却する pairwiseAccuracy / logLoss は学習ペア集合に対する当てはめ指標。
    """
    require(bool(pairs), "$.pairs", "学習には1組以上のペア比較データが必要です")
    l2 = float(l2)
    require(math.isfinite(l2) and l2 > 0.0, "$.l2", "L2正則化係数 l2 は正の有限値が必要です")
    require(
        type(max_iter) is int and max_iter >= 1,
        "$.maxIter",
        "max_iter は1以上の整数が必要です",
    )
    tol = float(tol)
    require(math.isfinite(tol) and tol > 0.0, "$.tol", "tol は正の有限値が必要です")

    diff_rows = [
        np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
        for a, b, _, _ in pairs
    ]
    diffs = np.asarray(diff_rows, dtype=np.float64)
    y = np.asarray([float(out) for _, _, out, _ in pairs], dtype=np.float64)
    sw = np.asarray([float(wt) for _, _, _, wt in pairs], dtype=np.float64)
    valid_pairs = (
        diffs.ndim == 2
        and bool(np.isfinite(diffs).all())
        and bool(np.isfinite(y).all())
        and bool(np.all((y >= 0.0) & (y <= 1.0)))
    )
    require(valid_pairs, "$.pairs", "ペア特徴またはラベルが不正です")
    require(
        bool(np.isfinite(sw).all() and np.all(sw > 0.0)),
        "$.pairs",
        "サンプル重みは正の有限値が必要です",
    )

    n_samples, dim = diffs.shape
    w = np.zeros(dim, dtype=np.float64)
    with np.errstate(over="ignore"):
        total_w = float(np.sum(sw, dtype=np.float64))
    require(
        math.isfinite(total_w) and total_w > 0.0,
        "$.pairs",
        "サンプル重みの合計が有限の正数ではありません",
    )

    def _loss(vec):
        z = diffs @ vec
        nll = np.sum(sw * (np.logaddexp(0.0, z) - y * z))
        return float(nll + 0.5 * l2 * float(vec @ vec))

    converged = False
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        z = diffs @ w
        p = _sigmoid(z)
        grad = diffs.T @ (sw * (p - y)) + l2 * w
        require(
            bool(np.isfinite(grad).all()),
            "$.pairs",
            "最適化中に勾配がオーバーフローしました",
        )
        if float(np.linalg.norm(grad)) < tol:
            converged = True
            break
        cur_loss = _loss(w)
        # 厳密ヘッセ行列 H = X^T diag(sw * p * (1 - p)) X + l2 * I（l2 > 0 により厳密正定値）
        h_diag = sw * p * (1.0 - p)
        hess = (diffs.T * h_diag) @ diffs + l2 * np.eye(dim, dtype=np.float64)
        require(
            bool(np.isfinite(hess).all()),
            "$.pairs",
            "最適化中にヘッセ行列がオーバーフローしました",
        )
        step = np.linalg.solve(hess, grad)
        directional = float(grad @ step)
        # Armijo バックトラッキング直線探索で厳密な単調減少を保証
        alpha = 1.0
        accepted = False
        while alpha > 1e-6:
            cand = w - alpha * step
            if _loss(cand) <= cur_loss - 1e-4 * alpha * directional:
                w = cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            cand = w - alpha * step
            if _loss(cand) < cur_loss:
                w = cand
            else:
                converged = float(np.linalg.norm(grad)) < 1e-5
                break
        if float(np.linalg.norm(alpha * step)) < tol:
            converged = True
            break

    z_final = diffs @ w
    p_final = _sigmoid(z_final)
    if not converged:
        final_grad = diffs.T @ (sw * (p_final - y)) + l2 * w
        if bool(np.isfinite(final_grad).all()) and float(np.linalg.norm(final_grad)) < tol:
            converged = True
    log_loss = float(np.sum(sw * (np.logaddexp(0.0, z_final) - y * z_final)) / total_w)

    # 非タイ学習ペアに対する正答率（p==0.5 の中立予測は順序非依存の 0.5 点、全件タイ時は 0.5）
    non_tie = np.abs(y - 0.5) > 1e-6
    if np.any(non_tie):
        p_nt = p_final[non_tie]
        true_win = y[non_tie] > 0.5
        neutral = np.abs(p_nt - 0.5) <= 1e-12
        correct = np.where(neutral, 0.5, ((p_nt > 0.5) == true_win).astype(np.float64))
        acc = float(np.sum(sw[non_tie] * correct) / np.sum(sw[non_tie]))
    else:
        acc = 0.5

    return {
        "weights": w,
        "pairwiseCount": n_samples,
        "pairwiseAccuracy": round(acc, 4),
        "logLoss": round(log_loss, 5),
        "randomBaselineLogLoss": round(math.log(2.0), 5),
        "iterations": iters,
        "converged": converged,
    }


def collect_pairs_from_preferences(pref_path, *, human_weight=1.0):
    """preferences.json の人間選択ログからペアワイズ選好を展開する（1選択イベントの総重みを均一化）。"""
    from take_tournament import validate_preferences

    human_weight = float(human_weight)
    require(
        math.isfinite(human_weight) and human_weight > 0.0,
        "$.humanWeight",
        "humanWeight は正の有限値が必要です",
    )
    pref_path = Path(pref_path)
    raw_doc, pref_sha = _read_json_with_sha(pref_path)
    doc = validate_preferences(raw_doc)
    pairs = []
    for ev in doc["selections"]:
        sel_phi = parameter_features(ev["selectedParameters"])
        compared = ev.get("comparedCandidates") or []
        sel_id = ev.get("candidate")
        others = [
            other
            for other in compared
            if isinstance(other, dict)
            and other.get("id") != sel_id
            and "parameters" in other
        ]
        if others:
            per_pair_w = human_weight / len(others)
            for other in others:
                other_phi = parameter_features(other["parameters"])
                pairs.append((sel_phi, other_phi, 1.0, per_pair_w))
        else:
            mean_phi = parameter_features(ev["comparisonMean"])
            pairs.append((sel_phi, mean_phi, 1.0, human_weight))
    return pairs, pref_sha


def collect_pairs_from_advice(advice_path, manifest_path, *, advice_weight=0.35):
    """take_advice.py の advice.json（A/B/tie ペア投票）と対応 manifest.json からペア選好を展開する。"""
    advice_weight = float(advice_weight)
    require(
        math.isfinite(advice_weight) and advice_weight > 0.0,
        "$.adviceWeight",
        "adviceWeight は正の有限値が必要です",
    )
    advice_path = Path(advice_path)
    manifest_path = Path(manifest_path)
    adv, advice_sha = _read_json_with_sha(advice_path)
    man, manifest_sha = _read_json_with_sha(manifest_path)
    require(
        isinstance(adv, dict)
        and isinstance(adv.get("packet"), dict)
        and isinstance(adv.get("ballot"), dict),
        "$.advice",
        "advice.json の形式が不正です",
    )
    require(isinstance(man, dict), "$.manifest", "manifest.json の形式が不正です")
    require(
        adv.get("manifestSha256") == manifest_sha
        and adv["packet"].get("manifestSha256") == manifest_sha,
        "$.advice",
        "advice.json の manifestSha256 が指定 manifest.json と一致しません",
    )
    require(
        adv["ballot"].get("packetSha256") == fingerprint(adv["packet"]),
        "$.advice",
        "advice.json の packetSha256 が投票記録と一致しません",
    )
    by_id = {}
    for c in man.get("candidates", []):
        if isinstance(c, dict) and "id" in c:
            require(isinstance(c["id"], str), "$.manifest.candidates", "候補IDは文字列が必要です")
            require("parameters" in c, "$.manifest.candidates", "候補に parameters がありません")
            by_id[c["id"]] = c["parameters"]
    votes_raw = adv["ballot"].get("votes")
    require(isinstance(votes_raw, list), "$.advice.ballot.votes", "votes は配列が必要です")
    votes_by_img = {}
    for v in votes_raw:
        require(
            isinstance(v, dict) and isinstance(v.get("image"), str),
            "$.advice.ballot.votes",
            "投票形式が不正です",
        )
        votes_by_img[v["image"]] = v
    packet_pairs = adv["packet"].get("pairs")
    require(isinstance(packet_pairs, list) and bool(packet_pairs), "$.advice.packet.pairs", "ペア一覧が空です")
    pairs = []
    for pair in packet_pairs:
        require(isinstance(pair, dict), "$.advice.packet.pairs", "ペア要素はオブジェクトが必要です")
        a_id, b_id, img = pair.get("A"), pair.get("B"), pair.get("image")
        require(
            isinstance(a_id, str) and isinstance(b_id, str) and isinstance(img, str),
            "$.advice.packet.pairs",
            "ペアの A / B / image は文字列が必要です",
        )
        require(a_id in by_id and b_id in by_id, "$.advice.packet.pairs", "ペア候補IDが manifest に存在しません")
        vote = votes_by_img.get(img)
        require(vote is not None, "$.advice.ballot.votes", f"ペア画像 {img} の投票が欠落しています")
        choice = vote.get("choice")
        require(choice in CHOICE_OUTCOME, "$.advice.ballot.votes", f"不正な選択値です: {choice}")
        outcome = CHOICE_OUTCOME[choice]
        pairs.append((parameter_features(by_id[a_id]), parameter_features(by_id[b_id]), outcome, advice_weight))
    return pairs, advice_sha


def build_critic_model(
    *,
    preferences_path=None,
    advice_pairs_specs=(),
    l2=0.5,
    human_weight=1.0,
    advice_weight=0.35,
):
    """人間選択ログと任意のVLMペア比較ログから校正済み Bradley-Terry 審美クリティックモデルを構築する。"""
    all_pairs = []
    pref_sha = None
    human_count = 0
    if preferences_path is not None:
        h_pairs, pref_sha = collect_pairs_from_preferences(
            preferences_path, human_weight=human_weight
        )
        all_pairs.extend(h_pairs)
        human_count = len(h_pairs)

    advice_shas = []
    seen_advice_shas = set()
    advice_count = 0
    for adv_path, man_path in advice_pairs_specs:
        a_pairs, a_sha = collect_pairs_from_advice(
            adv_path, man_path, advice_weight=advice_weight
        )
        require(
            a_sha not in seen_advice_shas,
            "$.advice",
            "同一の advice.json が重複指定されています",
        )
        seen_advice_shas.add(a_sha)
        all_pairs.extend(a_pairs)
        advice_shas.append(a_sha)
        advice_count += len(a_pairs)

    require(
        bool(all_pairs),
        "$.pairs",
        "学習用のペア選好データが0件です。preferences または advice を指定してください",
    )
    fit = fit_bradley_terry(all_pairs, l2=l2)
    weights = [round(float(v), 6) for v in fit["weights"]]
    importance = _feature_importance(FEATURE_NAMES, weights)

    doc = {
        "version": 1,
        "kind": "aesthetic_critic",
        "method": "bradley_terry_l2",
        "l2": float(l2),
        "featureNames": list(FEATURE_NAMES),
        "weights": weights,
        "training": {
            "pairwiseCount": fit["pairwiseCount"],
            "humanPairs": human_count,
            "advicePairs": advice_count,
            "pairwiseAccuracy": fit["pairwiseAccuracy"],
            "logLoss": fit["logLoss"],
            "randomBaselineLogLoss": fit["randomBaselineLogLoss"],
            "iterations": fit["iterations"],
            "converged": fit["converged"],
            "featureImportance": importance,
        },
        "sources": {
            "preferencesSha256": pref_sha,
            "adviceSha256": advice_shas,
        },
    }
    return validate_critic(doc)


def prepare_critic_weights(critic_doc):
    """クリティックモデルを1回検証し、推論用の重みベクトル(float64)を返す。"""
    doc = validate_critic(critic_doc)
    require(
        tuple(doc["featureNames"]) == FEATURE_NAMES,
        "$.featureNames",
        "クリティックモデルの特徴定義が現在の版と一致しません",
    )
    return np.asarray(doc["weights"], dtype=np.float64)


def predict_critic_bonus_from_weights(weights, params, *, scale=0.6):
    """検証済み重みベクトルから候補パラメータへの有界な選好ボーナス [-scale, +scale] を返す。"""
    scale = float(scale)
    require(
        math.isfinite(scale) and scale >= 0.0,
        "$.scale",
        "クリティック重み scale は0以上の有限値が必要です",
    )
    phi = parameter_features(params)
    utility = float(weights @ phi)
    return scale * math.tanh(0.5 * utility)


def predict_critic_bonus(critic_doc, params, *, scale=0.6):
    """校正済み審美クリティックから候補パラメータへの有界な選好ボーナス [-scale, +scale] を返す。"""
    weights = prepare_critic_weights(critic_doc)
    return predict_critic_bonus_from_weights(weights, params, scale=scale)


def _cut_histogram(durations):
    arr = np.asarray(durations, dtype=np.float64)
    n = max(len(arr), 1)
    return {
        "fast_lt1s": round(float(np.sum(arr < 1.0)) / n, 4),
        "brisk_1_2p5s": round(float(np.sum((arr >= 1.0) & (arr < 2.5))) / n, 4),
        "medium_2p5_5s": round(float(np.sum((arr >= 2.5) & (arr < 5.0))) / n, 4),
        "long_ge5s": round(float(np.sum(arr >= 5.0)) / n, 4),
    }


def _cut_summary(durations):
    arr = np.asarray(durations, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _classify_view_height(view_h):
    require(math.isfinite(view_h) and view_h >= 0.0, "$.cameras", "カメラ視野高の計算値が不正です")
    if view_h < 0.55:
        return "closeup"
    if view_h < 1.10:
        return "bust"
    if view_h < 1.75:
        return "medium"
    return "full"


def _sample_shot_camera(project, start_frame, end_frame):
    """公式Scene/Sequence評価器を用いてショット区間内のカメラ(eye, target, fov)を均等サンプルする。"""
    from sequence import Sequence

    count = end_frame - start_frame
    n_samples = min(count, 16)
    if n_samples <= 1:
        frame_indices = [start_frame]
    else:
        frame_indices = sorted(
            {
                round(start_frame + i * (count - 1) / (n_samples - 1))
                for i in range(n_samples)
            }
        )
    eyes = []
    view_heights = []
    for f in frame_indices:
        if isinstance(project, Sequence):
            _, scene_obj, local_f = project.locate(f)
        else:
            scene_obj, local_f = project, f
        _, _, cam, *_ = scene_obj.frame_inputs(local_f)
        eye = np.asarray(cam["eye"], dtype=np.float64)
        target = np.asarray(cam["target"], dtype=np.float64)
        if "targetNode" in cam:
            target = target + scene_obj._anchor_at(
                cam["targetNode"], cam.get("targetBone"), local_f
            )
        fov_deg = float(cam.get("fov", 45.0))
        require(
            bool(np.isfinite(eye).all())
            and bool(np.isfinite(target).all())
            and math.isfinite(fov_deg),
            "$.cameras",
            "カメラパラメータに非有限値が含まれています",
        )
        dist = float(np.linalg.norm(eye - target))
        view_h = 2.0 * dist * math.tan(math.radians(max(1.0, min(170.0, fov_deg)) * 0.5))
        eyes.append(eye)
        view_heights.append(view_h)
    return eyes, view_heights


def extract_style_profile_from_scene(scene_path):
    """公式ローダ経由でシーン/シーケンス JSON からカット長・ショットサイズ・カメラ動き量を抽出する。"""
    from scene import open_project

    scene_path = Path(scene_path).resolve()
    require(scene_path.is_file(), "$.input", f"シーンファイルが見つかりません: {scene_path}")
    project = open_project(scene_path)
    fps = float(project.fps)
    frames = int(project.frames)
    require(
        math.isfinite(fps) and fps > 0 and frames > 0,
        "$.frames",
        "正の fps と frames が必要です",
    )
    shots = list(project.shots)
    require(bool(shots), "$.shots", "スタイル抽出には1つ以上のショットが必要です")

    ordered = sorted(
        (sh for sh in shots if 0 <= int(sh["start"]) < frames),
        key=lambda s: int(s["start"]),
    )
    require(bool(ordered), "$.shots", "有効なフレーム範囲内のショットがありません")

    durations = []
    size_counts = dict.fromkeys(SHOT_SIZES, 0)
    cam_speeds = []
    for i, sh in enumerate(ordered):
        s_f = int(sh["start"])
        e_f = int(ordered[i + 1]["start"]) if i + 1 < len(ordered) else frames
        e_f = min(frames, e_f)
        dur_f = e_f - s_f
        if dur_f <= 0:
            continue
        dur_s = dur_f / fps
        durations.append(dur_s)
        eyes, view_heights = _sample_shot_camera(project, s_f, e_f)
        size_counts[_classify_view_height(float(np.mean(view_heights)))] += 1
        if len(eyes) >= 2:
            travel = float(np.sum(np.linalg.norm(np.diff(np.asarray(eyes), axis=0), axis=1)))
            cam_speeds.append(travel / max(dur_s, 1.0 / fps))
        else:
            cam_speeds.append(0.0)

    require(bool(durations), "$.shots", "正の長さを持つショットがありません")
    total_sec = frames / fps
    n_shots = len(durations)
    size_total = sum(size_counts.values())
    size_dist = (
        {k: round(v / size_total, 4) for k, v in size_counts.items()}
        if size_total > 0
        else None
    )
    motion_energy = (
        {
            "mean": round(float(np.mean(cam_speeds)), 4),
            "std": round(float(np.std(cam_speeds)), 4),
            "unit": "meters_per_sec",
        }
        if cam_speeds
        else None
    )

    profile = {
        "version": 1,
        "kind": "mv_style_profile",
        "sourceType": "scene",
        "sourceName": scene_path.name,
        "sourceSha256": project.scene_hash,
        "durationSeconds": float(total_sec),
        "shotCount": n_shots,
        "cutsPerMinute": round((max(0, n_shots - 1) / total_sec) * 60.0, 3),
        "cutDurationSeconds": _cut_summary(durations),
        "cutDurationHistogram": _cut_histogram(durations),
        "shotSizeDistribution": size_dist,
        "motionEnergy": motion_energy,
        "lumaStats": None,
    }
    return validate_style_profile(profile)


def _read_exact(stream, size, deadline):
    """部分読み取り待機にもデコード期限を適用しながら最大 size バイトを読み取る。"""
    fd = stream.fileno()
    buf = bytearray()
    while len(buf) < size:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError("動画のデコードがタイムアウトしました")
        ready, _, _ = select.select([fd], [], [], rem)
        if not ready:
            raise TimeoutError("動画のデコードがタイムアウトしました")
        chunk = os.read(fd, size - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _write_new_json_atomic(out: Path, doc):
    """新規出力専用の原子的JSON書き出し。公開時に既存ファイルがあれば上書きせず失敗する。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=out.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(payload)
            fp.flush()
            os.fsync(fp.fileno())
        try:
            os.link(tmp_path, out)
        except FileExistsError as exc:
            raise ValueError(
                f"既存ファイル保護のため新しい出力先を指定してください: {out}"
            ) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


def extract_style_profile_from_video(video_path, *, sample_fps=6.0, cut_threshold=0.22):
    """リファレンス MP4 動画から FFmpeg ストリーミング読込(O(1)メモリ)でスタイル統計を抽出する。"""
    sample_fps = float(sample_fps)
    cut_threshold = float(cut_threshold)
    require(
        math.isfinite(sample_fps) and 0.5 <= sample_fps <= 60.0,
        "$.sampleFps",
        "sample_fps は 0.5〜60 の範囲で指定してください",
    )
    require(
        math.isfinite(cut_threshold) and 0.0 < cut_threshold <= 1.0,
        "$.cutThreshold",
        "cut_threshold は (0, 1] の範囲で指定してください",
    )
    video_path = Path(video_path).resolve()
    require(video_path.is_file(), "$.input", f"動画ファイルが見つかりません: {video_path}")
    sha_before = _file_sha256(video_path)

    w, h = 96, 54
    frame_bytes = w * h * 3
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-t",
        str(MAX_VIDEO_SECONDS),
        "-i",
        str(video_path),
        "-an",
        "-vf",
        f"fps={sample_fps},scale={w}:{h}",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    n_frames = 0
    luma_sum = 0.0
    luma_sq_sum = 0.0
    diffs = []
    prev_rgb = None
    deadline = time.monotonic() + 300.0
    with tempfile.TemporaryFile() as stderr_file:
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr_file)
        except OSError as exc:
            raise ValueError(f"ffmpeg の起動に失敗しました: {exc}") from exc

        try:
            while True:
                raw = _read_exact(proc.stdout, frame_bytes, deadline)
                if len(raw) < frame_bytes:
                    break
                cur = (
                    np.frombuffer(raw, dtype=np.uint8)
                    .reshape(h, w, 3)
                    .astype(np.float32)
                    / 255.0
                )
                luma = 0.2126 * cur[..., 0] + 0.7152 * cur[..., 1] + 0.0722 * cur[..., 2]
                luma_sum += float(np.sum(luma, dtype=np.float64))
                luma_sq_sum += float(np.sum(luma * luma, dtype=np.float64))
                if prev_rgb is not None:
                    diffs.append(float(np.mean(np.abs(cur - prev_rgb))))
                prev_rgb = cur
                n_frames += 1
            proc.stdout.close()
            rem = max(1.0, deadline - time.monotonic())
            rc = proc.wait(timeout=rem)
        except (TimeoutError, subprocess.TimeoutExpired) as exc:
            if proc.stdout is not None and not proc.stdout.closed:
                proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            raise ValueError("動画のデコードがタイムアウトしました") from exc
        except BaseException:
            if proc.stdout is not None and not proc.stdout.closed:
                proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            raise
        stderr_file.seek(0)
        stderr_data = stderr_file.read(4096)

    if rc != 0:
        msg = stderr_data.decode(errors="replace")[:400]
        raise ValueError("動画のデコードに失敗しました: " + msg)
    require(
        _file_sha256(video_path) == sha_before,
        "$.input",
        "動画の解析中にファイル内容が変更されました",
    )
    require(n_frames >= 2, "$.input", "動画フレーム数が不足しています")

    # 閾値超えの連続区間ごとに最大ピークを1点だけ抽出し、その後 min_gap を適用する
    min_gap = max(1, round(0.35 * sample_fps))
    peak_indices = []
    idx = 0
    n_diffs = len(diffs)
    while idx < n_diffs:
        if diffs[idx] >= cut_threshold:
            best_i = idx
            best_val = diffs[idx]
            idx += 1
            while idx < n_diffs and diffs[idx] >= cut_threshold:
                if diffs[idx] > best_val:
                    best_val = diffs[idx]
                    best_i = idx
                idx += 1
            peak_indices.append(best_i + 1)
        else:
            idx += 1
    cuts = [0]
    for peak in peak_indices:
        if (peak - cuts[-1]) >= min_gap:
            cuts.append(peak)
    cuts.append(n_frames)
    durations = [max(1, b - a) / sample_fps for a, b in pairwise(cuts)]
    total_sec = n_frames / sample_fps

    # カット点以外のフレーム差分からショット内動き量を算出（ショット内差分が無ければ null）
    cut_set = set(cuts[1:-1])
    in_shot_diffs = [diffs[i - 1] for i in range(1, n_frames) if i not in cut_set]
    motion_energy = (
        {
            "mean": round(float(np.mean(in_shot_diffs)), 4),
            "std": round(float(np.std(in_shot_diffs)), 4),
            "unit": "rgb_delta_per_frame",
        }
        if in_shot_diffs
        else None
    )

    total_pixels = float(n_frames * w * h)
    luma_mean = luma_sum / total_pixels
    luma_var = max(0.0, luma_sq_sum / total_pixels - luma_mean * luma_mean)
    luma_std = math.sqrt(luma_var)

    profile = {
        "version": 1,
        "kind": "mv_style_profile",
        "sourceType": "video",
        "sourceName": video_path.name,
        "sourceSha256": sha_before,
        "durationSeconds": float(total_sec),
        "shotCount": len(durations),
        "cutsPerMinute": round((max(0, len(durations) - 1) / total_sec) * 60.0, 3),
        "cutDurationSeconds": _cut_summary(durations),
        "cutDurationHistogram": _cut_histogram(durations),
        "shotSizeDistribution": None,
        "motionEnergy": motion_energy,
        "lumaStats": {
            "mean": round(luma_mean, 4),
            "contrast": round(luma_std, 4),
        },
    }
    return validate_style_profile(profile)


def extract_style_profile(input_path, *, sample_fps=6.0, cut_threshold=0.22):
    """拡張子からシーン JSON または動画ファイルを自動判別してスタイルプロファイルを抽出する。"""
    p = Path(input_path)
    if p.suffix.lower() == ".json":
        return extract_style_profile_from_scene(p)
    return extract_style_profile_from_video(
        p, sample_fps=sample_fps, cut_threshold=cut_threshold
    )


def _js_distance(p_dict, q_dict, keys):
    """離散確率分布間の Jensen-Shannon 距離 [0, 1]（底2対数、同一分布で0）。"""
    p = np.array([float(p_dict[k]) for k in keys], dtype=np.float64)
    q = np.array([float(q_dict[k]) for k in keys], dtype=np.float64)
    require(
        bool(np.isfinite(p).all())
        and bool(np.isfinite(q).all())
        and bool(np.all(p >= 0.0))
        and bool(np.all(q >= 0.0)),
        "$.distribution",
        "確率分布に不正な値が含まれています",
    )
    sp, sq = float(p.sum()), float(q.sum())
    require(sp > 1e-9 and sq > 1e-9, "$.distribution", "確率分布の合計は正である必要があります")
    p /= sp
    q /= sq
    m = 0.5 * (p + q)

    def _kl(a, b):
        mask = a > 1e-12
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], 1e-12))))

    jsd = max(0.0, 0.5 * _kl(p, m) + 0.5 * _kl(q, m))
    return min(1.0, math.sqrt(jsd))


def compare_style_profiles(target_profile, reference_profile):
    """ターゲットとリファレンス MV のスタイル統計距離と 0..100 整合スコア・改善提案を返す。"""
    tgt = validate_style_profile(target_profile)
    ref = validate_style_profile(reference_profile)

    hist_dist = _js_distance(tgt["cutDurationHistogram"], ref["cutDurationHistogram"], CUT_BINS)
    t_mean = float(tgt["cutDurationSeconds"]["mean"])
    r_mean = float(ref["cutDurationSeconds"]["mean"])
    tempo_dist = min(1.0, abs(math.log2(max(t_mean, 0.05) / max(r_mean, 0.05))) / 2.0)

    components = [("cutTempo", tempo_dist, 0.40), ("cutHistogram", hist_dist, 0.30)]
    size_dist = None
    if tgt.get("shotSizeDistribution") and ref.get("shotSizeDistribution"):
        size_dist = _js_distance(
            tgt["shotSizeDistribution"], ref["shotSizeDistribution"], SHOT_SIZES
        )
        components.append(("shotSize", size_dist, 0.30))

    total_w = sum(w for _, _, w in components)
    weighted_dist = sum(d * w for _, d, w in components) / max(total_w, 1e-9)
    alignment_score = round(max(0.0, min(100.0, (1.0 - weighted_dist) * 100.0)), 2)

    suggestions = []
    if abs(t_mean - r_mean) >= 0.4:
        direction = "長め" if t_mean > r_mean else "短め"
        suggestions.append(
            f"平均カット長がリファレンス({r_mean:.2f}s)より{direction}({t_mean:.2f}s)です。"
        )
    if size_dist is not None and size_dist > 0.25:
        labels = (
            ("closeup", "顔アップ"),
            ("bust", "バストアップ"),
            ("medium", "ミディアム"),
            ("full", "全身"),
        )
        for k, label in labels:
            tgt_ratio = float(tgt["shotSizeDistribution"][k])
            ref_ratio = float(ref["shotSizeDistribution"][k])
            diff = tgt_ratio - ref_ratio
            if abs(diff) >= 0.15:
                trend = "多め" if diff > 0 else "少なめ"
                suggestions.append(
                    f"{label}比率がリファレンス({ref_ratio * 100:.0f}%)より"
                    f"{trend}({tgt_ratio * 100:.0f}%)です。"
                )

    return {
        "styleAlignmentScore": alignment_score,
        "overallDistance": round(weighted_dist, 4),
        "distances": {
            "cutTempo": round(tempo_dist, 4),
            "cutHistogram": round(hist_dist, 4),
            "shotSize": round(size_dist, 4) if size_dist is not None else None,
        },
        "targetSummary": {
            "shotCount": tgt["shotCount"],
            "cutsPerMinute": tgt["cutsPerMinute"],
            "meanCutSeconds": t_mean,
            "shotSizeDistribution": tgt.get("shotSizeDistribution"),
        },
        "referenceSummary": {
            "shotCount": ref["shotCount"],
            "cutsPerMinute": ref["cutsPerMinute"],
            "meanCutSeconds": r_mean,
            "shotSizeDistribution": ref.get("shotSizeDistribution"),
        },
        "suggestions": suggestions,
    }


def cmd_fit_critic(args):
    out = args.out.resolve()
    require(not out.exists(), "$.out", f"既存ファイル保護のため新しい出力先を指定してください: {out}")
    adv_list = args.advice or []
    man_list = args.manifest or []
    require(
        len(adv_list) == len(man_list),
        "$.manifest",
        "--advice と --manifest は同数を同じ順で指定してください",
    )
    adv_specs = list(zip(adv_list, man_list, strict=True))
    doc = build_critic_model(
        preferences_path=args.preferences,
        advice_pairs_specs=adv_specs,
        l2=args.l2,
        human_weight=args.human_weight,
        advice_weight=args.advice_weight,
    )
    _write_new_json_atomic(out, doc)
    return {
        "ok": True,
        "out": str(out),
        "training": doc["training"],
    }


def cmd_extract_style(args):
    out = args.out.resolve()
    require(not out.exists(), "$.out", f"既存ファイル保護のため新しい出力先を指定してください: {out}")
    profile = extract_style_profile(
        args.input,
        sample_fps=args.sample_fps,
        cut_threshold=args.cut_threshold,
    )
    _write_new_json_atomic(out, profile)
    return {
        "ok": True,
        "out": str(out),
        "sourceType": profile["sourceType"],
        "shotCount": profile["shotCount"],
        "cutsPerMinute": profile["cutsPerMinute"],
        "meanCutSeconds": profile["cutDurationSeconds"]["mean"],
    }


def cmd_critique(args):
    target_profile = extract_style_profile(
        args.input,
        sample_fps=args.sample_fps,
        cut_threshold=args.cut_threshold,
    )
    ref_profile = validate_style_profile(read_json(args.reference_style))
    comparison = compare_style_profiles(target_profile, ref_profile)
    result = {
        "ok": True,
        "input": Path(args.input).name,
        "referenceStyle": Path(args.reference_style).name,
        **comparison,
    }
    if args.critic:
        critic_doc = read_json(args.critic)
        weights = prepare_critic_weights(critic_doc)
        recomputed = _feature_importance(FEATURE_NAMES, weights)
        result["criticSummary"] = {
            "pairwiseCount": critic_doc["training"]["pairwiseCount"],
            "pairwiseAccuracy": critic_doc["training"]["pairwiseAccuracy"],
            "topFeatures": recomputed[:3],
        }
    return result
