"""動きの計測値と顔の可視性から、Fableでカット割りを作る。"""

import itertools
import json
import shutil
import subprocess
import tempfile

import numpy as np


def motion_windows(track, step):
    hips = np.asarray([row["hips"] for row in track])
    limbs = np.asarray([row["limbs"] for row in track])
    feet = limbs[:, 2:] + hips[:, None]

    def speeds(x):
        return np.linalg.norm(np.gradient(x, axis=0), axis=-1) / step

    leg = speeds(feet).max(axis=1)
    arm = speeds(limbs[:, :2]).max(axis=1)
    foot_height = np.ptp(np.asarray([row["feet_z"] for row in track]), axis=1)
    accent = np.abs(np.gradient(leg)) + np.abs(np.gradient(arm))
    # 約1/3秒ごとの候補を、その近くのアクセントに寄せる。候補点だけではカットしない。
    n = len(track)
    hop = max(3, round(0.33 / step))
    radius = hop // 4
    edges = [0]
    for i in range(hop, n - hop // 2, hop):
        left, right = max(edges[-1] + 1, i - radius), min(n, i + radius + 1)
        edges.append(left + int(np.argmax(accent[left:right])))
    edges.append(n)
    windows = []
    for a, b in itertools.pairwise(edges):
        windows.append(
            {
                "start": a,
                "end": b,
                "time": round(a * step, 2),
                "feet_mps": round(float(leg[a:b].mean()), 2),
                "arms_mps": round(float(arm[a:b].mean()), 2),
                "foot_lift_m": round(float(foot_height[a:b].max()), 2),
                "facing": min(t["facing"] for t in track[a:b]),
            }
        )
    return windows


def common_views(windows):
    return set.intersection(*(set(w["views"]) for w in windows))


def face_intervals(windows, minimum):
    ranges = []
    for angle in ("0", "-35", "35"):
        for valid, group in itertools.groupby(
            enumerate(windows), key=lambda pair: angle in pair[1]["views"]
        ):
            indices = [i for i, _ in group]
            a, b = indices[0], indices[-1]
            if valid and windows[b]["end"] - windows[a]["start"] >= minimum:
                ranges.append([a, b])
    return sorted(
        {
            (a, b)
            for a, b in ranges
            if not any(c <= a and b <= d and (c, d) != (a, b) for c, d in ranges)
        }
    )


def minimum_hold(kind, windows, step):
    seconds = 0.6 if kind == "顔アップ" else 0.8
    return max(1, min(round(seconds / step), windows[-1]["end"] // 3))


def validate(shots, windows, step):
    if not isinstance(shots, list) or not shots:
        raise ValueError("shots は空ではない配列にしてください")
    kinds = ("全身", "バストアップ", "顔アップ")
    starts = [shot["window"] for shot in shots]
    if (
        any(type(i) is not int or not 0 <= i < len(windows) for i in starts)
        or sorted(set(starts)) != starts
        or starts[0] != 0
    ):
        raise ValueError("window は0から始まる昇順の候補番号です")
    if not {shot["size"] for shot in shots} <= set(kinds):
        raise ValueError("画角名が不正です")
    used = set()
    edit = []
    for shot, i, j in zip(shots, starts, starts[1:] + [len(windows)], strict=True):
        kind = shot["size"]
        a, b = windows[i]["start"], windows[j - 1]["end"]
        min_frames = minimum_hold(kind, windows, step)
        if b - a < min_frames:
            raise ValueError(
                f"window {i} からのカットは短すぎます。最低 {min_frames} フレームです"
            )
        if edit and kind == edit[-1]["size"]:
            raise ValueError("同じ画角を連続した別カットに指定しています")
        angle = 0
        if kind == "顔アップ":
            views = common_views(windows[i:j])
            if not views:
                raise ValueError(
                    f"window {i}〜{j - 1} に共通する顔アップ撮影方向がありません"
                )

            scores = {
                view: min(
                    w["views"][view]["visibility"] + 0.25 * w["views"][view]["facing"]
                    for w in windows[i:j]
                )
                for view in sorted(views)
            }
            angle = int(max(scores, key=scores.get))
        reason = shot.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("各カットに動きに即したreasonが必要です")
        edit.append(
            {
                "start": a,
                "end": b,
                "size": kind,
                "yaw_offset_deg": angle,
                "reason": reason,
                "seconds": round(a * step, 3),
            }
        )
        if "motion" in shot:
            move = shot["motion"]
            if not isinstance(move,dict):
                raise ValueError("motionにはカメラ演出のオブジェクトが必要です")
            mode = move.get("type")
            if mode not in ("orbit","dolly","dolly_zoom","crane"):
                raise ValueError("motion.typeが不正です")
            field,limit = ("degrees",15) if mode == "orbit" else ("meters",.15)
            magnitude = move.get(field)
            if type(magnitude) not in (float,int) or not abs(magnitude)<=limit:
                raise ValueError(f"motion.{field}は±{limit}以内です")
            edit[-1]["motion"] = {"type":mode,field:magnitude,"ease":"easeInOut"}
        used.add(kind)
    if windows[-1]["end"] * step >= 4.0 and used != set(kinds):
        raise ValueError("全身・バストアップ・顔アップの3種類を使ってください")
    return edit


def ask_editor(windows, step):
    exe = shutil.which("claude")
    if not exe:
        raise ValueError("自動編集には認証済み Claude Code CLI が必要です")
    data = [{"window": i, **w} for i, w in enumerate(windows)]
    hold = minimum_hold("全身", windows, step)
    close_hold = minimum_hold("顔アップ", windows, step)
    intervals = face_intervals(windows, close_hold)
    if not intervals and windows[-1]["end"] * step >= 4.0:
        raise ValueError("3画角の編集に必要な長さで顔が見える区間がありません")
    brief = (
        "あなたはダンス映像の編集者です。音源はありません。与えるのは実測された時系列です。"
        "隣接するwindowをまとめ、踊りを伝えるハードカットの編集表を作ってください。"
        "全身で大きなステップやキック、バストアップで腕の振り、顔アップで正面を向く見せ場を拾います。"
        "特に大きな足上げを全身で残すことを優先。移動・反転中の不自然な顔アップは避けてください。"
        "同じ画角の連続は禁止。10秒なら4〜7カット程度。機械的な等間隔や画角の巡回は不要です。"
        "window番号0から開始し、各ショットは指定window先頭から次の開始直前まで。"
        "顔アップは全ての構成windowでface_ok=trueが必要。全身・バストアップ・顔アップの3種類が必須。"
        "最後のwindowまで使います。endは排他的なローカルフレーム。"
        "feet_mpsは足の移動速度、arms_mpsは体に対する腕速度、foot_lift_mは左右足の高低差。"
        "出力はJSONのみ。形式は"
        '{"shots":[{"window":0,"size":"全身","reason":"踊りに即した短い日本語の理由"}]}。'
        "sizeは全身・バストアップ・顔アップのいずれか。動きに合わせて少なくとも1カットにmotionを付けます。"
        '軌道は{"type":"orbit","degrees":8}、または{"type":"dolly","meters":0.08}。'
        'dollyをcraneやdolly_zoomにも変更できます。角度は±15度、距離は±0.15mまで。静止はmotionを省略。'
        + f"全身・バストアップは最低{hold}フレーム、顔アップは最低{close_hold}フレーム。自然に保てる区間なら1秒以上。顔アップは次のいずれか一つの閉区間内で開始・終了（両端含むwindow番号）: {intervals}。1フレーム={step:.6f}秒。入力="
        + json.dumps(data, ensure_ascii=False)
    )
    problem = ""
    with tempfile.TemporaryDirectory() as cwd:
        for _ in range(3):
            proc = subprocess.run(
                [
                    exe,
                    "-p",
                    "--model",
                    "fable",
                    "--tools",
                    "",
                    "--strict-mcp-config",
                    "--no-session-persistence",
                    "--output-format",
                    "json",
                ],
                input=brief + problem,
                cwd=cwd,
                capture_output=True,
                text=True,
                check=False,
                timeout=240,
            )
            if proc.returncode:
                raise RuntimeError(
                    "Fable に接続できませんでした: "
                    + (proc.stderr or proc.stdout)[-480:]
                )
            reply = json.loads(proc.stdout)
            if reply.get("is_error"):
                raise RuntimeError("Fable の編集案を取得できませんでした")
            raw = reply["result"].strip()
            if raw.startswith("```"):
                raw = "\n".join(raw.splitlines()[1:-1])
            try:
                edit = validate(json.loads(raw)["shots"], windows, step)
                return edit, list(reply.get("modelUsage", {}))
            except (ValueError, TypeError, KeyError) as exc:
                problem = (
                    f"\n前の案={raw}\n検証結果={exc}。修正したJSONを返してください。"
                )
    raise ValueError("編集表の検証に失敗しました: " + problem[-400:])
