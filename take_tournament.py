"""数値評価で演出候補を絞り、人の採用結果と再生成可能なテイクを保存する。"""

import argparse
import concurrent.futures
import contextlib
import copy
import fcntl
import hashlib
import html
import json
import math
import multiprocessing
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from blink import rebase_scene
from diagnostics import Frame, stable_id
from frame_cache import fingerprint, renderer_version
from motion import axis_rotation
from render import save_png
from scene import Scene, open_project
from scene_io import read_json, require
from scene_output import staged_outputs
from shot_quality import face_quad, face_stats

PARAMETERS = (
    "yawDegrees",
    "distance",
    "elevation",
    "lightGain",
    "lightYawDegrees",
    "motionOffsetFrames",
)
LOW = np.array([-35.0, 0.75, -0.16, 0.65, -30.0, -6.0])
HIGH = np.array([35.0, 1.35, 0.16, 1.35, 30.0, 6.0])
BASE = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0])
PREVIEW_RESOLUTION = [960, 540]
DEFAULT_COARSE_RESOLUTION = [384, 216]
MAX_WORKERS = 64
_WORKER_RESOURCES = {}


def _init_worker(repo_dir: str):
    """並列ワーカープロセス初期化：プロセス内 GCD 過剰並列を抑止しアセットキャッシュを用意する。"""
    # BLAS 環境変数は renderer_version() に含まれるため親環境を完全継承し、
    # タイル並列とビット一致する CPU_RENDER_SERIAL のみワーカー内で固定する。
    os.environ["CPU_RENDER_SERIAL"] = "1"
    if repo_dir and repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    _WORKER_RESOURCES.clear()


@contextlib.contextmanager
def _worker_pool(workers: int):
    """spawn ベースの ProcessPoolExecutor を安全に管理する（中断時は未実行タスクを即時キャンセル）。"""
    if workers <= 1:
        yield None
        return
    saved_serial = os.environ.get("CPU_RENDER_SERIAL")
    os.environ["CPU_RENDER_SERIAL"] = "1"
    repo_dir = str(Path(__file__).resolve().parent)
    ctx = multiprocessing.get_context("spawn")
    pool = concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(repo_dir,),
    )
    aborted = False
    try:
        yield pool
    except BaseException:
        aborted = True
        # 未開始タスクをキャンセルし、実行中ワーカーの終了を待ってから一時ディレクトリを解放する
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    finally:
        if not aborted:
            pool.shutdown(wait=True)
        if saved_serial is None:
            os.environ.pop("CPU_RENDER_SERIAL", None)
        else:
            os.environ["CPU_RENDER_SERIAL"] = saved_serial


def _take_rng(seed: int, wave: int, index: int):
    """(seed, wave, index) のみから独立した決定論 RNG を生成する（並列数に完全不変）。"""
    digest = hashlib.sha256(
        f"cpu-render:director:v2:{int(seed)}:{int(wave)}:{int(index)}".encode("utf-8")
    ).digest()
    entropy = [int.from_bytes(digest[k : k + 4], "little") for k in range(0, 32, 4)]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def parse_coarse_resolution(spec: str):
    """'WxH' 形式の粗探索解像度を検証・解析する（16:9±2%、64〜960 × 64〜540 の偶数）。"""
    m = re.fullmatch(r"\s*(\d+)x(\d+)\s*", str(spec), flags=re.IGNORECASE)
    require(m is not None, "$.coarseResolution", f"解像度は WxH 形式で指定してください: {spec}")
    w, h = int(m.group(1)), int(m.group(2))
    require(
        64 <= w <= PREVIEW_RESOLUTION[0]
        and 64 <= h <= PREVIEW_RESOLUTION[1]
        and w % 2 == 0
        and h % 2 == 0,
        "$.coarseResolution",
        f"粗探索解像度は 64〜{PREVIEW_RESOLUTION[0]} × 64〜{PREVIEW_RESOLUTION[1]} の偶数で指定してください: {w}x{h}",
    )
    preview_w, preview_h = PREVIEW_RESOLUTION
    require(
        100 * abs(w * preview_h - h * preview_w) <= 2 * h * preview_w,
        "$.coarseResolution",
        f"粗探索解像度のアスペクト比は 540p (16:9) と2%以内で一致させてください: {w}x{h}",
    )
    return [w, h]


def kendall_tau_b(xs, ys):
    """2つのスコア列の順位相関 Kendall τ-b を厳密計算する（全タイ時は None）。"""
    require(len(xs) == len(ys), "$.kendallTau", "スコア列の長さが一致しません")
    n = len(xs)
    if n < 2:
        return None
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n - 1):
        xi, yi = float(xs[i]), float(ys[i])
        for j in range(i + 1, n):
            dx = xi - float(xs[j])
            dy = yi - float(ys[j])
            if dx == 0.0 and dy == 0.0:
                continue
            if dx == 0.0:
                ties_x += 1
            elif dy == 0.0:
                ties_y += 1
            elif (dx > 0.0 and dy > 0.0) or (dx < 0.0 and dy < 0.0):
                concordant += 1
            else:
                discordant += 1
    denom_sq = (concordant + discordant + ties_x) * (concordant + discordant + ties_y)
    if denom_sq <= 0:
        return None
    return round(float((concordant - discordant) / math.sqrt(denom_sq)), 6)


def _eval_take_task(task):
    """ワーカーまたは親プロセスで1候補の描画・数値採点を実行する（ピックル可能トップレベル関数）。"""
    from preview import Resources

    scene_path_str, bakes_str, selected_frames, image_path_strs = task
    bakes = Path(bakes_str) if bakes_str else None
    cache = Resources(_WORKER_RESOURCES)
    scene = Scene(Path(scene_path_str), bakes=bakes, resources=cache)
    ensure_bakes(scene)
    images = [Path(p) for p in image_path_strs]
    base_score, metrics = scores(scene, selected_frames, images)
    _WORKER_RESOURCES.clear()
    _WORKER_RESOURCES.update(cache.current)
    scene.verify_assets()
    return base_score, metrics, dict(scene.hashes)


def _render_preview_task(task):
    """ワーカーまたは親プロセスで1候補のプレビューMP4を描画する（ピックル可能トップレベル関数）。"""
    from preview import Resources

    preview_scene_str, bakes_str, start, end, video_path_str = task
    bakes = Path(bakes_str) if bakes_str else None
    cache = Resources(_WORKER_RESOURCES)
    scene = Scene(Path(preview_scene_str), bakes=bakes, resources=cache)
    ensure_bakes(scene)
    hashes = render_preview(scene, start, end, Path(video_path_str))
    _WORKER_RESOURCES.clear()
    _WORKER_RESOURCES.update(cache.current)
    scene.verify_assets()
    return hashes


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def validate_preferences(doc):
    require(
        isinstance(doc, dict)
        and doc.get("version") == 1
        and isinstance(doc.get("selections"), list),
        "$.preferences",
        "好みログの形式が不正です",
    )
    for selection in doc["selections"]:
        require(
            isinstance(selection, dict),
            "$.preferences",
            "選択ログはオブジェクトの配列です",
        )
        require(
            selection.get("source") == "human" and selection.get("selectedBy"),
            "$.preferences",
            "人による選択者の記録が必要です",
        )
        for vector in (
            selection.get("selectedParameters"),
            selection.get("comparisonMean"),
        ):
            require(
                isinstance(vector, list)
                and len(vector) == len(BASE)
                and all(type(x) in (int, float) and math.isfinite(x) for x in vector),
                "$.preferences",
                "演出パラメータの形式が不正です",
            )
    return doc


def preferences(path):
    doc = (
        validate_preferences(read_json(path))
        if path and path.exists()
        else {"version": 1, "selections": []}
    )
    center = BASE.copy()
    for event in doc["selections"]:
        center += 0.25 * (
            np.array(event["selectedParameters"]) - event["comparisonMean"]
        )
    return doc, np.clip(center, LOW, HIGH)


def vector(params):
    return np.array([params[k] for k in PARAMETERS], float)


def parameters(values):
    result = dict(zip(PARAMETERS, map(float, values)))
    result["motionOffsetFrames"] = round(result["motionOffsetFrames"])
    return result


def times(scene, shot):
    require(0 <= shot < len(scene.shots), "$.shot", "ショット番号が範囲外です")
    start = scene.shots[shot]["start"]
    end = (
        scene.shots[shot + 1]["start"] if shot + 1 < len(scene.shots) else scene.frames
    )
    return start, end


def camera_samples(source, start, end):
    samples = []
    # 既存カメラの純関数評価をキー化してから、その軌道に探索量を重ねる。
    for frame in range(start, end):
        _, _, cam, _, _, _, _, _ = source.frame_inputs(frame)
        target = np.array(cam["target"], float)
        if "targetNode" in cam:
            target += source._anchor_at(cam["targetNode"], cam.get("targetBone"), frame)
        samples.append((frame, np.array(cam["eye"], float), target, cam["fov"]))
    return samples


def modified_motion(doc, source, out, candidate, offset, start, end):
    changed = False
    if not offset:
        return changed
    for node, spec in doc["nodes"].items():
        if "choreo" in spec:
            original = source.choreos[node]
            edited = copy.deepcopy(original.doc)
            for track in ("base", "upper"):
                for segment in edited.get(track, []):
                    a, b = [original.frame(segment[k]) for k in ("start", "end")]
                    if a >= end or b <= start:
                        continue
                    old_name = segment["source"]
                    name = old_name + "_" + candidate
                    if name not in edited["sources"]:
                        config = copy.deepcopy(edited["sources"][old_name])
                        clip = original.sources[old_name]
                        shift = max(
                            -clip.first,
                            min(offset, len(clip.bvh.frames) - 1 - clip.last),
                        )
                        config["firstFrame"], config["lastFrame"] = (
                            clip.first + shift + 1,
                            clip.last + shift + 1,
                        )
                        edited["sources"][name] = config
                        changed |= shift != 0
                    segment["source"] = name
            original_file = (
                source.path.parent / source.nodes[node]["choreo"]
            ).resolve()
            for config in edited["sources"].values():
                config["file"] = str((original_file.parent / config["file"]).resolve())
            name = f"{candidate}.{node}.choreo.json"
            write_json(out / name, edited)
            spec["choreo"] = name
        for i, clip_spec in enumerate(spec.get("clips", [])):
            if clip_spec["start"] >= end or clip_spec["end"] <= start:
                continue
            clip = source.clips[node][i][1]
            if hasattr(clip, "first"):
                shift = max(
                    -clip.first, min(offset, len(clip.bvh.frames) - 1 - clip.last)
                )
                clip_spec["firstFrame"], clip_spec["lastFrame"] = (
                    clip.first + shift + 1,
                    clip.last + shift + 1,
                )
                changed |= shift != 0
            elif hasattr(clip, "duration"):
                old = clip_spec.get("offsetSeconds", 0.0)
                new = min(clip.duration, max(0.0, old + offset / source.fps))
                clip_spec["offsetSeconds"] = new
                changed |= new != old
    return changed


def compress_keys(keys, time_field, value_field):
    """隣接する直線区間をまとめ、整数コマで同じ評価値を保つ。"""
    result = []
    for key in keys:
        result.append(key)
        while len(result) >= 3:
            a, b, c = result[-3:]
            span = c[time_field] - a[time_field]
            fraction = (b[time_field] - a[time_field]) / span
            middle = (1 - fraction) * np.asarray(
                a[value_field]
            ) + fraction * np.asarray(c[value_field])
            if not np.allclose(middle, b[value_field], atol=1e-12, rtol=0):
                break
            result.pop(-2)
    if len(result) == 2 and np.array_equal(
        result[0][value_field], result[1][value_field]
    ):
        result.pop()
    return result


def candidate_scene(source, root, shot, sample, lights, params, candidate, resolution):
    doc = copy.deepcopy(source.doc)
    start, end = times(source, shot)
    name = "director_" + candidate
    rotation = axis_rotation("Y", math.radians(params["yawDegrees"]))
    eyes, targets, fovs = [], [], []
    for frame, eye, target, fov in sample:
        shifted = target + rotation @ (eye - target) * params["distance"]
        shifted[1] += params["elevation"]
        eyes.append({"frame": frame, "value": shifted.tolist()})
        targets.append({"frame": frame, "value": target.tolist()})
        fovs.append({"frame": frame, "value": fov})
    near = source.doc["cameras"][source.shots[shot]["camera"]].get("near", 0.02)
    far = source.doc["cameras"][source.shots[shot]["camera"]].get("far", 100)
    doc["cameras"][name] = {
        "eye": {"keys": compress_keys(eyes, "frame", "value")},
        "target": {"keys": compress_keys(targets, "frame", "value")},
        "fov": {"keys": compress_keys(fovs, "frame", "value")},
        "near": near,
        "far": far,
    }
    doc["shots"][shot]["camera"] = name
    light_values, directions = [], []
    light_rotation = axis_rotation("Y", math.radians(params["lightYawDegrees"]))
    for frame, light in enumerate(lights):
        gain = params["lightGain"] if start <= frame < end else 1.0
        direction = (
            light_rotation @ light["direction"]
            if start <= frame < end
            else light["direction"]
        )
        light_values.append({"t": frame, "v": light["diffuse"] * gain})
        directions.append({"t": frame, "v": np.asarray(direction).tolist()})
    doc.setdefault("light", {})["diffuse"] = light_values[0]["v"]
    doc["light"]["direction"] = directions[0]["v"]
    timeline = doc.setdefault("timeline", {"tracks": []})
    timeline["tracks"] = [
        t
        for t in timeline["tracks"]
        if t["target"]
        not in (
            "/light/diffuse",
            "/light/direction",
            "/light/direction/0",
            "/light/direction/1",
            "/light/direction/2",
        )
    ]
    timeline["tracks"].extend(
        [
            {"target": "/light/diffuse", "keys": compress_keys(light_values, "t", "v")},
            {"target": "/light/direction", "keys": compress_keys(directions, "t", "v")},
        ]
    )
    rebase_scene(doc, source.path.parent, root)
    changed = modified_motion(
        doc, source, root, candidate, params["motionOffsetFrames"], start, end
    )
    doc["resolution"] = resolution
    return doc, changed


def scores(scene, frames, image_paths):
    measurements = []
    for frame, path in zip(frames, image_paths, strict=True):
        capture = Frame(scene, frame)
        save_png(path, capture.rgb)
        _, shot, cam, transforms, visible, active, _, _ = scene.frame_inputs(frame)
        subjects = shot.get("subjects", [])
        ids = [stable_id(["node", s]) for s in subjects]
        mask = (
            np.isin(capture.channels["objectId"], ids)
            if ids
            else capture.channels["objectId"] != 0
        )
        occupancy = float(np.mean(mask))
        yy, xx = np.nonzero(mask)
        center = (
            np.array([float(np.mean(xx)) / scene.w, float(np.mean(yy)) / scene.h])
            if len(xx)
            else np.array([0.0, 0.0])
        )
        composition = 1 - min(1.0, float(np.linalg.norm(center - [0.5, 0.52])) * 2)
        faces = []
        for node in subjects:
            model = scene.node_models.get(node)
            if model is None or not scene.bones(model) or not visible[node]:
                continue
            world = transforms[node].copy()
            _, pose, offset = scene.actor(
                node,
                active[node],
                scene.expression_inputs(node, frame, cam),
                world,
                frame=frame,
            )
            world[:3, 3] += world[:3, 1] * offset
            quad = face_quad(model, world, pose)
            if quad is not None:
                faces.append(face_stats(capture, node, quad))
        white = float(np.mean(np.min(capture.rgb, axis=2) >= 250))
        exposures = [
            x["meanLinearLuma"] for x in faces if x["meanLinearLuma"] is not None
        ]
        exposure = (
            1 - min(1.0, abs(math.log2(max(1e-6, np.mean(exposures)) / 0.3)) / 4)
            if exposures
            else 0.5
        )
        containment = min([f["insideFraction"] for f in faces], default=1.0)
        # 解像度面積比に応じて顔視認の最小ピクセル閾値を正規化（540p で厳密に 16px）
        min_face_pixels = max(
            4,
            round(
                16
                * (scene.w * scene.h)
                / (PREVIEW_RESOLUTION[0] * PREVIEW_RESOLUTION[1])
            ),
        )
        face_visible = all(f["pixels"] >= min_face_pixels for f in faces)
        occupancy_score = 1 - min(1.0, abs(occupancy - 0.38) / 0.38)
        score = (
            2 * composition
            + occupancy_score
            + 2 * exposure
            + 3 * containment
            - 20 * white
            - (0 if face_visible else 4)
            - (0 if occupancy > 0 else 10)
        )
        measurements.append(
            {
                "frame": frame,
                "score": float(score),
                "faceExposureScore": float(exposure),
                "compositionScore": composition,
                "occupancy": occupancy,
                "whiteFraction": white,
                "faceInsideFraction": containment,
                "faces": faces,
                "rgbSha256": hashlib.sha256(capture.rgb).hexdigest(),
            }
        )
    return float(np.mean([m["score"] for m in measurements])), measurements


def ensure_bakes(scene):
    for motion in scene.choreos.values():
        motion.bake()
    for node, spring in scene.springs.items():
        spring.bake(lambda frame, n=node: scene.spring_sample(n, frame))
    if scene.ibl:
        scene.ibl.bake()
    scene.prepare_parallel()


def render_preview(scene, start, end, path):
    hashes = []
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{scene.w}x{scene.h}",
        "-r",
        str(scene.fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stderr=subprocess.PIPE
    ) as proc:
        try:
            for frame in range(start, end):
                rgb = scene.frame(frame)
                hashes.append(hashlib.sha256(rgb).hexdigest())
                proc.stdin.write(rgb.tobytes())
            proc.stdin.close()
            error = proc.stderr.read()
            require(
                proc.wait() == 0,
                "$.preview",
                "仮動画の符号化に失敗しました: "
                + error.decode(errors="replace")[-1000:],
            )
        except BaseException:
            proc.kill()
            proc.wait()
            raise
    return hashes


def shortlist(candidates):
    """評価が高く、既に選んだ案とも違いのある4案を選ぶ。"""
    ordered = sorted(candidates, key=lambda c: (-c["score"], c["id"]))
    for rank, candidate in enumerate(ordered, 1):
        candidate["qualityRank"] = rank
        candidate["selectionRank"] = None
    result = []
    remaining = list(ordered)
    while len(result) < 4:

        def distance(candidate):
            values = vector(candidate["parameters"])
            return min(
                (
                    float(
                        np.linalg.norm(
                            (values - vector(chosen["parameters"])) / (HIGH - LOW)
                        )
                    )
                    for chosen in result
                ),
                default=math.inf,
            )

        eligible = [candidate for candidate in remaining if distance(candidate) >= 0.25]
        chosen = (eligible or remaining)[0]
        measured = distance(chosen)
        chosen["diversityDistance"] = measured if math.isfinite(measured) else None
        chosen["selectionRank"] = len(result) + 1
        result.append(chosen)
        remaining.remove(chosen)
    return result


def comparison_html(manifest):
    cards = []
    candidates = {c["id"]: c for c in manifest["candidates"]}
    for candidate in manifest["topFour"]:
        c = candidates[candidate]
        p = c["parameters"]
        settings = (
            f"カメラ {p['yawDegrees']:+.1f}°・距離 {p['distance']:.2f}倍・高さ {p['elevation']*100:+.1f}cm ／ "
            f"照明 {p['lightGain']:.2f}倍・方向 {p['lightYawDegrees']:+.1f}°・モーション {p['motionOffsetFrames']:+d}コマ"
        )
        ts = manifest.get("twoStage")
        if ts and ts.get("enabled"):
            rank_label = (
                f'540p昇格{ts["promotedCount"]}案中{c.get("qualityRank", "—")}位／全{len(manifest["candidates"])}案'
            )
        else:
            rank_label = f'全{len(manifest["candidates"])}案中{c.get("qualityRank", "—")}位'
        cards.append(
            "<article><h2>"
            + html.escape(candidate)
            + '</h2><video controls loop muted playsinline preload="metadata" src="'
            + html.escape(c["previewVideo"], quote=True)
            + '"></video><p>評価 '
            + f'{c["score"]:.3f}（{rank_label}）・比較順 {c.get("selectionRank", "—")}'
            + "</p><p>"
            + html.escape(settings)
            + '</p><a href="'
            + html.escape(c["productionScene"], quote=True)
            + '">1080p 台本</a><p><code>cpu-render direct choose manifest.json --candidate '
            + html.escape(candidate)
            + " --selected-by YOUR_NAME --preferences preferences.json --out accepted.json</code></p></article>"
        )
    return (
        '<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>演出候補の比較</title><style>body{font:16px system-ui;background:#151821;color:#f3f5f8;margin:24px}main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}article{background:#232a37;padding:16px;border-radius:10px}video{width:100%}a{color:#9ed6ff}code{overflow-wrap:anywhere}h1{font-size:1.5rem}@media(max-width:800px){main{grid-template-columns:1fr}}</style><h1>演出候補の比較</h1><p>顔の露出・構図・占有率・白飛びを数値評価し、候補間の違いも確保して4案に絞りました。映像を見て採用する候補を選んでください。仮動画は540p・音声なしです。</p><main>'
        + "".join(cards)
        + "</main></html>"
    )


def _stage1_score(candidate):
    return candidate["coarseScore"] if "coarseScore" in candidate else candidate["score"]


def _select_promoted(candidates, promote_top: int):
    """第1段階(粗探索)候補から多様上位4案を必ず含めつつ上位 promote_top 案を昇格させる。"""
    ordered = sorted(candidates, key=lambda c: (-_stage1_score(c), c["id"]))
    if promote_top >= len(ordered):
        return ordered
    # 多様上位4案を非破壊で先行確保
    diverse = []
    remaining = list(ordered)
    while len(diverse) < min(4, promote_top) and remaining:

        def distance(cand):
            vals = vector(cand["parameters"])
            return min(
                (
                    float(
                        np.linalg.norm(
                            (vals - vector(chosen["parameters"])) / (HIGH - LOW)
                        )
                    )
                    for chosen in diverse
                ),
                default=math.inf,
            )

        eligible = [cand for cand in remaining if distance(cand) >= 0.25]
        pick = (eligible or remaining)[0]
        diverse.append(pick)
        remaining.remove(pick)
    chosen_ids = {c["id"] for c in diverse}
    promoted = list(diverse)
    for cand in ordered:
        if len(promoted) >= promote_top:
            break
        if cand["id"] not in chosen_ids:
            promoted.append(cand)
            chosen_ids.add(cand["id"])
    # 昇格リストは第1段階スコア降順・ID昇順で決定論整列
    promoted.sort(key=lambda c: (-_stage1_score(c), c["id"]))
    return promoted


def _run_tasks(pool, fn, tasks):
    """pool があれば並列、なければ同一プロセスでタスク列を順番通りに評価する。"""
    if not tasks:
        return []
    if pool is None:
        return [fn(t) for t in tasks]
    return list(pool.map(fn, tasks))


def propose(args):
    require(4 <= args.count <= 1024, "$.count", "候補数は4〜1024です")
    workers = int(getattr(args, "workers", 1))
    require(
        1 <= workers <= MAX_WORKERS,
        "$.workers",
        f"workers は 1〜{MAX_WORKERS} の整数で指定してください",
    )
    two_stage = bool(getattr(args, "two_stage", False))
    promote_arg = getattr(args, "promote_top", None)
    require(
        two_stage or promote_arg is None,
        "$.promoteTop",
        "--promote-top は --two-stage と併用してください",
    )
    coarse_spec = getattr(args, "coarse_resolution", None)
    require(
        two_stage or coarse_spec is None,
        "$.coarseResolution",
        "--coarse-resolution は --two-stage と併用してください",
    )
    coarse_resolution = (
        parse_coarse_resolution(coarse_spec)
        if coarse_spec is not None
        else list(DEFAULT_COARSE_RESOLUTION)
    )
    promote_top = None
    if two_stage:
        promote_top = (
            min(args.count, max(8, args.count // 8))
            if promote_arg is None
            else int(promote_arg)
        )
        require(
            4 <= promote_top <= args.count,
            "$.promoteTop",
            f"promote-top は 4〜{args.count} の範囲で指定してください",
        )

    source = open_project(args.input, args.bakes)
    require(isinstance(source, Scene), "$.input", "単一シーンの台本を指定してください")
    ensure_bakes(source)
    critic_doc = None
    critic_weights = None
    critic_sha = None
    critic_predict = None
    critic_weight = float(getattr(args, "critic_weight", 0.6))
    require(
        math.isfinite(critic_weight) and critic_weight >= 0.0,
        "$.criticWeight",
        "critic-weight は0以上の有限値が必要です",
    )
    if getattr(args, "critic", None):
        from aesthetic_critic import (
            predict_critic_bonus_from_weights,
            prepare_critic_weights,
        )

        critic_path = args.critic.resolve()
        try:
            critic_bytes = critic_path.read_bytes()
        except OSError as exc:
            raise ValueError(f"クリティックファイルを読み込めません: {critic_path}") from exc
        critic_sha = hashlib.sha256(critic_bytes).hexdigest()
        try:
            critic_doc = json.loads(critic_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"クリティックJSONの解析に失敗しました: {critic_path}") from exc
        critic_weights = prepare_critic_weights(critic_doc)
        critic_predict = predict_critic_bonus_from_weights
    start, end = times(source, args.shot)
    sample = camera_samples(source, start, end)
    lights = [
        source.frame_inputs(f, with_motion=False)[6] for f in range(source.frames)
    ]
    selected_frames = sorted({start, (start + end - 1) // 2, end - 1})
    source.verify_assets()
    pref, center = preferences(args.preferences)
    if critic_doc is not None and pref.get("selections"):
        pref_src_sha = critic_doc.get("sources", {}).get("preferencesSha256")
        require(
            pref_src_sha is None,
            "$.critic",
            "人間選択ログ由来の --critic と選択済み --preferences の併用は二重適用になるため片方のみ指定してください",
        )
    output = args.out_dir.resolve()
    require(
        not output.exists(),
        "$.outDir",
        "候補の出力先は新しいフォルダを指定してください",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    engine = renderer_version()
    id_width = max(3, len(str(args.count - 1)))
    bakes_str = str(args.bakes.resolve()) if args.bakes else None
    effective_workers = min(workers, args.count)
    split = max(4, args.count // 2)
    stage1_resolution = coarse_resolution if two_stage else list(PREVIEW_RESOLUTION)

    def _prepare_batch(root, indices, wave, anchor_vec):
        prepared = []
        tasks = []
        for i in indices:
            if wave == 0:
                if i == 0:
                    values = anchor_vec.copy()
                else:
                    rng_i = _take_rng(args.seed, 0, i)
                    values = np.clip(
                        anchor_vec + rng_i.uniform(-0.5, 0.5, len(BASE)) * (HIGH - LOW),
                        LOW,
                        HIGH,
                    )
            else:
                step = (HIGH - LOW) * 0.2 * (1 - i / args.count)
                rng_i = _take_rng(args.seed, 1, i)
                values = np.clip(
                    anchor_vec + rng_i.uniform(-1.0, 1.0, len(BASE)) * step,
                    LOW,
                    HIGH,
                )
            params = parameters(values)
            identifier = f"take-{i:0{id_width}d}"
            production, motion_changed = candidate_scene(
                source,
                root,
                args.shot,
                sample,
                lights,
                params,
                identifier,
                [1920, 1080],
            )
            production_path = root / (identifier + ".scene.json")
            preview_path = root / (identifier + ".preview.scene.json")
            write_json(production_path, production)
            write_json(preview_path, {**production, "resolution": list(PREVIEW_RESOLUTION)})
            if two_stage:
                eval_path = root / (identifier + ".coarse.scene.json")
                write_json(eval_path, {**production, "resolution": list(stage1_resolution)})
                images = [root / f"{identifier}.coarse.{frame}.png" for frame in selected_frames]
            else:
                eval_path = preview_path
                images = [root / f"{identifier}.{frame}.png" for frame in selected_frames]
            prepared.append(
                (identifier, params, motion_changed, production_path, preview_path, eval_path, images)
            )
            tasks.append(
                (str(eval_path), bakes_str, selected_frames, [str(p) for p in images])
            )
        return prepared, tasks

    def _assemble_candidates(prepared, eval_results):
        built = []
        for item, (base_score, metrics, hashes) in zip(prepared, eval_results, strict=True):
            identifier, params, motion_changed, production_path, preview_path, eval_path, images = item
            critic_bonus = 0.0
            if critic_weights is not None:
                critic_bonus = round(
                    critic_predict(critic_weights, params, scale=critic_weight), 6
                )
            score = base_score + critic_bonus
            c = {
                "id": identifier,
                "parameters": params,
                "motionOffsetApplied": motion_changed,
                "score": None if two_stage else score,
                "samples": metrics,
                "productionScene": production_path.name,
                "productionSceneSha256": sha(production_path),
                "previewScene": preview_path.name,
                "previewSceneSha256": sha(preview_path),
                "assets": hashes,
                "images": [p.name for p in images],
            }
            if two_stage:
                c["stage"] = "coarse"
                c["coarseScore"] = score
                c["coarseScene"] = eval_path.name
                c["coarseSceneSha256"] = sha(eval_path)
                c["coarseImages"] = [p.name for p in images]
            if critic_weights is not None:
                c["baseScore"] = base_score
                c["criticBonus"] = critic_bonus
            built.append(c)
        return built

    _WORKER_RESOURCES.clear()
    try:
        with tempfile.TemporaryDirectory(prefix=".director-", dir=output.parent) as folder:
            root = Path(folder)
            with _worker_pool(effective_workers) as pool:
                # Wave 0 (広域探索): 各テイクが独立シードで決定論生成されるため並列数に完全不変
                wave0_indices = list(range(0, min(split, args.count)))
                prep0, tasks0 = _prepare_batch(root, wave0_indices, 0, center)
                res0 = _run_tasks(pool, _eval_take_task, tasks0)
                candidates = _assemble_candidates(prep0, res0)

                # Wave 1 (近傍精密探索): Wave 0 最良解（同点は ID 昇順）を中心に決定論生成
                if split < args.count:
                    best_c = min(candidates, key=lambda c: (-_stage1_score(c), c["id"]))
                    best_vec = vector(best_c["parameters"])
                    wave1_indices = list(range(split, args.count))
                    prep1, tasks1 = _prepare_batch(root, wave1_indices, 1, best_vec)
                    res1 = _run_tasks(pool, _eval_take_task, tasks1)
                    candidates.extend(_assemble_candidates(prep1, res1))

                two_stage_report = None
                if two_stage:
                    promoted = _select_promoted(candidates, promote_top)
                    fine_tasks = []
                    fine_image_lists = []
                    for c in promoted:
                        fine_images = [
                            root / f"{c['id']}.{frame}.png" for frame in selected_frames
                        ]
                        fine_image_lists.append(fine_images)
                        fine_tasks.append(
                            (
                                str(root / c["previewScene"]),
                                bakes_str,
                                selected_frames,
                                [str(p) for p in fine_images],
                            )
                        )
                    fine_results = _run_tasks(pool, _eval_take_task, fine_tasks)
                    coarse_scores = []
                    fine_scores = []
                    for c, fine_images, (base_score, metrics, hashes) in zip(
                        promoted, fine_image_lists, fine_results, strict=True
                    ):
                        critic_bonus = (
                            round(
                                critic_predict(
                                    critic_weights, c["parameters"], scale=critic_weight
                                ),
                                6,
                            )
                            if critic_weights is not None
                            else 0.0
                        )
                        fine_score = base_score + critic_bonus
                        coarse_scores.append(c["coarseScore"])
                        fine_scores.append(fine_score)
                        require(
                            hashes == c["assets"],
                            "$.assets",
                            f"粗採点と精密採点で素材ハッシュが変化しました ({c['id']})。完了後に再実行してください",
                        )
                        c["stage"] = "fine"
                        c["score"] = fine_score
                        c["samples"] = metrics
                        c["images"] = [p.name for p in fine_images]
                        if critic_weights is not None:
                            c["baseScore"] = base_score
                            c["criticBonus"] = critic_bonus
                    promoted_ids = {c["id"] for c in promoted}
                    for c in candidates:
                        if c["id"] not in promoted_ids:
                            c["qualityRank"] = None
                            c["selectionRank"] = None
                    tau = kendall_tau_b(coarse_scores, fine_scores)
                    two_stage_report = {
                        "enabled": True,
                        "coarseResolution": list(coarse_resolution),
                        "fineResolution": list(PREVIEW_RESOLUTION),
                        "totalCandidates": len(candidates),
                        "promotedCount": len(promoted),
                        "promotedIds": [c["id"] for c in promoted],
                        "promotedKendallTau": tau,
                    }
                    top = shortlist(promoted)
                else:
                    top = shortlist(candidates)

                preview_tasks = [
                    (
                        str(root / c["previewScene"]),
                        bakes_str,
                        start,
                        end,
                        str(root / (c["id"] + ".mp4")),
                    )
                    for c in top
                ]
                preview_hashes = _run_tasks(pool, _render_preview_task, preview_tasks)
                for c, f_hashes in zip(top, preview_hashes, strict=True):
                    c["previewVideo"] = c["id"] + ".mp4"
                    c["frameSha256"] = f_hashes

            source.verify_assets()
            source_resolved = {
                (source.path.parent / name).resolve(): digest
                for name, digest in source.hashes.items()
            }
            for c in candidates:
                for name, recorded in c["assets"].items():
                    resolved = (root / name).resolve()
                    expected = source_resolved.get(resolved)
                    if expected is not None:
                        require(
                            recorded == expected,
                            "$.assets",
                            f"候補生成中に素材が変更されました ({c['id']}: {name})。完了後に再実行してください",
                        )
                    require(
                        sha(resolved) == recorded,
                        "$.assets",
                        f"公開前検証で素材ハッシュが一致しません ({c['id']}: {name})。完了後に再実行してください",
                    )
            require(
                renderer_version() == engine,
                "$.renderer",
                "候補生成中にエンジン実装が更新されました。完了後に再実行してください",
            )
            manifest = {
                "version": 1,
                "renderer": engine,
                "sourceScene": str(source.path),
                "sourceSceneSha256": source.scene_hash,
                "sourceAssets": dict(source.hashes),
                "shot": args.shot,
                "range": [start, end],
                "seed": args.seed,
                "previewResolution": list(PREVIEW_RESOLUTION),
                "productionResolution": [1920, 1080],
                "scoringFrames": selected_frames,
                "selectionPolicy": {
                    "searchMethod": "wave_parallel_v2",
                    "minimumNormalizedParameterDistance": 0.25,
                    "method": "数値評価の降順で、既に選んだ候補との距離を確保する。距離条件で4案が揃わない場合は評価順で補う。",
                },
                "preferencesSha256": fingerprint(pref),
                "parameterPrior": parameters(center),
                "candidates": candidates,
                "topFour": [c["id"] for c in top],
            }
            if critic_sha is not None:
                manifest["criticSha256"] = critic_sha
                manifest["criticWeight"] = critic_weight
            if two_stage_report is not None:
                manifest["twoStage"] = two_stage_report
            write_json(root / "manifest.json", manifest)
            (root / "comparison.html").write_text(comparison_html(manifest))
            os.rename(root, output)
    finally:
        _WORKER_RESOURCES.clear()
    summary = {
        "ok": True,
        "manifest": str(output / "manifest.json"),
        "comparison": str(output / "comparison.html"),
        "topFour": manifest["topFour"],
        "candidates": len(candidates),
        "workers": workers,
        "twoStage": two_stage,
    }
    if two_stage_report is not None:
        summary["promotedCount"] = two_stage_report["promotedCount"]
        summary["promotedKendallTau"] = two_stage_report["promotedKendallTau"]
    return summary


def load_candidate(path, identifier, *, top_only=False):
    manifest = read_json(path)
    require(isinstance(manifest, dict), "$.manifest", "テイクの形式が不正です")
    require(
        manifest.get("version") == 1 and manifest.get("renderer"),
        "$.manifest",
        "テイクの形式が不正です",
    )
    require(
        renderer_version() == manifest["renderer"],
        "$.renderer",
        "テイクを生成したエンジンと実装が一致しません",
    )
    choices = [c for c in manifest["candidates"] if c["id"] == identifier]
    require(len(choices) == 1, "$.candidate", "候補IDが一意に見つかりません")
    if top_only:
        require(
            identifier in manifest["topFour"],
            "$.candidate",
            "比較ページの4候補から指定してください",
        )
    candidate = choices[0]
    if "scoreFile" in candidate:
        require(
            sha(path.parent / candidate["scoreFile"]) == candidate["scoreSha256"],
            "$.candidate.scoreFile",
            "振付スコアのハッシュが一致しません",
        )
    for key in ("productionScene", "previewScene"):
        file = path.parent / candidate[key]
        require(
            sha(file) == candidate[key + "Sha256"],
            "$.candidate",
            "候補JSONのハッシュが一致しません",
        )
    if "coarseScene" in candidate:
        require(
            sha(path.parent / candidate["coarseScene"]) == candidate["coarseSceneSha256"],
            "$.candidate.coarseScene",
            "粗探索候補JSONのハッシュが一致しません",
        )
    for name, expected in candidate["assets"].items():
        require(
            sha(path.parent / name) == expected,
            "$.assets",
            "素材のハッシュが一致しません: " + name,
        )
    return manifest, candidate


def choose(args):
    manifest, candidate = load_candidate(
        args.manifest.resolve(), args.candidate, top_only=True
    )
    require(args.selected_by.strip(), "$.selectedBy", "選択した人の識別名が必要です")
    scene = read_json(args.manifest.parent / candidate["productionScene"])
    rebase_scene(scene, args.manifest.resolve().parent, args.out.resolve().parent)
    files = [args.out.resolve(), args.preferences.resolve()]
    inputs = {args.manifest.resolve(), Path(manifest["sourceScene"]).resolve()}
    advice = None
    if getattr(args, "advice", None):
        from take_advice import selection_reference
        advice = selection_reference(args.advice, args.manifest)
        inputs.add(args.advice.resolve())
    for take in manifest["candidates"]:
        if "scoreFile" in take:
            inputs.add((args.manifest.parent / take["scoreFile"]).resolve())
        if "coarseScene" in take:
            inputs.add((args.manifest.parent / take["coarseScene"]).resolve())
        inputs.update(
            (args.manifest.parent / take[k]).resolve()
            for k in ("productionScene", "previewScene")
        )
        inputs.update(
            (args.manifest.parent / name).resolve() for name in take["assets"]
        )
    inputs.update(
        (Path(manifest["sourceScene"]).parent / name).resolve()
        for name in manifest["sourceAssets"]
    )
    require(
        len(set(files)) == 2 and not inputs.intersection(files),
        "$.out",
        "入力と出力、出力同士が重複しています",
    )
    # 同時に異なる選択を記録しても、過去ログを失わないよう保存まで直列化する。
    args.preferences.parent.mkdir(parents=True, exist_ok=True)
    lock = args.preferences.parent / ("." + args.preferences.name + ".lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        profile, _ = preferences(args.preferences)
        mean = np.mean(
            [
                vector(c["parameters"])
                for c in manifest["candidates"]
                if c["id"] in manifest["topFour"]
            ],
            axis=0,
        )
        event = {
            "source": "human",
            "selectedBy": args.selected_by,
            "manifestSha256": sha(args.manifest),
            "candidate": candidate["id"],
            "sceneSha256": candidate["productionSceneSha256"],
            "selectedParameters": vector(candidate["parameters"]).tolist(),
            "comparisonMean": mean.tolist(),
            "comparedCandidates": [
                {"id": c["id"], "parameters": c["parameters"], "score": c["score"]}
                for c in manifest["candidates"]
                if c["id"] in manifest["topFour"]
            ],
        }
        if advice is not None:
            event["vlmAdvice"] = advice
        event["id"] = fingerprint(event)
        if event["id"] not in {e["id"] for e in profile["selections"]}:
            profile["selections"].append(event)
        with staged_outputs(files) as (scene_path, profile_path):
            write_json(scene_path, scene)
            write_json(profile_path, profile)
    finally:
        os.close(fd)
    return {
        "ok": True,
        "scene": str(args.out),
        "preferences": str(args.preferences),
        "selection": event["id"],
        "candidate": candidate["id"],
    }


def reproduce(args):
    manifest, candidate = load_candidate(
        args.manifest.resolve(), args.candidate, top_only=True
    )
    output = args.out_dir.resolve()
    require(
        not output.exists(), "$.outDir", "再生成先は新しいフォルダを指定してください"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".reproduce-", dir=output.parent) as folder:
        root = Path(folder)
        scene = Scene(
            args.manifest.parent / candidate["previewScene"], bakes=args.bakes
        )
        ensure_bakes(scene)
        paths = [root / f"{candidate['id']}.{f}.png" for f in manifest["scoringFrames"]]
        _, measured = scores(scene, manifest["scoringFrames"], paths)
        require(
            [m["rgbSha256"] for m in measured]
            == [m["rgbSha256"] for m in candidate["samples"]],
            "$.rgbSha256",
            "静止画の再生成ハッシュが一致しません",
        )
        actual = render_preview(
            scene, *manifest["range"], root / (candidate["id"] + ".mp4")
        )
        require(
            actual == candidate["frameSha256"],
            "$.rgbSha256",
            "全フレームの再生成ハッシュが一致しません",
        )
        scene.verify_assets()
        require(
            renderer_version() == manifest["renderer"],
            "$.renderer",
            "再生成中にエンジン実装が更新されました",
        )
        report = {
            "ok": True,
            "candidate": candidate["id"],
            "frames": len(actual),
            "rgbSha256": fingerprint(actual),
        }
        write_json(root / "reproduction.json", report)
        os.rename(root, output)
    return report


def configure_parser(parser):
    commands = parser.add_subparsers(dest="direct_command", required=True)
    p = commands.add_parser("propose", help="演出候補を数値探索し上位4案を仮描画（最大1024候補・並列/2段階探索・審美クリティック対応）")
    p.add_argument("input", type=Path)
    p.add_argument("--shot", type=int, default=0)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1, help="並列ワーカープロセス数 (1〜64、既定 1)")
    p.add_argument("--two-stage", action="store_true", help="低解像度粗探索(既定384x216)→上位540p精密採点の2段階探索を有効化")
    p.add_argument("--coarse-resolution", help="2段階探索時の粗探索解像度 WxH (16:9±2%の偶数、既定 384x216)")
    p.add_argument("--promote-top", type=int, help="2段階探索時に540p精密採点へ昇格する候補数 (4〜count)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--preferences", type=Path)
    p.add_argument("--critic", type=Path, help="Bradley-Terry 校正済み審美クリティックJSON")
    p.add_argument("--critic-weight", type=float, default=0.6)
    p.add_argument("--bakes", type=Path)
    p = commands.add_parser("fit-critic", help="人間選択ログ・VLMペア投票からBradley-Terry審美クリティックを校正")
    p.add_argument("--preferences", type=Path)
    p.add_argument("--advice", action="append", type=Path, help="take_advice の advice.json（複数可）")
    p.add_argument("--manifest", action="append", type=Path, help="各 --advice に対応する manifest.json")
    p.add_argument("--l2", type=float, default=0.5)
    p.add_argument("--human-weight", type=float, default=1.0)
    p.add_argument("--advice-weight", type=float, default=0.35)
    p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("extract-style", help="シーンJSONまたはリファレンスMV動画からショット統計プロファイルを抽出")
    p.add_argument("input", type=Path)
    p.add_argument("--sample-fps", type=float, default=6.0)
    p.add_argument("--cut-threshold", type=float, default=0.22)
    p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("critique", help="対象シーン/動画をリファレンスMVスタイル統計で採点・改善提案（--critic指定時はモデル要約も併記）")
    p.add_argument("input", type=Path)
    p.add_argument("--reference-style", type=Path, required=True)
    p.add_argument("--critic", type=Path)
    p.add_argument("--sample-fps", type=float, default=6.0)
    p.add_argument("--cut-threshold", type=float, default=0.22)
    p = commands.add_parser("advise", help="上位候補のVLM比較画像を作り、ペア投票を集計")
    p.add_argument("manifest", type=Path)
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--ballot", type=Path)
    inputs.add_argument("--judge", help="画像パスを標準入力JSONで受けるVLM実行ファイル")
    p.add_argument("--model", help="助言ログに記録するVLM名")
    p.add_argument("--out-dir", type=Path, required=True)
    p = commands.add_parser("choose", help="人の選択を記録し1080p台本を保存")
    p.add_argument("manifest", type=Path)
    p.add_argument("--candidate", required=True)
    p.add_argument("--selected-by", required=True)
    p.add_argument("--advice", type=Path, help="選択時に参照したVLMのadvice.json")
    p.add_argument("--preferences", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("reproduce", help="ハッシュを照合して過去テイクを再生成")
    p.add_argument("manifest", type=Path)
    p.add_argument("--candidate", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bakes", type=Path)
    p = commands.add_parser("arrange", help="Song Structure IR から全曲のカット割り・カメラを自動編成し scene.json を出力")
    p.add_argument("input", type=Path, help="ベースとなる単一シーン JSON")
    p.add_argument("--song-ir", type=Path, required=True, help="cpu-render song analyze で生成した Song Structure IR JSON")
    p.add_argument("--out", type=Path, required=True, help="新規出力 scene.json のパス")
    p.add_argument("--shot-list-out", type=Path, help="中間 Shot List IR JSON の保存先（任意）")
    p.add_argument("--subject", help="主被写体ノード名（省略時の優先順位: 先頭ショットの最初の被写体 → 最初のモデルノード → 最初のノード）")
    p.add_argument("--style", type=Path, help="リファレンス MV スタイルプロファイル JSON（任意）")
    p.add_argument("--critic", type=Path, help="Bradley-Terry 審美クリティック JSON（任意）")
    p.add_argument("--seed", type=int, default=0, help="決定論乱数シード（既定 0）")
    p.add_argument("--min-shot-sec", type=float, default=1.2, help="最短ショット尺 [秒]（既定 1.2）")
    p.add_argument("--sync-frames", action="store_true", help="出力 scene.json の frames を Song Structure IR に同期する")
    return parser


def run(args):
    cmd = args.direct_command
    if cmd == "advise":
        from take_advice import advise

        action = advise
    elif cmd == "arrange":
        from auto_director import arrange_command

        action = arrange_command
    elif cmd in ("fit-critic", "extract-style", "critique"):
        from aesthetic_critic import cmd_critique, cmd_extract_style, cmd_fit_critic

        action = {
            "fit-critic": cmd_fit_critic,
            "extract-style": cmd_extract_style,
            "critique": cmd_critique,
        }[cmd]
    else:
        action = {
            "propose": propose,
            "choose": choose,
            "reproduce": reproduce,
        }[cmd]
    print(json.dumps(action(args), ensure_ascii=False, allow_nan=False))
    return 0


def main(argv=None):
    parser = configure_parser(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        print(
            json.dumps(
                {"ok": False, "path": getattr(exc, "path", "$"), "error": str(exc)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    sys.exit(main())
