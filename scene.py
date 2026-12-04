"""JSONシーンを検査し、任意のコマまたは動画を自作エンジンで描く。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from queue import Queue
import sqlite3
import subprocess
import sys
import threading

import numpy as np
from jsonschema import Draft202012Validator
from PIL import Image

from animation import Animation, Track
from frame_cache import FrameCache
from gltf import Model, local_matrix
from motion import BONES, BVH, Retarget
from render import material, save_png
from scene_draw import Batch, camera_matrix, draw_scene, place, place_many, shape
from scene_io import SceneError, location, read_json, require
from scene_output import staged_outputs
from sequence import Sequence
from volume import validate_volume


class Values:
    def __init__(self, spec, defaults, path, frames):
        self.fixed = {}
        self.tracks = {}
        for key, default in defaults.items():
            value = spec.get(key, default)
            if isinstance(value, dict):
                keys = value["keys"]
                frames_in = [k["frame"] for k in keys]
                require(
                    max(frames_in) < frames,
                    path + "." + key,
                    "キーがシーンの範囲外です",
                )
                try:
                    self.tracks[key] = Track(
                        frames_in,
                        [k["value"] for k in keys],
                        value.get("interpolation", "LINEAR"),
                        key == "rotation",
                    )
                except ValueError as e:
                    raise SceneError(path + "." + key, str(e)) from e
            else:
                a = np.asarray(value, dtype=float)
                require(np.isfinite(a).all(), path + "." + key, "有限値が必要です")
                if key == "rotation":
                    require(np.linalg.norm(a) > 1e-10, path + "." + key, "ゼロ回転です")
                    a = a / np.linalg.norm(a)
                self.fixed[key] = a
        self.scalars = {k for k, v in defaults.items() if np.isscalar(v)}

    def at(self, frame):
        values = self.fixed | {k: t.at(frame) for k, t in self.tracks.items()}
        return {
            k: float(np.asarray(v).item()) if k in self.scalars else v
            for k, v in values.items()
        }


class MotionClip:
    def __init__(self, model, spec, bvh):
        self.bvh = bvh
        self.first = spec.get("firstFrame", 1) - 1
        self.last = spec.get("lastFrame", len(bvh.frames)) - 1
        ref = spec.get("referenceFrame", 1) - 1
        if not 0 <= self.first <= self.last < len(bvh.frames) or not 0 <= ref < len(
            bvh.frames
        ):
            raise ValueError("BVHの参照区間または基準フレームが範囲外です")
        self.mapping = spec.get("mapping", BONES)
        required = {"hips", "leftUpperLeg", "rightUpperLeg", "leftLowerLeg", "leftFoot"}
        if not required <= self.mapping.keys() or len(
            set(self.mapping.values())
        ) != len(self.mapping):
            raise ValueError(
                "腰・左右のもも・左すね・左足を含む一対一のボーン対応が必要です"
            )
        self.rig = Retarget(model, bvh.pose(ref), self.mapping)
        self.origin = bvh.pose(self.first)[self.mapping["hips"]][:3, 3]
        self.ground = spec.get("ground", True)
        self.feet = [v for k, v in self.mapping.items() if k.endswith(("Foot", "Toes"))]
        self.floor = None

    def at(self, t, loop):
        index = t / self.bvh.step
        if loop:
            index %= self.last - self.first + 1
        source = self.bvh.pose(min(self.last, self.first + index))
        worlds = self.rig.pose(source, self.origin)
        lift = 0.0
        if self.ground:
            if self.floor is None:
                samples = (self.bvh.pose(i) for i in range(self.first, self.last + 1))
                self.floor = min(p[n][1, 3] for p in samples for n in self.feet)
            lift = max(
                0.0,
                (min(source[n][1, 3] for n in self.feet) - self.floor) * self.rig.scale
                - 0.015,
            )
        return worlds, lift


class Scene:
    def __init__(self, path, source=None):
        self.path = path.resolve()
        source = path.read_bytes() if source is None else source
        self.scene_hash = hashlib.sha256(source).hexdigest()
        self.doc = doc = read_json(path, source)
        schema = read_json(Path(__file__).with_name("scene.schema.json"))
        error = next(Draft202012Validator(schema).iter_errors(doc), None)
        if error:
            raise SceneError(error.json_path, error.message)
        self.frames, self.fps = doc["frames"], doc["fps"]
        self.w, self.h = doc["resolution"]
        self.samples = doc.get("samples", 1)
        require(
            not (self.w % 2 or self.h % 2)
            and max(self.w, self.h) * self.samples <= 16384,
            "$.resolution",
            "偶数解像度かつサブサンプル各辺16384以下が必要です",
        )
        if "volume" in doc:
            validate_volume(doc["volume"])
        self.nodes = doc["nodes"]
        self.shots = doc["shots"]
        self.hashes = {}
        self.models = {}
        self.node_models = {}
        self.mats = {}
        self.static = {}
        self.clips = {}
        self.transforms = {}
        self.shapes = {}
        self._static_shapes = {}
        self._lock = threading.RLock()
        self.order = []
        seen = set()

        def visit(k, chain):
            if k in seen:
                return
            path = f"$.nodes.{k}.parent"
            require(k not in chain, path, "親子関係が循環しています")
            parent = self.nodes[k].get("parent")
            if parent is not None:
                require(parent in self.nodes, path, "親ノードが見つかりません")
                visit(parent, chain | {k})
            seen.add(k)
            self.order.append(k)

        for k in self.nodes:
            visit(k, set())
        bvh_cache = {}
        anim_cache = {}
        for key in self.order:
            n = self.nodes[key]
            p = f"$.nodes.{key}"
            self.transforms[key] = Values(
                n,
                {
                    "translation": [0, 0, 0],
                    "rotation": [0, 0, 0, 1],
                    "scale": [1, 1, 1],
                },
                p,
                self.frames,
            )
            require(
                not ("shape" in n and "model" in n), p, "形状とモデルはどちらか一つです"
            )
            require(
                "shape" in n or not {"color", "emission", "alpha"}.intersection(n),
                p,
                "材質指定にはshapeが必要です",
            )
            if "visible" in n:
                a, b = n["visible"]
                require(a < b <= self.frames, p + ".visible", "表示区間が範囲外です")
            if "shape" in n:
                self.shapes[key] = shape(
                    n["shape"],
                    n.get("color", [0.6] * 3),
                    n.get("emission", [0] * 3),
                    n.get("alpha", 1),
                )
            if "model" in n:
                asset = self.asset(n["model"], p + ".model")
                if asset not in self.models:
                    with location(p + ".model"):
                        self.models[asset] = Model(asset)
                require(
                    self.models[asset].source_hash == self.hashes[n["model"]],
                    p + ".model",
                    "読み込み中に素材が更新されました",
                )
                self.node_models[key] = self.models[asset]
            last = 0
            for i, spec in enumerate(n.get("clips", [])):
                cp = f"{p}.clips[{i}]"
                a, b = spec["start"], spec["end"]
                require(
                    last <= a < b <= self.frames,
                    cp,
                    "クリップは範囲内の重ならない昇順区間で指定します",
                )
                last = b
                require(key in self.node_models, cp, "クリップにはモデルが必要です")
                model = self.node_models[key]
                with location(cp):
                    if "gltf" in spec:
                        pair = model, spec["gltf"]
                        if pair not in anim_cache:
                            anim_cache[pair] = Animation(*pair)
                        clip = anim_cache[pair]
                        require(
                            spec.get("offsetSeconds", 0) <= clip.duration,
                            cp,
                            "開始秒がクリップ終端を超えています",
                        )
                    else:
                        pair = (
                            self.asset(spec["bvh"], cp + ".bvh"),
                            spec.get("positionMode", "absolute"),
                        )
                        if pair not in bvh_cache:
                            bvh_cache[pair] = BVH(*pair)
                        require(
                            bvh_cache[pair].source_hash == self.hashes[spec["bvh"]],
                            cp + ".bvh",
                            "読み込み中に素材が更新されました",
                        )
                        clip = MotionClip(model, spec, bvh_cache[pair])
                self.clips.setdefault(key, []).append((spec, clip))
        self.cameras = {}
        for k, c in doc["cameras"].items():
            p = f"$.cameras.{k}"
            node = c.get("targetNode")
            require(
                node is None or node in self.nodes,
                p + ".targetNode",
                "参照ノードが存在しません",
            )
            require(
                c.get("far", 100) > c.get("near", 0.02),
                p,
                "farはnearより大きくしてください",
            )
            if "targetBone" in c:
                model = self.node_models.get(node)
                require(
                    model is not None and c["targetBone"] in self.bones(model),
                    p + ".targetBone",
                    "VRMヒューマノイドボーンが存在しません",
                )
            self.cameras[k] = Values(
                c,
                {
                    "eye": [0, 1, 4],
                    "target": [0, 0, 0] if node is not None else [0, 1, 0],
                    "fov": 40,
                },
                p,
                self.frames,
            )
        starts = [s["start"] for s in self.shots]
        require(
            starts[0] == 0
            and starts == sorted(set(starts))
            and starts[-1] < self.frames,
            "$.shots",
            "ショットは0から始まる範囲内の昇順です",
        )
        for i, s in enumerate(self.shots):
            require(
                s["camera"] in self.cameras,
                f"$.shots[{i}].camera",
                "カメラが存在しません",
            )
            require(
                set(s.get("subjects", [])) <= self.nodes.keys(),
                f"$.shots[{i}].subjects",
                "被写体が存在しません",
            )
        self.environment = Values(
            doc, {"background": [0.038, 0.054, 0.082]}, "$", self.frames
        )
        self.light = Values(
            doc.get("light", {}),
            {
                "direction": [-0.38, 0.6, 0.704],
                "color": [1, 1, 1],
                "ambient": 0.45,
                "diffuse": 0.55,
            },
            "$.light",
            self.frames,
        )
        self.audio = None
        if "audio" in doc:
            self.audio = self.asset(doc["audio"]["file"], "$.audio.file")
            with location("$.audio.file"):
                probe = subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "a:0",
                        "-show_entries",
                        "stream=index:format=duration",
                        "-of",
                        "json",
                        str(self.audio),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                data = json.loads(probe.stdout)
                require(
                    data["streams"]
                    and float(data["format"]["duration"])
                    > doc["audio"].get("offsetSeconds", 0),
                    "$.audio.file",
                    "使用できる音声区間がありません",
                )

    def audio_args(self):
        if not self.audio:
            return []
        audio = self.doc["audio"]
        return [
            "-ss",
            str(audio.get("offsetSeconds", 0)),
            "-i",
            str(self.audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-af",
            f"volume={audio.get('volume', 1)},apad",
            "-c:a",
            "aac",
            "-t",
            f"{self.frames / self.fps:.12f}",
        ]

    @staticmethod
    def bones(model):
        return (
            model.doc.get("extensions", {})
            .get("VRMC_vrm", {})
            .get("humanoid", {})
            .get("humanBones", {})
        )

    def asset(self, name, path):
        asset = (self.path.parent / name).resolve()
        require(asset.is_file(), path, f"ファイルが見つかりません: {name}")
        if name not in self.hashes:
            with asset.open("rb") as f:
                self.hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
        return asset

    def verify_assets(self):
        require(
            hashlib.sha256(self.path.read_bytes()).hexdigest() == self.scene_hash,
            "$",
            "描画中にシーンが更新されました",
        )
        for name, expected in self.hashes.items():
            with (self.path.parent / name).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            require(
                actual == expected, "$.assets", f"描画中に素材が更新されました: {name}"
            )

    def prepare_parallel(self):
        for model in self.models.values():
            if not model.images and model.doc.get("images"):
                model.preload_images()
            if getattr(model, "_use_fast_path", False):
                cache = model._ensure_prim_cache()
                for item in cache:
                    mid = item["mat_id"]
                    key = model, mid
                    if key not in self.mats:
                        self.mats[key] = material(
                            model,
                            model.doc["materials"][mid] if mid is not None else {},
                            allow_blend=True,
                        )
        for key, clips in self.clips.items():
            for _, clip in clips:
                if hasattr(clip, "ground") and clip.ground and clip.floor is None:
                    samples = (
                        clip.bvh.pose(i) for i in range(clip.first, clip.last + 1)
                    )
                    clip.floor = min(p[n][1, 3] for p in samples for n in clip.feet)
        for key, model in self.node_models.items():
            if key not in self.clips and model not in self.static:
                self.static[model] = list(self.geometry(model))
        if self.shapes:
            _, _, _, transforms, _, _, _, _ = self.frame_inputs(0)
            for key in self.shapes:
                if key not in self._static_shapes and self._is_transform_static(key):
                    self._static_shapes[key] = place(
                        self.shapes[key], transforms[key], key
                    )

    def geometry(self, model, worlds=None, morphs=None):
        if not model.images and model.doc.get("images"):
            with self._lock:
                if not model.images:
                    model.preload_images()
        for pos, normal, uv, color, ids, mid, _, mirror in model.primitives(
            worlds, morphs
        ):
            key = model, mid
            mat = self.mats.get(key)
            if mat is None:
                with self._lock:
                    mat = self.mats.get(key)
                    if mat is None:
                        mat = material(
                            model,
                            model.doc["materials"][mid] if mid is not None else {},
                            allow_blend=True,
                        )
                        self.mats[key] = mat
            yield Batch(pos, normal, uv, color, ids, mat, mirror, "")

    def actor(self, key, active):
        model = self.node_models[key]
        if active is not None:
            clip_index, time = active
            spec, clip = self.clips[key][clip_index]
            if isinstance(clip, Animation):
                time += spec.get("offsetSeconds", 0)
                if spec.get("loop") and clip.duration > 0:
                    time %= clip.duration
                worlds, weights = clip.at(time)
                return list(self.geometry(model, worlds, weights)), worlds, 0.0
            worlds, lift = clip.at(time, spec.get("loop", False))
            batches = list(self.geometry(model, worlds))
            offset = (
                lift - min(b.pos[:, 1].min() for b in batches) if clip.ground else 0.0
            )
            return batches, worlds, offset
        if model not in self.static:
            self.static[model] = list(self.geometry(model))
        return self.static[model], model.world, 0.0

    def frame_inputs(self, frame):
        require(0 <= frame < self.frames, "$.frame", "フレームが範囲外です")
        index = int(
            np.searchsorted([s["start"] for s in self.shots], frame, side="right") - 1
        )
        shot = self.shots[index]
        cam = self.doc["cameras"][shot["camera"]]
        transforms = {}
        visible = {}
        active = {}
        for key in self.order:
            n = self.nodes[key]
            p = n.get("parent")
            world = local_matrix(self.transforms[key].at(frame))
            if p is not None:
                world = transforms[p] @ world
            transforms[key] = world
            a, b = n.get("visible", (0, self.frames))
            visible[key] = (p is None or visible[p]) and a <= frame < b
            active[key] = next(
                (
                    (j, (frame - spec["start"]) / self.fps * spec.get("speed", 1))
                    for j, (spec, _) in enumerate(self.clips.get(key, []))
                    if spec["start"] <= frame < spec["end"]
                ),
                None,
            )
        camera = cam | self.cameras[shot["camera"]].at(frame)
        light = self.light.at(frame)
        if "volume" in self.doc:
            light["volume"] = self.doc["volume"]
        if "shadowBounds" in shot:
            light["shadowBounds"] = shot["shadowBounds"]
        light["shadowMap"] = self.doc.get("light", {}).get("shadowMap", 0)
        return (
            index,
            shot,
            camera,
            transforms,
            visible,
            active,
            light,
            self.environment.at(frame)["background"],
        )

    def _is_transform_static(self, key):
        cur = key
        while cur is not None:
            if self.transforms[cur].tracks:
                return False
            cur = self.nodes[cur].get("parent")
        return True

    def frame(self, frame):
        index, shot, cam, transforms, visible, active, light, background = (
            self.frame_inputs(frame)
        )
        batches = []
        anchor = None
        target_node = cam.get("targetNode")
        for key, world in transforms.items():
            if key == target_node:
                anchor = world
            if not visible[key] and key != target_node:
                continue
            if key in self.node_models:
                with location(f"$.nodes.{key}@{frame}"):
                    geometry, pose, offset = self.actor(key, active[key])
                    placement = world.copy()
                    placement[:3, 3] += world[:3, 1] * offset
                    if key == target_node and "targetBone" in cam:
                        joint = self.bones(self.node_models[key])[cam["targetBone"]][
                            "node"
                        ]
                        anchor = placement @ pose[joint]
                    if visible[key]:
                        batches.extend(place_many(geometry, placement, key))
            elif key in self.shapes and visible[key]:
                cached = self._static_shapes.get(key)
                if cached is not None:
                    batches.append(cached)
                else:
                    placed = place(self.shapes[key], world, key)
                    if self._is_transform_static(key):
                        self._static_shapes[key] = placed
                    batches.append(placed)
        target = cam["target"]
        if anchor is not None:
            # targetはワールド軸のオフセット。ボーンの回転で構図を振り回さない。
            target = anchor[:3, 3] + target
        with location(f"$.cameras.{shot['camera']}@{frame}"):
            mvp = camera_matrix(
                cam["eye"],
                target,
                cam["fov"],
                self.w / self.h,
                cam.get("near", 0.02),
                cam.get("far", 100),
            )
        subjects = set(shot.get("subjects", []))
        for k in self.order:
            if self.nodes[k].get("parent") in subjects:
                subjects.add(k)
        with location(f"$.light@{frame}"):
            rgb, seen = draw_scene(
                batches,
                mvp,
                self.w,
                self.h,
                self.samples,
                background,
                light,
                subjects,
            )
        for k in reversed(self.order):
            if k in seen and "parent" in self.nodes[k]:
                seen.add(self.nodes[k]["parent"])
        missing = set(shot.get("subjects", [])) - seen
        require(
            not missing,
            f"$.shots[{index}].subjects@{frame}",
            f"画面に見えない被写体: {sorted(missing)}",
        )
        return rgb


def open_project(path):
    source = path.read_bytes()
    doc = read_json(path, source)
    if isinstance(doc, dict) and "sequence" in doc:
        return Sequence(path, doc, source, Scene)
    return Scene(path, source)


def render(scene, out, get_frame=None):
    parallel_ok = (
        (get_frame is None or get_frame == getattr(scene, "frame", None))
        and hasattr(scene, "prepare_parallel")
        and scene.frames >= 8
    )
    get_frame = scene.frame if get_frame is None else get_frame
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{scene.w}x{scene.h}",
        "-framerate",
        str(scene.fps),
        "-i",
        "pipe:0",
    ]
    args += scene.audio_args()
    args += [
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
    ]
    hashes = []
    if parallel_ok:
        scene.prepare_parallel()
    with subprocess.Popen([*args, str(out)], stdin=subprocess.PIPE) as encoder:
        write_queue = Queue(maxsize=8)
        write_err = []

        def writer():
            try:
                while True:
                    rgb = write_queue.get()
                    if rgb is None:
                        break
                    hashes.append(hashlib.sha256(rgb).hexdigest())
                    encoder.stdin.write(rgb.tobytes())
            except BaseException as exc:
                write_err.append(exc)

        wt = threading.Thread(target=writer, daemon=True)
        wt.start()
        try:
            if parallel_ok:
                workers = min(4, scene.frames)
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    pending = []
                    for f in range(scene.frames):
                        pending.append(pool.submit(get_frame, f))
                        if len(pending) >= workers * 2:
                            if write_err:
                                raise write_err[0]
                            write_queue.put(pending.pop(0).result())
                    for fut in pending:
                        if write_err:
                            raise write_err[0]
                        write_queue.put(fut.result())
            else:
                for f in range(scene.frames):
                    if write_err:
                        raise write_err[0]
                    write_queue.put(get_frame(f))
        finally:
            if write_err:
                while not write_queue.empty():
                    try:
                        write_queue.get_nowait()
                    except Exception:
                        break
            if wt.is_alive():
                write_queue.put(None)
                wt.join()
            encoder.stdin.close()
        if write_err:
            raise write_err[0]
        if encoder.wait():
            raise ValueError("MP4のエンコードに失敗しました")
    return hashes


def frame_digest(hex_values):
    digest = hashlib.sha256()
    for value in hex_values:
        digest.update(bytes.fromhex(value))
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ["check", "frame", "render", "plan"]:
        p = subs.add_parser(name)
        p.add_argument("scene", type=Path)
        p.add_argument(
            "--cache",
            type=Path,
            required=name == "plan",
            help="再利用するフレームデータベース",
        )
        if name in ("frame", "render"):
            p.add_argument("--out", required=True, type=Path)
        if name == "frame":
            p.add_argument("--frame", type=int, required=True)
        if name == "render":
            p.add_argument("--manifest", type=Path)
    inspect = subs.add_parser("inspect")
    inspect.add_argument("asset", type=Path)
    args = parser.parse_args()
    if args.command == "inspect":
        with location("$.asset"):
            if args.asset.suffix.lower() == ".bvh":
                bvh = BVH(args.asset)
                details = {
                    "frames": len(bvh.frames),
                    "fps": 1 / bvh.step,
                    "joints": [j[1] for j in bvh.joints],
                }
            else:
                model = Model(args.asset)
                details = {
                    "animations": [
                        a.get("name") for a in model.doc.get("animations", [])
                    ],
                    "nodes": [model.doc["nodes"][i].get("name") for i in model.world],
                    "humanoid": list(Scene.bones(model)),
                }
        print(json.dumps({"ok": True, **details}, ensure_ascii=False))
        return
    scene = open_project(args.scene)
    info = {
        "ok": True,
        "frames": scene.frames,
        "fps": scene.fps,
        "resolution": [scene.w, scene.h],
        "shots": scene.shots,
    }
    if args.cache:
        forbidden = {
            scene.path,
            *[(scene.path.parent / n).resolve() for n in scene.hashes],
        }
        forbidden.update(
            p.resolve()
            for p in [getattr(args, "out", None), getattr(args, "manifest", None)]
            if p
        )
        require(
            args.cache.resolve() not in forbidden,
            "$.cache",
            "キャッシュと入力または出力が重複しています",
        )
    cache_context = (
        FrameCache(args.cache, scene, readonly=args.command == "plan")
        if args.cache
        else nullcontext(None)
    )
    with cache_context as cache:
        get_frame = cache.fetch if cache else scene.frame
        if args.command == "plan":
            for f in range(scene.frames):
                cache.fetch(f)
        elif args.command == "check":
            if (
                not cache
                and hasattr(scene, "prepare_parallel")
                and scene.frames >= 8
            ):
                scene.prepare_parallel()
                workers = min(4, scene.frames)

                def frame_hash(idx):
                    return hashlib.sha256(scene.frame(idx)).hexdigest()

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    pending = []
                    digests = []
                    for f in range(scene.frames):
                        pending.append(pool.submit(frame_hash, f))
                        if len(pending) >= workers * 2:
                            digests.append(pending.pop(0).result())
                    for fut in pending:
                        digests.append(fut.result())
                info["frames_sha256"] = frame_digest(digests)
            else:
                info["frames_sha256"] = frame_digest(
                    hashlib.sha256(get_frame(f)).hexdigest()
                    for f in range(scene.frames)
                )
        else:
            out = args.out.resolve()
            manifest = getattr(args, "manifest", None)
            protected = {
                scene.path,
                *[(scene.path.parent / n).resolve() for n in scene.hashes],
            }
            require(
                out not in protected
                and (not manifest or manifest.resolve() not in protected | {out}),
                "$.out",
                "入力・出力パスが衝突しています",
            )
            require(
                out.suffix.lower() == (".png" if args.command == "frame" else ".mp4"),
                "$.out",
                "出力拡張子が不正です",
            )
            if manifest:
                require(
                    manifest.suffix.lower() == ".json",
                    "$.manifest",
                    "マニフェストはJSONファイルです",
                )
            with staged_outputs([out, manifest] if manifest else [out]) as staged:
                if args.command == "frame":
                    rgb = get_frame(args.frame)
                    scene.verify_assets()
                    save_png(staged[0], rgb)
                    info.update(
                        frame=args.frame, rgb_sha256=hashlib.sha256(rgb).hexdigest()
                    )
                else:
                    hashes = render(scene, staged[0], get_frame)
                    info["frames_sha256"] = frame_digest(hashes)
                    scene.verify_assets()
                    if manifest:
                        with staged[0].open("rb") as stream:
                            movie_hash = hashlib.file_digest(
                                stream, "sha256"
                            ).hexdigest()
                        report = {
                            **info,
                            "scene_sha256": scene.scene_hash,
                            "mp4_sha256": movie_hash,
                            "assets": scene.hashes,
                            "rgb_sha256": hashes,
                        }
                        staged[1].write_text(
                            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
                        )
        if args.command in ("check", "plan"):
            scene.verify_assets()
        if cache:
            info["cache"] = cache.stats()
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        sqlite3.Error,
    ) as exc:
        print(
            json.dumps(
                {"ok": False, "path": getattr(exc, "path", "$"), "error": str(exc)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        sys.exit(2)
