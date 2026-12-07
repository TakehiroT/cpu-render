"""JSONシーンを検査し、任意のコマまたは動画を自作エンジンで描く。"""

import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path
from queue import Full, Queue

import numpy as np
from scene_io import scene_validator

from animation import Animation, Track, unit
from expression import ExpressionSet, shade
from frame_cache import FrameCache
from gltf import Model, local_matrix
from ibl import Environment, direct_lut
from lighting import MAX_LIGHTS, build_auto_rim_light, validate_auto_rim
from lighting import defaults as light_defaults
from lighting import fixed as light_fixed
from lighting import validate_lights
from motion import BONES, BVH, HumanoidAnimation, Retarget, humanoid_mapping
from post import PostStack
from reflection import validate_reflectors
import mtoon
from render import material, save_png
from scene_draw import Batch, material_uv_batches, camera_matrix, draw_scene, place, place_many, shape, shape_material
from scene_io import SceneError, location, read_json, require
from scene_output import staged_outputs
from sequence import Sequence
from spring_bone import Bake, bake_key
from spring_bone import definition as spring_definition
from spring_bone import options as spring_options
import camera_motion
from timeline import BeatGrid, Timeline
from volume import validate_volume


class Values:
    def __init__(self, spec, defaults, path, frames, *, quaternion_field=None):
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
                        key == quaternion_field,
                    )
                except ValueError as e:
                    raise SceneError(path + "." + key, str(e)) from e
            else:
                a = np.asarray(value, dtype=float)
                require(np.isfinite(a).all(), path + "." + key, "有限値が必要です")
                if key == quaternion_field:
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
        generic = "preset" in spec or isinstance(bvh, HumanoidAnimation)
        reference = bvh.bind_pose() if generic and "referenceFrame" not in spec else bvh.pose(ref)
        self.mapping = spec.get("mapping")
        if self.mapping is None:
            names = bvh.mapping_names if isinstance(bvh, HumanoidAnimation) else reference
            self.mapping = humanoid_mapping(names, Scene.bones(model), spec.get("preset", "auto")) if generic else BONES
        if set(self.mapping) - Scene.bones(model).keys() or set(self.mapping.values()) - reference.keys():
            raise ValueError("mapping にモデルまたはモーションに存在しないボーンがあります")
        required = {"hips", "leftUpperLeg", "rightUpperLeg", "leftLowerLeg", "leftFoot"}
        if not required <= self.mapping.keys() or len(
            set(self.mapping.values())
        ) != len(self.mapping):
            raise ValueError(
                "腰・左右のもも・左すね・左足を含む一対一のボーン対応が必要です"
            )
        if isinstance(bvh, HumanoidAnimation):
            bvh.validate_mapping(self.mapping)
        self.mirror = bool(spec.get("mirror", False))
        self.rig = Retarget(
            model, reference, self.mapping, normalized=generic, mirror=self.mirror
        )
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
    def __init__(self, path, source=None, bakes=None, *, resources=None, profile=None):
        self.resources = resources
        self.path = path.resolve()
        self.bakes = (
            self.path.parent / ".cpu-render" / "bakes" if bakes is None else bakes
        )
        source = path.read_bytes() if source is None else source
        self.scene_hash = hashlib.sha256(source).hexdigest()
        from look_presets import apply_look
        self.hashes = {}
        self.look_files = []
        doc = read_json(path, source)
        self.doc = doc = apply_look(self, doc) if isinstance(doc, dict) else doc
        validator = scene_validator()
        error = next(validator.iter_errors(doc), None)
        if error:
            raise SceneError(error.json_path, error.message)
        from profiles import settings
        self.profile = settings(doc, profile)
        if self.profile is not None:
            for kind in ("captions", "lyrics"):
                if kind in doc:
                    style = doc[kind].setdefault("style", {})
                    if "textArea" in self.profile:
                        style["safe"] = self.profile["textArea"]
                    if "textPosition" in self.profile:
                        style["position"] = self.profile["textPosition"]
        self.frames, self.fps = doc["frames"], doc["fps"]
        self.w, self.h = self.profile["resolution"] if self.profile else doc["resolution"]
        self.samples = doc.get("samples", 1)
        self.pixel_shading = doc.get("shading", "sample") == "pixel"
        require(
            not (self.w % 2 or self.h % 2)
            and max(self.w, self.h) * self.samples <= 16384,
            "$.resolution",
            "偶数解像度かつサブサンプル各辺16384以下が必要です",
        )
        if "volume" in doc:
            validate_volume(doc["volume"])
        validate_reflectors(doc.get("reflectors", []))
        self.nodes = doc["nodes"]
        self.formation = None
        self.shots = doc["shots"]
        self.timeline = None
        if "timeline" in doc:
            with location("$.timeline"):
                self.timeline = Timeline(self, validator)
                self.timeline.bind_scene(doc)
        self.music_grid = self.timeline.grid if self.timeline else BeatGrid({}, self.fps, doc.get("audio", {}).get("offsetSeconds", 0))
        # follow_advanced の過去窓(anchorSeconds * fps)を連続フレーム間で再利用できるよう十分な上限を確保
        self.anchor_at = lru_cache(maxsize=2048)(self._anchor_at)
        self.pbr = doc.get("pbr")
        self.ibl = None
        if self.pbr and "environment" in self.pbr:
            settings = self.pbr["environment"]
            name = settings["file"]
            self.ibl = Environment(self.asset(name,"$.pbr.environment.file"),self.hashes[name],settings,self.bakes)
        from mastering import Mastering
        from text_overlay import TextLayers
        self.overlays = TextLayers(self) if "captions" in doc or "lyrics" in doc else None
        self.mastering = Mastering(self) if "mastering" in doc else None
        self.auto_rim = doc.get("autoRim")
        if self.auto_rim is not None:
            validate_auto_rim(self.auto_rim, self.nodes, doc.get("lights", []))
        self.post = PostStack(doc.get("post", []), self) if "post" in doc or self.overlays or self.mastering else None
        self.models = {}
        self.node_models = {}
        self.mats = {}
        self.full_mtoon = doc.get("mtoon", False)
        self.mipmapped = doc.get("textureFilter") == "trilinear"
        self.animated_uv = False
        self.static = {}
        self.clips = {}
        self.choreos = {}
        self.springs = {}
        self.expression_sets = {}
        self.expressions = {}
        self.look_targets = {}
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
                quaternion_field="rotation",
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
                        def load_model():
                            model = Model(asset)
                            model.pbr = self.pbr is not None
                            if self.full_mtoon:
                                mtoon.normalize_vrm0(model.doc)
                                model.full_mtoon = True
                            return model

                        model = self.models[asset] = self.resource(
                            ("model", asset, self.hashes[n["model"]], self.full_mtoon, self.pbr is not None), load_model
                        )
                        if self.full_mtoon:
                            self.animated_uv |= any(mtoon.uv_animated(m) for m in model.doc.get("materials", []))
                require(
                    self.models[asset].source_hash == self.hashes[n["model"]],
                    p + ".model",
                    "読み込み中に素材が更新されました",
                )
                self.node_models[key] = self.models[asset]
            if "expressions" in n or "lookAt" in n:
                self.bind_expressions(key, n, p)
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
                    if "motionFile" in spec:
                        asset = self.asset(spec["motionFile"], cp + ".motionFile")
                        source = self.resource(("motion-model", asset, self.hashes[spec["motionFile"]]), lambda: Model(asset))
                        require(source.source_hash == self.hashes[spec["motionFile"]], cp, "読み込み中に素材が更新されました")
                        clip = MotionClip(model, spec, HumanoidAnimation(source, spec["gltf"], self.fps))
                    elif "gltf" in spec:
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
                            bvh_cache[pair] = self.resource(("bvh", pair, self.hashes[spec["bvh"]]), lambda: BVH(*pair))
                        require(
                            bvh_cache[pair].source_hash == self.hashes[spec["bvh"]],
                            cp + ".bvh",
                            "読み込み中に素材が更新されました",
                        )
                        clip = self.resource(("motion", model, bvh_cache[pair], json.dumps(spec, sort_keys=True)),
                                             lambda: MotionClip(model, spec, bvh_cache[pair]))
                self.clips.setdefault(key, []).append((spec, clip))
            if "choreo" in n:
                from choreography import Choreography
                with location(p + ".choreo"):
                    require(key in self.node_models and not n.get("clips"), p, "振付はモデルに指定し、clips と併用できません")
                    self.choreos[key] = Choreography(self, key, n["choreo"], MotionClip)
            if n.get("springBone", False) is not False:
                sp = p + ".springBone"
                require(key in self.node_models, sp, "SpringBoneにはモデルが必要です")
                with location(sp):
                    spec = spring_options(n["springBone"], self.fps)
                    if key in self.choreos and self.choreos[key].resets:
                        spec["resetFrames"] = sorted(set(spec.get("resetFrames", ())) | set(self.choreos[key].resets))
                    self.springs[key] = Bake(
                        self.node_models[key],
                        bake_key(
                            self.hashes[n["model"]],
                            spec,
                            self.fps,
                            self.frames,
                            self.spring_motion(key),
                        ),
                        spec,
                        self.fps,
                        self.frames,
                        self.bakes,
                    )
        if "formation" in doc:
            from formation import Formation
            self.formation = Formation(self)
        from face_look import FaceRig
        self.face_look = FaceRig(self)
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
            if "follow" in c:
                fnode, fbone = self._resolve_follow_target(c)
                require(
                    fnode is not None and fnode in self.nodes,
                    p + ".follow.target.node",
                    "参照ノードが存在しません",
                )
                if fbone is not None:
                    fmodel = self.node_models.get(fnode)
                    require(
                        fmodel is not None and fbone in self.bones(fmodel),
                        p + ".follow.target.bone",
                        "VRMヒューマノイドボーンが存在しません",
                    )
            motion = c.get("motion", {})
            if motion.get("type") in ("catmullRom", "bezier"):
                with location(p + ".motion.points"):
                    camera_motion.rail(motion["type"], tuple(tuple(pt) for pt in motion["points"]))
            has_target_ref = node is not None or "follow" in c
            self.cameras[k] = Values(
                c,
                {
                    "eye": [0, 1, 4],
                    "target": [0, 0, 0] if has_target_ref else [0, 1, 0],
                    "fov": 40,
                },
                p,
                self.frames,
            )
        for i, stage in enumerate(doc.get("post", [])):
            if stage["op"] == "dof" and "focusNode" in stage:
                node = stage["focusNode"]
                require(node in self.nodes, f"$.post[{i}].focusNode", "合焦対象が存在しません")
                if "focusBone" in stage:
                    require(node in self.node_models and stage["focusBone"] in self.bones(self.node_models[node]),
                            f"$.post[{i}].focusBone", "合焦対象のVRMボーンが存在しません")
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
            if s.get("framingSpace") == "target":
                require("framingBounds" in s, f"$.shots[{i}].framingBounds",
                        "追従する構図の範囲を指定してください")
            if "framingBounds" in s:
                low, high = np.asarray(s["framingBounds"])
                require(np.all(low < high), f"$.shots[{i}].framingBounds",
                        "各軸の最小値は最大値より小さくしてください")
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
        self.lights = [
            (light_fixed(spec), Values(spec, light_defaults(spec), f"$.lights[{i}]", self.frames))
            for i, spec in validate_lights(doc.get("lights", []))
        ]
        self.audio = None
        if "audio" in doc:
            self.audio = self.asset(doc["audio"]["file"], "$.audio.file")
            with location("$.audio.file"):
                def probe_audio():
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
                    return data

                data = self.resource(("audio", self.audio, self.hashes[doc["audio"]["file"]]), probe_audio)
                require(
                    data["streams"]
                    and float(data["format"]["duration"])
                    > doc["audio"].get("offsetSeconds", 0),
                    "$.audio.file",
                    "使用できる音声区間がありません",
                )

        self.stage_effects = None
        if "stageEffects" in doc:
            from stage_effects import StageEffects
            self.stage_effects = StageEffects(self)
        self.audience = None
        if "audience" in doc and doc["audience"] is not False:
            from audience import Audience
            self.audience = Audience(self)
        self.motion_blur = None
        if doc.get("motionBlur") is not None and doc["motionBlur"] is not False:
            from motion_blur import MotionBlur
            self.motion_blur = MotionBlur(self)
            if self.motion_blur.shutter == 0:
                self.motion_blur = None

    def evaluated(self, group, value, frame):
        if self.timeline is None:
            return value
        return self.timeline.apply(group,value,frame)

    def post_at(self, frame):
        if self.post is None:
            return None
        stages = self.evaluated("post", self.post.stages,frame)
        if self.post.needs_depth:
            for i, stage in enumerate(stages):
                if stage["op"] == "dof" and "focusNode" in stage:
                    if stages is self.post.stages:
                        stages = list(stages)
                    point = self.anchor_at(stage["focusNode"],stage.get("focusBone"),frame)
                    stages[i] = stage | {"_focusPoint":point.tolist()}
        return self.post if stages is self.post.stages else self.post.with_stages(stages)

    def bind_expressions(self, key, node, path):
        model = self.node_models.get(key)
        require(model is not None, path, "表情と視線にはモデルが必要です")
        if model not in self.expression_sets:
            with location(path + ".model"):
                self.expression_sets[model] = ExpressionSet(model)
        available = self.expression_sets[model]
        if "expressions" in node:
            spec = node["expressions"]
            for name in spec:
                require(
                    name in available.items,
                    f"{path}.expressions.{name}",
                    f"モデルにないExpressionです（使用可能: {sorted(available.items)}）",
                )
            self.expressions[key] = Values(
                spec, dict.fromkeys(spec, 0.0), path + ".expressions", self.frames
            )
        if "lookAt" in node:
            require(
                available.look_at is not None,
                path + ".lookAt",
                "モデルにVRMの視線定義とheadボーンがありません",
            )
            require(
                available.look_at.kind == "expression" or available.look_at.eyes,
                path + ".lookAt",
                "ボーン方式の視線には目のボーンが必要です",
            )
            target = node["lookAt"]["target"]
            self.look_targets[key] = (
                target
                if target == "camera"
                else Values(
                    node["lookAt"], {"target": [0, 0, 0]}, path + ".lookAt", self.frames
                )
            )

    def expression_inputs(self, key, frame, camera):
        """そのコマの表情weightと視線の注視点。フレーム番号とカメラだけで決まる。"""
        if key not in self.expressions and key not in self.look_targets:
            return None
        weights = {}
        if key in self.expressions:
            weights = {
                k: min(1.0, max(0.0, v))
                for k, v in self.evaluated(("expressions",key),self.expressions[key].at(frame),frame).items()
            }
        target = self.look_targets.get(key)
        if target == "camera":
            target = np.asarray(camera["eye"], dtype=float)
        elif isinstance(target, tuple):
            target = self.anchor_at(target[0], target[1], frame)
        elif target is not None:
            target = self.evaluated(("lookAt",key),target.at(frame),frame)["target"]
        return {"weights": weights, "lookAt": target}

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

    def resource(self, key, load):
        return load() if self.resources is None else self.resources.get_or_load(key, load)

    def asset(self, name, path):
        asset = (self.path.parent / name).resolve()
        require(asset.is_file(), path, f"ファイルが見つかりません: {name}")
        if name not in self.hashes:
            def digest():
                with asset.open("rb") as stream:
                    return hashlib.file_digest(stream, "sha256").hexdigest()
            if self.resources is None:
                self.hashes[name] = digest()
            else:
                st = asset.stat()
                self.hashes[name] = self.resource(("asset", asset, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns), digest)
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

    def model_material(self, model, mid):
        source = model.doc["materials"][mid] if mid is not None else {}
        properties = model.doc.get("extensions", {}).get("VRM", {}).get("materialProperties", [])
        shader = properties[mid].get("shader", "") if mid is not None and mid < len(properties) else ""
        return material(
            model, source, allow_blend=True, full_mtoon=self.full_mtoon,
            mipmapped=self.mipmapped,
            physical=self.pbr is not None and not shader.startswith("VRM/Unlit"),
            pbr_mtoon=(self.pbr or {}).get("includeMToon", False),
            legacy_mtoon=shader == "VRM/MToon",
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
                        self.mats[key] = self.model_material(model, mid)
        for key, clips in self.clips.items():
            for _, clip in clips:
                if hasattr(clip, "ground") and clip.ground and clip.floor is None:
                    samples = (
                        clip.bvh.pose(i) for i in range(clip.first, clip.last + 1)
                    )
                    clip.floor = min(p[n][1, 3] for p in samples for n in clip.feet)
        for key, model in self.node_models.items():
            if key not in self.clips and key not in self.choreos and model not in self.static:
                self.static[model] = list(self.geometry(model))
        if self.shapes:
            _, _, _, transforms, _, _, _, _ = self.frame_inputs(0)
            for key in self.shapes:
                if key not in self._static_shapes and self._is_transform_static(key):
                    self._static_shapes[key] = place(
                        self.shapes[key], transforms[key], key
                    )
        if self.ibl is not None and self.ibl.path.is_file():
            self.ibl.native()

    def geometry(self, model, worlds=None, morphs=None, materials=None):
        if not model.images and model.doc.get("images"):
            with self._lock:
                if not model.images:
                    model.preload_images()
        options = {"with_tangents": True} if self.full_mtoon or self.pbr is not None else {}
        for primitive in model.primitives(worlds, morphs, **options):
            pos, normal, uv, color, ids, mid, _, mirror, *extra = primitive
            key = model, mid
            mat = self.mats.get(key)
            if mat is None:
                with self._lock:
                    mat = self.mats.get(key)
                    if mat is None:
                        mat = self.model_material(model, mid)
                        self.mats[key] = mat
            tangent, normal_uv, faces = extra if extra else (None, None, None)
            if materials and mid in materials:
                mat, uv = shade(mat, uv, materials[mid])
            batch = Batch(pos, normal, uv, color, ids, mat, mirror, "", tangent, normal_uv, slot=mid)
            for surface in material_uv_batches(batch, faces):
                yield surface
                if mat.mode == 3 and mat.outline_mode and mat.outline_width > 0:
                    outline = type(mat).from_buffer_copy(surface.mat)
                    outline.images = surface.mat.images
                    outline.mode, outline.double_sided = 4, 0
                    yield Batch(surface.pos, surface.normal, surface.uv, surface.color, surface.ids,
                                outline, not mirror, "", slot=mid)


    def spring_motion(self, key):
        """ベイクのアドレスに入れる運動の指定。ノード自身と祖先の変換、クリップだけを見る。"""
        chain = []
        cur = key
        while cur is not None:
            node = self.nodes[cur]
            chain.append(
                {k: node[k] for k in ("translation", "rotation", "scale") if k in node}
            )
            cur = node.get("parent")
        clips = []
        for spec, _ in self.clips.get(key, []):
            fixed = dict(spec)
            if "bvh" in fixed:
                fixed["bvh"] = self.hashes[fixed["bvh"]]
            if "motionFile" in fixed:
                fixed["motionFile"] = self.hashes[fixed["motionFile"]]
            clips.append(fixed)
        motion = ["scene", chain, clips]
        if "formation" in self.doc:
            from formation import motion_signature
            signature = motion_signature(self, key)
            if signature is not None:
                motion.append(signature)
        if key in self.choreos:
            motion.append(self.choreos[key].key)
        if self.timeline:
            groups = [("clip",key,i) for i in range(len(clips))]
            cur = key
            while cur is not None:
                groups.append(("transform",cur))
                cur = self.nodes[cur].get("parent")
            signatures = [[group,path,ch.signature()] for group in groups
                          for path,ch in self.timeline.groups.get(group,())]
            if signatures:
                motion.append(signatures)
        return motion

    def pose(self, key, active, frame=0):
        """クリップを評価した姿勢・モーフ・接地の浮き。クリップ外は None。"""
        if key in self.choreos:
            return self.choreos[key].pose(frame), None, None
        if active is None:
            return None
        clip_index, time = active
        spec, clip = self.clips[key][clip_index]
        if isinstance(clip, Animation):
            time += spec.get("offsetSeconds", 0)
            if spec.get("loop") and clip.duration > 0:
                time %= clip.duration
            worlds, weights = clip.at(time)
            return worlds, weights, None
        worlds, lift = clip.at(time, spec.get("loop", False))
        return worlds, None, lift if clip.ground else None

    def spring_sample(self, key, frame):
        """ベイクの入力。SpringBoneを掛ける前の配置行列とノード行列を返す。"""
        _, _, _, transforms, _, active, _, _ = self.frame_inputs(frame, with_motion=False)
        model = self.node_models[key]
        worlds, weights, lift = self.pose(key, active[key], frame) or (model.world, None, None)
        placement = transforms[key].copy()
        if lift is not None:
            lowest = min(p[0][:, 1].min() for p in model.primitives(worlds, weights))
            placement[:3, 3] += placement[:3, 1] * (lift - lowest)
        return placement, worlds

    def bake_springs_in_memory(self):
        """ディスクに書き出さず全SpringBoneをオンメモリでプリロール＋積分する。"""
        reports = []
        for node, spring in self.springs.items():
            report = spring.bake_in_memory(
                lambda frame, n=node: self.spring_sample(n, frame)
            )
            reports.append({"node": node} | report)
        return reports

    def expressive_actor(self, key, worlds, base, lift, expr, world):
        model = self.node_models[key]
        available = self.expression_sets[model]
        ground = lift is not None

        def build(weights, pose):
            actual, remaining = available.resolve(weights)
            morphs, materials = available.state(actual, base)
            return list(self.geometry(model, pose, morphs, materials)), remaining

        def grounding(batches):
            return lift - min(b.lowest_y() for b in batches) if ground else 0.0

        weights, target = expr["weights"], expr["lookAt"]
        if target is None:
            batches, _ = build(weights, worlds)
            return batches, worlds, grounding(batches)
        look = available.look_at
        offset = 0.0
        batches = remaining = None
        if ground:
            # 接地の高さは視線を当てる前の姿勢で決め、注視点の計算と循環させない。
            batches, remaining = build(weights, worlds)
            offset = grounding(batches)
        placement = world.copy()
        placement[:3, 3] += world[:3, 1] * offset
        local = np.linalg.solve(placement, np.append(target, 1.0))[:3]
        yaw, pitch = look.angles(worlds, local)
        if look.kind == "expression":
            gaze = look.weights(yaw, pitch)
            if any(v and k in available.items for k, v in gaze.items()):
                merged = dict(weights)
                for name, value in gaze.items():
                    # モデルが定義していない向きには動かせない。
                    if value and name in available.items:
                        merged[name] = min(1.0, merged.get(name, 0.0) + value)
                batches, _ = build(merged, worlds)
        else:
            if remaining is None:
                _, remaining = available.resolve(weights)
            pose = look.rotate(worlds, yaw, pitch, remaining["lookAt"])
            if pose.keys() != worlds.keys() or any(
                pose[i] is not worlds[i] for i in pose
            ):
                worlds = pose
                batches, _ = build(weights, worlds)
        if batches is None:
            batches, _ = build(weights, worlds)
        return batches, worlds, offset

    def actor(self, key, active, expr=None, world=None, *, frame=0):
        model = self.node_models[key]
        spring = self.springs.get(key)
        posed = self.pose(key, active, frame)
        has_expression = expr is not None and (
            expr["lookAt"] is not None or any(expr["weights"].values())
        )
        if posed is None and spring is None and not has_expression:
            if model not in self.static:
                self.static[model] = list(self.geometry(model))
            return self.static[model], model.world, 0.0
        worlds, weights, lift = posed or (model.world, None, None)
        if spring is not None:
            worlds = spring.apply(frame, worlds)
        if has_expression:
            return self.expressive_actor(key, worlds, weights, lift, expr, world)
        batches = list(self.geometry(model, worlds, weights))
        offset = 0.0 if lift is None else lift - min(b.lowest_y() for b in batches)
        return batches, worlds, offset

    def frame_dependencies(self, frame):
        """フレームが読むベイク済み入力の内容ハッシュとサンプルを返す。"""
        post = self.post_at(frame)
        inputs = {"post": post.dependencies(frame)} if post is not None else {}
        if self.timeline:
            shapes = {k:self.evaluated(("shape",k), self.nodes[k],frame) for k in self.shapes
                      if ("shape",k) in self.timeline.groups}
            if shapes:
                inputs["shapeMaterials"] = {k:{key:v for key,v in n.items() if key in ("color","emission","alpha")}
                                            for k,n in shapes.items()}
        if self.profile and self.profile.get("reframe",True):
            shot = self.shots[np.searchsorted([s["start"] for s in self.shots],frame,side="right")-1]
            inputs["framing"] = [self.profile.get("subjectArea"), shot.get("intent","full_body"), shot.get("framingBounds"), shot.get("framingSpace","world")]
        if self.mipmapped:
            inputs["textureFilter"] = "trilinear"
        if self.pixel_shading:
            inputs["shading"] = "pixel"
        if self.pbr is not None:
            inputs["pbr"] = dict(self.evaluated("pbr",self.pbr,frame))
            if self.ibl:
                self.ibl.native()
                inputs["pbr"]["environmentKey"] = [self.ibl.identity.hex(),self.ibl.digest]
        if self.auto_rim is not None:
            inputs["autoRim"] = self.evaluated("autoRim", self.auto_rim, frame)
        if self.formation is not None:
            inputs["formation"] = self.formation.dependencies(frame)
        if self.audience is not None:
            inputs["audience"] = self.audience.dependencies(frame)
        if self.face_look.specs:
            inputs["faceLook"] = self.face_look.specs
        if self.full_mtoon:
            inputs["mtoon"] = True
        if self.stage_effects is not None:
            inputs["stageEffects"] = self.stage_effects.dependencies(frame)
        if self.motion_blur is not None and type(frame) is int:
            inputs["motionBlur"] = self.motion_blur.dependencies(frame)
        if self.choreos:
            inputs["choreo"] = {node: motion.digest(frame) for node, motion in self.choreos.items()}
        if self.springs:
            inputs["spring"] = {node: (hashlib.sha256(bake.pose_sample(frame)).hexdigest() if node in self.choreos else [bake.key, frame]) for node, bake in self.springs.items()}
        return inputs

    @staticmethod
    def _resolve_follow_target(cam):
        """follow.target の (node, bone) を検証・描画共通で解決する（別ノードの targetBone は引き継がない）。"""
        ft = cam["follow"].get("target", {})
        cam_node = cam.get("targetNode")
        fnode = ft.get("node", cam_node)
        if "bone" in ft:
            fbone = ft["bone"]
        elif fnode == cam_node:
            fbone = cam.get("targetBone")
        else:
            fbone = None
        return fnode, fbone

    def _anchor_at(self, node, bone, frame):
        _, _, _, transforms, _, active, _, _ = self.frame_inputs(frame, with_motion=False)
        world = transforms[node]
        if bone is None:
            return world[:3,3]
        _, pose, offset = self.actor(node, active[node], world=world, frame=frame)
        joint = self.bones(self.node_models[node])[bone]["node"]
        position = world @ pose[joint][:,3]
        return position[:3] + world[:3,1]*offset

    def frame_inputs(self, frame, *, with_motion=True):
        require(0 <= frame < self.frames, "$.frame", "フレームが範囲外です")
        index = int(
            np.searchsorted([s["start"] for s in self.shots], frame, side="right") - 1
        )
        shot = self.evaluated("shots",self.shots,frame)[index]
        cam = self.doc["cameras"][shot["camera"]]
        transforms = {}
        visible = {}
        active = {}
        for key in self.order:
            n = self.nodes[key]
            p = n.get("parent")
            trs = self.evaluated(("transform",key),self.transforms[key].at(frame),frame)
            if self.timeline and any(path[0] == "rotation" for path, _ in self.timeline.groups.get(("transform",key), ())):
                with location(f"$.nodes.{key}.rotation@{frame}"):
                    trs["rotation"] = unit(np.asarray(trs["rotation"], dtype=float))
            world = local_matrix(trs)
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
        if self.formation is not None:
            transforms = self.formation.apply(frame, transforms, visible)
        if self.timeline:
            for key, sample in active.items():
                if sample is None or ("clip",key,sample[0]) not in self.timeline.groups:
                    continue
                j, _ = sample
                original, clip = self.clips[key][j]
                spec = self.evaluated(("clip",key,j),original,frame)
                times = self.timeline.clip_times.get((key,j))
                time = sample[1]
                if times is not None:
                    pos = frame - original["start"]
                    lo = int(pos)
                    time = times[lo]
                    if pos != lo:
                        hi = min(lo+1, len(times)-1)
                        time += (pos-lo)*(times[hi]-time)
                if isinstance(clip,Animation):
                    time += spec.get("offsetSeconds",0) - original.get("offsetSeconds",0)
                active[key] = (j,time)
        camera = self.evaluated(("cameras",shot["camera"]),cam | self.cameras[shot["camera"]].at(frame),frame)
        require(camera.get("far",100) > camera.get("near",.02), "$.cameras", "farはnearより大きくしてください")
        if with_motion and any(k in camera for k in ("motion","shake","followRadius","follow","handheld","rig")):
            end = self.shots[index+1]["start"] if index+1<len(self.shots) else self.frames
            anchor = None
            framing_anchor = None
            pan_speed = 0.0
            if "targetNode" in camera:
                framing_anchor = self.anchor_at(camera["targetNode"], camera.get("targetBone"), frame)
            if "follow" in camera:
                fspec = camera["follow"]
                ft = fspec.get("target", {})
                fnode, fbone = self._resolve_follow_target(camera)
                sample = partial(self.anchor_at, fnode, fbone)
                anchor, pan_speed = camera_motion.follow_advanced(
                    frame, shot["start"], end, self.frames, self.fps, fspec, sample, eye=camera["eye"]
                )
                if "offset" in ft:
                    anchor = anchor + np.asarray(ft["offset"], dtype=float)
            elif "targetNode" in camera:
                sample = partial(self.anchor_at,camera["targetNode"],camera.get("targetBone"))
                anchor = camera_motion.follow(frame,shot["start"],end,camera.get("followRadius",0),sample)
            beat = self.music_grid.beat(frame/self.music_grid.fps)
            hh = camera.get("handheld") or {}
            with location(f"$.cameras.{shot['camera']}@{frame}"):
                camera = camera_motion.evaluate(
                    camera,
                    frame,
                    shot["start"],
                    end,
                    anchor,
                    beat,
                    fps=self.fps,
                    camera_id=shot["camera"],
                    scene_seed=hh.get("seed", 0),
                    pan_speed=pan_speed,
                )
            if framing_anchor is not None:
                camera["framingAnchor"] = framing_anchor
        light = self.evaluated("light",self.light.at(frame),frame)
        if self.animated_uv:
            light["uvTime"] = frame / self.fps
        if "volume" in self.doc:
            light["volume"] = self.evaluated("volume",self.doc["volume"],frame)
            if light["volume"] is not self.doc["volume"]:
                validate_volume(light["volume"])
        if "shadowBounds" in shot:
            light["shadowBounds"] = shot["shadowBounds"]
        if self.doc.get("reflectors"):
            light["reflectors"] = self.evaluated("reflectors",self.doc["reflectors"],frame)
            if light["reflectors"] is not self.doc["reflectors"]:
                validate_reflectors(light["reflectors"])
            # 波紋が流れる場合だけ時刻を入力に含め、静止した反射はフレーム間で再利用できるようにする。
            if any(r.get("ripple", {}).get("speed") for r in light["reflectors"]):
                light["reflectorTime"] = frame / self.fps
        light["shadowMap"] = self.doc.get("light", {}).get("shadowMap", 0)
        if self.lights:
            # 常にid順。記述順を入れ替えても描画結果とキャッシュキーは変わらない。
            light["lights"] = [self.evaluated(("lights",spec["id"]),spec | values.at(frame),frame)
                               for spec, values in self.lights]
            if self.timeline:
                validate_lights(light["lights"])
        if self.stage_effects and self.stage_effects.emitters:
            extra = [
                light_spec
                for screen in self.stage_effects.emitters if visible[screen.node]
                for light_spec in screen.lights(frame, transforms[screen.node])
            ]
            if extra:
                light["lights"] = sorted(light.get("lights", []) + extra, key=lambda spec: spec["id"])
        return (
            index,
            shot,
            camera,
            transforms,
            visible,
            active,
            light,
            self.evaluated("environment",self.environment.at(frame),frame)["background"],
        )

    def _is_transform_static(self, key):
        if self.formation is not None and key in self.formation.owners:
            return False
        cur = key
        while cur is not None:
            if self.transforms[cur].tracks or (self.timeline and ("transform",cur) in self.timeline.groups):
                return False
            cur = self.nodes[cur].get("parent")
        return True

    def frame_geometry(self, frame):
        index, shot, cam, transforms, visible, active, light, background = (
            self.frame_inputs(frame)
        )
        batches = []
        actor_poses = {} if self.stage_effects is not None or self.profile or self.face_look.specs else None
        anchor = None
        target_node = cam.get("targetNode")
        for key, world in transforms.items():
            if key == target_node:
                anchor = world
            if not visible[key] and key != target_node:
                continue
            if key in self.node_models:
                with location(f"$.nodes.{key}@{frame}"):
                    geometry, pose, offset = self.actor(
                        key,
                        active[key],
                        self.expression_inputs(key, frame, cam),
                        world,
                        frame=frame,
                    )
                    placement = world.copy()
                    placement[:3, 3] += world[:3, 1] * offset
                    if key == target_node and "targetBone" in cam:
                        joint = self.bones(self.node_models[key])[cam["targetBone"]][
                            "node"
                        ]
                        anchor = placement @ pose[joint]
                    if visible[key]:
                        if actor_poses is not None:
                            actor_poses[key] = pose, placement
                        batches.extend(place_many(geometry, placement, key))
            elif key in self.shapes and visible[key]:
                dynamic_mat = self.timeline and ("shape",key) in self.timeline.groups
                cached = None if dynamic_mat else self._static_shapes.get(key)
                if cached is not None:
                    batches.append(cached)
                else:
                    source = self.shapes[key]
                    if dynamic_mat:
                        n = self.evaluated(("shape",key),self.nodes[key],frame)
                        source = replace(source, mat=shape_material(n["shape"], n.get("color",[.6]*3),
                                                                    n.get("emission",[0]*3),n.get("alpha",1)))
                    placed = place(source, world, key)
                    if not dynamic_mat and self._is_transform_static(key):
                        self._static_shapes[key] = placed
                    batches.append(placed)
        target = cam["target"]
        if anchor is not None:
            # targetはワールド軸のオフセット。ボーンの回転で構図を振り回さない。
            target = anchor[:3, 3] + target
        eye = cam["eye"]
        far = cam.get("far", 100)
        if self.profile and self.profile.get("reframe", True):
            from profiles import reframe
            if "framingBounds" in shot:
                from itertools import product
                low, high = np.asarray(shot["framingBounds"])
                if shot.get("framingSpace") == "target":
                    if anchor is not None:
                        origin = anchor[:3, 3]
                    elif "framingAnchor" in cam:
                        origin = cam["framingAnchor"]
                    else:
                        origin = target
                    low, high = low + origin, high + origin
                points = np.array(list(product(*zip(low, high))))
                target = (low + high) * 0.5
            else:
                nodes = shot.get("subjects", list(self.node_models))
                groups = [self.subject_points(batches, n, shot.get("intent", "full_body"),
                                              actor_pose=actor_poses.get(n)) for n in nodes]
                points = np.concatenate(groups) if groups else []
            if len(points):
                eye, target = reframe(cam, target, points, self.w / self.h,
                                      self.profile.get("subjectArea", [.05, .05, .95, .95]))
                # 近クリップ側は reframe が距離を確保する。後退が必要な場合だけ遠面を延ばす。
                furthest = float(np.max((eye - points) @ unit(eye - target)))
                if furthest >= far:
                    far = furthest + max(1e-5, furthest * 1e-6)
        with location(f"$.cameras.{shot['camera']}@{frame}"):
            mvp = camera_matrix(
                eye,
                target,
                cam["fov"],
                self.w / self.h,
                cam.get("near", 0.02),
                far,
            )
        if self.auto_rim is not None:
            rim_spec = self.evaluated("autoRim", self.auto_rim, frame)
            rim_focus = None
            rim_node = rim_spec.get("targetNode")
            if rim_node is not None:
                rim_focus = transforms[rim_node][:3, 3]
            rim_light = build_auto_rim_light(rim_spec, eye, target, focus_pos=rim_focus)
            if rim_light is not None:
                existing_lights = list(light.get("lights", []))
                require(
                    len(existing_lights) < MAX_LIGHTS,
                    "$.lights",
                    f"autoRim を含めるとライト上限({MAX_LIGHTS})を超えます",
                )
                light = dict(light)
                light["lights"] = sorted(existing_lights + [rim_light], key=lambda spec: spec["id"])
        if self.face_look.specs:
            batches = self.face_look.apply(batches, actor_poses)
        if self.stage_effects is not None:
            batches = self.stage_effects.augment(frame, batches, transforms, mvp, actor_poses)
        if self.audience is not None:
            batches.extend(self.audience.batches(frame, mvp))
        subjects = set(shot.get("subjects", []))
        for k in self.order:
            if self.nodes[k].get("parent") in subjects:
                subjects.add(k)
        return index, shot, light, background, batches, mvp, subjects

    def subject_points(self, batches, node, intent, *, frame=None, actor_pose=None):
        from profiles import humanoid_points, intent_points
        if intent in ("face", "bust") and node in self.node_models:
            if actor_pose is None and frame is not None:
                _, _, cam, transforms, visible, active, _, _ = self.frame_inputs(frame)
                if not visible[node]:
                    return np.empty((0, 3))
                placement = transforms[node].copy()
                _, pose, lift = self.actor(node, active[node],
                                           self.expression_inputs(node, frame, cam),
                                           placement, frame=frame)
                placement[:3, 3] += placement[:3, 1] * lift
                actor_pose = pose, placement
            if actor_pose is not None:
                pose, placement = actor_pose
                points = humanoid_points(self.node_models[node], placement, pose, intent)
                if points is not None:
                    return points
        owners = {node}
        for key in self.order:
            if self.nodes[key].get("parent") in owners:
                owners.add(key)
        vertices = [b.pos[np.unique(b.ids)] for b in batches if b.owner in owners and len(b.ids)]
        return intent_points(np.concatenate(vertices), intent) if vertices else np.empty((0,3))

    def bounds(self, frame, nodes):
        _, shot, _, _, batches, mvp, _ = self.frame_geometry(frame)
        result = {}
        for node in nodes or shot.get("subjects", []):
            require(node in self.nodes, "$.nodes", f"被写体が存在しません: {node}")
            points = self.subject_points(batches, node, shot.get("intent", "full_body"), frame=frame)
            result[node] = camera_motion.projected_bounds(points, mvp) if len(points) else {"inside":False, "ndc":None}
        require(bool(result), "$.shots", "検査する被写体を指定してください")
        return result

    def frame(self, frame, *, finishing=None):
        if self.motion_blur is not None:
            return self.motion_blur.render(frame, finishing)
        index, shot, light, background, batches, mvp, subjects = self.frame_geometry(frame)
        post = self.post_at(frame)
        if finishing is not None:
            post = (post or PostStack([], self)).for_master(*finishing)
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
                post=post, frame=frame,
                environment=self.ibl.native() if self.ibl else (direct_lut() if self.pbr is not None else None),
                environment_strength=self.evaluated("pbr",self.pbr or {},frame).get("intensity",1.),
                pixel_shading=self.pixel_shading,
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


def _apply_shading_override(project, shading):
    if shading is None:
        return
    flag = shading == "pixel"
    if isinstance(project, Sequence):
        for s in project.scenes.values():
            s.pixel_shading = flag
    elif hasattr(project, "scene"):
        project.scene.pixel_shading = flag
    else:
        project.pixel_shading = flag


def open_project(path, bakes=None, *, profile=None, shading=None):
    source = path.read_bytes()
    doc = read_json(path, source)
    if isinstance(doc, dict) and "sequence" in doc:
        if bakes is None:
            bakes = path.resolve().parent / ".cpu-render" / "bakes"
        require(profile is None, "$.profiles", "出力プロファイルは単一シーンの台本に指定してください")
        seq = Sequence(path, doc, source, partial(Scene, bakes=bakes))
        _apply_shading_override(seq, shading)
        return seq
    scene = Scene(path, source, bakes, profile=profile)
    _apply_shading_override(scene, shading)
    if profile is None:
        return scene
    from profiles import ProfileView
    return ProfileView(scene, profile)


def render(scene, out, get_frame=None, *, report=None):
    from mastering import audio_context
    with audio_context(scene) as (audio_args, audio_report):
        hashes = _encode_frames(scene, out, get_frame, audio_args)
    if audio_report is not None and report is not None:
        report["audioMaster"] = audio_report
    return hashes


def _encode_frames(scene, out, get_frame, audio_args):
    from mastering import encoder_args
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
    args += audio_args
    args += encoder_args(scene) or [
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
    with subprocess.Popen([*args, str(out)], stdin=subprocess.PIPE) as encoder, ThreadPoolExecutor(max_workers=1) as io_pool:
        write_queue = Queue(maxsize=8)

        def writer():
            while True:
                rgb = write_queue.get()
                if rgb is None:
                    return
                hashes.append(hashlib.sha256(rgb).hexdigest())
                encoder.stdin.write(rgb.tobytes())

        write_result = io_pool.submit(writer)

        def enqueue(frame):
            while not write_result.done():
                try:
                    write_queue.put(frame, timeout=0.1)
                    return
                except Full:
                    continue
            write_result.result()

        try:
            if parallel_ok:
                workers = min(2, scene.frames)
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    pending = []
                    for f in range(scene.frames):
                        pending.append(pool.submit(get_frame, f))
                        if len(pending) >= workers * 2:
                            enqueue(pending.pop(0).result())
                    for fut in pending:
                        enqueue(fut.result())
            else:
                for f in range(scene.frames):
                    enqueue(get_frame(f))
        finally:
            try:
                enqueue(None)
                write_result.result()
            finally:
                encoder.stdin.close()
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
        p.add_argument("--profile",help="シーン内の出力プロファイル")
        p.add_argument("--shading", choices=("sample", "pixel"), help="シェーディング粒度（sample: 既定SSAA、pixel: 2x2面内部共有MSAA相当）")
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
        p.add_argument(
            "--bakes",
            type=Path,
            help="SpringBoneのベイク置き場（既定: シーンと同じフォルダの .cpu-render/bakes）",
        )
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
                try:
                    details.update(ExpressionSet(model).describe())
                except (KeyError, TypeError, ValueError) as exc:
                    details["expressionError"] = str(exc)
                links, colliders = spring_definition(model.doc)
                if links:
                    details["springBone"] = {
                        "joints": len({link["node"] for link in links}),
                        "colliders": len(colliders),
                    }
        print(json.dumps({"ok": True, **details}, ensure_ascii=False))
        return
    scene = open_project(args.scene, args.bakes, profile=args.profile, shading=args.shading)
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
                    hashes = render(scene, staged[0], get_frame, report=info)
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
