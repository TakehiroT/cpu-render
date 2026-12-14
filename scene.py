"""JSONシーンを検査し、任意のコマまたは動画を自作エンジンで描く。"""

import argparse
import hashlib
import json
import math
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
from render import get_lib, material, save_png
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


_HUMANOID6_JCM = (
    {"bone": "lower_arm.L", "morph": "Corr_Elbow_L", "minDeg": 20.0, "maxDeg": 120.0, "maxWeight": 1.0},
    {"bone": "lower_arm.R", "morph": "Corr_Elbow_R", "minDeg": 20.0, "maxDeg": 120.0, "maxWeight": 1.0},
    {"bone": "lower_leg.L", "morph": "Corr_Knee_L", "minDeg": 20.0, "maxDeg": 125.0, "maxWeight": 1.0},
    {"bone": "lower_leg.R", "morph": "Corr_Knee_R", "minDeg": 20.0, "maxDeg": 125.0, "maxWeight": 1.0},
    {"bone": "upper_arm.L", "morph": "Corr_Shoulder_L", "minDeg": 25.0, "maxDeg": 110.0, "maxWeight": 1.0},
    {"bone": "upper_arm.R", "morph": "Corr_Shoulder_R", "minDeg": 25.0, "maxDeg": 110.0, "maxWeight": 1.0},
)


def evaluate_jcm_weights(model, worlds, jcm_drivers):
    """ボーン相対回転角から 6 種 JCM（Joint Corrective Morph）ウェイトを決定論的に算出する。"""
    if not jcm_drivers:
        return {}
    nodes = model.doc.get("nodes", [])
    name_to_idx = {}
    for idx in model.world:
        nm = nodes[idx].get("name")
        if nm:
            name_to_idx[nm] = idx
    vrm_hb = (
        model.doc.get("extensions", {})
        .get("VRMC_vrm", {})
        .get("humanoid", {})
        .get("humanBones", {})
    )
    for hname, hinfo in vrm_hb.items():
        nidx = hinfo.get("node") if isinstance(hinfo, dict) else None
        if isinstance(nidx, int) and nidx in model.world:
            name_to_idx.setdefault(hname, nidx)
    parents = {
        c: p for p in model.world for c in nodes[p].get("children", [])
    }

    def _orthonormal_rot(mat3):
        u, _, vt = np.linalg.svd(mat3)
        r = u @ vt
        if np.linalg.det(r) < 0.0:
            u[:, -1] *= -1.0
            r = u @ vt
        return r

    morph_vals = {}
    for drv in jcm_drivers:
        bname = str(drv["bone"])
        idx = name_to_idx.get(bname)
        if idx is None or idx not in worlds or idx not in model.world:
            continue
        pidx = parents.get(idx)
        cur_w = _orthonormal_rot(worlds[idx][:3, :3])
        rest_w = _orthonormal_rot(model.world[idx][:3, :3])
        if pidx is not None and pidx in worlds and pidx in model.world:
            cur_rel = _orthonormal_rot(worlds[pidx][:3, :3]).T @ cur_w
            rest_rel = _orthonormal_rot(model.world[pidx][:3, :3]).T @ rest_w
        else:
            cur_rel = cur_w
            rest_rel = rest_w
        delta = rest_rel.T @ cur_rel
        tr = float(np.clip((np.trace(delta) - 1.0) * 0.5, -1.0, 1.0))
        angle_deg = math.degrees(math.acos(tr))
        lo = float(drv.get("minDeg", 20.0))
        hi = float(drv.get("maxDeg", 120.0))
        t = 0.0 if hi <= lo else max(0.0, min(1.0, (angle_deg - lo) / (hi - lo)))
        smooth = t * t * (3.0 - 2.0 * t)
        w_val = smooth * float(drv.get("maxWeight", 1.0))
        if w_val > 1e-5:
            mname = str(drv["morph"])
            morph_vals[mname] = max(morph_vals.get(mname, 0.0), w_val)

    if not morph_vals:
        return {}
    # Resolve morph target names -> per-node weight vectors
    out_weights = {}
    meshes = model.doc.get("meshes", [])
    for nidx, nd in enumerate(nodes):
        midx = nd.get("mesh")
        if midx is None or not (0 <= midx < len(meshes)):
            continue
        tnames = meshes[midx].get("extras", {}).get("targetNames") or []
        if not tnames:
            continue
        vec = None
        for ti, tn in enumerate(tnames):
            if tn in morph_vals:
                if vec is None:
                    vec = np.zeros(len(tnames), dtype=np.float64)
                vec[ti] = morph_vals[tn]
        if vec is not None:
            out_weights[nidx] = vec
    return out_weights


def _build_v2_shape(node_spec, quality=None):
    """ベベル建築プリミティブ・プロシージャル PBR 5 種・ガラスを Batch へ変換する。"""
    from procedural_pbr import build_primitive, generate_pbr_preset, material_from_preset

    kind = node_spec["shape"]
    raw_scale = node_spec.get("scale", [1.0, 1.0, 1.0])
    if isinstance(raw_scale, (int, float)):
        sv = max(1e-6, abs(float(raw_scale)))
        build_scale = (sv, sv, sv)
    elif isinstance(raw_scale, (list, tuple)) and len(raw_scale) >= 3:
        build_scale = tuple(max(1e-6, abs(float(c))) for c in raw_scale[:3])
    else:
        build_scale = (1.0, 1.0, 1.0)
    mesh = build_primitive(
        kind,
        scale=build_scale,
        bevel=float(node_spec.get("bevel", 0.0)),
        bevel_segments=int(node_spec.get("bevelSegments", 2)),
        inner_radius=float(node_spec.get("innerRadius", 0.7)),
        arch_ratio=float(node_spec.get("archRatio", 0.5)),
        triplanar_scale=float(node_spec.get("triplanarScale", 1.0)),
    )
    # 実寸で生成した UV 密度とベベル幅を保ったまま、place() の二重スケールを避けるためローカル単位空間へ戻す
    pos = np.asarray(mesh.pos, dtype=np.float64)
    normal = np.asarray(mesh.normal, dtype=np.float64)
    tangent = mesh.tangent
    if build_scale != (1.0, 1.0, 1.0):
        s_arr = np.asarray(build_scale, dtype=np.float64)
        pos = pos / s_arr[None, :]
        normal = normal * s_arr[None, :]
        normal = normal / np.maximum(1e-12, np.linalg.norm(normal, axis=-1, keepdims=True))
        if tangent is not None:
            t_arr = np.asarray(tangent, dtype=np.float64).copy()
            t_xyz = t_arr[:, :3] / s_arr[None, :]
            t_arr[:, :3] = t_xyz / np.maximum(1e-12, np.linalg.norm(t_xyz, axis=-1, keepdims=True))
            tangent = t_arr
    mat_spec = node_spec.get("material") or {}
    preset_name = mat_spec.get("preset")
    glass_cfg = None
    if preset_name:
        preset_data = generate_pbr_preset(
            preset_name,
            size=int(mat_spec.get("size", 128)),
            seed=int(mat_spec.get("seed", 0)),
            tint=mat_spec.get("tint"),
            roughness=mat_spec.get("roughness"),
            metallic=mat_spec.get("metallic"),
            wear=float(mat_spec.get("wear", 0.15)),
        )
        mat = material_from_preset(
            preset_data, mipmapped=bool(quality and quality.scene.mipmapped),
            mip_cache=quality.mips if quality else None,
            filter_taps=quality.filter_taps if quality else 1,
        )
        if preset_name == "glass":
            pmat = preset_data.get("material") or {}
            glass_cfg = {
                k: pmat[k]
                for k in ("ior", "thickness", "transmission", "tint")
                if k in pmat
            }
            for k in ("ior", "thickness", "transmission", "tint"):
                if k in mat_spec:
                    glass_cfg[k] = mat_spec[k]
    else:
        mat = shape_material(
            kind,
            node_spec.get("color", [0.6] * 3),
            node_spec.get("emission", [0] * 3),
            node_spec.get("alpha", 1),
        )
    if "aoReceive" in mat_spec or "aoReceive" in node_spec:
        mat.ao_receive = float(mat_spec.get("aoReceive", node_spec.get("aoReceive", 0.0)))
    if "layerOrder" in mat_spec:
        mat.layer_order = int(mat_spec["layerOrder"])
    if "depthBias" in mat_spec:
        mat.depth_bias = float(mat_spec["depthBias"])
    if "anisotropy" in mat_spec:
        mat.anisotropy = float(mat_spec["anisotropy"])
    return Batch(
        pos,
        normal,
        mesh.uv,
        # 建築形状の頂点属性は摩耗・汚れ・AO のマスク。RGB 乗算には使わない。
        np.ones_like(mesh.color),
        mesh.ids,
        mat,
        False,
        "",
        tangent=tangent,
        glass=glass_cfg,
    )


class Scene:
    quality = None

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
        if "v4" in doc:
            from v4 import Quality
            self.quality = Quality(self, doc["v4"])
            self.quality.defaults(doc)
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
        self.post = PostStack(doc.get("post", []), self) if "post" in doc or self.overlays or self.mastering or self.quality else None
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
                use_v2_shape = (
                    n["shape"] in ("arch", "ring", "frame")
                    or "bevel" in n
                    or "material" in n
                    or "aoReceive" in n
                )
                if use_v2_shape:
                    self.shapes[key] = _build_v2_shape(n, self.quality)
                else:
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
        self.gi_probe_spec = self.doc.get("giProbe")
        self._gi_probe_env = None
        self.decals_spec = self.doc.get("decals", [])
        self._decal_batches = None
        self.capsule_ao_spec = self.doc.get("capsuleAo")
        self.gtao_spec = self.doc.get("gtao")
        self.callouts_spec = self.doc.get("callouts", [])
        self._callout_cache = {}
        self.letterbox_spec = self.doc.get("letterbox")
        self._cloth_states = {}
        self.aov_mattes_spec = self.doc.get("aovMattes")
        self.volume_v3_spec = self.doc.get("volumeV3")
        self.clones = {}
        for ckey, cnode in self.nodes.items():
            if "cloneOf" in cnode:
                src_key = cnode["cloneOf"]
                require(
                    src_key in self.node_models,
                    f"$.nodes.{ckey}.cloneOf",
                    f"cloneOf の参照先モデルが存在しません: {src_key}",
                )
                self.clones[ckey] = (src_key, int(cnode.get("frameOffset", 0)))
        self.instanced_arrays_spec = self.doc.get("instancedArrays") or {}
        self._instanced_sources = {}
        for ia_key, ia_spec in self.instanced_arrays_spec.items():
            if "shape" in ia_spec:
                self._instanced_sources[ia_key] = [_build_v2_shape(ia_spec, self.quality)]
            elif "model" in ia_spec:
                ia_asset = self.asset(ia_spec["model"], f"$.instancedArrays.{ia_key}.model")
                if ia_asset not in self.models:
                    ia_m = Model(ia_asset)
                    ia_m.pbr = self.pbr is not None
                    self.models[ia_asset] = ia_m
                self._instanced_sources[ia_key] = list(self.geometry(self.models[ia_asset]))

        if self.quality:
            self.quality.validate()

    def evaluated(self, group, value, frame):
        if self.timeline is None:
            return value
        return self.timeline.apply(group,value,frame)

    def post_at(self, frame, camera=None):
        if self.post is None:
            return None
        stages = self.evaluated("post", self.post.stages, frame)
        modified = False
        if self.post.needs_depth:
            for i, stage in enumerate(stages):
                if stage["op"] == "dof":
                    extra = {}
                    if "focusNode" in stage:
                        point = self.anchor_at(stage["focusNode"], stage.get("focusBone"), frame)
                        extra["_focusPoint"] = point.tolist()
                    if camera is not None:
                        if "lensMm" in camera and "focalLengthMm" not in stage:
                            extra["focalLengthMm"] = float(camera["lensMm"])
                        if "sensorWidthMm" in camera and "sensorWidthMm" not in stage:
                            extra["sensorWidthMm"] = float(camera["sensorWidthMm"])
                        if "fStop" in camera:
                            extra["fStop"] = float(camera["fStop"])
                        if "dofBlades" in camera:
                            extra["blades"] = int(camera["dofBlades"])
                            extra["_v2_dof"] = True
                        if "dofBladeness" in camera:
                            extra["bladeness"] = float(camera["dofBladeness"])
                            extra["_v2_dof"] = True
                        if "_focusPoint" in camera:
                            extra["_focusPoint"] = camera["_focusPoint"]
                            extra["_v2_dof"] = True
                    if extra:
                        if not modified:
                            stages = list(stages)
                            modified = True
                        stages[i] = stage | extra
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
            vd = self.nodes[key].get("vowelDamping")
            if vd:
                from expression import apply_anime_vowel_damping
                vd_kw = vd if isinstance(vd, dict) else {}
                weights = apply_anime_vowel_damping(weights, **vd_kw)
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
            mip_cache=self.quality.mips if self.quality else None,
            filter_taps=self.quality.filter_taps if self.quality else 1,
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
        use_tangents = bool(self.full_mtoon or self.pbr is not None)
        options = {"with_tangents": use_tangents, "with_v2": True}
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
            if use_tangents:
                tangent, normal_uv, faces = extra[:3] if len(extra) >= 3 else (None, None, None)
                onrm, ow, _cpu_r = extra[3:6] if len(extra) >= 6 else (None, None, None)
            else:
                tangent, normal_uv, faces = None, None, None
                onrm, ow, _cpu_r = extra[:3] if len(extra) >= 3 else (None, None, None)
            if materials and mid in materials:
                mat, uv = shade(mat, uv, materials[mid])
            mats_doc = model.doc.get("materials", [])
            mat_name = (
                str(mats_doc[mid].get("name", ""))
                if (mid is not None and 0 <= mid < len(mats_doc))
                else ""
            )
            batch = Batch(
                pos, normal, uv, color, ids, mat, mirror, "",
                tangent, normal_uv, slot=mid,
                outline_normal=onrm, outline_width=ow,
                mat_name=mat_name,
            )
            for surface in material_uv_batches(batch, faces):
                yield surface
                if mat.mode == 3 and mat.outline_mode and mat.outline_width > 0:
                    outline = type(mat).from_buffer_copy(surface.mat)
                    outline.images = surface.mat.images
                    outline.mode, outline.double_sided = 4, 0
                    yield Batch(
                        surface.pos, surface.normal, surface.uv, surface.color, surface.ids,
                        outline, not mirror, "", slot=mid,
                        outline_normal=surface.outline_normal, outline_width=surface.outline_width,
                        mat_name=surface.mat_name,
                    )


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
        n_cfg = self.nodes.get(key, {})
        jcm_list = list(n_cfg.get("jcmDrivers") or ())
        if n_cfg.get("jcmPreset") == "humanoid6":
            jcm_list = list(_HUMANOID6_JCM) + jcm_list
        if jcm_list:
            jcm_w = evaluate_jcm_weights(model, worlds, jcm_list)
            if jcm_w:
                weights = dict(weights) if weights is not None else {}
                meshes_doc = model.doc.get("meshes", [])
                nodes_doc = model.doc.get("nodes", [])
                for nidx, wvec in jcm_w.items():
                    if nidx in weights:
                        weights[nidx] = np.clip(np.asarray(weights[nidx], dtype=np.float64) + wvec, 0.0, 1.0)
                    else:
                        midx = nodes_doc[nidx].get("mesh") if 0 <= nidx < len(nodes_doc) else None
                        default_w = (
                            meshes_doc[midx].get("weights")
                            if (midx is not None and 0 <= midx < len(meshes_doc))
                            else None
                        )
                        if default_w and len(default_w) == len(wvec):
                            weights[nidx] = np.clip(np.asarray(default_w, dtype=np.float64) + wvec, 0.0, 1.0)
                        else:
                            weights[nidx] = wvec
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
        if self.quality:
            # 隣接フレームの再投影と静的ベイクも依存先。外部画像の差し替えを含む。
            inputs["v4"] = [self.scene_hash, self.hashes, frame]
        for key in ("giProbe", "capsuleAo", "gtao"):
            if key in self.doc:
                inputs[key] = self.doc[key]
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
        if self.aov_mattes_spec:
            inputs["aovMattes"] = self.aov_mattes_spec
        if self.volume_v3_spec:
            inputs["volumeV3"] = self.evaluated("volumeV3", self.volume_v3_spec, frame)
        if self.instanced_arrays_spec:
            inputs["instancedArrays"] = self.instanced_arrays_spec
        if self.clones:
            inputs["clones"] = {k: list(v) for k, v in self.clones.items()}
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
        if "lensMm" in camera:
            camera = dict(camera)
            camera["fov"] = camera_motion.lens_mm_to_fov_deg(
                camera["lensMm"],
                camera.get("sensorWidthMm", 36.0),
                self.w / self.h,
            )
            camera["_aspect"] = self.w / self.h
        # ピント呼吸防止: focusTarget / focusNode / focusBone は平滑化前の実座標から算出
        # （with_motion=False のアンカー評価では再入防止のためスキップ）
        if with_motion:
            camera = self._resolve_camera_focus(camera, frame)
        if with_motion and any(k in camera for k in ("motion","shake","followRadius","follow","handheld","rig","smoothTrackFrames")):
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
            elif "targetNode" in camera and "smoothTrackFrames" in camera:
                sample = partial(self.anchor_at, camera["targetNode"], camera.get("targetBone"))
                anchor = camera_motion.smooth_track_gaussian(
                    frame, shot["start"], end, camera["smoothTrackFrames"], sample
                )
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
            # 波紋が流れる場合、またはリップルイベントがある場合は時刻を渡す。
            if any(r.get("ripple", {}).get("speed") or r.get("rippleEvents") for r in light["reflectors"]):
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

    def frame_geometry(self, frame, *, out_camera_state=None):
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
                    norm_cfg = self.nodes[key].get("normalize")
                    norm_mat = None
                    if norm_cfg and geometry:
                        from procedural_pbr import normalize_glb_batches
                        all_pos = np.concatenate(
                            [np.asarray(b.pos, dtype=np.float64) for b in geometry], axis=0
                        )
                        bmin = all_pos.min(axis=0)
                        bmax = all_pos.max(axis=0)
                        h_m = norm_cfg.get("heightMeters")
                        gp = bool(norm_cfg.get("groundPivot", True))
                        n_scale = float(h_m) / float(bmax[1] - bmin[1]) if (h_m is not None and (bmax[1] - bmin[1]) > 1e-12) else 1.0
                        norm_mat = np.eye(4, dtype=np.float64)
                        norm_mat[0, 0] = norm_mat[1, 1] = norm_mat[2, 2] = n_scale
                        if gp:
                            norm_mat[0, 3] = -0.5 * (float(bmin[0]) + float(bmax[0])) * n_scale
                            norm_mat[1, 3] = -float(bmin[1]) * n_scale
                            norm_mat[2, 3] = -0.5 * (float(bmin[2]) + float(bmax[2])) * n_scale
                        geometry = normalize_glb_batches(
                            geometry,
                            height_meters=h_m,
                            ground_pivot=gp,
                            roughness_range=tuple(norm_cfg["roughnessRange"]) if "roughnessRange" in norm_cfg else None,
                            albedo_clamp=tuple(norm_cfg["albedoClamp"]) if "albedoClamp" in norm_cfg else None,
                        )
                    anchor_placement = placement @ norm_mat if norm_mat is not None else placement
                    if key == target_node and "targetBone" in cam:
                        joint = self.bones(self.node_models[key])[cam["targetBone"]][
                            "node"
                        ]
                        anchor = anchor_placement @ pose[joint]
                    if visible[key]:
                        if actor_poses is not None:
                            actor_poses[key] = pose, anchor_placement
                        placed_node = place_many(geometry, placement, key)
                        sb_cfg = self.nodes[key].get("surfaceBind")
                        if sb_cfg and len(placed_node) >= 2:
                            from render import SurfaceBind
                            src_idx = int(sb_cfg.get("sourceSlot", 0))
                            dst_idx = int(sb_cfg.get("targetSlot", 1))
                            binds_raw = sb_cfg.get("binds")
                            if binds_raw and 0 <= src_idx < len(placed_node) and 0 <= dst_idx < len(placed_node):
                                src_b = placed_node[src_idx]
                                dst_b = placed_node[dst_idx]
                                n_b = min(len(dst_b.pos), len(binds_raw))
                                b_arr = (SurfaceBind * n_b)()
                                for bi in range(n_b):
                                    t_i, w0, w1, w2, d_o = binds_raw[bi]
                                    b_arr[bi] = SurfaceBind(int(t_i), float(w0), float(w1), float(w2), float(d_o))
                                new_pos = dst_b.pos.copy()
                                new_nrm = dst_b.normal.copy()
                                get_lib().apply_surface_bind(
                                    new_pos.ctypes.data, new_nrm.ctypes.data,
                                    src_b.pos.ctypes.data, src_b.ids.ctypes.data,
                                    b_arr, n_b,
                                )
                                placed_node[dst_idx] = replace(dst_b, pos=new_pos, normal=new_nrm)
                        xpbd_cfg = self.nodes[key].get("clothXpbd")
                        if xpbd_cfg and placed_node:
                            from render import CapsuleCollider, ClothEdge
                            t_slot = int(xpbd_cfg.get("targetSlot", 0))
                            if 0 <= t_slot < len(placed_node):
                                cb = placed_node[t_slot]
                                n_v = len(cb.pos)
                                if "weights" in xpbd_cfg:
                                    weights = np.ascontiguousarray(
                                        xpbd_cfg["weights"], dtype=np.float32
                                    )
                                    require(
                                        weights.shape == (n_v,)
                                        and bool(np.all(np.isfinite(weights))),
                                        f"$.nodes.{key}.clothXpbd.weights",
                                        f"weights は頂点数 {n_v} と一致する有限値配列にしてください",
                                    )
                                else:
                                    weights = np.ones(n_v, dtype=np.float32)
                                pos_cur = cb.pos.copy()
                                vel_cur = np.zeros_like(pos_cur)
                                edges_raw = xpbd_cfg.get("edges", [])
                                e_arr = (ClothEdge * len(edges_raw))(
                                    *(ClothEdge(int(a), int(b), float(rl)) for a, b, rl in edges_raw)
                                ) if edges_raw else None
                                caps_raw = xpbd_cfg.get("capsules", [])
                                c_arr = (CapsuleCollider * len(caps_raw))(
                                    *(CapsuleCollider(tuple(c["a"]), tuple(c["b"]), float(c["r"])) for c in caps_raw)
                                ) if caps_raw else None
                                get_lib().cloth_xpbd_step(
                                    pos_cur.ctypes.data, vel_cur.ctypes.data, cb.pos.ctypes.data,
                                    weights.ctypes.data, e_arr, n_v, len(edges_raw),
                                    c_arr, len(caps_raw),
                                    1.0 / float(self.fps),
                                    float(xpbd_cfg.get("gravityY", -9.81)),
                                    float(xpbd_cfg.get("damping", 0.04)),
                                    float(xpbd_cfg.get("compliance", 1e-4)),
                                    float(xpbd_cfg.get("tetherStiffness", 0.2)),
                                    float(xpbd_cfg.get("maxDeviation", 0.08)),
                                    int(xpbd_cfg.get("substeps", 8)),
                                )
                                placed_node[t_slot] = replace(cb, pos=pos_cur)
                        batches.extend(placed_node)
            elif key in self.clones and visible[key]:
                src_key, f_off = self.clones[key]
                cf = float(np.clip(float(frame) + float(f_off), 0.0, float(max(0, self.frames - 1))))
                c_active_all = self.frame_inputs(cf, with_motion=False)[5]
                c_active = c_active_all.get(src_key)
                c_expr = self.expression_inputs(src_key, cf, cam)
                c_geom, _c_pose, c_offset = self.actor(
                    src_key, c_active, c_expr, world, frame=cf
                )
                c_place = world.copy()
                c_place[:3, 3] += world[:3, 1] * c_offset
                batches.extend(place_many(c_geom, c_place, key))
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
        if self.instanced_arrays_spec:
            from instanced_array import evaluate_instance_transforms, pack_instanced_batches
            for ia_key, ia_spec in self.instanced_arrays_spec.items():
                vis_range = ia_spec.get("visible")
                if vis_range is not None and not (vis_range[0] <= frame < vis_range[1]):
                    continue
                src_b = self._instanced_sources.get(ia_key)
                if not src_b:
                    continue
                tfs = evaluate_instance_transforms(ia_spec, frame, self.fps)
                batches.extend(pack_instanced_batches(src_b, tfs, ia_key))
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
                roll_deg=float(cam.get("roll", 0.0)),
                lens_shift=tuple(cam.get("lensShift", (0.0, 0.0))),
            )
        if self.decals_spec:
            if self._decal_batches is None:
                from procedural_pbr import apply_decal_spec
                self._decal_batches = [apply_decal_spec(d)["batch"] for d in self.decals_spec]
            batches.extend(self._decal_batches)
        if out_camera_state is not None:
            out_camera_state["camera"] = cam
            out_camera_state["eye"] = np.asarray(eye, dtype=np.float64).tolist()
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
        if self.quality:
            batches = self.quality.style(batches)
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

    def _resolve_camera_focus(self, camera, frame):
        if "focusTarget" in camera:
            return dict(camera, _focusPoint=list(camera["focusTarget"]))
        if "focusNode" in camera:
            fp = self.anchor_at(camera["focusNode"], camera.get("focusBone"), frame)
            return dict(camera, _focusPoint=fp.tolist())
        return camera

    def _get_environment(self, frame, batches, light):
        if self.quality:
            bound = self.quality.bind(frame, batches, light)
            if bound is not None:
                return bound
        if self.gi_probe_spec is not None:
            if self._gi_probe_env is None:
                from gi_probe import bake_static_probe, probe_to_ibl_map
                spec = self.gi_probe_spec
                # 描画順に依存しない決定論ベイクのため、常にフレーム 0 の静的ジオメトリ＆ライトでベイク
                if frame == 0:
                    src_batches, src_light = batches, light
                else:
                    _, _, src_light, _, src_batches, _, _ = self.frame_geometry(0)
                static_b = [
                    b
                    for b in src_batches
                    if b.glass is None
                    and b.owner in self.nodes
                    and self._is_transform_static(b.owner)
                    and b.owner not in self.clips
                ]
                probe = bake_static_probe(
                    static_b,
                    src_light.get("lights", []),
                    spec.get("position", [0.0, 1.5, 0.0]),
                    spec.get("boxMin", [-5.0, 0.0, -5.0]),
                    spec.get("boxMax", [5.0, 4.0, 5.0]),
                    face_size=int(spec.get("faceSize", 32)),
                    cache_dir=spec.get("cacheDir"),
                )
                self._gi_probe_env = probe_to_ibl_map(probe, parallax=False)
            return self._gi_probe_env, float(self.gi_probe_spec.get("intensity", 1.0))
        if self.ibl:
            return self.ibl.native(), self.evaluated("pbr", self.pbr or {}, frame).get("intensity", 1.0)
        if self.pbr is not None:
            return direct_lut(), self.evaluated("pbr", self.pbr or {}, frame).get("intensity", 1.0)
        return None, 1.0

    def _active_callouts(self, frame):
        if not self.callouts_spec:
            return None
        from PIL import Image, ImageDraw, ImageFont
        from text_overlay import FontRaster, Tile
        active = []
        for idx, spec in enumerate(self.callouts_spec):
            s_f = int(spec.get("start", 0))
            e_f = int(spec.get("end", self.frames))
            if not (s_f <= frame < e_f):
                continue
            text = str(spec.get("text", ""))
            fsize = max(8, int(spec.get("fontSize", 96)))
            col = tuple(float(c) for c in spec.get("color", [1.0, 1.0, 1.0]))
            key = (idx, text, fsize, col, bool(spec.get("vertical", False)))
            tile = self._callout_cache.get(key)
            if tile is None:
                if spec.get("vertical", False):
                    import lyrics_solver
                    font_path = (
                        self.asset(spec["font"], f"$.callouts[{idx}].font")
                        if "font" in spec
                        else None
                    )
                    if font_path is None:
                        raise SceneError(f"$.callouts[{idx}].font", "縦書きコールアウトには font が必要です")
                    fr = FontRaster(font_path.read_bytes(), 0)
                    vstyle = {
                        "size": float(fsize) / max(1.0, float(self.h)),
                        "stroke": float(spec.get("strokeWidth", 0.0)) / max(1.0, float(self.h)),
                        "padding": 0.004,
                        "shadow": [0.002, 0.002],
                        "color": list(col),
                        "strokeColor": [0.02, 0.03, 0.06],
                        "shadowColor": [0.0, 0.0, 0.0, 0.65],
                        "background": [0.0, 0.0, 0.0, 0.0],
                    }
                    tile = lyrics_solver.raster_vertical_text(fr, text, vstyle, self.w, self.h)
                else:
                    if "font" in spec:
                        font_path = self.asset(spec["font"], f"$.callouts[{idx}].font")
                        font = ImageFont.truetype(str(font_path), fsize)
                    else:
                        try:
                            font = ImageFont.load_default(size=fsize)
                        except TypeError:
                            font = ImageFont.load_default()
                    tmp_img = Image.new("L", (4, 4), 0)
                    stroke_w = int(round(float(spec.get("strokeWidth", 0.0))))
                    bbox = ImageDraw.Draw(tmp_img).textbbox((0, 0), text, font=font, stroke_width=stroke_w)
                    tw = max(4, int(bbox[2] - bbox[0]) + 8)
                    th = max(4, int(bbox[3] - bbox[1]) + 8)
                    canvas = Image.new("L", (tw, th), 0)
                    ImageDraw.Draw(canvas).text(
                        (4 - bbox[0], 4 - bbox[1]),
                        text,
                        fill=255,
                        font=font,
                        stroke_width=stroke_w,
                        stroke_fill=255,
                    )
                    from text_overlay import linear as _srgb_linear
                    alpha2d = np.asarray(canvas, dtype=np.float32) / 255.0
                    alpha = alpha2d[..., None]
                    lin_col = _srgb_linear(col)
                    rgb = (alpha * lin_col[None, None, :]).astype(np.float32)
                    tile = Tile(rgb=rgb, alpha=alpha, mask=alpha.copy())
                self._callout_cache[key] = tile
            tw = tile.alpha.shape[1]
            th = tile.alpha.shape[0]
            x = int(spec.get("x", (self.w - tw) // 2))
            y = int(spec.get("y", (self.h - th) // 2))
            active.append({
                "tile": tile,
                "x": x,
                "y": y,
                "z_text": spec.get("zText", 0.85),
                "hdr_gain": float(spec.get("hdrGain", 1.6)),
                "chroma_px": float(spec.get("chromaPx", 4.0)),
                "hdr_mode": bool(spec.get("hdrMode", True)),
                "matte": spec.get("matte"),
            })
        return active or None

    def _resolve_volume_v3(self, frame, cam, *, eye_override=None):
        if not self.volume_v3_spec:
            return None
        spec = self.evaluated("volumeV3", self.volume_v3_spec, frame)
        out = dict(spec)
        out["time"] = float(frame) / float(max(1, self.fps))
        if eye_override is not None:
            out["eye"] = eye_override
        elif cam is not None and "eye" in cam:
            out["eye"] = cam["eye"]
        return out

    def _resolve_capsule_ao(self):
        if not self.capsule_ao_spec or not self.capsule_ao_spec.get("enabled", True):
            return None, 0.0
        caps = self.capsule_ao_spec.get("capsules") or []
        return caps, float(self.capsule_ao_spec.get("strength", 0.5))

    def _panel_camera(self, pspec, pf):
        cam_spec = self.doc["cameras"][pspec["camera"]]
        cam_eval = self.evaluated(("cameras", pspec["camera"]), cam_spec | self.cameras[pspec["camera"]].at(pf), pf)
        cam_eval = self._resolve_camera_focus(cam_eval, pf)
        fov = (
            camera_motion.lens_mm_to_fov_deg(cam_eval["lensMm"], cam_eval.get("sensorWidthMm", 36.0), self.w / self.h)
            if "lensMm" in cam_eval
            else cam_eval["fov"]
        )
        ls = tuple(pspec.get("lensShift", cam_eval.get("lensShift", (0.0, 0.0))))
        mvp_p = camera_matrix(
            cam_eval["eye"], cam_eval["target"], fov, self.w / self.h,
            cam_eval.get("near", 0.02), cam_eval.get("far", 100),
            roll_deg=float(cam_eval.get("roll", 0.0)), lens_shift=ls,
        )
        return cam_eval, mvp_p

    def _render_split_screen(self, frame, index, shot, finishing=None):
        from scene_draw import composite_split_screen
        split = shot["splitScreen"]
        panels = split["panels"]
        n_panels = len(panels)
        mode = split.get("mode", "vertical")
        slash_deg = float(split.get("slashAngleDeg", 15.0))
        div_w = float(split.get("dividerWidthPx", 2.0))
        div_col = tuple(split.get("dividerColor", [1.0, 1.0, 1.0]))
        tier = "draft" if (self.profile and self.profile.get("name") == "draft") or (self.samples == 1 and self.h <= 540) else "scene"
        ao_caps, ao_str = self._resolve_capsule_ao()
        callouts = self._active_callouts(frame)
        letterbox = shot.get("letterbox") or self.letterbox_spec
        base_post = self.post_at(frame)
        if finishing is not None:
            base_post = (base_post or PostStack([], self)).for_master(*finishing)
        slope = float(np.tan(np.deg2rad(slash_deg))) if mode in ("diagonal_slash", "slash") else 0.0
        half_span = abs(slope) * (self.h * 0.5)
        cuts = [self.w * (k / float(n_panels)) for k in range(1, n_panels)]

        panel_hdrs = []
        panel_mattes = []
        panel_skin = []
        seen_all = set()
        for pi, pspec in enumerate(panels):
            pf = int(np.clip(round(frame + float(pspec.get("frameOffset", 0))), 0, self.frames - 1))
            if self.quality:
                result = self.quality.render(pf, panel=pspec, callouts=callouts)
                panel_hdrs.append(result.hdr)
                if result.skin is not None:
                    panel_skin.append(result.skin)
                if result.mattes:
                    panel_mattes.append(result.mattes)
                seen_all.update(result.seen)
                continue
            _, _, light, background, batches, _, subjects = self.frame_geometry(pf)
            cam_eval, mvp_p = self._panel_camera(pspec, pf)
            # パネルが覆う最小タイルシザー矩形（境界アンチエイリアス＋DOF 余裕込み）
            pad = max(16, int(math.ceil(half_span + div_w + 16)))
            x_lo = 0 if pi == 0 else max(0, int(math.floor(cuts[pi - 1] - pad)))
            x_hi = self.w if pi == n_panels - 1 else min(self.w, int(math.ceil(cuts[pi] + pad)))
            env_map, env_str = self._get_environment(pf, batches, light)
            panel_post = self.post_at(pf, camera=cam_eval)
            pm = {} if self.aov_mattes_spec else None
            hdr_p, seen_p = draw_scene(
                batches, mvp_p, self.w, self.h, self.samples, background, light, subjects,
                post=panel_post, frame=pf, environment=env_map, environment_strength=env_str,
                pixel_shading=self.pixel_shading,
                scissor=(x_lo, 0, x_hi, self.h),
                ao_capsules=ao_caps, ao_strength=ao_str, gtao=self.gtao_spec,
                tier=tier, callouts=callouts, hdr_only=True, return_hdr=True,
                aov_mattes_spec=self.aov_mattes_spec,
                out_mattes=pm,
                volume_v3=self._resolve_volume_v3(pf, cam_eval),
            )
            panel_hdrs.append(hdr_p)
            if pm is not None:
                panel_mattes.append(pm)
            seen_all |= seen_p

        comp_hdr = composite_split_screen(
            panel_hdrs, mode=mode, slash_angle_deg=slash_deg,
            divider_width_px=div_w, divider_color=div_col,
        )
        comp_mattes = None
        if panel_mattes and self.aov_mattes_spec:
            comp_mattes = {}
            for m_name in self.aov_mattes_spec:
                m_panels = [
                    np.repeat(pm[m_name][..., None], 3, axis=2) for pm in panel_mattes
                ]
                m_comp = composite_split_screen(
                    m_panels, mode=mode, slash_angle_deg=slash_deg,
                    divider_width_px=0.0, divider_color=(0.0, 0.0, 0.0),
                )
                comp_mattes[m_name] = np.clip(m_comp[..., 0], 0.0, 1.0).astype(np.float32)
        rgb = np.empty((self.h, self.w, 3), np.uint8)
        lib = get_lib()
        skin = None
        if panel_skin:
            skin = composite_split_screen(
                [np.repeat(mask[..., None], 3, axis=2) for mask in panel_skin],
                mode=mode, slash_angle_deg=slash_deg, divider_width_px=0,
                divider_color=(0., 0., 0.),
            )[..., 0]
        if base_post is not None:
            base_post.apply(
                lib, comp_hdr, rgb, frame,
                tier=tier, letterbox=letterbox, aov_mattes=comp_mattes, start_after_hdr_fx=True,
                skin_mask=skin, distortion=self.quality.distortion if self.quality else 0,
            )
        else:
            lib.post_encode(comp_hdr.ctypes.data, rgb.ctypes.data, self.w, self.h, 0, 0, frame)
            if letterbox:
                from text_overlay import apply_letterbox
                np.copyto(
                    rgb,
                    apply_letterbox(
                        rgb,
                        aspect=letterbox.get("aspect"),
                        slit_open=letterbox.get("slitOpen"),
                        center_y=float(letterbox.get("centerY", 0.5)),
                        feather_px=float(letterbox.get("featherPx", 0.0)),
                    ),
                )
        return rgb

    def frame(self, frame, *, finishing=None):
        if self.quality:
            require(type(frame) is int and 0 <= frame < self.frames, "$.frame", "整数の出力フレーム番号が必要です")
            index = np.searchsorted([s["start"] for s in self.shots], frame, side="right") - 1
            shot = self.evaluated("shots", self.shots, frame)[index]
            if shot.get("splitScreen"):
                return self._render_split_screen(frame, index, shot, finishing)
            return self.quality.render(frame, finishing, callouts=self._active_callouts(frame))
        if self.motion_blur is not None:
            return self.motion_blur.render(frame, finishing)
        cam_state = {}
        index, shot, light, background, batches, mvp, subjects = self.frame_geometry(frame, out_camera_state=cam_state)
        if shot.get("splitScreen"):
            return self._render_split_screen(frame, index, shot, finishing=finishing)
        cam = cam_state.get("camera")
        eye_override = cam_state.get("eye")
        post = self.post_at(frame, camera=cam)
        if finishing is not None:
            post = (post or PostStack([], self)).for_master(*finishing)
        env_map, env_str = self._get_environment(frame, batches, light)
        ao_caps, ao_str = self._resolve_capsule_ao()
        callouts = self._active_callouts(frame)
        letterbox = shot.get("letterbox") or self.letterbox_spec
        tier = "draft" if (self.profile and self.profile.get("name") == "draft") or (self.samples == 1 and self.h <= 540) else "scene"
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
                environment=env_map,
                environment_strength=env_str,
                pixel_shading=self.pixel_shading,
                ao_capsules=ao_caps,
                ao_strength=ao_str,
                gtao=self.gtao_spec,
                tier=tier,
                callouts=callouts,
                letterbox=letterbox,
                aov_mattes_spec=self.aov_mattes_spec,
                volume_v3=self._resolve_volume_v3(frame, cam, eye_override=eye_override),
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
