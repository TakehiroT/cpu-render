"""VRM頭・目の姿勢と材質選択から、フレーム独立な顔ルックを組み立てる。"""

from dataclasses import replace
import re

import numpy as np

from scene_io import require


def merge(base, update):
    if update is False:
        return False
    result = dict(base or {})
    for key, value in update.items():
        result[key] = (result.get(key, {}) | value) if isinstance(value, dict) else value
    return result


class FaceRig:
    def __init__(self, scene):
        self.scene = scene
        self.specs = {}
        for key, node in scene.nodes.items():
            spec = node.get("faceLook", scene.doc.get("faceLook", False))
            if "faceLook" in node and spec is not False:
                spec = merge(scene.doc.get("faceLook"), spec)
            if spec is False:
                continue
            if key not in scene.node_models and "faceLook" not in node:
                continue
            require(key in scene.node_models and scene.full_mtoon, "$.faceLook",
                    "faceLookにはmtoon:trueとVRMモデルが必要です")
            model = scene.node_models[key]
            if "head" not in scene.bones(model) and "faceLook" not in node:
                continue
            require("head" in scene.bones(model), "$.faceLook", "VRMのheadボーンが必要です")
            names = {m.get("name", "") for m in model.doc.get("materials", [])}
            for field in ("faceMaterials", "eyeMaterials", "hairMaterials", "materials"):
                require(set(spec.get(field, [])) <= names, "$.faceLook." + field,
                        "モデルに存在しない材質名です")
            self.specs[key] = spec

    def apply(self, batches, actor_poses):
        output = []
        contexts = {}
        for batch in batches:
            spec = self.specs.get(batch.owner)
            if spec is None or batch.slot is None or batch.mat.mode != 3:
                output.append(batch)
                continue
            model = self.scene.node_models[batch.owner]
            name = model.doc["materials"][batch.slot].get("name", "")
            local = merge(spec, spec.get("materials", {}).get(name, {}))
            role = local.get("role")
            if self.scene.quality:
                custom = self.scene.quality.character.get("materials", {}).get(name, {})
                if "role" in custom:
                    role = {"skin": "face"}.get(custom["role"], custom["role"])
            if role is None:
                for field, candidate, pattern in (("eyeMaterials", "eye", r"iris|pupil|瞳"),
                                                   ("hairMaterials", "hair", r"hair|bang|髪"),
                                                   ("faceMaterials", "face", r"face|skin|顔|肌")):
                    matched = name in spec[field] if field in spec else re.search(pattern, name, re.I)
                    if matched:
                        role = candidate
                        break
            if role not in ("face", "eye", "hair"):
                output.append(batch)
                continue
            mat = type(batch.mat).from_buffer_copy(batch.mat)
            mat.images = batch.mat.images
            face = mat.face
            face.role = {"face": 1, "eye": 2, "hair": 3}[role]
            if role == "hair":
                output.append(replace(batch, mat=mat))
                continue
            if batch.owner not in contexts:
                pose, placement = actor_poses[batch.owner]
                bones = self.scene.bones(model)
                head = placement @ pose[bones["head"]["node"]]
                basis = head[:3, :3] / np.linalg.norm(head[:3, :3], axis=0)
                # 頭・目の間隔からモデルの身長／単位系に追従する。
                scale = 1.
                eyes = [placement @ pose[bones[k]["node"]] for k in ("leftEye", "rightEye") if k in bones]
                if len(eyes) == 2:
                    scale = max(1e-4, np.linalg.norm(eyes[0][:3, 3] - eyes[1][:3, 3]) / .09)
                contexts[batch.owner] = head, basis, scale, eyes
            head, basis, scale, eyes = contexts[batch.owner]
            normal = local.get("normal", {})
            center = head[:3, 3] + basis @ (np.asarray(normal.get("center", [0, .065, 0])) * scale)
            face.center[:] = center
            face.basis[:] = basis.ravel()
            face.radius[:] = np.asarray(normal.get("radius", [.12, .16, .12])) * scale
            face.normal_strength = normal.get("strength", .65) if role == "face" else 0
            catchlight = local.get("catchlight", {})
            face.highlight_strength = catchlight.get("strength", .8) if role == "eye" else 0
            face.highlight_size = catchlight.get("size", .12)
            if role == "eye":
                points = batch.pos[np.unique(batch.ids)]
                center = (points.min(axis=0) + points.max(axis=0)) * .5
                face.center[:] = center - basis[:, 2] * .018 * scale
                face.eye_other[:] = face.center
                if len(eyes) == 2:
                    distance = np.array([np.sum((points-eye[:3, 3])**2, axis=1) for eye in eyes])
                    groups = [points[distance.argmin(axis=0) == i] for i in range(2)]
                    if all(len(group) for group in groups):
                        for field, group in zip((face.center, face.eye_other), groups):
                            field[:] = (group.min(axis=0)+group.max(axis=0))*.5-basis[:, 2]*.018*scale
            shadow = local.get("hairShadow", {})
            face.shadow_offset = shadow.get("offset", .012)
            face.shadow_softness = shadow.get("softness", .002)
            face.shadow_opacity = shadow.get("opacity", .38) if role == "face" else 0
            face.shadow_color[:] = shadow.get("color", [.48, .32, .42])
            output.append(replace(batch, mat=mat))
        return output
