"""VRM 1.0 Expression / VRM 0.x BlendShapeGroup と視線を、状態を持たない純関数として評価する。"""

import math
from dataclasses import dataclass, field

import numpy as np

from render import Material

BLINK = ("blink", "blinkLeft", "blinkRight")
LOOK = ("lookUp", "lookDown", "lookLeft", "lookRight")
MOUTH = ("aa", "ih", "ou", "ee", "oh")
GROUPS = (BLINK, LOOK, MOUTH)
PRESETS = ("happy", "angry", "sad", "relaxed", "surprised", *MOUTH, *BLINK, *LOOK, "neutral")
OVERRIDES = ("overrideBlink", "overrideLookAt", "overrideMouth")
# 描画器が持つ係数だけを書き換える。残りの種別は検査して読み飛ばす。
TOON_COLORS = {
    "shadeColor": ("shadeColorFactor", "shade_factor", [0] * 3),
    "rimColor": ("parametricRimColorFactor", "rim_color", [0] * 3),
    "outlineColor": ("outlineColorFactor", "outline_color", [0] * 3),
    "matcapColor": ("matcapFactor", "matcap_factor", [1] * 3),
}
COLOR_SLOTS = {"color": 4, "emissionColor": 3, **dict.fromkeys(TOON_COLORS, 3)}
VRM0_PRESETS = {
    "joy": "happy",
    "angry": "angry",
    "sorrow": "sad",
    "fun": "relaxed",
    "a": "aa",
    "i": "ih",
    "u": "ou",
    "e": "ee",
    "o": "oh",
    "blink": "blink",
    "blink_l": "blinkLeft",
    "blink_r": "blinkRight",
    "lookup": "lookUp",
    "lookdown": "lookDown",
    "lookleft": "lookLeft",
    "lookright": "lookRight",
    "neutral": "neutral",
}
VRM0_COLORS = {
    "_Color": "color",
    "_EmissionColor": "emissionColor",
    "_ShadeColor": "shadeColor",
    "_RimColor": "rimColor",
    "_OutlineColor": "outlineColor",
}
VRM0_TRANSFORMS = {"_MainTex_ST": (0, 1), "_MainTex_ST_S": (0,), "_MainTex_ST_T": (1,)}


@dataclass
class Expression:
    name: str
    binary: bool = False
    overrides: tuple = ("none", "none", "none")
    morphs: list = field(default_factory=list)
    colors: list = field(default_factory=list)
    transforms: list = field(default_factory=list)
    transform_axes: list = field(default_factory=list)
    ignored: list = field(default_factory=list)


def _vector(value, size, what):
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{what}には有限な{size}成分が必要です")
    return array


def _index(value, count, what):
    if type(value) is not int or not 0 <= value < count:
        raise ValueError(f"{what}が範囲外です: {value}")
    return value


def _linear(srgb):
    c = np.asarray(srgb, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)


def _rotation(matrix):
    linear = np.array(matrix[:3, :3], dtype=float)
    lengths = np.linalg.norm(linear, axis=0)
    if not np.isfinite(lengths).all() or lengths.min() < 1e-12:
        raise ValueError("視線の基準ボーンがゼロスケールです")
    return linear / lengths


def _axis_rotation(axis, degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


class LookAt:
    """頭ボーンの静止姿勢に揃えた座標で、左を正のヨー・上を正のピッチとして視線を測る。"""

    def __init__(self, model, head, eyes, offset, kind, maps, front):
        nodes = model.doc["nodes"]
        if head not in model.world:
            raise ValueError("視線にはシーン階層内のheadボーンが必要です")
        if kind not in ("bone", "expression"):
            raise ValueError(f"未知の視線方式です: {kind}")
        self.head = head
        self.eyes = {}
        self.kind = kind
        self.offset = np.append(_vector(offset, 3, "視線の原点"), 1.0)
        self.maps = {}
        for key, (limit, scale) in maps.items():
            limit, scale = float(limit), float(scale)
            if not (math.isfinite(limit) and math.isfinite(scale)) or limit < 0:
                raise ValueError("視線のレンジマップには0以上の入力上限が必要です")
            self.maps[key] = limit, scale
        self.flip = np.diag([front, 1.0, front])
        self.rest = _rotation(model.world[head])
        self.eye_rest = {}
        parents = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
        for side, eye in eyes.items():
            if eye is None:
                continue
            if eye not in model.world:
                raise ValueError("目のボーンがシーン階層にありません")
            subtree = [eye]
            for node in subtree:
                subtree.extend(nodes[node].get("children", []))
            self.eyes[side] = subtree
            parent = parents.get(eye)
            basis = np.eye(4) if parent is None else model.world[parent]
            self.eye_rest[eye] = parent, np.linalg.solve(basis, model.world[eye])

    def _map(self, key, value):
        limit, scale = self.maps[key]
        if limit == 0:
            return scale if value > 0 else 0.0
        return min(max(value, 0.0), limit) / limit * scale

    def _frame(self, worlds):
        return _rotation(worlds[self.head]) @ self.rest.T

    def angles(self, worlds, target):
        origin = (worlds[self.head] @ self.offset)[:3]
        direction = self.flip @ (
            self._frame(worlds).T @ (np.asarray(target, dtype=float) - origin)
        )
        flat = math.hypot(direction[0], direction[2])
        if not np.isfinite(direction).all() or math.hypot(flat, direction[1]) < 1e-9:
            return 0.0, 0.0
        return (
            math.degrees(math.atan2(direction[0], direction[2])),
            math.degrees(math.atan2(direction[1], flat)),
        )

    def weights(self, yaw, pitch):
        # Expression方式は左右とも外向きのレンジマップを使う。
        return {
            "lookLeft": self._map("outer", yaw),
            "lookRight": self._map("outer", -yaw),
            "lookUp": self._map("up", pitch),
            "lookDown": self._map("down", -pitch),
        }

    def rotate(self, worlds, yaw, pitch, factor=1.0):
        out = dict(worlds)
        frame = self._frame(worlds)
        vertical = (self._map("up", pitch) - self._map("down", -pitch)) * factor
        for side, subtree in self.eyes.items():
            toward, away = ("outer", "inner") if side == "left" else ("inner", "outer")
            horizontal = (self._map(toward, yaw) - self._map(away, -yaw)) * factor
            local = _axis_rotation(1, horizontal) @ _axis_rotation(0, -vertical)
            turn = frame @ self.flip @ local @ self.flip @ frame.T
            eye = subtree[0]
            parent, neutral = self.eye_rest[eye]
            reference = neutral if parent is None else worlds[parent] @ neutral
            turn = turn @ _rotation(reference) @ _rotation(worlds[eye]).T
            pivot = worlds[eye][:3, 3]
            delta = np.eye(4)
            delta[:3, :3] = turn
            delta[:3, 3] = pivot - turn @ pivot
            for node in subtree:
                out[node] = delta @ worlds[node]
        return out


class ExpressionSet:
    def __init__(self, model):
        self.model = model
        self.items = {}
        self.look_at = None
        self.notes = []
        doc = model.doc
        extensions = doc.get("extensions", {})
        self.version = (
            "1.0" if "VRMC_vrm" in extensions else "0.x" if "VRM" in extensions else None
        )
        self.targets = {}
        self.defaults = {}
        self.mesh_nodes = {}
        for node_id in model.world:
            node = doc["nodes"][node_id]
            if "mesh" not in node:
                continue
            mesh = doc["meshes"][node["mesh"]]
            self.targets[node_id] = len(mesh["primitives"][0].get("targets", []))
            self.defaults[node_id] = node.get("weights", mesh.get("weights", []))
            self.mesh_nodes.setdefault(node["mesh"], []).append(node_id)
        self.materials = doc.get("materials", [])
        if self.version == "1.0":
            self._read_vrm1(extensions["VRMC_vrm"])
        elif self.version == "0.x":
            self._read_vrm0(extensions["VRM"])

    def _morph(self, expression, node, index, weight):
        if node not in self.targets:
            raise ValueError(f"{expression.name}: モーフ先がメッシュノードではありません: {node}")
        _index(index, self.targets[node], f"{expression.name}: モーフ番号")
        if not math.isfinite(weight):
            raise ValueError(f"{expression.name}: モーフのweightが有限値ではありません")
        expression.morphs.append((node, index, float(weight)))

    def _color(self, expression, material, kind, target):
        size = COLOR_SLOTS[kind]
        expression.colors.append(
            (material, kind, target[:size] - self._initial(material, kind))
        )

    def _initial(self, material, kind):
        source = self.materials[material]
        if kind == "color":
            value = source.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1] * 4)
        elif kind == "emissionColor":
            value = source.get("emissiveFactor", [0] * 3)
        else:
            field, _, default = TOON_COLORS[kind]
            value = source.get("extensions", {}).get("VRMC_materials_mtoon", {}).get(field, default)
        return _vector(value, COLOR_SLOTS[kind], "材質の初期色")

    def _read_vrm1(self, vrm):
        spec = vrm.get("expressions", {})
        for group in ("preset", "custom"):
            for name, source in spec.get(group, {}).items():
                if (name in PRESETS) != (group == "preset") or name in self.items:
                    raise ValueError(f"Expression名が{group}として不正です: {name}")
                overrides = tuple(source.get(key, "none") for key in OVERRIDES)
                if any(o not in ("none", "block", "blend") for o in overrides):
                    raise ValueError(f"{name}: overrideはnone・block・blendのいずれかです")
                item = Expression(name, bool(source.get("isBinary", False)), overrides)
                for bind in source.get("morphTargetBinds", []):
                    self._morph(item, bind["node"], bind["index"], bind["weight"])
                for bind in source.get("materialColorBinds", []):
                    material = _index(
                        bind["material"], len(self.materials), f"{name}: 材質番号"
                    )
                    if bind["type"] not in COLOR_SLOTS:
                        raise ValueError(f"{name}: 未知の色種別です: {bind['type']}")
                    target = _vector(bind["targetValue"], 4, f"{name}: 色の目標値")
                    self._color(item, material, bind["type"], target)
                for bind in source.get("textureTransformBinds", []):
                    material = _index(
                        bind["material"], len(self.materials), f"{name}: 材質番号"
                    )
                    scale = _vector(bind.get("scale", [1, 1]), 2, f"{name}: UVスケール")
                    offset = _vector(bind.get("offset", [0, 0]), 2, f"{name}: UVオフセット")
                    item.transforms.append((material, scale - 1.0, offset))
                    item.transform_axes.append((1., 1.))
                self.items[name] = item
        look = vrm.get("lookAt")
        bones = vrm.get("humanoid", {}).get("humanBones", {})
        if look is not None and "head" in bones:
            kind = look.get("type", "bone")
            default = 1.0 if kind == "expression" else 10.0

            def range_map(key):
                source = look.get(key, {})
                return source.get("inputMaxValue", 90.0), source.get("outputScale", default)

            self.look_at = LookAt(
                self.model,
                bones["head"]["node"],
                {s: bones.get(s + "Eye", {}).get("node") for s in ("left", "right")},
                look.get("offsetFromHeadBone", [0, 0, 0]),
                kind,
                {
                    "inner": range_map("rangeMapHorizontalInner"),
                    "outer": range_map("rangeMapHorizontalOuter"),
                    "down": range_map("rangeMapVerticalDown"),
                    "up": range_map("rangeMapVerticalUp"),
                },
                1.0,
            )

    def _read_vrm0(self, vrm):
        names = {}
        for i, material in enumerate(self.materials):
            names.setdefault(material.get("name"), []).append(i)
        for source in vrm.get("blendShapeMaster", {}).get("blendShapeGroups", []):
            preset = str(source.get("presetName", "unknown")).lower()
            name = VRM0_PRESETS.get(preset)
            if name is None:
                name = source.get("name")
                if isinstance(name, str) and name.lower() == "surprised":
                    name = "surprised"
                elif not isinstance(name, str) or not name or name in PRESETS:
                    self.notes.append(f"名前を決められないBlendShapeGroupを読み飛ばしました: {name}")
                    continue
            if name in self.items:
                self.notes.append(f"重複するBlendShapeGroupを読み飛ばしました: {name}")
                continue
            item = Expression(name, bool(source.get("isBinary", False)))
            for bind in source.get("binds", []):
                mesh = _index(bind["mesh"], len(self.model.doc["meshes"]), f"{name}: メッシュ番号")
                # VRM 0.xはメッシュ番号と0〜100のweightで指定する。
                for node in self.mesh_nodes.get(mesh, []):
                    self._morph(item, node, bind["index"], bind["weight"] / 100.0)
            for value in source.get("materialValues", []):
                prop = value.get("propertyName")
                if prop not in VRM0_COLORS and prop not in VRM0_TRANSFORMS:
                    item.ignored.append(f"{prop}（描画器が未対応の材質プロパティ）")
                    continue
                target = _vector(value["targetValue"], 4, f"{name}: 材質の目標値")
                for material in names.get(value.get("materialName"), []):
                    if prop in VRM0_COLORS:
                        kind = VRM0_COLORS[prop]
                        # Unityのガンマ色を、glTFの係数と同じリニア値にそろえる。
                        linear = target
                        if getattr(self.model, "full_mtoon", False):
                            linear = np.append(np.power(target[:3], 2.2), target[3])
                        elif kind != "emissionColor":
                            linear = np.append(_linear(target[:3]), target[3])
                        self._color(item, material, kind, linear)
                    else:
                        scale, offset = np.zeros(2), np.zeros(2)
                        for axis in VRM0_TRANSFORMS[prop]:
                            scale[axis] = target[axis] - 1.0
                            offset[axis] = target[2 + axis]
                            if axis == 1:
                                # UnityのV軸は下が原点。glTFの上原点へ移す。
                                offset[axis] = 1.0 - target[3] - target[1]
                        item.transforms.append((material, scale, offset))
                        item.transform_axes.append(tuple(float(i in VRM0_TRANSFORMS[prop]) for i in range(2)))
            self.items[name] = item
        first = vrm.get("firstPerson", {})
        bones = {
            b.get("bone"): b.get("node")
            for b in vrm.get("humanoid", {}).get("humanBones", [])
        }
        if "lookAtTypeName" in first and bones.get("head") is not None:
            kind = {"bone": "bone", "blendshape": "expression"}.get(
                str(first["lookAtTypeName"]).lower()
            )
            if kind is None:
                raise ValueError(f"未知の視線方式です: {first['lookAtTypeName']}")
            default = 1.0 if kind == "expression" else 10.0

            def range_map(key):
                # カーブは線形として扱い、入力上限と出力上限だけを使う。
                source = first.get(key, {})
                return source.get("xRange", 90.0), source.get("yRange", default)

            offset = first.get("firstPersonBoneOffset", {})
            self.look_at = LookAt(
                self.model,
                bones["head"],
                {s: bones.get(s + "Eye") for s in ("left", "right")},
                [offset.get(axis, 0.0) for axis in "xyz"],
                kind,
                {
                    "inner": range_map("lookAtHorizontalInner"),
                    "outer": range_map("lookAtHorizontalOuter"),
                    "down": range_map("lookAtVerticalDown"),
                    "up": range_map("lookAtVerticalUp"),
                },
                # VRM 0.xのモデルは-Zを向く。
                -1.0,
            )

    def resolve(self, weights):
        """入力weightへisBinaryとoverrideを適用し、実効weightと分類ごとの残存率を返す。"""
        unknown = sorted(set(weights) - self.items.keys())
        if unknown:
            raise ValueError(f"モデルにないExpressionです: {unknown}")
        output = {}
        amounts = {}
        for name, item in self.items.items():
            weight = min(1.0, max(0.0, float(weights.get(name, 0.0))))
            if item.binary:
                weight = 1.0 if weight > 0.5 else 0.0
            output[name] = weight
            amounts[name] = [
                (1.0 if weight > 0 else 0.0)
                if mode == "block"
                else (weight if mode == "blend" else 0.0)
                for mode in item.overrides
            ]

        # VRM 1.0 の Procedural override では同分類の指定は無効。ボーン視線も同じ値を使う。
        remaining = [
            max(0.0, 1.0 - sum(a[i] for name, a in amounts.items() if name not in group))
            for i, group in enumerate(GROUPS)
        ]

        actual = {}
        for name, weight in output.items():
            for category, group in enumerate(GROUPS):
                # 同じ分類からのoverrideは無効。
                if weight and name in group:
                    weight *= remaining[category]
            if self.items[name].binary and weight < 1.0:
                weight = 0.0
            actual[name] = weight
        return actual, {
            "blink": remaining[0],
            "lookAt": remaining[1],
            "mouth": remaining[2],
        }

    def state(self, actual, base=None):
        """実効weightから、ノードごとのモーフweightと材質ごとの係数を作る。"""
        morphs = {}
        sums = {}
        for name, item in self.items.items():
            weight = actual.get(name, 0.0)
            if not weight:
                continue
            for node, index, scale in item.morphs:
                values = morphs.get(node)
                if values is None:
                    values = morphs[node] = np.zeros(self.targets[node])
                    source = self.defaults[node]
                    if base is not None and node in base:
                        source = base[node]
                    source = np.asarray(source, dtype=float).ravel()[: len(values)]
                    values[: len(source)] = source
                values[index] += scale * weight
            for material, kind, delta in item.colors:
                slot = sums.setdefault(material, {})
                slot[kind] = slot.get(kind, 0.0) + delta * weight
            for (material, scale, offset), axes in zip(item.transforms, item.transform_axes, strict=True):
                slot = sums.setdefault(material, {})
                slot["transform_weight"] = slot.get("transform_weight", 0.) + np.asarray(axes) * weight
                slot["scale"] = slot.get("scale", 0.0) + scale * weight
                slot["offset"] = slot.get("offset", 0.0) + offset * weight
        materials = {}
        for material, slot in sums.items():
            out = materials[material] = {}
            for kind in COLOR_SLOTS:
                if kind in slot:
                    value = np.maximum(self._initial(material, kind) + slot[kind], 0.0)
                    if kind == "color":
                        value[3] = min(value[3], 1.0)
                    elif kind == "emissionColor":
                        value *= (
                            self.materials[material]
                            .get("extensions", {})
                            .get("KHR_materials_emissive_strength", {})
                            .get("emissiveStrength", 1.0)
                        )
                    out[kind] = value
            if "scale" in slot:
                out["transform_weight"] = slot["transform_weight"]
                out["scale"] = 1.0 + slot["scale"]
                out["offset"] = slot["offset"]
        return ({**base, **morphs} if base else morphs), materials

    def describe(self):
        return {
            "vrm": self.version,
            "expressions": list(self.items),
            "lookAt": self.look_at.kind if self.look_at else None,
        }


def shade(mat, uv, state):
    """共有する材質とUVを書き換えず、Expressionを反映した複製を返す。"""
    out = Material.from_buffer_copy(mat)
    # 複製はテクスチャの生ポインタを共有するため、画像の所有も引き継ぐ。
    out.images = mat.images
    if "color" in state:
        out.base_factor[:] = state["color"].tolist()
    if "emissionColor" in state:
        out.emission_factor[:] = state["emissionColor"].tolist()
    for kind, (_, field, _) in TOON_COLORS.items():
        if kind in state:
            getattr(out, field)[:] = state[kind].tolist()
    if "scale" in state and out.mode == 3:
        # 各 bind の (目標値 − テクスチャの初期値) × weight を加算する。
        # 独立した二つの bind がともに 1 のときも、それぞれの差分を保つ。
        weight = np.broadcast_to(state.get("transform_weight", 1.0), (2,))
        target_scales = (state["scale"] - 1.) + weight
        initial_weight = 1. - weight
        for field in ("base", "emission", "shade", "normal", "shift_tex", "rim_tex",
                      "outline_tex", "uv_mask"):
            tex = getattr(out, field)
            if not tex.pixels:
                continue
            initial = np.asarray(tex.scale[:])
            sx, sy = initial * initial_weight + target_scales
            offset = np.array([tex.uv_matrix[2], tex.uv_matrix[5]]) * initial_weight + state["offset"]
            c, sn = math.cos(tex.angle), math.sin(tex.angle)
            tex.uv_matrix[:] = (sx*c, -sy*sn, offset[0], sx*sn, sy*c, offset[1])
            tex.transformed = 1
    elif "scale" in state:
        uv = np.ascontiguousarray(uv * state["scale"] + state["offset"], np.float32)
    return out, uv


ANIME_VOWEL_KEYS = (*MOUTH, "EA_A", "EA_I", "EA_U", "EA_E", "EA_O")
ANIME_HAPPY_MOUTH_KEYS = ("happy_mouth", "happy", "EA_Happy", "EA_Smile", "smile", "joy")
ANIME_BLINK_KEYS = (*BLINK, "EA_Blink", "EA_Blink_L", "EA_Blink_R")
ANIME_HAPPY_EYE_KEYS = ("happy_eye", "EA_HappyEye", "EA_SmileEye", "smile_eye", "relaxed_eye")


def apply_anime_vowel_damping(
    curves,
    *,
    vowel_sum_cap=0.84,
    close_scale=0.86,
    happy_mouth_damp=0.62,
    blink_eye_suppress=True,
):
    """開口時の口角過変形（happy系との重畳）と瞬き中の笑顔目折れ込みを抑制する純関数。

    Args:
        curves: {expression_name: float | array_like} の辞書。入力は破壊しない。
        vowel_sum_cap: 母音開口和の上限（既定 0.84）。超過時は母音群を比率維持で縮小する。
        close_scale: クローズアップ／全体母音スケール（既定 0.86、ワイドでは 1.0 を渡す）。
        happy_mouth_damp: 最大開口時の happy 口角ダンピング率（既定 0.62 -> 残存 0.38）。
        blink_eye_suppress: True のとき瞬き量に応じて happy_eye 系を (1 - blink) 倍へ抑制する。
    """
    vowel_sum_cap = float(vowel_sum_cap)
    close_scale = float(close_scale)
    happy_mouth_damp = float(happy_mouth_damp)
    if not math.isfinite(vowel_sum_cap) or vowel_sum_cap <= 0.0:
        raise ValueError(f"vowel_sum_cap は正の有限値が必要です: {vowel_sum_cap}")
    if not math.isfinite(close_scale) or close_scale < 0.0:
        raise ValueError(f"close_scale は非負の有限値が必要です: {close_scale}")
    if not math.isfinite(happy_mouth_damp) or not (0.0 <= happy_mouth_damp <= 1.0):
        raise ValueError(f"happy_mouth_damp は 0..1 の範囲が必要です: {happy_mouth_damp}")

    if not curves:
        return {}

    is_scalar = {}
    work = {}
    shape = None
    for k, v in curves.items():
        if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
            is_scalar[k] = True
            work[k] = np.array([float(v)], dtype=np.float64)
        else:
            is_scalar[k] = False
            arr = np.asarray(v, dtype=np.float64).copy()
            if shape is None:
                shape = arr.shape
            elif arr.shape != shape:
                raise ValueError(f"表情カーブ '{k}' の形状が一致しません: {arr.shape} != {shape}")
            work[k] = arr

    n_shape = shape if shape is not None else (1,)
    # スカラーと配列が混在していた場合は共通形状へブロードキャスト
    for k in list(work):
        if work[k].shape != n_shape:
            work[k] = np.broadcast_to(work[k], n_shape).copy()

    # 1. 母音に close_scale を適用し、開口和を vowel_sum_cap 以下へ比例キャップ
    vowel_keys = [k for k in ANIME_VOWEL_KEYS if k in work]
    vowel_sum = np.zeros(n_shape, dtype=np.float64)
    if vowel_keys:
        for k in vowel_keys:
            work[k] = np.clip(work[k], 0.0, 1.0) * close_scale
            vowel_sum += work[k]
        over = vowel_sum > vowel_sum_cap
        if np.any(over):
            ratio = np.where(over, vowel_sum_cap / np.maximum(vowel_sum, 1e-12), 1.0)
            for k in vowel_keys:
                work[k] *= ratio
            vowel_sum = np.minimum(vowel_sum, vowel_sum_cap)

    # 2. 母音開口和に応じて happy 系口角を減衰
    happy_mouth_keys = [k for k in ANIME_HAPPY_MOUTH_KEYS if k in work]
    if happy_mouth_keys and vowel_keys:
        open_ratio = np.clip(vowel_sum / vowel_sum_cap, 0.0, 1.0)
        mouth_factor = 1.0 - happy_mouth_damp * open_ratio
        for k in happy_mouth_keys:
            work[k] = np.clip(work[k], 0.0, 1.0) * mouth_factor

    # 3. 瞬き中の happy_eye 系折れ込み抑制
    if blink_eye_suppress:
        blink_keys = [k for k in ANIME_BLINK_KEYS if k in work]
        happy_eye_keys = [k for k in ANIME_HAPPY_EYE_KEYS if k in work]
        if blink_keys and happy_eye_keys:
            blink_level = np.zeros(n_shape, dtype=np.float64)
            for k in blink_keys:
                blink_level = np.maximum(blink_level, np.clip(work[k], 0.0, 1.0))
            eye_factor = 1.0 - blink_level
            for k in happy_eye_keys:
                work[k] = np.clip(work[k], 0.0, 1.0) * eye_factor

    out = {}
    for k, arr in work.items():
        if is_scalar[k] and shape is None:
            out[k] = float(arr[0])
        else:
            out[k] = arr
    return out
