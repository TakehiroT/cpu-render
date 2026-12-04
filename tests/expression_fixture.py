"""表情の検査に使う自作の最小VRM。面と色を解析的に予測できる配置にしてある。

頭ローカル座標（頭ボーンは高さ1）での配置。frontは顔の向きで、VRM 1.0が+1、VRM 0.xが-1。
  肌     白   x,y∈[-0.6,0.6] z=0
  まぶた 緑   中心(±0.3,0.1) 半径0.15 z=-0.1（肌の裏）  T0/T1で左右をz+0.7
  口     赤   x∈[-0.2,0.2] y∈[-0.35,-0.3] z=0.05      T2:下端-0.2 T3:上端+0.1 T4:全体-0.2
  頬     白   中心(±0.45,-0.15) 半径0.08 z=0.05
  眉     黒   中心(±0.3,0.4) 半幅0.15 半高0.04 z=0.05
  印     左半分が赤・右半分が青のテクスチャ 中心(0,0.45) 半径0.08 u∈[0.15,0.35]
  顎     白（VRM 1.0ではMToon） 中心(0.45,0.45) 半径0.08 z=0.05
  瞳     青   目ボーン(±0.3,0.1,0)の前方0.5 半径0.05   T0..T3: 左・右・上・下へ0.1
"""

import io
import json
import struct

import numpy as np
from PIL import Image

FACE, PUPIL_L, PUPIL_R = 4, 5, 6
HEAD, EYE_L, EYE_R = 1, 2, 3
SKIN, LID, MOUTH, CHEEK, BROW, BADGE, PUPIL, CHIN = range(8)
MATERIAL_NAMES = ["skin", "lid", "mouth", "cheek", "brow", "badge", "pupil", "chin"]
RANGE = {"inner": (45, 20), "outer": (45, 30), "down": (30, 10), "up": (30, 15)}


def quad(cx, cy, hx, hy, z):
    return [
        [cx - hx, cy - hy, z],
        [cx + hx, cy - hy, z],
        [cx + hx, cy + hy, z],
        [cx - hx, cy + hy, z],
    ]


class Builder:
    def __init__(self, front):
        self.turn = np.array([front, 1.0, front])
        self.blob = bytearray()
        self.views = []
        self.accessors = []

    def view(self, data):
        self.blob += b"\0" * (-len(self.blob) % 4)
        self.views.append({"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(data)})
        self.blob += data
        return len(self.views) - 1

    def accessor(self, array, kind, component=5126, bounds=False):
        array = np.ascontiguousarray(array)
        spec = {
            "bufferView": self.view(array.tobytes()),
            "componentType": component,
            "count": len(array),
            "type": kind,
        }
        if bounds:
            spec["min"], spec["max"] = array.min(0).tolist(), array.max(0).tolist()
        self.accessors.append(spec)
        return len(self.accessors) - 1

    def primitive(self, quads, material, targets, count, uv=None):
        pos = np.asarray(quads, np.float32).reshape(-1, 3) * self.turn
        indices = np.concatenate(
            [np.array([0, 1, 2, 0, 2, 3]) + 4 * i for i in range(len(quads))]
        ).astype(np.uint16)
        attributes = {
            "POSITION": self.accessor(pos.astype(np.float32), "VEC3", bounds=True),
            "NORMAL": self.accessor(
                np.tile([0, 0, self.turn[2]], (len(pos), 1)).astype(np.float32), "VEC3"
            ),
        }
        if uv is not None:
            attributes["TEXCOORD_0"] = self.accessor(np.asarray(uv, np.float32), "VEC2")
        morphs = []
        for i in range(count):
            if i in targets:
                delta = np.asarray(targets[i], np.float32).reshape(-1, 3) * self.turn
                morphs.append(
                    {"POSITION": self.accessor(delta.astype(np.float32), "VEC3", bounds=True)}
                )
            else:
                # bufferViewのないアクセサは全成分ゼロ。
                self.accessors.append(
                    {"componentType": 5126, "count": len(pos), "type": "VEC3"}
                )
                morphs.append({"POSITION": len(self.accessors) - 1})
        return {
            "attributes": attributes,
            "indices": self.accessor(indices, "SCALAR", 5123),
            "material": material,
            "targets": morphs,
        }


def expressions_v1(look_expression):
    def morph(index, weight=1.0, nodes=(FACE,)):
        return [{"node": n, "index": index, "weight": weight} for n in nodes]

    pupils = (PUPIL_L, PUPIL_R)
    preset = {
        "happy": {
            "morphTargetBinds": morph(3),
            "materialColorBinds": [
                {"material": CHEEK, "type": "color", "targetValue": [1, 0, 0, 1]}
            ],
            "overrideBlink": "block",
            "overrideLookAt": "block",
            "overrideMouth": "blend",
        },
        "sad": {
            "morphTargetBinds": morph(4),
            "materialColorBinds": [
                {"material": CHIN, "type": "shadeColor", "targetValue": [0.2, 0.4, 0.6, 1]},
                {"material": CHIN, "type": "rimColor", "targetValue": [1, 1, 1, 1]},
            ],
        },
        "angry": {
            "materialColorBinds": [
                {"material": BROW, "type": "emissionColor", "targetValue": [1, 0, 0, 1]}
            ]
        },
        "relaxed": {
            "isBinary": True,
            "materialColorBinds": [
                {"material": MOUTH, "type": "color", "targetValue": [0, 1, 1, 1]}
            ],
        },
        "surprised": {
            "textureTransformBinds": [{"material": BADGE, "offset": [0.5, 0]}]
        },
        "aa": {"morphTargetBinds": morph(2)},
        "ih": {"morphTargetBinds": morph(2, 0.5)},
        "blink": {"morphTargetBinds": morph(0) + morph(1)},
        "blinkLeft": {"morphTargetBinds": morph(0)},
        "blinkRight": {"morphTargetBinds": morph(1)},
        "neutral": {},
    }
    if look_expression:
        for i, name in enumerate(["lookLeft", "lookRight", "lookUp", "lookDown"]):
            preset[name] = {"morphTargetBinds": morph(i, 1.0, pupils)}
    custom = {
        "zoom": {
            "textureTransformBinds": [
                {"material": BADGE, "scale": [0.5, 1], "offset": [0.5, 0]}
            ]
        },
        "squint": {"morphTargetBinds": morph(0, 0.5), "overrideBlink": "blend"},
    }
    return {"preset": preset, "custom": custom}


def groups_v0(look_expression):
    def bind(index, weight=100, mesh=0):
        return [{"mesh": mesh, "index": index, "weight": weight}]

    groups = [
        {
            "name": "Joy",
            "presetName": "joy",
            "binds": bind(3),
            "materialValues": [
                {"materialName": "cheek", "propertyName": "_Color", "targetValue": [1, 0, 0, 1]}
            ],
        },
        {"name": "Sorrow", "presetName": "sorrow", "binds": bind(4)},
        {
            "name": "Angry",
            "presetName": "angry",
            "materialValues": [
                {
                    "materialName": "brow",
                    "propertyName": "_EmissionColor",
                    "targetValue": [1, 0, 0, 1],
                }
            ],
        },
        {
            "name": "Fun",
            "presetName": "fun",
            "isBinary": True,
            "materialValues": [
                {"materialName": "mouth", "propertyName": "_Color", "targetValue": [0, 1, 1, 1]}
            ],
        },
        {
            "name": "Surprised",
            "presetName": "unknown",
            "materialValues": [
                {
                    "materialName": "badge",
                    "propertyName": "_MainTex_ST",
                    "targetValue": [1, 1, 0.5, 0],
                }
            ],
        },
        {"name": "A", "presetName": "a", "binds": bind(2)},
        {"name": "I", "presetName": "i", "binds": bind(2, 50)},
        {"name": "Blink", "presetName": "blink", "binds": bind(0) + bind(1)},
        {"name": "Blink_L", "presetName": "blink_l", "binds": bind(0)},
        {"name": "Blink_R", "presetName": "blink_r", "binds": bind(1)},
        {"name": "Neutral", "presetName": "neutral"},
        {
            "name": "Tint",
            "presetName": "unknown",
            "materialValues": [
                {
                    "materialName": "cheek",
                    "propertyName": "_Color",
                    "targetValue": [0.5, 0.5, 0.5, 1],
                },
                {
                    "materialName": "badge",
                    "propertyName": "_MainTex_ST",
                    "targetValue": [0.5, 0.25, 0.1, 0.2],
                },
                {
                    "materialName": "badge",
                    "propertyName": "_OutlineWidth",
                    "targetValue": [1, 0, 0, 0],
                },
            ],
        },
    ]
    if look_expression:
        for i, name in enumerate(["lookleft", "lookright", "lookup", "lookdown"]):
            groups.append({"name": name, "presetName": name, "binds": bind(i, 100, 1)})
    return groups


def build(path, version="1.0", look="bone"):
    """versionは"1.0"か"0.x"、lookは"bone"か"expression"。"""
    front = 1.0 if version == "1.0" else -1.0
    b = Builder(front)
    image = np.zeros((2, 8, 4), np.uint8)
    image[:, :4] = [255, 0, 0, 255]
    image[:, 4:] = [0, 0, 255, 255]
    png = io.BytesIO()
    Image.fromarray(image).save(png, "PNG")
    image_view = b.view(png.getvalue())
    mouth = quad(0, -0.325, 0.2, 0.025, 0.05)
    down, up, shift = [0, -0.2, 0], [0, 0.1, 0], [0, 0, 0.7]
    zero = [0, 0, 0]
    face = [
        b.primitive([quad(0, 0, 0.6, 0.6, 0)], SKIN, {}, 5),
        b.primitive(
            [quad(0.3, 0.1, 0.15, 0.15, -0.1), quad(-0.3, 0.1, 0.15, 0.15, -0.1)],
            LID,
            {0: [shift] * 4 + [zero] * 4, 1: [zero] * 4 + [shift] * 4},
            5,
        ),
        b.primitive(
            [mouth], MOUTH, {2: [down, down, zero, zero], 3: [zero, zero, up, up], 4: [down] * 4}, 5
        ),
        b.primitive(
            [quad(0.45, -0.15, 0.08, 0.08, 0.05), quad(-0.45, -0.15, 0.08, 0.08, 0.05)],
            CHEEK,
            {},
            5,
        ),
        b.primitive(
            [quad(0.3, 0.4, 0.15, 0.04, 0.05), quad(-0.3, 0.4, 0.15, 0.04, 0.05)], BROW, {}, 5
        ),
        b.primitive(
            [quad(0, 0.45, 0.08, 0.08, 0.05)],
            BADGE,
            {},
            5,
            uv=[[0.15, 0.75], [0.35, 0.75], [0.35, 0.25], [0.15, 0.25]],
        ),
        b.primitive([quad(0.45, 0.45, 0.08, 0.08, 0.05)], CHIN, {}, 5),
    ]
    step = 0.1
    pupil = b.primitive(
        [quad(0, 0, 0.05, 0.05, 0.5)],
        PUPIL,
        {
            0: [[step, 0, 0]] * 4,
            1: [[-step, 0, 0]] * 4,
            2: [[0, step, 0]] * 4,
            3: [[0, -step, 0]] * 4,
        },
        4,
    )
    # 1秒で頭を左へ30度回し、口のモーフT2を0.5まで開く埋め込みアニメーション。
    times = b.accessor(np.array([0, 1], np.float32), "SCALAR", bounds=True)
    half = np.radians(15)
    turns = b.accessor(
        np.array([[0, 0, 0, 1], [0, np.sin(half), 0, np.cos(half)]], np.float32), "VEC4"
    )
    opens = b.accessor(np.array([0, 0, 0, 0, 0, 0, 0, 0.5, 0, 0], np.float32), "SCALAR")
    colors = [
        [1, 1, 1],
        [0, 1, 0],
        [1, 0, 0],
        [1, 1, 1],
        [0, 0, 0],
        [1, 1, 1],
        [0, 0, 1],
        [1, 1, 1],
    ]
    materials = []
    for i, (name, color) in enumerate(zip(MATERIAL_NAMES, colors, strict=True)):
        pbr = {"baseColorFactor": [*color, 1]}
        if i == BADGE:
            pbr["baseColorTexture"] = {"index": 0}
        extension = {"KHR_materials_unlit": {}}
        if i == CHIN and version == "1.0":
            extension = {
                "VRMC_materials_mtoon": {"specVersion": "1.0", "shadeColorFactor": [1, 1, 1]}
            }
        materials.append(
            {"name": name, "pbrMetallicRoughness": pbr, "extensions": extension}
        )
    nodes = [
        {"name": "hips", "children": [HEAD]},
        {"name": "head", "translation": [0, 1, 0], "children": [EYE_L, EYE_R, FACE]},
        {"name": "leftEye", "translation": [0.3 * front, 0.1, 0], "children": [PUPIL_L]},
        {"name": "rightEye", "translation": [-0.3 * front, 0.1, 0], "children": [PUPIL_R]},
        {"name": "face", "mesh": 0},
        {"name": "pupilL", "mesh": 1},
        {"name": "pupilR", "mesh": 1},
    ]
    doc: dict = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "meshes": [{"primitives": face}, {"primitives": [pupil]}],
        "materials": materials,
        "animations": [
            {
                "name": "nod",
                "samplers": [
                    {"input": times, "output": turns},
                    {"input": times, "output": opens},
                ],
                "channels": [
                    {"sampler": 0, "target": {"node": HEAD, "path": "rotation"}},
                    {"sampler": 1, "target": {"node": FACE, "path": "weights"}},
                ],
            }
        ],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9728, "minFilter": 9728}],
        "images": [{"bufferView": image_view, "mimeType": "image/png"}],
        "accessors": b.accessors,
        "bufferViews": b.views,
    }
    if version == "1.0":
        doc["extensions"] = {
            "VRMC_vrm": {
                "specVersion": "1.0",
                "humanoid": {
                    "humanBones": {
                        "hips": {"node": 0},
                        "head": {"node": HEAD},
                        "leftEye": {"node": EYE_L},
                        "rightEye": {"node": EYE_R},
                    }
                },
                "lookAt": {
                    "type": look,
                    "offsetFromHeadBone": [0, 0.1, 0],
                    **{
                        key: {
                            "inputMaxValue": RANGE[name][0],
                            "outputScale": 1.0 if look == "expression" else RANGE[name][1],
                        }
                        for key, name in [
                            ("rangeMapHorizontalInner", "inner"),
                            ("rangeMapHorizontalOuter", "outer"),
                            ("rangeMapVerticalDown", "down"),
                            ("rangeMapVerticalUp", "up"),
                        ]
                    },
                },
                "expressions": expressions_v1(look == "expression"),
            }
        }
    else:
        doc["extensions"] = {
            "VRM": {
                "specVersion": "0.0",
                "humanoid": {
                    "humanBones": [
                        {"bone": "hips", "node": 0},
                        {"bone": "head", "node": HEAD},
                        {"bone": "leftEye", "node": EYE_L},
                        {"bone": "rightEye", "node": EYE_R},
                    ]
                },
                "firstPerson": {
                    "firstPersonBone": HEAD,
                    "firstPersonBoneOffset": {"x": 0, "y": 0.1, "z": 0},
                    "lookAtTypeName": "BlendShape" if look == "expression" else "Bone",
                    **{
                        key: {
                            "curve": [0, 0, 0, 1, 1, 1, 1, 0],
                            "xRange": RANGE[name][0],
                            "yRange": 1.0 if look == "expression" else RANGE[name][1],
                        }
                        for key, name in [
                            ("lookAtHorizontalInner", "inner"),
                            ("lookAtHorizontalOuter", "outer"),
                            ("lookAtVerticalDown", "down"),
                            ("lookAtVerticalUp", "up"),
                        ]
                    },
                },
                "blendShapeMaster": {"blendShapeGroups": groups_v0(look == "expression")},
            }
        }
    b.blob += b"\0" * (-len(b.blob) % 4)
    doc["buffers"] = [{"byteLength": len(b.blob)}]
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(text) + len(b.blob), len(text), b"JSON")
        + text
        + struct.pack("<I4s", len(b.blob), b"BIN\0")
        + bytes(b.blob)
    )
    return front


def scene(model, front, frames=1):
    """正面4mから顔全体を写す。VRM 0.xでは裏へ回るので、どちらの版でも同じ絵になる。"""
    return {
        "version": 1,
        "frames": frames,
        "fps": 24,
        "resolution": [128, 128],
        "background": [0, 0, 0],
        "light": {"ambient": 1, "diffuse": 0},
        "nodes": {"face": {"model": model}},
        "cameras": {"front": {"eye": [0, 1, 4 * front], "target": [0, 1, 0], "fov": 25}},
        "shots": [{"start": 0, "camera": "front", "subjects": ["face"]}],
    }


def pixel(x, y, z=0.0):
    """頭ローカル座標の点が写る画素（列, 行）。描画器とは独立に透視投影を計算する。"""
    reach = (4 - z) * np.tan(np.radians(12.5))
    return round(64 + x / reach * 64 - 0.5), round(64 - y / reach * 64 - 0.5)
