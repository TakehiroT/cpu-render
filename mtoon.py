"""VRMC_materials_mtoon 1.0 の材質値を描画コア向けに整え、VRM 0.x の値を1.0相当へ変換する。"""

import numpy as np

EXTENSION = "VRMC_materials_mtoon"
OUTLINE_MODES = {"none": 0, "worldCoordinates": 1, "screenCoordinates": 2}


def uv_animated(source):
    toon = source.get("extensions", {}).get(EXTENSION, {})
    return any(
        toon.get(f"uvAnimation{name}SpeedFactor", 0)
        for name in ("ScrollX", "ScrollY", "Rotation")
    )


def _gamma(values):
    return [float(v) ** 2.2 for v in values]


def _vrm0_textures(props):
    textures = props.get("textureProperties", {})
    transform = {}
    if "_MainTex" in props.get("vectorProperties", {}):
        given = list(props["vectorProperties"]["_MainTex"])[:4]
        tx = given + [0, 0, 1, 1][len(given) :]
        # Unityは左下、glTFは左上がUVの原点。
        transform = {
            "KHR_texture_transform": {
                "offset": [tx[0], 1 - tx[3] - tx[1]],
                "scale": [tx[2], tx[3]],
            }
        }

    def texture(name, **extra):
        if textures.get(name) is None:
            return None
        return {"index": textures[name], **extra, "extensions": dict(transform)}

    return texture


def _vrm0_material(source, toon, **values):
    extensions = {
        k: v
        for k, v in source.get("extensions", {}).items()
        if k != "KHR_materials_unlit"
    }
    extensions[EXTENSION] = {k: v for k, v in toon.items() if v is not None}
    pbr = {k: v for k, v in values.pop("pbr").items() if v is not None}
    result = {**source, **values, "pbrMetallicRoughness": pbr, "extensions": extensions}
    return {k: v for k, v in result.items() if v is not None}


def _vrm0_unlit(props, source, queues):
    shader = props["shader"]
    texture = _vrm0_textures(props)
    # three-vrm と同じく、Unlit系はアルファにもガンマをかける。
    color = _gamma(props.get("vectorProperties", {}).get("_Color", [1, 1, 1, 1]))
    base = texture("_MainTex")
    cutoff = shader == "VRM/UnlitCutout"
    return _vrm0_material(
        source,
        {
            "specVersion": "1.0",
            "transparentWithZWrite": shader == "VRM/UnlitTransparentZWrite",
            "renderQueueOffsetNumber": queues.get((shader == "VRM/UnlitTransparentZWrite", props.get("renderQueue")), 0),
            "shadeColorFactor": color[:3],
            "shadeMultiplyTexture": base,
        },
        pbr={"baseColorFactor": color, "baseColorTexture": base},
        alphaMode="BLEND"
        if shader in ("VRM/UnlitTransparent", "VRM/UnlitTransparentZWrite")
        else "MASK"
        if cutoff
        else "OPAQUE",
        alphaCutoff=props.get("floatProperties", {}).get("_Cutoff", 0.5)
        if cutoff
        else None,
    )


def _vrm0_mtoon(props, source, queues):
    floats = props.get("floatProperties", {})
    vectors = props.get("vectorProperties", {})
    textures = props.get("textureProperties", {})
    keywords = props.get("keywordMap", {})
    transparent = bool(keywords.get("_ALPHABLEND_ON", False))
    cutoff = bool(keywords.get("_ALPHATEST_ON", False))
    z_write = floats.get("_ZWrite") == 1
    texture = _vrm0_textures(props)

    color = vectors.get("_Color", [1, 1, 1, 1])
    shift = floats.get("_ShadeShift", 0)
    toony = floats.get("_ShadeToony", 0.9)
    toony = toony + (1 - toony) * (0.5 + 0.5 * shift)
    shift = -shift - (1 - toony)
    gi = floats.get("_IndirectLightIntensity", 0.1)
    matcap = textures.get("_SphereAdd")
    toon = {
        "specVersion": "1.0",
        "transparentWithZWrite": z_write and transparent,
        "renderQueueOffsetNumber": queues.get((z_write, props.get("renderQueue")), 0)
        if "_ALPHABLEND_ON" in keywords
        else 0,
        "shadeColorFactor": _gamma(
            vectors.get("_ShadeColor", [0.97, 0.81, 0.86, 1])[:3]
        ),
        "shadeMultiplyTexture": texture("_ShadeTexture"),
        "shadingShiftFactor": shift,
        "shadingToonyFactor": toony,
        "giEqualizationFactor": 1 - gi if gi else None,
        "matcapFactor": [1, 1, 1] if matcap is not None else None,
        "matcapTexture": {"index": matcap} if matcap is not None else None,
        "rimLightingMixFactor": floats.get("_RimLightingMix", 0),
        "rimMultiplyTexture": texture("_RimTexture"),
        "parametricRimColorFactor": _gamma(vectors.get("_RimColor", [0, 0, 0, 1])[:3]),
        "parametricRimFresnelPowerFactor": floats.get("_RimFresnelPower", 1),
        "parametricRimLiftFactor": floats.get("_RimLift", 0),
        "outlineWidthMode": list(OUTLINE_MODES)[
            int(floats.get("_OutlineWidthMode", 0))
        ],
        # VRM 0.x の幅はセンチメートル。
        "outlineWidthFactor": 0.01 * floats.get("_OutlineWidth", 0),
        "outlineWidthMultiplyTexture": texture("_OutlineWidthTexture"),
        "outlineColorFactor": _gamma(vectors.get("_OutlineColor", [0, 0, 0])[:3]),
        "outlineLightingMixFactor": floats.get("_OutlineLightingMix", 1)
        if floats.get("_OutlineColorMode", 0) == 1
        else 0,
        "uvAnimationMaskTexture": texture("_UvAnimMaskTexture"),
        "uvAnimationScrollXSpeedFactor": floats.get("_UvAnimScrollX", 0),
        "uvAnimationScrollYSpeedFactor": -floats.get("_UvAnimScrollY", 0),
        "uvAnimationRotationSpeedFactor": floats.get("_UvAnimRotation", 0),
    }
    return _vrm0_material(
        source,
        toon,
        pbr={
            "baseColorFactor": [*_gamma(color[:3]), float(color[3])],
            "baseColorTexture": texture("_MainTex"),
        },
        normalTexture=texture("_BumpMap", scale=floats.get("_BumpScale", 1)),
        emissiveTexture=texture("_EmissionMap"),
        emissiveFactor=_gamma(vectors.get("_EmissionColor", [0, 0, 0, 1])[:3]),
        alphaMode="BLEND" if transparent else "MASK" if cutoff else "OPAQUE",
        alphaCutoff=floats.get("_Cutoff", 0.5) if cutoff else None,
        doubleSided=floats.get("_CullMode", 2) == 0,
    )


def normalize_vrm0(doc):
    """VRM 0.x の VRM/MToon と VRM/Unlit 系の材質を、VRMC_materials_mtoon 1.0 と同じ形に書き換える。

    値の対応は three-vrm の VRMMaterialsV0CompatPlugin に合わせている。
    """
    properties = doc.get("extensions", {}).get("VRM", {}).get("materialProperties")
    if not properties:
        return False
    # 半透明の描画キューは、使われている順に 1.0 のオフセットへ詰める。
    used = {False: set(), True: set()}
    for props in properties:
        shader = props.get("shader")
        transparent = shader in ("VRM/UnlitTransparent", "VRM/UnlitTransparentZWrite")
        if (transparent or props.get("keywordMap", {}).get("_ALPHABLEND_ON")) and "renderQueue" in props:
            z_write = shader == "VRM/UnlitTransparentZWrite" if transparent else props.get("floatProperties", {}).get("_ZWrite") == 1
            used[z_write].add(props["renderQueue"])
    queues = {}
    for i, queue in enumerate(sorted(used[False])):
        queues[False, queue] = min(max(i - len(used[False]) + 1, -9), 0)
    for i, queue in enumerate(sorted(used[True])):
        queues[True, queue] = min(i, 9)
    materials = doc.get("materials", [])
    changed = False
    for index, props in enumerate(properties):
        if index >= len(materials):
            continue
        shader = props.get("shader", "")
        if shader == "VRM/MToon":
            materials[index] = _vrm0_mtoon(props, materials[index], queues)
        elif shader.startswith("VRM/Unlit"):
            materials[index] = _vrm0_unlit(props, materials[index], queues)
        else:
            continue
        changed = True
    return changed


def weld_tangents(corners, tangents):
    """角ごとの接線を、元の頂点と接線が同じ角どうしでまとめ直す。

    戻り値は新しい頂点が参照する元の頂点番号、新しい三角形インデックス、頂点ごとの接線。
    """
    tangents = np.ascontiguousarray(tangents, np.float32) + np.float32(0)
    key = np.column_stack((corners.astype(np.uint32), tangents.view(np.uint32)))
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    # 頂点は最初に現れた角の順に並べ、入力が同じなら結果も同じにする。
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(order), np.uint32)
    rank[order] = np.arange(len(order), dtype=np.uint32)
    kept = first[order]
    return corners[kept], rank[inverse.ravel()].reshape(-1, 3), tangents[kept]


def texture_coordinate_set(info):
    transform = info.get("extensions", {}).get("KHR_texture_transform", {})
    return transform.get("texCoord", info.get("texCoord", 0))


def texture_slots(source):
    toon = source["extensions"][EXTENSION]
    return {
        "base": source.get("pbrMetallicRoughness", {}).get("baseColorTexture"),
        "emission": source.get("emissiveTexture"),
        "shade": toon.get("shadeMultiplyTexture"),
        "shift_tex": toon.get("shadingShiftTexture"),
        "normal": source.get("normalTexture"),
        "rim_tex": toon.get("rimMultiplyTexture"),
        "outline_tex": toon.get("outlineWidthMultiplyTexture"),
        "uv_mask": toon.get("uvAnimationMaskTexture"),
    }


def face_coordinates(model, item, primitive, source):
    """複数UVの材質ではテクスチャごとに各三角形のUVを保存する。MatCapは視線から座標を決める。"""
    selections = {name: texture_coordinate_set(info) for name, info in texture_slots(source).items()
                  if info is not None}
    if not any(coord for name, coord in selections.items() if name != "normal"):
        return None
    # 基本色テクスチャがなくても、毛流れ用に展開前の TEXCOORD_0 を保持する。
    selections.setdefault("base", 0)
    by_set = {}
    for coord in set(selections.values()):
        attr = f"TEXCOORD_{coord}"
        if coord == 0:
            uv = item["uv"]
        elif attr in primitive["attributes"]:
            uv = model.accessor(primitive["attributes"][attr])
        else:
            raise ValueError(f"材質が参照する{attr}がありません")
        if uv.shape != (len(item["pos"]), 2) or not np.isfinite(uv).all():
            raise ValueError(f"{attr}には頂点数分の有限なVEC2が必要です")
        by_set[coord] = np.ascontiguousarray(uv[item["ids"]], np.float32)
    return {name: by_set[coord] for name, coord in selections.items()}


def prepare_tangents(model, item, primitive):
    """接線の継ぎ目を保持し、バインド姿勢で一度だけ MikkTSpace を評価する。"""
    positions, normals = item["pos"], item["normal"]
    ids = item["ids"]
    corners = ids.ravel()
    flat = normals is None
    attr = primitive["attributes"]
    if not flat and "TANGENT" in attr:
        tangent = model.accessor(attr["TANGENT"])
        if tangent.shape != (len(positions), 4) or not np.isfinite(tangent).all():
            raise ValueError("TANGENTには頂点ごとの有限なVEC4が必要です")
        return np.arange(len(positions)), ids, tangent
    result = generate_corner_tangents(item, positions, normals)
    dynamic = any("POSITION" in t or "NORMAL" in t for t in primitive.get("targets", []))
    if flat or dynamic:
        remap, indices, tangent = corners, np.arange(len(corners), dtype=np.uint32).reshape(-1, 3), result
    else:
        remap, indices, tangent = weld_tangents(corners, result)
    if not flat:
        # 接地判定は元の頂点集合を使うため、描画に参照されない頂点も残す。
        unused = np.setdiff1d(np.arange(len(positions)), remap)
        if len(unused):
            remap = np.concatenate((remap, unused))
            tangent = np.vstack((tangent, np.tile([1., 0., 0., 1.], (len(unused), 1))))
    return remap, indices, tangent


def generate_corner_tangents(item, positions, normals):
    from render import get_lib

    corners = item["ids"].ravel()
    pos = np.ascontiguousarray(positions[corners], np.float32)
    if normals is None:
        tri = pos.reshape(-1, 3, 3)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
        normals = np.repeat(n, 3, axis=0)
    else:
        normals = normals[corners]
    nrm = np.ascontiguousarray(normals, np.float32)
    uv = np.ascontiguousarray(item.get("normal_uv", item["uv"])[corners], np.float32)
    result = np.empty((len(corners), 4), np.float32)
    if get_lib().generate_tangents(
        pos.ctypes.data, nrm.ctypes.data, uv.ctypes.data, len(item["ids"]), result.ctypes.data
    ):
        raise ValueError("MikkTSpaceで接線を生成できません")
    return result


def bind_tangents(model, item, primitive):
    """継ぎ目の頂点複製をスキンウェイトと全モーフにも適用し、実行時の再インデックスを省く。"""
    import ctypes as ct

    source = model.doc["materials"][item["mat_id"]]["normalTexture"]
    coord = texture_coordinate_set(source)
    if coord:
        attr = f"TEXCOORD_{coord}"
        if attr not in primitive["attributes"]:
            raise ValueError(f"法線マップが参照する{attr}がありません")
        uv = model.accessor(primitive["attributes"][attr])
        if uv.shape != (len(item["pos"]), 2) or not np.isfinite(uv).all():
            raise ValueError(f"{attr}には頂点数分の有限なVEC2が必要です")
        item["normal_uv"] = np.ascontiguousarray(uv, np.float32)
    remap, item["ids"], rest = prepare_tangents(model, item, primitive)
    if coord:
        item["normal_uv"] = item["normal_uv"][remap]
    authored = item["normal"] is not None and "TANGENT" in primitive["attributes"]
    item["morph_tangents"] = not authored and any(pos is not None or nrm is not None for pos, nrm in item["targets"])
    original_shape = item["pos"].shape
    item["tangent"] = np.ascontiguousarray(rest, np.float64)
    for field in ("pos", "normal", "uv", "color"):
        if item[field] is not None:
            item[field] = np.ascontiguousarray(item[field][remap])
    item["targets"] = [
        tuple(None if a is None else a[remap] for a in pair) for pair in item["targets"]
    ]
    item["tangent_targets"] = []
    for target in primitive.get("targets", []):
        delta = model.accessor(target["TANGENT"]) if authored and "TANGENT" in target else None
        if delta is not None and delta.shape != original_shape:
            raise ValueError("接線モーフには頂点数分のVEC3が必要です")
        item["tangent_targets"].append(delta[remap] if delta is not None else None)
    for field, pointer in (("joint_arrays", "j_ptrs"), ("weight_arrays", "w_ptrs")):
        arrays = [np.ascontiguousarray(a[remap]) for a in item[field]]
        item[field] = arrays
        if arrays:
            item[pointer] = (ct.c_void_p * len(arrays))(
                *(a.ctypes.data for a in arrays)
            )
