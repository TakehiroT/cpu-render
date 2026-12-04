"""three-vrm の参照画像と CPU 描画を同じ球、カメラ、線形光量で比較する。"""

import hashlib
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtoon import normalize_vrm0, prepare_tangents
from render import material
from scene_draw import camera_matrix, draw_scene, shape


def mesh():
    sphere = shape("sphere", [1] * 3, [0] * 3, 1)
    sphere.pos *= 2
    return sphere


def draw(source, images=None, *, time=0):
    class Textures:
        def texture(self, info):
            return images[info["index"]], 10497, 10497

    batch = mesh()
    normals = batch.normal
    uv = np.column_stack(
        (
            np.arctan2(normals[:, 2], normals[:, 0]) / (2 * np.pi) + 0.5,
            np.arccos(np.clip(normals[:, 1], -1, 1)) / np.pi,
        )
    )
    batch.uv = np.ascontiguousarray(uv, np.float32)
    batch.mat = material(Textures(), source, full_mtoon=True)
    if batch.mat.normal.pixels:
        remap, batch.ids, batch.tangent = prepare_tangents(
            None,
            {"pos": batch.pos, "normal": normals, "uv": batch.uv, "ids": batch.ids},
            {"attributes": {}},
        )
        batch.pos, batch.normal, batch.uv, batch.color = (
            a[remap] for a in (batch.pos, batch.normal, batch.uv, batch.color)
        )
    batches = [batch]
    if batch.mat.outline_width and batch.mat.outline_mode:
        outline = type(batch.mat).from_buffer_copy(batch.mat)
        outline.mode, outline.double_sided = 4, 0
        batches.append(replace(batch, mat=outline, mirror=True))
    mvp = camera_matrix(np.array([0, 0, 3.0]), np.zeros(3), 45, 1, 0.1, 10)
    light = {
        "direction": [0.5, 0.4, 0.75],
        "color": [1] * 3,
        "ambient": 0.2,
        "diffuse": 0.8,
        "shadowMap": 0,
        "uvTime": time,
    }
    return draw_scene(batches, mvp, 144, 144, 1, [0.025] * 3, light)[0]


def source(**toon):
    return {
        "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.3, 0.22, 1]},
        "extensions": {
            "VRMC_materials_mtoon": {
                "shadeColorFactor": [0.05, 0.08, 0.13],
                "shadingToonyFactor": 0.7,
                **toon,
            }
        },
    }


RIM = {
    "parametricRimColorFactor": [0.07, 0.22, 0.35],
    "parametricRimFresnelPowerFactor": 2,
    "parametricRimLiftFactor": 0.1,
    "rimLightingMixFactor": 0,
}


def pattern():
    return np.array(
        [
            [[230, 20, 128, 255], [20, 190, 255, 255]],
            [[30, 220, 15, 255], [255, 55, 128, 255]],
        ],
        np.uint8,
    )


def animated_source():
    animated = source(
        uvAnimationScrollXSpeedFactor=0.4,
        uvAnimationRotationSpeedFactor=0.9,
        uvAnimationMaskTexture={"index": 0},
    )
    animated["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    return animated


def ssim(rgb, reference):
    """8×8の局所窓で各色のSSIMを計算し、球を囲む中央128×128の平均を取る。"""

    def blocks(image):
        return (
            image[8:-8, 8:-8]
            .astype(float)
            .reshape(16, 8, 16, 8, 3)
            .transpose(0, 2, 4, 1, 3)
        )

    a, b = blocks(rgb), blocks(reference)
    ma, mb = (v.mean(axis=(-2, -1), keepdims=True) for v in (a, b))
    va, vb = a - ma, b - mb
    cov = (va * vb).mean(axis=(-2, -1), keepdims=True)
    var = (va * va + vb * vb).mean(axis=(-2, -1), keepdims=True)
    return float(
        np.mean(
            (2 * ma * mb + 2.55**2)
            / (ma * ma + mb * mb + 2.55**2)
            * (2 * cov + 7.65**2)
            / (var + 7.65**2)
        )
    )


class MToonTests(unittest.TestCase):
    def test_three_vrm_reference(self):
        rgb = draw(source(**RIM))
        with Image.open(ROOT / "tests/goldens/mtoon-three-vrm.png") as image:
            reference = np.asarray(image.convert("RGB"))
        score = ssim(rgb, reference)
        self.assertGreaterEqual(score, 0.98, f"three-vrm SSIM={score:.5f}")

    def test_three_vrm_rotating_texture(self):
        rgb = draw(animated_source(), [pattern()], time=1)
        with Image.open(ROOT / "tests/goldens/mtoon-three-vrm-uv.png") as image:
            score = ssim(rgb, np.asarray(image.convert("RGB")))
        self.assertGreaterEqual(score, 0.98, f"UVアニメーション SSIM={score:.5f}")

    def test_vrm0_material_conversion(self):
        props = {
            "shader": "VRM/MToon",
            "floatProperties": {
                "_OutlineWidthMode": 2,
                "_OutlineWidth": 3,
                "_UvAnimScrollY": 0.8,
            },
            "vectorProperties": {
                "_Color": [0.5, 1, 0.25, 0.75],
                "_RimColor": [1, 0.5, 0, 1],
            },
            "textureProperties": {"_SphereAdd": 0, "_BumpMap": 1},
        }
        doc = {
            "extensions": {"VRM": {"materialProperties": [props]}},
            "materials": [{}],
        }
        self.assertTrue(normalize_vrm0(doc))
        m = doc["materials"][0]
        toon = m["extensions"]["VRMC_materials_mtoon"]
        self.assertEqual(
            (toon["outlineWidthMode"], toon["outlineWidthFactor"]),
            ("screenCoordinates", 0.03),
        )
        self.assertEqual(toon["uvAnimationScrollYSpeedFactor"], -0.8)
        self.assertEqual(
            (toon["matcapTexture"]["index"], m["normalTexture"]["index"]), (0, 1)
        )
        np.testing.assert_allclose(
            m["pbrMetallicRoughness"]["baseColorFactor"], [0.5**2.2, 1, 0.25**2.2, 0.75]
        )

    def test_generated_frame_matches_authored_gltf_on_mirrored_uv(self):
        from types import SimpleNamespace
        from mtoon import bind_tangents

        pos = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0]])
        nrm = np.tile([0., 0, 1], (3, 1))
        uv = pos[:, :2].copy()
        for sign in (1, -1):
            alt = uv * [sign, 1]
            frame = np.tile([sign, 0, 0, sign], (3, 1))
            source = {"normalTexture": {"index": 0, "extensions": {
                "KHR_texture_transform": {"texCoord": 1}}}}
            model = SimpleNamespace(doc={"materials": [source]}, accessor=[alt, frame].__getitem__)
            results = []
            for attributes in ({"TEXCOORD_1": 0}, {"TEXCOORD_1": 0, "TANGENT": 1}):
                item = dict(pos=pos, normal=nrm, ids=np.array([[0, 1, 2]], np.uint32),
                            uv=uv, mat_id=0, color=None, targets=[], joint_arrays=[], weight_arrays=[])
                bind_tangents(model, item, {"attributes": attributes})
                np.testing.assert_array_equal(item["normal_uv"], alt)
                np.testing.assert_array_equal(item["tangent"], frame)
                t = item["tangent"]
                results.append(np.cross(nrm, t[:, :3]) * t[:, 3, None])
            np.testing.assert_array_equal(results[0], results[1])
            np.testing.assert_array_equal(results[0], np.tile([0, 1, 0], (3, 1)))

    def test_normal_map_samples_selected_uv_in_the_rasterizer(self):
        pixels = pattern()
        uv0 = mesh().normal[:, :2].astype(np.float32)
        material_source = {**source(), "normalTexture": {"index": 0}}
        batch = mesh()
        batch.mat = material(type("Image", (), {"texture": lambda _, info: (pixels, 10497, 10497)})(),
                             material_source, full_mtoon=True)
        batch.tangent = np.tile([1., 0, 0, 1], (len(batch.pos), 1))
        batch.uv = uv0
        mvp = camera_matrix(np.array([0, 0, 3.]), np.zeros(3), 45, 1, 0.1, 10)
        light = {"direction": [0.5, 0.4, 0.75], "color": [1]*3, "ambient": 0.2, "diffuse": 0.8, "shadowMap": 0}
        def render(b):
            return draw_scene([b], mvp, 80, 80, 1, [0.025]*3, light)[0]
        alternate = np.ascontiguousarray(uv0 + [0.25, -0.35], dtype=np.float32)
        expected = render(replace(batch, uv=alternate))
        self.assertGreater(np.count_nonzero(expected != render(batch)), 500)
        np.testing.assert_array_equal(expected, render(replace(batch, normal_uv=alternate)))

        # 反射面をまたぐ三角形は鏡像パスで新しい頂点に切り直す。
        from test_reflection import MIRROR, surface
        spec = MIRROR | {"position": [0, -0.23, 0]}
        mvp = camera_matrix(np.array([0., 1.5, 3.]), np.zeros(3), 45, 1, 0.1, 10)
        def mirrored(b, mirrors):
            return draw_scene([surface(spec), b], mvp, 120, 120, 1, [0.025]*3,
                              light | {"reflectors": mirrors})[0]
        selected = replace(batch, normal_uv=alternate)
        image = mirrored(selected, [spec])
        self.assertGreater(np.count_nonzero(image != mirrored(selected, [])), 100)
        np.testing.assert_array_equal(image, mirrored(replace(batch, uv=alternate), [spec]))

    def test_each_texture_reads_its_own_uv_set(self):
        from types import SimpleNamespace
        from mtoon import face_coordinates
        from scene_draw import material_uv_batches
        batch = mesh()
        uv0 = np.ascontiguousarray(batch.normal[:, :2], np.float32)
        uv1 = np.ascontiguousarray(uv0 * [0.6, -0.8] + [0.2, 0.3], np.float32)
        model = SimpleNamespace(accessor=lambda i: uv1, texture=lambda info: (pattern(), 10497, 10497))
        mvp = camera_matrix(np.array([0., 0., 3.]), np.zeros(3), 45, 1, 0.1, 10)
        light = {"direction": [0.5, 0.4, 0.75], "color": [1]*3, "ambient": 0.2, "diffuse": 0.8,
                 "shadowMap": 0, "uvTime": 0.7}
        for name in ("shadeMultiplyTexture", "shadingShiftTexture", "baseColorTexture", "emissiveTexture"):
            for overridden in (False, True):
                material_source = source(uvAnimationScrollXSpeedFactor=0.3)
                if name == "baseColorTexture":
                    owner = material_source["pbrMetallicRoughness"]
                    material_source.update(alphaMode="MASK", alphaCutoff=0.5)
                elif name == "emissiveTexture":
                    owner = material_source
                    owner["emissiveFactor"] = [0.3]*3
                else:
                    owner = material_source["extensions"]["VRMC_materials_mtoon"]
                tex = {"index": 0}
                if overridden:
                    tex["extensions"] = {"KHR_texture_transform": {"texCoord": 1}}
                else:
                    tex["texCoord"] = 1
                owner[name] = tex
                batch.mat = material(model, material_source, full_mtoon=True)
                faces = face_coordinates(model, {"pos": batch.pos, "uv": uv0, "ids": batch.ids},
                                         {"attributes": {"TEXCOORD_1": 1}}, material_source)
                def draw_parts(parts):
                    return draw_scene(list(parts), mvp, 72, 72, 1, [0.02]*3, light)[0]
                actual = draw_parts(material_uv_batches(replace(batch, uv=uv0), faces))
                expected = draw_parts([replace(batch, uv=uv1)])
                self.assertLessEqual(np.abs(actual.astype(int) - expected).max(), 1, name)
                self.assertGreater(np.count_nonzero(actual != draw_parts([replace(batch, uv=uv0)])), 60)

                if name == "baseColorTexture":
                    from expression import shade
                    state = {"scale": np.ones(2), "offset": np.array([0.25, 0.])}
                    shifted, _ = shade(batch.mat, uv0, state)
                    with_bind = draw_parts(material_uv_batches(replace(batch, mat=shifted, uv=uv0), faces))
                    # 他のテクスチャを持たない材質なので、この差分は基底色のUV変換だけを検査する。
                    direct = draw_parts([replace(batch, uv=uv1 + np.array([.25, 0], np.float32))])
                    self.assertLessEqual(np.abs(with_bind.astype(int) - direct).max(), 1)
                    self.assertGreater(np.count_nonzero(with_bind != actual), 60)

    def test_transforms_interpolate_from_each_texture_initial_value(self):
        from types import SimpleNamespace
        from expression import shade
        tex = {"index": 0, "extensions": {"KHR_texture_transform": {"scale": [2, 3], "offset": [0.25, 0.5]}}}
        src = source(shadeMultiplyTexture={"index": 0})
        src["pbrMetallicRoughness"]["baseColorTexture"] = tex
        model = SimpleNamespace(texture=lambda info: (pattern(), 10497, 10497))
        mat = material(model, src, full_mtoon=True)
        for weight in (0., 0.5, 1., 1.5):
            state = {"scale": np.ones(2), "offset": np.zeros(2), "transform_weight": weight}
            frame, _ = shade(mat, np.zeros((3, 2)), state)
            np.testing.assert_allclose(frame.base.uv_matrix[:],
                                       [2-weight, 0, 0.25*(1-weight), 0, 3-2*weight, 0.5*(1-weight)])
            np.testing.assert_array_equal(frame.shade.uv_matrix[:], [1, 0, 0, 0, 1, 0])

    def test_generated_morph_tangent_follows_new_geometry_and_retains_unused_vertices(self):
        from types import SimpleNamespace
        from mtoon import bind_tangents, generate_corner_tangents
        pos = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, -2, 0]])
        turned = pos[:, [1, 0, 2]].copy()
        turned[:, 0] *= -1
        item = dict(pos=pos, normal=np.tile([0., 0, 1], (4, 1)), uv=pos[:, :2].copy(),
                    ids=np.array([[0, 1, 2]], np.uint32), color=None, mat_id=0,
                    targets=[(turned-pos, None)], joint_arrays=[], weight_arrays=[])
        model = SimpleNamespace(doc={"materials": [{"normalTexture": {"index": 0}}]})
        bind_tangents(model, item, {"attributes": {}, "targets": [{"POSITION": 1}]})
        self.assertTrue(item["morph_tangents"])
        self.assertEqual(item["pos"][:, 1].min(), -2)
        final = generate_corner_tangents(item, item["pos"] + item["targets"][0][0], item["normal"])
        np.testing.assert_allclose(final, np.tile([0., 1, 0, 1], (3, 1)))

    def test_skin_loader_checks_abi_before_first_batch(self):
        from unittest.mock import Mock, patch
        from types import SimpleNamespace
        import gltf
        for library in (SimpleNamespace(), SimpleNamespace(skin_layout_matches=Mock(return_value=0))):
            with patch.object(gltf, "_LIB", None), patch.object(gltf.ct, "CDLL", return_value=library):
                with self.assertRaisesRegex(ValueError, "ABI"):
                    gltf._get_lib()

    def test_provided_tangent_and_negative_skin_scale(self):
        from gltf import Model

        model = Model.__new__(Model)
        model._use_fast_path, model.full_mtoon = True, True
        model._prim_cache, model._skin_inv_bind = None, {}
        model.world = {0: np.eye(4), 1: np.diag([-2.0, 1.0, 1.0, 1.0])}
        primitive = {
            "attributes": dict(
                POSITION=0, NORMAL=1, TANGENT=2, JOINTS_0=3, WEIGHTS_0=4
            ),
            "material": 0,
            "targets": [{"TANGENT": 5}],
        }
        arrays = [
            np.eye(3),
            np.tile([0, 0, 1.0], (3, 1)),
            np.tile([1, 0, 0, -1.0], (3, 1)),
            np.zeros((3, 4), np.uint16),
            np.tile([1, 0, 0, 0.0], (3, 1)),
            np.tile([0, 1, 0.0], (3, 1)),
        ]
        model.accessor = arrays.__getitem__
        model.doc = {
            "nodes": [{"mesh": 0, "skin": 0}, {}],
            "skins": [{"joints": [1]}],
            "meshes": [{"primitives": [primitive], "weights": [0.5]}],
            "materials": [{**source(), "normalTexture": {"index": 0}}],
        }
        (result,) = model.primitives(with_tangents=True)
        np.testing.assert_array_equal(result[8], np.tile([-2, 0.5, 0, 1.0], (3, 1)))

    def test_texture_transforms_apply_to_each_texture(self):
        pixels = np.array(
            [
                [[255, 255, 255, 255], [40, 50, 190, 255]],
                [[0, 0, 0, 255], [50, 190, 40, 255]],
            ],
            np.uint8,
        )
        a = source(shadeMultiplyTexture={"index": 0})
        a["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
        unchanged = draw(a, [pixels])
        a["extensions"]["VRMC_materials_mtoon"]["shadeMultiplyTexture"][
            "extensions"
        ] = {
            "KHR_texture_transform": {
                "scale": [0.5, 0.4],
                "offset": [0.1, 0.2],
                "rotation": 0.4,
            }
        }
        self.assertGreater(np.count_nonzero(unchanged != draw(a, [pixels])), 500)

    def test_feature_goldens(self):
        pixels = pattern()
        tex = {"index": 0}
        variants = {
            "base": source(),
            "rim": source(**RIM),
            "matcap": source(matcapTexture=tex, matcapFactor=[0.3, 0.4, 0.5]),
            "world-outline": source(
                outlineWidthMode="worldCoordinates", outlineWidthFactor=0.085
            ),
            "screen-outline": source(
                outlineWidthMode="screenCoordinates",
                outlineWidthFactor=0.075,
                outlineWidthMultiplyTexture=tex,
            ),
            "shift": source(shadingShiftTexture={**tex, "scale": 0.5}),
            "normal": {**source(), "normalTexture": tex},
        }
        animated = animated_source()
        variants["uv-0"] = variants["uv-1"] = animated
        actual = {
            k: hashlib.sha256(draw(v, [pixels], time=float(k == "uv-1"))).hexdigest()
            for k, v in variants.items()
        }
        self.assertEqual(len(set(actual.values())), len(actual))
        expected = json.loads((ROOT / "tests/goldens/mtoon-features.json").read_text())
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    if sys.argv[1:] == ["--mesh"]:
        b = mesh()
        print(
            json.dumps(
                {"pos": b.pos.ravel().tolist(), "normal": b.normal.ravel().tolist()}
            )
        )
    else:
        unittest.main()
