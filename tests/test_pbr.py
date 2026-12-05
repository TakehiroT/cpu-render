"""白色炉・独立した半球積分・各種光源で金属材質と環境ベイクを検査する。"""

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ibl import (
    Environment,
    bake_arrays,
    brdf_lut,
    direct_lut,
    directions,
    read_hdr,
    sh_basis,
)
from render import material
from scene_draw import Batch, camera_matrix, draw_scene


def furnace(root):
    src = root / "white.hdr"
    # RGBE 128 * 2^(129-136) = 1。ヘッダーの後は旧式の非圧縮走査線。
    raw = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 32 +X 64\n" + bytes(
        [128, 128, 128, 129]
    ) * (64 * 32)
    src.write_bytes(raw)
    return Environment(
        src, hashlib.sha256(raw).hexdigest(), {"resolution": 16, "samples": 64}, root
    )


def draw(source, light, env=None):
    tex = np.array([[[0, 128, 255, 255]]], np.uint8)
    model = SimpleNamespace(texture=lambda info: (tex, 10497, 10497))
    mat = material(model, source, physical=True, allow_blend=True)
    quad = Batch(
        np.array(
            [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]]
        ),
        np.tile([0.0, 0.0, 1.0], (4, 1)),
        np.zeros((4, 2)),
        np.ones((4, 4)),
        np.array([[0, 1, 2], [0, 2, 3]]),
        mat,
        False,
        "metal",
    )
    mvp = camera_matrix(np.array([0.0, 0.0, 3.0]), np.zeros(3), 44, 1, 0.1, 10)
    lighting = {
        "direction": [0, 0, 1],
        "color": [1, 1, 1],
        "ambient": 0,
        "diffuse": 0,
        "shadowMap": 0,
    } | light
    return draw_scene(
        [quad], mvp, 48, 48, 1, [0, 0, 0], lighting, environment=env or direct_lut()
    )[0]


class PbrTests(unittest.TestCase):
    def test_split_sum_against_independent_hemisphere_quadrature(self):
        table = brdf_lut(4096)
        # cosθ と方位を一様に刻む直接積分。ベイク側の半ベクトル列を使わない。
        nz = (np.arange(144) + 0.5)[:, None] / 144
        phi = (np.arange(240) + 0.5)[None, :] * 2 * np.pi / 240
        lx = np.sqrt(1 - nz * nz) * np.cos(phi)
        for rough_i, v_i in [(17, 13), (23, 26), (29, 7), (25, 0), (26, 31)]:
            nv = (v_i + 0.5) / 32
            a2 = ((rough_i + 0.5) / 32) ** 4
            vl = nv * nz + np.sqrt(1 - nv * nv) * lx
            vh = np.sqrt((1 + vl) * 0.5)
            nh = (nv + nz) / (2 * vh)
            distribution = a2 / (np.pi * (nh * nh * (a2 - 1) + 1) ** 2)
            vis = 0.5 / (
                nz * np.sqrt(nv * nv * (1 - a2) + a2)
                + nv * np.sqrt(nz * nz * (1 - a2) + a2)
            )
            weight = distribution * vis * nz * (2 * np.pi)
            f = (1 - vh) ** 5
            np.testing.assert_allclose(
                table[rough_i, v_i],
                [np.mean(weight * (1 - f)), np.mean(weight * f)],
                atol=0.002,
            )

    def test_constant_environment_byte_stability_sh_and_white_furnace(self):
        with tempfile.TemporaryDirectory() as temp:
            env = furnace(Path(temp))
            np.testing.assert_array_equal(
                read_hdr(env.source.read_bytes()), np.ones((32, 64, 3))
            )
            env.bake()
            first = env.path.read_bytes()
            env.bake()
            self.assertEqual(env.path.read_bytes(), first)
            sh, *mips, _ = env.read()
            np.testing.assert_allclose(sh[0] * 0.2820947918, np.pi, atol=2e-6)
            self.assertLess(abs(sh[1:]).max(), 0.008)
            for mip in mips:
                np.testing.assert_allclose(mip, 1, atol=1e-6)
            for metal in (0, 0.5, 1):
                for rough in (0.1, 0.55, 1):
                    pixels = draw(
                        {
                            "pbrMetallicRoughness": {
                                "metallicFactor": metal,
                                "roughnessFactor": rough,
                            }
                        },
                        {},
                        env.native(),
                    )
                    self.assertLessEqual(
                        abs(pixels[20:27, 20:27].astype(int) - 255).max(), 1
                    )
            env.path.write_bytes(first[:-1] + bytes([first[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "チェックサム"):
                env.read()

    def test_punctual_and_directional_metal_rough_texture_and_blend(self):
        fixed = {
            "metallicFactor": 1,
            "roughnessFactor": 128 / 255,
            "baseColorFactor": [1, 0.25, 0.05, 1],
        }
        textured = fixed | {
            "metallicRoughnessTexture": {"index": 0},
            "roughnessFactor": 1,
        }
        lights = [{"diffuse": 0.4}]
        for spec in (
            {"type": "point", "position": [0.1, 0, 1]},
            {
                "type": "spot",
                "position": [0, 0, 1],
                "target": [0, 0, 0],
                "innerConeAngle": 12,
                "outerConeAngle": 30,
            },
            {"type": "tube", "start": [-0.1, 0, 1], "end": [0.1, 0, 1], "radius": 0.05},
        ):
            lights.append(
                {"lights": [{"id": "key", "intensity": 0.4, "color": [1, 1, 1]} | spec]}
            )
        for light in lights:
            pixels = draw({"pbrMetallicRoughness": fixed}, light)
            np.testing.assert_array_equal(
                pixels, draw({"pbrMetallicRoughness": textured}, light)
            )
            self.assertGreater(int(pixels[24, 24, 0]), int(pixels[24, 24, 2]) + 12)
            blend = draw(
                {
                    "alphaMode": "BLEND",
                    "pbrMetallicRoughness": fixed
                    | {"baseColorFactor": [1, 0.25, 0.05, 0.5]},
                },
                light,
            )
            self.assertLess(blend[24, 24, 0], pixels[24, 24, 0])
            self.assertGreater(blend[24, 24, 0], 0)
        toon = {"extensions": {"VRMC_materials_mtoon": {}}}
        self.assertFalse(material(None, toon, physical=True).pbr)
        self.assertTrue(material(None, toon, physical=True, pbr_mtoon=True).pbr)
        self.assertFalse(
            material(
                None, {"extensions": {"KHR_materials_unlit": {}}}, physical=True
            ).pbr
        )

    def test_legacy_vrm_materials_preserve_toon_and_unlit_in_pbr_scenes(self):
        from types import SimpleNamespace
        from scene import Scene

        instance = Scene.__new__(Scene)
        instance.mipmapped = True
        instance.full_mtoon = False
        model = SimpleNamespace(
            doc={
                "materials": [{}, {}, {}],
                "extensions": {
                    "VRM": {
                        "materialProperties": [
                            {"shader": "VRM/MToon"},
                            {"shader": "VRM/UnlitTexture"},
                        ]
                    }
                },
            }
        )
        for include, expected in [(False, [0, 0, 1]), (True, [1, 0, 1])]:
            instance.pbr = {"includeMToon": include}
            self.assertEqual(
                [instance.model_material(model, i).pbr for i in range(3)], expected
            )

    def test_directional_sh_and_octahedral_orientation(self):
        incoming = directions(256, 128)
        # この一次の環境はSH9で正確に表現できる。既知の立体角積分と比較する。
        image = 0.7 + 0.22 * incoming
        sh, mirror, *_ = bake_arrays(image, 32, 32)
        axes = np.array(
            [
                [1.0, 0, 0],
                [0, 1.0, 0],
                [0, 0, 1.0],
                [-1.0, 0, 0],
                [0, -1.0, 0],
                [0, 0, -1.0],
            ]
        )
        np.testing.assert_allclose(
            sh_basis(axes) @ sh,
            np.pi * 0.7 + (2 * np.pi / 3) * 0.22 * axes,
            atol=0.0001,
        )
        # 八面体の赤道は各辺の中心。上辺と下辺で青成分が逆、左右端で赤成分が逆になる。
        mid = mirror.shape[0] // 2
        self.assertGreater(mirror[mid, -2, 0] - mirror[mid, 1, 0], 0.4)
        self.assertGreater(mirror[-2, mid, 2] - mirror[1, mid, 2], 0.4)
        np.testing.assert_allclose(mirror[0, 1:-1], mirror[1, -2:0:-1], atol=1e-12)
