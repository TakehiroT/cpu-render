"""フルAOVシーケンス書き出し＋2D Motion Vector (aov_export.py) の単体・E2Eテスト。"""

import hashlib
import io
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import cli  # noqa: E402
from aov_export import (  # noqa: E402
    ALL_CHANNELS,
    export_aov_sequence,
    parse_channels,
    parse_frame_range,
    validate_aov_export,
    visualize_channel_rgb,
)


def _write_json(path: Path, doc):
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _write_cutout_quad_glb(path: Path, material_name="HoleMaskMat"):
    """中央が透明(alpha=0)・外周が不透明(alpha=255)な MASK テクスチャ付き四角形 GLB を生成する。"""
    # 16x16 RGBA テクスチャ（中央 8x8 が完全透明）
    tex = np.full((16, 16, 4), 255, dtype=np.uint8)
    tex[4:12, 4:12, 3] = 0
    png_buf = io.BytesIO()
    Image.fromarray(tex, mode="RGBA").save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    positions = np.array(
        [[-0.8, -0.8, 0.0], [0.8, -0.8, 0.0], [0.8, 0.8, 0.0], [-0.8, 0.8, 0.0]],
        dtype="<f4",
    )
    normals = np.array([[0.0, 0.0, 1.0]] * 4, dtype="<f4")
    uvs = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype="<f4")
    indices = np.array([0, 1, 2, 0, 2, 3], dtype="<u2")

    parts = [
        positions.tobytes(),
        normals.tobytes(),
        uvs.tobytes(),
        indices.tobytes(),
        png_bytes,
    ]
    offsets = []
    blob = bytearray()
    for part in parts:
        while len(blob) % 4 != 0:
            blob.append(0)
        offsets.append((len(blob), len(part)))
        blob.extend(part)
    while len(blob) % 4 != 0:
        blob.append(0)

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "CutoutQuad"}],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ]
            }
        ],
        "materials": [
            {
                "name": material_name,
                "alphaMode": "MASK",
                "alphaCutoff": 0.5,
                "doubleSided": True,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 0},
                },
            }
        ],
        "textures": [{"source": 0}],
        "images": [{"bufferView": 4, "mimeType": "image/png"}],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offsets[0][0], "byteLength": offsets[0][1]},
            {"buffer": 0, "byteOffset": offsets[1][0], "byteLength": offsets[1][1]},
            {"buffer": 0, "byteOffset": offsets[2][0], "byteLength": offsets[2][1]},
            {"buffer": 0, "byteOffset": offsets[3][0], "byteLength": offsets[3][1]},
            {"buffer": 0, "byteOffset": offsets[4][0], "byteLength": offsets[4][1]},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 4,
                "type": "VEC3",
                "min": [-0.8, -0.8, 0.0],
                "max": [0.8, 0.8, 0.0],
            },
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
        ],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(blob)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    chunk0 = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    chunk1 = struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    path.write_bytes(header + chunk0 + chunk1)


class TestAovExport(unittest.TestCase):
    def test_supported_features_and_parsers(self):
        self.assertIn("aov_sequence", cli.SUPPORTED_FEATURES)
        self.assertIn("motion_vector_aov", cli.SUPPORTED_FEATURES)
        parser = cli.build_parser()
        # --no-build は前置・後置のどちらの位置でも True が保持されること
        a_pre = parser.parse_args(["aov", "--no-build", "export", "s.json", "--out-dir", "o"])
        a_post = parser.parse_args(["aov", "export", "s.json", "--out-dir", "o", "--no-build"])
        self.assertTrue(getattr(a_pre, "no_build", False))
        self.assertTrue(getattr(a_post, "no_build", False))
        self.assertEqual(parse_channels(["all"]), ALL_CHANNELS)
        self.assertEqual(
            parse_channels(["depth,normal", "motionVector,depth"]),
            ("depth", "normal", "motionVector"),
        )
        self.assertEqual(parse_frame_range(None, 10), (0, 10))
        self.assertEqual(parse_frame_range("3", 10), (3, 4))
        self.assertEqual(parse_frame_range("2:6", 10), (2, 6))
        self.assertEqual(parse_frame_range(":4", 10), (0, 4))
        self.assertEqual(parse_frame_range("6:", 10), (6, 10))
        with self.assertRaises(ValueError):
            parse_channels(["unknownChannel"])
        with self.assertRaises(ValueError):
            parse_frame_range("5:5", 10)
        with self.assertRaises(ValueError):
            parse_frame_range("-1:3", 10)
        with self.assertRaises(ValueError):
            parse_frame_range("0:11", 10)

    def test_exact_motion_vectors_horizontal_vertical_and_camera_pan(self):
        """静止・水平移動・垂直移動(+Y→dy<0)・カメラパンの2D Motion Vectorが理論値と一致すること。"""
        w, h = 160, 90
        fov_deg = 45.0
        dist = 4.0
        view_h = 2.0 * dist * math.tan(math.radians(fov_deg * 0.5))
        view_w = view_h * (w / h)
        step_m = 0.25
        expected_dx = (step_m / view_w) * w
        expected_dy = (step_m / view_h) * h

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1) 静止シーン: ヒットは valid=1.0 かつ (0,0)、背景は valid=0.0
            static_scene = td_path / "static.json"
            _write_json(
                static_scene,
                {
                    "version": 1,
                    "fps": 30,
                    "frames": 3,
                    "samples": 1,
                    "resolution": [w, h],
                    "background": [0.05, 0.05, 0.08],
                    "light": {"direction": [0, 1, 1], "ambient": 0.5, "diffuse": 0.5},
                    "nodes": {
                        "box": {
                            "shape": "box",
                            "translation": [0.0, 0.0, 0.0],
                            "scale": [1.0, 1.0, 0.02],
                            "color": [0.8, 0.3, 0.2],
                        }
                    },
                    "cameras": {
                        "cam": {"eye": [0.0, 0.0, dist], "target": [0.0, 0.0, 0.0], "fov": fov_deg}
                    },
                    "shots": [{"start": 0, "camera": "cam"}],
                },
            )
            out_static = td_path / "out_static"
            export_aov_sequence(
                static_scene,
                out_static,
                channels=["depth", "objectId", "motionVector"],
                fmt="npy",
            )
            mv0 = np.load(out_static / "frame_00000.motionVector.npy")
            oid0 = np.load(out_static / "frame_00000.objectId.npy")
            hit0 = oid0 != 0
            self.assertEqual(mv0.shape, (h, w, 3))
            self.assertTrue(np.all(mv0[hit0, 2] == 1.0))
            self.assertTrue(np.all(mv0[~hit0, 2] == 0.0))
            self.assertLess(float(np.max(np.abs(mv0[hit0, :2]))), 1e-3)
            man_static = json.loads((out_static / "aov_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(man_static["frames"][0]["motionValid"])
            self.assertFalse(man_static["frames"][2]["motionValid"])
            self.assertEqual(man_static["frames"][2]["motionReason"], "boundary")

            # 2) オブジェクト斜め移動 (+X, +Y): 画面右(+dx)・画面上(-dy)
            obj_scene = td_path / "obj_move.json"
            _write_json(
                obj_scene,
                {
                    "version": 1,
                    "fps": 30,
                    "frames": 3,
                    "samples": 1,
                    "resolution": [w, h],
                    "background": [0.05, 0.05, 0.08],
                    "light": {"direction": [0, 1, 1], "ambient": 0.5, "diffuse": 0.5},
                    "nodes": {
                        "plate": {
                            "shape": "box",
                            "translation": {
                                "keys": [
                                    {"frame": 0, "value": [-step_m, -step_m, 0.0]},
                                    {"frame": 1, "value": [0.0, 0.0, 0.0]},
                                    {"frame": 2, "value": [step_m, step_m, 0.0]},
                                ]
                            },
                            "scale": [1.0, 1.0, 0.01],
                            "color": [0.2, 0.7, 0.9],
                        }
                    },
                    "cameras": {
                        "cam": {"eye": [0.0, 0.0, dist], "target": [0.0, 0.0, 0.0], "fov": fov_deg}
                    },
                    "shots": [{"start": 0, "camera": "cam"}],
                },
            )
            out_fwd = td_path / "out_fwd"
            export_aov_sequence(
                obj_scene, out_fwd, channels=["objectId", "motionVector"], fmt="npy", direction="forward"
            )
            mv_f = np.load(out_fwd / "frame_00001.motionVector.npy")
            hit_f = np.load(out_fwd / "frame_00001.objectId.npy") != 0
            self.assertAlmostEqual(float(np.median(mv_f[hit_f, 0])), expected_dx, delta=0.1)
            # +Y は画面上向きなので Y-down ピクセル座標では負 (-expected_dy)
            self.assertAlmostEqual(float(np.median(mv_f[hit_f, 1])), -expected_dy, delta=0.1)

            out_bwd = td_path / "out_bwd"
            export_aov_sequence(
                obj_scene, out_bwd, channels=["objectId", "motionVector"], fmt="npy", direction="backward"
            )
            mv_b = np.load(out_bwd / "frame_00001.motionVector.npy")
            hit_b = np.load(out_bwd / "frame_00001.objectId.npy") != 0
            self.assertAlmostEqual(float(np.median(mv_b[hit_b, 0])), expected_dx, delta=0.1)
            self.assertAlmostEqual(float(np.median(mv_b[hit_b, 1])), -expected_dy, delta=0.1)

            # 3) カメラが +X 平行移動: 静止プレートは画面左 (-expected_dx)
            cam_scene = td_path / "cam_pan.json"
            _write_json(
                cam_scene,
                {
                    "version": 1,
                    "fps": 30,
                    "frames": 2,
                    "samples": 1,
                    "resolution": [w, h],
                    "background": [0.05, 0.05, 0.08],
                    "light": {"direction": [0, 1, 1], "ambient": 0.5, "diffuse": 0.5},
                    "nodes": {
                        "plate": {
                            "shape": "box",
                            "translation": [0.0, 0.0, 0.0],
                            "scale": [1.0, 1.0, 0.01],
                            "color": [0.9, 0.8, 0.2],
                        }
                    },
                    "cameras": {
                        "cam": {
                            "eye": {
                                "keys": [
                                    {"frame": 0, "value": [0.0, 0.0, dist]},
                                    {"frame": 1, "value": [step_m, 0.0, dist]},
                                ]
                            },
                            "target": {
                                "keys": [
                                    {"frame": 0, "value": [0.0, 0.0, 0.0]},
                                    {"frame": 1, "value": [step_m, 0.0, 0.0]},
                                ]
                            },
                            "fov": fov_deg,
                        }
                    },
                    "shots": [{"start": 0, "camera": "cam"}],
                },
            )
            out_cam = td_path / "out_cam"
            export_aov_sequence(cam_scene, out_cam, channels=["objectId", "motionVector"], fmt="npy")
            mv_c = np.load(out_cam / "frame_00000.motionVector.npy")
            hit_c = np.load(out_cam / "frame_00000.objectId.npy") != 0
            self.assertAlmostEqual(float(np.median(mv_c[hit_c, 0])), -expected_dx, delta=0.1)
            self.assertAlmostEqual(float(np.median(mv_c[hit_c, 1])), 0.0, delta=0.05)

    def test_ssaa_samples_alpha_blend_and_cutout_mask_consistency(self):
        """samples=2(SSAA)・半透明面除外・MASKカットアウト+mipmapの穴抜き整合性を検証する。"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            glb_path = td_path / "hole.glb"
            _write_cutout_quad_glb(glb_path)

            scene_path = td_path / "complex.json"
            _write_json(
                scene_path,
                {
                    "version": 1,
                    "fps": 30,
                    "frames": 2,
                    "samples": 2,
                    "textureFilter": "trilinear",
                    "resolution": [96, 64],
                    "background": [0.0, 0.0, 0.0],
                    "light": {"direction": [0, 1, 1], "ambient": 0.5, "diffuse": 0.5},
                    "nodes": {
                        # 手前: 中央が透明な静止カットアウト板
                        "mask_fg": {
                            "model": "hole.glb",
                            "translation": [0.0, 0.0, 0.5],
                        },
                        # 奥: 右へ動く背景板（穴の奥から見える）
                        "moving_bg": {
                            "shape": "box",
                            "translation": {
                                "keys": [
                                    {"frame": 0, "value": [0.0, 0.0, -0.5]},
                                    {"frame": 1, "value": [0.4, 0.0, -0.5]},
                                ]
                            },
                            "scale": [3.0, 3.0, 0.02],
                            "color": [0.2, 0.6, 0.9],
                        },
                        # 左上: 半透明の板（画面内に明確に配置し、objectIdに出た画素で背後の変位が漏れないこと）
                        "glass": {
                            "shape": "box",
                            "translation": [-0.85, 0.35, 1.0],
                            "scale": [0.45, 0.45, 0.02],
                            "color": [1.0, 1.0, 1.0],
                            "alpha": 0.5,
                        },
                    },
                    "cameras": {
                        "cam": {"eye": [0.0, 0.0, 3.2], "target": [0.0, 0.0, 0.0], "fov": 45}
                    },
                    "shots": [{"start": 0, "camera": "cam"}],
                },
            )
            out_dir = td_path / "out_complex"
            export_aov_sequence(scene_path, out_dir, channels=["objectId", "motionVector"], fmt="npy")
            mv = np.load(out_dir / "frame_00000.motionVector.npy")
            oid = np.load(out_dir / "frame_00000.objectId.npy")
            man = json.loads((out_dir / "aov_manifest.json").read_text(encoding="utf-8"))
            inv_objs = {v: int(k) for k, v in man["objects"].items()}

            fg_mask = oid == inv_objs["mask_fg"]
            bg_mask = oid == inv_objs["moving_bg"]
            self.assertTrue(np.any(fg_mask))
            self.assertTrue(np.any(bg_mask))
            # 静止したカットアウト板の可視部: valid=1 かつ dx ≈ 0
            self.assertTrue(np.all(mv[fg_mask, 2] == 1.0))
            self.assertLess(float(np.max(np.abs(mv[fg_mask, :2]))), 1e-2)
            # 穴越しに見える動く背景板: valid=1 かつ dx > 4px（中央ピクセル (32, 48) が穴の中）
            self.assertEqual(int(oid[32, 48]), inv_objs["moving_bg"])
            self.assertEqual(float(mv[32, 48, 2]), 1.0)
            self.assertGreater(float(mv[32, 48, 0]), 4.0)
            # 半透明オブジェクトが実際に objectId へ描画されたことを確認したうえで valid=0 を検証
            self.assertIn("glass", inv_objs)
            glass_mask = oid == inv_objs["glass"]
            self.assertTrue(np.any(glass_mask))
            self.assertTrue(np.all(mv[glass_mask, 2] == 0.0))

    def test_deforming_scale_and_vanishing_node(self):
        """拡大変形での左右逆向きフロー・途中消滅ノードの遮蔽維持＋valid=0を検証。"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            scene_path = td_path / "deform.json"
            _write_json(
                scene_path,
                {
                    "version": 1,
                    "fps": 30,
                    "frames": 2,
                    "samples": 1,
                    "resolution": [120, 80],
                    "background": [0.0, 0.0, 0.0],
                    "light": {"direction": [0, 1, 1], "ambient": 0.5, "diffuse": 0.5},
                    "nodes": {
                        "expander": {
                            "shape": "box",
                            "translation": [0.0, 0.0, 0.0],
                            "scale": {
                                "keys": [
                                    {"frame": 0, "value": [1.0, 1.0, 0.02]},
                                    {"frame": 1, "value": [1.4, 1.0, 0.02]},
                                ]
                            },
                            "color": [0.7, 0.4, 0.9],
                        },
                        "vanisher": {
                            "shape": "box",
                            "translation": [0.0, 0.0, 0.5],
                            "scale": [0.25, 0.25, 0.02],
                            "visible": [0, 1],
                            "color": [0.9, 0.2, 0.2],
                        },
                    },
                    "cameras": {
                        "cam": {"eye": [0.0, 0.0, 3.5], "target": [0.0, 0.0, 0.0], "fov": 45}
                    },
                    "shots": [{"start": 0, "camera": "cam"}],
                },
            )
            out_dir = td_path / "out_deform"
            export_aov_sequence(scene_path, out_dir, channels=["objectId", "motionVector"], fmt="npy")
            mv = np.load(out_dir / "frame_00000.motionVector.npy")
            oid = np.load(out_dir / "frame_00000.objectId.npy")
            man = json.loads((out_dir / "aov_manifest.json").read_text(encoding="utf-8"))
            inv_objs = {v: int(k) for k, v in man["objects"].items()}
            exp_mask = oid == inv_objs["expander"]
            van_mask = oid == inv_objs["vanisher"]
            xs_grid = np.broadcast_to(np.arange(120)[None, :], (80, 120))
            self.assertLess(float(np.median(mv[exp_mask & (xs_grid < 50), 0])), -2.0)
            self.assertGreater(float(np.median(mv[exp_mask & (xs_grid > 70), 0])), 2.0)
            self.assertTrue(np.all(mv[van_mask, 2] == 0.0))
            self.assertTrue(np.all(mv[van_mask, :2] == 0.0))

    def test_multi_scene_sequence_material_id_remap_and_cut_discontinuity(self):
        """異なる2子シーン(同heroノード・同slot 0・別材質名)で材質ID衝突せず、別シーン同名ノードを誤マッチしないこと。"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            glb_a = td_path / "a.glb"
            glb_b = td_path / "b.glb"
            _write_cutout_quad_glb(glb_a, material_name="MatAlpha")
            _write_cutout_quad_glb(glb_b, material_name="MatBeta")
            scene_a = td_path / "scene_a.json"
            scene_b = td_path / "scene_b.json"
            for sp, glb_name, x_pos in (
                (scene_a, "a.glb", -0.3),
                (scene_b, "b.glb", 0.3),
            ):
                _write_json(
                    sp,
                    {
                        "version": 1,
                        "fps": 24,
                        "frames": 2,
                        "samples": 1,
                        "resolution": [64, 48],
                        "background": [0.02, 0.03, 0.05],
                        "light": {"direction": [0, 1, 1], "ambient": 0.5, "diffuse": 0.5},
                        "nodes": {"hero": {"model": glb_name, "translation": [x_pos, 0.0, 0.0]}},
                        "cameras": {"c": {"eye": [0, 0, 3], "target": [0, 0, 0], "fov": 45}},
                        "shots": [{"start": 0, "camera": "c"}],
                    },
                )
            seq_path = td_path / "multi.json"
            _write_json(
                seq_path,
                {
                    "version": 1,
                    "sequence": [
                        {"scene": "scene_a.json", "in": 0, "out": 2},
                        {"scene": "scene_b.json", "in": 0, "out": 2},
                    ],
                },
            )
            out_seq = td_path / "out_multi"
            # --no-reset-on-cut でも別子シーン境界(frame 1 -> 2)は shot_cut で無効化される
            export_aov_sequence(
                seq_path,
                out_seq,
                channels=["materialId", "motionVector"],
                fmt="npy",
                reset_on_cut=False,
            )
            man = json.loads((out_seq / "aov_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["frames"][1]["motionReason"], "shot_cut")
            self.assertFalse(man["frames"][1]["motionValid"])
            mat_names = {entry["name"] for entry in man["materials"].values()}
            self.assertEqual(mat_names, {"MatAlpha", "MatBeta"})
            self.assertTrue(all("scene" in entry for entry in man["materials"].values()))
            self.assertTrue(validate_aov_export(out_seq / "aov_manifest.json")["ok"])

    def test_cli_e2e_no_build_determinism_and_validation_guards(self):
        """CLI --no-build 位置・空ディレクトリ保護・決定論性・厳格validate全異常系を検証。"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            scene_path = td_path / "cuts.json"
            _write_json(
                scene_path,
                {
                    "version": 1,
                    "fps": 24,
                    "frames": 4,
                    "samples": 1,
                    "resolution": [80, 48],
                    "background": [0.02, 0.03, 0.05],
                    "light": {"direction": [-0.4, 0.8, 0.6], "ambient": 0.4, "diffuse": 0.6},
                    "nodes": {
                        "hero": {
                            "shape": "sphere",
                            "translation": {
                                "keys": [
                                    {"frame": 0, "value": [-0.2, 0.5, 0.0]},
                                    {"frame": 3, "value": [0.4, 0.5, 0.0]},
                                ]
                            },
                            "scale": [0.6, 0.6, 0.6],
                            "color": [0.4, 0.6, 0.9],
                        },
                    },
                    "cameras": {
                        "cam_a": {"eye": [0.0, 0.7, 3.0], "target": [0.0, 0.5, 0.0], "fov": 40},
                        "cam_b": {"eye": [2.2, 1.1, 2.2], "target": [0.0, 0.5, 0.0], "fov": 38},
                    },
                    "shots": [
                        {"start": 0, "camera": "cam_a"},
                        {"start": 2, "camera": "cam_b"},
                    ],
                },
            )

            out_a = td_path / "aov_a"
            out_b = td_path / "aov_b"
            # サブコマンド後ろに --no-build を置いても動作すること
            p_exp = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "aov", "export",
                    str(scene_path), "--channels", "all", "--format", "both",
                    "--out-dir", str(out_a), "--no-build",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_exp.returncode, 0, p_exp.stderr or p_exp.stdout)

            # 既存の空ディレクトリも置換せず確実に拒否する
            empty_dir = td_path / "existing_empty"
            empty_dir.mkdir()
            with self.assertRaises(ValueError):
                export_aov_sequence(scene_path, empty_dir, channels=["rgb"], fmt="png")

            # ショット切替境界 PNG は R=128, G=128, B=0（無効マスク）
            with Image.open(out_a / "frame_00001.motionVector.png") as im:
                self.assertEqual(im.size, (80, 48))
                arr = np.asarray(im)
                self.assertTrue(np.all(arr[..., 0] == 128))
                self.assertTrue(np.all(arr[..., 1] == 128))
                self.assertTrue(np.all(arr[..., 2] == 0))

            # 2回目実行との決定論的バイト完全一致
            export_aov_sequence(scene_path, out_b, channels=["all"], fmt="both")
            self.assertEqual(
                (out_a / "aov_manifest.json").read_bytes(),
                (out_b / "aov_manifest.json").read_bytes(),
            )

            # CLI validate 正常通過（前後どちらの --no-build 位置も許容）
            p_val = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "aov", "--no-build", "validate",
                    str(out_a / "aov_manifest.json"),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_val.returncode, 0, p_val.stderr or p_val.stdout)
            self.assertEqual(json.loads(p_val.stdout)["checkedFiles"], 4 * len(ALL_CHANNELS) * 2)

            # 異常系はそれぞれ独立コピーで実行し、狙ったガードのエラー文言まで固定検証する
            def _clone_case(name):
                dst = td_path / f"case_{name}"
                shutil.copytree(out_b, dst)
                man_path = dst / "aov_manifest.json"
                return dst, man_path, json.loads(man_path.read_text(encoding="utf-8"))

            # 1) symlink パストラバーサル: root 内に正規ファイル名で外部を指す symlink を配置し is_relative_to で拒否
            c_dir, c_man_p, _ = _clone_case("symlink_escape")
            outside_copy = td_path / "outside_objectId.npy"
            shutil.copy2(c_dir / "frame_00000.objectId.npy", outside_copy)
            (c_dir / "frame_00000.objectId.npy").unlink()
            (c_dir / "frame_00000.objectId.npy").symlink_to(outside_copy)
            with self.assertRaisesRegex(ValueError, "見つからないか範囲外"):
                validate_aov_export(c_man_p)

            # 2) PNG 寸法不一致（ハッシュも一致させた2x2 PNG）を拒否
            c_dir, c_man_p, c_man = _clone_case("bad_png_size")
            small_png = c_dir / "frame_00000.rgb.png"
            Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(small_png)
            c_man["frames"][0]["files"]["rgb"]["png"]["sha256"] = hashlib.sha256(
                small_png.read_bytes()
            ).hexdigest()
            _write_json(c_man_p, c_man)
            with self.assertRaisesRegex(ValueError, "モードまたは寸法"):
                validate_aov_export(c_man_p)

            # 3) NPY 実データ形状不一致（メタデータは正規のまま実配列だけ差し替え＋ハッシュ一致）を拒否
            c_dir, c_man_p, c_man = _clone_case("bad_mv_shape")
            bad_mv = c_dir / "frame_00000.motionVector.npy"
            np.save(bad_mv, np.zeros((48, 80), dtype=np.float32))
            c_man["frames"][0]["files"]["motionVector"]["npy"]["sha256"] = hashlib.sha256(
                bad_mv.read_bytes()
            ).hexdigest()
            _write_json(c_man_p, c_man)
            with self.assertRaisesRegex(ValueError, "実データの dtype/shape"):
                validate_aov_export(c_man_p)

            # 4) NPZ アーカイブを .npy 名で偽装しても通常の ValueError で拒否
            c_dir, c_man_p, c_man = _clone_case("bad_npz")
            npz_path = c_dir / "frame_00000.depth.npy"
            buf = io.BytesIO()
            np.savez(buf, a=np.zeros((48, 80), dtype=np.float32))
            npz_path.write_bytes(buf.getvalue())
            c_man["frames"][0]["files"]["depth"]["npy"]["sha256"] = hashlib.sha256(
                npz_path.read_bytes()
            ).hexdigest()
            _write_json(c_man_p, c_man)
            with self.assertRaisesRegex(ValueError, "単一配列 .npy ではない"):
                validate_aov_export(c_man_p)

            # 5) 矛盾する motionValid=True + motionReason="boundary" をスキーマで拒否
            _, c_man_p, c_man = _clone_case("bad_state")
            c_man["frames"][3]["motionValid"] = True
            _write_json(c_man_p, c_man)
            with self.assertRaisesRegex(ValueError, "スキーマ違反"):
                validate_aov_export(c_man_p)

            # 6) チャンネル間のファイル名入替（normal と albedo を入替）をファイル名規約で拒否
            _, c_man_p, c_man = _clone_case("swapped_channel")
            c_man["frames"][0]["files"]["normal"]["npy"], c_man["frames"][0]["files"]["albedo"]["npy"] = (
                c_man["frames"][0]["files"]["albedo"]["npy"],
                c_man["frames"][0]["files"]["normal"]["npy"],
            )
            _write_json(c_man_p, c_man)
            with self.assertRaisesRegex(ValueError, "ファイル名が規約"):
                validate_aov_export(c_man_p)

            # 7) 重複キーを含むマニフェスト JSON を拒否
            dup_json_path = td_path / "dup_key.json"
            dup_json_path.write_text('{"width": 10, "width": 80}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "重複キー"):
                validate_aov_export(dup_json_path)

            # 8) 空の .npy (EOFError) をファイル単位の ValueError に変換
            c_dir, c_man_p, c_man = _clone_case("empty_npy")
            empty_npy = c_dir / "frame_00000.depth.npy"
            empty_npy.write_bytes(b"")
            c_man["frames"][0]["files"]["depth"]["npy"]["sha256"] = hashlib.sha256(b"").hexdigest()
            _write_json(c_man_p, c_man)
            with self.assertRaisesRegex(ValueError, "読み込みに失敗"):
                validate_aov_export(c_man_p)

            # 9) motionDirection と motionFormula の矛盾をスキーマで拒否
            _, c_man_p, c_man = _clone_case("bad_formula")
            c_man["encoding"]["motionFormula"] = "screen(t) - screen(t-1)"
            _write_json(c_man_p, c_man)
            with self.assertRaisesRegex(ValueError, "スキーマ違反"):
                validate_aov_export(c_man_p)

            # 10) 無効フレーム(boundary)で valid=1 を含む motionVector NPY / PNG を拒否
            c_dir, c_man_p, c_man = _clone_case("invalid_frame_nonzero_valid_npy")
            mv3 = c_dir / "frame_00003.motionVector.npy"
            bad_mv3 = np.zeros((48, 80, 3), dtype=np.float32)
            bad_mv3[0, 0, 2] = 1.0
            np.save(mv3, bad_mv3)
            c_man["frames"][3]["files"]["motionVector"]["npy"]["sha256"] = hashlib.sha256(
                mv3.read_bytes()
            ).hexdigest()
            _write_json(c_man_p, c_man)
            with self.assertRaisesRegex(ValueError, "無効フレームに有効な"):
                validate_aov_export(c_man_p)

            c_dir, c_man_p, c_man = _clone_case("invalid_frame_nonzero_valid_png")
            mv3_png = c_dir / "frame_00003.motionVector.png"
            bad_png_arr = np.full((48, 80, 3), 128, dtype=np.uint8)
            bad_png_arr[..., 2] = 0
            bad_png_arr[0, 0, 2] = 255
            Image.fromarray(bad_png_arr, mode="RGB").save(mv3_png)
            c_man["frames"][3]["files"]["motionVector"]["png"]["sha256"] = hashlib.sha256(
                mv3_png.read_bytes()
            ).hexdigest()
            _write_json(c_man_p, c_man)
            with self.assertRaisesRegex(ValueError, "無効フレームの motionVector PNG"):
                validate_aov_export(c_man_p)

            # 11) objectId / materialId が参照する項目を辞書から削除した場合は拒否
            _, c_man_p, c_man = _clone_case("missing_object_map")
            c_man["objects"] = {}
            _write_json(c_man_p, c_man)
            with self.assertRaisesRegex(ValueError, "未登録の ID"):
                validate_aov_export(c_man_p)

            _, c_man_p, c_man = _clone_case("missing_material_map")
            c_man["materials"] = {}
            _write_json(c_man_p, c_man)
            with self.assertRaisesRegex(ValueError, "未登録の ID"):
                validate_aov_export(c_man_p)

            # 12) スキーマ受理済みの整数表現 0.0 でも正常にファイル検証まで通ること
            _, c_man_p, c_man = _clone_case("float_zero_frame")
            c_man["frames"][0]["frame"] = 0.0
            _write_json(c_man_p, c_man)
            self.assertTrue(validate_aov_export(c_man_p)["ok"])

            # 13) 極小の正 flow_range=1e-50 でもゼロ変位成分が 128 に正規化されること
            tiny_mv = np.array([[[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]]], dtype=np.float32)
            vis_tiny = visualize_channel_rgb(
                "motionVector",
                tiny_mv,
                hit_mask=np.ones((1, 2), dtype=bool),
                flow_range=1e-50,
            )
            self.assertEqual(int(vis_tiny[0, 0, 0]), 255)
            self.assertEqual(int(vis_tiny[0, 0, 1]), 128)
            self.assertEqual(int(vis_tiny[0, 1, 0]), 128)
            self.assertEqual(int(vis_tiny[0, 1, 1]), 128)
            self.assertEqual(int(vis_tiny[0, 0, 2]), 255)


if __name__ == "__main__":
    unittest.main()
