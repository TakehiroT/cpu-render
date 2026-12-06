"""AOV Motion-Vector ワープ & DaVinci Fusion コンポジットブリッジの単体・E2Eテスト。"""

import json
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
from aov_bridge import (  # noqa: E402
    DEPTH_BG_CODE,
    MOTION_ZERO_CODE,
    decode_depth_u16,
    decode_motion_u16,
    encode_depth_u16,
    encode_motion_u16,
    read_png_16,
    validate_bridge_manifest,
    validate_fusion_comp,
    warp_step_backward_gather,
    write_png_16,
)


class TestAovBridge(unittest.TestCase):
    def test_supported_features_and_16bit_png_roundtrip(self):
        self.assertIn("aov_warp", cli.SUPPORTED_FEATURES)
        self.assertIn("compositing_bridge", cli.SUPPORTED_FEATURES)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 16-bit Depth PNG 往復精度（背景 depth=0 -> 65535、ヒット -> 0..65534）
            depth = np.linspace(0.5, 10.0, 24 * 32, dtype=np.float32).reshape(24, 32)
            depth[0:4, 0:4] = 0.0  # 背景(非ヒット)
            d_u16, d_clip = encode_depth_u16(depth, depth_max=10.0)
            self.assertEqual(d_clip, 0)
            self.assertTrue(np.all(d_u16[0:4, 0:4] == DEPTH_BG_CODE))
            d_path = root / "depth16.png"
            write_png_16(d_path, d_u16)
            d_back = read_png_16(d_path)
            self.assertTrue(np.array_equal(d_u16, d_back))
            d_m = decode_depth_u16(d_back, scale=10.0, offset=0.0)
            self.assertTrue(np.all(d_m[0:4, 0:4] == 0.0))
            hit = depth > 0.0
            self.assertLessEqual(
                float(np.max(np.abs(d_m[hit] - depth[hit]))),
                10.0 / 65534.0 + 1e-6,
            )
            with Image.open(d_path) as im:
                self.assertEqual(im.size, (32, 24))

            # 16-bit RGB Motion PNG 対称往復精度（0.0 -> 32767 -> 厳密 0.0）+ 無効画素ゼロ化
            mv = np.zeros((16, 20, 3), dtype=np.float32)
            mv[..., 0] = np.linspace(-30.0, 30.0, 20)[None, :]
            mv[..., 1] = np.linspace(-15.0, 15.0, 16)[:, None]
            mv[..., 2] = 1.0
            mv[8, 10, :2] = 0.0  # 厳密ゼロ往復点
            mv[0:4, 0:4, 2] = 0.0  # 無効画素
            mv_u16, m_clip = encode_motion_u16(mv, flow_range=32.0)
            self.assertEqual(m_clip, 0)
            self.assertEqual(int(mv_u16[8, 10, 0]), MOTION_ZERO_CODE)
            self.assertEqual(int(mv_u16[8, 10, 1]), MOTION_ZERO_CODE)
            m_path = root / "motion16.png"
            write_png_16(m_path, mv_u16)
            m_back = read_png_16(m_path)
            self.assertTrue(np.array_equal(mv_u16, m_back))
            mv_dec = decode_motion_u16(m_back, flow_range=32.0)
            self.assertEqual(float(mv_dec[8, 10, 0]), 0.0)
            self.assertEqual(float(mv_dec[8, 10, 1]), 0.0)
            valid = mv[..., 2] == 1.0
            self.assertLessEqual(
                float(np.max(np.abs(mv_dec[valid, :2] - mv[valid, :2]))),
                32.0 / 32767.0 + 1e-5,
            )
            self.assertTrue(np.all(mv_dec[~valid] == 0.0))

            # 破損 PNG は ValueError で安全拒否
            broken = root / "broken.png"
            broken.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
            with self.assertRaises(ValueError):
                read_png_16(broken)

    def test_backward_gather_translation_masked_bilinear_forward_and_fb_occlusion(self):
        h, w = 24, 32
        yy, xx = np.mgrid[0:h, 0:w]
        src_rgb = np.stack(
            [
                ((xx * 7) % 256).astype(np.uint8),
                ((yy * 10) % 256).astype(np.uint8),
                np.full((h, w), 120, dtype=np.uint8),
            ],
            axis=-1,
        )
        src_valid = np.ones((h, w), dtype=bool)

        # 全画素 (+4, +2) px 移動した backward MV (screen(t) - screen(t-1) = (+4, +2))
        mv_bwd = np.zeros((h, w, 3), dtype=np.float32)
        mv_bwd[..., 0] = 4.0
        mv_bwd[..., 1] = 2.0
        mv_bwd[..., 2] = 1.0

        # objectId: 領域 (y=10..15, x=10..15) だけ ID 不一致
        obj_prev = np.ones((h, w), dtype=np.uint32)
        obj_curr = np.ones((h, w), dtype=np.uint32)
        obj_curr[10:15, 10:15] = 2

        # pair forward MV: ターゲット (y=16..20, x=16..20) が参照する prev (y=14..18, x=12..16) に大誤差を注入
        mv_fwd = np.zeros((h, w, 3), dtype=np.float32)
        mv_fwd[..., 0] = 4.0
        mv_fwd[..., 1] = 2.0
        mv_fwd[..., 2] = 1.0
        mv_fwd[14:18, 12:16, 0] = -8.0

        out_rgb, valid_out, occ = warp_step_backward_gather(
            src_rgb,
            src_valid,
            mv_bwd,
            mv_direction="backward",
            step_sign=1,
            obj_id_src=obj_prev,
            obj_id_target=obj_curr,
            mv_pair_src=mv_fwd,
            fb_threshold_px=1.5,
        )
        self.assertTrue(np.all(occ[:, :4] == 255))
        self.assertTrue(np.all(occ[:2, :] == 255))
        self.assertTrue(np.all(occ[10:15, 10:15] == 255))
        self.assertTrue(np.all(occ[16:20, 16:20] == 255))
        self.assertTrue(valid_out[5, 10])
        self.assertEqual(occ[5, 10], 0)
        self.assertTrue(np.array_equal(out_rgb[5, 10], src_rgb[3, 6]))

        # マスク付き双線形補間: 小数座標 sx=3.4 で x=4 が無効(黒)でも x=3 (値 200) へ黒が混入しない
        small_rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        small_rgb[:, :4, :] = 200
        small_val = np.zeros((8, 8), dtype=bool)
        small_val[:, :4] = True
        mv_sub = np.zeros((8, 8, 3), dtype=np.float32)
        mv_sub[..., 0] = 0.6  # x=4 -> sx = 3.4 (x0=3 valid=200, x1=4 invalid=0)
        mv_sub[..., 2] = 1.0
        warped_sub, val_sub, _ = warp_step_backward_gather(
            small_rgb, small_val, mv_sub, mv_direction="backward", step_sign=1
        )
        self.assertTrue(val_sub[4, 4])
        self.assertEqual(int(warped_sub[4, 4, 0]), 200)

        # forward 方向 (step_sign=-1): sx = x + dx で t+1 から t へ正確に逆引き
        mv_rev = np.zeros((h, w, 3), dtype=np.float32)
        mv_rev[..., 0] = 3.0
        mv_rev[..., 1] = 1.0
        mv_rev[..., 2] = 1.0
        out_rev, val_rev, _ = warp_step_backward_gather(
            src_rgb, src_valid, mv_rev, mv_direction="forward", step_sign=-1
        )
        self.assertTrue(val_rev[5, 6])
        self.assertTrue(np.array_equal(out_rev[5, 6], src_rgb[6, 9]))

        # Fusion .comp 検証器の異常系
        with self.assertRaises(ValueError):
            validate_fusion_comp("Composition { Tools = ordered() { A = Loader { } }")
        with self.assertRaises(ValueError):
            validate_fusion_comp(
                'Composition {\n\tTools = ordered() {\n\t\tA = Saver { Inputs = { Input = Input { SourceOp = "NOPE" } } },\n\t},\n}\n'
            )
        with self.assertRaises(ValueError):
            validate_fusion_comp(
                'Composition {\n\tTools = ordered() {\n\t\tA = Loader { Clips = { Clip { Filename = "/abs/path.png" } } },\n\t},\n}\n'
            )
        # DecodeMotion16 が存在しても VectorMotionBlur1.Vectors が Loader_Motion に直結なら拒否
        with self.assertRaisesRegex(ValueError, "DecodeMotion16"):
            validate_fusion_comp(
                'Composition {\n'
                '\tTools = ordered() {\n'
                '\t\tLoader_Motion = Loader {},\n'
                '\t\tDecodeMotion16 = Custom { Inputs = { Image1 = Input { SourceOp = "Loader_Motion", Source = "Output", }, }, },\n'
                '\t\tVectorMotionBlur1 = VectorMotionBlur { Inputs = { Vectors = Input { SourceOp = "Loader_Motion", Source = "Output", }, }, },\n'
                '\t},\n'
                '}\n'
            )

    def test_cli_warp_and_bridge_e2e_with_plan_e_aov(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scene_path = root / "anim.json"
            scene_doc = {
                "version": 1,
                "frames": 5,
                "fps": 24,
                "samples": 1,
                "resolution": [64, 48],
                "background": [0.05, 0.08, 0.15],
                "light": {
                    "direction": [-0.4, 0.8, 0.5],
                    "ambient": 0.4,
                    "diffuse": 0.6,
                },
                "nodes": {
                    "ball": {
                        "shape": "sphere",
                        "translation": [-0.3, 0.5, 0.0],
                        "scale": [0.45, 0.45, 0.45],
                        "color": [0.9, 0.3, 0.4],
                    }
                },
                "timeline": {
                    "tracks": [
                        {
                            "target": "/nodes/ball/translation",
                            "keys": [
                                {"t": 0, "v": [-0.3, 0.5, 0.0]},
                                {"t": 4, "v": [0.3, 0.5, 0.0]},
                            ],
                        }
                    ]
                },
                "cameras": {
                    "camA": {"eye": [0.0, 0.6, 2.8], "target": [0.0, 0.5, 0.0], "fov": 42},
                    "camB": {"eye": [1.8, 1.0, 2.2], "target": [0.0, 0.5, 0.0], "fov": 42},
                },
                "shots": [
                    {"start": 0, "camera": "camA", "subjects": ["ball"]},
                    {"start": 3, "camera": "camB", "subjects": ["ball"]},
                ],
            }
            scene_path.write_text(json.dumps(scene_doc), encoding="utf-8")

            aov_bwd = root / "aov_bwd"
            aov_fwd = root / "aov_fwd"
            for direction, out_d in (("backward", aov_bwd), ("forward", aov_fwd)):
                p = subprocess.run(
                    [
                        sys.executable, str(REPO / "cli.py"), "aov", "export",
                        str(scene_path), "--direction", direction,
                        "--format", "both", "--out-dir", str(out_d), "--no-build",
                    ],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(p.returncode, 0, p.stderr or p.stdout)

            bwd_manifest = json.loads((aov_bwd / "aov_manifest.json").read_bytes())
            kf0_path = root / "stylized_0000.png"
            kf2_path = root / "stylized_0002.png"
            for idx, dst in ((0, kf0_path), (2, kf2_path)):
                rel = bwd_manifest["frames"][idx]["files"]["rgb"]["png"]["file"]
                with Image.open(aov_bwd / rel) as im:
                    arr = np.asarray(im, dtype=np.uint8)
                stylized = np.clip(arr.astype(np.int32) + 30, 0, 255).astype(np.uint8)
                Image.fromarray(stylized, mode="RGB").save(dst, format="PNG")

            # 1) cpu-render aov warp (2キーフレーム双方向ブレンド + 双方向フロー整合 + ショット切替遮蔽)
            warp_out = root / "warped"
            p_warp = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "aov", "warp",
                    str(aov_bwd / "aov_manifest.json"),
                    "--keyframe", f"0:{kf0_path}",
                    "--keyframe", f"2:{kf2_path}",
                    "--pair-manifest", str(aov_fwd / "aov_manifest.json"),
                    "--fallback-rgb",
                    "--out-dir", str(warp_out),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_warp.returncode, 0, p_warp.stderr or p_warp.stdout)
            warp_doc = json.loads((warp_out / "warp_manifest.json").read_bytes())
            validate_bridge_manifest(warp_doc)
            self.assertEqual(len(warp_doc["frames"]), 5)
            self.assertTrue(warp_doc["fbCheckEnabled"])
            self.assertTrue(warp_doc["objectIdCheckEnabled"])
            self.assertEqual(warp_doc["frames"][0]["validFraction"], 1.0)
            self.assertEqual(warp_doc["frames"][2]["validFraction"], 1.0)
            mv_valid_f1 = bwd_manifest["frames"][1]["stats"]["motionValidFraction"]
            self.assertGreater(mv_valid_f1, 0.01)
            self.assertGreaterEqual(warp_doc["frames"][1]["validFraction"], 0.7 * mv_valid_f1)
            # フレーム 3 はショット切替 (cut) -> motionValid=False なので全画素遮蔽
            self.assertEqual(warp_doc["frames"][3]["occludedFraction"], 1.0)

            # 既存ディレクトリ保護（終了コード 2 かつ既存マニフェスト・画像が完全不変）
            before_manifest = (warp_out / "warp_manifest.json").read_bytes()
            before_img = (warp_out / warp_doc["frames"][1]["warpedRgb"]).read_bytes()
            p_warp_dup = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "aov", "warp",
                    str(aov_bwd / "aov_manifest.json"),
                    "--keyframe", f"0:{kf0_path}",
                    "--out-dir", str(warp_out),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_warp_dup.returncode, 2)
            self.assertEqual((warp_out / "warp_manifest.json").read_bytes(), before_manifest)
            self.assertEqual((warp_out / warp_doc["frames"][1]["warpedRgb"]).read_bytes(), before_img)

            # 2) cpu-render aov bridge (16-bit PNG + sidecar + DecodeMotion16 付き DaVinci Fusion .comp)
            bridge_out = root / "fusion_bridge"
            p_br = subprocess.run(
                [
                    sys.executable, str(REPO / "cli.py"), "aov", "bridge",
                    str(aov_bwd / "aov_manifest.json"),
                    "--out-dir", str(bridge_out),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_br.returncode, 0, p_br.stderr or p_br.stdout)
            br_doc = json.loads((bridge_out / "bridge_manifest.json").read_bytes())
            validate_bridge_manifest(br_doc)
            self.assertTrue((bridge_out / "render").is_dir())
            self.assertIn("depth16", br_doc["passes"])
            self.assertIn("motion16", br_doc["passes"])
            self.assertIn("beauty", br_doc["passes"])

            comp_text = (bridge_out / "comp.comp").read_text(encoding="utf-8")
            self.assertTrue(validate_fusion_comp(comp_text))
            for expected_node in (
                "Loader_Beauty",
                "Loader_Motion",
                "DecodeMotion16",
                "Loader_Depth",
                "Loader_ObjectID",
                "VectorMotionBlur1",
                "DepthBlur1",
                "MatteControl1",
                "Saver1",
                "StartFrame = 0",
            ):
                self.assertIn(expected_node, comp_text)

            # 16-bit Depth PNG & Motion16 PNG の実ファイル復号精度を検証
            d1_rel = bwd_manifest["frames"][1]["files"]["depth"]["npy"]["file"]
            d_orig = np.load(aov_bwd / d1_rel)
            d_u16 = read_png_16(bridge_out / "depth16" / "depth16_0001.png")
            enc_d = br_doc["sidecarEncoding"]["depth16"]
            d_rec = decode_depth_u16(d_u16, enc_d["scale"], enc_d["offset"])
            hit = d_orig > 0.0
            self.assertTrue(np.all(d_u16[~hit] == DEPTH_BG_CODE))
            self.assertLessEqual(
                float(np.max(np.abs(d_rec[hit] - np.clip(d_orig[hit], 0.0, enc_d["scale"])))),
                enc_d["scale"] / 65534.0 + 1e-5,
            )

            m1_rel = bwd_manifest["frames"][1]["files"]["motionVector"]["npy"]["file"]
            m_orig = np.load(aov_bwd / m1_rel)
            m_u16 = read_png_16(bridge_out / "motion16" / "motion16_0001.png")
            enc_m = br_doc["sidecarEncoding"]["motion16"]
            m_rec = decode_motion_u16(m_u16, enc_m["flowRangePx"])
            mv_hit = m_orig[..., 2] >= 0.5
            self.assertLessEqual(
                float(np.max(np.abs(m_rec[mv_hit, :2] - m_orig[mv_hit, :2]))),
                enc_m["flowRangePx"] / 32767.0 + 1e-5,
            )
            self.assertTrue(np.all(m_rec[~mv_hit] == 0.0))


if __name__ == "__main__":
    unittest.main()
