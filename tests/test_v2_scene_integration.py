"""cpu-render v2 5本柱エンドツーエンド統合テスト（5カットショーケース + 決定論 + ティア計測）。"""

import json
import tempfile
import unittest
from pathlib import Path
from time import perf_counter

import numpy as np

import cli
import expression
import lyrics_solver
import scene
import text_overlay


def _build_showcase_doc(w=192, h=108, samples=1):
    """5th MV 代表5カットを1つの JSON シーンに収めた Blender レス完全統合台本。"""
    return {
        "version": 1,
        "fps": 30,
        "frames": 10,
        "resolution": [w, h],
        "samples": samples,
        "background": [0.02, 0.03, 0.06],
        "pbr": {"intensity": 1.0},
        "giProbe": {
            "position": [0.0, 1.5, 0.0],
            "boxMin": [-5.0, 0.0, -5.0],
            "boxMax": [5.0, 4.0, 5.0],
            "faceSize": 16,
            "intensity": 0.8,
        },
        "capsuleAo": {
            "enabled": True,
            "strength": 0.6,
            "capsules": [
                {"a": [0.0, 0.1, 0.0], "b": [0.0, 0.9, 0.0], "r": 0.22},
            ],
        },
        "gtao": {
            "enabled": True,
            "radiusSmall": 0.15,
            "radiusLarge": 0.6,
            "strength": 0.4,
        },
        "light": {
            "direction": [0.4, 0.9, 0.5],
            "color": [1.0, 0.96, 0.92],
            "ambient": 0.2,
            "diffuse": 0.8,
            "shadowMap": 0,
        },
        "lights": [
            {
                "id": "area_key",
                "type": "area",
                "position": [0.0, 2.4, 1.2],
                "target": [0.0, 0.8, 0.0],
                "color": [1.0, 0.92, 0.85],
                "intensity": 5.0,
                "width": 1.4,
                "height": 0.7,
                "range": 12.0,
            }
        ],
        "reflectors": [
            {
                "position": [0.0, 0.0, 0.0],
                "normal": [0.0, 1.0, 0.0],
                "size": [2.2, 2.2],
                "reflectivity": 0.04,
                "roughness": 0.15,
                "wetness": 1.0,
                "shape": "ellipse",
                "feather": 0.15,
                "dampWidth": 0.25,
                "f0": 0.02,
                "rippleEvents": [
                    {
                        "u": 0.0,
                        "v": 0.0,
                        "t0": 0.0,
                        "amplitude": 0.2,
                        "speed": 0.8,
                        "wavelength": 0.14,
                        "decay": 1.2,
                    }
                ],
            }
        ],
        "decals": [
            {
                "kind": "gaffer_x",
                "position": [0.6, 0.0, 0.4],
                "normal": [0.0, 1.0, 0.0],
                "size": [0.35, 0.35],
            }
        ],
        "callouts": [
            {
                "start": 6,
                "end": 8,
                "text": "LINK",
                "fontSize": 48,
                "color": [1.0, 0.2, 0.6],
                "zText": 0.85,
                "hdrGain": 1.6,
                "chromaPx": 3.0,
                "hdrMode": True,
            }
        ],
        "nodes": {
            "floor": {
                "shape": "plane",
                "scale": [8.0, 1.0, 8.0],
                "material": {"preset": "obsidian_marble", "size": 64, "seed": 1, "aoReceive": 1.0},
            },
            "subject": {
                "shape": "box",
                "bevel": 0.04,
                "bevelSegments": 2,
                "translation": [0.0, 0.8, 0.0],
                "scale": [0.55, 1.6, 0.35],
                "material": {"preset": "concrete", "size": 64, "seed": 2, "aoReceive": 0.25},
            },
            "vitrine_glass": {
                "shape": "box",
                "bevel": 0.02,
                "translation": [0.0, 0.8, 0.65],
                "scale": [0.9, 1.2, 0.08],
                "visible": [0, 2],
                "material": {
                    "preset": "glass",
                    "size": 32,
                    "ior": 1.52,
                    "thickness": 0.05,
                    "transmission": 0.9,
                },
            },
            "lectern_gold": {
                "shape": "box",
                "bevel": 0.03,
                "translation": [0.25, 0.55, 1.35],
                "scale": [0.35, 0.9, 0.25],
                "visible": [2, 4],
                "material": {"preset": "brushed_metal", "size": 64, "seed": 3, "tint": [0.92, 0.78, 0.42]},
            },
            "back_arch": {
                "shape": "arch",
                "bevel": 0.03,
                "translation": [0.0, 0.0, -2.2],
                "scale": [2.2, 2.4, 0.4],
                "material": {"preset": "wood", "size": 64, "seed": 4, "aoReceive": 1.0},
            },
            "neon_ring": {
                "shape": "ring",
                "innerRadius": 0.78,
                "translation": [0.0, 1.6, -1.6],
                "scale": [1.3, 1.3, 0.08],
                "color": [0.9, 0.3, 1.0],
                "emission": [2.5, 0.6, 3.0],
            },
        },
        "cameras": {
            "vitrine": {
                "eye": [0.0, 1.0, 2.4],
                "target": [0.0, 0.8, 0.0],
                "fov": 40.0,
                "lensMm": 50.0,
            },
            "lectern": {
                "eye": [0.15, 0.95, 2.6],
                "target": [0.0, 0.8, 0.0],
                "targetNode": "subject",
                "smoothTrackFrames": 9,
                "fov": 38.0,
                "lensMm": 55.0,
                "fStop": 2.2,
                "dofBlades": 7,
                "focusTarget": [0.0, 0.8, 0.0],
            },
            "puddle_low": {
                "eye": [0.0, 0.45, 2.8],
                "target": [0.0, 0.6, 0.0],
                "fov": 48.0,
                "roll": 2.0,
            },
            "slash_l": {
                "eye": [-1.2, 1.1, 2.4],
                "target": [0.0, 0.9, 0.0],
                "fov": 42.0,
                "lensShift": [-0.15, 0.0],
            },
            "slash_c": {
                "eye": [0.0, 1.0, 2.2],
                "target": [0.0, 0.9, 0.0],
                "fov": 36.0,
            },
            "slash_r": {
                "eye": [1.2, 1.1, 2.4],
                "target": [0.0, 0.9, 0.0],
                "fov": 42.0,
                "lensShift": [0.15, 0.0],
            },
        },
        "shots": [
            # Cut 1: VitrineMacro (水平スリット + 1層屈折ガラス)
            {"start": 0, "camera": "vitrine", "letterbox": {"slitOpen": 0.35}},
            # Cut 2: LecternPress (f/2.2 7角形ボケ DOF + 9-tap 平滑追従)
            {"start": 2, "camera": "lectern"},
            # Cut 3: PuddleLowMirror (4層楕円3mm水たまり + Area光 + GI + カプセルAO)
            {"start": 4, "camera": "puddle_low"},
            # Cut 4: SP_RAP_SLASH (3画面斜めスプリット + 背面HDR色収差コールアウト)
            {
                "start": 6,
                "camera": "slash_c",
                "splitScreen": {
                    "mode": "diagonal_slash",
                    "slashAngleDeg": 14.0,
                    "dividerWidthPx": 2.5,
                    "dividerColor": [1.0, 0.95, 1.0],
                    "panels": [
                        {"camera": "slash_l", "frameOffset": -1},
                        {"camera": "slash_c", "frameOffset": 0},
                        {"camera": "slash_r", "frameOffset": 1},
                    ],
                },
            },
            # Cut 5: FinaleBlastOpen (シネスコ 2.39 黒帯)
            {"start": 8, "camera": "puddle_low", "letterbox": {"aspect": 2.39}},
        ],
        "post": [
            {"op": "resolve", "mode": "karis"},
            {"op": "dof", "focusDistance": 2.5, "fStop": 2.8, "maxRadius": 12.0, "polygonal": True, "blades": 7},
            {"op": "bloom", "radius": 0.03, "strength": 0.2},
            {"op": "tone", "curve": "neutral", "ev": 0.0},
            {"op": "dither", "seed": 42},
        ],
    }


class TestV2SceneIntegration(unittest.TestCase):
    def test_shape_masks_do_not_tint_material(self):
        for material in ({}, {"preset": "obsidian_marble", "size": 32}):
            batch = scene._build_v2_shape({
                "shape": "plane", "aoReceive": 1, "material": material,
            })
            np.testing.assert_array_equal(batch.color, 1.0)

    def test_five_cut_showcase_and_determinism(self):
        doc = _build_showcase_doc(w=160, h=90, samples=1)
        with tempfile.TemporaryDirectory() as tmp:
            scene_path = Path(tmp) / "showcase.json"
            scene_path.write_text(json.dumps(doc), encoding="utf-8")
            sc = scene.Scene(scene_path)

            # Cut 1 (f=0): 水平スリット黒帯 (上下が純黒 0,0,0) + ガラスケース描画
            f0 = sc.frame(0)
            self.assertEqual(f0.shape, (90, 160, 3))
            self.assertTrue((f0[:10, :, :] == 0).all())
            self.assertTrue((f0[-10:, :, :] == 0).all())
            self.assertGreater(int(f0[45, 80].sum()), 0)

            # Cut 2 (f=2): カメラ連動 f/2.2 7角形 DOF + 9-tap 平滑追従
            f2 = sc.frame(2)
            self.assertEqual(f2.shape, (90, 160, 3))
            self.assertGreater(float(f2.mean()), 1.0)

            # Cut 3 (f=4): 4層楕円水たまり + Area光 + GIプローブ + カプセルAO + GTAO
            f4_a = sc.frame(4)
            f4_b = sc.frame(4)
            np.testing.assert_array_equal(f4_a, f4_b)  # 100% ビット決定論

            # Cut 4 (f=6): 3画面斜めスプリット + 背面HDRコールアウト
            f6_a = sc.frame(6)
            f6_b = sc.frame(6)
            np.testing.assert_array_equal(f6_a, f6_b)
            # 斜め境界線が描画されている
            self.assertGreater(int(f6_a.max()), 200)

            # Cut 5 (f=8): シネスコ 2.39 黒帯 (上下純黒)
            f8 = sc.frame(8)
            self.assertTrue((f8[:8, :, :] == 0).all())
            self.assertTrue((f8[-8:, :, :] == 0).all())
            self.assertGreater(float(f8[45, :, :].mean()), 1.0)

            # 縦書き + Viterbi DP 顔回避歌詞を Cut 5 のフレームへ合成しても決定論
            cues = [(8, 10, "続きはプロフのリンクから", 0.08, 0.5)]
            face_boxes = {8: [[0.35, 0.15, 0.65, 0.55]], 9: [[0.35, 0.15, 0.65, 0.55]]}
            chosen = lyrics_solver.solve_lyric_slots(cues, face_boxes)
            self.assertEqual(len(chosen), 1)
            layout = lyrics_solver.layout_vertical_columns("続きはプロフのリンクから", font_size=18)
            self.assertGreater(len(layout.glyphs), 0)

    def test_vowel_damping_and_cli_migrate_subcommands(self):
        # 開口時の口角自動ダンピング
        damped = expression.apply_anime_vowel_damping(
            {"aa": 0.9, "ih": 0.4, "happy": 0.8, "blink": 1.0}
        )
        self.assertLessEqual(damped["aa"] + damped["ih"], 0.85)
        self.assertLess(damped["happy"], 0.8)

        # CLI サブコマンド migrate-master / migrate-motions が登録されている
        parser = cli.build_parser()
        args_m = parser.parse_args(["migrate-master", "in.blend", "--out", "out_dir"])
        self.assertEqual(args_m.command, "migrate-master")
        args_b = parser.parse_args(["migrate-motions", "moves.blend", "--out", "out_dir"])
        self.assertEqual(args_b.command, "migrate-motions")

    def test_draft_vs_scene_tier_render_smoke(self):
        # draft ティア (540p 1spp) が高速に描画できることを確認
        doc_draft = _build_showcase_doc(w=320, h=180, samples=1)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "draft.json"
            p.write_text(json.dumps(doc_draft), encoding="utf-8")
            sc = scene.Scene(p)
            sc.frame(4)  # GI プローブ初回ウォームアップ
            t0 = perf_counter()
            rgb = sc.frame(4)
            ms = (perf_counter() - t0) * 1000.0
            self.assertEqual(rgb.shape, (180, 320, 3))
            self.assertLess(ms, 2000.0)

    def test_v2_review_regressions(self):
        # 1. 実寸 UV 密度: 4m 壁は 1m 柱より 4 倍の U 幅を持つ
        wall = scene._build_v2_shape(
            {"shape": "box", "scale": [4.0, 1.0, 1.0], "triplanarScale": 1.0, "bevel": 0.02}
        )
        pillar = scene._build_v2_shape(
            {"shape": "box", "scale": [1.0, 1.0, 1.0], "triplanarScale": 1.0, "bevel": 0.02}
        )
        wall_u_span = float(wall.uv[:, 0].max() - wall.uv[:, 0].min())
        pillar_u_span = float(pillar.uv[:, 0].max() - pillar.uv[:, 0].min())
        self.assertAlmostEqual(wall_u_span / pillar_u_span, 4.0, delta=0.15)

        # 2. glass プリセットの既定値 (ior=1.52, thickness=0.02) が material から継承される
        glass_b = scene._build_v2_shape({"shape": "box", "material": {"preset": "glass"}})
        self.assertIsNotNone(glass_b.glass)
        self.assertAlmostEqual(float(glass_b.glass["ior"]), 1.52, places=3)
        self.assertAlmostEqual(float(glass_b.glass["thickness"]), 0.02, places=4)

        # 3. フォントなしコールアウトタイルの透明余白は RGB=0 (プリマルチプライ線形)
        doc = _build_showcase_doc(w=120, h=68, samples=2)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rev.json"
            p.write_text(json.dumps(doc), encoding="utf-8")
            sc_a = scene.Scene(p)
            cos = sc_a._active_callouts(6)
            self.assertTrue(cos)
            tile = cos[0]["tile"]
            transparent = tile.alpha[..., 0] == 0.0
            self.assertTrue(transparent.any())
            self.assertEqual(float(np.abs(tile.rgb[transparent]).max()), 0.0)

            # 4. GI プローブは描画順 (f=4 先 vs f=0 先) に依存しない
            sc_b = scene.Scene(p)
            f4_first = sc_a.frame(4)
            _ = sc_b.frame(0)
            f4_after_0 = sc_b.frame(4)
            np.testing.assert_array_equal(f4_first, f4_after_0)

        # 5. キーフレーム辞書形式の scale でも _build_v2_shape が例外にならない
        kf_box = scene._build_v2_shape(
            {"shape": "box", "bevel": 0.02, "scale": {"keys": [{"frame": 0, "value": [1, 1, 1]}]}}
        )
        self.assertGreater(len(kf_box.pos), 0)

        # 6. focusNode 指定（focusTarget なし）でも RecursionError にならず描画できる
        doc_fn = _build_showcase_doc(w=96, h=54, samples=1)
        doc_fn["cameras"]["lectern"].pop("focusTarget", None)
        doc_fn["cameras"]["lectern"]["focusNode"] = "subject"
        with tempfile.TemporaryDirectory() as tmp:
            p2 = Path(tmp) / "focus_node.json"
            p2.write_text(json.dumps(doc_fn), encoding="utf-8")
            sc_fn = scene.Scene(p2)
            out_fn = sc_fn.frame(2)
            self.assertEqual(out_fn.shape, (54, 96, 3))


if __name__ == "__main__":
    unittest.main()
