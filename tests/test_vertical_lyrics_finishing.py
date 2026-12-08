"""Phase D フィニッシング（日本語縦書き・Viterbi顔回避・背面HDRコールアウト・SDFレターボックス）の単体テスト。"""

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lyrics_solver import (
    CANDIDATE_SLOTS,
    GYOMATSU_KINSOKU,
    GYOTO_KINSOKU,
    classify_vertical_char,
    layout_vertical_columns,
    raster_vertical_text,
    solve_lyric_slots,
)
from text_overlay import (
    DEFAULT,
    FontRaster,
    TextLayers,
    Tile,
    apply_letterbox,
    composite_behind_subject_callout,
    linear,
)

ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / "tests/fixtures/text-test.ttf"


class _DummyScene(SimpleNamespace):
    def asset(self, name, path):
        p = self.path.parent / name
        self.hashes[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        return p


class VerticalTypographyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.font_raster = FontRaster(FONT.read_bytes())

    def test_uax50_classification_and_tokenization(self):
        self.assertEqual(classify_vertical_char("光"), "upright")
        self.assertEqual(classify_vertical_char("ー"), "rotated_punct")
        self.assertEqual(classify_vertical_char("「"), "rotated_punct")
        self.assertEqual(classify_vertical_char("…"), "rotated_punct")
        self.assertEqual(classify_vertical_char("、"), "shifted_punct")
        self.assertEqual(classify_vertical_char("。"), "shifted_punct")
        self.assertEqual(classify_vertical_char("っ"), "small_kana")
        self.assertEqual(classify_vertical_char("ァ"), "small_kana")

        text = "「光ーっ、24時間!? Sophia 2026。」"
        layout = layout_vertical_columns(text, font_size=64)
        self.assertEqual(len(layout.columns), 1)
        by_text = {g.text: g for g in layout.glyphs}

        self.assertEqual(by_text["「"].kind, "rotated_punct")
        self.assertEqual(by_text["「"].rotation_deg, 90.0)
        self.assertEqual(by_text["ー"].kind, "rotated_punct")
        self.assertEqual(by_text["ー"].rotation_deg, 90.0)
        self.assertEqual(by_text["っ"].kind, "small_kana")
        self.assertGreater(by_text["っ"].offset_x, 0.0)
        self.assertLess(by_text["っ"].offset_y, 0.0)
        self.assertEqual(by_text["、"].kind, "shifted_punct")
        self.assertGreater(by_text["、"].offset_x, 0.0)
        self.assertLess(by_text["、"].offset_y, 0.0)
        self.assertEqual(by_text["24"].kind, "tatechuyoko")
        self.assertEqual(by_text["24"].rotation_deg, 0.0)
        self.assertEqual(by_text["!?"].kind, "tatechuyoko")
        self.assertEqual(by_text["!?"].rotation_deg, 0.0)
        self.assertEqual(by_text["Sophia 2026"].kind, "latin_run")
        self.assertEqual(by_text["Sophia 2026"].rotation_deg, 90.0)

    def test_right_to_left_columns_and_kinsoku_breaking(self):
        # 2列の明示改行: 列0（右）が列1（左）より大きな X を持つ
        layout_2 = layout_vertical_columns("光の中\n踊る星", font_size=60)
        self.assertEqual(len(layout_2.columns), 2)
        self.assertGreater(layout_2.columns[0][0].x, layout_2.columns[1][0].x)
        # 列内は上から下へ Y が増加する
        ys = [g.y for g in layout_2.columns[0]]
        self.assertEqual(ys, sorted(ys))
        self.assertGreater(ys[-1], ys[0])

        # 行頭禁則（。、ーっ）と行末禁則（「）
        sample = "光の中で。踊る「ソフィア」ーっ、歌う"
        laid = layout_vertical_columns(sample, font_size=60, max_chars_per_col=4)
        self.assertGreaterEqual(len(laid.columns), 4)
        for col_idx, col in enumerate(laid.columns):
            self.assertTrue(col)
            if col_idx > 0:
                first_txt = col[0].text
                self.assertFalse(
                    len(first_txt) == 1 and first_txt in GYOTO_KINSOKU,
                    f"列 {col_idx} が行頭禁則文字 {first_txt!r} で開始しています",
                )
            if col_idx < len(laid.columns) - 1:
                last_txt = col[-1].text
                self.assertFalse(
                    len(last_txt) == 1 and last_txt in GYOMATSU_KINSOKU,
                    f"列 {col_idx} が行末禁則文字 {last_txt!r} で終了しています",
                )

    def test_raster_vertical_tile_rotated_bar_and_determinism(self):
        style = {**DEFAULT, "vertical": True, "size": 0.06}
        tile1 = raster_vertical_text(
            self.font_raster, "光ーの24!?", style, 960, 540, scale=1.0
        )
        tile2 = self.font_raster.raster("光ーの24!?", style, 960, 540, scale=1.0)
        self.assertIsInstance(tile1, Tile)
        self.assertEqual(tile1.rgb.shape, tile2.rgb.shape)
        self.assertTrue(np.array_equal(tile1.rgb, tile2.rgb))
        self.assertTrue(np.array_equal(tile1.alpha, tile2.alpha))
        self.assertTrue(np.array_equal(tile1.mask, tile2.mask))
        # 単一縦列は横幅より高さが大きい
        h, w = tile1.alpha.shape[:2]
        self.assertGreater(h, w)
        self.assertGreater(float(tile1.alpha.max()), 0.5)

        # 回転対象記号「-」（テストフォント収録の水平バー）を縦書きラスタライズすると、
        # 90度時計回り回転により縦長インクになることをピクセル実測で検証する
        bar_tile = raster_vertical_text(
            self.font_raster, "-", {**DEFAULT, "vertical": True, "stroke": 0.0}, 960, 540
        )
        ys, xs = np.nonzero(bar_tile.mask[..., 0] > 0.2)
        self.assertGreater(len(ys), 0)
        ink_h = int(ys.max() - ys.min())
        ink_w = int(xs.max() - xs.min())
        self.assertGreater(ink_h, ink_w)

        # stagger の visible 指定でキャンバスサイズは固定のままインク量が増加する
        t_vis1 = raster_vertical_text(
            self.font_raster, "光の中で", style, 960, 540, visible=1
        )
        t_vis3 = raster_vertical_text(
            self.font_raster, "光の中で", style, 960, 540, visible=3
        )
        self.assertEqual(t_vis1.alpha.shape, t_vis3.alpha.shape)
        self.assertLess(float(t_vis1.mask.sum()), float(t_vis3.mask.sum()))


class ViterbiFaceAvoidanceTests(unittest.TestCase):
    def test_zero_overlap_when_free_slot_exists_including_split_screen(self):
        self.assertEqual(len(CANDIDATE_SLOTS), 10)
        cues = [
            (0, 24, "1行目", 0.30, 0.08),
            (24, 48, "2行目", 0.30, 0.08),
        ]
        # 下中央と上中央に2人の顔（スプリット画面想定）を配置
        face_bboxes = {
            f: [(0.30, 0.78, 0.70, 0.99), (0.30, 0.01, 0.70, 0.22)]
            for f in range(48)
        }
        solved = solve_lyric_slots(cues, face_bboxes=face_bboxes)
        self.assertEqual(len(solved), 2)
        for item in solved:
            self.assertEqual(item["face_overlap"], 0.0)
            self.assertFalse(item["needsBackdrop"])
            self.assertNotIn(item["slot"], ("bottom_center", "top_center"))

    def test_stability_across_cues_no_swimming(self):
        cues = [
            (0, 24, "A", 0.25, 0.08),
            (24, 48, "B", 0.25, 0.08),
            (48, 72, "C", 0.25, 0.08),
        ]
        # 右列に軽い体被覆が一瞬あっても、遷移ペナルティにより同じ空きスロットを維持する
        face_bboxes = {f: [(0.35, 0.35, 0.65, 0.65)] for f in range(72)}
        solved = solve_lyric_slots(cues, face_bboxes=face_bboxes)
        slots = [s["slot"] for s in solved]
        self.assertEqual(len(set(slots)), 1)
        # 2回実行して完全決定論一致
        solved2 = solve_lyric_slots(cues, face_bboxes=face_bboxes)
        self.assertEqual(solved, solved2)

    def test_pinned_slot_override_and_backdrop_fallback(self):
        cues = [
            (0, 24, "固定行", 0.20, 0.08),
            (24, 48, "自動行", 0.20, 0.08),
        ]
        # 全画面を覆う巨大な顔（全スロットで重なり > 閾値）
        full_face = {f: [(0.0, 0.0, 1.0, 1.0)] for f in range(48)}
        solved = solve_lyric_slots(
            cues,
            face_bboxes=full_face,
            pinned_slots={0: "right_col"},
            backdrop_threshold=0.05,
        )
        self.assertEqual(solved[0]["slot"], "right_col")
        self.assertTrue(solved[0]["pinned"])
        self.assertFalse(solved[1]["pinned"])
        self.assertTrue(solved[0]["needsBackdrop"])
        self.assertTrue(solved[1]["needsBackdrop"])

    def test_text_layers_integration_vertical_and_avoid_face(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "font.ttf").write_bytes(FONT.read_bytes())
            doc = {
                "captions": {
                    "font": "font.ttf",
                    "style": {"size": 0.05},
                    "items": [{"text": "光ーの星", "start": 0, "end": 24}],
                }
            }
            sc = _DummyScene(
                path=root / "scene.json",
                doc=doc,
                w=640,
                h=360,
                fps=24,
                frames=24,
                timeline=None,
                hashes={},
            )
            layers = TextLayers(sc)
            # スタイルに vertical / avoidFace を適用して顔回避ソルバを実行
            font, cue, start, end, style = layers.layers[0]
            style = {**style, "vertical": True, "avoidFace": True, "effect": "karaoke_wipe"}
            layers.layers[0] = (font, cue, start, end, style)

            face_bboxes = {f: [(0.25, 0.75, 0.75, 1.0)] for f in range(24)}
            solved = layers.solve_face_avoidance(face_bboxes)
            self.assertEqual(len(solved), 1)
            self.assertEqual(solved[0]["face_overlap"], 0.0)

            hdr = np.zeros((360, 640, 3), dtype=np.float32)
            layers.apply_hdr(hdr, 12)
            self.assertGreater(float(hdr.max()), 0.1)


class BehindSubjectCalloutTests(unittest.TestCase):
    def _make_bar_tile(self, w=20, h=40, color=(1.0, 1.0, 1.0)):
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        alpha = np.zeros((h, w, 1), dtype=np.float32)
        rgb[:, 6:14, :] = linear(color)
        alpha[:, 6:14, 0] = 1.0
        return Tile(rgb, alpha, alpha.copy())

    def test_subject_mask_occlusion_and_virtual_depth(self):
        H, W = 100, 160
        hdr = np.full((H, W, 3), 0.1, dtype=np.float32)
        depth = np.full((H, W), 5.0, dtype=np.float32)
        subject_mask = np.zeros((H, W), dtype=np.float32)
        # 左半分をソフィア前景（depth=0.4, mask=1.0）、境界列を AA 0.5
        subject_mask[:, :80] = 1.0
        subject_mask[:, 80] = 0.5
        depth[:, :80] = 0.4

        tile = self._make_bar_tile(w=40, h=40, color=(1.0, 1.0, 1.0))
        composite_behind_subject_callout(
            hdr,
            depth,
            subject_mask,
            tile,
            x=60,
            y=30,
            z_text=0.85,
            hdr_gain=1.6,
            chroma_px=0.0,
            hdr_mode=True,
        )
        # 被写体領域 (x < 80) は色も深度も一切変化しない
        self.assertTrue(np.allclose(hdr[:, :80], 0.1))
        self.assertTrue(np.allclose(depth[:, :80], 0.4))

        # タイル内の背景領域 (x in [81, 86] はタイル外なので、x=70..73 はタイル内だが被写体)
        # タイルを x=75 に再配置して背景側へ確実に出すテスト
        hdr2 = np.full((H, W, 3), 0.1, dtype=np.float32)
        depth2 = np.full((H, W), 5.0, dtype=np.float32)
        composite_behind_subject_callout(
            hdr2,
            depth2,
            subject_mask,
            tile,
            x=75,
            y=30,
            z_text=0.85,
            hdr_gain=1.6,
            chroma_px=0.0,
            hdr_mode=True,
        )
        # タイルバーは x=81..88 にある（80はAA境界、81..88は背景）
        self.assertTrue(np.allclose(hdr2[:, :80], 0.1))
        self.assertAlmostEqual(float(hdr2[45, 83, 0]), 1.6, places=5)
        self.assertAlmostEqual(float(depth2[45, 83]), 0.85, places=5)
        # AA 境界 (x=80, mask=0.5) は中間値（タイルバーは x=75+6=81 からなので x=74 で境界を跨ぐ）
        hdr3 = np.full((H, W, 3), 0.1, dtype=np.float32)
        composite_behind_subject_callout(
            hdr3,
            None,
            subject_mask,
            tile,
            x=72,
            y=30,
            hdr_gain=1.6,
            chroma_px=0.0,
            hdr_mode=True,
        )
        # x=72+8=80 は AA mask=0.5 → dest = 0.1*(1-0.5) + 1.6*0.5 = 0.85
        self.assertAlmostEqual(float(hdr3[45, 80, 0]), 0.85, places=5)

    def test_rgb_chromatic_aberration_shift_and_srgb_brand_color_mode(self):
        H, W = 80, 120
        hdr = np.zeros((H, W, 3), dtype=np.float32)
        subject_mask = np.zeros((H, W), dtype=np.float32)
        tile = self._make_bar_tile(w=20, h=20, color=(1.0, 1.0, 1.0))

        composite_behind_subject_callout(
            hdr,
            None,
            subject_mask,
            tile,
            x=50,
            y=30,
            hdr_gain=1.5,
            chroma_px=4.0,
            hdr_mode=True,
        )
        xs = np.arange(W, dtype=np.float64)
        row = hdr[40]
        cx_r = float((xs * row[:, 0]).sum() / row[:, 0].sum())
        cx_g = float((xs * row[:, 1]).sum() / row[:, 1].sum())
        cx_b = float((xs * row[:, 2]).sum() / row[:, 2].sum())
        self.assertAlmostEqual(cx_r - cx_g, 4.0, places=4)
        self.assertAlmostEqual(cx_b - cx_g, -4.0, places=4)
        # HDR モードは >1.0 でブルーム発火可能
        self.assertGreater(float(hdr.max()), 1.4)

        # hdr_mode=False はポストトーンマップ sRGB ブランド色厳密一致
        brand = (0.25, 0.65, 0.90)
        srgb_buf = np.zeros((H, W, 3), dtype=np.float32)
        brand_tile = self._make_bar_tile(w=20, h=20, color=brand)
        composite_behind_subject_callout(
            srgb_buf,
            None,
            subject_mask,
            brand_tile,
            x=50,
            y=30,
            hdr_gain=2.5,
            chroma_px=0.0,
            hdr_mode=False,
        )
        np.testing.assert_allclose(srgb_buf[40, 60], brand, atol=1e-5)


class LetterboxTests(unittest.TestCase):
    def test_cinemascope_and_blast_open_exact_black_bars(self):
        src = np.full((180, 320, 3), 200, dtype=np.uint8)
        # 2.39:1 シネマスコープ
        scope = apply_letterbox(src, aspect=2.39)
        # 元の配列は変更されない（3Dフレームキャッシュ非破壊）
        self.assertTrue(np.all(src == 200))
        # 上下黒帯は厳密な純黒 (0, 0, 0)
        self.assertTrue(np.all(scope[:20] == 0))
        self.assertTrue(np.all(scope[-20:] == 0))
        # 中央開口部は元のまま
        self.assertTrue(np.all(scope[90] == 200))

        # 16:9 爆開（aspect=1.7778）では黒帯ゼロ
        opened = apply_letterbox(src, aspect=16.0 / 9.0)
        self.assertTrue(np.array_equal(opened, src))

    def test_slit_open_animation_and_feather(self):
        src = np.full((100, 160, 3), 180, dtype=np.uint8)
        closed = apply_letterbox(src, slit_open=0.0)
        self.assertTrue(np.all(closed == 0))

        full = apply_letterbox(src, slit_open=1.0)
        self.assertTrue(np.array_equal(full, src))

        slit = apply_letterbox(src, slit_open=0.2, center_y=0.5)
        # 開口高さ 20px (y=40..59) が維持され、上下は純黒
        self.assertTrue(np.all(slit[:40] == 0))
        self.assertTrue(np.all(slit[60:] == 0))
        self.assertTrue(np.all(slit[45:55] == 180))

        feathered = apply_letterbox(src, slit_open=0.2, center_y=0.5, feather_px=4.0)
        self.assertTrue(np.all(feathered[:35] == 0))
        self.assertTrue(np.all(feathered[65:] == 0))
        self.assertTrue(np.all(feathered[45:55] == 180))
        # フェザー帯に中間値が存在する
        mid_vals = feathered[37:40, 0, 0]
        self.assertTrue(np.any((mid_vals > 0) & (mid_vals < 180)))


if __name__ == "__main__":
    unittest.main()
