"""アニメ MV ルック（リニア HDR ソフトニー・アナモルフィックフレア＆4点クロスフィルタ + カメラ相対オートリムライト）の単体・E2E テスト。"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import cli  # noqa: E402
from frame_cache import FrameKeys  # noqa: E402
from lighting import AUTO_RIM_ID, build_auto_rim_light  # noqa: E402
from render import get_lib  # noqa: E402
from scene import Scene, open_project  # noqa: E402


def _base_mv_scene():
    return {
        "version": 1,
        "frames": 6,
        "fps": 24,
        "samples": 1,
        "resolution": [96, 64],
        "background": [0.01, 0.01, 0.02],
        "light": {"direction": [0.0, 0.4, 1.0], "color": [1.0, 1.0, 1.0], "ambient": 0.15, "diffuse": 0.4},
        "nodes": {
            "performer": {
                "shape": "sphere",
                "translation": [0.0, 0.8, 0.0],
                "scale": [0.45, 0.45, 0.45],
                "color": [0.7, 0.72, 0.80],
            },
            "lamp": {
                "shape": "sphere",
                "translation": [0.0, 1.05, -0.6],
                "scale": [0.09, 0.09, 0.09],
                "color": [0.0, 0.0, 0.0],
                "emission": [10.0, 9.0, 10.0],
            },
        },
        "cameras": {
            "front": {"eye": [0.0, 0.9, 2.6], "target": [0.0, 0.85, 0.0], "fov": 42},
            "side": {"eye": [2.6, 0.9, 0.0], "target": [0.0, 0.85, 0.0], "fov": 42},
        },
        "shots": [{"start": 0, "camera": "front"}, {"start": 3, "camera": "side"}],
    }


class TestAnimeMvPostLook(unittest.TestCase):
    def test_supported_features_and_post_flare_soft_knee_anamorphic_cross_isolate(self):
        self.assertIn("hdr_flare", cli.SUPPORTED_FEATURES)
        self.assertIn("auto_rim", cli.SUPPORTED_FEATURES)
        lib = get_lib()

        # 1) 閾値未満 (peak=0.3, threshold=1.0, knee=0.5 -> peak <= 0.5) は完全ゼロ加算
        dark = np.full((32, 48, 3), 0.3, dtype=np.float32)
        dark_out = dark.copy()
        self.assertEqual(
            lib.post_flare(dark_out.ctypes.data, 48, 32, 1.0, 0.5, 1.0, 1.0, 1.0, 0.4, 45.0, 1.0, 1.0, 1.0, 0),
            0,
        )
        np.testing.assert_array_equal(dark_out, dark)

        # 2) ソフトニー連続性: threshold ± eps で急激なポップがなく単調増加
        vals = []
        for peak in (0.49, 0.75, 1.0, 1.25, 1.6):
            buf = np.zeros((32, 48, 3), dtype=np.float32)
            buf[14:18, 22:26, :] = peak
            self.assertEqual(
                lib.post_flare(buf.ctypes.data, 48, 32, 1.0, 0.5, 1.0, 1.0, 0.0, 0.4, 45.0, 1.0, 1.0, 1.0, 1),
                0,
            )
            vals.append(float(buf.sum()))
        self.assertEqual(vals[0], 0.0)
        self.assertTrue(all(vals[i] < vals[i + 1] for i in range(len(vals) - 1)), vals)

        # 2b) knee > threshold (例: threshold=0, knee=0.5) でも近黒画素が過剰増幅されない
        near_black = np.full((16, 16, 3), 0.001, dtype=np.float32)
        self.assertEqual(
            lib.post_flare(near_black.ctypes.data, 16, 16, 0.0, 0.5, 1.0, 1.0, 0.0, 0.25, 45.0, 1.0, 1.0, 1.0, 1),
            0,
        )
        self.assertLessEqual(float(near_black.max()), 0.002)

        # 3) アナモルフィック水平ストリークは横方向へ広がり、上下遠方には広がらない
        spot = np.zeros((64, 96, 3), dtype=np.float32)
        spot[30:34, 46:50, :] = 12.0
        ana = spot.copy()
        self.assertEqual(
            lib.post_flare(ana.ctypes.data, 96, 64, 1.0, 0.5, 1.2, 1.0, 0.0, 0.6, 45.0, 0.4, 0.8, 1.0, 1),
            0,
        )
        # 水平ライン (y=32, x=24) は十分明るく、垂直方向 (y=8, x=48) は 0 付近、かつ青 > 赤のティント維持
        self.assertGreater(float(ana[32, 24, 2]), 0.02)
        self.assertGreater(float(ana[32, 24, 2]), float(ana[32, 24, 0]))
        self.assertLess(float(ana[8, 48].max()), 1e-4)

        # 4) 4点クロスフィルタ (angle=45°) は対角線 (y=20, x=36) へ光条を伸ばす
        cross = spot.copy()
        self.assertEqual(
            lib.post_flare(cross.ctypes.data, 96, 64, 1.0, 0.5, 1.5, 0.0, 1.0, 0.6, 45.0, 1.0, 1.0, 1.0, 1),
            0,
        )
        self.assertGreater(float(cross[20, 36].mean()), 0.005)
        self.assertGreater(float(cross[20, 60].mean()), 0.005)

        # 5) 高解像度幅 (640px) の単一輝点でもビーディング(点列化)せず滑らかに単調減衰する
        hi_spot = np.zeros((32, 640, 3), dtype=np.float32)
        hi_spot[16, 320, :] = 30.0
        self.assertEqual(
            lib.post_flare(hi_spot.ctypes.data, 640, 32, 1.0, 0.5, 1.0, 1.0, 0.0, 0.35, 45.0, 1.0, 1.0, 1.0, 1),
            0,
        )
        profile = hi_spot[16, 322:380, 0]
        self.assertGreater(float(profile.min()), 1e-4)
        # 隣接ピクセルで激しい谷（点列ギャップ）がないことを確認
        self.assertTrue(bool(np.all(np.diff(profile) <= 1e-3)), f"beading detected: {profile[:20]}")

    def test_flare_is_beauty_only_aov_clean_and_serial_gcd_bit_identical(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            doc_no = _base_mv_scene()
            doc_no["post"] = [{"op": "tone", "curve": "neutral"}]
            doc_fl = _base_mv_scene()
            doc_fl["post"] = [
                {
                    "op": "flare",
                    "threshold": 1.0,
                    "knee": 0.5,
                    "strength": 0.9,
                    "anamorphic": 1.0,
                    "cross": 0.5,
                    "length": 0.5,
                    "angle": 45.0,
                    "tint": [0.5, 0.85, 1.0],
                },
                {"op": "tone", "curve": "neutral"},
            ]
            p_no = root / "no_flare.json"
            p_fl = root / "with_flare.json"
            p_no.write_text(json.dumps(doc_no), encoding="utf-8")
            p_fl.write_text(json.dumps(doc_fl), encoding="utf-8")

            sc_no = open_project(p_no)
            sc_fl = open_project(p_fl)
            rgb_no = sc_no.frame(0)
            rgb_fl = sc_fl.frame(0)
            # ビューティ画は確実に明るくフレアが乗る
            self.assertGreater(float(rgb_fl.astype(float).sum()), float(rgb_no.astype(float).sum()) + 500.0)

            # AOV (depth / normal / id / motion) は flare の有無で 1 ビットも変わらない（AOV 汚染ゼロ）
            from aov_export import export_aov_sequence

            aov_dir_no = root / "aov_no"
            aov_dir_fl = root / "aov_fl"
            r_no = export_aov_sequence(p_no, out_dir=aov_dir_no, fmt="npy")
            r_fl = export_aov_sequence(p_fl, out_dir=aov_dir_fl, fmt="npy")
            m_no = json.loads(Path(r_no["manifest"]).read_text(encoding="utf-8"))
            m_fl = json.loads(Path(r_fl["manifest"]).read_text(encoding="utf-8"))
            for rec_no, rec_fl in zip(m_no["frames"], m_fl["frames"], strict=True):
                self.assertNotEqual(rec_no["files"]["rgb"]["npy"]["sha256"], rec_fl["files"]["rgb"]["npy"]["sha256"])
                non_beauty = [ch for ch in rec_no["files"] if ch != "rgb"]
                self.assertEqual(set(non_beauty), {"depth", "normal", "albedo", "objectId", "materialId", "motionVector"})
                for ch in non_beauty:
                    self.assertEqual(rec_no["files"][ch]["npy"]["sha256"], rec_fl["files"][ch]["npy"]["sha256"])

            # CPU_RENDER_SERIAL=1 と GCD 並列 (0) でフレア出力がビット完全一致
            hashes = []
            for serial in ("1", "0"):
                out_png = root / f"fl_{serial}.png"
                subprocess.run(
                    [sys.executable, str(REPO / "scene.py"), "frame", str(p_fl), "--frame", "0", "--out", str(out_png)],
                    env=dict(os.environ, CPU_RENDER_SERIAL=serial),
                    check=True,
                    capture_output=True,
                )
                hashes.append(hashlib.sha256(out_png.read_bytes()).hexdigest())
            self.assertEqual(hashes[0], hashes[1])

    def test_auto_rim_pure_function_camera_tracking_cache_key_and_timeline(self):
        # 1) カメラが正面 (+Z) ならリムライトは被写体背後 (-Z) 側、横 (+X) なら (-X) 側へ自動追従
        spec = {"enabled": True, "intensity": 4.0, "azimuth": 25.0, "elevation": 25.0, "distance": 3.0, "color": [0.6, 0.9, 1.0]}
        rim_front = build_auto_rim_light(spec, eye=[0, 1, 3], target=[0, 1, 0])
        rim_side = build_auto_rim_light(spec, eye=[3, 1, 0], target=[0, 1, 0])
        self.assertEqual(rim_front["id"], AUTO_RIM_ID)
        self.assertLess(rim_front["position"][2], 0.0)  # カメラが +Z なので -Z 側（背後）
        self.assertLess(rim_side["position"][0], 0.0)   # カメラが +X なので -X 側（背後）
        self.assertGreater(rim_front["position"][1], 1.0)  # elevation > 0 なので上方

        # 1b) targetNode がカメラ注視点から横に外れていても「カメラ -> 対象ノード」の真後ろへ配置される
        rim_off = build_auto_rim_light(
            {"enabled": True, "intensity": 3.0, "azimuth": 0.0, "elevation": 0.0, "distance": 2.0, "targetOffset": [0.0, 0.5, 0.0]},
            eye=[0, 1, 4],
            target=[0, 1, 0],
            focus_pos=[4.0, 0.5, 4.0],  # カメラから真横 (+X) にあるノード
        )
        self.assertAlmostEqual(rim_off["target"][1], 1.0, places=5)
        self.assertGreater(rim_off["position"][0], 5.5)  # +X 方向（カメラの反対側）へ配置される

        # 2) シーン実描画・FrameKeys キャッシュキー無効化・timeline アニメーションを検証
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            doc_base = _base_mv_scene()
            del doc_base["nodes"]["lamp"]
            p_base = root / "base.json"
            p_base.write_text(json.dumps(doc_base), encoding="utf-8")

            doc_rim = json.loads(json.dumps(doc_base))
            doc_rim["autoRim"] = {
                "enabled": True,
                "color": [0.4, 0.85, 1.0],
                "intensity": 6.0,
                "elevation": 20.0,
                "azimuth": 55.0,
                "distance": 2.0,
                "targetNode": "performer",
            }
            doc_rim["timeline"] = {
                "tracks": [
                    {"target": "/autoRim/intensity", "keys": [{"t": 0, "v": 6.0}, {"t": 5, "v": 12.0}]}
                ]
            }
            p_rim = root / "rim.json"
            p_rim.write_text(json.dumps(doc_rim), encoding="utf-8")

            sc_base = Scene(p_base)
            sc_rim = Scene(p_rim)
            # キャッシュキーが autoRim 有無・フレームごとの intensity 変化を正確に区別する
            k_base = FrameKeys(sc_base, "v1").key(0)
            k_rim0 = FrameKeys(sc_rim, "v1").key(0)
            k_rim5 = FrameKeys(sc_rim, "v1").key(5)
            self.assertNotEqual(k_base, k_rim0)
            self.assertNotEqual(k_rim0, k_rim5)

            # 正面ショット (f0) でも横ショット (f3) でも、オートリムライトにより被写体が確実に明るくなる
            for f in (0, 3):
                img_b = sc_base.frame(f).astype(float)
                img_r = sc_rim.frame(f).astype(float)
                self.assertGreater(float(img_r.sum()), float(img_b.sum()) + 100.0)

            # timeline アニメーション (/autoRim/intensity: f0=6.0 -> f5=12.0) が実ライトと描画輝度に反映される
            _, _, light_f5, _, _, _, _ = sc_rim.frame_geometry(5)
            rim_f5 = next(lt for lt in light_f5["lights"] if lt["id"] == AUTO_RIM_ID)
            self.assertAlmostEqual(rim_f5["intensity"], 12.0, places=4)
            # 同一 side カメラの f3 (intensity=9.6) より f5 (intensity=12.0) の方が確実に明るい
            self.assertGreater(
                float(sc_rim.frame(5).astype(float).sum()),
                float(sc_rim.frame(3).astype(float).sum()) + 50.0,
            )

            # 予約 ID 衝突と存在しない targetNode は拒否
            bad_doc = json.loads(json.dumps(doc_rim))
            bad_doc["autoRim"]["targetNode"] = "missing_node"
            p_bad = root / "bad.json"
            p_bad.write_text(json.dumps(bad_doc), encoding="utf-8")
            with self.assertRaises(ValueError):
                Scene(p_bad)


if __name__ == "__main__":
    unittest.main()
