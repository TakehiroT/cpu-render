"""並列ワーカー (--workers) と2段階探索 (--two-stage) の決定論・再現性テスト。"""

import json
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import cli  # noqa: E402
from scene_io import SceneError  # noqa: E402
from take_tournament import kendall_tau_b, parse_coarse_resolution  # noqa: E402


class TestParallelTwoStageDirector(unittest.TestCase):
    def test_supported_features_and_helpers(self):
        self.assertIn("parallel_director", cli.SUPPORTED_FEATURES)
        self.assertIn("two_stage_director", cli.SUPPORTED_FEATURES)

        # Kendall tau-b の境界ケース
        self.assertEqual(kendall_tau_b([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertEqual(kendall_tau_b([1, 2, 3, 4], [40, 30, 20, 10]), -1.0)
        self.assertIsNone(kendall_tau_b([1, 1, 1], [1, 2, 3]))
        self.assertIsNone(kendall_tau_b([1], [2]))
        tau_partial = kendall_tau_b([1, 2, 3, 4], [1, 3, 2, 4])
        self.assertIsNotNone(tau_partial)
        self.assertAlmostEqual(tau_partial, 0.666667, places=5)

        # SceneError が並列ワーカー経由で安全に pickle/unpickle できる
        err = SceneError("$.test", "日本語メッセージ")
        restored = pickle.loads(pickle.dumps(err))
        self.assertIsInstance(restored, SceneError)
        self.assertEqual(restored.path, "$.test")
        self.assertEqual(str(restored), "日本語メッセージ")

        # 粗探索解像度パーサ (16:9±2% 厳密整数判定を含む)
        self.assertEqual(parse_coarse_resolution("384x216"), [384, 216])
        self.assertEqual(parse_coarse_resolution("426x240"), [426, 240])
        self.assertEqual(parse_coarse_resolution("320X180"), [320, 180])
        self.assertEqual(parse_coarse_resolution("272x150"), [272, 150])
        for bad in ("425x240", "32x32", "1920x1080", "64x540", "274x150", "abc", "426x"):
            with self.assertRaises(ValueError):
                parse_coarse_resolution(bad)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg が必要です")
    def test_workers_bit_identity_and_two_stage_reproduce(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scene_path = root / "scene.json"
            scene_doc = {
                "version": 1,
                "frames": 4,
                "fps": 24,
                "samples": 1,
                "resolution": [96, 64],
                "background": [0.02, 0.03, 0.08],
                "light": {
                    "direction": [-0.5, 0.8, 0.6],
                    "ambient": 0.45,
                    "diffuse": 0.55,
                },
                "nodes": {
                    "performer": {
                        "shape": "sphere",
                        "translation": [0, 0.6, 0],
                        "scale": [0.6, 1.2, 0.6],
                        "color": [0.3, 0.55, 0.9],
                    }
                },
                "cameras": {
                    "main": {"eye": [0, 0.8, 3], "target": [0, 0.6, 0], "fov": 40}
                },
                "shots": [{"start": 0, "camera": "main", "subjects": ["performer"]}],
            }
            scene_path.write_text(json.dumps(scene_doc), encoding="utf-8")

            def run_direct(*args):
                return subprocess.run(
                    [sys.executable, str(REPO / "cli.py"), "direct", *map(str, args)],
                    capture_output=True,
                    text=True,
                    check=False,
                )

            # 1) 単一ステージ: --workers 1 vs --workers 2 で manifest.json & comparison.html がバイト単位で完全一致
            out_w1 = root / "takes_w1"
            out_w2 = root / "takes_w2"
            p1 = run_direct("propose", scene_path, "--count", 8, "--seed", 42, "--workers", 1, "--out-dir", out_w1)
            p2 = run_direct("propose", scene_path, "--count", 8, "--seed", 42, "--workers", 2, "--out-dir", out_w2)
            self.assertEqual(p1.returncode, 0, p1.stderr or p1.stdout)
            self.assertEqual(p2.returncode, 0, p2.stderr or p2.stdout)
            self.assertEqual(
                (out_w1 / "manifest.json").read_bytes(),
                (out_w2 / "manifest.json").read_bytes(),
            )
            self.assertEqual(
                (out_w1 / "comparison.html").read_bytes(),
                (out_w2 / "comparison.html").read_bytes(),
            )
            r1, r2 = json.loads(p1.stdout), json.loads(p2.stdout)
            self.assertEqual(r1["workers"], 1)
            self.assertEqual(r2["workers"], 2)
            self.assertEqual(r1["topFour"], r2["topFour"])

            # 2) 2段階探索: --workers 1 vs --workers 2 で完全一致 + Kendall tau 記録 + reproduce 通過
            out_2s_1 = root / "takes_2s_w1"
            out_2s_2 = root / "takes_2s_w2"
            p3 = run_direct(
                "propose", scene_path, "--count", 10, "--seed", 7,
                "--two-stage", "--coarse-resolution", "320x180", "--promote-top", 6,
                "--workers", 1, "--out-dir", out_2s_1,
            )
            p4 = run_direct(
                "propose", scene_path, "--count", 10, "--seed", 7,
                "--two-stage", "--coarse-resolution", "320x180", "--promote-top", 6,
                "--workers", 2, "--out-dir", out_2s_2,
            )
            self.assertEqual(p3.returncode, 0, p3.stderr or p3.stdout)
            self.assertEqual(p4.returncode, 0, p4.stderr or p4.stdout)
            self.assertEqual(
                (out_2s_1 / "manifest.json").read_bytes(),
                (out_2s_2 / "manifest.json").read_bytes(),
            )
            m_2s = json.loads((out_2s_2 / "manifest.json").read_bytes())
            ts = m_2s["twoStage"]
            self.assertTrue(ts["enabled"])
            self.assertEqual(ts["coarseResolution"], [320, 180])
            self.assertEqual(ts["fineResolution"], [960, 540])
            self.assertEqual(ts["totalCandidates"], 10)
            self.assertEqual(ts["promotedCount"], 6)
            self.assertEqual(len(ts["promotedIds"]), 6)
            if ts["promotedKendallTau"] is not None:
                self.assertGreaterEqual(ts["promotedKendallTau"], -1.0)
                self.assertLessEqual(ts["promotedKendallTau"], 1.0)

            html_2s = (out_2s_2 / "comparison.html").read_text(encoding="utf-8")
            self.assertIn("540p昇格6案中", html_2s)

            fine_cands = [c for c in m_2s["candidates"] if c["stage"] == "fine"]
            coarse_cands = [c for c in m_2s["candidates"] if c["stage"] == "coarse"]
            self.assertEqual(len(fine_cands), 6)
            self.assertEqual(len(coarse_cands), 4)
            self.assertTrue(all(c["score"] is None for c in coarse_cands))
            self.assertTrue(all(c["qualityRank"] is None for c in coarse_cands))
            self.assertTrue(all("coarseImages" in c for c in fine_cands))
            self.assertTrue(set(m_2s["topFour"]).issubset({c["id"] for c in fine_cands}))

            # 2段階探索の上位案も既存 reproduce でビット完全再現できる
            p_rep = run_direct(
                "reproduce",
                out_2s_2 / "manifest.json",
                "--candidate",
                m_2s["topFour"][0],
                "--out-dir",
                root / "repro_2s",
            )
            self.assertEqual(p_rep.returncode, 0, p_rep.stderr or p_rep.stdout)

            # workers > count および既定 promote-top の正常動作
            out_over = root / "takes_over_workers"
            p_over = run_direct(
                "propose", scene_path, "--count", 4, "--seed", 1,
                "--two-stage", "--workers", 8, "--out-dir", out_over,
            )
            self.assertEqual(p_over.returncode, 0, p_over.stderr or p_over.stdout)
            m_over = json.loads((out_over / "manifest.json").read_bytes())
            self.assertEqual(m_over["twoStage"]["coarseResolution"], [384, 216])
            self.assertEqual(m_over["twoStage"]["promotedCount"], 4)

            # coarseScene 改ざんを reproduce が拒否
            top0 = next(c for c in m_2s["candidates"] if c["id"] == m_2s["topFour"][0])
            coarse_file = out_2s_2 / top0["coarseScene"]
            orig_coarse = coarse_file.read_bytes()
            coarse_file.write_bytes(orig_coarse + b"\n")
            p_tamper = run_direct(
                "reproduce",
                out_2s_2 / "manifest.json",
                "--candidate",
                m_2s["topFour"][0],
                "--out-dir",
                root / "repro_tamper",
            )
            coarse_file.write_bytes(orig_coarse)
            self.assertEqual(p_tamper.returncode, 2)
            self.assertIn("粗探索候補JSON", p_tamper.stderr)

            # 3) 異常フラグのガード検証
            for bad_args in (
                ["--count", 8, "--workers", 0, "--out-dir", root / "b1"],
                ["--count", 8, "--workers", 65, "--out-dir", root / "b2"],
                ["--count", 8, "--promote-top", 6, "--out-dir", root / "b3"],
                ["--count", 8, "--coarse-resolution", "320x180", "--out-dir", root / "b4"],
                ["--count", 8, "--two-stage", "--promote-top", 3, "--out-dir", root / "b5"],
                ["--count", 8, "--two-stage", "--promote-top", 9, "--out-dir", root / "b6"],
            ):
                p_bad = run_direct("propose", scene_path, *bad_args)
                self.assertEqual(p_bad.returncode, 2, f"expected fail for {bad_args}")


if __name__ == "__main__":
    unittest.main()
