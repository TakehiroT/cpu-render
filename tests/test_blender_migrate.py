"""blender_migrate.py の単体テスト（SurfaceDeform <=0.1mm 忠実度・マニフェスト・MotionBank・LUT）。"""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

import blender_migrate as bm


def _make_grid_mesh(nx=8, ny=8, size=1.0):
    xs = np.linspace(-size * 0.5, size * 0.5, nx)
    ys = np.linspace(-size * 0.5, size * 0.5, ny)
    verts = []
    for y in ys:
        for x in xs:
            z = 0.08 * math.sin(x * 3.0) * math.cos(y * 3.0)
            verts.append([x, y, z])
    verts = np.array(verts, dtype=np.float64)
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v0 = j * nx + i
            v1 = v0 + 1
            v2 = v0 + nx
            v3 = v2 + 1
            tris.append([v0, v1, v3])
            tris.append([v0, v3, v2])
    return verts, np.array(tris, dtype=np.int32)


class SurfaceDeformBindTests(unittest.TestCase):
    def test_rest_and_deformed_roundtrip_within_0_1mm(self):
        src_pos, src_tris = _make_grid_mesh(nx=6, ny=6, size=1.0)
        # 各三角形重心から法線方向へ 4mm オフセットした密着衣装頂点を生成
        v0 = src_pos[src_tris[:, 0]]
        v1 = src_pos[src_tris[:, 1]]
        v2 = src_pos[src_tris[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        n_hat = n / np.linalg.norm(n, axis=1, keepdims=True)
        centroids = (v0 + v1 + v2) / 3.0
        offsets = np.linspace(0.002, 0.008, len(src_tris))[:, None]
        dst_rest = centroids + offsets * n_hat

        binds = bm.compute_surface_binds(src_pos, src_tris, dst_rest)
        recon_rest = bm.eval_surface_binds(src_pos, src_tris, binds)
        report = bm.verify_vertex_fidelity(dst_rest, recon_rest, max_error_m=1e-4)
        self.assertTrue(report["passed"], report)
        self.assertLess(report["max_error_m"], 1e-6)

        # 剛体回転 + 平行移動後の変形追従でも <= 0.1mm を維持すること
        ang = math.radians(37.0)
        rot = np.array(
            [
                [math.cos(ang), 0.0, math.sin(ang)],
                [0.0, 1.0, 0.0],
                [-math.sin(ang), 0.0, math.cos(ang)],
            ],
            dtype=np.float64,
        )
        shift = np.array([0.35, 1.12, -0.48], dtype=np.float64)
        src_def = src_pos @ rot.T + shift
        dst_expected = dst_rest @ rot.T + shift
        recon_def = bm.eval_surface_binds(src_def, src_tris, binds)

        report_def = bm.verify_vertex_fidelity(
            {"rest": dst_rest, "rotated": dst_expected},
            {"rest": recon_rest, "rotated": recon_def},
            max_error_m=1e-4,
        )
        self.assertTrue(report_def["passed"], report_def)
        self.assertLess(report_def["max_error_m"], 1e-5)

    def test_large_mesh_pruning_matches_exact_fidelity(self):
        # 15x15 グリッド -> 392 三角形 (>256 枝刈り経路を検証)
        src_pos, src_tris = _make_grid_mesh(nx=15, ny=15, size=1.5)
        self.assertGreater(len(src_tris), 256)
        v0 = src_pos[src_tris[:, 0]]
        v1 = src_pos[src_tris[:, 1]]
        v2 = src_pos[src_tris[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        n_hat = n / np.linalg.norm(n, axis=1, keepdims=True)
        dst_pos = (0.2 * v0 + 0.3 * v1 + 0.5 * v2) + 0.005 * n_hat

        binds = bm.compute_surface_binds(src_pos, src_tris, dst_pos)
        recon = bm.eval_surface_binds(src_pos, src_tris, binds)
        report = bm.verify_vertex_fidelity(dst_pos, recon, max_error_m=1e-4)
        self.assertTrue(report["passed"], report)
        self.assertLess(report["max_error_m"], 1e-5)

    def test_binary_bind_save_load_and_tamper_detection(self):
        src_pos, src_tris = _make_grid_mesh(nx=4, ny=4, size=1.0)
        dst_pos = src_pos[:6] + np.array([0.0, 0.0, 0.003])
        binds = bm.compute_surface_binds(src_pos, src_tris, dst_pos)
        binds["sourceMesh"] = "Body_Base"

        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "sophia_bind.json"
            bm.save_surface_binds(jpath, {"Jacket_Outer": binds}, metadata={"version": "v5_10"})
            loaded = bm.load_surface_binds(jpath)
            self.assertEqual(loaded["metadata"]["version"], "v5_10")
            entry = loaded["meshes"]["Jacket_Outer"]
            self.assertEqual(entry["sourceMesh"], "Body_Base")
            np.testing.assert_array_equal(entry["tri"], binds["tri"])
            np.testing.assert_allclose(entry["d"], binds["d"], atol=1e-7)

            # バイナリ改ざん検出
            bpath = jpath.with_suffix(".bin")
            raw = bytearray(bpath.read_bytes())
            raw[0] ^= 0xFF
            bpath.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                bm.load_surface_binds(jpath)


class FidelityAndManifestTests(unittest.TestCase):
    def test_verify_vertex_fidelity_detects_exceeding_0_1mm(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref_path = Path(tmp) / "golden_poses.npz"
            base = np.zeros((10, 3), dtype=np.float64)
            np.savez(ref_path, rest=base, crouch=base + 1.0)

            actual_ok = {"rest": base + 5e-5, "crouch": base + 1.0}
            rep_ok = bm.verify_vertex_fidelity(ref_path, actual_ok, max_error_m=1e-4)
            self.assertTrue(rep_ok["passed"])

            actual_bad = {"rest": base.copy(), "crouch": base + 1.0}
            actual_bad["rest"][7, 1] = 2.5e-4  # 0.25mm > 0.1mm
            rep_bad = bm.verify_vertex_fidelity(ref_path, actual_bad, max_error_m=1e-4)
            self.assertFalse(rep_bad["passed"])
            self.assertEqual(rep_bad["poses"]["rest"]["worst_vertex"], 7)
            self.assertAlmostEqual(rep_bad["max_error_m"], 2.5e-4, places=7)

    def test_bake_manifest_hashing_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            blend = d / "dummy.blend"
            glb = d / "sophia.glb"
            bind = d / "sophia_bind.json"
            golden = d / "golden_poses.npz"
            blend.write_bytes(b"BLENDER-dummy")
            glb.write_bytes(b"glTF-dummy")
            bind.write_text("{}", encoding="utf-8")
            np.savez(golden, rest=np.zeros((2, 3)))

            mpath = bm.write_bake_manifest(
                d,
                blend_path=blend,
                blender_version="5.2.0",
                script_text="print('ok')",
                glb_path=glb,
                bind_path=bind,
                golden_poses_path=golden,
            )
            check = bm.verify_bake_manifest(mpath)
            self.assertTrue(check["passed"])

            # GLB 改ざんを検知すること
            glb.write_bytes(b"glTF-tampered")
            check2 = bm.verify_bake_manifest(mpath)
            self.assertFalse(check2["passed"])
            self.assertFalse(check2["files"]["glb"]["matched"])


class MotionBankAndScriptTests(unittest.TestCase):
    def test_motion_bank_save_load_and_hemisphere_continuity(self):
        n_frames = 20
        bones = ["hips", "spine", "head"]
        rots = np.zeros((n_frames, len(bones), 4), dtype=np.float64)
        for f in range(n_frames):
            ang = math.radians(f * 6.0)
            q = np.array([0.0, math.sin(ang * 0.5), 0.0, math.cos(ang * 0.5)])
            # 奇数フレームに意図的な符号反転を混ぜる
            if f % 2 == 1:
                q = -q
            rots[f, 0] = q
            rots[f, 1] = np.array([0.0, 0.0, 0.0, 1.0]) * (-1.0 if f % 3 == 0 else 1.0)
            rots[f, 2] = np.array([0.0, 0.0, 0.0, 1.0])

        hips = np.column_stack(
            [
                np.linspace(0.0, 0.4, n_frames),
                0.92 + 0.04 * np.sin(np.linspace(0.0, 2.0 * math.pi, n_frames)),
                np.zeros(n_frames),
            ]
        )
        contacts = np.zeros((n_frames, 2), dtype=np.uint8)
        contacts[:10, 0] = 1
        contacts[10:, 1] = 1

        with tempfile.TemporaryDirectory() as tmp:
            res = bm.save_motion_bank(
                tmp,
                {
                    "step_groove": {
                        "fps": 60.0,
                        "bones": bones,
                        "rotations": rots,
                        "hips_translation": hips,
                        "loop_range": [0, n_frames - 1],
                        "foot_contacts": contacts,
                    }
                },
                blender_version="5.2.0",
                license_info={"source": "nnn_moves_v018", "commercial": True},
            )
            bank = bm.load_motion_bank(res["json"])
            self.assertEqual(bank.meta["license"]["source"], "nnn_moves_v018")
            clip = bank.clip("step_groove")
            self.assertEqual(clip.fps, 60.0)
            self.assertEqual(clip.frame_count, n_frames)
            self.assertEqual(clip.loop_range, (0, n_frames - 1))

            # 全隣接フレームで dot(q[f], q[f-1]) >= 0 の半球連続性が保たれていること
            for f in range(1, n_frames):
                for b in range(len(bones)):
                    dot = float(np.dot(clip.rotations[f, b], clip.rotations[f - 1, b]))
                    self.assertGreaterEqual(dot, 0.0)

            # 中間フレーム補間が滑らかであること
            q_mid, t_mid = clip.sample_frame(2.5)
            self.assertAlmostEqual(float(np.linalg.norm(q_mid[0])), 1.0, places=6)
            np.testing.assert_allclose(t_mid, 0.5 * (hips[2] + hips[3]), atol=1e-5)

            # NPZ 改ざん検出
            npz_p = Path(res["npz"])
            npz_p.write_bytes(npz_p.read_bytes() + b"corrupt")
            with self.assertRaises(ValueError):
                bm.load_motion_bank(res["json"])

    def test_dry_run_scripts_compile_and_analytic_lut(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            s_res = bm.migrate_sophia_master(d / "Sophia.blend", d / "out_sophia", dry_run=True)
            s_code = Path(s_res["script_path"]).read_text(encoding="utf-8")
            compile(s_code, s_res["script_path"], "exec")
            for token in ("_OUTLINE_NORMAL", "_OUTLINE_WIDTH", "export_all_influences", "layerOrder", "aoReceive", "golden_poses.npz"):
                self.assertIn(token, s_code)

            m_res = bm.migrate_motion_bank(d / "moves.blend", d / "out_mb", action_names=["walk"], dry_run=True)
            m_code = Path(m_res["script_path"]).read_text(encoding="utf-8")
            compile(m_code, m_res["script_path"], "exec")
            self.assertIn("ensure_hemisphere_continuity", m_code)

            for vt in ("AgX", "Filmic"):
                lut_path = d / f"{vt.lower()}.cube"
                l_res = bm.export_view_transform_lut(lut_path, view_transform=vt, size=9, fallback_analytic=True)
                self.assertTrue(lut_path.is_file())
                lines = [ln for ln in lut_path.read_text(encoding="utf-8").splitlines() if ln and not ln[0].isalpha()]
                self.assertEqual(len(lines), 9 ** 3)
                self.assertEqual(l_res["size"], 9)

            # CLI verify & lut
            rc = bm.main(["lut", "-o", str(d / "cli.cube"), "--size", "5", "--analytic"])
            self.assertEqual(rc, 0)
            self.assertTrue((d / "cli.cube").is_file())


if __name__ == "__main__":
    unittest.main()
