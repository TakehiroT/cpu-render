"""統合CLI cli.py の自動判別・終了コード規約・旧スクリプトとの同値性を検証する。"""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "cli.py"
ORBIT = ROOT / "examples" / "orbit.json"


def run_cli(*args, cwd=None):
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        cwd=cwd or str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


class CliTest(unittest.TestCase):
    def test_version_and_doctor(self):
        proc = run_cli("--version")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        self.assertIn("cli_version", data)
        self.assertTrue(data["renderer_version"])

        doc = run_cli("doctor")
        self.assertEqual(doc.returncode, 0, doc.stderr)
        info = json.loads(doc.stdout)
        self.assertTrue(info["ok"])
        self.assertTrue(info["native_lib"]["exists"])
        self.assertTrue(info["tools"]["libx264"])
        self.assertIn("light_shaft_shadows", info["supported_features"])

    def test_check_require_supported_and_unsupported_exit_4(self):
        ok = run_cli(
            "check",
            "--require",
            "vrm,bvh,homogeneous_fog,light_shaft_shadows,dof,pbr_specular,ibl,camera_rail,mipmap",
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(json.loads(ok.stdout)["unsupported"], [])

        ng = run_cli(
            "check", "--require", "vrm,cloth_physics,raytraced_floor_reflection"
        )
        self.assertEqual(ng.returncode, 4, ng.stderr)
        payload = json.loads(ng.stdout)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["code"], "unsupported_engine_feature")
        self.assertEqual(
            payload["unsupported"], ["cloth_physics", "raytraced_floor_reflection"]
        )
        self.assertEqual(payload["recommended_skill"], "/blender-fast-video-render")

    def test_blend_file_returns_exit_4(self):
        with tempfile.TemporaryDirectory() as tmp:
            blend = Path(tmp) / "dummy.blend"
            blend.write_bytes(b"BLENDER")
            for cmd in (
                ("check", str(blend)),
                ("inspect", str(blend)),
                ("plan", str(blend), "--cache", str(Path(tmp) / "c.sqlite")),
                ("frame", str(blend), "--out", str(Path(tmp) / "f.png")),
                ("render", str(blend), "--out", str(Path(tmp) / "v.mp4")),
            ):
                proc = run_cli(*cmd)
                self.assertEqual(proc.returncode, 4, f"{cmd}: {proc.stdout} {proc.stderr}")
                payload = json.loads(proc.stdout)
                self.assertEqual(payload["unsupported"], ["blender_file"])

    def test_incompatible_flags_rejected_with_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_png = str(Path(tmp) / "a.png")
            out_mp4 = str(Path(tmp) / "a.mp4")

            p1 = run_cli("frame", str(ORBIT), "--out", out_png, "--face")
            self.assertEqual(p1.returncode, 2)
            self.assertFalse(json.loads(p1.stderr)["ok"])

            p2 = run_cli("render", str(ORBIT), "--out", out_mp4, "--auto-camera")
            self.assertEqual(p2.returncode, 2)
            self.assertFalse(json.loads(p2.stderr)["ok"])

            p3 = run_cli("check")
            self.assertEqual(p3.returncode, 2)

            dummy_vrm = Path(tmp) / "x.vrm"
            dummy_vrm.write_bytes(b"")
            p4 = run_cli("render", str(dummy_vrm), "--out", out_mp4)
            self.assertEqual(p4.returncode, 2)

            # 0 / 0.0 must NOT be treated as False/unspecified
            p5 = run_cli("frame", str(ORBIT), "--out", out_png, "--yaw", "0")
            self.assertEqual(p5.returncode, 2)
            self.assertIn("--yaw", json.loads(p5.stderr)["error"])

            p6 = run_cli("frame", str(dummy_vrm), "--out", out_png, "--frame", "0")
            self.assertEqual(p6.returncode, 2)
            self.assertIn("--frame", json.loads(p6.stderr)["error"])

            p7 = run_cli("render", str(ORBIT), "--out", out_mp4, "--start-frame", "0")
            self.assertEqual(p7.returncode, 2)
            self.assertIn("--start-frame", json.loads(p7.stderr)["error"])

    def test_frame_and_render_match_legacy_scripts_from_other_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            old_png = tmp_path / "old.png"
            new_png = tmp_path / "new.png"
            old_mp4 = tmp_path / "old.mp4"
            new_mp4 = tmp_path / "new.mp4"
            old_man = tmp_path / "old.manifest.json"
            new_man = tmp_path / "new.manifest.json"
            cache_db = tmp_path / "frames.sqlite"
            rev_json = tmp_path / "review.json"

            # Legacy scene.py frame vs cli.py frame from different cwd
            r_old = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scene.py"),
                    "frame",
                    str(ORBIT),
                    "--frame",
                    "0",
                    "--out",
                    str(old_png),
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            r_new = run_cli("frame", str(ORBIT), "--out", str(new_png), cwd=tmp)
            self.assertEqual(r_new.returncode, 0, r_new.stderr)
            self.assertEqual(
                json.loads(r_old.stdout)["rgb_sha256"],
                json.loads(r_new.stdout)["rgb_sha256"],
            )

            # Plan before render
            r_plan = run_cli("plan", str(ORBIT), "--cache", str(cache_db), cwd=tmp)
            self.assertEqual(r_plan.returncode, 0, r_plan.stderr)
            self.assertEqual(json.loads(r_plan.stdout)["cache"]["requires_render"], 48)

            # Legacy scene.py render vs cli.py render (with cache)
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scene.py"),
                    "render",
                    str(ORBIT),
                    "--out",
                    str(old_mp4),
                    "--manifest",
                    str(old_man),
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            r_ren = run_cli(
                "render",
                str(ORBIT),
                "--cache",
                str(cache_db),
                "--out",
                str(new_mp4),
                "--manifest",
                str(new_man),
                cwd=tmp,
            )
            self.assertEqual(r_ren.returncode, 0, r_ren.stderr)
            m_old = json.loads(old_man.read_text())
            m_new = json.loads(new_man.read_text())
            self.assertEqual(m_old["rgb_sha256"], m_new["rgb_sha256"])
            self.assertEqual(
                hashlib.sha256(old_mp4.read_bytes()).hexdigest(),
                hashlib.sha256(new_mp4.read_bytes()).hexdigest(),
            )

            # Plan after render: 100% cache reuse
            r_plan2 = run_cli("plan", str(ORBIT), "--cache", str(cache_db), cwd=tmp)
            self.assertEqual(r_plan2.returncode, 0, r_plan2.stderr)
            self.assertEqual(json.loads(r_plan2.stdout)["cache"]["requires_render"], 0)

            # Review identical videos -> exit 0
            r_rev = run_cli(
                "review", str(old_mp4), str(new_mp4), "--out", str(rev_json), cwd=tmp
            )
            self.assertEqual(r_rev.returncode, 0, r_rev.stderr)
            self.assertEqual(json.loads(r_rev.stdout)["changed_frames"], 0)


if __name__ == "__main__":
    unittest.main()
