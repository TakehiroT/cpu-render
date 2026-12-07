"""studio_export.ExportJobManager の非同期書き出し・進捗・監査・中断・回収テスト。"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from studio_export import ExportJobManager


FAKE_CLI_SOURCE = textwrap.dedent(
    """\
    import json
    import signal
    import sys
    import time
    from pathlib import Path


    def parse_flag(argv, name):
        if name in argv:
            idx = argv.index(name)
            return argv[idx + 1]
        return None


    def append_log(log_path, record):
        if not log_path:
            return
        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\\n")


    def main():
        argv = sys.argv[1:]
        if "render" in argv:
            idx = argv.index("render")
            scene_path = Path(argv[idx + 1])
            out_path = Path(parse_flag(argv, "--out"))
            manifest_path = Path(parse_flag(argv, "--manifest"))
            cfg = json.loads(scene_path.read_text(encoding="utf-8"))
            log_path = cfg.get("log_path")

            asset_name = cfg.get("relative_asset")
            asset_ok = (scene_path.parent / asset_name).exists() if asset_name else True

            append_log(
                log_path,
                {
                    "cmd": "render",
                    "argv": argv,
                    "snapshot_name": scene_path.name,
                    "snapshot_parent": str(scene_path.parent.resolve()),
                    "asset_ok": asset_ok,
                },
            )

            mode = cfg.get("render_mode", "ok")
            if mode == "ignore_sigterm":
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
            if mode in ("sleep", "ignore_sigterm"):
                print(
                    json.dumps(
                        {
                            "event": "progress",
                            "frames": 100,
                            "completed": 10,
                            "percent": 10.0,
                            "elapsedSeconds": 0.05,
                            "etaSeconds": 0.45,
                            "peakRssBytes": 1024,
                            "reusedFrames": 0,
                        }
                    ),
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(30)
                return 0

            if mode == "fail":
                print("some diagnostic line", file=sys.stderr, flush=True)
                print(
                    json.dumps(
                        {"ok": False, "path": "$", "error": "fake render failure"},
                        ensure_ascii=False,
                    ),
                    file=sys.stderr,
                    flush=True,
                )
                return 2

            print("non-json stderr warning", file=sys.stderr, flush=True)
            for completed, eta, reused in ((0, None, 0), (30, 0.5, 10), (60, 0.0, 20)):
                print(
                    json.dumps(
                        {
                            "event": "progress",
                            "frames": 60,
                            "completed": completed,
                            "percent": 100.0 * completed / 60.0,
                            "elapsedSeconds": 0.1,
                            "etaSeconds": eta,
                            "peakRssBytes": 4096,
                            "reusedFrames": reused,
                        }
                    ),
                    file=sys.stderr,
                    flush=True,
                )

            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"fake-mp4-data")
            manifest_path.write_text(json.dumps({"ok": True, "frames": 60}), encoding="utf-8")
            print(
                json.dumps(
                    {
                        "ok": True,
                        "fps": 30,
                        "frames": 60,
                        "resolution": [1280, 720],
                        "reusedFrames": 20,
                        "peakRssBytes": 4096,
                        "elapsedSeconds": 0.12,
                    }
                ),
                flush=True,
            )
            return 0

        if "master-check" in argv:
            idx = argv.index("master-check")
            video_path = Path(argv[idx + 1])
            scene_path = Path(parse_flag(argv, "--scene"))
            out_path = Path(parse_flag(argv, "--out"))
            html_path = Path(parse_flag(argv, "--html"))
            config_flag = parse_flag(argv, "--config")
            cfg = json.loads(scene_path.read_text(encoding="utf-8"))
            log_path = cfg.get("log_path")

            config_content = None
            if config_flag:
                config_content = json.loads(Path(config_flag).read_text(encoding="utf-8"))

            append_log(
                log_path,
                {
                    "cmd": "master-check",
                    "argv": argv,
                    "no_build_before_subcommand": (
                        "--no-build" in argv and argv.index("--no-build") < idx
                    ),
                    "video_exists": video_path.exists(),
                    "config_content": config_content,
                },
            )

            mode = cfg.get("audit_mode", "pass")
            if mode == "error":
                print(
                    json.dumps(
                        {"ok": False, "path": "$.input", "error": "fake audit crash"},
                        ensure_ascii=False,
                    ),
                    file=sys.stderr,
                    flush=True,
                )
                return 2

            if mode == "findings":
                report = {
                    "ok": False,
                    "kind": "master-check",
                    "exitCode": 3,
                    "checks": [
                        {"code": "color_tags", "status": "pass", "message": "ok"},
                        {"code": "faststart", "status": "pass", "message": "ok"},
                        {
                            "code": "black_frames",
                            "status": "fail",
                            "message": "黒フレームを検出",
                            "ranges": [[10, 12]],
                        },
                        {"code": "audio_loudness", "status": "not_checked", "message": "skip"},
                    ],
                }
                out_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
                html_path.write_text("<html>audit</html>", encoding="utf-8")
                print(json.dumps(report, ensure_ascii=False), flush=True)
                return 3

            report = {
                "ok": True,
                "kind": "master-check",
                "exitCode": 0,
                "checks": [
                    {"code": "color_tags", "status": "pass", "message": "ok"},
                    {"code": "faststart", "status": "pass", "message": "ok"},
                ],
            }
            if mode != "stdout_only":
                out_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
                html_path.write_text("<html>audit</html>", encoding="utf-8")
            print(json.dumps(report, ensure_ascii=False), flush=True)
            return 0

        print(json.dumps({"ok": False, "error": f"unknown argv: {argv}"}), file=sys.stderr)
        return 2


    if __name__ == "__main__":
        sys.exit(main())
    """
)


class ExportJobManagerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="test-studio-export-")
        self.root = Path(self._tmp.name)
        self.fake_cli = self.root / "fake_cli.py"
        self.fake_cli.write_text(FAKE_CLI_SOURCE, encoding="utf-8")
        self.scene_dir = self.root / "project"
        self.scene_dir.mkdir()
        self.scene_path = self.scene_dir / "stage.json"
        self.scene_path.write_text('{"cameras": {}}', encoding="utf-8")
        (self.scene_dir / "model.glb").write_bytes(b"glb")
        self.log_path = self.root / "cli_calls.jsonl"

    def tearDown(self):
        self._tmp.cleanup()

    def _scene_bytes(self, **overrides) -> bytes:
        doc = {
            "log_path": str(self.log_path),
            "relative_asset": "model.glb",
            **overrides,
        }
        return json.dumps(doc, ensure_ascii=False).encode("utf-8")

    def _read_cli_log(self) -> list[dict]:
        if not self.log_path.exists():
            return []
        return [
            json.loads(line)
            for line in self.log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    async def _wait_terminal(
        self, manager: ExportJobManager, job_id: str, timeout: float = 5.0
    ) -> dict:
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            job = manager.get_job(job_id)
            assert job is not None
            if job["status"] not in manager.ACTIVE_STATUSES:
                return job
            if asyncio.get_running_loop().time() >= deadline:
                self.fail(f"job {job_id} did not finish within {timeout}s: {job}")
            await asyncio.sleep(0.02)

    async def test_full_flow_progress_and_master_check_pass(self):
        events: list[dict] = []

        async def on_update(snapshot: dict):
            events.append(snapshot)

        manager = ExportJobManager(
            cli_path=self.fake_cli,
            python_exe=sys.executable,
            on_update=on_update,
        )
        try:
            bakes = self.root / "bakes"
            cache_path = self.root / "studio.sqlite"
            started = manager.start(
                scene_path=self.scene_path,
                scene_bytes=self._scene_bytes(render_mode="ok", audit_mode="pass"),
                generation=7,
                bakes=bakes,
                cache_path=cache_path,
                profile="shorts",
                run_master_check=True,
                has_audio=True,
                chunk_frames=15,
            )
            self.assertEqual(started["status"], "running")
            self.assertEqual(started["generation"], 7)
            self.assertEqual(started["profile"], "shorts")
            expected_prefix = str(
                (self.scene_dir / ".studio" / "exports" / f"stage_shorts_{started['id']}.mp4").resolve()
            )
            self.assertEqual(started["outPath"], expected_prefix)

            final = await self._wait_terminal(manager, started["id"])
            self.assertEqual(final["status"], "done")
            self.assertEqual(final["percent"], 100.0)
            self.assertEqual(final["completed"], 60)
            self.assertEqual(final["frames"], 60)
            self.assertEqual(final["reusedFrames"], 20)
            self.assertIsNotNone(final["finishedAt"])
            self.assertIsNone(final["error"])

            audit = final["audit"]
            self.assertIsNotNone(audit)
            self.assertTrue(audit["ok"])
            self.assertEqual(audit["exitCode"], 0)
            self.assertEqual(audit["passCount"], 2)
            self.assertEqual(audit["failCount"], 0)
            self.assertEqual(audit["failedChecks"], [])
            self.assertTrue(Path(audit["reportPath"]).exists())
            self.assertTrue(Path(audit["htmlPath"]).exists())

            # 状態遷移: running (進捗あり) -> auditing -> done
            statuses = [e["status"] for e in events]
            self.assertIn("running", statuses)
            self.assertIn("auditing", statuses)
            self.assertEqual(statuses[-1], "done")
            self.assertLess(statuses.index("running"), statuses.index("auditing"))
            self.assertLess(statuses.index("auditing"), statuses.index("done"))

            progress_percents = [e["percent"] for e in events if e["status"] == "running"]
            self.assertIn(50.0, progress_percents)
            self.assertIn(100.0, progress_percents)
            mid_event = next(
                e for e in events if e["status"] == "running" and e["completed"] == 30
            )
            self.assertEqual(mid_event["etaSeconds"], 0.5)
            self.assertEqual(mid_event["reusedFrames"], 10)

            # CLI 引数と相対パス解決の確認
            calls = self._read_cli_log()
            self.assertEqual([c["cmd"] for c in calls], ["render", "master-check"])
            render_call, audit_call = calls
            self.assertTrue(render_call["asset_ok"])
            self.assertEqual(render_call["snapshot_parent"], str(self.scene_dir.resolve()))
            self.assertEqual(
                render_call["snapshot_name"], f".studio-export-{started['id']}.json"
            )
            self.assertIn("--progress", render_call["argv"])
            self.assertIn("--no-build", render_call["argv"])
            self.assertIn("--chunk-frames", render_call["argv"])
            self.assertIn("15", render_call["argv"])
            self.assertIn("--profile", render_call["argv"])
            self.assertIn("shorts", render_call["argv"])
            self.assertIn("--bakes", render_call["argv"])
            self.assertIn("--cache", render_call["argv"])

            self.assertTrue(audit_call["no_build_before_subcommand"])
            self.assertTrue(audit_call["video_exists"])
            self.assertIsNone(audit_call["config_content"])
            self.assertIn("--profile", audit_call["argv"])
            self.assertIn("--bakes", audit_call["argv"])

            # スナップショットファイルが確実に削除されていること
            snapshots = list(self.scene_dir.glob(".studio-export-*.json"))
            self.assertEqual(snapshots, [])
        finally:
            await manager.close()

    async def test_master_check_exit_code_3_and_no_audio_config_cleanup(self):
        manager = ExportJobManager(cli_path=self.fake_cli, python_exe=sys.executable)
        try:
            started = manager.start(
                scene_path=self.scene_path,
                scene_bytes=self._scene_bytes(render_mode="ok", audit_mode="findings"),
                generation=2,
                run_master_check=True,
                has_audio=False,
            )
            final = await self._wait_terminal(manager, started["id"])
            self.assertEqual(final["status"], "done")
            self.assertEqual(final["percent"], 100.0)
            self.assertIsNotNone(final["finishedAt"])
            self.assertIsNone(final["error"])

            audit = final["audit"]
            self.assertIsNotNone(audit)
            self.assertFalse(audit["ok"])
            self.assertEqual(audit["exitCode"], 3)
            self.assertEqual(audit["passCount"], 2)
            self.assertEqual(audit["failCount"], 1)
            self.assertEqual(
                audit["failedChecks"],
                [
                    {
                        "code": "black_frames",
                        "message": "黒フレームを検出",
                        "ranges": [[10, 12]],
                    }
                ],
            )

            calls = self._read_cli_log()
            self.assertEqual(calls[1]["config_content"], {"requireAudio": False})

            # スナップショット・一時configともに削除済み
            self.assertEqual(list(self.scene_dir.glob(".studio-export-*.json")), [])
            exports_dir = self.scene_dir / ".studio" / "exports"
            self.assertEqual(list(exports_dir.glob(".studio-audit-config-*.json")), [])
        finally:
            await manager.close()

    async def test_skip_master_check_and_stdout_audit_fallback(self):
        manager = ExportJobManager(cli_path=self.fake_cli, python_exe=sys.executable)
        try:
            job1 = manager.start(
                scene_path=self.scene_path,
                scene_bytes=self._scene_bytes(render_mode="ok"),
                generation=1,
                run_master_check=False,
            )
            final1 = await self._wait_terminal(manager, job1["id"])
            self.assertEqual(final1["status"], "done")
            self.assertIsNone(final1["audit"])
            self.assertEqual([c["cmd"] for c in self._read_cli_log()], ["render"])

            job2 = manager.start(
                scene_path=self.scene_path,
                scene_bytes=self._scene_bytes(render_mode="ok", audit_mode="stdout_only"),
                generation=2,
                run_master_check=True,
            )
            final2 = await self._wait_terminal(manager, job2["id"])
            self.assertEqual(final2["status"], "done")
            self.assertTrue(final2["audit"]["ok"])
            self.assertEqual(final2["audit"]["passCount"], 2)
        finally:
            await manager.close()

    async def test_render_and_audit_error_handling(self):
        manager = ExportJobManager(cli_path=self.fake_cli, python_exe=sys.executable)
        try:
            job_render_err = manager.start(
                scene_path=self.scene_path,
                scene_bytes=self._scene_bytes(render_mode="fail"),
                generation=3,
                run_master_check=True,
            )
            final_render_err = await self._wait_terminal(manager, job_render_err["id"])
            self.assertEqual(final_render_err["status"], "failed")
            self.assertIn("fake render failure", final_render_err["error"])
            self.assertIsNone(final_render_err["audit"])
            self.assertIsNotNone(final_render_err["finishedAt"])
            self.assertEqual(list(self.scene_dir.glob(".studio-export-*.json")), [])

            job_audit_err = manager.start(
                scene_path=self.scene_path,
                scene_bytes=self._scene_bytes(render_mode="ok", audit_mode="error"),
                generation=4,
                run_master_check=True,
            )
            final_audit_err = await self._wait_terminal(manager, job_audit_err["id"])
            self.assertEqual(final_audit_err["status"], "failed")
            self.assertIn("fake audit crash", final_audit_err["error"])
            self.assertIsNotNone(final_audit_err["finishedAt"])
            self.assertEqual(list(self.scene_dir.glob(".studio-export-*.json")), [])
        finally:
            await manager.close()

    async def test_cancel_terminates_long_running_subprocess_and_deletes_snapshot(self):
        seen_progress = asyncio.Event()
        updates: list[dict] = []

        def on_update(snapshot: dict):
            updates.append(snapshot)
            if snapshot["status"] == "running" and snapshot["completed"] >= 10:
                seen_progress.set()

        manager = ExportJobManager(
            cli_path=self.fake_cli,
            python_exe=sys.executable,
            on_update=on_update,
        )
        try:
            job = manager.start(
                scene_path=self.scene_path,
                scene_bytes=self._scene_bytes(render_mode="sleep"),
                generation=5,
            )
            await asyncio.wait_for(seen_progress.wait(), timeout=3.0)
            snapshot_file = self.scene_dir / f".studio-export-{job['id']}.json"
            self.assertTrue(snapshot_file.exists())

            cancelled = await manager.cancel(job["id"])
            self.assertEqual(cancelled["status"], "cancelled")
            self.assertIsNotNone(cancelled["finishedAt"])
            self.assertFalse(snapshot_file.exists())
            self.assertEqual(updates[-1]["status"], "cancelled")

            # 未知ジョブ ID は KeyError、既に終了済みのキャンセルは冪等
            with self.assertRaises(KeyError):
                await manager.cancel("does-not-exist")
            again = await manager.cancel(job["id"])
            self.assertEqual(again["status"], "cancelled")
        finally:
            await manager.close()

    async def test_cancel_falls_back_to_sigkill_when_sigterm_ignored(self):
        seen_progress = asyncio.Event()

        def on_update(snapshot: dict):
            if snapshot["status"] == "running" and snapshot["completed"] >= 10:
                seen_progress.set()

        manager = ExportJobManager(
            cli_path=self.fake_cli,
            python_exe=sys.executable,
            on_update=on_update,
            terminate_timeout=0.15,
        )
        try:
            job = manager.start(
                scene_path=self.scene_path,
                scene_bytes=self._scene_bytes(render_mode="ignore_sigterm"),
                generation=6,
            )
            await asyncio.wait_for(seen_progress.wait(), timeout=3.0)
            cancelled = await manager.cancel(job["id"])
            self.assertEqual(cancelled["status"], "cancelled")
            self.assertEqual(list(self.scene_dir.glob(".studio-export-*.json")), [])
        finally:
            await manager.close()

    async def test_concurrent_start_raises_and_close_cleans_up(self):
        seen_progress = asyncio.Event()

        def on_update(snapshot: dict):
            if snapshot["status"] == "running" and snapshot["completed"] >= 10:
                seen_progress.set()

        manager = ExportJobManager(
            cli_path=self.fake_cli,
            python_exe=sys.executable,
            on_update=on_update,
        )
        job = manager.start(
            scene_path=self.scene_path,
            scene_bytes=self._scene_bytes(render_mode="sleep"),
            generation=10,
        )
        await asyncio.wait_for(seen_progress.wait(), timeout=3.0)

        with self.assertRaises(RuntimeError):
            manager.start(
                scene_path=self.scene_path,
                scene_bytes=self._scene_bytes(render_mode="ok"),
                generation=11,
            )

        await manager.close()
        closed_job = manager.get_job(job["id"])
        self.assertIsNotNone(closed_job)
        self.assertEqual(closed_job["status"], "cancelled")
        self.assertEqual(list(self.scene_dir.glob(".studio-export-*.json")), [])

        with self.assertRaises(RuntimeError):
            manager.start(
                scene_path=self.scene_path,
                scene_bytes=self._scene_bytes(render_mode="ok"),
                generation=12,
            )

    async def test_history_ordering_cap_and_path_validation(self):
        self.assertEqual(ExportJobManager.MAX_JOBS, 20)
        manager = ExportJobManager(cli_path=self.fake_cli, python_exe=sys.executable)
        manager.MAX_JOBS = 3
        try:
            with self.assertRaises(ValueError):
                manager.start(
                    scene_path=self.scene_path,
                    scene_bytes=self._scene_bytes(),
                    generation=1,
                    out_path=self.root / "bad.mov",
                )
            clash_cache = self.root / "clash.mp4"
            with self.assertRaises(ValueError):
                manager.start(
                    scene_path=self.scene_path,
                    scene_bytes=self._scene_bytes(),
                    generation=1,
                    cache_path=clash_cache,
                    out_path=clash_cache,
                )
            with self.assertRaises(ValueError):
                manager.start(
                    scene_path=self.scene_path,
                    scene_bytes=self._scene_bytes(),
                    generation=1,
                    chunk_frames=0,
                )

            ids = []
            for gen in range(1, 5):
                job = manager.start(
                    scene_path=self.scene_path,
                    scene_bytes=self._scene_bytes(render_mode="ok"),
                    generation=gen,
                    run_master_check=False,
                )
                ids.append(job["id"])
                await self._wait_terminal(manager, job["id"])

            jobs = manager.list_jobs()
            self.assertEqual(len(jobs), 3)
            self.assertEqual([j["id"] for j in jobs], [ids[3], ids[2], ids[1]])
            self.assertIsNone(manager.get_job(ids[0]))
            self.assertEqual(manager.get_job(ids[3])["generation"], 4)
        finally:
            await manager.close()

    async def test_immediate_cancel_before_spawn_cleans_snapshot(self):
        manager = ExportJobManager(cli_path=self.fake_cli, python_exe=sys.executable)
        try:
            job = manager.start(
                scene_path=self.scene_path,
                scene_bytes=self._scene_bytes(render_mode="sleep"),
                generation=9,
            )
            snapshot_file = self.scene_dir / f".studio-export-{job['id']}.json"
            self.assertTrue(snapshot_file.exists())

            cancelled = await manager.cancel(job["id"])
            self.assertEqual(cancelled["status"], "cancelled")
            self.assertFalse(snapshot_file.exists())
            self.assertEqual(self._read_cli_log(), [])
        finally:
            await manager.close()

    async def test_built_cli_commands_parse_with_real_cli_parser(self):
        import cli

        parser = cli.build_parser()
        manager = ExportJobManager()
        render_cmd = manager._build_render_cmd(
            snapshot_path=self.scene_dir / ".studio-export-abc.json",
            out_path=self.scene_dir / ".studio" / "exports" / "out.mp4",
            manifest_path=self.scene_dir / ".studio" / "exports" / "out.manifest.json",
            chunk_frames=30,
            profile="shorts",
            bakes=self.root / "bakes",
            cache_path=self.root / "studio.sqlite",
        )
        parsed_render = parser.parse_args(render_cmd[2:])
        self.assertEqual(parsed_render.command, "render")
        self.assertTrue(parsed_render.progress)
        self.assertTrue(parsed_render.no_build)
        self.assertEqual(parsed_render.chunk_frames, 30)
        self.assertEqual(parsed_render.profile, "shorts")

        audit_cmd = manager._build_master_check_cmd(
            out_path=self.scene_dir / ".studio" / "exports" / "out.mp4",
            audit_json_path=self.scene_dir / ".studio" / "exports" / "out.audit.json",
            audit_html_path=self.scene_dir / ".studio" / "exports" / "out.audit.html",
            snapshot_path=self.scene_dir / ".studio-export-abc.json",
            manifest_path=self.scene_dir / ".studio" / "exports" / "out.manifest.json",
            profile="shorts",
            bakes=self.root / "bakes",
            audit_config_path=self.scene_dir / ".studio" / "exports" / ".cfg.json",
        )
        parsed_audit = parser.parse_args(audit_cmd[2:])
        self.assertEqual(parsed_audit.command, "master-check")
        self.assertTrue(parsed_audit.no_build)
        self.assertEqual(parsed_audit.profile, "shorts")
        self.assertEqual(
            parsed_audit.config,
            self.scene_dir / ".studio" / "exports" / ".cfg.json",
        )


if __name__ == "__main__":
    unittest.main()
