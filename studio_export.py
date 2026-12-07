"""Studio バックグラウンド書き出し（MP4/Shorts）および master-check ジョブ管理。"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import inspect
import json
import math
import os
import re
import secrets
import signal
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable


class _JobCancelled(Exception):
    """内部制御用: ジョブがキャンセルされたことを示す例外。"""


def _now() -> float:
    return round(time.time(), 3)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _safe_filename_part(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    if not cleaned:
        raise ValueError(f"ファイル名に使用できない値です: {value!r}")
    return cleaned


def _parse_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        data = json.loads(stripped)
        if isinstance(data, dict):
            return data
    except ValueError:
        pass
    # 複数行出力の場合は末尾側から JSON オブジェクト行を探す
    for line in reversed(stripped.splitlines()):
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            data = json.loads(line)
            if isinstance(data, dict):
                return data
        except ValueError:
            continue
    return None


def _summarize_audit(
    report: dict[str, Any],
    exit_code: int,
    report_path: Path,
    html_path: Path,
) -> dict[str, Any]:
    raw_checks = report.get("checks")
    checks = raw_checks if isinstance(raw_checks, list) else []
    pass_count = 0
    failed_checks: list[dict[str, Any]] = []
    for item in checks:
        if not isinstance(item, dict):
            continue
        status = item.get("status")
        if status == "pass":
            pass_count += 1
        elif status == "fail":
            entry: dict[str, Any] = {
                "code": str(item.get("code", "")),
                "message": str(item.get("message", "")),
            }
            if "ranges" in item:
                entry["ranges"] = item["ranges"]
            failed_checks.append(entry)
    fail_count = len(failed_checks)
    resolved_exit = int(report["exitCode"]) if isinstance(report.get("exitCode"), int) and not isinstance(report.get("exitCode"), bool) else exit_code
    if isinstance(report.get("ok"), bool):
        ok = report["ok"] and resolved_exit == 0
    else:
        ok = resolved_exit == 0 and fail_count == 0
    return {
        "ok": ok,
        "exitCode": resolved_exit,
        "passCount": pass_count,
        "failCount": fail_count,
        "failedChecks": failed_checks,
        "reportPath": str(report_path),
        "htmlPath": str(html_path),
    }


def _extract_error_message(
    *,
    last_cli_error: str | None,
    stderr_lines: deque[str],
    default_message: str,
) -> str:
    if last_cli_error:
        return last_cli_error
    if stderr_lines:
        tail = " | ".join(line for line in stderr_lines if line)
        if tail:
            return tail[-500:]
    return default_message


class ExportJobManager:
    """Studio の単一ワーカースレッドを塞がずに MP4 書き出しと master-check を実行する。"""

    MAX_JOBS = 20
    ACTIVE_STATUSES = frozenset({"running", "auditing"})
    TERMINATE_TIMEOUT_SECONDS = 3.0
    STREAM_LIMIT = 4 * 1024 * 1024

    def __init__(
        self,
        *,
        cli_path: Path | str | None = None,
        python_exe: str | None = None,
        on_update: Callable[[dict[str, Any]], Any] | None = None,
        terminate_timeout: float | None = None,
    ) -> None:
        self.cli_path = (
            Path(cli_path) if cli_path is not None else Path(__file__).with_name("cli.py")
        )
        self.python_exe = str(python_exe) if python_exe is not None else sys.executable
        self.on_update = on_update
        self._terminate_timeout = (
            self.TERMINATE_TIMEOUT_SECONDS
            if terminate_timeout is None
            else float(terminate_timeout)
        )
        self._jobs: dict[str, dict[str, Any]] = {}
        self._active_job_id: str | None = None
        self._active_task: asyncio.Task[None] | None = None
        self._active_proc: asyncio.subprocess.Process | None = None
        self._cancel_requested: set[str] = set()
        self._temp_files: dict[str, list[Path]] = {}
        self._closed = False

    def list_jobs(self) -> list[dict[str, Any]]:
        """最新順で最大 MAX_JOBS 件のジョブ一覧を返す。"""
        return [copy.deepcopy(job) for job in reversed(self._jobs.values())]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """指定 ID のジョブスナップショットを返す。見つからなければ None。"""
        job = self._jobs.get(job_id)
        return copy.deepcopy(job) if job is not None else None

    def start(
        self,
        *,
        scene_path: Path,
        scene_bytes: bytes,
        generation: int,
        bakes: Path | None = None,
        cache_path: Path | None = None,
        profile: str | None = None,
        out_path: Path | None = None,
        run_master_check: bool = True,
        has_audio: bool = True,
        chunk_frames: int = 30,
    ) -> dict[str, Any]:
        """スナップショットを固定し、バックグラウンドで書き出しジョブを開始する。"""
        if self._closed:
            raise RuntimeError("ExportJobManager はすでに終了しています")
        if self._active_job_id is not None:
            raise RuntimeError("別の書き出しジョブが実行中です")

        loop = asyncio.get_running_loop()

        if not isinstance(scene_bytes, (bytes, bytearray)) or len(scene_bytes) == 0:
            raise ValueError("scene_bytes には空でないバイト列を指定してください")
        if not isinstance(generation, int) or isinstance(generation, bool):
            raise ValueError("generation には整数を指定してください")
        if (
            not isinstance(chunk_frames, int)
            or isinstance(chunk_frames, bool)
            or chunk_frames <= 0
        ):
            raise ValueError("chunk_frames には正の整数を指定してください")
        if profile is not None:
            if not isinstance(profile, str) or not profile.strip():
                raise ValueError("profile には空でない文字列を指定してください")
            if "/" in profile or "\\" in profile or "\x00" in profile:
                raise ValueError("profile にパス区切り文字は使用できません")

        resolved_scene = Path(scene_path).resolve()
        resolved_bakes = Path(bakes).resolve() if bakes is not None else None
        resolved_cache = Path(cache_path).resolve() if cache_path is not None else None

        job_id = secrets.token_hex(6)
        while job_id in self._jobs:
            job_id = secrets.token_hex(6)

        # 相対パス解決（モデル/モーション/音声）を維持するため、必ず scene_path.parent に配置する。
        snapshot_path = (resolved_scene.parent / f".studio-export-{job_id}.json").resolve()

        if out_path is None:
            exports_dir = resolved_scene.parent / ".studio" / "exports"
            stem = resolved_scene.stem
            if profile:
                safe_profile = _safe_filename_part(profile)
                filename = f"{stem}_{safe_profile}_{job_id}.mp4"
            else:
                filename = f"{stem}_{job_id}.mp4"
            resolved_out = (exports_dir / filename).resolve()
        else:
            resolved_out = Path(out_path).resolve()

        if resolved_out.suffix.lower() != ".mp4":
            raise ValueError("出力先には .mp4 ファイルを指定してください")
        if resolved_out.exists() and resolved_out.is_dir():
            raise ValueError("出力先にディレクトリは指定できません")

        manifest_path = resolved_out.with_suffix(".manifest.json")
        audit_json_path = resolved_out.with_suffix(".audit.json")
        audit_html_path = resolved_out.with_suffix(".audit.html")
        audit_config_path = (
            resolved_out.parent / f".studio-audit-config-{job_id}.json"
        ).resolve()

        protected = {resolved_scene, snapshot_path}
        if resolved_cache is not None:
            protected.add(resolved_cache)
        if resolved_bakes is not None:
            protected.add(resolved_bakes)

        outputs = {resolved_out, manifest_path, audit_json_path, audit_html_path}
        if protected & outputs:
            raise ValueError(
                "出力パスがシーン・スナップショット・キャッシュと重複しています"
            )

        resolved_out.parent.mkdir(parents=True, exist_ok=True)
        with open(snapshot_path, "xb") as stream:
            stream.write(bytes(scene_bytes))

        self._temp_files[job_id] = [snapshot_path]

        now = _now()
        job: dict[str, Any] = {
            "id": job_id,
            "status": "running",
            "generation": generation,
            "scenePath": str(resolved_scene),
            "profile": profile,
            "outPath": str(resolved_out),
            "manifestPath": str(manifest_path),
            "runMasterCheck": bool(run_master_check),
            "hasAudio": bool(has_audio),
            "chunkFrames": chunk_frames,
            "percent": 0.0,
            "completed": 0,
            "frames": 0,
            "etaSeconds": None,
            "reusedFrames": 0,
            "elapsedSeconds": 0.0,
            "peakRssBytes": 0,
            "createdAt": now,
            "updatedAt": now,
            "finishedAt": None,
            "error": None,
            "render": None,
            "audit": None,
        }

        try:
            self._jobs[job_id] = job
            self._trim_history()
            self._active_job_id = job_id
            task = loop.create_task(
                self._run_job(
                    job_id=job_id,
                    snapshot_path=snapshot_path,
                    out_path=resolved_out,
                    manifest_path=manifest_path,
                    audit_json_path=audit_json_path,
                    audit_html_path=audit_html_path,
                    audit_config_path=audit_config_path,
                    bakes=resolved_bakes,
                    cache_path=resolved_cache,
                    profile=profile,
                    run_master_check=bool(run_master_check),
                    has_audio=bool(has_audio),
                    chunk_frames=chunk_frames,
                ),
                name=f"studio-export-{job_id}",
            )
            self._active_task = task
            task.add_done_callback(lambda _t, jid=job_id: self._cleanup_temp_files(jid))
        except BaseException:
            self._jobs.pop(job_id, None)
            if self._active_job_id == job_id:
                self._active_job_id = None
                self._active_task = None
            self._cleanup_temp_files(job_id)
            raise

        return copy.deepcopy(job)

    async def cancel(self, job_id: str) -> dict[str, Any]:
        """実行中のジョブを安全に中断し、スナップショットを含む後片付けを完了して返す。"""
        if job_id not in self._jobs:
            raise KeyError(job_id)

        job = self._jobs[job_id]
        if job["status"] not in self.ACTIVE_STATUSES:
            return copy.deepcopy(job)

        self._cancel_requested.add(job_id)

        if self._active_job_id == job_id:
            proc = self._active_proc
            if proc is not None and proc.returncode is None:
                await self._terminate_process(proc)
            task = self._active_task
            if task is not None and not task.done():
                with contextlib.suppress(asyncio.CancelledError):
                    await task

        return copy.deepcopy(self._jobs[job_id])

    async def close(self) -> None:
        """稼働中のジョブがあれば中断・回収し、一時ファイルをすべて削除する。"""
        self._closed = True
        active_id = self._active_job_id
        if active_id is not None and active_id in self._jobs:
            await self.cancel(active_id)
        task = self._active_task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        for jid in list(self._temp_files):
            self._cleanup_temp_files(jid)

    def _trim_history(self) -> None:
        while len(self._jobs) > self.MAX_JOBS:
            oldest = next(iter(self._jobs))
            if oldest == self._active_job_id:
                break
            self._jobs.pop(oldest, None)

    def _cleanup_temp_files(self, job_id: str) -> None:
        paths = self._temp_files.pop(job_id, [])
        for path in paths:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)

    async def _notify(self, job: dict[str, Any]) -> None:
        if self.on_update is None:
            return
        snapshot = copy.deepcopy(job)
        try:
            result = self.on_update(snapshot)
            if inspect.isawaitable(result):
                await result
        except Exception:
            pass

    async def _terminate_process(self, proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        self._signal_process(proc, signal.SIGTERM)
        try:
            await asyncio.wait_for(proc.wait(), timeout=self._terminate_timeout)
        except asyncio.TimeoutError:
            if proc.returncode is None:
                self._signal_process(proc, signal.SIGKILL)
                with contextlib.suppress(ProcessLookupError):
                    await proc.wait()

    @staticmethod
    def _signal_process(proc: asyncio.subprocess.Process, sig: signal.Signals) -> None:
        if proc.returncode is not None:
            return
        if os.name == "posix" and proc.pid is not None:
            try:
                os.killpg(proc.pid, sig)
                return
            except ProcessLookupError:
                return
            except PermissionError:
                pass
            except OSError:
                pass
        with contextlib.suppress(ProcessLookupError):
            if sig == signal.SIGKILL:
                proc.kill()
            else:
                proc.terminate()

    async def _spawn(self, cmd: list[str]) -> asyncio.subprocess.Process:
        kwargs: dict[str, Any] = {
            "stdin": asyncio.subprocess.DEVNULL,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "limit": self.STREAM_LIMIT,
        }
        if os.name == "posix":
            kwargs["start_new_session"] = True
        return await asyncio.create_subprocess_exec(*cmd, **kwargs)

    def _build_render_cmd(
        self,
        *,
        snapshot_path: Path,
        out_path: Path,
        manifest_path: Path,
        chunk_frames: int,
        profile: str | None,
        bakes: Path | None,
        cache_path: Path | None,
    ) -> list[str]:
        cmd = [
            self.python_exe,
            str(self.cli_path),
            "render",
            str(snapshot_path),
            "--out",
            str(out_path),
            "--manifest",
            str(manifest_path),
            "--progress",
            "--chunk-frames",
            str(chunk_frames),
            "--no-build",
        ]
        if profile:
            cmd.extend(["--profile", profile])
        if bakes is not None:
            cmd.extend(["--bakes", str(bakes)])
        if cache_path is not None:
            cmd.extend(["--cache", str(cache_path)])
        return cmd

    def _build_master_check_cmd(
        self,
        *,
        out_path: Path,
        audit_json_path: Path,
        audit_html_path: Path,
        snapshot_path: Path,
        manifest_path: Path,
        profile: str | None,
        bakes: Path | None,
        audit_config_path: Path | None,
    ) -> list[str]:
        cmd = [
            self.python_exe,
            str(self.cli_path),
            "--no-build",
            "master-check",
            str(out_path),
            "--out",
            str(audit_json_path),
            "--html",
            str(audit_html_path),
            "--scene",
            str(snapshot_path),
            "--manifest",
            str(manifest_path),
        ]
        if profile:
            cmd.extend(["--profile", profile])
        if bakes is not None:
            cmd.extend(["--bakes", str(bakes)])
        if audit_config_path is not None:
            cmd.extend(["--config", str(audit_config_path)])
        return cmd

    def _apply_progress_event(self, job: dict[str, Any], payload: dict[str, Any]) -> None:
        frames = payload.get("frames")
        if _is_finite_number(frames) and int(frames) >= 0:
            job["frames"] = int(frames)

        completed = payload.get("completed")
        if _is_finite_number(completed) and int(completed) >= 0:
            job["completed"] = int(completed)

        percent = payload.get("percent")
        if _is_finite_number(percent):
            job["percent"] = round(max(0.0, min(100.0, float(percent))), 2)
        elif job["frames"] > 0:
            job["percent"] = round(
                max(0.0, min(100.0, 100.0 * job["completed"] / job["frames"])), 2
            )

        if "etaSeconds" in payload:
            eta = payload["etaSeconds"]
            if eta is None:
                job["etaSeconds"] = None
            elif _is_finite_number(eta) and float(eta) >= 0.0:
                job["etaSeconds"] = round(float(eta), 3)

        reused = payload.get("reusedFrames")
        if _is_finite_number(reused) and int(reused) >= 0:
            job["reusedFrames"] = int(reused)

        elapsed = payload.get("elapsedSeconds")
        if _is_finite_number(elapsed) and float(elapsed) >= 0.0:
            job["elapsedSeconds"] = round(float(elapsed), 3)

        peak = payload.get("peakRssBytes")
        if _is_finite_number(peak) and int(peak) >= 0:
            job["peakRssBytes"] = int(peak)

        job["updatedAt"] = _now()

    async def _run_render_stage(
        self,
        *,
        job_id: str,
        job: dict[str, Any],
        cmd: list[str],
    ) -> dict[str, Any] | None:
        if job_id in self._cancel_requested:
            raise _JobCancelled()

        proc = await self._spawn(cmd)
        self._active_proc = proc
        if job_id in self._cancel_requested:
            await self._terminate_process(proc)
            raise _JobCancelled()

        stderr_lines: deque[str] = deque(maxlen=20)
        last_cli_error: str | None = None

        async def drain_stderr() -> None:
            nonlocal last_cli_error
            assert proc.stderr is not None
            while True:
                raw_line = await proc.stderr.readline()
                if not raw_line:
                    break
                text = raw_line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                parsed = None
                if text.startswith("{"):
                    with contextlib.suppress(ValueError):
                        candidate = json.loads(text)
                        if isinstance(candidate, dict):
                            parsed = candidate
                if parsed is not None and parsed.get("event") == "progress":
                    self._apply_progress_event(job, parsed)
                    await self._notify(job)
                else:
                    if (
                        parsed is not None
                        and parsed.get("ok") is False
                        and isinstance(parsed.get("error"), str)
                    ):
                        last_cli_error = parsed["error"]
                    stderr_lines.append(text)

        async def drain_stdout() -> bytes:
            assert proc.stdout is not None
            return await proc.stdout.read()

        _, stdout_bytes = await asyncio.gather(drain_stderr(), drain_stdout())
        rc = await proc.wait()
        self._active_proc = None

        if job_id in self._cancel_requested:
            raise _JobCancelled()

        if rc != 0:
            raise RuntimeError(
                _extract_error_message(
                    last_cli_error=last_cli_error,
                    stderr_lines=stderr_lines,
                    default_message=f"書き出しプロセスが終了コード {rc} で失敗しました",
                )
            )

        stdout_text = stdout_bytes.decode("utf-8", errors="replace")
        return _parse_json_object(stdout_text)

    async def _run_audit_stage(
        self,
        *,
        job_id: str,
        cmd: list[str],
        audit_json_path: Path,
        audit_html_path: Path,
    ) -> dict[str, Any]:
        if job_id in self._cancel_requested:
            raise _JobCancelled()

        proc = await self._spawn(cmd)
        self._active_proc = proc
        if job_id in self._cancel_requested:
            await self._terminate_process(proc)
            raise _JobCancelled()

        assert proc.stdout is not None and proc.stderr is not None
        stdout_bytes, stderr_bytes = await asyncio.gather(
            proc.stdout.read(), proc.stderr.read()
        )
        rc = await proc.wait()
        self._active_proc = None

        if job_id in self._cancel_requested:
            raise _JobCancelled()

        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        stderr_lines: deque[str] = deque(stderr_text.splitlines()[-20:], maxlen=20)
        parsed_err = _parse_json_object(stderr_text)
        last_cli_error = (
            parsed_err["error"]
            if parsed_err is not None
            and parsed_err.get("ok") is False
            and isinstance(parsed_err.get("error"), str)
            else None
        )

        # master-check は全合格で 0、品質不備検出で 3 を返し、どちらも有効な JSON レポートを出す。
        if rc not in (0, 3):
            raise RuntimeError(
                _extract_error_message(
                    last_cli_error=last_cli_error,
                    stderr_lines=stderr_lines,
                    default_message=f"master-check が終了コード {rc} で失敗しました",
                )
            )

        report: dict[str, Any] | None = None
        if audit_json_path.exists():
            try:
                loaded = json.loads(audit_json_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    report = loaded
            except (OSError, ValueError):
                report = None
        if report is None:
            report = _parse_json_object(stdout_bytes.decode("utf-8", errors="replace"))
        if report is None:
            raise RuntimeError("master-check の監査レポート JSON を読み取れませんでした")

        return _summarize_audit(report, rc, audit_json_path, audit_html_path)

    def _mark_terminal(
        self, job: dict[str, Any], *, status: str, error: str | None
    ) -> None:
        now = _now()
        job["status"] = status
        job["error"] = error
        job["updatedAt"] = now
        job["finishedAt"] = now

    async def _run_job(
        self,
        *,
        job_id: str,
        snapshot_path: Path,
        out_path: Path,
        manifest_path: Path,
        audit_json_path: Path,
        audit_html_path: Path,
        audit_config_path: Path,
        bakes: Path | None,
        cache_path: Path | None,
        profile: str | None,
        run_master_check: bool,
        has_audio: bool,
        chunk_frames: int,
    ) -> None:
        job = self._jobs[job_id]
        try:
            if job_id in self._cancel_requested:
                raise _JobCancelled()

            await self._notify(job)

            render_cmd = self._build_render_cmd(
                snapshot_path=snapshot_path,
                out_path=out_path,
                manifest_path=manifest_path,
                chunk_frames=chunk_frames,
                profile=profile,
                bakes=bakes,
                cache_path=cache_path,
            )
            render_report = await self._run_render_stage(
                job_id=job_id, job=job, cmd=render_cmd
            )
            if render_report is not None:
                job["render"] = render_report
                if _is_finite_number(render_report.get("frames")):
                    job["frames"] = int(render_report["frames"])
                if _is_finite_number(render_report.get("reusedFrames")):
                    job["reusedFrames"] = int(render_report["reusedFrames"])
                if _is_finite_number(render_report.get("peakRssBytes")):
                    job["peakRssBytes"] = int(render_report["peakRssBytes"])
                if _is_finite_number(render_report.get("elapsedSeconds")):
                    job["elapsedSeconds"] = round(
                        float(render_report["elapsedSeconds"]), 3
                    )

            if run_master_check:
                if job_id in self._cancel_requested:
                    raise _JobCancelled()

                job["status"] = "auditing"
                job["updatedAt"] = _now()
                await self._notify(job)

                config_arg: Path | None = None
                if not has_audio:
                    with open(audit_config_path, "xb") as stream:
                        stream.write(
                            (
                                json.dumps({"requireAudio": False}, ensure_ascii=False)
                                + "\n"
                            ).encode("utf-8")
                        )
                    self._temp_files.setdefault(job_id, []).append(audit_config_path)
                    config_arg = audit_config_path

                audit_cmd = self._build_master_check_cmd(
                    out_path=out_path,
                    audit_json_path=audit_json_path,
                    audit_html_path=audit_html_path,
                    snapshot_path=snapshot_path,
                    manifest_path=manifest_path,
                    profile=profile,
                    bakes=bakes,
                    audit_config_path=config_arg,
                )
                job["audit"] = await self._run_audit_stage(
                    job_id=job_id,
                    cmd=audit_cmd,
                    audit_json_path=audit_json_path,
                    audit_html_path=audit_html_path,
                )

            if job_id in self._cancel_requested:
                raise _JobCancelled()

            job["percent"] = 100.0
            if job["frames"] > 0:
                job["completed"] = job["frames"]
            job["etaSeconds"] = 0.0
            self._mark_terminal(job, status="done", error=None)
            await self._notify(job)
        except _JobCancelled:
            self._mark_terminal(job, status="cancelled", error=None)
            await self._notify(job)
        except asyncio.CancelledError:
            if self._active_proc is not None and self._active_proc.returncode is None:
                await self._terminate_process(self._active_proc)
            self._mark_terminal(job, status="cancelled", error=None)
            await self._notify(job)
            raise
        except Exception as exc:
            self._mark_terminal(job, status="failed", error=str(exc))
            await self._notify(job)
        finally:
            self._cleanup_temp_files(job_id)
            if self._active_job_id == job_id:
                self._active_job_id = None
                self._active_task = None
                self._active_proc = None
            self._cancel_requested.discard(job_id)
