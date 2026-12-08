"""Unit and end-to-end tests for the standalone zero-dependency studio_mcp server."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from aiohttp import web
from aiohttp.test_utils import TestServer

import studio_mcp


def _spawn_dead_pid() -> int:
    """Return a PID guaranteed to have exited."""
    proc = subprocess.Popen(
        [sys.executable, "-c", "pass"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    proc.wait(timeout=10)
    return proc.pid


def _write_lock(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class TestLoopbackValidation(unittest.TestCase):
    def test_valid_loopback_urls(self) -> None:
        valid = [
            "http://127.0.0.1:8765",
            "http://127.0.0.1:8765/",
            "http://localhost:8080",
            "http://localhost:8080/",
            "http://LOCALHOST:1",
            "http://127.0.0.1:65535",
        ]
        for url in valid:
            with self.subTest(url=url):
                self.assertTrue(studio_mcp.is_loopback_url(url))

    def test_rejects_non_loopback_and_malformed_urls(self) -> None:
        invalid = [
            "",
            None,
            12345,
            "http://example.com",
            "http://example.com:8765",
            "https://127.0.0.1:8765",
            "https://localhost:8765",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "http://127.0.0.1",
            "http://localhost",
            "http://127.0.0.1:0",
            "http://127.0.0.1:65536",
            "http://127.0.0.1:abc",
            "http://[::1]:8765",
            "http://0.0.0.0:8765",
            "http://127.0.0.2:8765",
            "http://127.0.0.1:8765/api/meta",
            "http://127.0.0.1:8765?x=1",
            "http://127.0.0.1:8765#frag",
            "http://user@127.0.0.1:8765",
            "http://127.0.0.1@example.com:8765",
            " http://127.0.0.1:8765",
            "http://127.0.0.1:8765\n",
        ]
        for url in invalid:
            with self.subTest(url=url):
                self.assertFalse(studio_mcp.is_loopback_url(url))

    def test_client_and_resolve_reject_non_loopback(self) -> None:
        with self.assertRaises(ValueError):
            studio_mcp.StudioClient("http://example.com:8765", token="abc")
        with self.assertRaises(ValueError):
            studio_mcp.resolve_studio(url="file:///tmp/scene.json")
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                studio_mcp.main(["--url", "http://example.com:8765"])
        self.assertNotEqual(ctx.exception.code, 0)


class TestDiscoverStudios(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.live_pid = os.getpid()

    def test_valid_stale_invalid_and_newest_first(self) -> None:
        dead_pid = _spawn_dead_pid()

        # Older valid studio
        _write_lock(
            self.root / "proj_old" / ".cpu-render" / "studio.lock.json",
            {
                "pid": self.live_pid,
                "url": "http://127.0.0.1:8101/",
                "token": "tok-old",
                "scene": "old.json",
                "startedAt": "2026-12-07T08:00:00Z",
            },
        )
        # Newer valid studio
        _write_lock(
            self.root / "proj_new" / ".cpu-render" / "studio.lock.json",
            {
                "pid": self.live_pid,
                "url": "http://localhost:8102",
                "token": "tok-new",
                "scene": "new.json",
                "startedAt": "2026-12-07T09:30:00Z",
            },
        )
        # Stale / dead PID
        _write_lock(
            self.root / "proj_dead" / ".cpu-render" / "studio.lock.json",
            {
                "pid": dead_pid,
                "url": "http://127.0.0.1:8103",
                "token": "tok-dead",
                "scene": "dead.json",
                "startedAt": "2026-12-07T10:00:00Z",
            },
        )
        # Non-loopback URL (must be ignored)
        _write_lock(
            self.root / "proj_remote" / ".cpu-render" / "studio.lock.json",
            {
                "pid": self.live_pid,
                "url": "http://example.com:8104",
                "token": "tok-remote",
                "scene": "remote.json",
                "startedAt": "2026-12-07T11:00:00Z",
            },
        )
        # Corrupted JSON (must not crash)
        _write_lock(
            self.root / "proj_badjson" / ".cpu-render" / "studio.lock.json",
            "{not valid json!!!",
        )
        # Non-object JSON (must not crash)
        _write_lock(
            self.root / "proj_listjson" / ".cpu-render" / "studio.lock.json",
            [1, 2, 3],
        )

        found = studio_mcp.discover_studios(search_dirs=[self.root])
        self.assertEqual(len(found), 2)
        self.assertEqual(found[0]["url"], "http://localhost:8102")
        self.assertEqual(found[0]["token"], "tok-new")
        self.assertEqual(found[0]["scene"], "new.json")
        self.assertEqual(found[1]["url"], "http://127.0.0.1:8101")
        self.assertEqual(found[1]["token"], "tok-old")

    def test_depth_bounds_for_children_and_parents(self) -> None:
        # Depth 3 child -> should be found
        _write_lock(
            self.root / "a" / "b" / "c" / ".cpu-render" / "studio.lock.json",
            {
                "pid": self.live_pid,
                "url": "http://127.0.0.1:8203",
                "token": "tok-d3",
                "scene": "d3.json",
                "startedAt": "2026-12-07T09:00:00Z",
            },
        )
        # Depth 4 child -> beyond MAX_SCAN_DEPTH=3, should NOT be found from root
        _write_lock(
            self.root / "a" / "b" / "c" / "d" / ".cpu-render" / "studio.lock.json",
            {
                "pid": self.live_pid,
                "url": "http://127.0.0.1:8204",
                "token": "tok-d4",
                "scene": "d4.json",
                "startedAt": "2026-12-07T09:05:00Z",
            },
        )

        from_root = studio_mcp.discover_studios(search_dirs=[self.root])
        self.assertEqual([s["url"] for s in from_root], ["http://127.0.0.1:8203"])

        # Parent scan up to depth 3: lock at root, search from root/p1/p2/p3
        _write_lock(
            self.root / ".cpu-render" / "studio.lock.json",
            {
                "pid": self.live_pid,
                "url": "http://127.0.0.1:8200",
                "token": "tok-parent",
                "scene": "parent.json",
                "startedAt": "2026-12-07T09:10:00Z",
            },
        )
        nested = self.root / "p1" / "p2" / "p3"
        nested.mkdir(parents=True, exist_ok=True)
        from_nested = studio_mcp.discover_studios(search_dirs=[nested])
        self.assertEqual([s["url"] for s in from_nested], ["http://127.0.0.1:8200"])

    def test_explicit_lock_file_and_env_var(self) -> None:
        lock_path = _write_lock(
            self.root / "custom.lock.json",
            {
                "pid": self.live_pid,
                "url": "http://127.0.0.1:8300",
                "token": "tok-custom",
                "scene": "custom.json",
                "startedAt": "2026-12-07T09:40:00Z",
            },
        )

        explicit = studio_mcp.discover_studios(lock_file=lock_path)
        self.assertEqual(len(explicit), 1)
        self.assertEqual(explicit[0]["token"], "tok-custom")

        old_env = os.environ.get(studio_mcp.LOCK_ENV_VAR)
        os.environ[studio_mcp.LOCK_ENV_VAR] = str(lock_path)
        try:
            via_env = studio_mcp.discover_studios()
            self.assertTrue(any(s["url"] == "http://127.0.0.1:8300" for s in via_env))
        finally:
            if old_env is None:
                os.environ.pop(studio_mcp.LOCK_ENV_VAR, None)
            else:
                os.environ[studio_mcp.LOCK_ENV_VAR] = old_env


class _MockStudioBackend:
    """Minimal aiohttp app mirroring cpu-render Studio HTTP API contracts."""

    def __init__(self, token: str = "secret-studio-token") -> None:
        self.token = token
        self.generation = 4
        self.active_proposal: dict | None = None
        self.requests: list[dict] = []
        self.notes = [
            {"id": "n1", "frame": 12, "text": "Adjust rim light", "status": "open"},
            {"id": "n2", "frame": 24, "text": "Fix face crop", "status": "proposed"},
            {"id": "n3", "frame": 30, "text": "Old note", "status": "resolved"},
        ]

    def build_app(self) -> web.Application:
        @web.middleware
        async def auth_and_log(request: web.Request, handler):
            body_text = await request.text() if request.can_read_body else ""
            body_json = json.loads(body_text) if body_text.strip() else None
            self.requests.append(
                {
                    "method": request.method,
                    "path": request.path,
                    "query": dict(request.query),
                    "body": body_json,
                    "token": request.headers.get("X-Studio-Token"),
                }
            )
            if request.method != "GET" and request.headers.get("X-Studio-Token") != self.token:
                return web.json_response({"ok": False, "error": "missing/invalid token"}, status=403)
            return await handler(request)

        app = web.Application(middlewares=[auth_and_log])
        app.router.add_get("/api/meta", self.meta)
        app.router.add_get("/api/context", self.context_get)
        app.router.add_post("/api/context/export", self.context_export)
        app.router.add_get("/api/notes", self.notes_get)
        app.router.add_post("/api/proposal", self.proposal_apply)
        app.router.add_post("/api/proposal/decide", self.proposal_decide)
        app.router.add_get("/api/check", self.check_get)
        app.router.add_post("/api/camera/fit-face", self.fit_face)
        app.router.add_post("/api/look/try", self.look_try)
        return app

    async def meta(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "generation": self.generation,
                "sceneName": "stage.json",
                "scenePath": "/tmp/stage.json",
                "token": self.token,
                "proposal": self.active_proposal,
            }
        )

    async def context_get(self, request: web.Request) -> web.Response:
        q = request.query
        return web.json_response(
            {
                "ok": True,
                "mode": "get",
                "generation": self.generation,
                "frame": int(q.get("frame", "0")),
                "in": int(q["in"]) if "in" in q else None,
                "out": int(q["out"]) if "out" in q else None,
                "note": q.get("note"),
                "pngPath": None,
            }
        )

    async def context_export(self, request: web.Request) -> web.Response:
        raw = await request.text()
        data = json.loads(raw) if raw.strip() else {}
        return web.json_response(
            {
                "ok": True,
                "mode": "export",
                "generation": self.generation,
                "frame": int(data.get("frame", 0)),
                "in": data.get("in"),
                "out": data.get("out"),
                "note": data.get("note"),
                "pngPath": "/tmp/exported-frame.png",
            }
        )

    async def notes_get(self, request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "path": "/tmp/stage.notes.json", "notes": self.notes})

    async def proposal_apply(self, request: web.Request) -> web.Response:
        data = await request.json()
        req_gen = data.get("generation", data.get("base_generation"))
        if req_gen != self.generation:
            return web.Response(
                text=f"generation mismatch: got {req_gen}, current {self.generation}",
                status=409,
            )
        if self.active_proposal is not None:
            return web.Response(text="active proposal already exists", status=409)
        self.generation += 1
        self.active_proposal = {
            "title": data.get("title"),
            "noteIds": data.get("noteIds", []),
            "focusFrame": data.get("focusFrame"),
            "autoPin": data.get("autoPin", True),
            "generation": self.generation,
            "patchCount": len(data.get("patch", [])),
        }
        return web.json_response(
            {
                "ok": True,
                "generation": self.generation,
                "proposal": self.active_proposal,
                "patch": data.get("patch"),
            }
        )

    async def proposal_decide(self, request: web.Request) -> web.Response:
        data = await request.json()
        if data.get("generation") != self.generation:
            return web.Response(text="generation mismatch", status=409)
        if self.active_proposal is None:
            return web.Response(text="no active proposal", status=409)
        decision = data.get("decision")
        self.active_proposal = None
        if decision == "reject":
            self.generation += 1
        return web.json_response(
            {"ok": True, "decision": decision, "generation": self.generation}
        )

    async def check_get(self, request: web.Request) -> web.Response:
        q = request.query
        if q.get("scan") in ("1", "true", "yes"):
            return web.json_response({"ok": True, "scan": True, "issues": []})
        return web.json_response({"ok": True, "scan": False, "frame": int(q.get("frame", "0")), "issues": []})

    async def fit_face(self, request: web.Request) -> web.Response:
        data = await request.json()
        if data.get("generation") != self.generation:
            return web.Response(text="generation mismatch", status=409)
        self.generation += 1
        self.active_proposal = {"kind": "fit_face", "generation": self.generation}
        return web.json_response(
            {
                "ok": True,
                "generation": self.generation,
                "frame": data.get("frame"),
                "margin": data.get("margin"),
                "proposal": self.active_proposal,
            }
        )

    async def look_try(self, request: web.Request) -> web.Response:
        data = await request.json()
        if data.get("generation") != self.generation:
            return web.Response(text="generation mismatch", status=409)
        self.generation += 1
        self.active_proposal = {"kind": "look", "name": data.get("name"), "generation": self.generation}
        return web.json_response(
            {
                "ok": True,
                "generation": self.generation,
                "name": data.get("name"),
                "proposal": self.active_proposal,
            }
        )


class TestServeStdioEndToEnd(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

        self.backend = _MockStudioBackend(token="tok-live-12345")
        self.server = TestServer(self.backend.build_app(), host="127.0.0.1")
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)

        self.base_url = f"http://127.0.0.1:{self.server.port}"
        self.lock_path = _write_lock(
            self.root / ".cpu-render" / "studio.lock.json",
            {
                "pid": os.getpid(),
                "url": self.base_url,
                "token": self.backend.token,
                "scene": "/tmp/stage.json",
                "startedAt": "2026-12-07T09:43:13Z",
            },
        )

    async def _run_mcp_session(
        self,
        messages: list[str | dict],
        *,
        default_url: str | None = None,
        default_lock: str | None = None,
    ) -> list[dict]:
        lines = [
            m if isinstance(m, str) else json.dumps(m)
            for m in messages
        ]
        stdin = io.StringIO("\n".join(lines) + "\n")
        stdout = io.StringIO()
        await asyncio.to_thread(
            studio_mcp.serve_stdio,
            stdin,
            stdout,
            default_url,
            default_lock,
        )
        raw_lines = [ln for ln in stdout.getvalue().splitlines() if ln.strip()]
        return [json.loads(ln) for ln in raw_lines]

    async def test_resolve_studio_prefers_lock_token_and_falls_back_for_explicit_url(self) -> None:
        # 1) Via lock file: must NOT hit /api/meta
        self.backend.requests.clear()
        info = await asyncio.to_thread(studio_mcp.resolve_studio, None, self.lock_path)
        self.assertEqual(info["url"], self.base_url)
        self.assertEqual(info["token"], self.backend.token)
        self.assertEqual(info["scene"], "/tmp/stage.json")
        self.assertEqual(self.backend.requests, [])

        # 2) Explicit loopback URL with no matching lock file: queries GET /api/meta
        empty_lock = self.root / "nonexistent.lock.json"
        info_meta = await asyncio.to_thread(
            studio_mcp.resolve_studio, self.base_url, empty_lock
        )
        self.assertEqual(info_meta["url"], self.base_url)
        self.assertEqual(info_meta["token"], self.backend.token)
        self.assertEqual(len(self.backend.requests), 1)
        self.assertEqual(self.backend.requests[0]["method"], "GET")
        self.assertEqual(self.backend.requests[0]["path"], "/api/meta")

    async def test_full_stdio_protocol_and_tool_workflow(self) -> None:
        messages: list[dict] = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05"},
            },
            # Notification: must produce NO response
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "studio_discover", "arguments": {}},
            },
            # Context with export_png=True (default) -> POST /api/context/export
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "studio_get_context",
                    "arguments": {"frame": 12, "in_frame": 10, "out_frame": 20, "note_id": "n1"},
                },
            },
            # Context with export_png=False -> GET /api/context
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "studio_get_context",
                    "arguments": {"frame": 12, "export_png": False},
                },
            },
            # List notes filtered by status
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "studio_list_notes",
                    "arguments": {"status": "open"},
                },
            },
            # Propose patch with STALE base_generation=1 (server is at 4) -> must NOT override, must 409!
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "studio_propose_patch",
                    "arguments": {
                        "title": "Stale patch",
                        "patch": [{"op": "replace", "path": "/light/diffuse", "value": 1.2}],
                        "base_generation": 1,
                    },
                },
            },
            # Propose patch with matching base_generation=4 -> succeeds, gen becomes 5
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "studio_propose_patch",
                    "arguments": {
                        "title": "Boost rim light",
                        "patch": [{"op": "replace", "path": "/light/diffuse", "value": 1.3}],
                        "base_generation": 4,
                        "note_ids": ["n1"],
                        "frame": 12,
                        "auto_pin": True,
                    },
                },
            },
            # Decide proposal -> accept (explicit generation=5)
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "studio_decide_proposal",
                    "arguments": {"decision": "accept", "generation": 5},
                },
            },
            # Check quality (single frame and scan)
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "studio_check_quality", "arguments": {"frame": 12}},
            },
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "studio_check_quality", "arguments": {"scan": True}},
            },
            # Fit face -> creates proposal (gen becomes 6), then reject without explicit generation
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {"name": "studio_fit_face", "arguments": {"frame": 8, "margin": 0.16}},
            },
            {
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {"name": "studio_decide_proposal", "arguments": {"decision": "reject"}},
            },
            # Try look
            {
                "jsonrpc": "2.0",
                "id": 15,
                "method": "tools/call",
                "params": {"name": "studio_try_look", "arguments": {"name": "cyber_neon"}},
            },
        ]

        responses = await self._run_mcp_session(
            messages, default_lock=str(self.lock_path)
        )
        # 15 requests + 1 notification -> exactly 15 responses
        self.assertEqual(len(responses), 15)
        by_id = {r["id"]: r for r in responses}

        # 1: initialize
        init_res = by_id[1]["result"]
        self.assertEqual(init_res["protocolVersion"], "2024-11-05")
        self.assertIn("tools", init_res["capabilities"])
        self.assertEqual(init_res["serverInfo"]["name"], "cpu-render-studio")

        # 2: ping
        self.assertEqual(by_id[2]["result"], {})

        # 3: tools/list
        tool_names = [t["name"] for t in by_id[3]["result"]["tools"]]
        self.assertEqual(
            tool_names,
            [
                "studio_discover",
                "studio_get_context",
                "studio_list_notes",
                "studio_propose_patch",
                "studio_decide_proposal",
                "studio_check_quality",
                "studio_fit_face",
                "studio_try_look",
                "propose_face_auto",
                "propose_fx_drop",
                "get_qa_heatmap",
                "generate_takes",
                "try_take",
            ],
        )

        # 4: studio_discover (must not leak secret token)
        disc_payload = json.loads(by_id[4]["result"]["content"][0]["text"])
        self.assertFalse(by_id[4]["result"]["isError"])
        self.assertEqual(disc_payload["count"], 1)
        self.assertEqual(disc_payload["studios"][0]["url"], self.base_url)
        self.assertNotIn("token", disc_payload["studios"][0])

        # 5: studio_get_context (export_png=True -> POST /api/context/export)
        ctx_exp = json.loads(by_id[5]["result"]["content"][0]["text"])
        self.assertEqual(ctx_exp["mode"], "export")
        self.assertEqual(ctx_exp["frame"], 12)
        self.assertEqual(ctx_exp["in"], 10)
        self.assertEqual(ctx_exp["out"], 20)
        self.assertEqual(ctx_exp["note"], "n1")
        self.assertEqual(ctx_exp["pngPath"], "/tmp/exported-frame.png")

        # 6: studio_get_context (export_png=False -> GET /api/context)
        ctx_get = json.loads(by_id[6]["result"]["content"][0]["text"])
        self.assertEqual(ctx_get["mode"], "get")
        self.assertEqual(ctx_get["frame"], 12)
        self.assertIsNone(ctx_get["pngPath"])

        # 7: studio_list_notes (status=open)
        notes_res = json.loads(by_id[7]["result"]["content"][0]["text"])
        self.assertEqual([n["id"] for n in notes_res["notes"]], ["n1"])

        # 8: studio_propose_patch with stale base_generation=1 -> strictly sent, 409 error
        stale_res = by_id[8]["result"]
        self.assertTrue(stale_res["isError"])
        stale_err = json.loads(stale_res["content"][0]["text"])
        self.assertEqual(stale_err["status"], 409)
        proposal_reqs = [r for r in self.backend.requests if r["path"] == "/api/proposal"]
        self.assertEqual(proposal_reqs[0]["body"]["base_generation"], 1)
        self.assertEqual(proposal_reqs[0]["body"]["generation"], 1)
        self.assertEqual(proposal_reqs[0]["token"], self.backend.token)

        # 9: studio_propose_patch with base_generation=4 -> accepted
        prop_res = json.loads(by_id[9]["result"]["content"][0]["text"])
        self.assertFalse(by_id[9]["result"]["isError"])
        self.assertTrue(prop_res["ok"])
        self.assertEqual(prop_res["generation"], 5)
        self.assertEqual(proposal_reqs[1]["body"]["noteIds"], ["n1"])
        self.assertEqual(proposal_reqs[1]["body"]["focusFrame"], 12)
        self.assertTrue(proposal_reqs[1]["body"]["autoPin"])

        # 10: studio_decide_proposal (accept)
        dec_res = json.loads(by_id[10]["result"]["content"][0]["text"])
        self.assertEqual(dec_res["decision"], "accept")
        self.assertEqual(dec_res["generation"], 5)

        # 11 & 12: studio_check_quality
        chk_frame = json.loads(by_id[11]["result"]["content"][0]["text"])
        self.assertFalse(chk_frame["scan"])
        self.assertEqual(chk_frame["frame"], 12)
        chk_scan = json.loads(by_id[12]["result"]["content"][0]["text"])
        self.assertTrue(chk_scan["scan"])

        # 13 & 14: studio_fit_face + reject without explicit generation
        fit_res = json.loads(by_id[13]["result"]["content"][0]["text"])
        self.assertEqual(fit_res["frame"], 8)
        self.assertAlmostEqual(fit_res["margin"], 0.16)
        rej_res = json.loads(by_id[14]["result"]["content"][0]["text"])
        self.assertEqual(rej_res["decision"], "reject")

        # 15: studio_try_look
        look_res = json.loads(by_id[15]["result"]["content"][0]["text"])
        self.assertEqual(look_res["name"], "cyber_neon")

        # Verify HTTP methods used for context calls
        ctx_reqs = [r for r in self.backend.requests if r["path"].startswith("/api/context")]
        self.assertEqual(
            [(r["method"], r["path"]) for r in ctx_reqs],
            [("POST", "/api/context/export"), ("GET", "/api/context")],
        )

    async def test_jsonrpc_protocol_errors(self) -> None:
        responses = await self._run_mcp_session(
            [
                "{broken json",
                {"jsonrpc": "2.0", "id": 10, "method": "unknown/method"},
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {"name": "does_not_exist", "arguments": {}},
                },
            ]
        )
        self.assertEqual(len(responses), 3)
        self.assertEqual(responses[0]["error"]["code"], -32700)
        self.assertEqual(responses[1]["error"]["code"], -32601)
        self.assertEqual(responses[2]["error"]["code"], -32602)


if __name__ == "__main__":
    unittest.main()
