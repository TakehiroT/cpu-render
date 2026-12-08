#!/usr/bin/env python3
"""Standalone zero-dependency MCP (JSON-RPC 2.0 over stdio) server for cpu-render Studio.

Exposes the local running cpu-render Studio HTTP API to MCP-compatible AI agents
using only the Python 3.11+ standard library.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import errno
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, TextIO
import urllib.error
import urllib.parse
import urllib.request

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "cpu-render-studio"
SERVER_VERSION = "1.0.0"

LOCK_RELPATH = Path(".cpu-render") / "studio.lock.json"
LOCK_ENV_VAR = "CPU_RENDER_STUDIO_LOCK"
MAX_SCAN_DEPTH = 3

_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})
_VALID_NOTE_STATUSES = frozenset({"open", "proposed", "resolved"})
_VALID_DECISIONS = frozenset({"accept", "reject"})
_SKIP_SCAN_DIRS = frozenset(
    {
        ".git",
        ".cpu-render",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".tox",
    }
)


class StudioHTTPError(RuntimeError):
    """HTTP error returned by a local cpu-render Studio instance."""

    def __init__(self, status: int, body: str, message: str | None = None) -> None:
        self.status = int(status)
        self.body = body
        super().__init__(message or f"Studio HTTP {self.status}: {body}")


def is_loopback_url(url: Any) -> bool:
    """Return True strictly for http://127.0.0.1:<port> or http://localhost:<port>."""
    if not isinstance(url, str) or not url:
        return False
    if any(ch.isspace() for ch in url):
        return False
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    if parsed.scheme != "http":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    host = parsed.hostname
    if host is None or host.lower() not in _ALLOWED_LOOPBACK_HOSTS:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is None or not (1 <= port <= 65535):
        return False
    if parsed.netloc.lower() != f"{host.lower()}:{port}":
        return False
    if parsed.path not in ("", "/"):
        return False
    if parsed.query or parsed.fragment:
        return False
    return True


def _normalize_url(url: str) -> str:
    return url.rstrip("/")


def _pid_is_alive(pid: Any) -> bool:
    """Check whether a process ID is currently alive via os.kill(pid, 0)."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        return exc.errno == errno.EPERM


def _parse_started_at(value: Any, fallback_mtime: float) -> float:
    """Convert startedAt (ISO-8601 string or epoch seconds) into a sortable float."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if math.isfinite(fval):
            return fval
    if isinstance(value, str) and value.strip():
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            pass
    return fallback_mtime


def _lock_path_from_arg(lock_file: str | os.PathLike[str]) -> Path:
    path = Path(lock_file).expanduser()
    if path.is_dir():
        return path / LOCK_RELPATH
    return path


def _collect_lock_candidates(
    search_dirs: list[str | os.PathLike[str]] | tuple[str | os.PathLike[str], ...] | None,
    lock_file: str | os.PathLike[str] | None,
) -> list[Path]:
    candidates: list[Path] = []
    if lock_file is not None and str(lock_file).strip():
        candidates.append(_lock_path_from_arg(lock_file))
        if search_dirs is None:
            return candidates

    if search_dirs is None:
        env_lock = os.environ.get(LOCK_ENV_VAR, "").strip()
        if env_lock:
            candidates.append(_lock_path_from_arg(env_lock))
        roots = [Path.cwd()]
    else:
        roots = [Path(d).expanduser() for d in search_dirs]

    for root in roots:
        try:
            resolved_root = root.resolve()
        except OSError:
            continue
        if not resolved_root.is_dir():
            continue

        # Current directory itself
        candidates.append(resolved_root / LOCK_RELPATH)

        # Parent directories up to depth 3
        cur = resolved_root
        for _ in range(MAX_SCAN_DEPTH):
            parent = cur.parent
            if parent == cur:
                break
            candidates.append(parent / LOCK_RELPATH)
            cur = parent

        # Child directories up to depth 3 (no symlink loops)
        stack: list[tuple[Path, int]] = [(resolved_root, 0)]
        while stack:
            directory, depth = stack.pop()
            if depth >= MAX_SCAN_DEPTH:
                continue
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if entry.name in _SKIP_SCAN_DIRS:
                            continue
                        try:
                            if not entry.is_dir(follow_symlinks=False):
                                continue
                        except OSError:
                            continue
                        child = Path(entry.path)
                        candidates.append(child / LOCK_RELPATH)
                        if depth + 1 < MAX_SCAN_DEPTH:
                            stack.append((child, depth + 1))
            except OSError:
                continue

    return candidates


def discover_studios(
    search_dirs: list[str | os.PathLike[str]] | tuple[str | os.PathLike[str], ...] | None = None,
    lock_file: str | os.PathLike[str] | None = None,
) -> list[dict[str, Any]]:
    """Discover running local cpu-render Studio instances from lock files.

    Inspects `lock_file`, `CPU_RENDER_STUDIO_LOCK`, cwd (or `search_dirs`), and
    parent/child `.cpu-render/studio.lock.json` files up to depth 3. Filters out
    malformed JSON, non-loopback URLs, and dead PIDs, returning entries sorted
    newest first.
    """
    candidates = _collect_lock_candidates(search_dirs=search_dirs, lock_file=lock_file)
    seen_paths: set[Path] = set()
    found: list[tuple[float, float, dict[str, Any]]] = []

    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        if not resolved.is_file():
            continue
        try:
            raw = resolved.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue

        pid = data.get("pid")
        url = data.get("url")
        if not is_loopback_url(url) or not _pid_is_alive(pid):
            continue

        token = data.get("token")
        if token is not None and not isinstance(token, str):
            continue
        scene = data.get("scene")
        if scene is not None and not isinstance(scene, str):
            scene = str(scene)
        started_at = data.get("startedAt", data.get("started_at"))

        try:
            mtime = resolved.stat().st_mtime
        except OSError:
            mtime = 0.0
        sort_ts = _parse_started_at(started_at, mtime)

        entry: dict[str, Any] = {
            "pid": pid,
            "url": _normalize_url(url),
            "token": token or "",
            "scene": scene,
            "startedAt": started_at,
            "lockFile": str(resolved),
        }
        found.append((sort_ts, mtime, entry))

    found.sort(key=lambda item: (item[0], item[1]), reverse=True)

    # Deduplicate multiple lock files pointing to the same (url, pid), keeping newest.
    results: list[dict[str, Any]] = []
    seen_instances: set[tuple[str, int]] = set()
    for _, _, entry in found:
        key = (entry["url"], entry["pid"])
        if key in seen_instances:
            continue
        seen_instances.add(key)
        results.append(entry)
    return results


class StudioClient:
    """Minimal loopback-only HTTP client for cpu-render Studio."""

    def __init__(self, url: str, token: str | None = None, timeout: float = 60.0) -> None:
        if not is_loopback_url(url):
            raise ValueError(
                f"Loopback Studio URL required (http://127.0.0.1:<port> or http://localhost:<port>): {url!r}"
            )
        self.url = _normalize_url(url)
        self.token = token or ""
        self.timeout = float(timeout)
        # Never route loopback Studio traffic through system HTTP_PROXY variables.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _build_url(self, path: str, params: dict[str, Any] | None = None) -> str:
        rel = path if path.startswith("/") else f"/{path}"
        full = f"{self.url}{rel}"
        if params:
            filtered = {k: v for k, v in params.items() if v is not None}
            if filtered:
                full = f"{full}?{urllib.parse.urlencode(filtered)}"
        return full

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        target_url = self._build_url(path, params=params)
        headers = {"Accept": "application/json"}
        if self.token:
            headers["X-Studio-Token"] = self.token

        data: bytes | None = None
        if method != "GET":
            headers["Content-Type"] = "application/json"
            payload = {} if body is None else body
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        req = urllib.request.Request(
            target_url,
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            msg = f"Studio {method} {path} failed (HTTP {exc.code}): {err_body}"
            raise StudioHTTPError(exc.code, err_body, msg) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Failed to connect to Studio at {self.url}: {exc.reason}"
            ) from exc

        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Invalid JSON response from Studio {method} {path}: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            return {"data": parsed}
        return parsed

    def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("GET", path, params=params)

    def post(
        self,
        path: str,
        body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._request("POST", path, params=params, body=body)


def _same_loopback_endpoint(url_a: str, url_b: str) -> bool:
    if _normalize_url(url_a).lower() == _normalize_url(url_b).lower():
        return True
    try:
        pa = urllib.parse.urlsplit(url_a)
        pb = urllib.parse.urlsplit(url_b)
        return (
            pa.scheme == pb.scheme == "http"
            and pa.port == pb.port
            and pa.hostname in _ALLOWED_LOOPBACK_HOSTS
            and pb.hostname in _ALLOWED_LOOPBACK_HOSTS
        )
    except ValueError:
        return False


def resolve_studio(
    url: str | None = None,
    lock_file: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Resolve a target Studio connection dict: {'url', 'token', 'scene'}.

    Uses the token from a matching lock file when available, and only queries
    `GET /api/meta` when an explicit loopback `url` has no matching lock entry
    (or a lock entry lacks a token).
    """
    if url is not None and str(url).strip():
        raw_url = str(url).strip()
        if not is_loopback_url(raw_url):
            raise ValueError(
                f"Loopback Studio URL required (http://127.0.0.1:<port> or http://localhost:<port>): {raw_url!r}"
            )
        norm_url = _normalize_url(raw_url)
        # Prefer lock file token if a matching live lock entry exists.
        for entry in discover_studios(lock_file=lock_file):
            if _same_loopback_endpoint(entry["url"], norm_url) and entry.get("token"):
                return {
                    "url": norm_url,
                    "token": entry["token"],
                    "scene": entry.get("scene"),
                }
        # Explicit loopback URL with no matching lock entry: query /api/meta.
        meta = StudioClient(norm_url).get("/api/meta")
        return {
            "url": norm_url,
            "token": str(meta.get("token") or ""),
            "scene": meta.get("scenePath") or meta.get("sceneName"),
        }

    studios = discover_studios(lock_file=lock_file)
    if not studios:
        raise RuntimeError(
            "No running cpu-render Studio discovered. Start Studio with "
            "`cpu-render studio <scene.json>` or specify `url` / `lock_file`."
        )
    chosen = studios[0]
    token = chosen.get("token") or ""
    scene = chosen.get("scene")
    if not token:
        meta = StudioClient(chosen["url"]).get("/api/meta")
        token = str(meta.get("token") or "")
        if not scene:
            scene = meta.get("scenePath") or meta.get("sceneName")
    return {
        "url": chosen["url"],
        "token": token,
        "scene": scene,
    }


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Parameter '{name}' must be an integer")
    return value


def _optional_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    return _require_int(value, name)


def _optional_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Parameter '{name}' must be a number")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Parameter '{name}' must be finite")
    return fval


def _optional_bool(value: Any, name: str, default: bool) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"Parameter '{name}' must be a boolean")
    return value


def _client_for_args(
    args: dict[str, Any],
    default_url: str | None = None,
    default_lock: str | None = None,
) -> StudioClient:
    eff_url = args.get("url") if args.get("url") else default_url
    eff_lock = args.get("lock_file") if args.get("lock_file") else default_lock
    info = resolve_studio(url=eff_url, lock_file=eff_lock)
    return StudioClient(info["url"], token=info.get("token"))


def _tool_discover(
    args: dict[str, Any],
    default_url: str | None = None,
    default_lock: str | None = None,
) -> dict[str, Any]:
    del default_url  # unused for discovery
    eff_lock = args.get("lock_file") if args.get("lock_file") else default_lock
    studios = discover_studios(lock_file=eff_lock)
    sanitized = [
        {
            "url": s["url"],
            "pid": s["pid"],
            "scene": s.get("scene"),
            "startedAt": s.get("startedAt"),
            "lockFile": s.get("lockFile"),
        }
        for s in studios
    ]
    return {"ok": True, "count": len(sanitized), "studios": sanitized}


def _tool_get_context(
    args: dict[str, Any],
    default_url: str | None = None,
    default_lock: str | None = None,
) -> dict[str, Any]:
    if "frame" not in args:
        raise ValueError("Parameter 'frame' is required")
    frame = _require_int(args["frame"], "frame")
    in_frame = _optional_int(args.get("in_frame"), "in_frame")
    out_frame = _optional_int(args.get("out_frame"), "out_frame")
    note_id = args.get("note_id")
    if note_id is not None and not isinstance(note_id, str):
        raise ValueError("Parameter 'note_id' must be a string")
    export_png = _optional_bool(args.get("export_png"), "export_png", default=True)

    client = _client_for_args(args, default_url=default_url, default_lock=default_lock)
    if export_png:
        payload: dict[str, Any] = {"frame": frame}
        if in_frame is not None:
            payload["in"] = in_frame
        if out_frame is not None:
            payload["out"] = out_frame
        if note_id:
            payload["note"] = note_id
        return client.post("/api/context/export", body=payload)

    params: dict[str, Any] = {"frame": frame}
    if in_frame is not None:
        params["in"] = in_frame
    if out_frame is not None:
        params["out"] = out_frame
    if note_id:
        params["note"] = note_id
    return client.get("/api/context", params=params)


def _tool_list_notes(
    args: dict[str, Any],
    default_url: str | None = None,
    default_lock: str | None = None,
) -> dict[str, Any]:
    status = args.get("status")
    if status is not None:
        if not isinstance(status, str) or status not in _VALID_NOTE_STATUSES:
            raise ValueError(
                "Parameter 'status' must be one of: open, proposed, resolved"
            )
    client = _client_for_args(args, default_url=default_url, default_lock=default_lock)
    res = client.get("/api/notes")
    notes = res.get("notes")
    if isinstance(notes, list) and status is not None:
        filtered = [
            n for n in notes if isinstance(n, dict) and n.get("status", "open") == status
        ]
        res = {**res, "notes": filtered, "filter": status}
    return res


def _tool_propose_patch(
    args: dict[str, Any],
    default_url: str | None = None,
    default_lock: str | None = None,
) -> dict[str, Any]:
    title = args.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Parameter 'title' must be a non-empty string")
    patch = args.get("patch")
    if not isinstance(patch, list):
        raise ValueError("Parameter 'patch' must be a list of RFC6902 patch operations")
    if "base_generation" not in args:
        raise ValueError("Parameter 'base_generation' is required")
    base_generation = _require_int(args["base_generation"], "base_generation")

    note_ids = args.get("note_ids")
    if note_ids is None:
        note_ids_list: list[str] = []
    elif isinstance(note_ids, list) and all(isinstance(n, str) for n in note_ids):
        note_ids_list = list(note_ids)
    else:
        raise ValueError("Parameter 'note_ids' must be a list of strings")

    frame = _optional_int(args.get("frame"), "frame")
    auto_pin = _optional_bool(args.get("auto_pin"), "auto_pin", default=True)

    # Strictly forward caller-supplied base_generation without silently refreshing.
    payload: dict[str, Any] = {
        "generation": base_generation,
        "base_generation": base_generation,
        "title": title.strip(),
        "patch": patch,
        "noteIds": note_ids_list,
        "autoPin": auto_pin,
    }
    if frame is not None:
        payload["focusFrame"] = frame

    client = _client_for_args(args, default_url=default_url, default_lock=default_lock)
    return client.post("/api/proposal", body=payload)


def _tool_decide_proposal(
    args: dict[str, Any],
    default_url: str | None = None,
    default_lock: str | None = None,
) -> dict[str, Any]:
    decision = args.get("decision")
    if not isinstance(decision, str) or decision.lower() not in _VALID_DECISIONS:
        raise ValueError("Parameter 'decision' must be 'accept' or 'reject'")
    decision = decision.lower()
    generation = _optional_int(args.get("generation"), "generation")

    client = _client_for_args(args, default_url=default_url, default_lock=default_lock)
    if generation is None:
        meta = client.get("/api/meta")
        generation = _require_int(meta.get("generation"), "generation")

    return client.post(
        "/api/proposal/decide",
        body={"decision": decision, "generation": generation},
    )


def _tool_check_quality(
    args: dict[str, Any],
    default_url: str | None = None,
    default_lock: str | None = None,
) -> dict[str, Any]:
    scan = _optional_bool(args.get("scan"), "scan", default=False)
    frame = _optional_int(args.get("frame"), "frame")
    if not scan and frame is None:
        raise ValueError("Specify either 'frame' (int) or 'scan=True'")

    client = _client_for_args(args, default_url=default_url, default_lock=default_lock)
    if scan:
        return client.get("/api/check", params={"scan": "1"})
    return client.get("/api/check", params={"frame": frame})


def _tool_fit_face(
    args: dict[str, Any],
    default_url: str | None = None,
    default_lock: str | None = None,
) -> dict[str, Any]:
    if "frame" not in args:
        raise ValueError("Parameter 'frame' is required")
    frame = _require_int(args["frame"], "frame")
    margin = _optional_float(args.get("margin"), "margin")
    generation = _optional_int(args.get("generation"), "generation")

    client = _client_for_args(args, default_url=default_url, default_lock=default_lock)
    if generation is None:
        meta = client.get("/api/meta")
        generation = _require_int(meta.get("generation"), "generation")

    payload: dict[str, Any] = {"generation": generation, "frame": frame}
    if margin is not None:
        payload["margin"] = margin
    return client.post("/api/camera/fit-face", body=payload)


def _tool_try_look(
    args: dict[str, Any],
    default_url: str | None = None,
    default_lock: str | None = None,
) -> dict[str, Any]:
    name = args.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Parameter 'name' must be a non-empty string")
    generation = _optional_int(args.get("generation"), "generation")

    client = _client_for_args(args, default_url=default_url, default_lock=default_lock)
    if generation is None:
        meta = client.get("/api/meta")
        generation = _require_int(meta.get("generation"), "generation")

    return client.post(
        "/api/look/try",
        body={"generation": generation, "name": name.strip()},
    )


def _resolve_generation(client: StudioClient, args: dict[str, Any]) -> int:
    generation = _optional_int(args.get("generation"), "generation")
    if generation is None:
        meta = client.get("/api/meta")
        generation = _require_int(meta.get("generation"), "generation")
    return generation


def _tool_propose_face_auto(
    args: dict[str, Any],
    default_url: str | None = None,
    default_lock: str | None = None,
) -> dict[str, Any]:
    client = _client_for_args(args, default_url=default_url, default_lock=default_lock)
    payload: dict[str, Any] = {
        "generation": _resolve_generation(client, args),
        "enableLip": _optional_bool(args.get("enable_lip"), "enable_lip", default=True),
        "enableBlink": _optional_bool(args.get("enable_blink"), "enable_blink", default=True),
        "enableLook": _optional_bool(args.get("enable_look"), "enable_look", default=True),
    }
    if isinstance(args.get("node"), str) and args["node"].strip():
        payload["node"] = args["node"].strip()
    seed = _optional_int(args.get("seed"), "seed")
    if seed is not None:
        payload["seed"] = seed
    return client.post("/api/face/auto", body=payload)


def _tool_propose_fx_drop(
    args: dict[str, Any],
    default_url: str | None = None,
    default_lock: str | None = None,
) -> dict[str, Any]:
    preset_id = args.get("preset_id")
    if not isinstance(preset_id, str) or not preset_id.strip():
        raise ValueError("Parameter 'preset_id' must be a non-empty string")
    if "start_frame" not in args or "end_frame" not in args:
        raise ValueError("Parameters 'start_frame' and 'end_frame' are required")
    start_frame = _require_int(args["start_frame"], "start_frame")
    end_frame = _require_int(args["end_frame"], "end_frame")
    intensity = _optional_float(args.get("intensity"), "intensity")
    snap_to_beat = _optional_bool(args.get("snap_to_beat"), "snap_to_beat", default=True)
    client = _client_for_args(args, default_url=default_url, default_lock=default_lock)
    payload: dict[str, Any] = {
        "generation": _resolve_generation(client, args),
        "presetId": preset_id.strip(),
        "startFrame": start_frame,
        "endFrame": end_frame,
        "snapToBeat": snap_to_beat,
    }
    if intensity is not None:
        payload["intensity"] = intensity
    return client.post("/api/palette/fx/drop", body=payload)


def _tool_get_qa_heatmap(
    args: dict[str, Any],
    default_url: str | None = None,
    default_lock: str | None = None,
) -> dict[str, Any]:
    client = _client_for_args(args, default_url=default_url, default_lock=default_lock)
    return client.get("/api/qa/heatmap")


def _tool_generate_takes(
    args: dict[str, Any],
    default_url: str | None = None,
    default_lock: str | None = None,
) -> dict[str, Any]:
    client = _client_for_args(args, default_url=default_url, default_lock=default_lock)
    payload: dict[str, Any] = {"generation": _resolve_generation(client, args)}
    count = _optional_int(args.get("count"), "count")
    if count is not None:
        payload["count"] = count
    seed = _optional_int(args.get("seed"), "seed")
    if seed is not None:
        payload["seed"] = seed
    if "locked_shots" in args and args["locked_shots"] is not None:
        locked = args["locked_shots"]
        if not isinstance(locked, list) or not all(
            isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in locked
        ):
            raise ValueError("Parameter 'locked_shots' must be a list of non-negative integers")
        payload["lockedShots"] = locked
    return client.post("/api/takes/generate", body=payload)


def _tool_try_take(
    args: dict[str, Any],
    default_url: str | None = None,
    default_lock: str | None = None,
) -> dict[str, Any]:
    take_id = args.get("take_id")
    if not isinstance(take_id, str) or not take_id.strip():
        raise ValueError("Parameter 'take_id' must be a non-empty string")
    safe_id = urllib.parse.quote(take_id.strip(), safe="")
    client = _client_for_args(args, default_url=default_url, default_lock=default_lock)
    payload: dict[str, Any] = {"generation": _resolve_generation(client, args)}
    if "layers" in args and args["layers"] is not None:
        layers = args["layers"]
        if not isinstance(layers, list) or not all(isinstance(x, str) for x in layers):
            raise ValueError("Parameter 'layers' must be a list of strings")
        payload["layers"] = layers
    return client.post(f"/api/takes/{safe_id}/try", body=payload)


_CONNECTION_PROPERTIES: dict[str, Any] = {
    "url": {
        "type": "string",
        "description": "Optional explicit loopback Studio URL (http://127.0.0.1:<port> or http://localhost:<port>).",
    },
    "lock_file": {
        "type": "string",
        "description": "Optional path to a .cpu-render/studio.lock.json file.",
    },
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "studio_discover",
        "description": "Discover running local cpu-render Studio instances from .cpu-render/studio.lock.json files.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "lock_file": _CONNECTION_PROPERTIES["lock_file"],
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "studio_get_context",
        "description": (
            "Fetch AI review context for a frame from cpu-render Studio, including scene generation, "
            "active shot, notes, and optionally an exported PNG frame (POST /api/context/export when "
            "export_png=True, GET /api/context when export_png=False)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "frame": {
                    "type": "integer",
                    "description": "Zero-based target frame index.",
                },
                "in_frame": {
                    "type": "integer",
                    "description": "Optional range start frame.",
                },
                "out_frame": {
                    "type": "integer",
                    "description": "Optional range end frame.",
                },
                "note_id": {
                    "type": "string",
                    "description": "Optional specific review note ID to focus on.",
                },
                "export_png": {
                    "type": "boolean",
                    "default": True,
                    "description": "When true (default), export PNG snapshot via POST /api/context/export; otherwise GET /api/context.",
                },
                **_CONNECTION_PROPERTIES,
            },
            "required": ["frame"],
            "additionalProperties": False,
        },
    },
    {
        "name": "studio_list_notes",
        "description": "List director review notes from cpu-render Studio, optionally filtered by status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["open", "proposed", "resolved"],
                    "description": "Optional status filter.",
                },
                **_CONNECTION_PROPERTIES,
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "studio_propose_patch",
        "description": (
            "Submit an RFC6902 JSON Patch proposal to cpu-render Studio with auto-pinned A/B reference. "
            "Strictly sends base_generation for optimistic concurrency control."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Short human-readable title describing the proposal.",
                },
                "patch": {
                    "type": "array",
                    "description": "List of RFC6902 JSON Patch operation objects.",
                    "items": {"type": "object"},
                },
                "base_generation": {
                    "type": "integer",
                    "description": "Expected scene generation observed when building the patch.",
                },
                "note_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional review note IDs addressed by this proposal.",
                },
                "frame": {
                    "type": "integer",
                    "description": "Optional focus frame to jump to in Studio.",
                },
                "auto_pin": {
                    "type": "boolean",
                    "default": True,
                    "description": "Whether to pin the pre-patch render as Reference A (default true).",
                },
                **_CONNECTION_PROPERTIES,
            },
            "required": ["title", "patch", "base_generation"],
            "additionalProperties": False,
        },
    },
    {
        "name": "studio_decide_proposal",
        "description": "Accept or reject the active proposal in cpu-render Studio.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "decision": {
                    "type": "string",
                    "enum": ["accept", "reject"],
                    "description": "Decision for the pending proposal.",
                },
                "generation": {
                    "type": "integer",
                    "description": "Optional scene generation (fetched from /api/meta if omitted).",
                },
                **_CONNECTION_PROPERTIES,
            },
            "required": ["decision"],
            "additionalProperties": False,
        },
    },
    {
        "name": "studio_check_quality",
        "description": "Run shot quality check on a specific frame or scan the full timeline.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "frame": {
                    "type": "integer",
                    "description": "Frame index to check (ignored if scan=True).",
                },
                "scan": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, scan the whole timeline instead of a single frame.",
                },
                **_CONNECTION_PROPERTIES,
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "studio_fit_face",
        "description": "Auto-frame the active shot camera to fit the subject's face as an A/B proposal.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "frame": {
                    "type": "integer",
                    "description": "Frame index at which to evaluate face framing.",
                },
                "margin": {
                    "type": "number",
                    "description": "Optional normalized viewport margin (e.g., 0.14).",
                },
                "generation": {
                    "type": "integer",
                    "description": "Optional scene generation (fetched from /api/meta if omitted).",
                },
                **_CONNECTION_PROPERTIES,
            },
            "required": ["frame"],
            "additionalProperties": False,
        },
    },
    {
        "name": "studio_try_look",
        "description": (
            "Preview a built-in look preset (e.g., studio, cyber_neon, live_stage, sunset_warm, pastel_pop, idol_sparkle, cinematic_halation) "
            "as a reversible A/B proposal."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Built-in look preset name.",
                },
                "generation": {
                    "type": "integer",
                    "description": "Optional scene generation (fetched from /api/meta if omitted).",
                },
                **_CONNECTION_PROPERTIES,
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "propose_face_auto",
        "description": "Generate and propose automatic lipsync, blink, and gaze face tracks as a reversible A/B proposal.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "enable_lip": {"type": "boolean", "default": True},
                "enable_blink": {"type": "boolean", "default": True},
                "enable_look": {"type": "boolean", "default": True},
                "node": {"type": "string", "description": "Optional target actor node name."},
                "seed": {"type": "integer", "default": 0},
                "generation": {"type": "integer"},
                **_CONNECTION_PROPERTIES,
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "propose_fx_drop",
        "description": "Drop a beat-synced stage FX / volume preset onto a frame range as a reversible A/B proposal.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset_id": {"type": "string", "description": "FX preset ID (e.g., chorus_laser_burst, strobe_drop, soft_stage_fog, neon_pulse, spotlight_sweep)."},
                "start_frame": {"type": "integer"},
                "end_frame": {"type": "integer"},
                "intensity": {"type": "number", "default": 1.0},
                "snap_to_beat": {"type": "boolean", "default": True},
                "generation": {"type": "integer"},
                **_CONNECTION_PROPERTIES,
            },
            "required": ["preset_id", "start_frame", "end_frame"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_qa_heatmap",
        "description": "Compute and return the timeline QA heatmap and fixable issues for the active Studio scene.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **_CONNECTION_PROPERTIES,
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_takes",
        "description": "Generate diverse patch-only multi-take candidates and persist them to the Studio TakeTray.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "count": {"type": "integer", "default": 3},
                "seed": {"type": "integer", "default": 0},
                "locked_shots": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Optional shot indices to keep locked.",
                },
                "generation": {"type": "integer"},
                **_CONNECTION_PROPERTIES,
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "try_take",
        "description": "Preview selected layers (camera/look/fx/shots) of a TakeTray candidate as an A/B proposal.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "take_id": {"type": "string", "description": "Take ID from generate_takes / GET /api/takes."},
                "layers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Subset of ['camera', 'look', 'fx', 'shots'] to apply.",
                },
                "generation": {"type": "integer"},
                **_CONNECTION_PROPERTIES,
            },
            "required": ["take_id"],
            "additionalProperties": False,
        },
    },
]

_TOOL_HANDLERS = {
    "studio_discover": _tool_discover,
    "studio_get_context": _tool_get_context,
    "studio_list_notes": _tool_list_notes,
    "studio_propose_patch": _tool_propose_patch,
    "studio_decide_proposal": _tool_decide_proposal,
    "studio_check_quality": _tool_check_quality,
    "studio_fit_face": _tool_fit_face,
    "studio_try_look": _tool_try_look,
    "propose_face_auto": _tool_propose_face_auto,
    "propose_fx_drop": _tool_propose_fx_drop,
    "get_qa_heatmap": _tool_get_qa_heatmap,
    "generate_takes": _tool_generate_takes,
    "try_take": _tool_try_take,
}


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
    }


def _handle_message(
    msg: Any,
    *,
    default_url: str | None = None,
    default_lock: str | None = None,
) -> dict[str, Any] | None:
    if not isinstance(msg, dict):
        return _jsonrpc_error(None, -32600, "Invalid Request: expected JSON object")

    has_id = "id" in msg
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params")

    if not isinstance(method, str) or not method:
        if has_id:
            return _jsonrpc_error(req_id, -32600, "Invalid Request: missing method")
        return None

    # JSON-RPC notifications have no "id" and must not produce a response.
    if method == "notifications/initialized" or not has_id:
        return None

    if method == "initialize":
        client_params = params if isinstance(params, dict) else {}
        requested_version = client_params.get("protocolVersion")
        protocol = (
            requested_version
            if isinstance(requested_version, str) and requested_version
            else PROTOCOL_VERSION
        )
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": protocol,
                "capabilities": {"tools": {}},
                "serverInfo": {
                    "name": SERVER_NAME,
                    "version": SERVER_VERSION,
                },
            },
        )

    if method == "ping":
        return _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": TOOLS})

    if method == "tools/call":
        if not isinstance(params, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected object")
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or tool_name not in _TOOL_HANDLERS:
            return _jsonrpc_error(req_id, -32602, f"Unknown tool: {tool_name!r}")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        elif not isinstance(arguments, dict):
            return _jsonrpc_error(
                req_id, -32602, "Invalid params: 'arguments' must be an object"
            )
        handler = _TOOL_HANDLERS[tool_name]
        try:
            result = handler(
                arguments,
                default_url=default_url,
                default_lock=default_lock,
            )
        except StudioHTTPError as exc:
            err_payload = {
                "ok": False,
                "error": str(exc),
                "status": exc.status,
                "detail": exc.body,
            }
            return _jsonrpc_result(
                req_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(err_payload, ensure_ascii=False),
                        }
                    ],
                    "isError": True,
                },
            )
        except (ValueError, RuntimeError, OSError) as exc:
            err_payload = {"ok": False, "error": str(exc)}
            return _jsonrpc_result(
                req_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(err_payload, ensure_ascii=False),
                        }
                    ],
                    "isError": True,
                },
            )
        return _jsonrpc_result(
            req_id,
            {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(result, ensure_ascii=False, indent=2),
                    }
                ],
                "isError": False,
            },
        )

    return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


def serve_stdio(
    stdin: TextIO,
    stdout: TextIO,
    default_url: str | None = None,
    default_lock: str | None = None,
) -> None:
    """Serve newline-delimited MCP JSON-RPC 2.0 messages over stdin/stdout."""
    if default_url is not None and not is_loopback_url(default_url):
        raise ValueError(
            f"Loopback Studio URL required (http://127.0.0.1:<port> or http://localhost:<port>): {default_url!r}"
        )

    for raw_line in stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            response = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
        else:
            response = _handle_message(
                msg,
                default_url=default_url,
                default_lock=default_lock,
            )
        if response is not None:
            stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="studio_mcp",
        description="Zero-dependency MCP stdio server for local cpu-render Studio.",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Default loopback Studio URL (http://127.0.0.1:<port> or http://localhost:<port>).",
    )
    parser.add_argument(
        "--lock-file",
        dest="lock_file",
        default=None,
        help="Default path to a .cpu-render/studio.lock.json file.",
    )
    args = parser.parse_args(argv)
    if args.url is not None and not is_loopback_url(args.url):
        parser.error(
            f"--url must be a loopback URL (http://127.0.0.1:<port> or http://localhost:<port>): {args.url!r}"
        )
    serve_stdio(
        sys.stdin,
        sys.stdout,
        default_url=args.url,
        default_lock=args.lock_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
