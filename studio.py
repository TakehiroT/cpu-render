"""本番ラスタライザと永続フレームキャッシュを使うローカル撮影スタジオ。"""

import asyncio
import contextlib
import copy
import hashlib
import io
import json
import secrets
import struct
import tempfile
import threading
import time
import wave
import webbrowser
import math
import fcntl
import os
import stat
from fractions import Fraction
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from aiohttp import web
from PIL import Image

from frame_cache import FrameCache, renderer_version
from look_presets import builtin_look
from preview import Resources
from profiles import ProfileView, settings as profile_settings
from scene import Scene
from scene_io import read_json, require
from sequence import Sequence
from studio_edit import (
    History,
    SAFE_AUTORIM_KEYS,
    SAFE_POST_OPS,
    FORBIDDEN_POST_KEYS,
    affected_range,
    address,
    difference,
)
from studio_director import MIN_SHOT_SEC_MAX, MIN_SHOT_SEC_MIN, run_director_draft_job
from studio_export import ExportJobManager
from studio_scheduler import Priority, PriorityAsyncLock, PriorityWorker
import studio_face
import studio_palette
import studio_qa
import studio_wizard


def encoded(doc):
    return json.dumps(doc, ensure_ascii=False, allow_nan=False).encode()


_NOTES_LOCKS = {}
_NOTES_LOCKS_GUARD = threading.Lock()


def _notes_lock_for(path):
    key = str(Path(path).resolve())
    with _NOTES_LOCKS_GUARD:
        lock = _NOTES_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _NOTES_LOCKS[key] = lock
        return lock


class Studio:
    """モデル・SQLite・描画を専用の1スレッドへ閉じ込め、HTTP処理を待たせない。"""

    def __init__(self, path, bakes=None, cache=None, profile=None):
        self.path = Path(path).resolve()
        self.bakes = bakes or self.path.parent / ".cpu-render" / "bakes"
        self.cache_path = cache or self.path.parent / ".cpu-render" / "studio.sqlite"
        require(
            self.cache_path.resolve() != self.path,
            "$.cache",
            "台本はキャッシュに指定できません",
        )
        self.profile = profile
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio")
        self.scheduler = PriorityWorker(self.worker)
        self.lock = PriorityAsyncLock()
        self.clients = set()
        self.resources = {}
        self.views = {}
        self.reference = {}
        self.editorial = {}
        self.caches = {}
        self.memory = OrderedDict()
        self.memory_bytes = 0
        self.generation = 0
        self.error = None
        self.closed = False
        self.token = secrets.token_urlsafe(24)
        self.temp = tempfile.TemporaryDirectory(prefix="cpu-render-studio-")
        self.audio_files = {}
        self.audio_meta = None
        self.audio_memo = {}
        self.version = renderer_version()
        self.watched = {}
        self.notes_path = self.path.parent / f"{self.path.stem}.notes.json"
        self.lock_path = self.path.parent / ".cpu-render" / "studio.lock.json"
        self.decisions_path = self.path.parent / ".cpu-render" / "decisions.jsonl"
        self.takes_path = self.path.parent / ".cpu-render" / "takes.json"
        self.take_tray = studio_qa.TakeTray(self.takes_path)
        self.active_proposal = None
        self.external_update = False
        self.server_url = None
        self.check_cache = {}
        self.scan_cache = None
        self.qa_heatmap_cache = None
        self._director_running = False
        self.prerender_enabled = True
        self.prerender_playhead = 0
        self.prerender_active = False
        self._draft_cached = bytearray()
        self._draft_probed = bytearray()
        self._draft_probe_cursor = 0
        self._prerender_wake = None
        self._loop = None
        self._aov_jobs = {}
        self._aov_tasks = {}
        self._aov_procs = {}
        self._aov_temp_files = {}
        self.exports = ExportJobManager(on_update=self._on_export_update)

    async def _on_export_update(self, _job):
        if not self.closed:
            await self.broadcast()

    def write_instance_lock(self):
        if not self.server_url:
            return
        from tempfile import NamedTemporaryFile

        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "pid": os.getpid(),
                "url": self.server_url,
                "token": self.token,
                "scene": str(self.path),
                "startedAt": round(time.time(), 3),
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n"
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.lock_path.parent,
            prefix=".studio-lock-",
            delete=False,
        ) as fh:
            tmp = Path(fh.name)
            try:
                os.fchmod(fh.fileno(), 0o600)
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
                tmp.replace(self.lock_path)
            finally:
                tmp.unlink(missing_ok=True)

    def remove_instance_lock(self):
        try:
            if not self.lock_path.exists():
                return
            data = json.loads(self.lock_path.read_text(encoding="utf-8"))
            if (
                isinstance(data, dict)
                and data.get("pid") == os.getpid()
                and data.get("url") == self.server_url
            ):
                self.lock_path.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass

    def _wake_prerender(self):
        ev = self._prerender_wake
        loop = self._loop
        if ev is None or loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            ev.set()
        else:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(ev.set)

    async def work(self, function, *args, priority=Priority.P1):
        return await self.scheduler.submit(priority, function, *args)

    def project(self, source, resources, draft=False):
        doc = read_json(self.path, source)

        def child(path, data=None):
            raw = read_json(path, data)
            if draft:
                raw = copy.deepcopy(raw)
                area = (
                    raw.get("profiles", {}).get(self.profile, {})
                    if self.profile
                    else raw
                )
                w, h = area["resolution"]
                scale = min(1, 540 / h)
                area["resolution"] = [
                    max(2, 2 * round(w * scale / 2)),
                    max(2, 2 * round(h * scale / 2)),
                ]
                raw["samples"] = 1
            scene = Scene(
                path,
                encoded(raw),
                self.bakes,
                resources=resources,
                profile=self.profile,
            )
            scene.prepare_parallel()
            return scene

        if "sequence" in doc:
            require(
                self.profile is None,
                "$.profile",
                "シーケンスにプロファイルは指定できません",
            )
            return Sequence(self.path, doc, source, child)
        scene = child(self.path, source)
        return ProfileView(scene, self.profile) if self.profile else scene

    @staticmethod
    def leaves(project):
        return (
            list(project.scenes.values())
            if isinstance(project, Sequence)
            else [project]
        )

    def build_views(self, source):
        resources = Resources(self.resources)
        result = {
            "scene": self.project(source, resources),
            "draft": self.project(source, resources, True),
        }
        self.validate_profiles(result["scene"])
        resources.previous = {}
        return result, resources.current

    def validate_profiles(self, project):
        # 選択していない出力も同じ台本に保存される。既存の意味検証を全件に適用する。
        for scene in self.leaves(project):
            for name in scene.doc.get("profiles", {}):
                child = copy.copy(scene)
                child.profile = profile_settings(scene.doc, name)
                child.w, child.h = child.profile["resolution"]
                ProfileView(child, name)

    def validate_geometry(self, project, *, all_frames=False):
        # 画角や追従点を再実装せず、本番の入力評価を使う。画素描画は行わない。
        for scene in self.leaves(project):
            ends = [s["start"] for s in scene.shots[1:]] + [scene.frames]
            frames = range(scene.frames) if all_frames else sorted(
                {s["start"] for s in scene.shots} | {end - 1 for end in ends}
            )
            for frame in frames:
                scene.frame_geometry(frame)

    @staticmethod
    def stamp(path):
        try:
            st = path.stat()
            return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
        except OSError as exc:
            return ("error", exc.errno)

    def watch_paths(self):
        result = {self.path}
        for project in self.views.values():
            for child in self.leaves(project):
                result.add(child.path)
                result.update(
                    (child.path.parent / name).resolve() for name in child.hashes
                )
        return {p: self.stamp(p) for p in result}

    def install(self, views):
        if not self.reference:
            self.reference = views.copy()
        views = views | {"A." + k: v for k, v in self.reference.items()}
        editorial = self.timeline_info(views["scene"])
        caches = {}
        try:
            for quality, view in views.items():
                caches[quality] = FrameCache(self.cache_path, view)
        except BaseException:
            for cache in caches.values():
                cache.__exit__()
            raise
        for cache in self.caches.values():
            cache.__exit__()
        self.views = views
        # 既存FrameCacheの入力キーを使う。世代更新で全キャッシュを捨てない。
        self.caches = caches
        self.memory.clear()
        self.memory_bytes = 0
        self.check_cache.clear()
        self.scan_cache = None
        self.qa_heatmap_cache = None
        draft_frames = views["draft"].frames if "draft" in views else 0
        self._draft_cached = bytearray(draft_frames)
        self._draft_probed = bytearray(draft_frames)
        self._draft_probe_cursor = 0
        self.prerender_playhead = (
            min(self.prerender_playhead, max(0, draft_frames - 1)) if draft_frames else 0
        )
        self.generation += 1
        self.error = None
        self.audio_meta = None
        self.watched = self.watch_paths()
        self.editorial = editorial
        self._wake_prerender()

    @staticmethod
    def _eval_camera_target(scene, local_frame):
        try:
            _, _, cam_eval, _, _, _, _, _ = scene.frame_inputs(local_frame)
            tgt = cam_eval.get("target")
            if tgt is not None and len(tgt) == 3:
                if "targetNode" in cam_eval:
                    anchor = scene.anchor_at(
                        cam_eval["targetNode"],
                        cam_eval.get("targetBone"),
                        local_frame,
                    )
                    tgt = [float(anchor[i]) + float(tgt[i]) for i in range(3)]
                return [round(float(v), 4) for v in tgt]
        except Exception:
            pass
        return None

    @staticmethod
    def timeline_info(project):
        parts = (
            project.parts
            if isinstance(project, Sequence)
            else [(project, 0, project.frames)]
        )
        cursor, beats, captions = 0, [], []
        for child, start, end in parts:
            grid = child.music_grid
            first = max(0, math.ceil(grid.beat(Fraction(start, 1) / grid.fps)))
            last = math.floor(grid.beat(Fraction(end, 1) / grid.fps))
            stride = max(1, math.ceil((last - first + 1) / 8000))
            for beat in range(first, last + 1, stride):
                frame = float(
                    grid.time(f"{beat // grid.bar + 1}:{beat % grid.bar + 1}")
                    * grid.fps
                )
                if start <= frame < end:
                    beats.append(
                        {
                            "frame": cursor + frame - start,
                            "label": f"{beat // grid.bar + 1}:{beat % grid.bar + 1}",
                            "bar": beat % grid.bar == 0,
                        }
                    )
            if child.overlays:
                inline_items = (child.doc.get("captions") or {}).get("items") or []
                inline_idx_by_id = {id(it): idx for idx, it in enumerate(inline_items)}
                is_seq = isinstance(project, Sequence)
                for _, cue, a, b, _ in child.overlays.layers:
                    low, high = max(start, float(a * grid.fps)), min(
                        end, float(b * grid.fps)
                    )
                    if low < high:
                        cap_idx = inline_idx_by_id.get(id(cue))
                        captions.append(
                            {
                                "start": cursor + low - start,
                                "end": cursor + high - start,
                                "text": cue["text"],
                                "index": cap_idx,
                                "source": "captions" if cap_idx is not None else "lyrics",
                                "editable": (cap_idx is not None) and (not is_seq),
                            }
                        )
            cursor += end - start
        child = parts[0][0]
        profile = child.profile or {}
        camera_targets = {}
        for c, s0, s1 in parts:
            shots_c = c.shots
            for idx, sh in enumerate(shots_c):
                cname = sh.get("camera")
                if not cname or cname in camera_targets:
                    continue
                sh_start = int(sh.get("start", 0))
                sh_end = int(shots_c[idx + 1]["start"]) if idx + 1 < len(shots_c) else c.frames
                if sh_end <= s0 or sh_start >= s1:
                    continue
                sf = max(s0, min(s1 - 1, sh_start))
                evaluated_tgt = Studio._eval_camera_target(c, sf)
                if evaluated_tgt is not None:
                    camera_targets[cname] = evaluated_tgt
        return {
            "beats": beats,
            "captions": captions,
            "cameraTargets": camera_targets,
            "subjectArea": profile.get("subjectArea", [0.08, 0.06, 0.92, 0.85]),
            "textArea": profile.get("textArea", [0.05, 0.79, 0.95, 0.95]),
        }

    async def pin_reference(self, request):
        async with self.lock:
            data = await request.json()
            require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")

            def pin():
                self.reference = {
                    k: v for k, v in self.views.items() if not k.startswith("A.")
                }
                self.reference_source = self.history.bytes()
                self.install(self.reference.copy())

            await self.work(pin)
            self.external_update = False
        await self.broadcast()
        return web.json_response({"ok": True, "generation": self.generation})

    def load(self):
        source = self.path.read_bytes()
        views, resources = self.build_views(source)
        require(self.path.read_bytes() == source, "$", "読込中に台本が更新されました")
        self.source = source
        self.doc = read_json(self.path, source)
        self.resources = resources
        self.history = History(source)
        if not self.reference:
            self.reference_source = source
        self.install(views)
        self.loaded_assets = {
            p: stamp for p, stamp in self.watched.items() if p != self.path
        }

    async def reload(self, *, changed_only=False):
        async with self.lock:
            if changed_only and all(
                self.stamp(path) == stamp for path, stamp in self.watched.items()
            ):
                return
            await self.work(self.load)

    @contextlib.contextmanager
    def _notes_file_lock(self):
        proc_lock = _notes_lock_for(self.notes_path)
        with proc_lock:
            self.notes_path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.notes_path.with_name(f".{self.notes_path.name}.lock")
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)

    def _validate_note_entry(self, entry, idx):
        if not isinstance(entry, dict):
            raise ValueError(f"メモ[{idx}]の形式が不正です: {self.notes_path}")
        nid = entry.get("id")
        frame = entry.get("frame")
        text = entry.get("text")
        status = entry.get("status", "open")
        if not isinstance(nid, str) or not nid:
            raise ValueError(f"メモ[{idx}].id が不正です: {self.notes_path}")
        if not isinstance(frame, int) or isinstance(frame, bool) or frame < 0:
            raise ValueError(f"メモ[{idx}].frame が不正です: {self.notes_path}")
        if not isinstance(text, str):
            raise ValueError(f"メモ[{idx}].text が不正です: {self.notes_path}")
        if status not in ("open", "proposed", "resolved"):
            raise ValueError(f"メモ[{idx}].status が不正です: {self.notes_path}")
        end_frame = entry.get("endFrame")
        if end_frame is not None and (
            not isinstance(end_frame, int) or isinstance(end_frame, bool) or end_frame < frame
        ):
            raise ValueError(f"メモ[{idx}].endFrame が不正です: {self.notes_path}")
        point = entry.get("point")
        if point is not None and (
            not isinstance(point, list)
            or len(point) != 2
            or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0
                for v in point
            )
        ):
            raise ValueError(f"メモ[{idx}].point が不正です: {self.notes_path}")
        hit = entry.get("hit")
        if hit is not None and not isinstance(hit, dict):
            raise ValueError(f"メモ[{idx}].hit が不正です: {self.notes_path}")
        entry["status"] = status
        return entry

    def _read_notes(self):
        if not self.notes_path.exists():
            return []
        try:
            raw = json.loads(self.notes_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"メモファイルを読み込めません ({self.notes_path}): {exc}") from exc
        if not isinstance(raw, dict) or not isinstance(raw.get("notes"), list):
            raise ValueError(f"メモファイルの形式が不正です: {self.notes_path}")
        return [self._validate_note_entry(item, idx) for idx, item in enumerate(raw["notes"])]

    def _mutate_notes_locked(self, mutator):
        with self._notes_file_lock():
            notes = self._read_notes()
            updated, changed = mutator(notes)
            if changed:
                self._write_notes(updated)
            return updated

    def _revert_proposal_notes_best_effort(self, prop):
        note_ids = list(prop.get("noteIds", [])) if isinstance(prop, dict) else []
        if not note_ids:
            return
        try:
            def _revert(notes):
                changed = False
                for n in notes:
                    if n.get("id") in note_ids and n.get("status") == "proposed":
                        n["status"] = "open"
                        changed = True
                return notes, changed

            self._mutate_notes_locked(_revert)
        except (ValueError, OSError):
            pass

    def _write_notes(self, notes):
        from tempfile import NamedTemporaryFile

        payload = json.dumps(
            {"schemaVersion": 1, "scene": self.path.name, "notes": notes},
            ensure_ascii=False,
            indent=2,
        ) + "\n"
        self.notes_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.notes_path.parent,
            prefix=".studio-notes-",
            delete=False,
        ) as fh:
            tmp = Path(fh.name)
            try:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
                tmp.replace(self.notes_path)
            finally:
                tmp.unlink(missing_ok=True)

    def _beat_label_for(self, frame):
        beats = self.editorial.get("beats") or []
        if not beats:
            return ""
        last = beats[0]
        for b in beats:
            if b["frame"] > frame:
                break
            last = b
        return str(last.get("label", ""))

    def _shot_for(self, frame):
        shots = self.views["scene"].shots
        found = shots[0]
        for s in shots:
            if s["start"] > frame:
                break
            found = s
        return found

    def _clips_summary(self):
        out = []
        for name, node in (self.doc.get("nodes") or {}).items():
            if not isinstance(node, dict) or not node.get("model"):
                continue
            if isinstance(node.get("clips"), list):
                items = []
                for idx, clip in enumerate(node["clips"]):
                    if not isinstance(clip, dict):
                        continue
                    src = clip.get("gltf") or clip.get("bvh") or clip.get("motionFile") or f"clip_{idx}"
                    items.append(
                        {
                            "index": idx,
                            "label": Path(str(src)).name,
                            "start": clip.get("start", 0),
                            "end": clip.get("end", 0),
                            "speed": clip.get("speed", 1.0),
                            "loop": bool(clip.get("loop", False)),
                            "mirror": bool(clip.get("mirror", False)),
                            "supportsMirror": ("bvh" in clip or "motionFile" in clip),
                            "supportsOffset": ("gltf" in clip and "motionFile" not in clip),
                            "offsetSeconds": clip.get("offsetSeconds", 0.0),
                        }
                    )
                out.append({"node": name, "editable": True, "items": items})
            elif isinstance(node.get("choreo"), str):
                out.append(
                    {
                        "node": name,
                        "editable": False,
                        "externalChoreo": node["choreo"],
                        "items": [],
                    }
                )
        return out

    def metadata(self):
        project = self.views["scene"]
        try:
            notes = self._read_notes()
            open_notes = sum(1 for n in notes if n.get("status", "open") != "resolved")
        except ValueError:
            open_notes = 0
        return {
            "generation": self.generation,
            "sceneName": self.path.name,
            "scenePath": str(self.path),
            "studioUrl": self.server_url,
            "frames": project.frames,
            "fps": project.fps,
            "shots": project.shots,
            "quality": {
                name: [v.w, v.h, getattr(v, "samples", self.leaves(v)[0].samples) ** 2]
                for name, v in self.views.items()
                if not name.startswith("A.")
            },
            "referenceQuality": {
                name: [v.w, v.h] for name, v in self.reference.items()
            },
            "referenceFrames": self.reference["scene"].frames,
            **self.editorial,
            "profile": self.profile,
            "profiles": list(self.doc.get("profiles", {})),
            "error": self.error,
            "token": self.token,
            "audio": self.audio_meta,
            "dirty": self.history.state()["dirty"],
            "openNotes": open_notes,
            "proposal": self.active_proposal,
            "externalUpdate": self.external_update,
            "exports": self._all_export_jobs(),
            "clips": self._clips_summary(),
        }

    async def document(self, request):
        async with self.lock:
            return web.json_response(
                {"generation": self.generation, **self.history.state()}
            )

    def edited(self, candidate):
        source = self.history.bytes(candidate)
        views, resources = self.build_views(source)
        # 時刻変更で物理入力が変わる場合も、本番と同じベイクを用意する。
        for child in self.leaves(views["scene"]):
            for motion in child.choreos.values():
                motion.bake()
            for node, spring in child.springs.items():
                spring.bake(lambda frame, s=child, n=node: s.spring_sample(n, frame))
        self.validate_geometry(views["scene"])
        self.install(views)
        self.resources = resources
        self.doc = candidate

    async def edit(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(
                    text="シーンが更新されました。最新の差分を取得してください"
                )
            action = data.get("action", "patch")
            if action == "patch":
                project = self.views["scene"]
                grid = self.leaves(project)[0].music_grid
                candidate = self.history.candidate(data.get("patch"), grid)
            elif action == "undo":
                require(bool(self.history.past), "$.undo", "戻せる編集がありません")
                candidate = self.history.past[-1]
            elif action == "redo":
                require(bool(self.history.future), "$.redo", "進める編集がありません")
                candidate = self.history.future[-1]
            else:
                raise ValueError("patch・undo・redoのいずれかを指定してください")
            await self.work(self.edited, candidate)
            if action == "undo":
                self.history.future.append(self.history.current)
                self.history.current = self.history.past.pop()
            elif action == "redo":
                self.history.past.append(self.history.current)
                self.history.current = self.history.future.pop()
            else:
                self.history.accept(candidate)
            self.external_update = False
            state = {"ok": True, "generation": self.generation, **self.history.state()}
        await self.broadcast()
        return web.json_response(state)

    async def notes_get(self, request):
        async with self.lock:
            notes = await self.work(self._read_notes)
            return web.json_response(
                {"ok": True, "path": str(self.notes_path), "notes": notes}
            )

    async def notes_mutate(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        action = data.get("action", "add")
        async with self.lock:
            project = self.views["scene"]

            def _apply_note_action(notes):
                if action == "add":
                    text = str(data.get("text", "")).strip()
                    require(bool(text), "$.text", "メモ内容を入力してください")
                    frame = int(data.get("frame", 0))
                    require(0 <= frame < project.frames, "$.frame", "フレーム範囲外です")
                    end_frame = data.get("endFrame")
                    if end_frame is not None:
                        end_frame = int(end_frame)
                        require(
                            frame <= end_frame < project.frames,
                            "$.endFrame",
                            "終了フレームが範囲外です",
                        )
                    point = data.get("point")
                    if point is not None:
                        require(
                            isinstance(point, list)
                            and len(point) == 2
                            and all(
                                isinstance(v, (int, float))
                                and not isinstance(v, bool)
                                and 0.0 <= float(v) <= 1.0
                                for v in point
                            ),
                            "$.point",
                            "座標は [0..1, 0..1] で指定してください",
                        )
                        point = [round(float(point[0]), 4), round(float(point[1]), 4)]
                    hit = data.get("hit")
                    if hit is not None:
                        require(isinstance(hit, dict), "$.hit", "hit はオブジェクトで指定してください")
                        hit = {
                            "node": str(hit.get("node", ""))[:120],
                            "material": str(hit.get("material", ""))[:120],
                        }
                    shot = self._shot_for(frame)
                    note = {
                        "id": f"n_{secrets.token_hex(4)}",
                        "frame": frame,
                        "endFrame": end_frame,
                        "point": point,
                        "hit": hit,
                        "text": text,
                        "status": "open",
                        "shot": shot["camera"],
                        "barBeat": self._beat_label_for(frame),
                        "createdAt": round(time.time(), 2),
                    }
                    notes.append(note)
                    notes.sort(key=lambda x: (int(x.get("frame", 0)), float(x.get("createdAt", 0))))
                    return notes, True
                if action in ("update", "resolve"):
                    nid = data.get("id")
                    found = next((n for n in notes if n.get("id") == nid), None)
                    require(found is not None, "$.id", "指定されたメモがありません")
                    if action == "resolve":
                        found["status"] = "resolved"
                    else:
                        if "text" in data:
                            t = str(data["text"]).strip()
                            require(bool(t), "$.text", "メモ内容を入力してください")
                            found["text"] = t
                        if "status" in data:
                            st = str(data["status"])
                            require(st in ("open", "proposed", "resolved"), "$.status", "不正な状態です")
                            found["status"] = st
                    return notes, True
                if action == "delete":
                    nid = data.get("id")
                    before_len = len(notes)
                    notes = [n for n in notes if n.get("id") != nid]
                    require(len(notes) < before_len, "$.id", "指定されたメモがありません")
                    return notes, True
                if action == "clear_resolved":
                    filtered = [n for n in notes if n.get("status") != "resolved"]
                    return filtered, len(filtered) != len(notes)
                raise ValueError("action は add/update/resolve/delete/clear_resolved のいずれかです")

            notes = await self.work(self._mutate_notes_locked, _apply_note_action)
        await self.broadcast()
        return web.json_response({"ok": True, "path": str(self.notes_path), "notes": notes})

    def _eval_expressions_at(self, frame):
        out = {}
        for name, node in (self.doc.get("nodes") or {}).items():
            exprs = node.get("expressions")
            if not isinstance(exprs, dict):
                continue
            node_vals = {}
            for ename, spec in exprs.items():
                if isinstance(spec, (int, float)) and not isinstance(spec, bool):
                    val = float(spec)
                elif isinstance(spec, dict) and isinstance(spec.get("keys"), list) and spec["keys"]:
                    valid_keys = [
                        (float(k["frame"]), float(k["value"]))
                        for k in spec["keys"]
                        if isinstance(k, dict)
                        and isinstance(k.get("frame"), (int, float))
                        and not isinstance(k.get("frame"), bool)
                        and isinstance(k.get("value"), (int, float))
                        and not isinstance(k.get("value"), bool)
                    ]
                    if not valid_keys:
                        continue
                    valid_keys.sort(key=lambda kv: kv[0])
                    interp = str(spec.get("interpolation", "LINEAR")).upper()
                    if frame <= valid_keys[0][0]:
                        val = valid_keys[0][1]
                    elif frame >= valid_keys[-1][0]:
                        val = valid_keys[-1][1]
                    else:
                        val = valid_keys[0][1]
                        for i in range(len(valid_keys) - 1):
                            af, av = valid_keys[i]
                            bf, bv = valid_keys[i + 1]
                            if af <= frame <= bf:
                                if interp == "STEP":
                                    val = bv if frame == bf else av
                                else:
                                    span = bf - af
                                    t = 0.0 if span == 0 else (frame - af) / span
                                    val = av * (1.0 - t) + bv * t
                                break
                else:
                    continue
                if abs(val) > 1e-4:
                    node_vals[ename] = round(val, 3)
            if node_vals:
                out[name] = node_vals
        return out

    def _build_context(self, frame, in_frame=None, out_frame=None, note_id=None, export=False, host_url=None):
        project = self.views["scene"]
        notes = self._read_notes()
        selected_note = None
        if note_id:
            selected_note = next((n for n in notes if n.get("id") == note_id), None)
            require(selected_note is not None, "$.note", "指定されたメモがありません")
            frame = int(selected_note["frame"])
            if selected_note.get("endFrame") is not None:
                in_frame = int(selected_note["frame"])
                out_frame = int(selected_note["endFrame"])
            else:
                in_frame = None
                out_frame = None
        frame = max(0, min(project.frames - 1, int(frame)))
        if in_frame is not None:
            in_frame = max(0, min(project.frames - 1, int(in_frame)))
        if out_frame is not None:
            out_frame = max(0, min(project.frames - 1, int(out_frame)))
            if in_frame is not None and out_frame < in_frame:
                in_frame, out_frame = out_frame, in_frame

        shot = self._shot_for(frame)
        cam_name = shot["camera"]
        cam_value = (self.doc.get("cameras") or {}).get(cam_name)
        cam_pointer = "/cameras/" + str(cam_name).replace("~", "~0").replace("/", "~1")
        captions = [
            c["text"]
            for c in (self.editorial.get("captions") or [])
            if c["start"] <= frame < c["end"]
        ]
        exprs = self._eval_expressions_at(frame)
        open_notes = [n for n in notes if n.get("status", "open") != "resolved"]
        target_notes = [selected_note] if selected_note is not None else open_notes

        export_paths = None
        if export:
            ctx_dir = self.path.parent / ".studio" / "context"
            ctx_dir.mkdir(parents=True, exist_ok=True)
            sample_frames = [frame]
            if in_frame is not None and out_frame is not None and out_frame > in_frame:
                mid = (in_frame + out_frame) // 2
                sample_frames = sorted({in_frame, mid, out_frame})
            image_paths = []
            draft_view = self.views["draft"]
            for sf in sample_frames:
                raw_rgba, _, _ = self.pixels("draft", sf)
                img_path = ctx_dir / f"frame_{sf:04d}.png"
                Image.frombytes("RGBA", (draft_view.w, draft_view.h), raw_rgba).convert("RGB").save(
                    img_path, format="PNG"
                )
                image_paths.append(str(img_path))
            export_paths = {"markdown": str(ctx_dir / "latest.md"), "images": image_paths}

        studio_url = host_url or self.server_url or "http://127.0.0.1:8765"
        sec = frame / float(project.fps)
        bar_beat = self._beat_label_for(frame)
        range_str = (
            f"f{in_frame}..f{out_frame} ({in_frame / project.fps:.2f}s..{out_frame / project.fps:.2f}s)"
            if (in_frame is not None and out_frame is not None)
            else f"f{frame} ({sec:.2f}s)"
        )
        lines = [
            f"# cpu-render Studio AI コンテキスト (gen={self.generation})",
            f"- **台本**: `{self.path}`",
            f"- **Studio URL**: {studio_url}",
            f"- **注目位置**: `{range_str}`" + (f" / 拍 `{bar_beat}`" if bar_beat else ""),
            f"- **ショット**: `{cam_name}` (start=f{shot['start']}, intent=`{shot.get('intent', '')}`)",
            f"- **カメラ (`{cam_pointer}`)**: `{json.dumps(cam_value, ensure_ascii=False)}`",
        ]
        if exprs:
            lines.append(f"- **現在の表情ウェイト**: `{json.dumps(exprs, ensure_ascii=False)}`")
        if captions:
            lines.append(f"- **字幕**: {' / '.join(captions)}")
        if export_paths and export_paths["images"]:
            lines.append(f"- **プレビュー画像**: {', '.join(f'`{p}`' for p in export_paths['images'])}")
        quality = None
        try:
            quality = self._check_frame(frame)
        except Exception:
            quality = None
        if quality:
            q_findings = quality.get("findings") or []
            face_summaries = []
            for fc in quality.get("faces") or []:
                ins = fc.get("insideFraction")
                luma = fc.get("meanLinearLuma")
                part = f"{fc['node']}: inside={ins:.2f}" if ins is not None else fc["node"]
                if luma is not None:
                    part += f", luma={luma:.3f}"
                face_summaries.append(part)
            if q_findings:
                codes = ", ".join(
                    f"{item['code']}" + (f"({item['node']})" if item.get("node") else "")
                    for item in q_findings
                )
                lines.append(f"- **⚠ 自動品質警告**: `{codes}`" + (f" ({'; '.join(face_summaries)})" if face_summaries else ""))
            elif face_summaries:
                lines.append(f"- **自動品質診断**: OK ({'; '.join(face_summaries)})")
        if target_notes:
            lines.append("\n## 赤入れメモ / 修正指示")
            for n in target_notes:
                nf = n["frame"]
                nr = f"f{nf}..f{n['endFrame']}" if n.get("endFrame") is not None else f"f{nf}"
                pt = f" point=({n['point'][0]:.2f},{n['point'][1]:.2f})" if n.get("point") else ""
                hit_info = n.get("hit") or {}
                hit_s = (
                    f" hit={hit_info.get('node', '')}/{hit_info.get('material', '')}"
                    if hit_info.get("node")
                    else ""
                )
                lines.append(
                    f"- `[{n['id']}]` ({nr}, shot=`{n.get('shot', '')}`, status=`{n.get('status', 'open')}`{pt}{hit_s}): {n['text']}"
                )
        lines.extend(
            [
                "\n## AI からの返答・試着方法",
                f"- 撮影 5 領域（カメラ・ライト・表情・ショット時刻・余白）の修正は `base_generation={self.generation}` の **RFC6902 JSON Patch 配列** で返すか、次を実行して Studio の B へ自動試着（A 自動固定）してください:",
                f"```bash\npython3 cli.py studio-propose --url {studio_url} --base-generation {self.generation} --title \"修正内容\" --frame {frame} --patch '[...]'\n```",
            ]
        )
        markdown = "\n".join(lines) + "\n"
        if export_paths:
            Path(export_paths["markdown"]).write_text(markdown, encoding="utf-8")

        return {
            "ok": True,
            "generation": self.generation,
            "scenePath": str(self.path),
            "studioUrl": studio_url,
            "range": {
                "frame": frame,
                "in": in_frame,
                "out": out_frame,
                "seconds": round(sec, 3),
                "barBeat": bar_beat,
            },
            "shot": shot,
            "camera": {"name": cam_name, "pointer": cam_pointer, "value": cam_value},
            "activeExpressions": exprs,
            "captions": captions,
            "quality": quality,
            "notes": target_notes,
            "exportPaths": export_paths,
            "markdown": markdown,
        }

    def _check_frame(self, frame):
        from diagnostics import Frame, target_scene
        import shot_quality

        view = self.views["draft"]
        frame = max(0, min(view.frames - 1, int(frame)))
        cached = self.check_cache.get(frame)
        if cached is not None:
            return cached
        scene, local_idx = target_scene(view, frame)
        info = shot_quality.measure(scene, local_idx)
        # ビューポートオーバーレイ用に顔の正規化投影ボックス [l, t, r, b] も計算
        face_boxes = []
        if info.get("faces"):
            fr = Frame(scene, local_idx)
            _, shot, cam, transforms, visible, active, _, _ = scene.frame_inputs(local_idx)
            by_node = {fc["node"]: fc for fc in info["faces"]}
            for key, model in scene.node_models.items():
                if key not in by_node or not visible.get(key):
                    continue
                world = transforms[key].copy()
                _, pose, offset = scene.actor(
                    key,
                    active[key],
                    scene.expression_inputs(key, local_idx, cam),
                    world=world,
                    frame=local_idx,
                )
                world[:3, 3] += world[:3, 1] * offset
                quad = shot_quality.face_quad(model, world, pose)
                if quad is None:
                    continue
                hom = np.column_stack((quad, np.ones(4))) @ fr.mvp.T
                poly = shot_quality.clip(list(hom), lambda p: p[3] - 1e-6)
                if not poly:
                    continue
                xs = [(p[0] / p[3] + 1.0) * 0.5 for p in poly]
                ys = [(1.0 - p[1] / p[3]) * 0.5 for p in poly]
                face_boxes.append(
                    {
                        "node": key,
                        "insideFraction": round(float(by_node[key]["insideFraction"]), 4),
                        "box": [
                            round(float(min(xs)), 4),
                            round(float(min(ys)), 4),
                            round(float(max(xs)), 4),
                            round(float(max(ys)), 4),
                        ],
                    }
                )
        result = {
            "ok": True,
            "generation": self.generation,
            "frame": frame,
            "camera": info["camera"],
            "cameraTarget": self._eval_camera_target(scene, local_idx),
            "whiteFraction": round(float(info["whiteFraction"]), 4),
            "faces": [
                {
                    **fc,
                    "insideFraction": round(float(fc["insideFraction"]), 4),
                    "meanLinearLuma": round(float(fc["meanLinearLuma"]), 4)
                    if fc.get("meanLinearLuma") is not None
                    else None,
                    "whiteFraction": round(float(fc["whiteFraction"]), 4)
                    if fc.get("whiteFraction") is not None
                    else None,
                }
                for fc in info["faces"]
            ],
            "faceBoxes": face_boxes,
            "findings": info["findings"],
        }
        self.check_cache[frame] = result
        return result

    def _scan_timeline(self):
        if self.scan_cache is not None:
            return self.scan_cache
        view = self.views["draft"]
        n = view.frames
        samples = set()
        shots = view.shots
        for idx, s in enumerate(shots):
            st = max(0, min(n - 1, int(s["start"])))
            en = max(st, min(n - 1, int(shots[idx + 1]["start"]) - 1 if idx + 1 < len(shots) else n - 1))
            samples.add(st)
            samples.add((st + en) // 2)
            samples.add(en)
        step = max(1, n // 18)
        for f in range(0, n, step):
            samples.add(f)
        warnings = []
        for f in sorted(samples):
            res = self._check_frame(f)
            if res["findings"]:
                warnings.append(
                    {
                        "frame": f,
                        "camera": res["camera"],
                        "findings": res["findings"],
                        "faces": res["faces"],
                    }
                )
        self.scan_cache = {
            "ok": True,
            "generation": self.generation,
            "sampledFrames": len(samples),
            "warningCount": len(warnings),
            "warnings": warnings,
        }
        return self.scan_cache

    def _inspect_point(self, frame, u, v):
        from diagnostics import Frame, target_scene

        view = self.views["draft"]
        frame = max(0, min(view.frames - 1, int(frame)))
        u_c = max(0.0, min(1.0, float(u)))
        v_c = max(0.0, min(1.0, float(v)))
        scene, local_idx = target_scene(view, frame)
        fr = Frame(scene, local_idx)
        x = max(0, min(scene.w - 1, int(round(u_c * (scene.w - 1)))))
        y = max(0, min(scene.h - 1, int(round(v_c * (scene.h - 1)))))
        obj = int(fr.channels["objectId"][y, x])
        mat = int(fr.channels["materialId"][y, x])
        hit = None
        if obj:
            mat_entry = fr.materials.get(mat)
            mat_name = (
                (mat_entry.get("name") or (f"slot_{mat_entry['slot']}" if mat_entry.get("slot") is not None else ""))
                if isinstance(mat_entry, dict)
                else str(mat_entry or "")
            )
            hit = {
                "node": fr.objects[obj],
                "material": mat_name,
                "depth": round(float(fr.pixels["depth"][y, x]), 4),
                "rgb": [int(c) for c in fr.rgb[y, x].tolist()],
                "albedo": [round(float(c), 3) for c in fr.pixels["albedo"][y, x].tolist()],
            }
        return {
            "ok": True,
            "generation": self.generation,
            "frame": frame,
            "u": round(u_c, 4),
            "v": round(v_c, 4),
            "pixel": [x, y],
            "rgb": [int(c) for c in fr.rgb[y, x].tolist()],
            "hit": hit,
        }

    async def check_get(self, request):
        q = request.query
        scan = q.get("scan") in ("1", "true", "yes")
        async with self.lock:
            if scan:
                payload = await self.work(self._scan_timeline)
            else:
                frame = int(q.get("frame", "0"))
                payload = await self.work(self._check_frame, frame)
        return web.json_response(payload)

    async def inspect_get(self, request):
        q = request.query
        frame = int(q.get("frame", "0"))
        require("u" in q and "v" in q, "$.pixel", "正規化座標 u, v (0..1) が必要です")
        u, v = float(q["u"]), float(q["v"])
        require(0.0 <= u <= 1.0 and 0.0 <= v <= 1.0, "$.pixel", "u, v は 0〜1 の範囲で指定してください")
        async with self.lock:
            payload = await self.work(self._inspect_point, frame, u, v)
        return web.json_response(payload)

    async def context_get(self, request):
        q = request.query
        if q.get("export") in ("1", "true", "yes"):
            raise web.HTTPMethodNotAllowed("GET", ["POST"])
        frame = int(q.get("frame", "0"))
        in_f = int(q["in"]) if "in" in q and q["in"] != "" else None
        out_f = int(q["out"]) if "out" in q and q["out"] != "" else None
        note_id = q.get("note") or None
        host_url = f"http://{request.host}"
        async with self.lock:
            payload = await self.work(
                self._build_context, frame, in_f, out_f, note_id, False, host_url
            )
        return web.json_response(payload)

    async def context_export(self, request):
        data = {}
        if request.can_read_body:
            raw = await request.text()
            if raw.strip():
                data = json.loads(raw)
                require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        q = request.query
        frame_val = data.get("frame", q.get("frame", 0))
        frame = int(frame_val if frame_val is not None else 0)
        in_raw = data.get("in", data.get("inFrame", q.get("in")))
        out_raw = data.get("out", data.get("outFrame", q.get("out")))
        in_f = int(in_raw) if in_raw not in (None, "") else None
        out_f = int(out_raw) if out_raw not in (None, "") else None
        note_id = data.get("note", data.get("noteId", q.get("note"))) or None
        host_url = f"http://{request.host}"
        async with self.lock:
            payload = await self.work(
                self._build_context, frame, in_f, out_f, note_id, True, host_url
            )
        return web.json_response(payload)

    async def _apply_proposal_locked(
        self,
        *,
        title,
        patch=None,
        candidate=None,
        note_ids=(),
        focus_frame=None,
        auto_pin=True,
        kind="patch",
    ):
        project = self.views["scene"]
        if focus_frame is not None:
            focus_frame = max(0, min(project.frames - 1, int(focus_frame)))
        note_ids = list(note_ids or [])
        if note_ids:
            await self.work(self._read_notes)
        grid = self.leaves(project)[0].music_grid
        if candidate is None:
            candidate = self.history.candidate(patch, grid)
            effective_patch = patch
        else:
            effective_patch = difference(self.history.current, candidate)
        require(
            candidate != self.history.current,
            "$.patch",
            "現在の台本から変更点がありません",
        )
        span = (
            affected_range(effective_patch, candidate, before_doc=self.history.current)
            if patch is not None
            else None
        )
        if span is not None and isinstance(project, ProfileView):
            _, ex_start, ex_end = project.parts[0]
            lo = max(span[0], ex_start)
            hi = min(span[1], ex_end - 1)
            span = [lo - ex_start, hi - ex_start] if lo <= hi else None

        saved_reference, saved_reference_source = self.reference, self.reference_source
        prev_current = self.history.current
        prev_future = list(self.history.future)

        def apply_with_pin():
            old_reference, old_source = self.reference, self.reference_source
            if auto_pin:
                self.reference = {
                    k: v for k, v in self.views.items() if not k.startswith("A.")
                }
                self.reference_source = self.history.bytes()
            try:
                self.edited(candidate)
            except BaseException:
                self.reference, self.reference_source = old_reference, old_source
                raise

        await self.work(apply_with_pin)
        self.history.accept(candidate)
        self.external_update = False
        if note_ids:
            def _mark_proposed(notes):
                changed = False
                for n in notes:
                    if n.get("id") in note_ids and n.get("status") == "open":
                        n["status"] = "proposed"
                        changed = True
                return notes, changed

            try:
                await self.work(self._mutate_notes_locked, _mark_proposed)
            except BaseException:
                def _rollback():
                    self.reference = saved_reference
                    self.reference_source = saved_reference_source
                    self.edited(prev_current)

                await self.work(_rollback)
                self.history.current = self.history.past.pop()
                self.history.future = prev_future
                raise

        self.active_proposal = {
            "title": title,
            "kind": kind,
            "noteIds": note_ids,
            "focusFrame": focus_frame,
            "affectedRange": span,
            "patchCount": len(effective_patch) if isinstance(effective_patch, list) else 0,
            "generation": self.generation,
            "historyHash": hashlib.sha256(self.history.bytes()).hexdigest(),
            "pastLen": len(self.history.past),
            "reverted": False,
        }
        self._wake_prerender()
        return {
            "ok": True,
            "generation": self.generation,
            "proposal": self.active_proposal,
            "patch": effective_patch,
            **self.history.state(),
        }

    async def proposal_apply(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if self.active_proposal is not None:
                raise web.HTTPConflict(
                    text="未決の提案があります。先に採用または差し戻しを行ってください"
                )
            req_gen = data.get("generation", data.get("base_generation"))
            if req_gen != self.generation:
                raise web.HTTPConflict(
                    text="シーンが更新されました。最新のコンテキストを取得してください"
                )
            title = str(data.get("title", "AI 提案パッチ")).strip() or "AI 提案パッチ"
            patch = data.get("patch")
            note_ids = data.get("noteIds") or data.get("note_ids") or []
            require(isinstance(note_ids, list), "$.noteIds", "noteIds は配列で指定してください")
            focus_frame = data.get("focusFrame", data.get("frame"))
            auto_pin = bool(data.get("autoPin", True))
            state = await self._apply_proposal_locked(
                title=title,
                patch=patch,
                note_ids=note_ids,
                focus_frame=focus_frame,
                auto_pin=auto_pin,
                kind="patch",
            )
        await self.broadcast()
        return web.json_response(state)

    def _compute_fit_face_patch(self, frame, margin=0.14):
        from diagnostics import target_scene
        import shot_quality

        view = self.views["draft"]
        frame = max(0, min(view.frames - 1, int(frame)))
        scene, local_idx = target_scene(view, frame)
        _, shot, cam_eval, transforms, visible, active, _, _ = scene.frame_inputs(local_idx)
        cam_name = shot["camera"]
        cam_doc = (self.doc.get("cameras") or {}).get(cam_name)
        require(isinstance(cam_doc, dict), "$.camera", f"カメラ {cam_name} が見つかりません")

        subjects = set(shot.get("subjects", []))
        for key in scene.order:
            if scene.nodes[key].get("parent") in subjects:
                subjects.add(key)

        quads = []
        for key, model in scene.node_models.items():
            if not visible.get(key) or (subjects and key not in subjects):
                continue
            world = transforms[key].copy()
            _, pose, offset = scene.actor(
                key,
                active[key],
                scene.expression_inputs(key, local_idx, cam_eval),
                world=world,
                frame=local_idx,
            )
            world[:3, 3] += world[:3, 1] * offset
            quad = shot_quality.face_quad(model, world, pose)
            if quad is not None:
                quads.append((key, quad))
        require(bool(quads), "$.face", "現在フレームに顔ボーンを持つ被写体が見つかりません")

        all_pts = np.vstack([q for _, q in quads])
        face_center = np.mean(all_pts, axis=0)
        face_top = float(np.max(all_pts[:, 1]))
        face_bot = float(np.min(all_pts[:, 1]))
        face_h = max(0.12, face_top - face_bot)
        face_rad = float(np.max(np.linalg.norm(all_pts - face_center, axis=1)))

        has_motion = bool(cam_doc.get("motion"))
        has_target_node = bool(cam_doc.get("targetNode"))
        static_eye = (
            isinstance(cam_doc.get("eye"), list)
            and len(cam_doc["eye"]) == 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in cam_doc["eye"])
        )
        static_target = (
            isinstance(cam_doc.get("target"), list)
            and len(cam_doc["target"]) == 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in cam_doc["target"])
        )

        # 軌道キー付き・targetNode 参照付きカメラは位置を直接上書きせず、スカラー FOV のみ広角側へ補正する
        if has_motion or has_target_node or not (static_eye and static_target):
            cur_fov = cam_doc.get("fov")
            require(
                isinstance(cur_fov, (int, float)) and not isinstance(cur_fov, bool),
                "$.camera",
                "軌道キー／ノード参照付きカメラのため自動フレーミングできません（詳細編集またはAIへ指示してください）",
            )
            cur_fov_f = float(cur_fov)
            require(
                cur_fov_f < 68.0,
                "$.camera.fov",
                "現在の FOV は既に上限（68°）以上のため自動補正できません",
            )
            next_fov = round(min(68.0, max(cur_fov_f + 8.0, 48.0)), 2)
            return (
                cam_name,
                [{"op": "replace", "path": address(["cameras", cam_name, "fov"]), "value": next_fov}],
            )

        eye = np.array(cam_doc["eye"], dtype=float)
        target = np.array(cam_doc["target"], dtype=float)
        ray = eye - target
        cur_dist = float(np.linalg.norm(ray))
        require(cur_dist > 1e-4, "$.camera", "カメラ位置と注視点が一致しています")
        ray_dir = ray / cur_dist

        fov_deg = float(cam_eval["fov"]) if isinstance(cam_eval, dict) and isinstance(cam_eval.get("fov"), (int, float)) else (
            float(cam_doc["fov"]) if isinstance(cam_doc.get("fov"), (int, float)) else 45.0
        )
        half_v = math.tan(math.radians(fov_deg) * 0.5)
        aspect = float(view.w) / max(1.0, float(view.h))
        half_h = half_v * aspect

        margin = max(0.08, min(0.32, float(margin)))
        intent = str(shot.get("intent", "")).lower()
        # 頭頂マージンを十分に残しつつ、バスト・全身では体も自然に残る注視点高さを算出
        if intent == "face":
            desired_target_y = float(face_center[1] - 0.12 * face_h)
            min_fill_ratio = 0.52
        elif intent == "bust":
            desired_target_y = float(face_center[1] - 0.55 * face_h)
            min_fill_ratio = 0.36
        else:
            desired_target_y = float(target[1] * 0.65 + (face_center[1] - 0.35 * face_h) * 0.35)
            min_fill_ratio = 0.32

        new_target = np.array(
            [
                float(target[0] * 0.35 + face_center[0] * 0.65),
                desired_target_y,
                float(target[2] * 0.35 + face_center[2] * 0.65),
            ],
            dtype=float,
        )

        # 顔クアッド全4頂点が [margin, 1-margin] 内に収まる最小カメラ距離を逆算
        up_ref = np.array([0.0, 1.0, 0.0], dtype=float)
        if abs(float(np.dot(ray_dir, up_ref))) > 0.98:
            up_ref = np.array([0.0, 0.0, 1.0], dtype=float)
        right = np.cross(up_ref, ray_dir)
        right /= max(float(np.linalg.norm(right)), 1e-9)
        up = np.cross(ray_dir, right)
        up /= max(float(np.linalg.norm(up)), 1e-9)

        safe_half = max(0.25, 1.0 - 2.0 * margin)
        req_dist = max(cur_dist, (face_rad * 1.35) / max(half_v * min_fill_ratio, 1e-4))
        for pt in all_pts:
            rel = pt - new_target
            depth_off = float(np.dot(rel, ray_dir))
            x_off = abs(float(np.dot(rel, right)))
            y_off = abs(float(np.dot(rel, up)))
            need_x = depth_off + x_off / max(half_h * safe_half, 1e-4)
            need_y = depth_off + y_off / max(half_v * safe_half, 1e-4)
            req_dist = max(req_dist, need_x, need_y)

        # 頭頂側には追加の余裕を持たせる
        top_rel = np.array([face_center[0], face_top + 0.35 * face_h, face_center[2]]) - new_target
        req_dist = max(
            req_dist,
            float(np.dot(top_rel, ray_dir)) + abs(float(np.dot(top_rel, up))) / max(half_v * (1.0 - margin), 1e-4),
        )
        req_dist = min(15.0, req_dist)
        new_eye = new_target + ray_dir * req_dist

        patch = [
            {
                "op": "replace",
                "path": address(["cameras", cam_name, "target"]),
                "value": [round(float(v), 4) for v in new_target],
            },
            {
                "op": "replace",
                "path": address(["cameras", cam_name, "eye"]),
                "value": [round(float(v), 4) for v in new_eye],
            },
        ]
        return cam_name, patch

    async def camera_fit_face(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if self.active_proposal is not None:
                raise web.HTTPConflict(
                    text="未決の提案があります。先に採用または差し戻しを行ってください"
                )
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            frame = int(data.get("frame", 0))
            margin = float(data.get("margin", 0.14))
            cam_name, patch = await self.work(self._compute_fit_face_patch, frame, margin)
            state = await self._apply_proposal_locked(
                title=f"🎯 顔ベスト収め ({cam_name})",
                patch=patch,
                focus_frame=frame,
                auto_pin=True,
                kind="fit_face",
            )
        await self.broadcast()
        return web.json_response(state)

    def _render_camera_preview(self, frame, cam_name, eye=None, target=None, fov=None):
        """ドラッグ・ホイール・スライダー操作中の超高速ライブプレビュー（履歴・キャッシュ不変）。"""
        from diagnostics import target_scene

        started = time.perf_counter()
        view = self.views["draft"]
        require(
            isinstance(frame, int) and not isinstance(frame, bool) and 0 <= frame < view.frames,
            "$.frame",
            "フレームが範囲外です",
        )
        scene, local_idx = target_scene(view, frame)
        cameras = scene.doc.get("cameras") or {}
        require(
            isinstance(cam_name, str) and cam_name in cameras,
            "$.camera",
            "指定されたカメラが存在しません",
        )
        if eye is not None:
            require(
                isinstance(eye, list)
                and len(eye) == 3
                and all(
                    isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(float(v))
                    for v in eye
                ),
                "$.eye",
                "eye は有限な 3 要素配列が必要です",
            )
        if target is not None:
            require(
                isinstance(target, list)
                and len(target) == 3
                and all(
                    isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(float(v))
                    for v in target
                ),
                "$.target",
                "target は有限な 3 要素配列が必要です",
            )
        if fov is not None:
            require(
                isinstance(fov, (int, float))
                and not isinstance(fov, bool)
                and math.isfinite(float(fov))
                and 1.0 <= float(fov) <= 179.0,
                "$.fov",
                "fov は 1〜179 の有限数値が必要です",
            )
        from scene import Values

        orig_cam = copy.deepcopy(cameras[cam_name])
        orig_values = scene.cameras.get(cam_name)
        try:
            cam = copy.deepcopy(orig_cam)
            if eye is not None:
                cam["eye"] = [float(v) for v in eye]
            if target is not None:
                cam["target"] = [float(v) for v in target]
            if fov is not None:
                cam["fov"] = float(fov)
            cameras[cam_name] = cam
            has_target_ref = cam.get("targetNode") is not None or "follow" in cam
            scene.cameras[cam_name] = Values(
                cam,
                {
                    "eye": [0, 1, 4],
                    "target": [0, 0, 0] if has_target_ref else [0, 1, 0],
                    "fov": 40,
                },
                f"$.cameras.{cam_name}",
                scene.frames,
            )
            rgb = scene.frame(local_idx)
        finally:
            cameras[cam_name] = orig_cam
            if orig_values is not None:
                scene.cameras[cam_name] = orig_values
        rgba = np.empty((*rgb.shape[:2], 4), np.uint8)
        rgba[:, :, :3], rgba[:, :, 3] = rgb, 255
        elapsed = (time.perf_counter() - started) * 1000
        return rgba.tobytes(), int(rgb.shape[1]), int(rgb.shape[0]), elapsed

    async def camera_preview(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock.acquire_priority(Priority.P0):
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            body, w, h, elapsed = await self.work(
                self._render_camera_preview,
                data.get("frame", 0),
                data.get("camera"),
                data.get("eye"),
                data.get("target"),
                data.get("fov"),
                priority=Priority.P0,
            )
            return web.Response(
                body=body,
                content_type="application/octet-stream",
                headers={
                    "Cache-Control": "no-store",
                    "X-Studio-Width": str(w),
                    "X-Studio-Height": str(h),
                    "X-Studio-Ms": f"{elapsed:.3f}",
                },
            )

    def _list_layout_targets(self):
        doc = self.doc if isinstance(self.doc, dict) else {}
        nodes_out = []
        raw_nodes = doc.get("nodes")
        if isinstance(raw_nodes, dict):
            for name, spec in raw_nodes.items():
                if not isinstance(spec, dict):
                    continue
                if "model" in spec:
                    kind = "model"
                elif "shape" in spec:
                    kind = "shape"
                else:
                    kind = "group"
                raw_tr = spec.get("translation")
                if (
                    isinstance(raw_tr, list)
                    and len(raw_tr) == 3
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw_tr)
                ):
                    tr = [round(float(v), 4) for v in raw_tr]
                else:
                    tr = [0.0, 0.0, 0.0]
                raw_rot = spec.get("rotation")
                if (
                    isinstance(raw_rot, list)
                    and len(raw_rot) == 4
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw_rot)
                ):
                    rot = [round(float(v), 5) for v in raw_rot]
                else:
                    rot = [0.0, 0.0, 0.0, 1.0]
                nodes_out.append(
                    {
                        "name": name,
                        "kind": kind,
                        "shape": spec.get("shape"),
                        "parent": spec.get("parent"),
                        "translation": tr,
                        "rotation": rot,
                    }
                )
        lights_out = []
        raw_lights = doc.get("lights")
        if isinstance(raw_lights, list):
            for idx, spec in enumerate(raw_lights):
                if not isinstance(spec, dict):
                    continue
                raw_pos = spec.get("position")
                if (
                    isinstance(raw_pos, list)
                    and len(raw_pos) == 3
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw_pos)
                ):
                    pos = [round(float(v), 4) for v in raw_pos]
                else:
                    pos = [0.0, 2.0, 2.0]
                raw_tgt = spec.get("target")
                if (
                    isinstance(raw_tgt, list)
                    and len(raw_tgt) == 3
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw_tgt)
                ):
                    tgt = [round(float(v), 4) for v in raw_tgt]
                else:
                    tgt = None
                lights_out.append(
                    {
                        "index": idx,
                        "id": spec.get("id") or f"light_{idx}",
                        "name": spec.get("id") or spec.get("name") or f"light_{idx}",
                        "type": spec.get("type", "point"),
                        "position": pos,
                        "target": tgt,
                    }
                )
        return {
            "ok": True,
            "generation": self.generation,
            "nodes": nodes_out,
            "lights": lights_out,
        }

    async def layout_targets_get(self, request):
        async with self.lock:
            payload = self._list_layout_targets()
        return web.json_response(payload)

    def _render_node_preview(
        self,
        frame,
        node=None,
        light=None,
        translation=None,
        rotation=None,
        position=None,
        target=None,
    ):
        from diagnostics import target_scene
        from lighting import defaults as light_defaults, fixed as light_fixed
        from scene import Values

        started = time.perf_counter()
        view = self.views["draft"]
        require(
            isinstance(frame, int) and not isinstance(frame, bool),
            "$.frame",
            "frame は整数が必要です",
        )
        frame = max(0, min(view.frames - 1, int(frame)))
        require(
            (node is not None) ^ (light is not None),
            "$.target",
            "node または light のどちらか一方を指定してください",
        )

        def _validate_vec(val, length, path, label):
            require(
                isinstance(val, list)
                and len(val) == length
                and all(
                    isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(float(v))
                    for v in val
                ),
                path,
                f"{label} は有限な {length} 要素配列が必要です",
            )
            return [float(v) for v in val]

        tr_vec = _validate_vec(translation, 3, "$.translation", "translation") if translation is not None else None
        rot_vec = None
        if rotation is not None:
            raw_rot = _validate_vec(rotation, 4, "$.rotation", "rotation")
            norm = math.sqrt(sum(v * v for v in raw_rot))
            require(norm > 1e-8, "$.rotation", "rotation クォータニオンは非ゼロが必要です")
            rot_vec = [v / norm for v in raw_rot]
        pos_vec = _validate_vec(position, 3, "$.position", "position") if position is not None else None
        tgt_vec = _validate_vec(target, 3, "$.target", "target") if target is not None else None

        scene, local_idx = target_scene(view, frame)
        if node is not None:
            require(
                isinstance(node, str) and node in scene.nodes,
                "$.node",
                f"ノード {node} が見つかりません",
            )
            orig_node = copy.deepcopy(scene.nodes[node])
            orig_transform = scene.transforms.get(node)
            try:
                patched = copy.deepcopy(orig_node)
                if tr_vec is not None:
                    patched["translation"] = tr_vec
                if rot_vec is not None:
                    patched["rotation"] = rot_vec
                scene.nodes[node] = patched
                scene.transforms[node] = Values(
                    patched,
                    {
                        "translation": [0, 0, 0],
                        "rotation": [0, 0, 0, 1],
                        "scale": [1, 1, 1],
                    },
                    f"$.nodes.{node}",
                    scene.frames,
                    quaternion_field="rotation",
                )
                rgb = scene.frame(local_idx)
            finally:
                scene.nodes[node] = orig_node
                if orig_transform is not None:
                    scene.transforms[node] = orig_transform
        else:
            lights_doc = scene.doc.get("lights")
            require(
                isinstance(lights_doc, list) and len(lights_doc) == len(scene.lights),
                "$.light",
                "シーンにライト定義がありません",
            )
            doc_idx = None
            if isinstance(light, int) and not isinstance(light, bool):
                if 0 <= light < len(lights_doc):
                    doc_idx = light
            elif isinstance(light, str):
                for idx, spec in enumerate(lights_doc):
                    if isinstance(spec, dict) and (
                        spec.get("id") == light
                        or spec.get("name") == light
                        or f"light_{idx}" == light
                    ):
                        doc_idx = idx
                        break
            require(
                doc_idx is not None,
                "$.light",
                f"ライト {light} が見つかりません",
            )
            target_id = lights_doc[doc_idx].get("id")
            scene_idx = next(
                (i for i, (sp, _vals) in enumerate(scene.lights) if sp.get("id") == target_id),
                doc_idx if doc_idx < len(scene.lights) else None,
            )
            require(
                scene_idx is not None,
                "$.light",
                f"ライト {light} がシーンに見つかりません",
            )
            orig_spec = copy.deepcopy(lights_doc[doc_idx])
            orig_entry = scene.lights[scene_idx]
            try:
                patched = copy.deepcopy(orig_spec)
                if pos_vec is not None:
                    patched["position"] = pos_vec
                if tgt_vec is not None:
                    patched["target"] = tgt_vec
                lights_doc[doc_idx] = patched
                scene.lights[scene_idx] = (
                    light_fixed(patched),
                    Values(patched, light_defaults(patched), f"$.lights[{doc_idx}]", scene.frames),
                )
                rgb = scene.frame(local_idx)
            finally:
                lights_doc[doc_idx] = orig_spec
                scene.lights[scene_idx] = orig_entry

        rgba = np.empty((*rgb.shape[:2], 4), np.uint8)
        rgba[:, :, :3], rgba[:, :, 3] = rgb, 255
        elapsed = (time.perf_counter() - started) * 1000
        return rgba.tobytes(), int(rgb.shape[1]), int(rgb.shape[0]), elapsed

    async def node_preview(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock.acquire_priority(Priority.P0):
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            body, w, h, elapsed = await self.work(
                self._render_node_preview,
                data.get("frame", 0),
                data.get("node"),
                data.get("light"),
                data.get("translation"),
                data.get("rotation"),
                data.get("position"),
                data.get("target"),
                priority=Priority.P0,
            )
            return web.Response(
                body=body,
                content_type="application/octet-stream",
                headers={
                    "Cache-Control": "no-store",
                    "X-Studio-Width": str(w),
                    "X-Studio-Height": str(h),
                    "X-Studio-Ms": f"{elapsed:.3f}",
                },
            )

    _LOOK_META = {
        "studio": ("Studio 基準", "ニュートラル基準ライティング"),
        "cyber_neon": ("Cyber Neon", "寒色キー＋シアンリム＋強めブルーム"),
        "live_stage": ("Live Stage", "スポット主光＋マゼンタリム＋締まりビネット"),
        "sunset_warm": ("Sunset Warm", "ゴールデンアワー暖色キー＋柔らかブルーム"),
        "pastel_pop": ("Pastel Pop", "明るめ環境光＋軽やかパステルグレーディング"),
        "idol_sparkle": ("Idol Sparkle", "華やかハイライト＋暖色ハレーションのアイドルルック"),
        "cinematic_halation": ("Cinematic Halation", "シネマティック暖色ハレーション＋締まりコントラスト"),
    }

    def _list_looks(self):
        looks_dir = Path(__file__).with_name("looks")
        if not looks_dir.exists():
            return []
        order = list(self._LOOK_META.keys())
        names = [p.stem for p in looks_dir.glob("*.json") if builtin_look(p.stem)]
        names.sort(key=lambda n: (order.index(n) if n in order else 999, n))
        out = []
        for name in names:
            label, desc = self._LOOK_META.get(name, (name, "組み込みルックプリセット"))
            out.append({"name": name, "label": label, "description": desc})
        return out

    async def looks_get(self, request):
        return web.json_response({"ok": True, "looks": self._list_looks()})

    def _build_look_patch(self, name, doc=None):
        require(builtin_look(name), "$.look", "有効な組み込みルック名を指定してください")
        preset_path = Path(__file__).with_name("looks") / f"{name}.json"
        require(preset_path.exists(), "$.look", f"ルック {name} が見つかりません")
        preset = read_json(preset_path)
        require(isinstance(preset, dict), "$.look", "ルックファイルの形式が不正です")
        doc = self.history.current if doc is None else doc
        ops = []
        if isinstance(preset.get("light"), dict):
            safe_light = {
                k: v
                for k, v in preset["light"].items()
                if k in {"direction", "color", "ambient", "diffuse"}
            }
            if safe_light:
                if "light" not in doc:
                    ops.append({"op": "add", "path": "/light", "value": safe_light})
                else:
                    for k, v in safe_light.items():
                        op_kind = "replace" if k in doc["light"] else "add"
                        ops.append({"op": op_kind, "path": address(["light", k]), "value": v})
        if isinstance(preset.get("autoRim"), dict):
            safe_rim = {k: v for k, v in preset["autoRim"].items() if k in SAFE_AUTORIM_KEYS}
            if safe_rim:
                if "autoRim" not in doc or not isinstance(doc.get("autoRim"), dict):
                    ops.append({"op": "add" if "autoRim" not in doc else "replace", "path": "/autoRim", "value": safe_rim})
                else:
                    for k, v in safe_rim.items():
                        op_kind = "replace" if k in doc["autoRim"] else "add"
                        ops.append({"op": op_kind, "path": address(["autoRim", k]), "value": v})
        if isinstance(preset.get("post"), list):
            safe_post = [
                copy.deepcopy(entry)
                for entry in preset["post"]
                if isinstance(entry, dict)
                and entry.get("op") in SAFE_POST_OPS
                and not (set(entry) & FORBIDDEN_POST_KEYS)
            ]
            if safe_post:
                existing_post = doc.get("post")
                if isinstance(existing_post, list) and existing_post:
                    # 既存の post インデックス（例: timeline.tracks の /post/0/strength）と末尾 dither 制約を両立してマージ
                    merged_post = copy.deepcopy(existing_post)
                    has_trailing_dither = (
                        isinstance(merged_post[-1], dict) and merged_post[-1].get("op") == "dither"
                    )
                    dither_entry = merged_post.pop() if has_trailing_dither else None
                    for p_item in safe_post:
                        match_idx = next(
                            (
                                idx
                                for idx, cur in enumerate(merged_post)
                                if isinstance(cur, dict) and cur.get("op") == p_item["op"]
                            ),
                            None,
                        )
                        if match_idx is not None:
                            merged_post[match_idx].update(p_item)
                        else:
                            merged_post.append(p_item)
                    if dither_entry is not None:
                        merged_post.append(dither_entry)
                    ops.append({"op": "replace", "path": "/post", "value": merged_post})
                else:
                    ops.append(
                        {
                            "op": "replace" if "post" in doc else "add",
                            "path": "/post",
                            "value": safe_post,
                        }
                    )
        require(bool(ops), "$.look", "適用できるルック項目がありません")
        label = self._LOOK_META.get(name, (name, ""))[0]
        return label, ops

    async def look_try(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        name = str(data.get("name", "")).strip()
        async with self.lock:
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            auto_pin = True
            revert_prev_look = False
            base_doc = self.history.current
            if self.active_proposal is not None:
                prop = self.active_proposal
                current_hash = hashlib.sha256(self.history.bytes()).hexdigest()
                if (
                    prop.get("kind") == "look"
                    and not prop.get("reverted")
                    and self.history.past
                    and len(self.history.past) == prop.get("pastLen")
                    and current_hash == prop.get("historyHash")
                ):
                    revert_prev_look = True
                    base_doc = self.history.past[-1]
                    auto_pin = False
                else:
                    raise web.HTTPConflict(
                        text="未決の提案があります。先に採用または差し戻しを行ってください"
                    )
            # 先にルック名とパッチ生成を検証し、不正入力で直前の試着を壊さない
            label, patch = await self.work(self._build_look_patch, name, base_doc)
            saved_prev = None
            if revert_prev_look:
                saved_prev = (
                    self.active_proposal,
                    self.history.current,
                    list(self.history.past),
                    list(self.history.future),
                )
                prev_doc = self.history.past[-1]
                await self.work(self.edited, prev_doc)
                self.history.future.append(self.history.current)
                self.history.current = self.history.past.pop()
                self.active_proposal = None
            try:
                state = await self._apply_proposal_locked(
                    title=f"✨ ルック試着: {label}",
                    patch=patch,
                    auto_pin=auto_pin,
                    kind="look",
                )
            except BaseException:
                if saved_prev is not None:
                    prev_prop, prev_cur, prev_past, prev_fut = saved_prev
                    await self.work(self.edited, prev_cur)
                    self.history.current = prev_cur
                    self.history.past = prev_past
                    self.history.future = prev_fut
                    self.active_proposal = prev_prop
                raise
        await self.broadcast()
        return web.json_response(state)

    def _append_decision_log(self, entry):
        """採否判断を <scene_dir>/.cpu-render/decisions.jsonl へロック下で原子的に1行追記する。"""
        line = json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n"
        proc_lock = _notes_lock_for(self.decisions_path)
        with proc_lock:
            self.decisions_path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.decisions_path.with_name(f".{self.decisions_path.name}.lock")
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                with self.decisions_path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
                    fh.flush()
                    os.fsync(fh.fileno())
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)

    async def proposal_decide(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        decision = str(data.get("decision", "")).lower()
        require(
            decision in ("accept", "reject"),
            "$.decision",
            "decision は accept または reject を指定してください",
        )
        async with self.lock:
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            prop = self.active_proposal
            if not isinstance(prop, dict):
                raise web.HTTPConflict(text="未決の提案がありません")
            note_ids = list(prop.get("noteIds", []))
            if decision == "reject":
                if not prop.get("reverted"):
                    current_hash = hashlib.sha256(self.history.bytes()).hexdigest()
                    if (
                        not self.history.past
                        or len(self.history.past) != prop.get("pastLen")
                        or current_hash != prop.get("historyHash")
                    ):
                        raise web.HTTPConflict(
                            text="提案後に別の編集が行われたため自動差し戻しできません"
                        )
                    candidate = self.history.past[-1]
                    await self.work(self.edited, candidate)
                    self.history.future.append(self.history.current)
                    self.history.current = self.history.past.pop()
                    prop["reverted"] = True
                    prop["generation"] = self.generation
                if note_ids:
                    def _reopen_notes(notes):
                        changed = False
                        for n in notes:
                            if n.get("id") in note_ids and n.get("status") == "proposed":
                                n["status"] = "open"
                                changed = True
                        return notes, changed

                    await self.work(self._mutate_notes_locked, _reopen_notes)
            else:
                if prop.get("reverted"):
                    raise web.HTTPConflict(
                        text="この提案はすでに差し戻し途中です。再度差し戻しを実行してください"
                    )
                if note_ids:
                    def _resolve_notes(notes):
                        changed = False
                        for n in notes:
                            if n.get("id") in note_ids and n.get("status") != "resolved":
                                n["status"] = "resolved"
                                changed = True
                        return notes, changed

                    await self.work(self._mutate_notes_locked, _resolve_notes)
            decision_entry = {
                "timestamp": round(time.time(), 3),
                "generation": self.generation,
                "proposalKind": prop.get("kind", "patch"),
                "title": prop.get("title", ""),
                "decision": decision,
                "affectedRange": prop.get("affectedRange"),
                "patchCount": int(prop.get("patchCount", 0)),
                "scenePath": str(self.path),
            }
            await self.work(self._append_decision_log, decision_entry, priority=Priority.P1)
            self.active_proposal = None
            state = {
                "ok": True,
                "decision": decision,
                "generation": self.generation,
                **self.history.state(),
            }
        await self.broadcast()
        return web.json_response(state)

    def save_document(self):
        from tempfile import NamedTemporaryFile

        patch = self.history.state()["patch"]
        target = self.path
        # 完成品だけを交換し、外部エディターや別studioの更新を上書きしない。
        folder = os.open(target.parent, os.O_RDONLY)
        try:
            fcntl.flock(folder, fcntl.LOCK_EX)
            require(
                target.read_bytes() == self.history.source,
                "$.save",
                "外部で台本が更新されています。差分を保存し、外部台本を再読み込みしてください",
            )
            require(
                all(
                    self.stamp(path) == old for path, old in self.loaded_assets.items()
                ),
                "$.save",
                "参照素材が更新されています。台本を再読み込みしてください",
            )
            source = self.history.bytes()
            if patch:
                # キーの中間で退化するカメラも検査し、入力エラーを元台本へ保存しない。
                self.validate_profiles(self.views["scene"])
                self.validate_geometry(self.views["scene"], all_frames=True)
                require(
                    all(self.stamp(path) == old for path, old in self.loaded_assets.items()),
                    "$.save",
                    "検証中に参照素材が更新されています。台本を再読み込みしてください",
                )
                with NamedTemporaryFile(
                    dir=target.parent, prefix=".studio-", delete=False
                ) as output:
                    pending = Path(output.name)
                    try:
                        os.fchmod(output.fileno(), stat.S_IMODE(target.stat().st_mode))
                        output.write(source)
                        output.flush()
                        os.fsync(output.fileno())
                        require(
                            target.read_bytes() == self.history.source,
                            "$.save",
                            "保存中に台本が更新されました",
                        )
                        pending.replace(target)
                    finally:
                        pending.unlink(missing_ok=True)
                os.fsync(folder)
            self.history.source = source
            self.history.base = copy.deepcopy(self.history.current)
            self.source = source
            self.watched = self.watch_paths()
            return {
                "ok": True,
                "sha256": hashlib.sha256(source).hexdigest(),
                "savedPatch": patch,
            }
        finally:
            os.close(folder)

    async def save(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            state = await self.work(self.save_document)
        await self.broadcast()
        return web.json_response(state)

    async def discard(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            old_prop = self.active_proposal
            await self.work(self.load)
            self.active_proposal = None
            self.external_update = False
            if old_prop is not None:
                await self.work(self._revert_proposal_notes_best_effort, old_prop)
        await self.broadcast()
        return web.json_response({"ok": True, "generation": self.generation})

    async def select_profile(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            name = data.get("profile")
            require(
                name is None
                or isinstance(name, str)
                and name in self.doc.get("profiles", {}),
                "$.profile",
                "プロファイルがありません",
            )

            def change():
                old, reference = self.profile, self.reference
                self.profile = name
                try:
                    views, resources = self.build_views(self.history.bytes())
                    reference_doc = read_json(self.path, self.reference_source)
                    if name is not None and name not in reference_doc.get(
                        "profiles", {}
                    ):
                        reference_doc.setdefault("profiles", {})[name] = self.doc[
                            "profiles"
                        ][name]
                    self.reference, reference_resources = self.build_views(
                        encoded(reference_doc)
                    )
                    self.install(views)
                    self.resources = resources | reference_resources
                except BaseException:
                    self.profile, self.reference = old, reference
                    raise

            await self.work(change)
        await self.broadcast()
        return web.json_response({"ok": True, "generation": self.generation})

    async def broadcast(self):
        info = self.metadata()
        await asyncio.gather(
            *(ws.send_json(info) for ws in tuple(self.clients)), return_exceptions=True
        )

    async def watch(self):
        while True:
            await asyncio.sleep(0.2)
            if all(self.stamp(path) == stamp for path, stamp in self.watched.items()):
                continue
            try:
                if self.history.state()["dirty"]:
                    self.error = "外部の台本または素材が更新されました。未保存の編集を保持しています。保存前に差分を確認してください"
                    self.watched = {p: self.stamp(p) for p in self.watched}
                else:
                    prev_gen = self.generation
                    await self.reload(changed_only=True)
                    if self.generation != prev_gen:
                        self.external_update = True
                        old_prop = self.active_proposal
                        self.active_proposal = None
                        if old_prop is not None:
                            await self.work(self._revert_proposal_notes_best_effort, old_prop)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                self.error = str(exc)
                self.watched = {p: self.stamp(p) for p in self.watched}
            await self.broadcast()

    async def socket(self, request):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        try:
            await ws.send_json(self.metadata())
            self.clients.add(ws)
            async for _ in ws:
                pass
        finally:
            self.clients.discard(ws)
        return ws

    def _mark_draft_cached(self, frame):
        if 0 <= frame < len(self._draft_cached):
            self._draft_cached[frame] = 1
            self._draft_probed[frame] = 1

    def pixels(self, quality, frame):
        started = time.perf_counter()
        cache = self.caches[quality]
        key = cache.key(frame)
        if key in self.memory:
            self.memory.move_to_end(key)
            if quality == "draft":
                self._mark_draft_cached(frame)
            return self.memory[key], "memory", (time.perf_counter() - started) * 1000
        before = len(cache.hits)
        rgb = cache.fetch(frame)
        # FrameCacheの実行履歴は長時間のスクラブで増やし続けない。
        hit = len(cache.hits) > before
        cache.hits.clear()
        cache.misses.clear()
        rgba = np.empty((*rgb.shape[:2], 4), np.uint8)
        rgba[:, :, :3], rgba[:, :, 3] = rgb, 255
        body = rgba.tobytes()
        self.memory[key] = body
        self.memory_bytes += len(body)
        while self.memory_bytes > 96 * 2**20 and len(self.memory) > 1:
            _, old = self.memory.popitem(last=False)
            self.memory_bytes -= len(old)
        if quality == "draft":
            self._mark_draft_cached(frame)
        return body, "disk" if hit else "render", (time.perf_counter() - started) * 1000

    async def frame(self, request):
        try:
            index = int(request.query["frame"])
            generation = int(request.query["generation"])
            quality = request.query.get("quality", "draft")
            if request.query.get("take", "B") == "A":
                quality = "A." + quality
            elif request.query.get("take", "B") != "B":
                raise ValueError("takeはAまたはBです")
            prio = Priority.P0 if request.query.get("priority") == "0" else Priority.P1
        except (ValueError, KeyError) as exc:
            raise web.HTTPBadRequest(text="frame・generation が必要です") from exc
        async with self.lock.acquire_priority(prio):
            if generation != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            view = self.views.get(quality)
            if view is None or not 0 <= index < view.frames:
                raise web.HTTPBadRequest(text="品質またはコマ番号が範囲外です")
            body, hit, elapsed = await self.work(
                self.pixels, quality, index, priority=prio
            )
            content_type = "application/octet-stream"
            if request.query.get("format") == "png":

                def png():
                    image = Image.frombytes("RGBA", (view.w, view.h), body).convert(
                        "RGB"
                    )
                    out = io.BytesIO()
                    image.save(out, format="PNG")
                    return out.getvalue()

                body = await self.work(png, priority=prio)
                content_type = "image/png"
            return web.Response(
                body=body,
                content_type=content_type,
                headers={
                    "Cache-Control": "no-store",
                    "X-Studio-Cache": hit,
                    "X-Studio-Ms": f"{elapsed:.3f}",
                },
            )

    def _probe_draft_cache_chunk(self, expected_gen, limit=64):
        """SQLite 永続キャッシュ済みの draft コマをチャンク単位で検出し _draft_cached へ反映する。"""
        if self.generation != expected_gen or "draft" not in self.caches:
            return 0
        total = len(self._draft_cached)
        if self._draft_probe_cursor >= total:
            return 0
        cache = self.caches["draft"]
        known_keys = set(self.memory.keys())
        if cache.db is not None:
            with contextlib.closing(cache.db.execute("select key from frames")) as cur:
                known_keys.update(row[0] for row in cur.fetchall())
        probed = 0
        cursor = self._draft_probe_cursor
        while cursor < total and probed < limit:
            if not self._draft_probed[cursor]:
                if cache.key(cursor) in known_keys:
                    self._draft_cached[cursor] = 1
                self._draft_probed[cursor] = 1
                probed += 1
            cursor += 1
        self._draft_probe_cursor = cursor
        return probed

    def _draft_cache_runs(self):
        """キャッシュ済みフレームの連続区間 [[start, end_exclusive], ...] を返す。"""
        runs = []
        start = None
        for idx, val in enumerate(self._draft_cached):
            if val:
                if start is None:
                    start = idx
            elif start is not None:
                runs.append([start, idx])
                start = None
        if start is not None:
            runs.append([start, len(self._draft_cached)])
        return runs

    def cache_map_payload(self, include_status=True):
        total = len(self._draft_cached)
        cached_count = int(sum(self._draft_cached))
        payload = {
            "ok": True,
            "type": "cacheMap",
            "generation": self.generation,
            "totalFrames": total,
            "cachedCount": cached_count,
            "prerendering": bool(
                self.prerender_active and self.prerender_enabled and cached_count < total
            ),
            "enabled": bool(self.prerender_enabled),
            "playhead": int(self.prerender_playhead),
            "runs": self._draft_cache_runs(),
        }
        if include_status:
            payload["status"] = list(self._draft_cached)
        return payload

    async def broadcast_cache_map(self):
        if self.closed or not self.clients:
            return
        payload = self.cache_map_payload(include_status=False)
        await asyncio.gather(
            *(ws.send_json(payload) for ws in tuple(self.clients)),
            return_exceptions=True,
        )

    async def cache_map_get(self, request):
        gen_q = request.query.get("generation")
        async with self.lock.acquire_priority(Priority.P4):
            if gen_q is not None:
                try:
                    req_gen = int(gen_q)
                except ValueError as exc:
                    raise web.HTTPBadRequest(text="generation は整数で指定してください") from exc
                if req_gen != self.generation:
                    raise web.HTTPConflict(text="シーンが更新されました")
            total = len(self._draft_cached)
            if self._draft_probe_cursor < total and total <= 512:
                await self.work(
                    self._probe_draft_cache_chunk,
                    self.generation,
                    total,
                    priority=Priority.P4,
                )
            payload = self.cache_map_payload(include_status=True)
        return web.json_response(payload)

    async def prerender_control(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock.acquire_priority(Priority.P1):
            if "generation" in data and data["generation"] is not None:
                if data["generation"] != self.generation:
                    raise web.HTTPConflict(text="シーンが更新されました")
            if "enabled" in data:
                require(
                    isinstance(data["enabled"], bool),
                    "$.enabled",
                    "enabled は真偽値で指定してください",
                )
                self.prerender_enabled = data["enabled"]
                if not self.prerender_enabled:
                    self.prerender_active = False
            if "frame" in data and data["frame"] is not None:
                frame = data["frame"]
                require(
                    isinstance(frame, int) and not isinstance(frame, bool) and frame >= 0,
                    "$.frame",
                    "frame は 0 以上の整数で指定してください",
                )
                total = len(self._draft_cached)
                self.prerender_playhead = min(frame, max(0, total - 1)) if total else 0
            self._wake_prerender()
            total = len(self._draft_cached)
            cached_count = int(sum(self._draft_cached))
            return web.json_response(
                {
                    "ok": True,
                    "generation": self.generation,
                    "enabled": bool(self.prerender_enabled),
                    "playhead": int(self.prerender_playhead),
                    "prerendering": bool(
                        self.prerender_active and self.prerender_enabled and cached_count < total
                    ),
                }
            )

    def _pick_next_prerender_frame(self):
        total = len(self._draft_cached)
        if total <= 0:
            return None, None
        # P2: アクティブ提案の affectedRange を最優先で埋める
        prop = self.active_proposal
        if isinstance(prop, dict):
            aff = prop.get("affectedRange")
            if isinstance(aff, list) and len(aff) == 2:
                lo = max(0, min(total - 1, int(aff[0])))
                hi = max(lo, min(total - 1, int(aff[1])))
                for f in range(lo, hi + 1):
                    if not self._draft_cached[f]:
                        return f, Priority.P2
        # P3: プレイヘッド前方 → 先頭へ折り返して全コマを埋める
        head = max(0, min(total - 1, int(self.prerender_playhead)))
        for f in range(head, total):
            if not self._draft_cached[f]:
                return f, Priority.P3
        for f in range(0, head):
            if not self._draft_cached[f]:
                return f, Priority.P3
        return None, None

    def _prerender_one_frame(self, frame, expected_gen):
        if self.closed or self.generation != expected_gen or "draft" not in self.caches:
            return False
        if not (0 <= frame < len(self._draft_cached)) or self._draft_cached[frame]:
            return False
        self.pixels("draft", frame)
        return True

    async def prerender_loop(self):
        """1フレーム (~25ms) ずつドラフトキャッシュを先読みし、毎コマ間で P0/P1 へ譲る。"""
        self._loop = asyncio.get_running_loop()
        self._prerender_wake = asyncio.Event()
        last_push = 0.0
        rendered_since_push = 0
        while not self.closed:
            if not self.prerender_enabled or "draft" not in self.views:
                self.prerender_active = False
                self._prerender_wake.clear()
                try:
                    await asyncio.wait_for(self._prerender_wake.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass
                continue

            # 高優先 (P0/P1) の対話操作が待機・実行中なら即座に譲る
            if (
                self.scheduler.has_higher_priority(Priority.P2)
                or self.lock.has_higher_priority(Priority.P2)
                or self.lock.locked()
            ):
                await asyncio.sleep(0.015)
                continue

            expected_gen = self.generation
            if self._draft_probe_cursor < len(self._draft_cached):
                try:
                    async with self.lock.acquire_priority(Priority.P4):
                        if self.closed or not self.prerender_enabled or self.generation != expected_gen:
                            continue
                        await self.work(
                            self._probe_draft_cache_chunk,
                            expected_gen,
                            64,
                            priority=Priority.P4,
                        )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    await asyncio.sleep(0.05)
                await asyncio.sleep(0.005)
                continue

            target_frame, prio = self._pick_next_prerender_frame()
            if target_frame is None:
                if self.prerender_active or rendered_since_push > 0:
                    self.prerender_active = False
                    rendered_since_push = 0
                    await self.broadcast_cache_map()
                self._prerender_wake.clear()
                try:
                    await asyncio.wait_for(self._prerender_wake.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass
                continue

            self.prerender_active = True
            rendered = False
            try:
                async with self.lock.acquire_priority(prio):
                    if (
                        self.closed
                        or not self.prerender_enabled
                        or self.generation != expected_gen
                    ):
                        continue
                    rendered = await self.work(
                        self._prerender_one_frame,
                        target_frame,
                        expected_gen,
                        priority=prio,
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(0.05)
                continue

            if rendered:
                rendered_since_push += 1
                now = time.monotonic()
                if rendered_since_push >= 8 or (now - last_push) >= 0.25:
                    rendered_since_push = 0
                    last_push = now
                    await self.broadcast_cache_map()
            # 1フレーム毎に明示的に制御を譲り、P0/P1 の割り込みを即座に受け入れる
            await asyncio.sleep(0.005)

    def _encode_batch_frame(self, quality, index, fmt, jpeg_quality):
        body, _, _ = self.pixels(quality, index)
        view = self.views[quality]
        if fmt == "raw":
            return body, view.w, view.h
        img = Image.frombytes("RGBA", (view.w, view.h), body).convert("RGB")
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=jpeg_quality, optimize=False)
        return out.getvalue(), view.w, view.h

    async def frames_batch(self, request):
        """30fps 再生向けの先読みフレームバッチを返す (最大 30 コマ)。

        バイナリフレーミング (X-Studio-Framing: u32le-index-u32le-length-payload):
        各フレームにつき以下の構造を連続連結して返す:
          - uint32 little-endian: frame_index
          - uint32 little-endian: byte_length
          - byte_length バイト: JPEG (format=jpeg, 既定 quality=82) または RGBA (format=raw)
        """
        try:
            start = int(request.query["start"])
            count = int(request.query.get("count", "1"))
            generation = int(request.query["generation"])
            quality = request.query.get("quality", "draft")
            if request.query.get("take", "B") == "A":
                quality = "A." + quality
            elif request.query.get("take", "B") != "B":
                raise ValueError("takeはAまたはBです")
            fmt = request.query.get("format", "jpeg").lower()
            if fmt not in ("jpeg", "raw"):
                raise ValueError("format は jpeg または raw です")
            jpeg_quality = max(40, min(95, int(request.query.get("jpegQuality", "82"))))
        except (ValueError, KeyError) as exc:
            raise web.HTTPBadRequest(text="start・generation・有効な count/format が必要です") from exc

        if count < 1 or count > 30:
            raise web.HTTPBadRequest(text="count は 1〜30 の範囲で指定してください")

        async with self.lock.acquire_priority(Priority.P1):
            if generation != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            view = self.views.get(quality)
            if view is None or not 0 <= start < view.frames:
                raise web.HTTPBadRequest(text="品質または開始コマ番号が範囲外です")
            end = min(view.frames, start + count)
            w, h = view.w, view.h

        buf = bytearray()
        emitted = 0
        for idx in range(start, end):
            async with self.lock.acquire_priority(Priority.P1):
                if generation != self.generation:
                    raise web.HTTPConflict(text="シーンが更新されました")
                payload, w, h = await self.work(
                    self._encode_batch_frame,
                    quality,
                    idx,
                    fmt,
                    jpeg_quality,
                    priority=Priority.P1,
                )
            buf.extend(struct.pack("<II", idx, len(payload)))
            buf.extend(payload)
            emitted += 1
            if self.scheduler.has_higher_priority(Priority.P1) or self.lock.has_higher_priority(Priority.P1):
                await asyncio.sleep(0)

        return web.Response(
            body=bytes(buf),
            content_type="application/octet-stream",
            headers={
                "Cache-Control": "no-store",
                "X-Studio-Format": fmt,
                "X-Studio-Width": str(w),
                "X-Studio-Height": str(h),
                "X-Studio-Frame-Count": str(emitted),
                "X-Studio-Generation": str(generation),
                "X-Studio-Framing": "u32le-index-u32le-length-payload",
            },
        )

    def prepare_audio(self):
        if self.audio_meta is not None:
            return self.audio_meta
        project = self.views["scene"]
        from frame_cache import fingerprint

        parts = (
            project.parts
            if isinstance(project, Sequence)
            else [(project, 0, project.frames)]
        )
        signature = fingerprint(
            [
                project.fps,
                project.frames,
                [
                    [
                        s.doc.get("audio"),
                        s.hashes.get(s.doc.get("audio", {}).get("file")),
                        a,
                        b,
                    ]
                    for s, a, b in parts
                ],
            ]
        )
        if signature in self.audio_memo:
            self.audio_meta = self.audio_memo[signature]
            return self.audio_meta
        if not any(child.audio for child in self.leaves(project)):
            self.audio_meta = {"available": False, "waveform": []}
            return self.audio_meta
        from audio_master import RATE, program_pcm

        pcm = program_pcm(project)
        # スタジオ試聴は素材の音量を維持。配信用LUFS/AAC処理は本番renderに委ねる。
        raw = np.rint(np.clip(pcm, -1, 1) * 32767).astype("<i2")
        key = hashlib.sha256(raw).hexdigest()
        path = Path(self.temp.name) / (key + ".wav")
        with wave.open(str(path), "wb") as output:
            output.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
            output.writeframes(raw.tobytes())
        self.audio_files[key] = path
        # フレーム数と独立した最大2048点。全尺PCMをHTTPでJSON化しない。
        peaks = [
            float(np.max(np.abs(v))) if len(v) else 0
            for v in np.array_split(pcm, min(2048, len(pcm)))
        ]
        self.audio_meta = {
            "available": True,
            "key": key,
            "waveform": peaks,
            "offset": 0,
            "volume": 1,
        }
        self.audio_memo[signature] = self.audio_meta
        return self.audio_meta

    async def audio_info(self, request):
        async with self.lock:
            return web.json_response(await self.work(self.prepare_audio))

    async def audio(self, request):
        path = self.audio_files.get(request.query.get("key"))
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def director_draft(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        locked = data.get("lockedShots") or []
        require(
            isinstance(locked, list)
            and all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in locked),
            "$.lockedShots",
            "lockedShots は0以上の整数配列で指定してください",
        )
        seed = data.get("seed", 0)
        require(isinstance(seed, int) and not isinstance(seed, bool), "$.seed", "seed は整数で指定してください")
        min_shot_sec = float(data.get("minShotSec", 1.2))
        require(
            MIN_SHOT_SEC_MIN <= min_shot_sec <= MIN_SHOT_SEC_MAX,
            "$.minShotSec",
            f"minShotSec は {MIN_SHOT_SEC_MIN}〜{MIN_SHOT_SEC_MAX} 秒で指定してください",
        )

        async with self.lock:
            if self._director_running:
                raise web.HTTPConflict(
                    text="Auto-Director ドラフト生成が既に実行中です"
                )
            if self.active_proposal is not None:
                raise web.HTTPConflict(
                    text="未決の提案があります。先に採用または差し戻しを行ってください"
                )
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            require(
                "sequence" not in self.history.current,
                "$.director",
                "シーケンスでは子シーンを直接開いて実行してください",
            )
            shot_count = len(self.history.current.get("shots") or [])
            for idx in locked:
                require(
                    0 <= idx < shot_count,
                    "$.lockedShots",
                    f"ロック対象ショット添字が範囲外です (0..{max(0, shot_count - 1)}): {idx}",
                )
            self._director_running = True
            req_gen = self.generation
            scene_bytes = self.history.bytes()

        # サブプロセスで実行して単一ワーカースレッドをブロックしない
        try:
            draft_res = await run_director_draft_job(
                self.path,
                scene_bytes,
                locked_shot_indices=locked,
                seed=seed,
                min_shot_sec=min_shot_sec,
            )

            async with self.lock:
                if self.generation != req_gen or self.active_proposal is not None:
                    raise web.HTTPConflict(
                        text="ドラフト生成中にシーンまたは提案状態が更新されました。再度実行してください"
                    )
                title = (
                    f"🎬 Auto-Director ({draft_res.get('shotCount', 0)}カット"
                    + (f" / ロック{draft_res.get('lockedCount', 0)}" if draft_res.get("lockedCount") else "")
                    + ")"
                )
                state = await self._apply_proposal_locked(
                    title=title,
                    candidate=draft_res["doc"],
                    auto_pin=True,
                    kind="director",
                )
        finally:
            async with self.lock:
                self._director_running = False
        await self.broadcast()
        return web.json_response(
            {
                **state,
                "director": {
                    "shotCount": draft_res.get("shotCount"),
                    "lockedCount": draft_res.get("lockedCount"),
                    "lockedIndicesAfter": draft_res.get("lockedIndicesAfter", []),
                    "summary": draft_res.get("summary"),
                },
            }
        )

    def _default_actor_node(self):
        nodes = self.history.current.get("nodes") or {}
        for name, spec in nodes.items():
            if isinstance(spec, dict) and spec.get("model"):
                return name
        for name, spec in nodes.items():
            if isinstance(spec, dict):
                return name
        raise ValueError("対象のモデルノードが見つかりません")

    def _all_export_jobs(self):
        jobs = list(self.exports.list_jobs())
        aov_jobs = [copy.deepcopy(j) for j in reversed(self._aov_jobs.values())]
        jobs.extend(aov_jobs)
        jobs.sort(key=lambda j: float(j.get("startedAt", 0.0)), reverse=True)
        return jobs[:20]

    # --- Phase 5: Face Track & AOV Export ---

    async def face_presets_get(self, request):
        return web.json_response({"ok": True, "presets": studio_face.list_expression_presets()})

    async def face_auto_post(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if self.active_proposal is not None:
                raise web.HTTPConflict(
                    text="未決の提案があります。先に採用または差し戻しを行ってください"
                )
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            enable_lip = bool(data.get("enableLip", True))
            enable_blink = bool(data.get("enableBlink", True))
            enable_look = bool(data.get("enableLook", True))
            node = data.get("node") or None
            seed = int(data.get("seed", 0))
            summary, patch_ops = await self.work(
                lambda: studio_face.build_auto_face_patch(
                    self.path,
                    self.history.current,
                    enable_lip=enable_lip,
                    enable_blink=enable_blink,
                    enable_look=enable_look,
                    node=node,
                    seed=seed,
                )
            )
            require(bool(patch_ops), "$.face", "適用できる顔トラック変更がありません")
            state = await self._apply_proposal_locked(
                title="✨ 顔自動適用 (リップ/瞬き/視線)",
                patch=patch_ops,
                auto_pin=True,
                kind="face_auto",
            )
        await self.broadcast()
        return web.json_response({**state, "summary": summary})

    async def face_stamp_post(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if self.active_proposal is not None:
                raise web.HTTPConflict(
                    text="未決の提案があります。先に採用または差し戻しを行ってください"
                )
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            require("startFrame" in data and "endFrame" in data, "$.range", "startFrame と endFrame が必要です")
            start_f = int(data["startFrame"])
            end_f = int(data["endFrame"])
            preset = str(data.get("preset", "")).strip()
            require(bool(preset), "$.preset", "preset を指定してください")
            intensity = float(data.get("intensity", 1.0))
            fade_frames = int(data.get("fadeFrames", 4))
            node = data.get("node") or self._default_actor_node()
            summary, patch_ops = await self.work(
                lambda: studio_face.build_expression_stamp_patch(
                    self.history.current,
                    node=node,
                    start_frame=start_f,
                    end_frame=end_f,
                    preset=preset,
                    intensity=intensity,
                    fade_frames=fade_frames,
                )
            )
            require(bool(patch_ops), "$.face", "表情スタンプの変更点がありません")
            state = await self._apply_proposal_locked(
                title=f"😊 表情スタンプ: {preset} (f{start_f}..f{end_f})",
                patch=patch_ops,
                focus_frame=start_f,
                auto_pin=True,
                kind="face_stamp",
            )
        await self.broadcast()
        return web.json_response({**state, "summary": summary})

    async def _run_aov_job(self, job_id, cmd, snapshot_path):
        job = self._aov_jobs[job_id]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            self._aov_procs[job_id] = proc
            stdout_b, stderr_b = await proc.communicate()
            if job["status"] == "cancelled":
                return
            if proc.returncode == 0:
                job["status"] = "done"
                job["progress"] = 1.0
                job["finishedAt"] = round(time.time(), 3)
            else:
                job["status"] = "error"
                err_txt = (stderr_b or stdout_b or b"").decode("utf-8", errors="replace").strip()
                job["error"] = err_txt[-400:] or f"AOV 書き出しが終了コード {proc.returncode} で失敗しました"
                job["finishedAt"] = round(time.time(), 3)
        except asyncio.CancelledError:
            proc = self._aov_procs.get(job_id)
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
            job["status"] = "cancelled"
            job["finishedAt"] = round(time.time(), 3)
            raise
        except Exception as exc:
            job["status"] = "error"
            job["error"] = str(exc)
            job["finishedAt"] = round(time.time(), 3)
        finally:
            self._aov_procs.pop(job_id, None)
            self._aov_tasks.pop(job_id, None)
            for p in self._aov_temp_files.pop(job_id, []):
                with contextlib.suppress(OSError):
                    p.unlink(missing_ok=True)
            if not self.closed:
                await self.broadcast()

    async def export_aov_start(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            profile = data.get("profile")
            if profile == "":
                profile = None
            require(
                profile is None
                or (isinstance(profile, str) and profile in self.doc.get("profiles", {})),
                "$.profile",
                "プロファイルがありません",
            )
            frames = data.get("frames")
            if any(j.get("status") == "running" for j in self._aov_jobs.values()):
                raise web.HTTPConflict(text="別の AOV 書き出しジョブが実行中です")
            job_id = f"aov_{secrets.token_hex(4)}"
            snapshot_path = (self.path.parent / f".studio-{job_id}.json").resolve()
            out_dir = (self.path.parent / ".studio" / "exports" / f"{self.path.stem}_{job_id}").resolve()
            cmd = studio_face.build_aov_export_command(
                snapshot_path,
                out_dir,
                frames=frames,
                profile=profile,
                bakes=self.bakes,
            )
            snapshot_path.write_bytes(self.history.bytes())
            self._aov_temp_files[job_id] = [snapshot_path]
            job = {
                "id": job_id,
                "kind": "aov",
                "status": "running",
                "generation": self.generation,
                "profile": profile,
                "outPath": str(out_dir),
                "progress": 0.0,
                "startedAt": round(time.time(), 3),
                "finishedAt": None,
                "error": None,
            }
            self._aov_jobs[job_id] = job
            self._aov_tasks[job_id] = asyncio.create_task(
                self._run_aov_job(job_id, cmd, snapshot_path)
            )
        await self.broadcast()
        return web.json_response({"ok": True, "job": copy.deepcopy(job)})

    # --- Phase 6: Director Palette (Dance, FX, Section Templates) ---

    async def palette_dance_get(self, request):
        q = request.query
        async with self.lock:
            total = self.views["scene"].frames
            start_f = max(0, int(q.get("startFrame", "0")))
            end_f = min(total, int(q.get("endFrame", str(min(60, total)))))
            style = (q.get("style") or "").strip() or None
            candidates = await self.work(
                lambda: studio_palette.list_dance_candidates(
                    self.history.current,
                    start_f,
                    max(start_f + 1, end_f),
                    style=style,
                    scene_path=self.path,
                )
            )
        return web.json_response({"ok": True, "candidates": candidates})

    async def palette_dance_swap_post(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if self.active_proposal is not None:
                raise web.HTTPConflict(
                    text="未決の提案があります。先に採用または差し戻しを行ってください"
                )
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            require("startFrame" in data and "endFrame" in data, "$.range", "startFrame と endFrame が必要です")
            start_f = int(data["startFrame"])
            end_f = int(data["endFrame"])
            candidate_id = str(data.get("candidateId", "")).strip()
            require(bool(candidate_id), "$.candidateId", "candidateId を指定してください")
            blend_frames = int(data.get("blendFrames", 8))
            node = data.get("node") or self._default_actor_node()
            res = await self.work(
                lambda: studio_palette.build_dance_swap_patch(
                    self.path,
                    self.history.current,
                    node=node,
                    start_frame=start_f,
                    end_frame=end_f,
                    candidate_id=candidate_id,
                    blend_frames=blend_frames,
                )
            )
            if not res.get("ok") or not res.get("patch"):
                raise ValueError(res.get("error") or "ダンス差し替えパッチを生成できませんでした")
            state = await self._apply_proposal_locked(
                title=f"💃 ダンス差し替え: {candidate_id} (f{start_f}..f{end_f})",
                patch=res["patch"],
                focus_frame=start_f,
                auto_pin=True,
                kind="dance_swap",
            )
            try:
                dance_qa = await self.work(
                    lambda: studio_palette.evaluate_dance_interval_qa(
                        self.path, self.history.current, start_f, end_f
                    )
                )
            except Exception:
                dance_qa = None
        await self.broadcast()
        return web.json_response(
            {
                **state,
                "danceQa": dance_qa,
                "swap": {k: v for k, v in res.items() if k != "patch"},
            }
        )

    async def palette_fx_get(self, request):
        return web.json_response({"ok": True, "presets": studio_palette.list_fx_presets()})

    async def palette_fx_drop_post(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if self.active_proposal is not None:
                raise web.HTTPConflict(
                    text="未決の提案があります。先に採用または差し戻しを行ってください"
                )
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            require("startFrame" in data and "endFrame" in data, "$.range", "startFrame と endFrame が必要です")
            start_f = int(data["startFrame"])
            end_f = int(data["endFrame"])
            preset_id = str(data.get("presetId", "")).strip()
            require(bool(preset_id), "$.presetId", "presetId を指定してください")
            intensity = float(data.get("intensity", 1.0))
            snap_to_beat = bool(data.get("snapToBeat", True))
            res = await self.work(
                lambda: studio_palette.build_fx_drop_patch(
                    self.history.current,
                    preset_id=preset_id,
                    start_frame=start_f,
                    end_frame=end_f,
                    intensity=intensity,
                    snap_to_beat=snap_to_beat,
                )
            )
            require(bool(res.get("patch")), "$.fx", "特効パッチを生成できませんでした")
            state = await self._apply_proposal_locked(
                title=f"⚡ 特効ドロップ: {preset_id} (f{start_f}..f{end_f})",
                patch=res["patch"],
                focus_frame=start_f,
                auto_pin=True,
                kind="fx_drop",
            )
        await self.broadcast()
        return web.json_response({**state, "fx": {k: v for k, v in res.items() if k != "patch"}})

    async def palette_template_export_post(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            require("startFrame" in data and "endFrame" in data, "$.range", "startFrame と endFrame が必要です")
            start_f = int(data["startFrame"])
            end_f = int(data["endFrame"])
            name = str(data.get("name", "section")).strip() or "section"
            label = str(data.get("label", "")).strip()
            template = await self.work(
                lambda: studio_palette.export_section_template(
                    self.history.current,
                    start_f,
                    end_f,
                    name=name,
                    label=label,
                )
            )
        return web.json_response({"ok": True, "template": template})

    async def palette_template_apply_post(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if self.active_proposal is not None:
                raise web.HTTPConflict(
                    text="未決の提案があります。先に採用または差し戻しを行ってください"
                )
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            template = data.get("template")
            require(isinstance(template, dict), "$.template", "template オブジェクトが必要です")
            target_start = int(data.get("targetStartFrame", 0))
            res = await self.work(
                lambda: studio_palette.apply_section_template_patch(
                    self.history.current,
                    template,
                    target_start_frame=target_start,
                )
            )
            require(bool(res.get("patch")), "$.template", "テンプレート適用による変更点がありません")
            lbl = template.get("label") or template.get("name") or "section"
            state = await self._apply_proposal_locked(
                title=f"📋 テンプレ適用: {lbl} (@f{target_start})",
                patch=res["patch"],
                focus_frame=target_start,
                auto_pin=True,
                kind="section_template",
            )
        await self.broadcast()
        return web.json_response(
            {**state, "applied": {k: v for k, v in res.items() if k != "patch"}}
        )

    # --- Phase 7: AI Co-Director (QA Heatmap, Take Tray, Preferences) ---

    def _get_or_compute_qa_heatmap(self):
        if self.qa_heatmap_cache is None:
            hm = studio_qa.compute_qa_heatmap(self.views["draft"])
            hm["generation"] = self.generation
            self.qa_heatmap_cache = hm
        return self.qa_heatmap_cache

    async def qa_heatmap_get(self, request):
        async with self.lock:
            hm = await self.work(self._get_or_compute_qa_heatmap)
        return web.json_response(hm)

    async def qa_fix_post(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if self.active_proposal is not None:
                raise web.HTTPConflict(
                    text="未決の提案があります。先に採用または差し戻しを行ってください"
                )
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            issue_id = str(data.get("issueId", "")).strip()
            require(bool(issue_id), "$.issueId", "issueId を指定してください")
            hm = await self.work(self._get_or_compute_qa_heatmap)
            issue = next((it for it in (hm.get("issues") or []) if it.get("id") == issue_id), None)
            if issue is None:
                raise web.HTTPNotFound(text=f"指定された QA 警告が見つかりません: {issue_id}")
            res = await self.work(
                lambda: studio_qa.build_qa_fix_patch(
                    self.views["draft"], self.history.current, issue
                )
            )
            if not res.get("ok") or not res.get("patch"):
                raise ValueError(res.get("message") or "この警告は自動修正できません")
            state = await self._apply_proposal_locked(
                title=f"🔧 QA修正: {issue.get('kind', issue_id)}",
                patch=res["patch"],
                focus_frame=issue.get("startFrame"),
                auto_pin=True,
                kind="qa_fix",
            )
        await self.broadcast()
        return web.json_response({**state, "issue": issue})

    async def takes_get(self, request):
        async with self.lock:
            takes = await self.work(self.take_tray.load)
            current_hash = studio_qa.compute_doc_hash(self.history.current)
        return web.json_response(
            {
                "ok": True,
                "generation": self.generation,
                "takes": takes,
                "currentBaseHash": current_hash,
            }
        )

    async def takes_generate_post(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            count = int(data.get("count", 3))
            require(1 <= count <= 8, "$.count", "count は 1〜8 の整数で指定してください")
            seed = int(data.get("seed", 0))
            locked = data.get("lockedShots") or []
            require(
                isinstance(locked, list)
                and all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in locked),
                "$.lockedShots",
                "lockedShots は 0 以上の整数配列で指定してください",
            )

            def _gen_and_store():
                takes = studio_qa.generate_take_candidates(
                    self.path,
                    self.history.current,
                    count=count,
                    seed=seed,
                    locked_shots=locked,
                    decisions_path=self.decisions_path,
                )
                self.take_tray.clear(persist=False)
                for t in takes:
                    self.take_tray.add(t, persist=False)
                self.take_tray.save()
                return takes

            takes = await self.work(_gen_and_store)
            current_hash = studio_qa.compute_doc_hash(self.history.current)
        return web.json_response(
            {
                "ok": True,
                "generation": self.generation,
                "takes": takes,
                "currentBaseHash": current_hash,
            }
        )

    async def takes_try_post(self, request):
        take_id = request.match_info.get("take_id", "")
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if self.active_proposal is not None:
                raise web.HTTPConflict(
                    text="未決の提案があります。先に採用または差し戻しを行ってください"
                )
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            take = self.take_tray.get(take_id)
            if take is None:
                await self.work(self.take_tray.load)
                take = self.take_tray.get(take_id)
            if take is None:
                raise web.HTTPNotFound(text=f"指定されたテイクが見つかりません: {take_id}")
            layers = data.get("layers")
            if layers is None:
                layers = ("camera", "look", "fx", "shots")
            else:
                require(
                    isinstance(layers, list) and all(isinstance(x, str) for x in layers),
                    "$.layers",
                    "layers は文字列配列で指定してください",
                )
            current_hash = studio_qa.compute_doc_hash(self.history.current)
            merge_res = studio_qa.build_partial_merge_patch(
                take, current_hash, layers=layers
            )
            if merge_res.get("needsRebase"):
                raise web.HTTPConflict(
                    text="現在の台本がテイク生成時から変更されているため再生成が必要です (needsRebase)"
                )
            patch_ops = merge_res.get("patch") or []
            require(bool(patch_ops), "$.layers", "選択されたレイヤーに変更点がありません")
            state = await self._apply_proposal_locked(
                title=f"🎲 テイク試着: {take.get('title', take_id)}",
                patch=patch_ops,
                auto_pin=True,
                kind="take_try",
            )
        await self.broadcast()
        return web.json_response({**state, "takeId": take_id, "layers": list(layers)})

    async def preferences_get(self, request):
        async with self.lock:
            prefs = await self.work(studio_qa.calibrate_preferences, self.decisions_path)
        return web.json_response({"ok": True, "preferences": prefs})

    async def wizard_draft_post(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if self.active_proposal is not None:
                raise web.HTTPConflict(
                    text="未決の提案があります。先に採用または差し戻しを行ってください"
                )
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            locked_shots = data.get("lockedShots")
            if locked_shots is None:
                locked_shots = []
            require(
                isinstance(locked_shots, list)
                and all(type(x) is int and x >= 0 for x in locked_shots),
                "$.lockedShots",
                "lockedShots は0以上の整数配列で指定してください",
            )
            style = data.get("style", "idol")
            require(isinstance(style, str) and bool(style.strip()), "$.style", "style は文字列で指定してください")
            look = data.get("look")
            require(
                look is None or (isinstance(look, str) and bool(look.strip())),
                "$.look",
                "look は文字列または null で指定してください",
            )
            seed = data.get("seed", 0)
            require(type(seed) is int, "$.seed", "seed は整数で指定してください")
            enable_face = bool(data.get("enableFace", True))
            enable_fx = bool(data.get("enableFx", True))
            doc_snap = copy.deepcopy(self.history.current)
            res = await self.work(
                lambda: studio_wizard.build_wizard_proposal(
                    self.path,
                    doc_snap,
                    locked_shots=locked_shots,
                    style=style,
                    look=look,
                    seed=seed,
                    enable_face=enable_face,
                    enable_fx=enable_fx,
                )
            )
            patch_ops = res.get("patch") or []
            require(bool(patch_ops), "$.wizard", "ウィザードの変更点がありません")
            state = await self._apply_proposal_locked(
                title=f"🪄 フル演出ドラフト ({res.get('style', style)})",
                patch=patch_ops,
                auto_pin=True,
                kind="wizard",
            )
        await self.broadcast()
        return web.json_response(
            {
                **state,
                "style": res.get("style", style),
                "lockedShots": res.get("lockedShots", []),
                "stages": res.get("stages", {}),
            }
        )

    async def exports_get(self, request):
        return web.json_response({"ok": True, "jobs": self._all_export_jobs()})

    async def export_start(self, request):
        data = await request.json()
        require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
        async with self.lock:
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            profile = data.get("profile")
            if profile == "":
                profile = None
            require(
                profile is None
                or (isinstance(profile, str) and profile in self.doc.get("profiles", {})),
                "$.profile",
                "プロファイルがありません",
            )
            out_path = data.get("outPath")
            if out_path is not None:
                require(isinstance(out_path, str) and bool(out_path.strip()), "$.outPath", "出力パスが不正です")
                out_path = Path(out_path)
            run_audit = bool(data.get("runMasterCheck", True))
            scene_bytes = self.history.bytes()
            has_audio = any(child.audio for child in self.leaves(self.views["scene"]))
            try:
                job = self.exports.start(
                    scene_path=self.path,
                    scene_bytes=scene_bytes,
                    generation=self.generation,
                    bakes=self.bakes,
                    cache_path=self.cache_path,
                    profile=profile,
                    out_path=out_path,
                    run_master_check=run_audit,
                    has_audio=has_audio,
                )
            except RuntimeError as exc:
                raise web.HTTPConflict(text=str(exc)) from exc
        await self.broadcast()
        return web.json_response({"ok": True, "job": job})

    async def export_cancel(self, request):
        job_id = request.match_info.get("job_id")
        if not job_id:
            data = await request.json()
            require(isinstance(data, dict), "$.request", "オブジェクトが必要です")
            job_id = str(data.get("jobId", ""))
        if job_id in self._aov_jobs:
            task = self._aov_tasks.get(job_id)
            if task is not None and not task.done():
                self._aov_jobs[job_id]["status"] = "cancelled"
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            job = copy.deepcopy(self._aov_jobs[job_id])
            await self.broadcast()
            return web.json_response({"ok": True, "job": job})
        try:
            job = await self.exports.cancel(job_id)
        except KeyError as exc:
            raise web.HTTPNotFound(text="指定された書き出しジョブがありません") from exc
        await self.broadcast()
        return web.json_response({"ok": True, "job": job})

    async def close(self):
        if self.closed:
            return
        self.closed = True
        self.prerender_active = False
        self._wake_prerender()
        for task in list(self._aov_tasks.values()):
            task.cancel()
        if self._aov_tasks:
            await asyncio.gather(*list(self._aov_tasks.values()), return_exceptions=True)
        for files in list(self._aov_temp_files.values()):
            for p in files:
                with contextlib.suppress(OSError):
                    p.unlink(missing_ok=True)
        self._aov_temp_files.clear()
        await self.exports.close()
        self.remove_instance_lock()
        await asyncio.gather(
            *(ws.close() for ws in tuple(self.clients)), return_exceptions=True
        )
        async with self.lock.acquire_priority(Priority.P0):
            await self.work(self.close_caches, priority=Priority.P0)
        self.scheduler.close()
        self.worker.shutdown(wait=True, cancel_futures=True)
        self.temp.cleanup()

    def close_caches(self):
        for cache in self.caches.values():
            cache.__exit__()
        self.caches.clear()
        self.views.clear()
        self.memory.clear()
        self.resources.clear()


def create_app(studio):
    @web.middleware
    async def local(request, handler):
        allowed = {"127.0.0.1", "localhost"}
        host = request.host.rsplit(":", 1)[0]
        origin = request.headers.get("Origin")
        if host not in allowed or (origin and origin != "http://" + request.host):
            raise web.HTTPForbidden()
        if (
            request.method != "GET"
            and request.headers.get("X-Studio-Token") != studio.token
        ):
            raise web.HTTPForbidden(text="編集トークンが必要です")
        try:
            return await handler(request)
        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            OSError,
            RuntimeError,
        ) as exc:
            return web.json_response(
                {"ok": False, "error": str(exc), "path": getattr(exc, "path", "$")},
                status=422,
            )

    app = web.Application(middlewares=[local], client_max_size=2**20)

    async def page(request):
        return web.FileResponse(
            Path(__file__).with_name("studio.html"),
            headers={"Cache-Control": "no-store"},
        )

    async def meta(request):
        return web.json_response(studio.metadata())

    app.router.add_get("/", page)

    async def editor_script(request):
        return web.FileResponse(
            Path(__file__).with_name("studio-edit.js"),
            headers={"Cache-Control": "no-store"},
        )

    app.router.add_get("/studio-edit.js", editor_script)
    app.router.add_get("/api/meta", meta)
    app.router.add_get("/events", studio.socket)
    app.router.add_get("/frame", studio.frame)
    app.router.add_get("/api/frames", studio.frames_batch)
    app.router.add_get("/api/cache/map", studio.cache_map_get)
    app.router.add_post("/api/prerender", studio.prerender_control)
    app.router.add_get("/api/audio", studio.audio_info)
    app.router.add_post("/api/reference", studio.pin_reference)
    app.router.add_get("/api/document", studio.document)
    app.router.add_post("/api/edit", studio.edit)
    app.router.add_post("/api/save", studio.save)
    app.router.add_post("/api/reload", studio.discard)
    app.router.add_post("/api/profile", studio.select_profile)
    app.router.add_get("/api/notes", studio.notes_get)
    app.router.add_post("/api/notes", studio.notes_mutate)
    app.router.add_get("/api/context", studio.context_get)
    app.router.add_post("/api/context/export", studio.context_export)
    app.router.add_get("/api/check", studio.check_get)
    app.router.add_get("/api/inspect", studio.inspect_get)
    app.router.add_post("/api/proposal", studio.proposal_apply)
    app.router.add_post("/api/proposal/decide", studio.proposal_decide)
    app.router.add_post("/api/camera/fit-face", studio.camera_fit_face)
    app.router.add_post("/api/camera/preview", studio.camera_preview)
    app.router.add_get("/api/layout/targets", studio.layout_targets_get)
    app.router.add_post("/api/node/preview", studio.node_preview)
    app.router.add_get("/api/looks", studio.looks_get)
    app.router.add_post("/api/look/try", studio.look_try)
    app.router.add_post("/api/director/draft", studio.director_draft)
    app.router.add_get("/api/exports", studio.exports_get)
    app.router.add_post("/api/export", studio.export_start)
    app.router.add_post("/api/export/aov", studio.export_aov_start)
    app.router.add_delete("/api/export/{job_id}", studio.export_cancel)
    app.router.add_get("/api/face/presets", studio.face_presets_get)
    app.router.add_post("/api/face/auto", studio.face_auto_post)
    app.router.add_post("/api/face/stamp", studio.face_stamp_post)
    app.router.add_get("/api/palette/dance", studio.palette_dance_get)
    app.router.add_post("/api/palette/dance/swap", studio.palette_dance_swap_post)
    app.router.add_get("/api/palette/fx", studio.palette_fx_get)
    app.router.add_post("/api/palette/fx/drop", studio.palette_fx_drop_post)
    app.router.add_post("/api/palette/template/export", studio.palette_template_export_post)
    app.router.add_post("/api/palette/template/apply", studio.palette_template_apply_post)
    app.router.add_get("/api/qa/heatmap", studio.qa_heatmap_get)
    app.router.add_post("/api/qa/fix", studio.qa_fix_post)
    app.router.add_get("/api/takes", studio.takes_get)
    app.router.add_post("/api/takes/generate", studio.takes_generate_post)
    app.router.add_post("/api/takes/{take_id}/try", studio.takes_try_post)
    app.router.add_get("/api/preferences", studio.preferences_get)
    app.router.add_post("/api/wizard/draft", studio.wizard_draft_post)
    app.router.add_get("/audio", studio.audio)

    async def lifespan(app):
        watcher = asyncio.create_task(studio.watch())
        prerenderer = asyncio.create_task(studio.prerender_loop())
        try:
            yield
        finally:
            watcher.cancel()
            prerenderer.cancel()
            await asyncio.gather(watcher, prerenderer, return_exceptions=True)
            await studio.close()

    app.cleanup_ctx.append(lifespan)

    async def shutdown(app):
        await asyncio.gather(
            *(ws.close() for ws in tuple(studio.clients)), return_exceptions=True
        )

    app.on_shutdown.append(shutdown)
    return app


async def serve(args):
    studio = Studio(args.input, args.bakes, args.cache, args.profile)
    runner = None
    try:
        await studio.reload()
        runner = web.AppRunner(create_app(studio), access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", args.port)
        await site.start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}/"
        studio.server_url = url.rstrip("/")
        studio.write_instance_lock()
        print(
            json.dumps(
                {
                    "ok": True,
                    "url": url,
                    "lockFile": str(studio.lock_path),
                    "command": "studio",
                }
            ),
            flush=True,
        )
        if not args.no_open:
            await asyncio.to_thread(webbrowser.open, url)
        await asyncio.Event().wait()
    finally:
        if runner:
            await runner.cleanup()
        await studio.close()


def run(args):
    require(0 <= args.port <= 65535, "$.port", "ポート番号が範囲外です")
    try:
        asyncio.run(serve(args))
    except KeyboardInterrupt:
        pass


def run_propose(args):
    """実行中のローカル Studio へ RFC6902 パッチを安全試着（自動 A 固定）する CLI。"""
    import urllib.error
    import urllib.request

    base_url = str(args.url).rstrip("/")
    with urllib.request.urlopen(f"{base_url}/api/meta", timeout=15) as resp:
        meta = json.loads(resp.read().decode("utf-8"))
    if args.patch_file:
        patch = json.loads(Path(args.patch_file).read_text(encoding="utf-8"))
    else:
        patch = json.loads(args.patch)
    require(isinstance(patch, list), "$.patch", "RFC6902 JSON Patch の配列を指定してください")
    base_gen = getattr(args, "base_generation", None)
    payload = {
        "generation": int(base_gen) if base_gen is not None else meta["generation"],
        "title": args.title,
        "patch": patch,
        "noteIds": list(args.note_id or []),
        "autoPin": not bool(args.no_pin),
    }
    if args.frame is not None:
        payload["focusFrame"] = int(args.frame)
    req = urllib.request.Request(
        f"{base_url}/api/proposal",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Studio-Token": meta["token"],
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            out = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Studio 試着失敗 (HTTP {exc.code}): {body}") from exc
    print(json.dumps(out, ensure_ascii=False))
