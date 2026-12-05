"""本番ラスタライザと永続フレームキャッシュを使うローカル撮影スタジオ。"""

import asyncio
import copy
import hashlib
import io
import json
import secrets
import tempfile
import time
import wave
import webbrowser
import math
from fractions import Fraction
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from aiohttp import web
from PIL import Image

from frame_cache import FrameCache, renderer_version
from preview import Resources
from profiles import ProfileView
from scene import Scene
from scene_io import read_json, require
from sequence import Sequence


def encoded(doc):
    return json.dumps(doc, ensure_ascii=False, allow_nan=False).encode()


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
        self.lock = asyncio.Lock()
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
        self.version = renderer_version()
        self.watched = {}

    async def work(self, function, *args):
        return await asyncio.get_running_loop().run_in_executor(
            self.worker, function, *args
        )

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
        resources.previous = {}
        return result, resources.current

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
        for cache in self.caches.values():
            cache.__exit__()
        self.views = views
        # 既存FrameCacheの入力キーを使う。世代更新で全キャッシュを捨てない。
        self.caches = {
            q: FrameCache(self.cache_path, view) for q, view in views.items()
        }
        self.memory.clear()
        self.memory_bytes = 0
        self.generation += 1
        self.error = None
        self.audio_meta = None
        self.watched = self.watch_paths()
        self.editorial = self.timeline_info(views["scene"])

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
                for _, cue, a, b, _ in child.overlays.layers:
                    low, high = max(start, float(a * grid.fps)), min(
                        end, float(b * grid.fps)
                    )
                    if low < high:
                        captions.append(
                            {
                                "start": cursor + low - start,
                                "end": cursor + high - start,
                                "text": cue["text"],
                            }
                        )
            cursor += end - start
        child = parts[0][0]
        profile = child.profile or {}
        return {
            "beats": beats,
            "captions": captions,
            "subjectArea": profile.get("subjectArea", [0.08, 0.06, 0.92, 0.85]),
            "textArea": profile.get("textArea", [0.05, 0.79, 0.95, 0.95]),
        }

    async def pin_reference(self, request):
        async with self.lock:
            data = await request.json()
            if data.get("generation") != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")

            def pin():
                self.reference = {
                    k: v for k, v in self.views.items() if not k.startswith("A.")
                }
                self.install(self.reference.copy())

            await self.work(pin)
        await self.broadcast()
        return web.json_response({"ok": True, "generation": self.generation})

    def load(self):
        source = self.path.read_bytes()
        views, resources = self.build_views(source)
        require(self.path.read_bytes() == source, "$", "読込中に台本が更新されました")
        self.source = source
        self.doc = read_json(self.path, source)
        self.resources = resources
        self.install(views)

    async def reload(self):
        async with self.lock:
            await self.work(self.load)

    def metadata(self):
        project = self.views["scene"]
        return {
            "generation": self.generation,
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
            **self.editorial,
            "profile": self.profile,
            "profiles": list(self.doc.get("profiles", {})),
            "error": self.error,
            "token": self.token,
            "audio": self.audio_meta,
        }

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
                await self.reload()
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                self.error = str(exc)
                self.watched = {p: self.stamp(p) for p in self.watched}
            await self.broadcast()

    async def socket(self, request):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        self.clients.add(ws)
        try:
            await ws.send_json(self.metadata())
            async for _ in ws:
                pass
        finally:
            self.clients.discard(ws)
        return ws

    def pixels(self, quality, frame):
        cache = self.caches[quality]
        key = cache.key(frame)
        started = time.perf_counter()
        if key in self.memory:
            self.memory.move_to_end(key)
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
        except (ValueError, KeyError) as exc:
            raise web.HTTPBadRequest(text="frame・generation が必要です") from exc
        async with self.lock:
            if generation != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            view = self.views.get(quality)
            if view is None or not 0 <= index < view.frames:
                raise web.HTTPBadRequest(text="品質またはコマ番号が範囲外です")
            body, hit, elapsed = await self.work(self.pixels, quality, index)
            content_type = "application/octet-stream"
            if request.query.get("format") == "png":

                def png():
                    image = Image.frombytes("RGBA", (view.w, view.h), body).convert(
                        "RGB"
                    )
                    out = io.BytesIO()
                    image.save(out, format="PNG")
                    return out.getvalue()

                body = await self.work(png)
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

    def prepare_audio(self):
        if self.audio_meta is not None:
            return self.audio_meta
        project = self.views["scene"]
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
        return self.audio_meta

    async def audio_info(self, request):
        async with self.lock:
            return web.json_response(await self.work(self.prepare_audio))

    async def audio(self, request):
        path = self.audio_files.get(request.query.get("key"))
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def close(self):
        if self.closed:
            return
        self.closed = True
        await asyncio.gather(
            *(ws.close() for ws in tuple(self.clients)), return_exceptions=True
        )
        async with self.lock:
            await self.work(self.close_caches)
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
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            return web.json_response(
                {"ok": False, "error": str(exc), "path": getattr(exc, "path", "$")},
                status=422,
            )

    app = web.Application(middlewares=[local], client_max_size=2**20)

    async def page(request):
        return web.FileResponse(Path(__file__).with_name("studio.html"))

    async def meta(request):
        return web.json_response(studio.metadata())

    app.router.add_get("/", page)
    app.router.add_get("/api/meta", meta)
    app.router.add_get("/events", studio.socket)
    app.router.add_get("/frame", studio.frame)
    app.router.add_get("/api/audio", studio.audio_info)
    app.router.add_post("/api/reference", studio.pin_reference)
    app.router.add_get("/audio", studio.audio)

    async def lifespan(app):
        watcher = asyncio.create_task(studio.watch())
        try:
            yield
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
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
        print(json.dumps({"ok": True, "url": url, "command": "studio"}), flush=True)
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
