"""本番の描画コアでフレームを要求時に生成するローカルプレビュー。"""

import asyncio
import copy
import json
import webbrowser
from collections import OrderedDict
from pathlib import Path

import numpy as np
from aiohttp import web

from look_presets import look_path
from scene import Scene
from scene_io import SceneError, read_json


class Resources:
    """直前の世代と一致する素材だけ引き継ぐ。世代をまたいで古いモデルを蓄積しない。"""

    def __init__(self, previous):
        self.previous = previous
        self.current = {}

    def get_or_load(self, key, loader):
        if key not in self.current:
            self.current[key] = self.previous[key] if key in self.previous else loader()
        return self.current[key]


class Preview:
    def __init__(self, path, bakes):
        self.path = path.resolve()
        self.bakes = bakes
        self.resources = {}
        self.views = {}
        self.generation = 0
        self.error = None
        self.source_stamp = None
        self.watched = (self.path,)
        self.clients = set()
        self.lock = asyncio.Lock()
        self.cache = OrderedDict()

    def load(self):
        resources = Resources(self.resources)
        original = self.file_stamp(self.path)
        source = self.path.read_bytes()
        doc = read_json(self.path, source)
        self.watched = (self.path,)
        if isinstance(doc, dict) and "look" in doc:
            self.watched += (look_path(self.path.parent, doc["look"]),)
        self.source_stamp = (original, *(self.file_stamp(p) for p in self.watched[1:]))
        scene = Scene(self.path, source, bakes=self.bakes, resources=resources)
        scene.prepare_parallel()
        views = {"scene": scene}
        for name, width, height, samples in [
            (
                "draft",
                max(2, 2 * round(scene.w / 4)),
                max(2, 2 * round(scene.h / 4)),
                1,
            ),
            ("4spp", scene.w, scene.h, 2),
        ]:
            view = copy.copy(scene)
            view.w, view.h, view.samples = width, height, samples
            views[name] = view
        resources.previous = {}
        return resources.current, views

    def metadata(self):
        scene = self.views["scene"]
        spec = scene.doc.get("audio", {})
        return {
            "generation": self.generation,
            "frames": scene.frames,
            "fps": scene.fps,
            "shots": [
                {"start": s["start"], "camera": s["camera"]} for s in scene.shots
            ],
            "quality": {k: [v.w, v.h, v.samples**2] for k, v in self.views.items()},
            "audio": {
                "key": scene.hashes[spec["file"]],
                "offset": spec.get("offsetSeconds", 0),
                "volume": spec.get("volume", 1),
            }
            if scene.audio
            else None,
            "error": self.error,
        }

    @staticmethod
    def file_stamp(path):
        try:
            value = path.stat()
            return value.st_ino, value.st_mtime_ns, value.st_size
        except OSError as exc:
            return ("error", exc.errno)
        except ValueError:
            return ("error", "path")

    def stamp(self):
        return tuple(self.file_stamp(p) for p in self.watched)

    async def reload(self):
        async with self.lock:
            self.resources, self.views = await asyncio.to_thread(self.load)
            self.generation += 1
            self.cache.clear()
            self.error = None

    async def watch(self):
        while True:
            await asyncio.sleep(0.015)
            stamp = self.stamp()
            if stamp == self.source_stamp:
                continue
            self.source_stamp = stamp
            try:
                await self.reload()
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                self.error = str(exc)
            info = self.metadata()
            await asyncio.gather(
                *(ws.send_json(info) for ws in tuple(self.clients)),
                return_exceptions=True,
            )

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

    async def frame(self, request):
        try:
            index = int(request.query["frame"])
            generation = int(request.query["generation"])
            quality = request.query["quality"]
        except (ValueError, KeyError):
            raise web.HTTPBadRequest(text="frame・generation・quality が必要です")
        async with self.lock:
            if generation != self.generation:
                raise web.HTTPConflict(text="シーンが更新されました")
            view = self.views.get(quality)
            if view is None or not 0 <= index < view.frames:
                raise web.HTTPBadRequest(text="品質またはコマ番号が範囲外です")
            key = quality, index
            if key not in self.cache:

                def render():
                    rgb = view.frame(index)
                    rgba = np.empty((view.h, view.w, 4), np.uint8)
                    rgba[:, :, :3] = rgb
                    rgba[:, :, 3] = 255
                    return rgba.tobytes()

                try:
                    body = await asyncio.to_thread(render)
                except (SceneError, ValueError) as exc:
                    raise web.HTTPUnprocessableEntity(text=str(exc)) from exc
                self.cache[key] = body
                while len(self.cache) > 6 or (
                    len(self.cache) > 1
                    and sum(map(len, self.cache.values())) > 64 * 2**20
                ):
                    self.cache.popitem(last=False)
            self.cache.move_to_end(key)
            return web.Response(
                body=self.cache[key],
                content_type="application/octet-stream",
                headers={"Cache-Control": "no-store"},
            )

    async def audio(self, request):
        scene = self.views["scene"]
        if (
            not scene.audio
            or request.query.get("key") != scene.hashes[scene.doc["audio"]["file"]]
        ):
            raise web.HTTPNotFound()
        return web.FileResponse(scene.audio)


async def serve(args):
    preview = Preview(args.input, args.bakes)
    await preview.reload()

    @web.middleware
    async def local(request, handler):
        origins = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = request.headers.get("Origin")
        if request.host not in origins or (
            origin and origin not in {"http://" + h for h in origins}
        ):
            raise web.HTTPForbidden()
        return await handler(request)

    app = web.Application(middlewares=[local])

    async def page(request):
        return web.FileResponse(Path(__file__).with_name("preview.html"))

    app.router.add_get("/", page)
    app.router.add_get("/events", preview.socket)
    app.router.add_get("/audio", preview.audio)
    app.router.add_get("/frame", preview.frame)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", args.port)
        await site.start()
        port = runner.addresses[0][1]
        url = f"http://127.0.0.1:{port}/"
        print(json.dumps({"ok": True, "url": url}), flush=True)
        if not args.no_open:
            await asyncio.to_thread(webbrowser.open, url)
        await preview.watch()
    finally:
        await asyncio.gather(
            *(ws.close() for ws in tuple(preview.clients)), return_exceptions=True
        )
        await runner.cleanup()


def run(args):
    if not 0 <= args.port <= 65535:
        raise ValueError("ポート番号が範囲外です")
    try:
        asyncio.run(serve(args))
    except KeyboardInterrupt:
        pass
