import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from aiohttp import web

from preview import Preview
from scene import open_project
from test_scene import fixture


class PreviewTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name).resolve() / "stage.json"
        self.doc = fixture()
        self.doc["samples"] = 2
        self.path.write_text(json.dumps(self.doc))
        self.preview = Preview(self.path, None)
        await self.preview.reload()

    async def get(self, n, q, gen=None):
        from types import SimpleNamespace

        return await self.preview.frame(
            SimpleNamespace(
                query={
                    "frame": str(n),
                    "quality": q,
                    "generation": str(self.preview.generation if gen is None else gen),
                }
            )
        )

    async def test_missing_preview_dependency_reports_json(self):
        import contextlib
        import io
        import sys
        from unittest.mock import patch
        import cli

        with patch.dict(sys.modules, {"preview": None}):
            del sys.modules["preview"]
            with (
                patch.dict(sys.modules, {"aiohttp": None}),
                contextlib.redirect_stderr(io.StringIO()) as stream,
            ):
                with self.assertRaises(SystemExit) as raised:
                    cli.main(["preview", str(self.path), "--no-open"])
                self.assertEqual(raised.exception.code, 2)
                report = json.loads(stream.getvalue())
                self.assertIs(report["ok"], False)
                self.assertIn("aiohttp", report["error"])

    async def test_production_and_draft_use_exact_batch_pixels(self):
        for q, w, s in [("scene", 96, 2), ("draft", 48, 1), ("4spp", 96, 2)]:
            response = await self.get(1, q)
            doc = self.doc | {"resolution": [w, w], "samples": s}
            compare = self.path.with_name("compare.json")
            compare.write_text(json.dumps(doc))
            pixels = np.frombuffer(response.body, np.uint8).reshape(w, w, 4)
            np.testing.assert_array_equal(
                pixels[:, :, :3], open_project(compare).frame(1)
            )
            self.assertTrue((pixels[:, :, 3] == 255).all())

    async def test_bad_audio_probe_keeps_last_good_generation(self):
        (self.path.parent / "broken.wav").write_bytes(b"invalid audio")
        task = asyncio.create_task(self.preview.watch())
        self.path.write_text(json.dumps(self.doc | {"audio": {"file": "broken.wav"}}))
        try:
            async with asyncio.timeout(5):
                while not self.preview.error:
                    await asyncio.sleep(0.015)
            self.assertEqual(self.preview.generation, 1)
            self.assertFalse(task.done())
            self.path.write_text(json.dumps(self.doc))
            async with asyncio.timeout(5):
                while self.preview.generation < 2:
                    await asyncio.sleep(0.015)
            self.assertIsNone(self.preview.error)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

    async def test_invalid_look_under_a_file_can_recover(self):
        task = asyncio.create_task(self.preview.watch())
        self.doc["look"] = "stage.json/child.json"
        self.path.write_text(json.dumps(self.doc))
        try:
            async with asyncio.timeout(4):
                while not self.preview.error:
                    await asyncio.sleep(0.015)
            self.assertFalse(task.done())
            self.doc["look"] = "studio"
            self.path.write_text(json.dumps(self.doc))
            async with asyncio.timeout(4):
                while self.preview.generation < 2:
                    await asyncio.sleep(0.015)
            self.assertIsNone(self.preview.error)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

    async def test_edit_invalid_then_recover_without_sending_obsolete_frame(self):
        self.preview.source_stamp = self.preview.stamp()
        original = (await self.get(0, "scene")).body
        task = asyncio.create_task(self.preview.watch())

        async def until(check):
            async with asyncio.timeout(5):
                while not check():
                    await asyncio.sleep(0.01)

        try:
            self.path.write_text("{")
            await until(lambda: self.preview.error)
            self.assertEqual((await self.get(0, "scene")).body, original)
            self.doc["background"] = [0.1, 0.5, 0.1]
            self.path.write_text(json.dumps(self.doc))
            await until(lambda: self.preview.generation == 2)
            self.assertIsNone(self.preview.error)
            with self.assertRaises(web.HTTPConflict):
                await self.get(0, "scene", gen=1)
            self.assertNotEqual((await self.get(0, "scene")).body, original)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
