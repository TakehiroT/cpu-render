"""スタジオの実HTTP、同一画素、キャッシュ更新、終了処理を検査する。"""

import asyncio
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from scene import open_project
from studio import Studio, create_app
from test_scene import fixture


class StudioTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "stage.json"
        self.doc = fixture()
        self.doc["samples"] = 2
        self.path.write_text(json.dumps(self.doc))
        self.studio = Studio(self.path)
        await self.studio.reload()
        self.client = TestClient(TestServer(create_app(self.studio)))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def frame(self, frame=1, quality="scene", **kw):
        return await self.client.get(
            "/frame",
            params={
                "frame": frame,
                "quality": quality,
                "generation": self.studio.generation,
                **kw,
            },
        )

    async def post(self, path, **data):
        return await self.client.post(
            path,
            json={"generation": self.studio.generation, **data},
            headers={"X-Studio-Token": self.studio.token},
        )

    async def test_exact_production_and_persistent_cache(self):
        wanted = open_project(self.path).frame(1)
        response = await self.frame()
        self.assertEqual(response.headers["X-Studio-Cache"], "render")
        actual = np.frombuffer(await response.read(), np.uint8).reshape(96, 96, 4)
        np.testing.assert_array_equal(actual[:, :, :3], wanted)
        self.assertEqual((await self.frame()).headers["X-Studio-Cache"], "memory")
        await self.studio.reload()
        self.assertEqual((await self.frame()).headers["X-Studio-Cache"], "disk")
        response = await self.frame(format="png")
        np.testing.assert_array_equal(
            np.asarray(Image.open(io.BytesIO(await response.read()))), wanted
        )

    async def test_reload_reuses_only_unchanged_frames(self):
        await self.frame(0)
        await self.frame(3)
        self.doc["cameras"]["back"]["eye"] = [0, 1, -3]
        self.path.write_text(json.dumps(self.doc))
        await self.studio.reload()
        self.assertEqual((await self.frame(0)).headers["X-Studio-Cache"], "disk")
        self.assertEqual((await self.frame(3)).headers["X-Studio-Cache"], "render")

    async def test_api_validation_local_origin_socket_and_cleanup(self):
        response = await self.client.get("/api/meta")
        meta = await response.json()
        self.assertEqual(meta["quality"]["draft"], [96, 96, 1])
        self.assertEqual((await self.frame(-1)).status, 400)
        response = await self.client.get("/frame", params={"frame": 0, "generation": 0})
        self.assertEqual(response.status, 409)
        self.assertEqual(
            (
                await self.client.get(
                    "/api/meta", headers={"Origin": "https://untrusted.example"}
                )
            ).status,
            403,
        )
        ws = await self.client.ws_connect("/events")
        self.assertEqual((await ws.receive_json())["generation"], meta["generation"])
        await self.client.close()
        self.assertTrue(self.studio.closed)
        self.assertFalse(Path(self.studio.temp.name).exists())
        self.assertTrue(
            ws.closed or (await ws.receive()).type.name in ("CLOSE", "CLOSED")
        )

    async def test_audio_excerpt_is_zero_based_and_waveform_bounded(self):
        audio = self.path.parent / "tone.wav"
        sample_rate = 48000
        pcm = (
            np.sin(np.arange(sample_rate) * 2 * np.pi * 440 / sample_rate) * 10000
        ).astype("<i2")
        with wave.open(str(audio), "wb") as out:
            out.setparams((1, 2, sample_rate, 0, "NONE", ""))
            out.writeframes(pcm.tobytes())
        self.doc["audio"] = {"file": "tone.wav", "offsetSeconds": 0.1}
        self.doc["profiles"] = {"clip": {"resolution": [96, 128], "excerpt": [1, 4]}}
        self.path.write_text(json.dumps(self.doc))
        self.studio.profile = "clip"
        await self.studio.reload()
        info = await (await self.client.get("/api/audio")).json()
        self.assertEqual(info["offset"], 0)
        self.assertLessEqual(len(info["waveform"]), 2048)
        response = await self.client.get("/audio", params={"key": info["key"]})
        with wave.open(io.BytesIO(await response.read())) as source:
            self.assertEqual(
                source.getnframes(), round(3 / self.doc["fps"] * sample_rate)
            )
        self.assertEqual((await self.client.get("/audio?key=unknown")).status, 404)

    async def test_broken_external_edit_keeps_last_good_generation(self):
        self.path.write_text("{")
        async with asyncio.timeout(5):
            while self.studio.error is None:
                await asyncio.sleep(0.05)
        self.assertEqual(self.studio.generation, 1)
        self.assertEqual((await self.frame()).status, 200)
        self.path.write_text(json.dumps(self.doc))
        async with asyncio.timeout(5):
            while self.studio.generation == 1:
                await asyncio.sleep(0.05)
        self.assertIsNone(self.studio.error)

    async def test_reference_keeps_previous_take_and_pin_requires_token(self):
        original = await (await self.frame(3)).read()
        self.doc["cameras"]["back"]["eye"] = [0, 1, -3]
        self.path.write_text(json.dumps(self.doc))
        await self.studio.reload()
        self.assertEqual(await (await self.frame(3, take="A")).read(), original)
        self.assertNotEqual(await (await self.frame(3)).read(), original)
        response = await self.client.post(
            "/api/reference", json={"generation": self.studio.generation}
        )
        self.assertEqual(response.status, 403)
        response = await self.client.post(
            "/api/reference",
            json={"generation": self.studio.generation},
            headers={"X-Studio-Token": self.studio.token},
        )
        self.assertEqual(response.status, 200)
        self.assertEqual(
            await (await self.frame(3, take="A")).read(),
            await (await self.frame(3)).read(),
        )

    async def test_edit_undo_redo_save_and_only_affected_frames_invalidate(self):
        original = self.path.read_bytes()
        first, last = (
            await (await self.frame(0)).read(),
            await (await self.frame(3)).read(),
        )
        patch = [{"op": "replace", "path": "/cameras/back/eye/1", "value": 1}]
        response = await self.post("/api/edit", patch=patch)
        self.assertEqual(response.status, 200, await response.text())
        self.assertTrue((await response.json())["dirty"])
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual((await self.frame(0)).headers["X-Studio-Cache"], "disk")
        changed = await (await self.frame(3)).read()
        self.assertNotEqual(changed, last)
        self.assertEqual(await (await self.frame(3, take="A")).read(), last)
        self.assertEqual((await self.post("/api/edit", action="undo")).status, 200)
        self.assertEqual(await (await self.frame(3)).read(), last)
        self.assertEqual((await self.post("/api/edit", action="redo")).status, 200)
        response = await self.post("/api/save")
        self.assertEqual(response.status, 200, await response.text())
        saved = await response.json()
        self.assertEqual(saved["savedPatch"], patch)
        expected = original.replace(
            b'"back": {"eye": [0, 0, -3]', b'"back": {"eye": [0, 1, -3]'
        )
        self.assertEqual(self.path.read_bytes(), expected)
        self.assertFalse(self.studio.history.state()["dirty"])
        np.testing.assert_array_equal(
            np.frombuffer(changed, np.uint8).reshape(96, 96, 4)[:, :, :3],
            open_project(self.path).frame(3),
        )
        self.assertEqual(await (await self.frame(0)).read(), first)

    async def test_invalid_patch_and_save_conflict_leave_source_and_history_intact(
        self,
    ):
        original = self.path.read_bytes()
        for patch in [
            [{"op": "replace", "path": "/cameras/front/fov", "value": -10}],
            [{"op": "replace", "path": "/nodes/red/color", "value": [0, 1, 0]}],
            [{"op": "replace", "path": "/cameras/front/eye/999", "value": 2}],
        ]:
            response = await self.post("/api/edit", patch=patch)
            self.assertEqual(response.status, 422)
            self.assertEqual(self.studio.generation, 1)
            self.assertFalse(self.studio.history.state()["dirty"])
        self.assertEqual(self.path.read_bytes(), original)
        response = await self.post(
            "/api/edit",
            patch=[{"op": "add", "path": "/cameras/front/fov", "value": 40}],
        )
        self.assertEqual(response.status, 200)
        external = original + b"\n"
        self.path.write_bytes(external)
        self.assertEqual((await self.post("/api/save")).status, 422)
        self.assertEqual(self.path.read_bytes(), external)
        self.assertTrue(self.studio.history.state()["dirty"])
        self.assertEqual((await self.post("/api/reload")).status, 200)
        self.assertFalse(self.studio.history.state()["dirty"])

    async def test_staged_write_failure_cleans_temp_and_preserves_original(self):
        from unittest.mock import patch

        original = self.path.read_bytes()
        response = await self.post(
            "/api/edit",
            patch=[{"op": "add", "path": "/cameras/front/fov", "value": 40}],
        )
        self.assertEqual(response.status, 200)
        with patch(
            "studio.Path.replace", side_effect=OSError("injected publish failure")
        ):
            self.assertEqual((await self.post("/api/save")).status, 422)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertTrue(self.studio.history.state()["dirty"])
        self.assertFalse(list(self.path.parent.glob(".studio-*")))

    async def test_profile_switch_and_invalid_request_are_safe(self):
        self.doc["profiles"] = {
            "vertical": {"resolution": [96, 128], "subjectArea": [0.1, 0.1, 0.9, 0.9]}
        }
        self.path.write_text(json.dumps(self.doc))
        await self.studio.reload()
        response = await self.post("/api/profile", profile="vertical")
        self.assertEqual(response.status, 200, await response.text())
        self.assertEqual(self.studio.metadata()["quality"]["scene"][:2], [96, 128])
        actual = np.frombuffer(await (await self.frame(1)).read(), np.uint8).reshape(
            128, 96, 4
        )
        np.testing.assert_array_equal(
            actual[:, :, :3], open_project(self.path, profile="vertical").frame(1)
        )
        response = await self.client.post(
            "/api/edit", json=[], headers={"X-Studio-Token": self.studio.token}
        )
        self.assertEqual(response.status, 422)

    async def test_unselected_profiles_are_validated_before_edit_or_save(self):
        self.doc["profiles"] = {"vertical": {"resolution": [96, 128], "subjectArea": [.1, .1, .9, .9]}}
        self.path.write_text(json.dumps(self.doc))
        await self.studio.reload()
        original = self.path.read_bytes()
        for patch in (
            [{"op": "replace", "path": "/profiles/vertical/subjectArea", "value": [.9, .1, .1, .9]}],
            [{"op": "add", "path": "/profiles/vertical/textArea", "value": [.1, .9, .9, .1]}],
        ):
            response = await self.post("/api/edit", patch=patch)
            self.assertEqual(response.status, 422, await response.text())
            self.assertIn("左上、右下", (await response.json())["error"])
            self.assertFalse(self.studio.history.state()["dirty"])
            self.assertEqual(self.path.read_bytes(), original)
    async def test_degenerate_camera_edit_keeps_previous_view_and_source(self):
        original = self.path.read_bytes()
        before = await (await self.frame(0)).read()
        generation = self.studio.generation
        response = await self.post("/api/edit", patch=[
            {"op": "replace", "path": "/cameras/front/eye", "value": [0, 0, 0]}])
        self.assertEqual(response.status, 422, await response.text())
        self.assertIn("長さゼロ", (await response.json())["error"])
        self.assertEqual(self.studio.generation, generation)
        self.assertFalse(self.studio.history.state()["dirty"])
        self.assertEqual(await (await self.frame(0)).read(), before)
        self.assertEqual(self.path.read_bytes(), original)

    async def test_save_rejects_a_camera_that_degenerates_between_keyframes(self):
        self.doc["frames"] = 5
        self.doc["shots"] = [{"start": 0, "camera": "front", "subjects": ["red"]}]
        self.path.write_text(json.dumps(self.doc))
        await self.studio.reload()
        original = self.path.read_bytes()
        response = await self.post("/api/edit", patch=[
            {"op": "replace", "path": "/cameras/front/eye", "value": {"keys": [
                {"frame": 0, "value": [0, 0, 3]}, {"frame": 4, "value": [0, 0, -3]}]}}])
        self.assertEqual(response.status, 200, await response.text())
        response = await self.post("/api/save")
        self.assertEqual(response.status, 422, await response.text())
        self.assertIn("長さゼロ", (await response.json())["error"])
        self.assertTrue(self.studio.history.state()["dirty"])
        self.assertEqual(self.path.read_bytes(), original)
        self.assertFalse(list(self.path.parent.glob(".studio-*")))


if __name__ == "__main__":
    unittest.main()
