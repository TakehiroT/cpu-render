"""スタジオの実HTTP、同一画素、キャッシュ更新、終了処理を検査する。"""

import asyncio
import copy
import io
import json
import struct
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
        self.assertIn("front", meta["cameraTargets"])
        self.assertEqual(len(meta["cameraTargets"]["front"]), 3)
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

    async def test_notes_context_export_and_proposal_accept_reject(self):
        # 1) Add review note with range & viewport coordinate point
        resp = await self.post(
            "/api/notes",
            action="add",
            frame=1,
            endFrame=3,
            point=[0.5, 0.15],
            text="頭頂が少し切れています",
        )
        self.assertEqual(resp.status, 200)
        notes_data = await resp.json()
        self.assertEqual(len(notes_data["notes"]), 1)
        note_id = notes_data["notes"][0]["id"]
        self.assertTrue((self.path.parent / "stage.notes.json").exists())

        # Invalid point outside [0, 1] is rejected
        bad = await self.post(
            "/api/notes", action="add", frame=0, point=[1.5, 0.5], text="bad"
        )
        self.assertEqual(bad.status, 422)

        # 2) GET /api/context is read-only (export=1 rejected with 405); POST /api/context/export writes files
        bad_export = await self.client.get(
            "/api/context",
            params={"frame": 1, "in": 1, "out": 3, "export": "1"},
        )
        self.assertEqual(bad_export.status, 405)

        ctx_get = await self.client.get(
            "/api/context",
            params={"frame": 1, "in": 1, "out": 3},
        )
        self.assertEqual(ctx_get.status, 200, await ctx_get.text())
        ctx_ro = await ctx_get.json()
        self.assertIn("--base-generation", ctx_ro["markdown"])
        self.assertIsNone(ctx_ro["exportPaths"])

        ctx_resp = await self.post(
            "/api/context/export",
            frame=1,
            inFrame=1,
            outFrame=3,
        )
        self.assertEqual(ctx_resp.status, 200, await ctx_resp.text())
        ctx = await ctx_resp.json()
        self.assertIn("頭頂が少し切れています", ctx["markdown"])
        self.assertIn("studio-propose", ctx["markdown"])
        self.assertIn("--base-generation", ctx["markdown"])
        md_path = Path(ctx["exportPaths"]["markdown"])
        self.assertTrue(md_path.exists())
        self.assertEqual(len(ctx["exportPaths"]["images"]), 3)
        for img_p in ctx["exportPaths"]["images"]:
            self.assertTrue(Path(img_p).exists())

        # 3) Propose AI patch with autoPin=True -> Take A stays pre-proposal, Take B shows patch
        before_b = await (await self.frame(3)).read()
        prop_resp = await self.post(
            "/api/proposal",
            title="背面カメラ引き",
            noteIds=[note_id],
            focusFrame=3,
            autoPin=True,
            patch=[{"op": "replace", "path": "/cameras/back/eye/1", "value": 1.2}],
        )
        self.assertEqual(prop_resp.status, 200, await prop_resp.text())
        self.assertEqual(await (await self.frame(3, take="A")).read(), before_b)
        self.assertNotEqual(await (await self.frame(3, take="B")).read(), before_b)
        notes_after_prop = await (await self.client.get("/api/notes")).json()
        self.assertEqual(notes_after_prop["notes"][0]["status"], "proposed")

        # Reject restores Take B and reverts note status to open
        rej = await self.post("/api/proposal/decide", decision="reject")
        self.assertEqual(rej.status, 200, await rej.text())
        self.assertEqual(await (await self.frame(3, take="B")).read(), before_b)
        notes_after_rej = await (await self.client.get("/api/notes")).json()
        self.assertEqual(notes_after_rej["notes"][0]["status"], "open")

        # Re-propose and accept resolves linked note while keeping B
        prop2 = await self.post(
            "/api/proposal",
            title="背面カメラ引き再提案",
            noteIds=[note_id],
            patch=[{"op": "replace", "path": "/cameras/back/eye/1", "value": 1.2}],
        )
        self.assertEqual(prop2.status, 200, await prop2.text())
        acc = await self.post("/api/proposal/decide", decision="accept")
        self.assertEqual(acc.status, 200, await acc.text())
        self.assertNotEqual(await (await self.frame(3, take="B")).read(), before_b)
        notes_after_acc = await (await self.client.get("/api/notes")).json()
        self.assertEqual(notes_after_acc["notes"][0]["status"], "resolved")

    async def test_check_scan_and_inspect_endpoints(self):
        # Single-frame quality check + timeline scan
        chk = await self.client.get("/api/check", params={"frame": 0})
        self.assertEqual(chk.status, 200, await chk.text())
        chk_data = await chk.json()
        self.assertTrue(chk_data["ok"])
        self.assertEqual(chk_data["frame"], 0)
        self.assertIn("findings", chk_data)

        scan = await self.client.get("/api/check", params={"scan": "1"})
        self.assertEqual(scan.status, 200, await scan.text())
        scan_data = await scan.json()
        self.assertTrue(scan_data["ok"])
        self.assertGreaterEqual(scan_data["sampledFrames"], 1)

        # 3D pixel hit inspection on an occupied pixel of the fixture mesh
        from diagnostics import Frame

        fr0 = Frame(self.studio.views["draft"], 0)
        ys, xs = np.nonzero(fr0.channels["objectId"])
        u_hit = float(xs[0]) / max(1, fr0.scene.w - 1)
        v_hit = float(ys[0]) / max(1, fr0.scene.h - 1)
        insp = await self.client.get(
            "/api/inspect", params={"frame": 0, "u": f"{u_hit:.4f}", "v": f"{v_hit:.4f}"}
        )
        self.assertEqual(insp.status, 200, await insp.text())
        insp_data = await insp.json()
        self.assertTrue(insp_data["ok"])
        self.assertIsNotNone(insp_data["hit"])
        self.assertIn(insp_data["hit"]["node"], ("red", "blue"))
        self.assertIsInstance(insp_data["hit"]["material"], str)

        # Out-of-bounds UV rejected
        bad_insp = await self.client.get(
            "/api/inspect", params={"frame": 0, "u": "1.5", "v": "0.5"}
        )
        self.assertEqual(bad_insp.status, 422)

    async def test_proposal_guards_rollback_and_corrupted_notes_isolation(self):
        # 1) Corrupted note item ({"notes": [null]}) must not break /api/meta
        self.studio.notes_path.write_text('{"notes": [null]}\n', encoding="utf-8")
        meta_resp = await self.client.get("/api/meta")
        self.assertEqual(meta_resp.status, 200)
        notes_resp = await self.client.get("/api/notes")
        self.assertEqual(notes_resp.status, 422)
        self.studio.notes_path.unlink()

        # 2) Failed proposal edited() preserves reference A
        ref_before = self.studio.reference_source
        bad_prop = await self.post(
            "/api/proposal",
            title="退化カメラ失敗テスト",
            autoPin=True,
            patch=[{"op": "replace", "path": "/cameras/back/eye", "value": [0, 0, 0]}],
        )
        self.assertEqual(bad_prop.status, 422)
        self.assertEqual(self.studio.reference_source, ref_before)
        self.assertIsNone(self.studio.active_proposal)

        # 3) Reject without active proposal returns 409 (does not pop normal edit)
        edit_resp = await self.post(
            "/api/edit",
            patch=[{"op": "replace", "path": "/cameras/back/eye/1", "value": 0.9}],
        )
        self.assertEqual(edit_resp.status, 200)
        no_prop = await self.post("/api/proposal/decide", decision="reject")
        self.assertEqual(no_prop.status, 409)
        self.assertEqual(self.studio.doc["cameras"]["back"]["eye"][1], 0.9)

        # 4) Duplicate active proposal is rejected with 409
        add_n = await self.post("/api/notes", action="add", frame=0, text="テスト")
        nid = (await add_n.json())["notes"][0]["id"]
        ok_prop = await self.post(
            "/api/proposal",
            title="提案1",
            noteIds=[nid],
            patch=[{"op": "replace", "path": "/cameras/back/eye/1", "value": 1.3}],
        )
        self.assertEqual(ok_prop.status, 200)
        dup_prop = await self.post(
            "/api/proposal",
            title="提案2",
            patch=[{"op": "replace", "path": "/cameras/back/eye/1", "value": 1.4}],
        )
        self.assertEqual(dup_prop.status, 409)

        # 5) Reject after another edit returns 409 without popping the user's edit
        user_edit = await self.post(
            "/api/edit",
            patch=[{"op": "replace", "path": "/cameras/back/eye/1", "value": 1.5}],
        )
        self.assertEqual(user_edit.status, 200)
        stale_rej = await self.post("/api/proposal/decide", decision="reject")
        self.assertEqual(stale_rej.status, 409)
        self.assertEqual(self.studio.doc["cameras"]["back"]["eye"][1], 1.5)

        # Undo the user edit, then simulate notes-write failure on reject -> retry must NOT pop user's earlier 0.9 edit
        undo_resp = await self.post("/api/edit", action="undo")
        self.assertEqual(undo_resp.status, 200)
        orig_write = self.studio._write_notes

        def fail_once(_notes):
            raise OSError("disk full")

        self.studio._write_notes = fail_once
        try:
            failed_rej = await self.post("/api/proposal/decide", decision="reject")
            self.assertEqual(failed_rej.status, 422)
        finally:
            self.studio._write_notes = orig_write

        self.assertEqual(self.studio.doc["cameras"]["back"]["eye"][1], 0.9)
        retry_rej = await self.post("/api/proposal/decide", decision="reject")
        self.assertEqual(retry_rej.status, 200, await retry_rej.text())
        # Earlier 0.9 edit must still be intact!
        self.assertEqual(self.studio.doc["cameras"]["back"]["eye"][1], 0.9)
        notes_final = await (await self.client.get("/api/notes")).json()
        self.assertEqual(notes_final["notes"][0]["status"], "open")

    async def test_eval_expressions_step_interpolation(self):
        self.studio.doc["nodes"]["red"]["expressions"] = {
            "blink": {
                "interpolation": "STEP",
                "keys": [{"frame": 0, "value": 0.2}, {"frame": 4, "value": 1.0}],
            }
        }
        self.assertEqual(self.studio._eval_expressions_at(2)["red"]["blink"], 0.2)
        self.assertEqual(self.studio._eval_expressions_at(4)["red"]["blink"], 1.0)

    async def test_looks_list_try_consecutive_audition_and_affected_range(self):
        looks_resp = await self.client.get("/api/looks")
        self.assertEqual(looks_resp.status, 200)
        looks_data = await looks_resp.json()
        names = [item["name"] for item in looks_data["looks"]]
        self.assertIn("cyber_neon", names)
        self.assertIn("sunset_warm", names)

        # Try first look preset -> auto-pins A and sets kind="look"
        before_b = await (await self.frame(0)).read()
        t1 = await self.post("/api/look/try", name="cyber_neon")
        self.assertEqual(t1.status, 200, await t1.text())
        d1 = await t1.json()
        self.assertEqual(d1["proposal"]["kind"], "look")
        self.assertEqual(await (await self.frame(0, take="A")).read(), before_b)

        # Invalid look name must fail with 422 WITHOUT reverting the active look try-on
        bad = await self.post("/api/look/try", name="../bad")
        self.assertEqual(bad.status, 422)
        self.assertIsNotNone(self.studio.active_proposal)
        self.assertEqual(self.studio.active_proposal["kind"], "look")

        # Audition second look preset directly -> replaces first look while keeping original A!
        t2 = await self.post("/api/look/try", name="sunset_warm")
        self.assertEqual(t2.status, 200, await t2.text())
        self.assertEqual(await (await self.frame(0, take="A")).read(), before_b)

        # Reject restores original B cleanly
        rej = await self.post("/api/proposal/decide", decision="reject")
        self.assertEqual(rej.status, 200, await rej.text())
        self.assertEqual(await (await self.frame(0, take="B")).read(), before_b)

        # Proposal on specific camera reports affectedRange
        prop = await self.post(
            "/api/proposal",
            title="背面カメラ調整",
            patch=[{"op": "replace", "path": "/cameras/back/eye/1", "value": 1.1}],
        )
        self.assertEqual(prop.status, 200, await prop.text())
        pdata = await prop.json()
        self.assertEqual(pdata["proposal"]["affectedRange"], [2, 3])
        acc = await self.post("/api/proposal/decide", decision="accept")
        self.assertEqual(acc.status, 200)

        # Fit-face on fixture without humanoid head bone returns clean 422
        ff = await self.post("/api/camera/fit-face", frame=0)
        self.assertEqual(ff.status, 422)

    async def test_look_try_preserves_existing_post_indices_for_timeline_tracks(self):
        # Simulate a scene with post[0]=bloom animated by timeline.tracks targeting /post/0/strength
        doc = json.loads(self.path.read_text(encoding="utf-8"))
        doc["post"] = [{"op": "bloom", "radius": 0.3, "strength": 0.15}]
        doc["timeline"] = {
            "tracks": [
                {"target": "/post/0/strength", "keys": [{"t": 0, "v": 0.15}, {"t": 3, "v": 0.25}]}
            ]
        }
        self.path.write_text(json.dumps(doc), encoding="utf-8")
        await self.studio.reload()
        resp = await self.post("/api/look/try", name="sunset_warm")
        self.assertEqual(resp.status, 200)
        # Index 0 must remain bloom so /post/0/strength track stays valid!
        self.assertEqual(self.studio.doc["post"][0]["op"], "bloom")
        self.assertIn("strength", self.studio.doc["post"][0])
        # Accept sunset_warm, then re-trying the exact same sunset_warm must return 422 (no-op) without creating a proposal
        acc = await self.post("/api/proposal/decide", decision="accept")
        self.assertEqual(acc.status, 200)
        noop = await self.post("/api/look/try", name="sunset_warm")
        self.assertEqual(noop.status, 422)
        self.assertIsNone(self.studio.active_proposal)

        # Trailing dither constraint: post=[tone, dither] keeps dither at the end when trying cyber_neon
        doc2 = json.loads(self.path.read_text(encoding="utf-8"))
        doc2["post"] = [{"op": "tone", "curve": "neutral", "ev": 0}, {"op": "dither", "seed": 1}]
        doc2.pop("timeline", None)
        self.path.write_text(json.dumps(doc2), encoding="utf-8")
        await self.studio.reload()
        dither_resp = await self.post("/api/look/try", name="cyber_neon")
        self.assertEqual(dither_resp.status, 200, await dither_resp.text())
        self.assertEqual(self.studio.doc["post"][-1]["op"], "dither")
        rej = await self.post("/api/proposal/decide", decision="reject")
        self.assertEqual(rej.status, 200)

    async def test_instance_lock_and_export_api_endpoints(self):
        # 1) Instance lock file write (0600) & owner-checked removal
        self.studio.server_url = "http://127.0.0.1:8765"
        self.studio.write_instance_lock()
        self.assertTrue(self.studio.lock_path.exists())
        mode = self.studio.lock_path.stat().st_mode & 0o777
        self.assertEqual(mode, 0o600)
        lock_doc = json.loads(self.studio.lock_path.read_text(encoding="utf-8"))
        self.assertEqual(lock_doc["url"], "http://127.0.0.1:8765")
        self.assertEqual(lock_doc["token"], self.studio.token)
        self.studio.remove_instance_lock()
        self.assertFalse(self.studio.lock_path.exists())

        # 2) Export list & cancel unknown returns 404
        lst = await self.client.get("/api/exports")
        self.assertEqual(lst.status, 200)
        self.assertEqual((await lst.json())["jobs"], [])

        meta = await (await self.client.get("/api/meta")).json()
        miss = await self.client.delete(
            "/api/export/no_such_job", headers={"X-Studio-Token": meta["token"]}
        )
        self.assertEqual(miss.status, 404)

        # Invalid profile rejected with 422
        bad_prof = await self.post("/api/export", profile="unknown_profile")
        self.assertEqual(bad_prof.status, 422)

    async def test_director_draft_endpoint_preserves_locked_shot_and_supports_reject(self):
        before_b = await (await self.frame(0)).read()
        orig_cam0 = copy.deepcopy(self.studio.doc["cameras"]["front"])
        resp = await self.post(
            "/api/director/draft",
            lockedShots=[0],
            seed=1,
            minShotSec=0.4,
        )
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["proposal"]["kind"], "director")
        self.assertEqual(data["director"]["lockedCount"], 1)
        # Locked shot #0 camera must remain verbatim
        self.assertEqual(self.studio.doc["cameras"]["front"], orig_cam0)
        # Take A stays pre-draft
        self.assertEqual(await (await self.frame(0, take="A")).read(), before_b)

        # Reject cleanly restores original scene
        rej = await self.post("/api/proposal/decide", decision="reject")
        self.assertEqual(rej.status, 200, await rej.text())
        self.assertEqual(await (await self.frame(0, take="B")).read(), before_b)

    async def test_camera_targets_resolves_target_node_world_pivot(self):
        # red's parent "root" animates from [-0.55, 0, 0] (f0) to [0.55, 0, 0] (f3)
        self.doc["nodes"]["red"]["translation"] = [1.5, 2.0, -0.5]
        self.doc["cameras"]["front"]["targetNode"] = "red"
        self.doc["cameras"]["front"]["target"] = [0.0, 0.25, 0.0]
        self.doc["cameras"]["back"]["targetNode"] = "red"
        self.doc["cameras"]["back"]["target"] = [0.0, 0.25, 0.0]
        self.path.write_text(json.dumps(self.doc))
        await self.studio.reload()
        meta = await (await self.client.get("/api/meta")).json()
        self.assertEqual(meta["cameraTargets"]["front"], [0.95, 2.25, -0.5])
        # Per-frame /api/check returns the live evaluated target for the moving node
        chk0 = await (await self.client.get("/api/check", params={"frame": 0})).json()
        chk3 = await (await self.client.get("/api/check", params={"frame": 3})).json()
        self.assertEqual(chk0["cameraTarget"], [0.95, 2.25, -0.5])
        self.assertEqual(chk3["cameraTarget"], [2.05, 2.25, -0.5])

        # Excerpt profile skips non-intersecting shots instead of evaluating another camera
        self.doc["shots"] = [
            {"start": 0, "camera": "front"},
            {"start": 1, "camera": "back"},
            {"start": 3, "camera": "front"},
        ]
        self.doc["profiles"] = {"late": {"resolution": [96, 96], "excerpt": [1, 4]}}
        self.path.write_text(json.dumps(self.doc))
        self.studio.profile = "late"
        await self.studio.reload()
        meta_late = await (await self.client.get("/api/meta")).json()
        # front only appears at frame 3 inside excerpt [1, 4) -> root is at [0.55, 0, 0]
        self.assertEqual(meta_late["cameraTargets"]["front"], [2.05, 2.25, -0.5])

    async def test_camera_preview_fast_render_and_does_not_mutate_scene(self):
        orig_eye = copy.deepcopy(self.studio.doc["cameras"]["front"]["eye"])
        orig_gen = self.studio.generation
        baseline = await (await self.frame(0, quality="draft")).read()
        resp = await self.post(
            "/api/camera/preview",
            frame=0,
            camera="front",
            eye=[0.6, 0.3, 2.6],
            fov=50,
        )
        self.assertEqual(resp.status, 200)
        body = await resp.read()
        self.assertEqual(int(resp.headers["X-Studio-Width"]), 96)
        self.assertEqual(int(resp.headers["X-Studio-Height"]), 96)
        self.assertEqual(len(body), 96 * 96 * 4)
        self.assertNotEqual(body, baseline)
        # No mutation to scene doc, generation, or draft cache
        self.assertEqual(self.studio.generation, orig_gen)
        self.assertEqual(self.studio.doc["cameras"]["front"]["eye"], orig_eye)
        self.assertEqual(self.studio.views["draft"].doc["cameras"]["front"]["eye"], orig_eye)
        self.assertEqual(await (await self.frame(0, quality="draft")).read(), baseline)
        # Invalid eye / fov rejected with 422, stale generation with 409
        bad = await self.post("/api/camera/preview", frame=0, camera="front", fov=200)
        self.assertEqual(bad.status, 422)
        stale = await self.client.post(
            "/api/camera/preview",
            json={"generation": orig_gen - 1, "frame": 0, "camera": "front", "eye": [0, 0, 3]},
            headers={"X-Studio-Token": self.studio.token},
        )
        self.assertEqual(stale.status, 409)

    async def test_priority_worker_preempts_background_and_preserves_order(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from studio_scheduler import Priority, PriorityAsyncLock, PriorityWorker

        executor = ThreadPoolExecutor(max_workers=1)
        worker = PriorityWorker(executor)
        try:
            started = threading.Event()
            release = threading.Event()
            order = []

            def blocker():
                started.set()
                release.wait(timeout=2.0)
                order.append("blocker")

            def record(tag):
                order.append(tag)
                return tag

            f_block = worker.submit(Priority.P3, blocker)
            await asyncio.to_thread(started.wait, 2.0)
            f_p4 = worker.submit(Priority.P4, record, "P4")
            f_p3 = worker.submit(Priority.P3, record, "P3")
            f_p1 = worker.submit(Priority.P1, record, "P1")
            f_p0 = worker.submit(Priority.P0, record, "P0")
            self.assertTrue(worker.has_higher_priority(Priority.P2))
            release.set()
            results = await asyncio.gather(f_block, f_p4, f_p3, f_p1, f_p0)
            self.assertEqual(results[1:], ["P4", "P3", "P1", "P0"])
            self.assertEqual(order, ["blocker", "P0", "P1", "P3", "P4"])
        finally:
            worker.close()
            executor.shutdown(wait=True)

        # PriorityAsyncLock wakes highest-priority waiter first and handles cancellation cleanly
        lock = PriorityAsyncLock()
        lock_order = []

        async def grab(prio, tag):
            async with lock.acquire_priority(prio):
                lock_order.append(tag)

        async with lock.acquire_priority(Priority.P1):
            t_p3 = asyncio.create_task(grab(Priority.P3, "P3"))
            t_cancel = asyncio.create_task(grab(Priority.P0, "CANCEL"))
            t_p0 = asyncio.create_task(grab(Priority.P0, "P0"))
            t_p1 = asyncio.create_task(grab(Priority.P1, "P1"))
            await asyncio.sleep(0)
            t_cancel.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t_cancel
        await asyncio.gather(t_p3, t_p0, t_p1)
        self.assertEqual(lock_order, ["P0", "P1", "P3"])

    async def test_background_prerender_cache_map_and_control(self):
        # Background prerender fills draft cache automatically without starving requests
        async with asyncio.timeout(5):
            while True:
                resp = await self.client.get("/api/cache/map")
                self.assertEqual(resp.status, 200)
                cmap = await resp.json()
                if cmap["cachedCount"] == cmap["totalFrames"]:
                    break
                await asyncio.sleep(0.02)
        self.assertEqual(cmap["totalFrames"], 4)
        self.assertEqual(cmap["status"], [1, 1, 1, 1])
        self.assertEqual(cmap["runs"], [[0, 4]])
        self.assertEqual(cmap["generation"], self.studio.generation)

        # Control endpoint validation & token guard
        unauth = await self.client.post("/api/prerender", json={"enabled": False})
        self.assertEqual(unauth.status, 403)
        bad_frame = await self.post("/api/prerender", frame=-1)
        self.assertEqual(bad_frame.status, 422)
        stale_map = await self.client.get("/api/cache/map", params={"generation": 0})
        self.assertEqual(stale_map.status, 409)

        # Disable prerender, edit back camera (frames 2..3), verify unchanged frames 0..1 stay disk-cached
        dis = await self.post("/api/prerender", enabled=False, frame=2)
        self.assertEqual(dis.status, 200)
        dis_data = await dis.json()
        self.assertFalse(dis_data["enabled"])
        self.assertEqual(dis_data["playhead"], 2)

        edit_resp = await self.post(
            "/api/edit",
            patch=[{"op": "replace", "path": "/cameras/back/eye/1", "value": 1.4}],
        )
        self.assertEqual(edit_resp.status, 200)
        cmap2 = await (await self.client.get("/api/cache/map")).json()
        self.assertEqual(cmap2["status"], [1, 1, 0, 0])
        self.assertEqual(cmap2["cachedCount"], 2)
        self.assertEqual(cmap2["runs"], [[0, 2]])

        # Re-enable prerender and confirm remaining frames 2..3 fill automatically
        en = await self.post("/api/prerender", enabled=True, frame=2)
        self.assertEqual(en.status, 200)
        async with asyncio.timeout(5):
            while True:
                cmap3 = await (await self.client.get("/api/cache/map")).json()
                if cmap3["cachedCount"] == 4:
                    break
                await asyncio.sleep(0.02)
        self.assertEqual(cmap3["status"], [1, 1, 1, 1])

    async def test_frames_batch_jpeg_and_raw_framing_and_bounds(self):
        gen = self.studio.generation
        resp = await self.client.get(
            "/api/frames",
            params={"start": 0, "count": 4, "generation": gen, "quality": "draft", "format": "jpeg"},
        )
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.headers["X-Studio-Format"], "jpeg")
        self.assertEqual(resp.headers["X-Studio-Frame-Count"], "4")
        self.assertEqual(resp.headers["X-Studio-Framing"], "u32le-index-u32le-length-payload")
        w = int(resp.headers["X-Studio-Width"])
        h = int(resp.headers["X-Studio-Height"])
        blob = await resp.read()
        off = 0
        decoded_indices = []
        while off < len(blob):
            idx, length = struct.unpack_from("<II", blob, off)
            off += 8
            payload = blob[off : off + length]
            off += length
            decoded_indices.append(idx)
            with Image.open(io.BytesIO(payload)) as img:
                self.assertEqual(img.format, "JPEG")
                self.assertEqual(img.size, (w, h))
        self.assertEqual(off, len(blob))
        self.assertEqual(decoded_indices, [0, 1, 2, 3])

        # Raw format matches single /frame RGBA bytes exactly
        raw_resp = await self.client.get(
            "/api/frames",
            params={"start": 1, "count": 2, "generation": gen, "quality": "draft", "format": "raw"},
        )
        self.assertEqual(raw_resp.status, 200)
        raw_blob = await raw_resp.read()
        idx1, len1 = struct.unpack_from("<II", raw_blob, 0)
        self.assertEqual(idx1, 1)
        self.assertEqual(len1, w * h * 4)
        single1 = await (await self.frame(1, quality="draft")).read()
        self.assertEqual(raw_blob[8 : 8 + len1], single1)

        # Bounds & validation checks
        self.assertEqual(
            (await self.client.get("/api/frames", params={"start": 0, "count": 31, "generation": gen})).status,
            400,
        )
        self.assertEqual(
            (await self.client.get("/api/frames", params={"start": 0, "count": 0, "generation": gen})).status,
            400,
        )
        self.assertEqual(
            (await self.client.get("/api/frames", params={"start": 0, "count": 2, "generation": gen - 1})).status,
            409,
        )
        self.assertEqual(
            (await self.client.get("/api/frames", params={"start": 0, "count": 2, "generation": gen, "format": "bmp"})).status,
            400,
        )

    async def test_proposal_decide_appends_decisions_jsonl(self):
        decisions_path = self.path.parent / ".cpu-render" / "decisions.jsonl"
        self.assertFalse(decisions_path.exists())

        # Propose and reject -> 1 line logged
        p1 = await self.post(
            "/api/proposal",
            title="背面カメラ引きテスト",
            patch=[{"op": "replace", "path": "/cameras/back/eye/1", "value": 1.25}],
        )
        self.assertEqual(p1.status, 200)
        r1 = await self.post("/api/proposal/decide", decision="reject")
        self.assertEqual(r1.status, 200)

        # Failed decide (no active proposal) must NOT append
        no_prop = await self.post("/api/proposal/decide", decision="accept")
        self.assertEqual(no_prop.status, 409)

        # Propose and accept -> 2nd line logged
        p2 = await self.post(
            "/api/proposal",
            title="背面カメラ採用テスト",
            patch=[{"op": "replace", "path": "/cameras/back/eye/1", "value": 1.35}],
        )
        self.assertEqual(p2.status, 200)
        a2 = await self.post("/api/proposal/decide", decision="accept")
        self.assertEqual(a2.status, 200)

        self.assertTrue(decisions_path.exists())
        lines = [
            json.loads(line)
            for line in decisions_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(lines), 2)
        for rec in lines:
            for key in (
                "timestamp",
                "generation",
                "proposalKind",
                "title",
                "decision",
                "affectedRange",
                "patchCount",
                "scenePath",
            ):
                self.assertIn(key, rec)
            self.assertEqual(rec["scenePath"], str(self.path.resolve()))
            self.assertEqual(rec["proposalKind"], "patch")
            self.assertEqual(rec["affectedRange"], [2, 3])
            self.assertEqual(rec["patchCount"], 1)
        self.assertEqual(lines[0]["decision"], "reject")
        self.assertEqual(lines[0]["title"], "背面カメラ引きテスト")
        self.assertEqual(lines[1]["decision"], "accept")
        self.assertEqual(lines[1]["title"], "背面カメラ採用テスト")

    async def test_phase5_face_presets_stamp_auto_looks_and_aov_export(self):
        from expression_fixture import build as build_vrm

        vrm_path = self.path.parent / "face.vrm"
        build_vrm(vrm_path)
        self.doc["nodes"]["hero"] = {"model": vrm_path.name}
        self.doc["shots"][0]["subjects"] = ["hero", "red"]
        self.path.write_text(json.dumps(self.doc))
        await self.studio.reload()

        # 1) New MV look presets registered in /api/looks and auditionable
        looks = (await (await self.client.get("/api/looks")).json())["looks"]
        names = [item["name"] for item in looks]
        self.assertIn("idol_sparkle", names)
        self.assertIn("cinematic_halation", names)
        try_idol = await self.post("/api/look/try", name="idol_sparkle")
        self.assertEqual(try_idol.status, 200, await try_idol.text())
        self.assertEqual((await self.post("/api/proposal/decide", decision="reject")).status, 200)

        # 2) Face presets + stamp proposal (requires token)
        presets_resp = await self.client.get("/api/face/presets")
        self.assertEqual(presets_resp.status, 200)
        presets = (await presets_resp.json())["presets"]
        preset_ids = [p["id"] for p in presets]
        self.assertIn("smile", preset_ids)

        unauth = await self.client.post(
            "/api/face/stamp",
            json={"generation": self.studio.generation, "startFrame": 0, "endFrame": 3, "preset": "smile"},
        )
        self.assertEqual(unauth.status, 403)

        stamp = await self.post(
            "/api/face/stamp",
            node="hero",
            startFrame=0,
            endFrame=3,
            preset="smile",
            intensity=0.8,
            fadeFrames=1,
        )
        self.assertEqual(stamp.status, 200, await stamp.text())
        stamp_data = await stamp.json()
        self.assertEqual(stamp_data["proposal"]["kind"], "face_stamp")
        self.assertIn("expressions", self.studio.doc["nodes"]["hero"])
        self.assertEqual((await self.post("/api/proposal/decide", decision="reject")).status, 200)

        # 3) Auto face patch proposal
        auto_resp = await self.post(
            "/api/face/auto",
            node="hero",
            enableLip=False,
            enableBlink=True,
            enableLook=True,
            seed=1,
        )
        self.assertEqual(auto_resp.status, 200, await auto_resp.text())
        self.assertEqual((await auto_resp.json())["proposal"]["kind"], "face_auto")
        self.assertEqual((await self.post("/api/proposal/decide", decision="accept")).status, 200)

        # 4) Non-blocking AOV export start & cancel
        aov_resp = await self.post("/api/export/aov", frames="0")
        self.assertEqual(aov_resp.status, 200, await aov_resp.text())
        job = (await aov_resp.json())["job"]
        self.assertEqual(job["kind"], "aov")
        exports = (await (await self.client.get("/api/exports")).json())["jobs"]
        self.assertTrue(any(j["id"] == job["id"] for j in exports))
        cancel = await self.client.delete(
            f"/api/export/{job['id']}",
            headers={"X-Studio-Token": self.studio.token},
        )
        self.assertEqual(cancel.status, 200)

    async def test_phase6_palette_fx_dance_and_section_template(self):
        fx_list = (await (await self.client.get("/api/palette/fx")).json())["presets"]
        self.assertTrue(any(p["id"] == "soft_stage_fog" for p in fx_list))

        fx_drop = await self.post(
            "/api/palette/fx/drop",
            presetId="soft_stage_fog",
            startFrame=0,
            endFrame=3,
            intensity=0.9,
            snapToBeat=False,
        )
        self.assertEqual(fx_drop.status, 200, await fx_drop.text())
        self.assertEqual((await fx_drop.json())["proposal"]["kind"], "fx_drop")
        self.assertIn("volume", self.studio.doc)
        self.assertEqual((await self.post("/api/proposal/decide", decision="reject")).status, 200)

        dance_resp = await self.client.get("/api/palette/dance", params={"startFrame": 0, "endFrame": 4})
        self.assertEqual(dance_resp.status, 200)
        self.assertGreaterEqual(len((await dance_resp.json())["candidates"]), 1)

        tpl_exp = await self.post(
            "/api/palette/template/export",
            startFrame=0,
            endFrame=4,
            name="chorus_a",
            label="サビA",
        )
        self.assertEqual(tpl_exp.status, 200, await tpl_exp.text())
        tpl = (await tpl_exp.json())["template"]
        self.assertEqual(tpl["name"], "chorus_a")

        tpl_apply = await self.post(
            "/api/palette/template/apply",
            template=tpl,
            targetStartFrame=1,
        )
        self.assertEqual(tpl_apply.status, 200, await tpl_apply.text())
        self.assertEqual((await tpl_apply.json())["proposal"]["kind"], "section_template")
        self.assertEqual((await self.post("/api/proposal/decide", decision="reject")).status, 200)

    async def test_phase7_qa_heatmap_fix_takes_and_preferences(self):
        # Make a long single shot (>5s at 24fps -> 150 frames) so QA heatmap produces a fixable longShot issue
        self.doc["frames"] = 150
        self.doc["shots"] = [{"start": 0, "camera": "front", "subjects": ["red"]}]
        self.path.write_text(json.dumps(self.doc))
        await self.studio.reload()

        hm_resp = await self.client.get("/api/qa/heatmap")
        self.assertEqual(hm_resp.status, 200, await hm_resp.text())
        hm = await hm_resp.json()
        self.assertIn("buckets", hm)
        self.assertFalse(hm["ok"])
        fixable = [it for it in hm["issues"] if it.get("fixable")]
        self.assertGreaterEqual(len(fixable), 1)

        fix_resp = await self.post("/api/qa/fix", issueId=fixable[0]["id"])
        self.assertEqual(fix_resp.status, 200, await fix_resp.text())
        self.assertEqual((await fix_resp.json())["proposal"]["kind"], "qa_fix")
        self.assertEqual((await self.post("/api/proposal/decide", decision="accept")).status, 200)

        # Generate takes, list them, try a take, and verify stale baseHash -> 409
        gen_resp = await self.post("/api/takes/generate", count=3, seed=2)
        self.assertEqual(gen_resp.status, 200, await gen_resp.text())
        takes = (await gen_resp.json())["takes"]
        self.assertEqual(len(takes), 3)

        list_resp = await self.client.get("/api/takes")
        self.assertEqual(list_resp.status, 200)
        self.assertEqual(len((await list_resp.json())["takes"]), 3)

        take_id = takes[0]["id"]
        try_resp = await self.post(f"/api/takes/{take_id}/try")
        self.assertEqual(try_resp.status, 200, await try_resp.text())
        self.assertEqual((await try_resp.json())["proposal"]["kind"], "take_try")
        self.assertEqual((await self.post("/api/proposal/decide", decision="accept")).status, 200)

        # Now doc changed -> trying another take with old baseHash must return 409 (needsRebase)
        stale_try = await self.post(f"/api/takes/{takes[1]['id']}/try")
        self.assertEqual(stale_try.status, 409)

        # Preferences endpoint reflects logged accept decisions from decisions.jsonl
        prefs_resp = await self.client.get("/api/preferences")
        self.assertEqual(prefs_resp.status, 200)
        prefs = (await prefs_resp.json())["preferences"]
        self.assertGreaterEqual(prefs["count"], 2)
        self.assertAlmostEqual(prefs["acceptRate"], 1.0)

    async def test_phase8_wizard_draft_endpoint(self):
        self.doc["frames"] = 120
        self.doc["cameras"]["side"] = {
            "eye": [2.2, 1.2, 2.0],
            "target": [0.0, 0.8, 0.0],
            "fov": 40.0,
        }
        self.doc["shots"] = [
            {"start": 0, "camera": "front", "subjects": ["red"]},
            {"start": 60, "camera": "side", "subjects": ["red"]},
        ]
        self.path.write_text(json.dumps(self.doc))
        await self.studio.reload()
        before_doc = copy.deepcopy(self.studio.doc)

        resp = await self.post(
            "/api/wizard/draft",
            lockedShots=[0],
            style="idol",
            seed=1,
            enableFace=False,
            enableFx=True,
        )
        self.assertEqual(resp.status, 200, await resp.text())
        body = await resp.json()
        self.assertEqual(body["proposal"]["kind"], "wizard")
        # Locked shot 0 must keep its camera and start frame
        self.assertEqual(self.studio.doc["shots"][0]["start"], 0)
        self.assertEqual(self.studio.doc["shots"][0]["camera"], "front")

        # Clean reject restores exact pre-proposal document
        rej = await self.post("/api/proposal/decide", decision="reject")
        self.assertEqual(rej.status, 200, await rej.text())
        self.assertEqual(self.studio.doc, before_doc)

    async def test_layout_targets_and_node_light_preview_no_mutation(self):
        # Add a punctual light with non-saturated lighting so light movement visibly changes shading
        self.doc["light"] = {"ambient": 0.1, "diffuse": 0.2}
        self.doc["nodes"]["red"]["color"] = [0.6, 0.6, 0.6]
        self.doc["lights"] = [
            {
                "id": "key_point",
                "type": "point",
                "position": [0.8, 1.4, 1.5],
                "color": [0.2, 0.8, 1.0],
                "intensity": 6.0,
                "range": 4.0,
            }
        ]
        self.path.write_text(json.dumps(self.doc))
        await self.studio.reload()

        targets_resp = await self.client.get("/api/layout/targets")
        self.assertEqual(targets_resp.status, 200)
        targets = await targets_resp.json()
        self.assertTrue(targets["ok"])
        node_names = [n["name"] for n in targets["nodes"]]
        self.assertIn("red", node_names)
        self.assertEqual(len(targets["lights"]), 1)
        self.assertEqual(targets["lights"][0]["name"], "key_point")
        self.assertEqual(targets["lights"][0]["position"], [0.8, 1.4, 1.5])

        orig_doc = copy.deepcopy(self.studio.doc)
        orig_gen = self.studio.generation
        baseline = await (await self.frame(0, quality="draft")).read()

        # Node translation + rotation live preview
        resp = await self.post(
            "/api/node/preview",
            frame=0,
            node="red",
            translation=[0.45, 0.25, 0.0],
            rotation=[0.0, 0.38268, 0.0, 0.92388],
        )
        self.assertEqual(resp.status, 200)
        body = await resp.read()
        self.assertEqual(int(resp.headers["X-Studio-Width"]), 96)
        self.assertEqual(int(resp.headers["X-Studio-Height"]), 96)
        self.assertIn("X-Studio-Ms", resp.headers)
        self.assertEqual(len(body), 96 * 96 * 4)
        self.assertNotEqual(body, baseline)

        # Punctual light live preview (move behind the object out of range)
        light_resp = await self.post(
            "/api/node/preview",
            frame=0,
            light="key_point",
            position=[0.0, 0.0, -5.0],
        )
        self.assertEqual(light_resp.status, 200)
        light_body = await light_resp.read()
        self.assertEqual(len(light_body), 96 * 96 * 4)
        self.assertNotEqual(light_body, baseline)

        # Zero mutation to doc, generation, draft scene, or frame cache
        self.assertEqual(self.studio.generation, orig_gen)
        self.assertEqual(self.studio.doc, orig_doc)
        self.assertEqual(await (await self.frame(0, quality="draft")).read(), baseline)

        # Invalid requests rejected with 422, stale generation with 409
        bad_missing = await self.post("/api/node/preview", frame=0, translation=[0, 0, 0])
        self.assertEqual(bad_missing.status, 422)
        bad_both = await self.post(
            "/api/node/preview", frame=0, node="red", light=0, translation=[0, 0, 0]
        )
        self.assertEqual(bad_both.status, 422)
        bad_node = await self.post(
            "/api/node/preview", frame=0, node="nonexistent", translation=[0, 0, 0]
        )
        self.assertEqual(bad_node.status, 422)
        bad_rot = await self.post(
            "/api/node/preview", frame=0, node="red", rotation=[0, 0, 0, 0]
        )
        self.assertEqual(bad_rot.status, 422)
        stale = await self.client.post(
            "/api/node/preview",
            json={"generation": orig_gen - 1, "frame": 0, "node": "red", "translation": [0, 0, 0]},
            headers={"X-Studio-Token": self.studio.token},
        )
        self.assertEqual(stale.status, 409)


if __name__ == "__main__":
    unittest.main()
