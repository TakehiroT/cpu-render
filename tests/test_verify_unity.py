"""Unity や VRM がなくても、座標と材質の受け渡しを検証する。"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from verify_unity import camera_data, export_geometry, reference_scene, visible_texture
from verify_v4 import comparison_scene

from render import Texture
from scene_draw import camera_matrix, shape


class UnityExportTests(unittest.TestCase):
    def test_stage_is_opt_in(self):
        stage = comparison_scene("v4-stage")
        self.assertTrue(stage.pop("gtao")["enabled"])
        deck = stage["nodes"]["deck"]
        (mirror,) = stage.pop("reflectors")
        self.assertEqual(mirror["position"][1], deck["translation"][1] + deck["scale"][1] / 2)
        self.assertEqual(stage, comparison_scene("v4"))
        self.assertNotIn("v4", comparison_scene())
        ref = reference_scene()
        self.assertNotIn("distortion", ref["v4"]["finish"])
        self.assertNotIn("dof", [p["op"] for p in ref["post"]])

    def test_eye_uses_emissive_texture_only_for_black_base(self):
        eye = shape("sphere", [0, 0, 0], [1, 1, 1], 1)
        eye.owner = "sophia"
        pixels = np.array([[[190, 145, 255, 255]]], np.uint8)
        eye.mat.emission = Texture(pixels.ctypes.data, 1, 1, 10497, 10497)
        self.assertEqual(visible_texture(eye).pixels, pixels.ctypes.data)
        eye.mat.base_factor[0] = 1.0
        self.assertIsNone(visible_texture(eye).pixels)

    def test_projection_excludes_hidden_vertices_and_keeps_roll(self):
        state = {"camera": {"fov": 90}, "eye": [0, 0, 1]}
        mvp = camera_matrix(state["eye"], [0, 0, 0], 90, 2, 0.02, 100, roll_deg=90)
        positions = np.tile([[0.5, 0, 0], [0, 0, 2]], (1500, 1))
        data = camera_data(state, mvp, positions, 200, 100)
        np.testing.assert_allclose(data["forward"], [0, 0, -1])
        np.testing.assert_allclose(data["up"], [-1, 0, 0], atol=1e-10)
        expected = np.tile([0.5, 0, 0, 100, 25], (32, 1))
        np.testing.assert_allclose(np.reshape(data["checks"], (-1, 5)), expected)

    def test_static_topology_dynamic_pose(self):
        batch = shape("sphere", [1, 0, 0], [0, 0, 0], 1)
        batch.owner = "sophia"
        eye = [0, 0, 2]
        mvp = camera_matrix(eye, [0, 0, 0], 60, 2, 0.02, 100)

        def geometry(i, *, out_camera_state):
            out_camera_state.update(camera={"fov": 60}, eye=eye)
            pose = SimpleNamespace(**vars(batch))
            pose.pos = batch.pos + [0.1 * i, 0, 0]
            if i == 2:
                pose.ids = batch.ids[::-1]
            return i, None, {}, [], [pose], mvp, []

        scene = SimpleNamespace(w=200, h=100, frame_geometry=geometry)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            export_geometry(scene, reference_scene(), folder, [0, 1])
            meta = json.loads((folder / "manifest.json").read_text())
            self.assertEqual([f["index"] for f in meta["frames"]], [0, 1])
            with (folder / "geometry.bin").open("rb") as stream:
                np.testing.assert_array_equal(np.fromfile(stream, "<f4", batch.uv.size), batch.uv.ravel())
                indices = np.fromfile(stream, "<i4", batch.ids.size)
                np.testing.assert_array_equal(indices, batch.ids[:, ::-1].ravel())
                frames = np.fromfile(stream, "<f4").reshape(2, 2, -1, 3)
                np.testing.assert_allclose(frames[1, 0, :, 0] - frames[0, 0, :, 0], 0.1, atol=1e-6)
            with self.assertRaisesRegex(ValueError, "頂点構成"):
                export_geometry(scene, reference_scene(), folder, [0, 2])
