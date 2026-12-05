"""LEDの反射、連番の内容依存、解析粒子と足元影を実描画で検査する。"""

import hashlib
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from frame_cache import FrameKeys
from scene import Scene, SceneError
from stage_effects import Particles
from test_choreography import write_motion_model


def fixture():
    return {
        "version": 1,
        "frames": 24,
        "fps": 24,
        "resolution": [192, 128],
        "samples": 1,
        "background": [0.01, 0.01, 0.01],
        "light": {"ambient": 1, "diffuse": 0, "direction": [0, 1, 1]},
        "nodes": {
            "floor": {
                "shape": "plane",
                "scale": [8, 1, 8],
                "color": [0.18, 0.18, 0.18],
            },
            "led": {
                "shape": "plane",
                "translation": [0, 1.3, -1],
                "scale": [2.8, 1, 1.8],
                "rotation": [2**-0.5, 0, 0, 2**-0.5],
            },
        },
        "cameras": {"front": {"eye": [0, 2, 5], "target": [0, 0.6, 0], "fov": 40}},
        "shots": [{"start": 0, "camera": "front"}],
        "reflectors": [
            {
                "position": [0, 0, 0],
                "normal": [0, 1, 0],
                "size": [8, 8],
                "reflectivity": 0.5,
                "roughness": 0,
                "wetness": 1,
            }
        ],
        "stageEffects": {
            "screens": [{"node": "led", "files": ["red.png", "blue.png"], "fps": 2}]
        },
    }


class StageEffectsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        Image.new("RGBA", (16, 16), (255, 0, 0, 255)).save(self.root / "red.png")
        Image.new("RGBA", (16, 16), (0, 0, 255, 255)).save(self.root / "blue.png")
        self.path = self.root / "scene.json"

    def scene(self, doc=None):
        self.path.write_text(json.dumps(fixture() if doc is None else doc))
        return Scene(self.path)

    def test_sequence_led_changes_real_reflection_and_is_frame_independent(self):
        project = self.scene()
        red, blue = project.frame(0), project.frame(12)
        changed = (red != blue).any(axis=2)
        # 床側までLEDの赤/青変更が届き、鏡像が別経路で固定されていない。
        self.assertGreater(changed[90:].sum(), 100)
        self.assertGreater(
            (red[90:, :, 0].astype(int) > red[90:, :, 2].astype(int) + 30).sum(), 20
        )
        self.assertGreater(
            (blue[90:, :, 2].astype(int) > blue[90:, :, 0].astype(int) + 30).sum(), 20
        )
        frames = [0, 3, 8, 12, 19, 23]
        expected = [hashlib.sha256(project.frame(f)).hexdigest() for f in frames]
        with ThreadPoolExecutor(4) as pool:
            actual = list(
                pool.map(
                    lambda f: hashlib.sha256(project.frame(f)).hexdigest(), frames[::-1]
                )
            )
        self.assertEqual(actual, expected[::-1])
        self.assertEqual(
            hashlib.sha256(self.scene().frame(12)).hexdigest(), expected[3]
        )

    def test_unused_sequence_image_edit_only_invalidates_selected_frames(self):
        first = self.scene()
        before = FrameKeys(first, "test")
        hashes = [before.key(f) for f in range(24)]
        Image.new("RGBA", (16, 16), (0, 255, 0, 255)).save(self.root / "blue.png")
        after = FrameKeys(self.scene(), "test")
        self.assertEqual(
            [f for f in range(24) if hashes[f] != after.key(f)], list(range(12, 24))
        )

    def test_led_bounce_tracks_texture_in_world_space_and_smooths_cuts(self):
        doc = fixture()
        doc.pop("reflectors")
        baseline = self.scene(doc).frame(12)
        doc["stageEffects"]["screens"][0]["bounce"] = {"windowFrames": 4, "intensity": 3}
        scene = self.scene(doc)
        lights = scene.frame_inputs(12)[6]["lights"]
        self.assertEqual(len(lights), 3)
        np.testing.assert_allclose(lights[0]["color"], [0.75, 0, 0.25])
        np.testing.assert_allclose(lights[0]["position"], [-2.8 / 3, 1.3, -1])
        self.assertTrue(np.any(scene.frame(12)[100:] != baseline[100:]))
        frames = [0, 1, 11, 12, 13, 15, 23]
        expected = {f: scene.frame(f).tobytes() for f in frames}
        for f in reversed(frames):
            self.assertEqual(scene.frame(f).tobytes(), expected[f])
        with ThreadPoolExecutor(3) as pool:
            for f, rgb in zip(frames, pool.map(scene.frame, frames)):
                self.assertEqual(rgb.tobytes(), expected[f])
        # 直前の赤素材だけを差し替えても、平滑窓を抜けるまではキーが変わる。
        before = FrameKeys(scene, "test")
        keys = [before.key(f) for f in range(12, 16)]
        Image.new("RGB", (16, 16), (0, 255, 0)).save(self.root / "red.png")
        after = FrameKeys(self.scene(doc), "test")
        self.assertEqual([keys[i] == after.key(12 + i) for i in range(4)],
                         [False, False, False, True])

    def test_full_bounce_window_reuses_the_previous_63_samples(self):
        doc = fixture()
        doc["frames"] = 67
        doc["stageEffects"]["screens"] = [{"node": "led", "bounce": {"windowFrames": 64}}]
        screen = self.scene(doc).stage_effects.screens[0]
        screen.lights(64, np.eye(4))
        with patch.object(screen, "material", wraps=screen.material) as material:
            screen.lights(65, np.eye(4))
            screen.lights(66, np.eye(4))
            self.assertEqual(material.call_count, 2)

    def test_led_bands_respect_texture_order_visibility_and_light_budget(self):
        doc = fixture()
        bands = np.array([[[255, 0, 0], [0, 128, 0], [0, 0, 255]]], dtype=np.uint8)
        Image.fromarray(bands).save(self.root / "red.png")
        doc["stageEffects"]["screens"][0]["bounce"] = {}
        doc["nodes"]["led"]["visible"] = [1, 24]
        scene = self.scene(doc)
        self.assertNotIn("lights", scene.frame_inputs(0)[6])
        colors = [light["color"] for light in scene.frame_inputs(1)[6]["lights"]]
        np.testing.assert_allclose(colors, np.diag([1, 0.2158605, 1]), rtol=1e-6)
        doc["lights"] = [{"id": f"fill-{i}", "type": "point", "position": [0, 1, 0]} for i in range(62)]
        with self.assertRaisesRegex(SceneError, "64"):
            self.scene(doc)

    def test_procedural_led_is_pure_and_synchronizes_to_beats(self):
        doc = fixture()
        doc["stageEffects"]["screens"] = [
            {"node": "led", "color": [1, 0.3, 0.1], "speed": 1}
        ]
        project = self.scene(doc)
        first = project.frame(3)
        self.assertFalse(np.array_equal(first, project.frame(6)))
        np.testing.assert_array_equal(first, project.frame(3))

    def test_particle_closed_trajectory_ignores_evaluation_order(self):
        for kind in ("light", "confetti", "spark", "rain", "snow"):
            with self.subTest(kind=kind):
                spec = {
                    "count": 2000,
                    "seed": 7,
                    "kind": kind,
                    "loop": True,
                    "lifetime": 2,
                }
                p = Particles(spec, 24, 0)
                expected = p.state(17)[0]
                p.state(2000)
                np.testing.assert_array_equal(expected, p.state(17)[0])
                np.testing.assert_array_equal(
                    expected, Particles(spec, 24, 0).state(17)[0]
                )

    def test_particle_draw_is_reproducible_and_adds_geometry(self):
        doc = fixture()
        doc["stageEffects"]["particles"] = [
            {
                "count": 64,
                "seed": 17,
                "origin": [0, 1, 0],
                "area": [2, 1, 1],
                "loop": True,
                "gravity": [0, -0.2, 0],
                "size": 0.03,
            }
        ]
        project = self.scene(doc)
        before = project.frame(5)
        np.testing.assert_array_equal(before, project.frame(5))
        doc["stageEffects"].pop("particles")
        self.assertFalse(np.array_equal(before, self.scene(doc).frame(5)))

    def test_contact_shadow_does_not_modify_face_pixels(self):
        write_motion_model(self.root / "actor.glb", 0)
        doc = fixture()
        doc.pop("reflectors")
        doc["stageEffects"] = {
            "contactShadows": [
                {"actor": "dancer", "radius": 0.28, "strength": 0.9, "height": 0.2}
            ]
        }
        doc["nodes"]["dancer"] = {"model": "actor.glb"}
        doc["nodes"].pop("led")
        with_shadow = self.scene(doc).frame(0)
        doc.pop("stageEffects")
        plain = self.scene(doc).frame(0)
        self.assertGreater((with_shadow != plain).any(axis=2)[75:].sum(), 10)
        np.testing.assert_array_equal(with_shadow[:65], plain[:65])

    def test_unknown_screen_reference_is_input_error(self):
        doc = fixture()
        doc["stageEffects"]["screens"][0]["node"] = "missing"
        with self.assertRaises(SceneError):
            self.scene(doc)
