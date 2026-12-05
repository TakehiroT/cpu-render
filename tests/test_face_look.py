"""顔ルックのゼロ影響・光追従・同一所有者の髪影・並列再現を実描画する。"""
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from render import material
from scene import Scene, SceneError
from scene_draw import camera_matrix, draw_scene, shape
from test_mtoon import source
from test_scene import fixture


def geometry():
    face = shape("sphere", [1, 1, 1], [0, 0, 0], 1)
    face.owner = "actor"
    face.mat = material(None, source(), full_mtoon=True)
    face.normal[:] = [0, 0, 1]
    f = face.mat.face
    f.center[:] = [0, 0, 0]
    f.basis[:] = np.eye(3).ravel()
    f.radius[:] = [1, 1, 1]
    f.highlight_size = .15
    hair = shape("box", [0, 0, 0], [0, 0, 0], 1)
    hair.pos = np.ascontiguousarray(hair.pos * [.4, .2, .02] + [0, .2, .5])
    hair.owner = "actor"
    return face, hair


def draw(batches, direction=(.5, .6, 1), eye=(0, 0, 3)):
    mvp = camera_matrix(eye, [0, 0, 0], 30, 1, .1, 10)
    light = {"direction": direction, "color": [1, .9, .8], "ambient": .3,
             "diffuse": .7, "shadowMap": 0}
    return draw_scene(batches, mvp, 128, 128, 1, [.03] * 3, light)[0]


class FaceLookTests(unittest.TestCase):
    def test_zero_controls_preserve_existing_pixels(self):
        face, _ = geometry()
        before = draw([face])
        face.mat.face.role = 1
        np.testing.assert_array_equal(before, draw([face]))
        face.mat.face.role = 2
        np.testing.assert_array_equal(before, draw([face]))

    def test_ellipsoid_normals_change_only_inside_the_range(self):
        face, _ = geometry()
        before = draw([face])
        face.mat.face.role = 1
        face.mat.face.normal_strength = .8
        after = draw([face])
        self.assertGreater(np.count_nonzero(after != before), 100)
        face.mat.face.center[:] = [100, 0, 0]
        np.testing.assert_array_equal(before, draw([face]))

    def test_highlight_follows_camera_and_main_light(self):
        face, _ = geometry()
        face.mat.face.role = 2
        face.mat.face.highlight_strength = 2
        def highlight(direction, eye):
            a = draw([face], direction, eye)
            mat = type(face.mat).from_buffer_copy(face.mat)
            mat.face.highlight_strength = 0
            b = draw([replace(face, mat=mat)], direction, eye)
            delta = a.astype(int) - b.astype(int)
            self.assertGreater(delta.max(), 10)
            return np.unravel_index(np.argmax(delta.sum(axis=2)), a.shape[:2])
        a = highlight((-.6, .5, 1), (0, 0, 3))
        b = highlight((.6, .5, 1), (0, 0, 3))
        c = highlight((-.6, .5, 1), (.8, 0, 3))
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, c)

    def test_hair_shadow_is_colored_and_only_uses_its_own_actor(self):
        face, hair = geometry()
        face.mat.face.role = 1
        hair.mat.face.role = 3
        before = draw([face, hair])
        f = face.mat.face
        f.shadow_offset, f.shadow_opacity, f.shadow_softness = .08, .7, .003
        f.shadow_color[:] = [.2, .5, .8]
        after = draw([face, hair])
        delta = before.astype(int)-after.astype(int)
        self.assertGreater(np.count_nonzero(delta), 100)
        self.assertGreaterEqual(delta.min(), 0)
        f.shadow_opacity = 0
        np.testing.assert_array_equal(before, draw([face, hair]))
        f.shadow_opacity = .7
        np.testing.assert_array_equal(before, draw([face, replace(hair, owner="other")]))

    def test_order_and_parallel_frames_match(self):
        face, hair = geometry()
        face.mat.face.role = 1
        face.mat.face.normal_strength = .6
        face.mat.face.shadow_opacity = .7
        face.mat.face.shadow_offset = .05
        hair.mat.face.role = 3
        def frame(index):
            return draw([face, hair], (index * .2 - .5, .7, 1))
        before = {i: frame(i) for i in range(6)}
        for i in reversed(range(6)):
            np.testing.assert_array_equal(before[i], frame(i))
        with ThreadPoolExecutor(max_workers=3) as pool:
            after = list(pool.map(frame, [3, 0, 5, 1, 4, 2]))
        for i, rgb in zip([3, 0, 5, 1, 4, 2], after):
            np.testing.assert_array_equal(before[i], rgb)

    def test_alpha_cutout_and_hair_behind_face_do_not_cast_foreground_shadow(self):
        face, hair = geometry()
        face.mat.face.role = 1
        face.mat.face.shadow_offset = .08
        face.mat.face.shadow_opacity = .8
        face.mat.face.shadow_color[:] = [.1, .1, .1]
        transparent = source()
        transparent["alphaMode"] = "MASK"
        transparent["alphaCutoff"] = .5
        transparent["pbrMetallicRoughness"]["baseColorFactor"][3] = 0
        hair.mat = material(None, transparent, full_mtoon=True)
        hair.mat.face.role = 3
        np.testing.assert_array_equal(draw([face]), draw([face, hair]))
        hair.mat = material(None, source(), full_mtoon=True)
        hair.mat.face.role = 3
        hair.pos[:, 2] -= 1
        on = draw([face, hair])
        face.mat.face.shadow_opacity = 0
        np.testing.assert_array_equal(on, draw([face, hair]))

    def test_schema_rejects_unknown_and_nonphysical_parameters(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scene.json"
            for invalid in ({"unknown": 1}, {"normal": {"strength": 2}},
                            {"normal": {"radius": [1, 0, 1]}},
                            {"catchlight": {"size": 0}}, {"hairShadow": {"opacity": -1}},
                            {"materials": {"skin": {"typo": True}}}):
                d = fixture() | {"faceLook": invalid}
                path.write_text(json.dumps(d))
                with self.subTest(invalid=invalid), self.assertRaises(SceneError):
                    Scene(path)
            d = fixture()
            path.write_text(json.dumps(d))
            before = Scene(path).frame(0)
            d["faceLook"] = False
            path.write_text(json.dumps(d))
            np.testing.assert_array_equal(before, Scene(path).frame(0))
            d["nodes"]["red"]["faceLook"] = {}
            path.write_text(json.dumps(d))
            with self.assertRaisesRegex(SceneError, "VRM"):
                Scene(path)

    def test_vrm_rig_material_override_and_dependency(self):
        from test_spring_bone import ribbon_document, write_glb, scene_document
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = ribbon_document()
            model["extensions"]["VRMC_vrm"] = {"humanoid": {"humanBones": {"head": {"node": 0}}}}
            model["materials"][0] = source() | {"name": "custom-face"}
            write_glb(root / "ribbon.glb", model)
            d = scene_document()
            d["nodes"]["doll"].pop("springBone", None)
            d["mtoon"] = True
            d["faceLook"] = {"materials": {"custom-face": {"role": "face", "normal": {"strength": .4}}}}
            path = root / "scene.json"
            path.write_text(json.dumps(d))
            scene = Scene(path)
            batch = next(b for b in scene.frame_geometry(0)[4] if b.slot == 0)
            self.assertEqual(batch.mat.face.role, 1)
            self.assertAlmostEqual(batch.mat.face.normal_strength, .4)
            a = scene.frame_dependencies(0)["faceLook"]
            d["nodes"]["doll"]["faceLook"] = {"normal": {"strength": .2}}
            path.write_text(json.dumps(d))
            other = Scene(path)
            self.assertNotEqual(a, other.frame_dependencies(0)["faceLook"])
            d["faceLook"]["eyeMaterials"] = ["missing"]
            path.write_text(json.dumps(d))
            with self.assertRaisesRegex(SceneError, "材質"):
                Scene(path)
