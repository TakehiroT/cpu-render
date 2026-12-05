"""配置・視線・観客の履歴を持たない実描画とキャッシュを確認する。"""
import copy
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from formation import Formation
from frame_cache import FrameCache, FrameKeys
from scene import Scene, SceneError
from test_scene import fixture


def solver(members, avoidance=None, nodes=None):
    nodes = nodes or {name: {} for name in members}
    spec = {"members": members}
    if avoidance is not None:
        spec["avoidance"] = avoidance
    return Formation(SimpleNamespace(doc={"formation": spec}, frames=24, timeline=None,
                                     order=list(nodes), transforms={n:SimpleNamespace(at=lambda frame:{}) for n in nodes},
                                     evaluated=lambda group,value,frame:value,
                                     nodes=nodes, node_models=dict.fromkeys(members)))


class FormationTests(unittest.TestCase):
    def test_overlaps_resolve_and_input_order_does_not_change_result(self):
        members = {name: {"position": [0, 0, 0]} for name in ("b", "a", "c")}
        rig = solver(members)
        matrices = {name: np.eye(4) for name in members}
        visible = dict.fromkeys(members, True)
        a = rig.apply(0, matrices, visible)
        b = solver(dict(reversed(list(members.items())))).apply(0, matrices, visible)
        for name in members:
            np.testing.assert_array_equal(a[name], b[name])
            np.testing.assert_array_equal(matrices[name], np.eye(4))
        for x, y in (("a", "b"), ("a", "c"), ("b", "c")):
            self.assertGreaterEqual(np.linalg.norm(a[x][:3, 3]-a[y][:3, 3]), .9-1e-7)

    def test_subframes_and_descendants_follow_the_formation(self):
        members = {"a": {"position": {"keys": [{"frame": 0, "value": [-1, 0, 0]},
                                                         {"frame": 23, "value": [1, 0, 0]}]}}}
        nodes = {"a": {}, "prop": {"parent": "a"}}
        rig = solver(members, nodes=nodes)
        matrices = {name: np.eye(4) for name in nodes}
        for frame in [23, 4.5, 0, 12]:
            values = rig.apply(frame, matrices, dict.fromkeys(nodes, True))
            self.assertAlmostEqual(values["a"][0, 3], -1+frame/23*2)
            np.testing.assert_array_equal(values["a"], values["prop"])

    def test_hidden_members_do_not_push_visible_members(self):
        rig = solver({"a": {}, "b": {}})
        world = {name: np.eye(4) for name in ("a", "b")}
        out = rig.apply(0, world, {"a": True, "b": False})
        np.testing.assert_array_equal(out["a"], world["a"])
        off = solver({"a": {}, "b": {}}, avoidance=False).apply(0, world, {"a": True, "b": True})
        np.testing.assert_array_equal(off["a"], world["a"])

    def test_crossing_members_pass_without_a_one_frame_position_flip(self):
        members = {}
        for name, direction in (("a", 1), ("b", -1)):
            members[name] = {"position": {"keys": [{"frame": 0, "value": [-direction, 0, 0]},
                                                     {"frame": 23, "value": [direction, 0, 0]}]}}
        rig = solver(members)
        world = {name: np.eye(4) for name in members}
        samples = [rig.apply(f / 8, world, dict.fromkeys(members, True)) for f in range(23 * 8 + 1)]
        for sample in samples:
            self.assertGreaterEqual(np.linalg.norm(sample["a"][:3, 3]-sample["b"][:3, 3]), .9-1e-7)
        for name in members:
            self.assertLess(np.max(np.linalg.norm(np.diff([s[name][:3, 3] for s in samples], axis=0), axis=1)), .04)

    def test_terminal_fractional_frames_hold_the_same_avoidance_side(self):
        members = {name: {"position": {"keys": [{"frame": 0, "value": [-direction, 0, 0]},
                                                   {"frame": 23, "value": [.1 * direction, 0, 0]}]}}
                   for name, direction in (("a", 1), ("b", -1))}
        rig = solver(members)
        world = {name: np.eye(4) for name in members}
        before = rig.apply(23, world, dict.fromkeys(members, True))
        after = rig.apply(23.875, world, dict.fromkeys(members, True))
        for name in members:
            np.testing.assert_array_equal(before[name], after[name])

    def test_nested_members_are_rejected(self):
        with self.assertRaisesRegex(SceneError, "親子"):
            solver({"a": {}, "b": {}}, nodes={"a": {}, "b": {"parent": "a"}})

    def test_gaze_follows_another_actor_and_cached_frames_match(self):
        from expression_fixture import build, scene

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            front = build(root / "face.vrm", "1.0", "bone")
            doc = scene("face.vrm", front, 12)
            doc["nodes"]["partner"] = copy.deepcopy(doc["nodes"]["face"])
            doc["formation"] = {"members": {
                "face": {"position": [-.7, 0, 0], "lookAt": {"node": "partner", "bone": "head"}},
                "partner": {"position": {"keys": [{"frame": 0, "value": [.7, 0, 0]},
                                                                   {"frame": 11, "value": [1, .2, -.2]}]},
                            "lookAt": {"node": "face", "bone": "head"}}}}
            path = root / "scene.json"
            path.write_text(json.dumps(doc))
            s = Scene(path)
            for frame in [11, 0, 4.5, 6]:
                camera = s.frame_inputs(frame)[2]
                expr = s.expression_inputs("face", frame, camera)
                np.testing.assert_array_equal(expr["lookAt"], s.anchor_at("partner", "head", frame))
                self.assertEqual(expr["weights"], {})
            before = [s.frame(i) for i in range(s.frames)]
            s.prepare_parallel()
            with ThreadPoolExecutor(max_workers=2) as pool:
                after = list(pool.map(s.frame, reversed(range(s.frames))))
            for a, b in zip(before, reversed(after)):
                np.testing.assert_array_equal(a, b)
            with FrameCache(root / "cache.sqlite", s) as cache:
                np.testing.assert_array_equal(cache.fetch(3), before[3])
            d = copy.deepcopy(doc)
            d["formation"]["members"]["face"]["position"][0] -= .2
            path.write_text(json.dumps(d))
            other = Scene(path)
            self.assertNotEqual(FrameKeys(s, "test").key(0), FrameKeys(other, "test").key(0))
            self.assertNotEqual(s.spring_motion("face"), other.spring_motion("face"))
            d = copy.deepcopy(doc)
            d["nodes"]["partner"]["visible"] = [2, 12]
            d["nodes"]["partner"]["translation"] = [1, 0, 0]
            path.write_text(json.dumps(d))
            self.assertNotEqual(s.spring_motion("face"), Scene(path).spring_motion("face"))

    def test_invalid_references_and_schema_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scene.json"
            for spec in ({"members": {"unknown": {}}}, {"members": {}},
                         {"members": {"red": {"radius": 0}}},
                         {"members": {"red": {}}, "typo": 1}):
                path.write_text(json.dumps(fixture() | {"formation": spec}))
                with self.subTest(spec=spec), self.assertRaises(SceneError):
                    Scene(path)

    def test_solver_source_changes_only_invalidate_affected_physics_bakes(self):
        import formation
        from unittest.mock import patch
        from expression_fixture import build, scene
        from spring_bone import bake_key, options

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            front = build(root / "face.vrm", "1.0", "bone")
            doc = scene("face.vrm", front, 2)
            path = root / "scene.json"
            path.write_text(json.dumps(doc))
            legacy = Scene(path)
            doc["formation"] = {"members": {"face": {"position": [1, 0, 0]}}}
            path.write_text(json.dumps(doc))
            member = Scene(path)
            current = Path(formation.__file__).read_bytes()
            revisions = [root / "original.py", root / "updated.py"]
            revisions[0].write_bytes(current)
            revisions[1].write_bytes(current.replace(b"+= corrections[owner]", b"+= corrections[owner] * 1.1"))
            self.assertNotEqual(revisions[0].read_bytes(), revisions[1].read_bytes())

            def key(project):
                return bake_key(project.hashes["face.vrm"], options(True, project.fps),
                                project.fps, project.frames, project.spring_motion("face"))

            with patch("formation.__file__", str(revisions[0])):
                before = key(member), key(legacy)
            with patch("formation.__file__", str(revisions[1])):
                after = key(member), key(legacy)
            self.assertNotEqual(before[0], after[0])
            self.assertEqual(before[1], after[1])

    def test_identical_models_with_opposite_paths_have_distinct_physics_bakes(self):
        from bake import run
        from test_spring_bone import ribbon_document, scene_document, write_glb

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_glb(root / "ribbon.glb", ribbon_document())
            doc = scene_document()
            node = doc["nodes"].pop("doll")
            doc["nodes"] = {name: copy.deepcopy(node) for name in ("a", "b")}
            doc["formation"] = {
                "members": {
                    name: {"position": {"keys": [
                        {"frame": 0, "value": [direction, 0, 0]},
                        {"frame": 23, "value": [-direction, 0, 0]},
                    ]}} for name, direction in (("a", -1), ("b", 1))
                },
                "avoidance": False,
            }
            path, store = root / "stage.json", root / "bakes"
            path.write_text(json.dumps(doc))
            scene = Scene(path, bakes=store)
            self.assertNotEqual(scene.springs["a"].key, scene.springs["b"].key)
            report = run(SimpleNamespace(input=path, bakes=store, checkpoint_frames=1000, max_frames=None))
            self.assertEqual(len(report["bakes"]), 2)
            self.assertTrue(report["complete"])
            a, b = (scene.springs[name].rotations() for name in ("a", "b"))
            self.assertGreater(float(np.max(np.abs(a - b))), 0.1)


class AudienceTests(unittest.TestCase):
    def scene(self, root, audience):
        d = fixture() | {"audience": audience}
        path = root / "scene.json"
        path.write_text(json.dumps(d))
        return Scene(path)

    def test_cpu_instances_share_topology_and_are_beat_synchronous(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            s = self.scene(root, {"rows": 4, "columns": 8, "seed": 42})
            mvp = s.frame_geometry(0)[5]
            a, b = [s.audience.batches(i, mvp) for i in (0, 6)]
            self.assertEqual(len(a), 3)
            self.assertIs(a[0].ids, b[0].ids)
            self.assertIs(a[2].mat, b[2].mat)
            self.assertEqual(len(a[0].pos), 32 * len(s.audience.body))
            self.assertFalse(np.array_equal(a[2].pos, b[2].pos))
            self.assertFalse(np.array_equal(a[2].color, b[2].color))
            again = s.audience.batches(0, mvp)
            for x, y in zip(a, again):
                np.testing.assert_array_equal(x.pos, y.pos)
                np.testing.assert_array_equal(x.color, y.color)

    def test_actual_pixels_are_parallel_independent_and_disabled_is_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            d = fixture()
            d["audience"] = {"rows": 3, "columns": 5, "origin": [0, -.5, 0], "height": .35, "spacing": [.2, .15]}
            path = root / "scene.json"
            path.write_text(json.dumps(d))
            s = Scene(path)
            before = {i: s.frame(i) for i in range(s.frames)}
            s.prepare_parallel()
            with ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(s.frame, [3, 0, 2, 1]))
            for i, rgb in zip([3, 0, 2, 1], results):
                np.testing.assert_array_equal(before[i], rgb)
            d["audience"] = False
            path.write_text(json.dumps(d))
            off = Scene(path).frame(0)
            del d["audience"]
            path.write_text(json.dumps(d))
            np.testing.assert_array_equal(off, Scene(path).frame(0))
            self.assertGreater(np.count_nonzero(off != before[0]), 100)

    def test_invalid_instance_budgets_and_parameters_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            for spec in ({"rows": 1, "columns": 2, "count": 3}, {"rows": 128, "columns": 256},
                         {"count": 0}, {"strength": -1}, {"unknown": 1},
                         {"color": {"keys": [{"frame": 0, "value": [1, 0, 0]}]}},
                         {"palette": [{"keys": [{"frame": 0, "value": [1, 0, 0]}]}]}):
                with self.subTest(spec=spec), self.assertRaises(SceneError):
                    self.scene(Path(folder), spec)
            d = fixture() | {"audience": {}}
            d["nodes"]["audience-body"] = {"shape": "sphere"}
            path = Path(folder) / "collision.json"
            path.write_text(json.dumps(d))
            with self.assertRaisesRegex(SceneError, "所有者名"):
                Scene(path)
