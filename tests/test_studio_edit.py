"""撮影限定パッチと、元JSONの値・書式を保持する保存の回帰検査。"""

import json
import unittest

from studio_edit import History, patch_text
from timeline import BeatGrid


class StudioEditTests(unittest.TestCase):
    def test_preserves_unicode_escape_numeric_spelling_bom_and_crlf(self):
        source = b'\xef\xbb\xbf{\r\n  "cameras" : {"a/~": { "eye" : [0.0,1e0,3], "fov": 45 }},\r\n  "untouched": "\\u65e5\\n\\"quoted\\""\r\n}\r\n'
        history = History(source)
        candidate = history.candidate(
            [{"op": "replace", "path": "/cameras/a~1~0/fov", "value": 46}],
            BeatGrid({}, 24),
        )
        history.accept(candidate)
        self.assertEqual(history.bytes(), source.replace(b'"fov": 45', b'"fov": 46'))
        self.assertEqual(
            history.state()["patch"],
            [{"op": "replace", "path": "/cameras/a~1~0/fov", "value": 46}],
        )
        self.assertEqual(patch_text(source, history.base, history.base), source)

    def test_structural_changes_rewrite_smallest_parent_only(self):
        source = b'{ "cameras": {"a": {"eye":[0,0,3]}}, "other" : [ 1.0, 2e1 ] }\n'
        history = History(source)
        doc = history.candidate(
            [{"op": "add", "path": "/cameras/a/fov", "value": 40}], BeatGrid({}, 24)
        )
        result = history.bytes(doc)
        self.assertTrue(result.endswith(b', "other" : [ 1.0, 2e1 ] }\n'))
        self.assertEqual(json.loads(result)["cameras"]["a"]["fov"], 40)
        history.accept(doc)
        doc = history.candidate(
            [{"op": "remove", "path": "/cameras/a/fov"}], BeatGrid({}, 24)
        )
        self.assertEqual(history.bytes(doc), source)

    def test_blocks_assets_transforms_bones_and_unknown_operations(self):
        source = b'{"nodes":{"a":{"model":"x.glb","translation":[0,0,0]}},"cameras":{"a":{"eye":[0,0,3]}}}'
        history = History(source)
        for path in [
            "/nodes/a/model",
            "/nodes/missing/translation",
            "/frames",
            "/cameras/a",
            "/cameras/a/near",
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                history.candidate(
                    [{"op": "replace", "path": path, "value": 1}], BeatGrid({}, 24)
                )
        # Layout Mode: existing node translation/rotation/scale edits are allowed
        moved = history.candidate(
            [{"op": "replace", "path": "/nodes/a/translation", "value": [1, 0, -2]}],
            BeatGrid({}, 24),
        )
        self.assertEqual(moved["nodes"]["a"]["translation"], [1, 0, -2])
        for op in [
            {"op": "move", "path": "/cameras/a/eye"},
            {"op": "replace", "path": "/cameras/a/eye/~2", "value": 1},
        ]:
            with self.assertRaises(ValueError):
                history.candidate([op], BeatGrid({}, 24))

    def test_event_beats_and_existing_non_camera_track_timing(self):
        history = History(
            json.dumps(
                {
                    "shots": [{"start": 0}, {"start": 2}],
                    "timeline": {
                        "tracks": [
                            {"target": "/post/0/strength", "keys": [{"t": 0, "v": 1}]}
                        ]
                    },
                }
            ).encode()
        )
        result = history.candidate(
            [
                {"op": "replace", "path": "/shots/1/start", "value": "1:1+1/4"},
                {
                    "op": "replace",
                    "path": "/timeline/tracks/0/keys/0/t",
                    "value": "1:2",
                },
            ],
            BeatGrid({}, 24),
        )
        self.assertEqual(result["shots"][1]["start"], 3)
        self.assertEqual(result["timeline"]["tracks"][0]["keys"][0]["t"], "1:2")
        with self.assertRaises(ValueError):
            history.candidate(
                [{"op": "replace", "path": "/timeline/tracks/0/keys/0/v", "value": 2}],
                BeatGrid({}, 24),
            )

    def test_default_directional_light_can_be_added_without_extending_scope(self):
        history = History(b'{"cameras":{"a":{"eye":[0,0,3]}}}')
        result = history.candidate(
            [{"op": "add", "path": "/light", "value": {"ambient": 0.5}}],
            BeatGrid({}, 24),
        )
        self.assertEqual(result["light"], {"ambient": 0.5})
        with self.assertRaises(ValueError):
            history.candidate(
                [{"op": "add", "path": "/light", "value": {"shadowMap": 2048}}],
                BeatGrid({}, 24),
            )

    def test_look_autorim_post_allowlist_and_affected_range(self):
        from studio_edit import affected_range

        doc = {
            "frames": 100,
            "shots": [
                {"start": 0, "camera": "cam_a"},
                {"start": 40, "camera": "cam_b"},
            ],
            "cameras": {
                "cam_a": {"eye": [0, 1, 3], "target": [0, 1, 0], "fov": 45},
                "cam_b": {"eye": [1, 1, 3], "target": [0, 1, 0], "fov": 40},
            },
        }
        history = History(json.dumps(doc).encode())
        cand = history.candidate(
            [
                {"op": "add", "path": "/look", "value": "cyber_neon"},
                {"op": "add", "path": "/autoRim", "value": {"enabled": True, "intensity": 1.5}},
                {"op": "add", "path": "/post", "value": [{"op": "bloom", "strength": 0.2}]},
            ],
            BeatGrid({}, 30),
        )
        self.assertEqual(cand["look"], "cyber_neon")
        self.assertEqual(cand["autoRim"]["intensity"], 1.5)
        self.assertEqual(cand["post"][0]["op"], "bloom")

        # Unsafe paths must be rejected (external look path, LUT file, autoRim targetNode)
        for bad_op in [
            {"op": "add", "path": "/look", "value": "../secret.json"},
            {"op": "add", "path": "/autoRim", "value": {"targetNode": "other"}},
            {"op": "add", "path": "/post", "value": [{"op": "lut", "file": "x.cube"}]},
            {"op": "add", "path": "/post", "value": [{"op": "dof", "focusNode": "n"}]},
        ]:
            with self.subTest(bad_op=bad_op), self.assertRaises(ValueError):
                history.candidate([bad_op], BeatGrid({}, 30))

        self.assertEqual(
            affected_range([{"op": "replace", "path": "/cameras/cam_b/fov", "value": 42}], doc),
            [40, 99],
        )
        # Mixed local + global change must report global (None)
        self.assertIsNone(
            affected_range(
                [
                    {"op": "replace", "path": "/cameras/cam_b/fov", "value": 42},
                    {"op": "add", "path": "/light", "value": {"ambient": 0.6}},
                ],
                doc,
            )
        )
        # Clip start move unions before_doc and after_doc spans
        before_clip = {
            "frames": 100,
            "nodes": {"hero": {"clips": [{"start": 10, "end": 50}]}},
        }
        after_clip = {
            "frames": 100,
            "nodes": {"hero": {"clips": [{"start": 30, "end": 50}]}},
        }
        self.assertEqual(
            affected_range(
                [{"op": "replace", "path": "/nodes/hero/clips/0/start", "value": 30}],
                after_clip,
                before_doc=before_clip,
            ),
            [10, 49],
        )
        self.assertIsNone(
            affected_range([{"op": "add", "path": "/post", "value": [{"op": "bloom", "strength": 0.2}]}], doc)
        )

    def test_clip_speed_loop_mirror_allowed_but_asset_paths_blocked(self):
        doc = {
            "frames": 100,
            "nodes": {
                "hero": {
                    "model": "hero.vrm",
                    "clips": [{"start": 0, "end": 60, "bvh": "dance.bvh", "speed": 1.0}],
                }
            },
        }
        history = History(json.dumps(doc).encode())
        cand = history.candidate(
            [
                {"op": "replace", "path": "/nodes/hero/clips/0/speed", "value": 0.5},
                {"op": "add", "path": "/nodes/hero/clips/0/loop", "value": True},
                {"op": "add", "path": "/nodes/hero/clips/0/mirror", "value": True},
            ],
            BeatGrid({}, 30),
        )
        clip0 = cand["nodes"]["hero"]["clips"][0]
        self.assertEqual(clip0["speed"], 0.5)
        self.assertTrue(clip0["loop"])
        self.assertTrue(clip0["mirror"])
        with self.assertRaises(ValueError):
            history.candidate(
                [{"op": "replace", "path": "/nodes/hero/clips/0/bvh", "value": "other.bvh"}],
                BeatGrid({}, 30),
            )


if __name__ == "__main__":
    unittest.main()
