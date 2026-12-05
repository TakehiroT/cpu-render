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
            "/nodes/a/translation/0",
            "/frames",
            "/cameras/a",
            "/cameras/a/near",
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                history.candidate(
                    [{"op": "replace", "path": path, "value": 1}], BeatGrid({}, 24)
                )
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


if __name__ == "__main__":
    unittest.main()
