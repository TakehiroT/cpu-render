import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from test_scene import fixture

from frame_cache import FrameCache
from scene import open_project


class FrameCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.db = self.root / "cache.db"
        self.doc = fixture()

    def scene(self, doc):
        path = self.root / "scene.json"
        path.write_text(json.dumps(doc))
        return open_project(path)

    def test_keyframe_dependencies_camera_and_required_visibility(self):
        scene = self.scene(self.doc)
        with FrameCache(self.db, scene) as cache:
            for i in range(4):
                np.testing.assert_array_equal(cache.fetch(i), scene.frame(i))
        doc = copy.deepcopy(self.doc)
        doc["cameras"]["back"]["fov"] = 35
        changed = self.scene(doc)
        with FrameCache(self.db, changed) as cache:
            for i in range(4):
                np.testing.assert_array_equal(cache.fetch(i), changed.frame(i))
            self.assertEqual(cache.stats()["render_ranges"], [[2, 4]])
        doc["light"] = {
            "ambient": {
                "keys": [
                    {"frame": 0, "value": 1},
                    {"frame": 1, "value": 0.2},
                    {"frame": 2, "value": 1},
                ],
                "interpolation": "STEP",
            },
            "diffuse": 0,
        }
        with FrameCache(self.db, self.scene(doc), readonly=True) as cache:
            for i in range(4):
                cache.fetch(i)
            self.assertEqual(cache.stats()["render_ranges"], [[1, 2]])
        doc["shots"][0]["subjects"] = ["root"]
        with FrameCache(self.db, self.scene(doc), readonly=True) as cache:
            self.assertIsNone(cache.fetch(0))

    def test_uncached_frame_repeats_rasterization(self):
        from unittest.mock import patch
        from scene import draw_scene

        scene = self.scene(self.doc)
        with patch("scene.draw_scene", wraps=draw_scene) as raster:
            first = scene.frame(0)
            second = scene.frame(0)
        self.assertEqual(raster.call_count, 2)
        np.testing.assert_array_equal(first, second)

    def test_artifact_and_renderer_invalidation(self):
        from unittest.mock import patch

        scene = self.scene(self.doc)
        artifacts = {}
        with patch.object(scene, "frame_dependencies", lambda f: artifacts.get(f, {})):
            with patch("frame_cache.renderer_version", return_value="v1"):
                with FrameCache(self.db, scene) as cache:
                    for i in range(4):
                        cache.fetch(i)
                artifacts[2] = {"spring": ["take-a", 2]}
                with FrameCache(self.db, scene) as cache:
                    for i in range(4):
                        cache.fetch(i)
                    self.assertEqual(cache.misses, [2])
                with FrameCache(self.db, scene) as cache:
                    for i in range(4):
                        cache.fetch(i)
                    self.assertEqual(cache.hits, list(range(4)))
            with patch("frame_cache.renderer_version", return_value="v2"):
                with FrameCache(self.db, scene, readonly=True) as cache:
                    for i in range(4):
                        cache.fetch(i)
                    self.assertEqual(cache.misses, list(range(4)))

    def test_corrupt_entry_and_reordered_sequence(self):
        s = self.scene(self.doc)
        with FrameCache(self.db, s) as cache:
            for i in range(4):
                cache.fetch(i)
            key = cache.key(0)
            with cache.db:
                cache.db.execute("update frames set rgb=? where key=?", (b"bad", key))
            np.testing.assert_array_equal(cache.fetch(0), s.frame(0))
            self.assertEqual(cache.misses[-1], 0)
        seq = self.root / "cut.json"
        seq.write_text(
            json.dumps(
                {
                    "version": 1,
                    "sequence": [
                        {"scene": "scene.json", "in": 2, "out": 4},
                        {"scene": "scene.json", "out": 2},
                    ],
                }
            )
        )
        project = open_project(seq)
        with FrameCache(self.db, project) as cache:
            for i in range(4):
                np.testing.assert_array_equal(cache.fetch(i), project.frame(i))
            self.assertEqual(cache.stats()["reusable"], 4)

    def test_same_name_embedded_texture_edit(self):
        import io
        import struct

        from PIL import Image

        def asset(rgb):
            pixels = io.BytesIO()
            Image.new("RGB", (1, 1), rgb).save(pixels, format="PNG")
            png = pixels.getvalue()
            verts = np.array(
                [[-0.8, -0.6, 0], [0.8, -0.6, 0], [0, 0.8, 0]], "<f4"
            ).tobytes()
            binary = verts + png
            document = {
                "asset": {"version": "2.0"},
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0}],
                "buffers": [{"byteLength": len(binary)}],
                "bufferViews": [
                    {"buffer": 0, "byteLength": len(verts)},
                    {"buffer": 0, "byteOffset": len(verts), "byteLength": len(png)},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "type": "VEC3", "count": 3}
                ],
                "meshes": [
                    {"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}
                ],
                "textures": [{"source": 0}],
                "images": [{"bufferView": 1, "mimeType": "image/png"}],
                "materials": [
                    {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}
                ],
            }
            data = json.dumps(document).encode()
            data += b" " * (-len(data) % 4)
            binary += bytes(-len(binary) % 4)
            (self.root / "prop.glb").write_bytes(
                struct.pack(
                    "<4sIII4s",
                    b"glTF",
                    2,
                    28 + len(data) + len(binary),
                    len(data),
                    b"JSON",
                )
                + data
                + struct.pack("<I4s", len(binary), b"BIN\0")
                + binary
            )

        self.doc["nodes"] = {"red": {"model": "prop.glb"}}
        asset((200, 10, 0))
        with FrameCache(self.db, self.scene(self.doc)) as cache:
            before = cache.fetch(0)
        asset((0, 10, 200))
        with FrameCache(self.db, self.scene(self.doc)) as cache:
            after = cache.fetch(0)
            self.assertEqual(cache.misses, [0])
            self.assertFalse(np.array_equal(before, after))

    def test_compress_zlib_fast_matches_rfc1950(self):
        import ctypes as ct
        import zlib
        from render import compress_zlib_fast, get_lib

        rng = np.random.default_rng(42)
        samples = [
            b"",
            b"hello world" * 100,
            bytes(1920 * 1080 * 3),
            rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8).tobytes(),
            np.tile(
                np.arange(256, dtype=np.uint8), (1920 * 1080 * 3 // 256)
            ).tobytes(),
        ]
        for raw in samples:
            blob = compress_zlib_fast(raw)
            self.assertEqual(zlib.decompress(blob), raw)

        # ネイティブ C 関数を直接呼び出し、131072 / 262144 バイト境界で rc==0 と完全復元を検証
        lib = get_lib()
        for size in (131072, 262144):
            src = np.ascontiguousarray(
                rng.integers(0, 256, size=size, dtype=np.uint8)
            )
            dst = np.empty(size + size // 5 + 4096, dtype=np.uint8)
            out_len = ct.c_size_t(0)
            rc = lib.zlib_compress_fast(
                src.ctypes.data, size, dst.ctypes.data, len(dst), ct.byref(out_len)
            )
            self.assertEqual(rc, 0)
            self.assertEqual(zlib.decompress(dst[: out_len.value].tobytes()), src.tobytes())
