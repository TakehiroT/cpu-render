"""区間・キャッシュの破損回復と、ネイティブの縮小フィルタの画素を検査する。"""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from test_scene import fixture

from frame_cache import BLOB_MARKER, FrameCache, collect
from mipmap import levels
from render import material
from scene_draw import Batch, camera_matrix, draw_scene

ROOT = Path(__file__).resolve().parents[1]


class LongExportTests(unittest.TestCase):
    def test_cache_mixed_storage_repair_and_gc(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.sqlite"
            scene = SimpleNamespace(
                w=8, h=8, frames=3, frame=lambda i: np.full((8, 8, 3), i, np.uint8)
            )
            opts = {"frame_key": str}
            with FrameCache(db, scene, **opts) as cache:
                cache.fetch(0)
            with FrameCache(db, scene, external=True, **opts) as cache:
                cache.fetch(1)
                cache.fetch(2)
                checksum, kind = cache.db.execute(
                    "select checksum,rgb from frames where key='1'"
                ).fetchone()
                self.assertEqual(kind, BLOB_MARKER)
                loose = cache.blobs / ("f" * 64)
                loose.write_text("orphan")
                (cache.blobs / checksum).write_text("bad")
                np.testing.assert_array_equal(cache.fetch(1), scene.frame(1))
                self.assertEqual(cache.misses, [1, 2, 1])
            self.assertEqual(collect(db)["removedBlobs"], 1)
            report = collect(db, ["0", "1"])
            self.assertEqual((report["removedRows"], report["removedBlobs"]), (1, 1))
            with FrameCache(db, scene, readonly=True, **opts) as cache:
                for i in (0, 1):
                    np.testing.assert_array_equal(cache.fetch(i), scene.frame(i))
                self.assertIsNone(cache.fetch(2))

    def test_chunk_repair_fractional_rate_and_failed_output_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = fixture() | {"fps": 23.976}
            (root / "scene.json").write_text(json.dumps(doc))
            movie = root / "movie.mp4"
            cmd = [
                sys.executable,
                str(ROOT / "cli.py"),
                "render",
                str(root / "scene.json"),
                "--out",
                str(movie),
                "--chunk-dir",
                str(root / "chunks"),
                "--workers",
                "2",
                "--chunk-frames",
                "2",
                "--progress",
            ]

            def run(*extra):
                return subprocess.run([*cmd, *extra], capture_output=True)

            first = run()
            self.assertEqual(first.returncode, 0, first.stderr)
            hash0 = json.loads(first.stdout)["frames_sha256"]
            files = sorted((root / "chunks").glob("*/*.mp4"))
            self.assertEqual(len(files), 2)
            files[0].write_bytes(b"broken")
            second = run()
            self.assertEqual(second.returncode, 0, second.stderr)
            report = json.loads(second.stdout)
            self.assertEqual(
                (report["frames_sha256"], report["reusedFrames"]), (hash0, 2)
            )
            times = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "frame=best_effort_timestamp_time",
                    "-select_streams",
                    "v",
                    "-of",
                    "json",
                    movie,
                ]
            )
            times = [
                float(f["best_effort_timestamp_time"])
                for f in json.loads(times)["frames"]
            ]
            np.testing.assert_allclose(times, np.arange(4) / 23.976, atol=1e-6)
            published = hashlib.sha256(movie.read_bytes()).digest()
            failed = run("--memory-mib", "1")
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("RSS", failed.stderr.decode())
            self.assertEqual(published, hashlib.sha256(movie.read_bytes()).digest())

    def test_native_trilinear_minification_reduces_shimmer(self):
        yy, xx = np.indices((128, 128))
        tiles = np.repeat(
            (((yy + xx) % 2) * 255).astype(np.uint8)[:, :, None], 4, axis=2
        )
        tiles[:, :, 3] = 255
        chain, _ = levels(tiles, True)
        self.assertEqual(chain[-1][0, 0].tolist(), [188, 188, 188, 255])
        model = SimpleNamespace(texture=lambda info: (tiles, 10497, 10497))
        source = {
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
            "extensions": {"KHR_materials_unlit": {}},
            "doubleSided": True,
        }
        coords = np.array([[-1.0, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
        uv = np.array([[0.0, 0], [4.2, 0], [4.2, 4.2], [0, 4.2]])
        mvp = camera_matrix(np.array([0.0, 0.0, 3.0]), np.zeros(3), 50, 1, 0.03, 10)
        light = {
            "direction": [0, 0, 1],
            "color": [1, 1, 1],
            "ambient": 1,
            "diffuse": 0,
            "shadowMap": 0,
        }

        def draw(mips, offset):
            mat = material(model, source, mipmapped=mips)
            quad = Batch(
                coords,
                np.tile([0.0, 0, 1], (4, 1)),
                uv + [offset, 0],
                np.ones((4, 4)),
                np.array([[0, 1, 2], [0, 2, 3]]),
                mat,
                False,
                "quad",
            )
            return draw_scene([quad], mvp, 64, 64, 1, [0, 0, 0], light)[0][
                16:48, 16:48, 0
            ].astype(float)

        base, filtered = draw(False, 0), draw(True, 0)
        self.assertGreater(abs(base - draw(False, 0.5 / 128)).mean(), 8)
        self.assertLess(abs(filtered - draw(True, 0.5 / 128)).mean(), 1)
        self.assertLess(abs(filtered - 188).max(), 2)
