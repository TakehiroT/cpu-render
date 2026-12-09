"""PBR 金箔多重散乱・ネイティブ AgX/AgX-Punchy・二重トーンマップ防止・Tripo meshopt GLB・CLI --blender 補完のテスト。"""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import blender_migrate
import gltf
import post
import render
import scene


def _make_identity_cube(size=2, title="Test"):
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {size}"]
    vals = np.linspace(0.0, 1.0, size)
    for b in vals:
        for g in vals:
            for r in vals:
                lines.append(f"{r:.6f} {g:.6f} {b:.6f}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _encode_meshopt_v0_vertices(raw_bytes: bytes, vertex_count: int, vertex_size: int) -> bytes:
    """最小の EXT_meshopt_compression v0 ATTRIBUTES ブロック (bitslog2=3 全リテラル) を生成する。"""
    assert len(raw_bytes) == vertex_count * vertex_size
    out = bytearray([0xA0])  # header: vertex v0
    last = bytearray(raw_bytes[:vertex_size])  # initial seed stored at tail
    prev = bytearray(last)
    block_size = min(256, (8192 // vertex_size) & ~15)
    off = 0
    while off < vertex_count:
        n = min(block_size, vertex_count - off)
        aligned = (n + 15) & ~15
        n_groups = aligned // 16
        hdr_len = (n_groups + 3) // 4
        for k in range(vertex_size):
            # all groups bitslog2 = 3 (0b11 per 2-bit slot)
            hdr = bytearray(hdr_len)
            for gi in range(n_groups):
                hdr[gi // 4] |= 3 << ((gi % 4) * 2)
            out.extend(hdr)
            buf = bytearray(aligned)
            v = prev[k]
            for i in range(n):
                cur = raw_bytes[(off + i) * vertex_size + k]
                d = (cur - v) & 0xFF
                s = d - 256 if d >= 128 else d
                zz = ((s << 1) ^ (s >> 7)) & 0xFF
                buf[i] = zz
                v = cur
            prev[k] = v
            out.extend(buf)
        off += n
    tail_size = max(32, vertex_size)
    tail = bytearray(tail_size)
    tail[-vertex_size:] = last
    out.extend(tail)
    return bytes(out)


def _encode_meshopt_index_seq(indices: list[int]) -> bytes:
    """EXT_meshopt_compression INDICES (0xd0) ストリームを生成する。"""
    out = bytearray([0xD0])
    last = [0, 0]
    for idx in indices:
        d = idx - last[0]
        zz = (d << 1) ^ (d >> 31)
        v = (zz << 1) | 0  # slot 0
        while True:
            b = v & 0x7F
            v >>= 7
            if v:
                out.append(b | 0x80)
            else:
                out.append(b)
                break
        last[0] = idx
    out.extend(struct.pack("<I", 0))
    return bytes(out)


class TestPbrTripoCliPolish(unittest.TestCase):
    def test_native_agx_and_agx_punchy_tonemap(self):
        lib = render.get_lib()
        # dark, mid-gray, gold specular, bright highlight
        src = np.array(
            [[[0.0, 0.0, 0.0], [0.02, 0.02, 0.02], [0.18, 0.18, 0.18], [4.0, 3.0, 0.8]]],
            dtype=np.float32,
        )
        agx_base = src.copy()
        agx_punchy = src.copy()
        lib.post_tone(agx_base.ctypes.data, 4, 1, 1.0, 2)
        lib.post_tone(agx_punchy.ctypes.data, 4, 1, 1.0, 3)

        self.assertTrue(np.isfinite(agx_base).all())
        self.assertTrue(np.isfinite(agx_punchy).all())
        # Pure black stays near 0, highlights compressed <= 1.0
        self.assertLess(float(agx_base[0, 0].max()), 1e-4)
        self.assertLess(float(agx_punchy[0, 0].max()), 1e-4)
        self.assertLessEqual(float(agx_base.max()), 1.0)
        self.assertLessEqual(float(agx_punchy.max()), 1.0)
        # Punchy tightens dark shadows relative to base AgX
        self.assertLess(float(agx_punchy[0, 1, 0]), float(agx_base[0, 1, 0]))
        # Warm gold hue ordering R > G > B preserved
        self.assertGreater(float(agx_punchy[0, 3, 0]), float(agx_punchy[0, 3, 1]))
        self.assertGreater(float(agx_punchy[0, 3, 1]), float(agx_punchy[0, 3, 2]))

    def test_double_tonemap_guard_in_post_stack(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / "agx_base.cube").write_bytes(_make_identity_cube(2, "AgX Base"))
            (td / "warm_grade.cube").write_bytes(_make_identity_cube(2, "Warm Grade"))

            base_doc = {
                "version": 1,
                "resolution": [32, 32],
                "frames": 1,
                "fps": 30,
                "nodes": {"b": {"shape": "box"}},
                "cameras": {"c": {"eye": [0, 0, 3], "target": [0, 0, 0], "fov": 45}},
                "shots": [{"start": 0, "camera": "c"}],
            }

            # 1. tone + agx_base.cube -> rejected
            bad = dict(
                base_doc,
                post=[
                    {"op": "tone", "curve": "neutral", "ev": 0.0},
                    {"op": "lut", "file": "agx_base.cube"},
                ],
            )
            p_bad = td / "bad.json"
            p_bad.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                scene.Scene(p_bad)

            # 2. tone + warm_grade.cube -> allowed
            ok_grade = dict(
                base_doc,
                post=[
                    {"op": "tone", "curve": "agx_punchy", "ev": 0.0},
                    {"op": "lut", "file": "warm_grade.cube"},
                ],
            )
            p_ok = td / "ok_grade.json"
            p_ok.write_text(json.dumps(ok_grade), encoding="utf-8")
            sc = scene.Scene(p_ok)
            img = sc.frame(0)
            self.assertEqual(img.shape, (32, 32, 3))

            # 3. tone + agx_base.cube with allowWithTone: True -> allowed
            ok_override = dict(
                base_doc,
                post=[
                    {"op": "tone", "curve": "neutral", "ev": 0.0},
                    {"op": "lut", "file": "agx_base.cube", "allowWithTone": True},
                ],
            )
            p_ov = td / "ok_ov.json"
            p_ov.write_text(json.dumps(ok_override), encoding="utf-8")
            sc2 = scene.Scene(p_ov)
            self.assertEqual(sc2.frame(0).shape, (32, 32, 3))

    def test_migrate_cli_none_blender_fallback(self):
        resolved = blender_migrate.resolve_blender_bin(None)
        self.assertIsInstance(resolved, str)
        self.assertTrue(len(resolved) > 0)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            res1 = blender_migrate.migrate_sophia_master(
                td / "dummy.blend", td / "out1", blender_bin=None, dry_run=True
            )
            self.assertTrue(res1["dry_run"])
            res2 = blender_migrate.migrate_motion_bank(
                td / "moves.blend", td / "out2", blender_bin=None, dry_run=True
            )
            self.assertTrue(res2["dry_run"])

    def test_meshopt_compressed_glb_roundtrip(self):
        # Build a valid synthetic GLB using EXT_meshopt_compression + KHR_mesh_quantization
        verts = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
        )
        nrms = np.array([[0, 0, 127, 0], [0, 0, 127, 0], [0, 0, 127, 0]], dtype=np.int8)
        indices = [0, 1, 2]

        enc_pos = _encode_meshopt_v0_vertices(verts.tobytes(), 3, 12)
        enc_nrm = _encode_meshopt_v0_vertices(nrms.tobytes(), 3, 4)
        enc_idx = _encode_meshopt_index_seq(indices)

        bin_buf = bytearray()
        off_pos = len(bin_buf)
        bin_buf.extend(enc_pos)
        off_nrm = len(bin_buf)
        bin_buf.extend(enc_nrm)
        off_idx = len(bin_buf)
        bin_buf.extend(enc_idx)
        while len(bin_buf) % 4:
            bin_buf.append(0)

        doc = {
            "asset": {"version": "2.0"},
            "extensionsUsed": ["EXT_meshopt_compression", "KHR_mesh_quantization"],
            "extensionsRequired": ["EXT_meshopt_compression", "KHR_mesh_quantization"],
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "buffers": [
                {"byteLength": len(bin_buf)},
                {
                    "byteLength": 3 * 12 + 3 * 4 + 3 * 4,
                    "extensions": {"EXT_meshopt_compression": {"fallback": True}},
                },
            ],
            "bufferViews": [
                {
                    "buffer": 1,
                    "byteOffset": 0,
                    "byteLength": 3 * 12,
                    "byteStride": 12,
                    "extensions": {
                        "EXT_meshopt_compression": {
                            "buffer": 0,
                            "byteOffset": off_pos,
                            "byteLength": len(enc_pos),
                            "byteStride": 12,
                            "count": 3,
                            "mode": "ATTRIBUTES",
                            "filter": "NONE",
                        }
                    },
                },
                {
                    "buffer": 1,
                    "byteOffset": 36,
                    "byteLength": 3 * 4,
                    "byteStride": 4,
                    "extensions": {
                        "EXT_meshopt_compression": {
                            "buffer": 0,
                            "byteOffset": off_nrm,
                            "byteLength": len(enc_nrm),
                            "byteStride": 4,
                            "count": 3,
                            "mode": "ATTRIBUTES",
                            "filter": "NONE",
                        }
                    },
                },
                {
                    "buffer": 1,
                    "byteOffset": 48,
                    "byteLength": 3 * 4,
                    "extensions": {
                        "EXT_meshopt_compression": {
                            "buffer": 0,
                            "byteOffset": off_idx,
                            "byteLength": len(enc_idx),
                            "byteStride": 4,
                            "count": 3,
                            "mode": "INDICES",
                            "filter": "NONE",
                        }
                    },
                },
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {
                    "bufferView": 1,
                    "componentType": 5120,
                    "count": 3,
                    "type": "VEC3",
                    "normalized": True,
                },
                {"bufferView": 2, "componentType": 5125, "count": 3, "type": "SCALAR"},
            ],
            "meshes": [
                {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}]}
            ],
        }
        jbytes = json.dumps(doc).encode("utf-8")
        while len(jbytes) % 4:
            jbytes += b" "
        total = 12 + 8 + len(jbytes) + 8 + len(bin_buf)
        glb = (
            struct.pack("<4sIII4s", b"glTF", 2, total, len(jbytes), b"JSON")
            + jbytes
            + struct.pack("<I4s", len(bin_buf), b"BIN\0")
            + bytes(bin_buf)
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tripo_meshopt.glb"
            p.write_bytes(glb)
            m = gltf.Model(p)
            np.testing.assert_allclose(m.accessor(0), verts, atol=1e-6)
            np.testing.assert_allclose(m.accessor(1), np.array([[0, 0, 1]] * 3), atol=1e-2)
            np.testing.assert_array_equal(m.accessor(2)[:, 0], np.array([0, 1, 2]))

    def test_pr106_review_regressions(self):
        # 1. faces_warm.cube (substring 'aces' inside 'faces') must NOT be rejected
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / "faces_warm.cube").write_bytes(_make_identity_cube(2, "Faces"))
            doc = {
                "version": 1,
                "resolution": [16, 16],
                "frames": 1,
                "fps": 30,
                "nodes": {"b": {"shape": "box"}},
                "cameras": {"c": {"eye": [0, 0, 3], "target": [0, 0, 0], "fov": 45}},
                "shots": [{"start": 0, "camera": "c"}],
                "post": [
                    {"op": "tone", "curve": "agx_punchy", "ev": 0.0},
                    {"op": "lut", "file": "faces_warm.cube"},
                ],
            }
            p = td / "faces.json"
            p.write_text(json.dumps(doc), encoding="utf-8")
            self.assertEqual(scene.Scene(p).frame(0).shape, (16, 16, 3))

        # 2. meshopt TRIANGLES reset (0xE1 0xFE 0x00 + 16 zeros) outputs [0, 1, 2]
        src = np.frombuffer(bytes([0xE1, 0xFE, 0x00]) + bytes(16), dtype=np.uint8)
        dst = np.full(3, 999, dtype=np.uint32)
        rc = render.get_lib().meshopt_decode_buffer_view(
            dst.ctypes.data, 3, 4, src.ctypes.data, len(src), 1, 0
        )
        self.assertEqual(rc, 0)
        np.testing.assert_array_equal(dst, np.array([0, 1, 2], dtype=np.uint32))

        # 3. composite_behind_subject_callout hdr_mode=False on uint8 does NOT double-sRGB
        import text_overlay

        col_srgb = np.array([0.25, 0.65, 0.90], dtype=np.float32)
        lin = text_overlay.linear(col_srgb)
        tile = text_overlay.Tile(
            rgb=np.broadcast_to(lin[None, None, :], (4, 4, 3)).copy(),
            alpha=np.ones((4, 4, 1), dtype=np.float32),
            mask=np.ones((4, 4, 1), dtype=np.float32),
        )
        out_u8 = np.zeros((4, 4, 3), dtype=np.uint8)
        text_overlay.composite_behind_subject_callout(
            out_u8, None, np.zeros((4, 4), dtype=np.float32), tile, 0, 0, chroma_px=0.0, hdr_mode=False
        )
        np.testing.assert_allclose(out_u8[2, 2], np.array([64, 166, 230]), atol=1)


if __name__ == "__main__":
    unittest.main()
