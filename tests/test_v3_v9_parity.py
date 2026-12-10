"""cpu-render v3（v9 パリティ 4 大機能）の統合テスト。

1. デュアル／マルチ AOV マット同時出力 + colorIsolate + aovRim
2. 9体 V フォーメーション時差ラグクローン (cloneOf/frameOffset) + 6種 JCM + 15メッシュ同期リップシンク
3. ネイティブ C++ ムービングヘッド光円錐 & 多層 3D カールノイズ煙 (volumeV3)
4. パラメトリック・インスタンス群アニメ (grid_wave 217脚チェア / ring_collapse / radial_shatter / rail_gate / v_formation)
"""

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import blender_migrate
import gltf
import instanced_array
import scene
from scene_draw import draw_scene


def _make_minimal_glb(num_meshes=1, with_jcm=False):
    verts = np.array(
        [[-0.3, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.8, 0.0]], dtype=np.float32
    )
    nrms = np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float32)
    ids = np.array([0, 1, 2], dtype=np.uint32)
    delta = np.array([[0.0, 0.05, 0.0]] * 3, dtype=np.float32)

    buf = bytearray()
    off_v = len(buf); buf.extend(verts.tobytes())
    off_n = len(buf); buf.extend(nrms.tobytes())
    off_i = len(buf); buf.extend(ids.tobytes())
    off_d = len(buf); buf.extend(delta.tobytes())
    while len(buf) % 4:
        buf.append(0)

    target_names = ["EA_aa", "EA_ih", "EA_ou", "EA_ee", "EA_oh"]
    if with_jcm:
        target_names.append("Corr_Elbow_L")
    targets = [{"POSITION": 3} for _ in target_names]

    nodes = []
    meshes = []
    for mi in range(num_meshes):
        nodes.append({"name": f"Part_{mi}", "mesh": mi})
        meshes.append({
            "name": f"Mesh_{mi}",
            "extras": {"targetNames": target_names},
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1},
                "indices": 2,
                "targets": targets,
            }],
        })
    if with_jcm:
        # Parent upper_arm.L -> child lower_arm.L
        p_idx = len(nodes)
        c_idx = p_idx + 1
        nodes.append({"name": "upper_arm.L", "children": [c_idx]})
        nodes.append({"name": "lower_arm.L"})
        scene_nodes = list(range(num_meshes)) + [p_idx]
    else:
        scene_nodes = list(range(num_meshes))

    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": scene_nodes}],
        "nodes": nodes,
        "meshes": meshes,
        "buffers": [{"byteLength": len(buf)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": off_v, "byteLength": len(verts.tobytes())},
            {"buffer": 0, "byteOffset": off_n, "byteLength": len(nrms.tobytes())},
            {"buffer": 0, "byteOffset": off_i, "byteLength": len(ids.tobytes())},
            {"buffer": 0, "byteOffset": off_d, "byteLength": len(delta.tobytes())},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [-0.3, 0.0, 0.0], "max": [0.3, 0.8, 0.0]},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5125, "count": 3, "type": "SCALAR"},
            {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC3"},
        ],
    }
    jbytes = json.dumps(doc).encode("utf-8")
    while len(jbytes) % 4:
        jbytes += b" "
    total = 12 + 8 + len(jbytes) + 8 + len(buf)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, total, len(jbytes), b"JSON")
        + jbytes
        + struct.pack("<I4s", len(buf), b"BIN\0")
        + bytes(buf)
    )


class TestV3V9Parity(unittest.TestCase):
    def test_dual_aov_mattes_color_isolate_and_aov_rim(self):
        doc = {
            "version": 1,
            "resolution": [96, 64],
            "frames": 1,
            "fps": 30,
            "samples": 2,
            "background": [0.05, 0.05, 0.08],
            "aovMattes": {
                "HERO": {"nodes": ["hero"]},
                "BG_WALL": {"nodes": ["wall"]},
            },
            "nodes": {
                "wall": {
                    "shape": "box",
                    "translation": [0.0, 0.0, -2.0],
                    "scale": [6.0, 4.0, 0.2],
                    "color": [0.9, 0.2, 0.2],
                },
                "hero": {
                    "shape": "box",
                    "translation": [0.0, 0.0, 0.0],
                    "scale": [0.9, 1.2, 0.4],
                    "color": [0.2, 0.9, 0.3],
                },
            },
            "cameras": {
                "c": {"eye": [0.0, 0.0, 3.2], "target": [0.0, 0.0, 0.0], "fov": 45}
            },
            "shots": [{"start": 0, "camera": "c"}],
            "post": [
                {"op": "colorIsolate", "matte": "HERO", "desaturate": 1.0, "bgGain": 0.5, "keepGain": 1.0},
                {"op": "aovRim", "matte": "HERO", "color": [0.0, 0.8, 1.0], "strength": 1.5, "widthPx": 2.0, "mode": "outer"},
                {"op": "tone", "curve": "agx_punchy", "ev": 0.0},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "aov.json"
            p.write_text(json.dumps(doc), encoding="utf-8")
            sc = scene.Scene(p)
            _, _, light, bg, batches, mvp, subjects = sc.frame_geometry(0)
            mattes = {}
            rgb, _ = draw_scene(
                batches, mvp, sc.w, sc.h, sc.samples, bg, light, subjects,
                post=sc.post_at(0), frame=0, aov_mattes_spec=sc.aov_mattes_spec, out_mattes=mattes,
            )
            self.assertIn("HERO", mattes)
            self.assertIn("BG_WALL", mattes)
            self.assertGreater(float(mattes["HERO"].max()), 0.99)
            self.assertGreater(float(mattes["BG_WALL"].max()), 0.99)
            # Inside HERO center: vivid green (G > R)
            cy, cx = sc.h // 2, sc.w // 2
            self.assertGreater(int(rgb[cy, cx, 1]), int(rgb[cy, cx, 0]) + 30)
            # Outside HERO (top-left wall corner): desaturated by colorIsolate (R ~= G ~= B)
            wall_px = rgb[6, 6].astype(int)
            self.assertLessEqual(int(wall_px.max() - wall_px.min()), 4)

    def test_nine_clone_v_formation_jcm_and_15_mesh_lipsync(self):
        glb_bytes = _make_minimal_glb(num_meshes=15, with_jcm=True)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            glb_path = td / "actor15.glb"
            glb_path.write_bytes(glb_bytes)

            # 1. 15-mesh synced lip-sync binder
            m = gltf.Model(glb_path)
            counts = blender_migrate.bind_all_mesh_expressions(m.doc)
            self.assertEqual(counts["aa"], 15)
            self.assertEqual(counts["oh"], 15)

            # 2. 6-JCM bone angle driver evaluation
            worlds_bent = {k: v.copy() for k, v in m.world.items()}
            # Rotate lower_arm.L (last node) by 90 deg around X
            c_idx = len(m.doc["nodes"]) - 1
            rot90 = np.eye(4, dtype=np.float64)
            rot90[1, 1] = 0.0; rot90[1, 2] = -1.0
            rot90[2, 1] = 1.0; rot90[2, 2] = 0.0
            worlds_bent[c_idx] = rot90
            jcm_w = scene.evaluate_jcm_weights(m, worlds_bent, scene._HUMANOID6_JCM)
            self.assertGreater(len(jcm_w), 0)
            first_vec = next(iter(jcm_w.values()))
            self.assertGreater(float(first_vec[-1]), 0.5)

            # 3. 9-body V-formation staggered clones sharing 1 Model
            nodes = {
                "hero": {"model": "actor15.glb", "translation": [0.0, 0.0, 0.0], "jcmPreset": "humanoid6"}
            }
            for k in range(1, 9):
                wing = (k + 1) // 2
                side = -1.0 if (k % 2 == 1) else 1.0
                nodes[f"clone_{k}"] = {
                    "cloneOf": "hero",
                    "frameOffset": -wing * 3,
                    "translation": [side * wing * 0.9, 0.0, -wing * 0.8],
                }
            doc = {
                "version": 1,
                "resolution": [96, 64],
                "frames": 20,
                "fps": 30,
                "nodes": nodes,
                "cameras": {"c": {"eye": [0.0, 1.0, 6.5], "target": [0.0, 0.4, -1.5], "fov": 50}},
                "shots": [{"start": 0, "camera": "c"}],
            }
            p = td / "vform.json"
            p.write_text(json.dumps(doc), encoding="utf-8")
            sc = scene.Scene(p)
            self.assertEqual(len(sc.clones), 8)
            self.assertEqual(len(sc.models), 1)  # 9体でもモデル実体は 1 つ共有
            img = sc.frame(10)
            self.assertEqual(img.shape, (64, 96, 3))
            self.assertGreater(float(img.mean()), 0.5)

    def test_volume_v3_moving_head_cones_and_curl_smoke(self):
        doc = {
            "version": 1,
            "resolution": [96, 64],
            "frames": 15,
            "fps": 30,
            "background": [0.01, 0.01, 0.02],
            "nodes": {
                "floor": {"shape": "plane", "translation": [0.0, 0.0, 0.0], "scale": [8.0, 1.0, 8.0], "color": [0.05, 0.05, 0.06]}
            },
            "volumeV3": {
                "cones": [
                    {
                        "origin": [-2.0, 4.0, -1.0],
                        "target": [0.0, 0.0, -1.0],
                        "color": [0.3, 0.8, 1.0],
                        "length": 6.0,
                        "angleDeg": 20.0,
                        "intensity": 1.6,
                        "edgeSoftness": 1.8,
                    }
                ],
                "curlSmoke": [
                    {
                        "boxMin": [-3.0, 0.0, -3.0],
                        "boxMax": [3.0, 3.0, 1.0],
                        "color": [0.45, 0.55, 0.85],
                        "rimColor": [0.95, 0.85, 1.0],
                        "density": 0.35,
                        "scale": 0.8,
                        "speed": 0.5,
                        "layerWeight": 1.3,
                        "octaves": 2,
                        "steps": 12,
                        "seed": 42,
                    }
                ],
            },
            "cameras": {"c": {"eye": [0.0, 1.5, 4.5], "target": [0.0, 1.2, -1.0], "fov": 50}},
            "shots": [{"start": 0, "camera": "c"}],
            "post": [{"op": "tone", "curve": "agx_punchy", "ev": 0.0}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "vol3.json"
            p.write_text(json.dumps(doc), encoding="utf-8")
            sc = scene.Scene(p)
            f0_a = sc.frame(0)
            f0_b = sc.frame(0)
            f10 = sc.frame(10)
            np.testing.assert_array_equal(f0_a, f0_b)  # 100% 決定論
            self.assertGreater(float(f0_a.mean()), 5.0)  # 光円錐＋煙が明確に描画
            self.assertFalse(np.array_equal(f0_a, f10))  # 時間でカールノイズ煙が流れる

    def test_parametric_instanced_arrays_217_chairs_and_all_presets(self):
        # 217-chair grid_wave + ring_collapse + radial_shatter + rail_gate + v_formation
        tfs_217 = instanced_array.evaluate_instance_transforms(
            {"preset": "grid_wave", "rows": 14, "cols": 16, "count": 217, "startFrame": 0, "endFrame": 30, "sinkY": -1.8},
            frame=15,
        )
        self.assertEqual(len(tfs_217), 217)

        for preset in ("ring_collapse", "radial_shatter", "rail_gate", "v_formation"):
            t0 = instanced_array.evaluate_instance_transforms({"preset": preset, "count": 12, "startFrame": 0, "endFrame": 30}, frame=0)
            t1 = instanced_array.evaluate_instance_transforms({"preset": preset, "count": 12, "startFrame": 0, "endFrame": 30}, frame=20)
            self.assertEqual(len(t0), 12)
            if preset != "v_formation":
                self.assertFalse(np.allclose(t0[0], t1[0]))

        # Full Scene render with 217 chairs packed into 1 batch
        doc = {
            "version": 1,
            "resolution": [96, 64],
            "frames": 30,
            "fps": 30,
            "nodes": {"floor": {"shape": "plane", "scale": [20.0, 1.0, 20.0], "color": [0.1, 0.1, 0.12]}},
            "instancedArrays": {
                "chairs_217": {
                    "preset": "grid_wave",
                    "shape": "box",
                    "color": [0.85, 0.65, 0.2],
                    "rows": 14,
                    "cols": 16,
                    "count": 217,
                    "itemScale": [0.35, 0.55, 0.35],
                    "spacingX": 0.9,
                    "spacingZ": 0.9,
                    "startFrame": 0,
                    "endFrame": 25,
                    "sinkY": -1.5,
                    "stagger": 0.8,
                }
            },
            "cameras": {"c": {"eye": [0.0, 6.0, 11.0], "target": [0.0, 0.0, 0.0], "fov": 50}},
            "shots": [{"start": 0, "camera": "c"}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "chairs.json"
            p.write_text(json.dumps(doc), encoding="utf-8")
            sc = scene.Scene(p)
            _, _, _, _, batches, _, _ = sc.frame_geometry(0)
            chair_batches = [b for b in batches if b.owner == "chairs_217"]
            self.assertEqual(len(chair_batches), 1)  # 217 脚が 1 ドローコールに結合
            f0 = sc.frame(0)
            f20 = sc.frame(20)
            self.assertGreater(float(f0.mean()), 1.0)
            self.assertFalse(np.array_equal(f0, f20))

    def test_pr107_review_regressions(self):
        # 1. VRM 0.x protection & VRM 1.0 preset field preservation
        vrm0_gltf = {
            "meshes": [{"name": "Head", "primitives": [{"extras": {"targetNames": ["aa"]}}]}],
            "extensions": {"VRM": {"blendShapeMaster": {}}},
        }
        self.assertEqual(blender_migrate.bind_all_mesh_expressions(vrm0_gltf), {})
        self.assertNotIn("VRMC_vrm", vrm0_gltf["extensions"])

        vrm1_gltf = {
            "nodes": [{"mesh": 0}],
            "meshes": [{"name": "Head", "extras": {"targetNames": ["aa"]}, "primitives": [{}]}],
            "extensions": {
                "VRMC_vrm": {
                    "expressions": {
                        "preset": {
                            "aa": {
                                "morphTargetBinds": [],
                                "materialColorBinds": [{"material": 0, "type": "color", "targetValue": [1, 0, 0, 1]}],
                                "isBinary": True,
                            }
                        }
                    }
                }
            },
        }
        bound = blender_migrate.bind_all_mesh_expressions(vrm1_gltf)
        self.assertEqual(bound.get("aa"), 1)
        aa_preset = vrm1_gltf["extensions"]["VRMC_vrm"]["expressions"]["preset"]["aa"]
        self.assertTrue(aa_preset["isBinary"])
        self.assertEqual(len(aa_preset["materialColorBinds"]), 1)

        # 2. Negative-scale winding flip & outline_normal/outline_width preservation
        from scene_draw import Batch
        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
        normals = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], np.float32)
        uv = np.zeros((3, 2), np.float32)
        col = np.ones((3, 4), np.float32)
        ids = np.array([[0, 1, 2]], np.int32)
        src = Batch(
            verts, normals, uv, col, ids, object(), False, "src",
            outline_normal=normals.copy(),
            outline_width=np.full(3, 0.02, np.float32),
        )
        neg_tf = np.diag([-1.0, 1.0, 1.0, 1.0]).astype(np.float32)
        packed = instanced_array.pack_instanced_batches([src], [neg_tf], owner="mirrored")
        self.assertEqual(len(packed), 1)
        np.testing.assert_array_equal(packed[0].ids[0], np.array([0, 2, 1], np.int32))
        self.assertIsNotNone(packed[0].outline_normal)
        self.assertIsNotNone(packed[0].outline_width)
        self.assertAlmostEqual(float(packed[0].outline_width[0]), 0.02, places=5)

        # 3. volumeV3 timeline tracks + splitScreen AOV matte preservation
        doc = {
            "version": 1,
            "resolution": [96, 64],
            "frames": 10,
            "fps": 30,
            "nodes": {
                "hero": {"shape": "box", "translation": [0.0, 0.0, 0.0], "scale": [0.7, 0.7, 0.7], "color": [0.9, 0.1, 0.2]},
                "bg": {"shape": "box", "translation": [0.0, 0.0, -2.5], "scale": [6.0, 4.0, 0.2], "color": [0.1, 0.7, 0.2]},
            },
            "aovMattes": {"HERO": {"nodes": ["hero"]}},
            "volumeV3": {
                "cones": [{"origin": [0.0, 2.5, 0.0], "target": [0.0, 0.0, 0.0], "color": [1.0, 0.8, 0.4], "intensity": 1.2}]
            },
            "timeline": {
                "tracks": [
                    {"target": "/volumeV3/cones/0/target/0", "keys": [{"t": 0, "v": -1.5}, {"t": 9, "v": 1.5}]}
                ]
            },
            "cameras": {
                "c1": {"eye": [0.0, 0.0, 3.0], "target": [0.0, 0.0, 0.0], "fov": 50},
                "c2": {"eye": [1.5, 0.0, 3.0], "target": [0.0, 0.0, 0.0], "fov": 50},
            },
            "shots": [
                {
                    "start": 0,
                    "camera": "c1",
                    "splitScreen": {"mode": "vertical", "panels": [{"camera": "c1"}, {"camera": "c2"}]},
                }
            ],
            "post": [
                {"op": "colorIsolate", "matte": "HERO", "desaturate": 1.0, "bgGain": 0.4, "keepGain": 1.0},
                {"op": "tone", "curve": "agx_punchy"},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "reg.json"
            p.write_text(json.dumps(doc), encoding="utf-8")
            sc = scene.Scene(p)
            f0 = sc.frame(0)
            f9 = sc.frame(9)
            self.assertEqual(f0.shape, (64, 96, 3))
            self.assertFalse(np.array_equal(f0, f9))


if __name__ == "__main__":
    unittest.main()
