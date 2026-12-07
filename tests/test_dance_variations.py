"""BVH左右ミラー、BVH×BVH上下半身リミックス、song_ir自動振付、AIST++インポータの単体テスト。"""

from __future__ import annotations

import json
import pickle
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from aist_import import (
    AIST_RESEARCH_LICENSE,
    import_aist_motions,
    matrix_to_zyx_degrees,
    rodrigues,
    smpl_motion_to_bvh_text,
)
from motion import BVH, Retarget, axis_rotation, humanoid_mapping
from motion_library import (
    arrange_score_from_song_ir,
    infer_style_tags,
)
from scene_io import SceneError
from score import validate as validate_score
from score_compile import compile_document
from timeline import BeatGrid


def _make_symmetric_model():
    """テスト用の最小限VRM 1.0構造モック（左右完全対称なT-pose）。"""
    specs = [
        ("hips", None, [0.0, 0.95, 0.0]),
        ("leftUpperLeg", 0, [0.09, -0.05, 0.0]),
        ("leftLowerLeg", 1, [0.0, -0.40, 0.0]),
        ("leftFoot", 2, [0.0, -0.40, 0.0]),
        ("leftToes", 3, [0.0, -0.05, 0.13]),
        ("rightUpperLeg", 0, [-0.09, -0.05, 0.0]),
        ("rightLowerLeg", 5, [0.0, -0.40, 0.0]),
        ("rightFoot", 6, [0.0, -0.40, 0.0]),
        ("rightToes", 7, [0.0, -0.05, 0.13]),
        ("spine", 0, [0.0, 0.11, 0.0]),
        ("chest", 9, [0.0, 0.13, 0.0]),
        ("upperChest", 10, [0.0, 0.13, 0.0]),
        ("neck", 11, [0.0, 0.12, 0.0]),
        ("head", 12, [0.0, 0.10, 0.0]),
        ("leftShoulder", 11, [0.06, 0.08, 0.0]),
        ("leftUpperArm", 14, [0.12, 0.0, 0.0]),
        ("leftLowerArm", 15, [0.26, 0.0, 0.0]),
        ("leftHand", 16, [0.25, 0.0, 0.0]),
        ("rightShoulder", 11, [-0.06, 0.08, 0.0]),
        ("rightUpperArm", 18, [-0.12, 0.0, 0.0]),
        ("rightLowerArm", 19, [-0.26, 0.0, 0.0]),
        ("rightHand", 20, [-0.25, 0.0, 0.0]),
    ]
    nodes = [{"name": name, "translation": tr, "children": []} for name, _, tr in specs]
    for idx, (_, parent, _) in enumerate(specs):
        if parent is not None:
            nodes[parent]["children"].append(idx)
    world = {}
    for idx, (_, parent, tr) in enumerate(specs):
        m = np.eye(4, dtype=np.float64)
        m[:3, 3] = tr
        world[idx] = world[parent] @ m if parent is not None else m
    human_bones = {name: {"node": idx} for idx, (name, _, _) in enumerate(specs)}

    class _DummyModel:
        def __init__(self):
            self.doc = {
                "nodes": nodes,
                "extensions": {"VRMC_vrm": {"humanoid": {"humanBones": human_bones}}},
            }
            self.world = world

    return _DummyModel()


class DanceVariationsTest(unittest.TestCase):
    def test_rodrigues_and_zyx_roundtrip(self):
        rng = np.random.default_rng(42)
        test_vecs = [
            np.array([0.0, 0.0, 0.0]),
            np.array([0.5, -0.3, 0.8]),
            np.array([0.0, np.pi / 2.0, 0.0]),
            np.array([0.0, -np.pi / 2.0, 0.0]),
            *[rng.uniform(-2.2, 2.2, size=3) for _ in range(25)],
        ]
        for v in test_vecs:
            R = rodrigues(v)
            self.assertTrue(np.allclose(R.T @ R, np.eye(3), atol=1e-7))
            self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=6)
            rz, ry, rx = matrix_to_zyx_degrees(R)
            R_rec = (
                axis_rotation("Z", np.deg2rad(rz))
                @ axis_rotation("Y", np.deg2rad(ry))
                @ axis_rotation("X", np.deg2rad(rx))
            )
            self.assertTrue(np.allclose(R_rec, R, atol=1e-5))

    def test_smpl_bvh_export_and_retarget_mirror(self):
        n = 10
        poses = np.zeros((n, 24, 3), dtype=np.float32)
        poses[:, 0] = [0.05, 0.25, -0.10]
        poses[:, 16] = [0.0, 0.0, 0.85]
        poses[:, 18] = [0.0, 0.65, 0.0]
        poses[:, 1] = [0.35, 0.0, 0.0]
        trans = np.zeros((n, 3), dtype=np.float32)
        trans[:, 1] = 0.95
        trans[:, 0] = np.linspace(0.0, 0.20, n)
        trans[:, 2] = np.linspace(0.0, 0.10, n)

        bvh_text, out_frames, out_fps = smpl_motion_to_bvh_text(
            poses, trans, smpl_scaling=1.0, source_fps=30.0, target_fps=30.0
        )
        self.assertEqual(out_frames, n)
        self.assertAlmostEqual(out_fps, 30.0, places=5)

        with tempfile.TemporaryDirectory() as td:
            bvh_path = Path(td) / "gLO_sample.bvh"
            bvh_path.write_text(bvh_text, encoding="utf-8")
            bvh = BVH(bvh_path, "absolute", spherical=True)
            self.assertEqual(len(bvh.frames), n)

            model = _make_symmetric_model()
            target_bones = list(model.doc["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"])
            mapping = humanoid_mapping(bvh.bind_pose().keys(), target_bones, preset="auto")
            self.assertEqual(len(mapping), 22)

            ref = bvh.bind_pose()
            rig_n = Retarget(model, ref, mapping, normalized=True, mirror=False)
            rig_m = Retarget(model, ref, mapping, normalized=True, mirror=True)

            hip_origin = bvh.pose(0)[mapping["hips"]][:3, 3]
            src_pose = bvh.pose(n - 1)
            wn = rig_n.pose(src_pose, hip_origin)
            wm = rig_m.pose(src_pose, hip_origin)

            for mat in wm.values():
                r = mat[:3, :3]
                self.assertTrue(np.allclose(r.T @ r, np.eye(3), atol=1e-6))
                self.assertAlmostEqual(float(np.linalg.det(r)), 1.0, places=5)

            hips_id = rig_n.nodes["hips"]
            self.assertAlmostEqual(float(wm[hips_id][0, 3]), float(-wn[hips_id][0, 3]), places=4)
            self.assertAlmostEqual(float(wm[hips_id][1, 3]), float(wn[hips_id][1, 3]), places=4)
            self.assertAlmostEqual(float(wm[hips_id][2, 3]), float(wn[hips_id][2, 3]), places=4)

            lh, rh = rig_n.nodes["leftHand"], rig_n.nodes["rightHand"]
            self.assertAlmostEqual(float(wm[rh][0, 3]), float(-wn[lh][0, 3]), places=4)
            self.assertAlmostEqual(float(wm[rh][1, 3]), float(wn[lh][1, 3]), places=4)
            self.assertAlmostEqual(float(wm[rh][2, 3]), float(wn[lh][2, 3]), places=4)
            self.assertAlmostEqual(float(wm[lh][0, 3]), float(-wn[rh][0, 3]), places=4)

    def test_import_aist_motions_zip(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            zip_path = tmp_path / "motions.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                for genre in ("gLO", "gWA"):
                    for i in range(2):
                        payload = {
                            "smpl_poses": np.zeros((16, 72), dtype=np.float32),
                            "smpl_trans": np.tile(np.array([[0.0, 90.0, 0.0]], dtype=np.float32), (16, 1)),
                            "smpl_scaling": np.array([90.0], dtype=np.float32),
                        }
                        zf.writestr(f"motions/{genre}_sBM_cAll_d01_m0{i}_ch01.pkl", pickle.dumps(payload))

            out_dir = tmp_path / "aist_bvh"
            res = import_aist_motions(zip_path, out_dir, genres=["lock", "waack"], per_genre=1, target_fps=30.0)
            self.assertTrue(res["ok"])
            self.assertEqual(res["clipCount"], 2)
            self.assertEqual(res["license"], AIST_RESEARCH_LICENSE)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["clipCount"], 2)
            self.assertEqual(set(manifest["genreCounts"]), {"lock", "waack"})
            self.assertEqual(len(list(out_dir.glob("*.bvh"))), 2)

    def test_score_validate_compile_mirror_and_upper_clip(self):
        doc = {
            "version": 1,
            "title": "Mirror & Upper Remix Test",
            "music": {"bpm": 120.0, "beatsPerBar": 4},
            "durationBeats": 8.0,
            "clips": {
                "clip_lower": {
                    "file": "a.bvh",
                    "preset": "auto",
                    "firstFrame": 1,
                    "lastFrame": 60,
                    "inPlace": True,
                    "mirror": True,
                    "license": "MIT",
                },
                "clip_upper": {
                    "file": "b.bvh",
                    "preset": "auto",
                    "firstFrame": 1,
                    "lastFrame": 60,
                    "inPlace": True,
                    "license": "MIT",
                },
            },
            "sections": [
                {
                    "id": "chorus-1",
                    "kind": "Chorus",
                    "startBeat": 0.0,
                    "endBeat": 8.0,
                    "moves": [
                        {
                            "move": "clip_lower",
                            "startBeat": 0.0,
                            "endBeat": 4.0,
                            "upperMove": "clip_upper",
                            "upperMirror": True,
                        },
                        {
                            "move": "clip_upper",
                            "startBeat": 4.0,
                            "endBeat": 8.0,
                            "mirror": True,
                        },
                    ],
                }
            ],
        }
        validate_score(doc)
        grid = BeatGrid({"bpm": 120.0, "beatsPerBar": 4}, 24)
        compiled, _ = compile_document(doc, grid, 96)
        self.assertTrue(compiled["sources"]["move-0000"]["mirror"])
        self.assertEqual(compiled["sources"]["upper-0000"]["file"], "b.bvh")
        self.assertTrue(compiled["sources"]["upper-0000"]["mirror"])
        self.assertEqual(len(compiled["upper"]), 1)
        self.assertTrue(compiled["sources"]["move-0001"]["mirror"])

        bad = json.loads(json.dumps(doc))
        bad["sections"][0]["moves"][1]["upperMirror"] = True
        with self.assertRaises(SceneError):
            validate_score(bad)

    def test_compose_remix_license_filter_and_song_ir_arrange(self):
        sig0 = {"pos": [0.0] * 18, "vel": [0.0] * 18}
        sig1 = {"pos": [0.1] * 18, "vel": [0.0] * 18}
        library_doc = {
            "version": 1,
            "phrases": [
                {
                    "id": "pop_a",
                    "file": "pop_a.bvh",
                    "preset": "auto",
                    "firstFrame": 1,
                    "lastFrame": 60,
                    "beats": 4,
                    "nativeBpm": 118.0,
                    "energy": 0.8,
                    "upperEnergy": 0.85,
                    "lowerEnergy": 0.75,
                    "mirror": False,
                    "license": "MIT",
                    "tags": ["pop"],
                    "entry": sig0,
                    "exit": sig1,
                },
                {
                    "id": "pop_a_mirror",
                    "file": "pop_a.bvh",
                    "preset": "auto",
                    "firstFrame": 1,
                    "lastFrame": 60,
                    "beats": 4,
                    "nativeBpm": 118.0,
                    "energy": 0.8,
                    "upperEnergy": 0.85,
                    "lowerEnergy": 0.75,
                    "mirror": True,
                    "license": "MIT",
                    "tags": ["pop"],
                    "entry": sig1,
                    "exit": sig0,
                },
                {
                    "id": "hiphop_b",
                    "file": "hiphop_b.bvh",
                    "preset": "auto",
                    "firstFrame": 1,
                    "lastFrame": 60,
                    "beats": 4,
                    "nativeBpm": 120.0,
                    "energy": 0.65,
                    "upperEnergy": 0.9,
                    "lowerEnergy": 0.6,
                    "mirror": False,
                    "license": "MIT",
                    "tags": ["hiphop"],
                    "entry": sig0,
                    "exit": sig0,
                },
                {
                    "id": "aist_lock",
                    "file": "gLO_01.bvh",
                    "preset": "auto",
                    "firstFrame": 1,
                    "lastFrame": 60,
                    "beats": 4,
                    "nativeBpm": 120.0,
                    "energy": 0.9,
                    "upperEnergy": 0.95,
                    "lowerEnergy": 0.85,
                    "mirror": False,
                    "license": AIST_RESEARCH_LICENSE,
                    "tags": ["aist", "lock"],
                    "entry": sig0,
                    "exit": sig0,
                },
            ],
        }
        song_ir = {
            "schemaVersion": 1,
            "kind": "song_structure_ir",
            "fps": 24.0,
            "frames": 192,
            "durationSeconds": 8.0,
            "bpm": 120.0,
            "timeSignature": [4, 4],
            "firstBeatSeconds": 0.0,
            "sections": [
                {"index": 0, "startFrame": 0, "endFrame": 96, "meanEnergy": 0.55, "label": "verse"},
                {"index": 1, "startFrame": 96, "endFrame": 192, "meanEnergy": 0.90, "label": "chorus"},
            ],
        }

        arranged, report = arrange_score_from_song_ir(
            library_doc,
            song_ir,
            phrase_beats=4,
            remix_upper=True,
            remix_rate=1.0,
            exclude_licenses=[AIST_RESEARCH_LICENSE],
        )
        validate_score(arranged)
        self.assertNotIn(AIST_RESEARCH_LICENSE, report["licenses"])
        self.assertEqual(report["upperRemixedSlots"], report["totalSlots"])
        self.assertEqual(report["totalSlots"], 4)
        clips = arranged["clips"]
        for sec in arranged["sections"]:
            for mv in sec["moves"]:
                self.assertIn(mv["upperMove"], clips)
                self.assertNotEqual(clips[mv["move"]]["file"], clips[mv["upperMove"]]["file"])

    def test_infer_style_tags(self):
        self.assertIn("lock", infer_style_tags(Path("aist/gLO_sBM_cAll_d13_mLO0_ch01.bvh")))
        self.assertIn("waack", infer_style_tags(Path("aist/gWA_sBM_cAll_d25_mWA0_ch04.bvh")))
        self.assertIn("hiphop", infer_style_tags(Path("source/15_mixamo_wave_hiphop.bvh")))

    def test_hand_dynamics_layer_compile_and_anatomical_curl(self):
        from choreography import Skeleton
        from motion_layers import MotionLayers

        # 1) score.json の handStyle -> compile_document で hand_dynamics レイヤーが生成されること
        doc = {
            "version": 1,
            "title": "Hand Dynamics Test",
            "music": {"bpm": 120.0, "beatsPerBar": 4},
            "durationBeats": 8.0,
            "clips": {
                "lock_a": {
                    "file": "a.bvh",
                    "preset": "auto",
                    "firstFrame": 1,
                    "lastFrame": 120,
                    "inPlace": True,
                    "license": "MIT",
                }
            },
            "sections": [
                {
                    "id": "sec-1",
                    "kind": "Chorus",
                    "startBeat": 0.0,
                    "endBeat": 8.0,
                    "moves": [
                        {
                            "move": "lock_a",
                            "startBeat": 0.0,
                            "endBeat": 8.0,
                            "handStyle": "lock",
                        }
                    ],
                }
            ],
        }
        validate_score(doc)
        grid = BeatGrid({"bpm": 120.0, "beatsPerBar": 4}, 30)
        compiled, _ = compile_document(doc, grid, 120)
        hd_layers = [l for l in compiled.get("layers", []) if l.get("type") == "hand_dynamics"]
        self.assertEqual(len(hd_layers), 1)
        self.assertEqual(hd_layers[0]["style"], "lock")

        # 2) 指ボーン付きモックモデルで解剖学的カール方向が手のひら側(-Y)になることを検証
        specs = [
            ("hips", None, [0.0, 0.95, 0.0]),
            ("spine", 0, [0.0, 0.12, 0.0]),
            ("chest", 1, [0.0, 0.14, 0.0]),
            ("leftLowerArm", 2, [0.34, 0.14, 0.0]),
            ("leftHand", 3, [0.20, 0.0, 0.0]),
            ("leftIndexProximal", 4, [0.08, 0.0, 0.03]),
            ("leftIndexIntermediate", 5, [0.04, 0.0, 0.0]),
            ("leftIndexDistal", 6, [0.03, 0.0, 0.0]),
            ("leftMiddleProximal", 4, [0.09, 0.0, 0.0]),
            ("leftMiddleIntermediate", 8, [0.04, 0.0, 0.0]),
            ("leftMiddleDistal", 9, [0.03, 0.0, 0.0]),
            ("leftLittleProximal", 4, [0.08, 0.0, -0.03]),
            ("leftLittleIntermediate", 11, [0.03, 0.0, 0.0]),
            ("leftLittleDistal", 12, [0.025, 0.0, 0.0]),
            ("rightLowerArm", 2, [-0.34, 0.14, 0.0]),
            ("rightHand", 14, [-0.20, 0.0, 0.0]),
            ("rightIndexProximal", 15, [-0.08, 0.0, 0.03]),
            ("rightIndexIntermediate", 16, [-0.04, 0.0, 0.0]),
            ("rightIndexDistal", 17, [-0.03, 0.0, 0.0]),
            ("rightMiddleProximal", 15, [-0.09, 0.0, 0.0]),
            ("rightMiddleIntermediate", 19, [-0.04, 0.0, 0.0]),
            ("rightMiddleDistal", 20, [-0.03, 0.0, 0.0]),
            ("rightLittleProximal", 15, [-0.08, 0.0, -0.03]),
            ("rightLittleIntermediate", 22, [-0.03, 0.0, 0.0]),
            ("rightLittleDistal", 23, [-0.025, 0.0, 0.0]),
        ]
        nodes = [{"name": n, "translation": tr, "children": []} for n, _, tr in specs]
        for idx, (_, parent, _) in enumerate(specs):
            if parent is not None:
                nodes[parent]["children"].append(idx)
        world = {}
        for idx, (_, parent, tr) in enumerate(specs):
            mat = np.eye(4, dtype=np.float64)
            mat[:3, 3] = tr
            world[idx] = world[parent] @ mat if parent is not None else mat
        human_bones = {n: {"node": idx} for idx, (n, _, _) in enumerate(specs)}

        class _HandModel:
            def __init__(self):
                self.doc = {
                    "nodes": nodes,
                    "extensions": {"VRMC_vrm": {"humanoid": {"humanBones": human_bones}}},
                }
                self.world = world

        sk = Skeleton(_HandModel())

        class _DummyChoreo:
            def __init__(self):
                self.skeleton = sk
                self.frames = 30
                self.fps = 30.0
                self.beats = [i * 2.0 / 30.0 for i in range(30)]
                self.doc = {
                    "layers": [
                        {
                            "type": "hand_dynamics",
                            "start": 0,
                            "end": 30,
                            "style": "lock",
                            "wristSnap": 0.0,
                            "wristRoll": 0.0,
                            "fingerStrength": 1.0,
                        }
                    ]
                }

            def frame(self, x):
                return int(x)

        layers = MotionLayers(_DummyChoreo(), None, "sophia", Path("."))
        w = {k: v.copy() for k, v in world.items()}
        for f in range(10):
            w = {k: v.copy() for k, v in world.items()}
            layers.apply(w, f, after_ik=True)
        # 左・右の中指先端(Distal)が元の高さより下(-Y = 手のひら側)へ確実に曲がっていること
        lm_rest_y = float(world[sk.bones["leftMiddleDistal"]][1, 3])
        lm_cur_y = float(w[sk.bones["leftMiddleDistal"]][1, 3])
        rm_rest_y = float(world[sk.bones["rightMiddleDistal"]][1, 3])
        rm_cur_y = float(w[sk.bones["rightMiddleDistal"]][1, 3])
        self.assertLess(lm_cur_y, lm_rest_y - 0.01)
        self.assertLess(rm_cur_y, rm_rest_y - 0.01)

    def test_smpl_cleaner_fixes_spike_and_knee_lateral_bend(self):
        from aist_import import _clean_smpl_rotations_and_trans, matrix_to_zyx_degrees

        n = 15
        poses = np.zeros((n, 24, 3), dtype=np.float64)
        # 膝(4)に異常な横折れ(90度)と、f7に単発の異常ルート回転スパイク(120度)を注入
        poses[:, 4] = [0.6, 0.0, 1.55]
        poses[7, 0] = [0.0, 2.1, 0.0]
        trans = np.zeros((n, 3), dtype=np.float64)
        trans[:, 1] = 0.95

        R_all, _ = _clean_smpl_rotations_and_trans(poses, trans, fps=60.0)
        # 1) 全フレームで膝の横折れ(Z/Y)が ±13度以内に収まること
        for f in range(n):
            rz, ry, rx = matrix_to_zyx_degrees(R_all[f, 4])
            self.assertLessEqual(abs(rz), 13.0)
            self.assertLessEqual(abs(ry), 13.0)
            self.assertGreaterEqual(rx, -7.0)
        # 2) f7 の単発ルートスパイクが修復されて単位行列付近へ戻ること
        self.assertTrue(np.allclose(R_all[7, 0], np.eye(3), atol=0.15))

    def test_anacrusis_leadin_and_double_time_sync(self):
        sig0 = {"pos": [0.0] * 18, "vel": [0.0] * 18}
        library_doc = {
            "version": 1,
            "phrases": [
                {
                    "id": "house_fast",
                    "file": "house.bvh",
                    "preset": "auto",
                    "firstFrame": 80,
                    "lastFrame": 480,
                    "beats": 16,
                    "nativeBpm": 136.0,
                    "energy": 0.95,
                    "upperEnergy": 0.9,
                    "lowerEnergy": 0.95,
                    "mirror": False,
                    "license": "MIT",
                    "tags": ["house"],
                    "entry": sig0,
                    "exit": sig0,
                }
            ],
        }
        song_ir = {
            "schemaVersion": 1,
            "kind": "song_structure_ir",
            "fps": 30.0,
            "frames": 300,
            "durationSeconds": 10.0,
            "bpm": 103.33,
            "timeSignature": [4, 4],
            "firstBeatSeconds": 0.763,
            "sections": [
                {"index": 0, "startFrame": 0, "endFrame": 300, "meanEnergy": 0.9, "label": "chorus"}
            ],
        }
        arranged, report = arrange_score_from_song_ir(
            library_doc,
            song_ir,
            phrase_beats=16,
            tempo_multiplier=2.0,
            first_beat_override=0.763,
        )
        validate_score(arranged)
        self.assertAlmostEqual(arranged["music"]["bpm"], 206.66, places=1)
        self.assertAlmostEqual(arranged["music"]["offsetSeconds"], 0.763, places=3)
        grid = BeatGrid(arranged["music"], 30)
        compiled, _ = compile_document(arranged, grid, 300)
        # 冒頭に rest-0 棒立ちが挟まらず、アウフタクト接続で start=0 かつ firstFrame が前倒しされること
        self.assertEqual(compiled["base"][0]["start"], 0)
        self.assertNotIn("rest-0", compiled["sources"])
        self.assertLess(compiled["sources"]["move-0000"]["firstFrame"], 80)

        # 先行プリロールが不足 (firstFrame=1) の場合は位相と速度を守るため rest-0 で開始拍を維持すること
        short_pre = json.loads(json.dumps(arranged))
        for c in short_pre["clips"].values():
            c["firstFrame"] = 1
        compiled_short, _ = compile_document(short_pre, grid, 300)
        self.assertIn("rest-0", compiled_short["sources"])
        self.assertGreater(compiled_short["base"][1]["start"], 0)
        # 後続クリップも firstFrame=1 なのでクロスフェードで減速・前倒し開始されないこと
        self.assertEqual(compiled_short["sources"]["move-0001"]["firstFrame"], 1)
        move1_seg = [b for b in compiled_short["base"] if b["source"] == "move-0001"][0]
        expected_m1_start = round(float(arranged["music"]["offsetSeconds"] + arranged["sections"][0]["moves"][1]["startBeat"] * 60.0 / arranged["music"]["bpm"]) * 30.0)
        self.assertEqual(move1_seg["start"], expected_m1_start)
        self.assertNotIn("crossfadeBeats", move1_seg)

    def test_clip_speed_front_facing_and_crossfade_speed_preservation(self):
        sig0 = {"pos": [0.0] * 18, "vel": [0.0] * 18}
        library_doc = {
            "version": 1,
            "phrases": [
                {
                    "id": "back_facing_clip",
                    "file": "back.bvh",
                    "preset": "auto",
                    "firstFrame": 60,
                    "lastFrame": 190,
                    "totalFrames": 400,
                    "sourceFps": 30.0,
                    "beats": 8,
                    "nativeBpm": 103.0,
                    "energy": 0.90,
                    "upperEnergy": 0.90,
                    "lowerEnergy": 0.90,
                    "frontFacingFraction": 0.40,
                    "metrics": {"meanHandSpeed": 1.4},
                    "mirror": False,
                    "license": "MIT",
                    "tags": ["hiphop"],
                    "entry": sig0,
                    "exit": sig0,
                },
                {
                    "id": "front_fast_a",
                    "file": "fast_a.bvh",
                    "preset": "auto",
                    "firstFrame": 80,
                    "lastFrame": 210,
                    "totalFrames": 400,
                    "sourceFps": 30.0,
                    "beats": 8,
                    "nativeBpm": 103.0,
                    "energy": 0.88,
                    "upperEnergy": 0.88,
                    "lowerEnergy": 0.88,
                    "frontFacingFraction": 1.0,
                    "metrics": {"meanHandSpeed": 1.65},
                    "mirror": False,
                    "license": "MIT",
                    "tags": ["hiphop"],
                    "entry": sig0,
                    "exit": sig0,
                },
                {
                    "id": "front_fast_b",
                    "file": "fast_b.bvh",
                    "preset": "auto",
                    "firstFrame": 80,
                    "lastFrame": 210,
                    "totalFrames": 400,
                    "sourceFps": 30.0,
                    "beats": 8,
                    "nativeBpm": 103.0,
                    "energy": 0.86,
                    "upperEnergy": 0.86,
                    "lowerEnergy": 0.86,
                    "frontFacingFraction": 0.98,
                    "metrics": {"meanHandSpeed": 1.50},
                    "mirror": False,
                    "license": "MIT",
                    "tags": ["hiphop"],
                    "entry": sig0,
                    "exit": sig0,
                },
            ],
        }
        song_ir = {
            "schemaVersion": 1,
            "kind": "song_structure_ir",
            "fps": 30.0,
            "frames": 300,
            "durationSeconds": 10.0,
            "bpm": 103.33,
            "timeSignature": [4, 4],
            "firstBeatSeconds": 0.0,
            "sections": [
                {"index": 0, "startFrame": 0, "endFrame": 300, "meanEnergy": 0.9, "label": "chorus"}
            ],
        }
        arranged, _ = arrange_score_from_song_ir(
            library_doc,
            song_ir,
            phrase_beats=8,
            clip_speed=1.35,
            seed=1,
        )
        validate_score(arranged)
        used_files = {c["file"] for c in arranged["clips"].values()}
        # 背面クリップは除外され、正面＆高速ハンドのクリップが選ばれること
        self.assertNotIn("back.bvh", used_files)
        # clip_speed=1.35 で元窓(130f)から約188fへ拡張されていること
        for c in arranged["clips"].values():
            span = c["lastFrame"] - c["firstFrame"]
            self.assertGreaterEqual(span, 175)
            self.assertLessEqual(c["lastFrame"], 400)

        # クロスフェード重複時に後続クリップの firstFrame が前倒しされて速度低下を防ぐこと
        grid = BeatGrid(arranged["music"], 30)
        compiled, _ = compile_document(arranged, grid, 300)
        self.assertGreaterEqual(len(compiled["base"]), 2)
        second_move_id = arranged["sections"][0]["moves"][1]["move"]
        orig_first = arranged["clips"][second_move_id]["firstFrame"]
        compiled_first = compiled["sources"]["move-0001"]["firstFrame"]
        self.assertLess(compiled_first, orig_first)

    def test_review_fixes_security_manifest_short_song_and_upper_preserve(self):
        from aist_import import _safe_load_aist_pickle
        from motion_library import _load_sidecar_metadata, compose_hybrid_score

        # 1) 安全でない pickle ペイロードを拒否すること
        class _BadPickle:
            def __reduce__(self):
                import os
                return (os.system, ("echo blocked",))

        with self.assertRaises(pickle.UnpicklingError):
            _safe_load_aist_pickle(pickle.dumps(_BadPickle()))

        # protocol 2, 4, 5 で保存された正常な NumPy SMPL 辞書をすべて復元できること
        smpl_sample = {
            "smpl_poses": np.ascontiguousarray(np.zeros((8, 72), dtype=np.float32)),
            "smpl_trans": np.ascontiguousarray(np.zeros((8, 3), dtype=np.float32)),
            "smpl_scaling": np.array([90.0], dtype=np.float32),
            "smpl_loss": np.float32(1.25),
        }
        for proto in (2, 4, 5):
            loaded = _safe_load_aist_pickle(pickle.dumps(smpl_sample, protocol=proto))
            self.assertEqual(loaded["smpl_poses"].shape, (8, 72))

        # 2) サブディレクトリ同名の .pkl 衝突回避 + 再インポート時の既存マニフェスト保護 + 失敗時原子的ロールバック
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            (src / "a").mkdir(parents=True)
            (src / "b").mkdir(parents=True)
            valid_payload = {
                "smpl_poses": np.zeros((16, 72), dtype=np.float32),
                "smpl_trans": np.tile(np.array([[0.0, 90.0, 0.0]], dtype=np.float32), (16, 1)),
                "smpl_scaling": np.array([90.0], dtype=np.float32),
            }
            (src / "a" / "gLO_take.pkl").write_bytes(pickle.dumps(valid_payload))
            (src / "b" / "gLO_take.pkl").write_bytes(pickle.dumps(valid_payload))
            (src / "a" / "gWA_take.pkl").write_bytes(pickle.dumps(valid_payload))

            out_dir = root / "out"
            res = import_aist_motions(src, out_dir, genres=["lock", "waack"], per_genre=2, target_fps=30.0)
            self.assertEqual(res["clipCount"], 3)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            files = [c["file"] for c in manifest["clips"]]
            self.assertEqual(len(files), len(set(files)))

            # lock だけ再インポートしても既存の waack BVH がマニフェストから消えないこと
            res2 = import_aist_motions(src, out_dir, genres=["lock"], per_genre=1, target_fps=30.0)
            self.assertEqual(res2["clipCount"], 1)
            manifest2 = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            files2 = {c["file"] for c in manifest2["clips"]}
            self.assertIn("gWA_take.bvh", files2)

            # 不正な manifest.json（非辞書・clips 非配列）は黙殺せず例外送出すること
            bad_dir = root / "bad_manifest"
            bad_dir.mkdir()
            (bad_dir / "manifest.json").write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                _load_sidecar_metadata(bad_dir, recursive=False)
            (bad_dir / "manifest.json").write_text(
                json.dumps({"license": AIST_RESEARCH_LICENSE, "clips": {"a.bvh": {}}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                _load_sidecar_metadata(bad_dir, recursive=False)

        # 3) 短い曲（4秒 / 120 BPM = 8拍）で phrase_beats=16 指定時に曲尺を延長しないこと
        sig0 = {"pos": [0.0] * 18, "vel": [0.0] * 18}
        lib_short = {
            "version": 1,
            "phrases": [
                {
                    "id": "p1",
                    "file": "p1.bvh",
                    "preset": "auto",
                    "firstFrame": 30,
                    "lastFrame": 150,
                    "totalFrames": 300,
                    "sourceFps": 30.0,
                    "beats": 8,
                    "nativeBpm": 120.0,
                    "energy": 0.8,
                    "upperEnergy": 0.8,
                    "lowerEnergy": 0.8,
                    "mirror": False,
                    "license": "MIT",
                    "tags": ["pop"],
                    "entry": sig0,
                    "exit": sig0,
                }
            ],
        }
        short_ir = {
            "schemaVersion": 1,
            "kind": "song_structure_ir",
            "fps": 30.0,
            "frames": 120,
            "durationSeconds": 4.0,
            "bpm": 120.0,
            "timeSignature": [4, 4],
            "firstBeatSeconds": 0.0,
            "sections": [],
        }
        arr_short, _ = arrange_score_from_song_ir(lib_short, short_ir, phrase_beats=16)
        validate_score(arr_short)
        self.assertLessEqual(arr_short["durationBeats"], 8.0)

        # 4) 既存スコアの upperMove クリップ定義を保持し、異なる拍枠で別窓を登録できること
        base_score = {
            "version": 1,
            "title": "Preserve Upper",
            "music": {"bpm": 120.0, "beatsPerBar": 4},
            "durationBeats": 12.0,
            "clips": {
                "upper_keep": {
                    "file": "u.bvh",
                    "preset": "auto",
                    "firstFrame": 1,
                    "lastFrame": 60,
                    "inPlace": True,
                    "license": "MIT",
                }
            },
            "sections": [
                {
                    "id": "s1",
                    "kind": "Chorus",
                    "startBeat": 0.0,
                    "endBeat": 12.0,
                    "moves": [
                        {"move": "beat_bounce", "startBeat": 0.0, "endBeat": 4.0, "upperMove": "upper_keep"},
                        {"move": "beat_bounce", "startBeat": 4.0, "endBeat": 12.0},
                    ],
                }
            ],
        }
        hyb = compose_hybrid_score(lib_short, base_score, remix_upper=False, clip_speed=1.4)
        validate_score(hyb)
        self.assertIn("upper_keep", hyb["clips"])
        # 4拍枠と8拍枠で異なるクリップ窓が登録されていること
        m0 = hyb["sections"][0]["moves"][0]["move"]
        m1 = hyb["sections"][0]["moves"][1]["move"]
        self.assertNotEqual(m0, m1)
        span0 = hyb["clips"][m0]["lastFrame"] - hyb["clips"][m0]["firstFrame"]
        span1 = hyb["clips"][m1]["lastFrame"] - hyb["clips"][m1]["firstFrame"]
        self.assertGreater(span1, span0)


if __name__ == "__main__":
    unittest.main()
