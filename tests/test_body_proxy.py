"""ボディプロキシ・自己貫通解消・鎖骨連動・クロスフェード・上半身SpringBoneコライダーの検証。"""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from body_proxy import (
    body_proxy_for_model,
    measure_pose_dynamics,
    measure_self_penetration,
    resolve_arm_clearances,
    spring_upper_body_colliders,
)
from choreography import Skeleton
from gltf import Model
from move_library import MOVES, evaluate
from scene import Scene
from score_compile import compile_score, physical_gate
from score_quality import collision_gate, pose_dynamics_report
from spring_bone import options as spring_options


def _arm_rig():
    import test_choreography as fixture

    return fixture.RIG + [
        (side + part, parent, xyz)
        for side, sign in [("left", 1), ("right", -1)]
        for part, parent, xyz in [
            ("Shoulder", "chest", (sign * 0.06, 0.12, 0.0)),
            ("UpperArm", side + "Shoulder", (sign * 0.12, 0.0, 0.0)),
            ("LowerArm", side + "UpperArm", (sign * 0.24, 0.0, 0.0)),
            ("Hand", side + "LowerArm", (sign * 0.22, 0.0, 0.0)),
        ]
    ]


class BodyProxyAndClearanceTests(unittest.TestCase):
    def setUp(self):
        import test_choreography as fixture

        self.fixture = fixture.ChoreographyTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        with patch.object(fixture, "RIG", _arm_rig()):
            fixture.write_motion_model(self.fixture.folder / "full_actor.glb", 0)
        self.model = Model(self.fixture.folder / "full_actor.glb")
        self.skeleton = Skeleton(self.model)

    def test_all_moves_stay_penetration_free_and_dynamic(self):
        proxy = self.skeleton.proxy
        self.assertIsNotNone(proxy)
        self.assertTrue(len(proxy.torso) >= 2)
        self.assertTrue(len(proxy.arms) == 4)
        worlds_seq = []
        for name in MOVES:
            for p in (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0):
                w = evaluate(self.skeleton, {"move": name, "intensity": 0.85}, p, 4)
                worlds_seq.append(w)
                res = measure_self_penetration(proxy, self.skeleton, w)
                self.assertLessEqual(
                    res["maxDepth"],
                    0.015,
                    (name, p, res),
                )
        dyn = measure_pose_dynamics(self.skeleton, worlds_seq, proxy)
        self.assertLess(dyn["aPoseFraction"], 0.05)
        self.assertGreater(dyn["pelvisRollDegRange"], 5.0)
        self.assertGreater(dyn["hipsHorizontalRange"], 0.08)

    def test_clearance_solver_pushes_penetrating_hand_outside_torso(self):
        from motion import axis_rotation

        proxy = self.skeleton.proxy
        w = evaluate(self.skeleton, {"move": "idle", "intensity": 0.0}, 0.0, 4)
        # 骨長を保ったまま右腕を胴体中心へ強制的に折り込んで貫通状態を作る
        self.skeleton.rotate_branch(
            w, self.skeleton.bones["rightUpperArm"], axis_rotation("Z", np.radians(28))
        )
        self.skeleton.rotate_branch(
            w, self.skeleton.bones["rightLowerArm"], axis_rotation("Y", np.radians(105))
        )
        before = measure_self_penetration(proxy, self.skeleton, w)
        self.assertGreater(before["maxDepth"], 0.02)
        resolve_arm_clearances(self.skeleton, w, proxy, margin=0.016)
        after = measure_self_penetration(proxy, self.skeleton, w)
        self.assertLessEqual(after["maxDepth"], 0.001, after)

    def test_clavicle_lifts_when_arms_raise_overhead(self):
        neutral = evaluate(self.skeleton, {"move": "idle", "intensity": 0.0}, 0.0, 4)
        raised = evaluate(self.skeleton, {"move": "power_v", "intensity": 0.9}, 0.5, 4)
        for side in ("left", "right"):
            sh = self.skeleton.bones[side + "Shoulder"]
            ua = self.skeleton.bones[side + "UpperArm"]
            y_neut = neutral[ua][1, 3] - neutral[sh][1, 3]
            y_high = raised[ua][1, 3] - raised[sh][1, 3]
            self.assertGreater(y_high, y_neut + 0.005)

    def test_multi_move_compile_adds_crossfades_without_stage_drift(self):
        scene_doc = json.loads(self.fixture.path.read_text())
        scene_doc["frames"] = 240
        scene_doc["fps"] = 30
        scene_doc["timeline"]["tempo"] = {"bpm": 120}
        scene_doc["nodes"]["dancer"]["model"] = "full_actor.glb"
        scene_doc["nodes"]["dancer"].pop("choreo", None)
        stage_path = self.fixture.folder / "multi_stage.json"
        stage_path.write_text(json.dumps(scene_doc))
        score_doc = {
            "version": 1,
            "music": {"bpm": 120},
            "durationBeats": 16,
            "sections": [
                {
                    "id": "s1",
                    "kind": "Chorus",
                    "startBeat": 0,
                    "endBeat": 16,
                    "moves": [
                        {"move": "hand_on_heart", "startBeat": 0, "endBeat": 4, "intensity": 0.85},
                        {"move": "peace_sign", "startBeat": 4, "endBeat": 8, "intensity": 0.85},
                        {"move": "listen_headphones", "startBeat": 8, "endBeat": 12, "intensity": 0.85},
                        {"move": "chorus_open", "startBeat": 12, "endBeat": 16, "intensity": 0.85},
                    ],
                }
            ],
        }
        score_path = self.fixture.folder / "multi_score.json"
        score_path.write_text(json.dumps(score_doc))
        info = compile_score(
            score_path, stage_path, "dancer", self.fixture.folder / "compiled_multi", bake=True
        )
        dance = json.loads(Path(info["choreography"]).read_text())
        self.assertTrue(
            any(entry.get("crossfadeBeats", 0) > 0 for entry in dance["base"][1:]),
            dance["base"],
        )
        scene = Scene(Path(info["scene"]))
        gate = physical_gate(scene)
        self.assertTrue(gate["ok"], gate)
        cgate = collision_gate(scene)
        self.assertTrue(cgate["ok"], cgate)
        dyn = pose_dynamics_report(scene)["dancer"]
        self.assertLess(dyn["aPoseFraction"], 0.05)
        self.assertLess(dyn["hipsHorizontalRange"], 0.25)

    def test_spring_upper_body_colliders_and_option_validation(self):
        colliders = spring_upper_body_colliders(
            self.model, {"armRadiusScale": 0.85, "torsoRadiusScale": 0.95}
        )
        self.assertGreaterEqual(len(colliders), 8)
        self.assertTrue(all(c["radius"] > 0 and np.isfinite(c["radius"]) for c in colliders))
        parsed = spring_options(
            {"bodyColliders": {"springs": ["hair_left"], "upperBody": True, "armRadiusScale": 0.85}},
            30,
        )
        self.assertTrue(parsed["bodyColliders"]["upperBody"])
        self.assertEqual(parsed["bodyColliders"]["armRadiusScale"], 0.85)
        with self.assertRaises(ValueError):
            spring_options(
                {"bodyColliders": {"springs": ["hair_left"], "upperBody": "yes"}},
                30,
            )
        with self.assertRaises(ValueError):
            spring_options(
                {"bodyColliders": {"springs": ["hair_left"], "armRadiusScale": 2.0}},
                30,
            )

    def test_crossed_forearms_report_both_sides_and_step_is_not_clipped(self):
        from body_proxy import _solve_arm_ik_swivel, evaluate_obstacles
        from motion import axis_rotation
        from phrase_motion import _smooth_frames
        from score_quality import body_collisions

        # 明示的な step は 8.8cm クランプで潰されない
        s1 = evaluate(self.skeleton, {"move": "idle", "intensity": 1.0, "step": 0.10}, 0.5, 4)
        s2 = evaluate(self.skeleton, {"move": "idle", "intensity": 1.0, "step": 0.20}, 0.5, 4)
        hips = self.skeleton.bones["hips"]
        self.assertGreater(s2[hips][0, 3] - s1[hips][0, 3], 0.08)

        # 全36ムーブの境界(p=0, 1)で上腕・前腕角度が一致する
        ref = evaluate(self.skeleton, {"move": "beat_bounce", "intensity": 0.8}, 0.0, 4)
        for name in ("chorus_pump", "chorus_open", "power_v", "ribbon_wave", "camera_point"):
            for p in (0.0, 1.0):
                w = evaluate(self.skeleton, {"move": name, "intensity": 0.8}, p, 4)
                for side in ("left", "right"):
                    for part in ("UpperArm", "LowerArm"):
                        node = self.skeleton.bones[side + part]
                        np.testing.assert_allclose(
                            self.skeleton.local(w, node)[:3, :3],
                            self.skeleton.local(ref, node)[:3, :3],
                            atol=1e-6,
                            err_msg=(name, p, side + part),
                        )

        # 前腕交差は手首同士が離れていても検出し、body_collisions が左右両方を返す
        from motion import align_vectors

        w = evaluate(self.skeleton, {"move": "idle", "intensity": 0.0}, 0.0, 4)
        for side, ua_dir, cross_dir in (
            ("left", np.array([-0.35, 0.0, 0.94]), np.array([-0.96, 0.0, 0.28])),
            ("right", np.array([0.35, 0.0, 0.94]), np.array([0.96, 0.0, 0.28])),
        ):
            ua = self.skeleton.bones[side + "UpperArm"]
            la = self.skeleton.bones[side + "LowerArm"]
            ha = self.skeleton.bones[side + "Hand"]
            self.skeleton.rotate_branch(w, ua, align_vectors(w[la][:3, 3] - w[ua][:3, 3], ua_dir))
            self.skeleton.rotate_branch(w, la, align_vectors(w[ha][:3, 3] - w[la][:3, 3], cross_dir))
        # 両手首は離れているが前腕が交差している状態を確認
        self.assertGreater(
            float(np.linalg.norm(w[self.skeleton.bones["leftHand"]][:3, 3] - w[self.skeleton.bones["rightHand"]][:3, 3])),
            0.20,
        )
        sides = body_collisions(self.skeleton, w, max_depth=0.0)
        self.assertEqual(set(sides), {"left", "right"})
        # resolve_arm_clearances が前腕交差（肘寄り含む）を確実に分離する
        w_fixed = {k: v.copy() for k, v in w.items()}
        before_pen = measure_self_penetration(self.skeleton.proxy, self.skeleton, w_fixed)["maxDepth"]
        resolve_arm_clearances(self.skeleton, w_fixed, self.skeleton.proxy, margin=0.015)
        after_pen = measure_self_penetration(self.skeleton.proxy, self.skeleton, w_fixed)["maxDepth"]
        self.assertGreater(before_pen, 0.02)
        self.assertLess(after_pen, 0.01)

        # 目標点が肩関節に一致しても _solve_arm_ik_swivel が数値を返し TypeError を出さない
        caps, sphs = evaluate_obstacles(self.skeleton.proxy, self.skeleton, w)
        sh = w[self.skeleton.bones["rightUpperArm"]][:3, 3].copy()
        rem = _solve_arm_ik_swivel(
            self.skeleton, w, "right", sh, np.array([-1.0, -1.0, 0.0]), caps, sphs, self.skeleton.proxy, 0.015
        )
        self.assertIsInstance(rem, float)

        # _smooth_frames は非単位長 rootRotation のスケールに依存しない
        q90 = [0.0, float(np.sin(np.pi / 4)), 0.0, float(np.cos(np.pi / 4))]
        f_unit = [
            {"bones": {"leftUpperArm": [1, 0, 0]}, "rootRotation": [0.0, 0.0, 0.0, 1.0]},
            {"bones": {"leftUpperArm": [1, 0, 0]}, "rootRotation": q90},
            {"bones": {"leftUpperArm": [1, 0, 0]}, "rootRotation": q90},
        ]
        f_scaled = [
            {"bones": {"leftUpperArm": [1, 0, 0]}, "rootRotation": [0.0, 0.0, 0.0, 0.1]},
            {"bones": {"leftUpperArm": [1, 0, 0]}, "rootRotation": q90},
            {"bones": {"leftUpperArm": [1, 0, 0]}, "rootRotation": q90},
        ]
        np.testing.assert_allclose(
            _smooth_frames(f_unit)[1]["rootRotation"],
            _smooth_frames(f_scaled)[1]["rootRotation"],
            atol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
