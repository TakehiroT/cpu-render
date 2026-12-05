"""スコアIRのstrict境界と内容アドレス。"""

import copy
import unittest
from pathlib import Path
from score import digest, load, validate

ROOT = Path(__file__).resolve().parents[1]


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.doc = load(ROOT / "examples/score/eight-beats.json")

    def test_hash_is_semantic_and_changes_with_move(self):
        reordered = dict(reversed(list(self.doc.items())))
        self.assertEqual(digest(self.doc), digest(reordered))
        changed = copy.deepcopy(self.doc)
        changed["sections"][0]["moves"][0]["intensity"] = 0.2
        self.assertNotEqual(digest(self.doc), digest(changed))

    def test_strict_ranges_and_references(self):
        for where, key, value in [
            ("root", "extra", 1),
            ("move", "extra", 1),
            ("move", "move", "purchased_clip"),
            ("move", "startBeat", -1),
            ("move", "endBeat", 9),
            ("move", "upperPose", "absent"),
            ("move", "intensity", True),
            ("move", "intensity", float("nan")),
        ]:
            with self.subTest(key=key, value=value):
                doc = copy.deepcopy(self.doc)
                target = doc if where == "root" else doc["sections"][0]["moves"][0]
                target[key] = value
                with self.assertRaises((ValueError, TypeError)):
                    validate(doc)

    def test_overlap_and_duplicate_sections(self):
        doc = copy.deepcopy(self.doc)
        doc["sections"][0]["moves"][1]["startBeat"] = 3
        with self.assertRaises(ValueError):
            validate(doc)
        doc = copy.deepcopy(self.doc)
        doc["durationBeats"] = 16
        another = copy.deepcopy(doc["sections"][0])
        another["startBeat"], another["endBeat"] = 8, 16
        doc["sections"].append(another)
        with self.assertRaises(ValueError):
            validate(doc)


class CompilerTests(unittest.TestCase):
    def setUp(self):
        import test_choreography as fixture

        self.fixture = fixture.ChoreographyTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.folder
        doc = load(ROOT / "examples/score/eight-beats.json")
        doc["durationBeats"] = 2
        doc["sections"][0]["endBeat"] = 2
        doc["sections"][0]["moves"] = [
            {"move": "step_touch", "startBeat": 0, "endBeat": 2}
        ]
        self.score = self.root / "score.json"
        self.score.write_text(__import__("json").dumps(doc))

    def test_actual_bake_repeat_and_random_access(self):
        import hashlib
        import numpy as np
        from scene import Scene
        from score_compile import compile_score, physical_gate

        result = compile_score(
            self.score, self.fixture.path, "dancer", self.root / "compiled", bake=True
        )
        scene = Scene(Path(result["scene"]))
        motion = scene.choreos["dancer"]
        motion.load()
        original = motion.path.read_bytes()
        motion.path.unlink()
        motion.data = None
        motion.bake()
        self.assertEqual(
            hashlib.sha256(original).digest(),
            hashlib.sha256(motion.path.read_bytes()).digest(),
        )
        expected = [motion.digest(f) for f in range(scene.frames)]
        for f in [23, 0, 12, 3, 21, 1]:
            self.assertEqual(motion.digest(f), expected[f])
        self.assertTrue(np.isfinite(motion.data).all())
        gate = physical_gate(scene)
        self.assertTrue(gate["ok"], gate)
        self.assertLess(gate["metrics"]["maxFootDriftMetres"], 0.015)

    def test_all_moves_tempos_and_mirror_stay_finite(self):
        import numpy as np
        from choreography import Skeleton
        from gltf import Model
        from move_library import MOVES, evaluate

        sk = Skeleton(Model(self.root / "actor.glb"))
        self.assertTrue(30 <= len(MOVES) <= 50)
        for name in MOVES:
            for beats in [2, 4, 8]:
                for mirror in [False, True]:
                    for p in [0, 0.25, 0.5, 0.75, 1]:
                        pose = evaluate(sk, {"move": name, "mirror": mirror}, p, beats)
                        self.assertTrue(
                            np.isfinite(list(pose.values())).all(),
                            (name, beats, mirror, p),
                        )
        a = evaluate(sk, {"move": "weight_shift"}, 0.2, 4)
        b = evaluate(sk, {"move": "weight_shift", "mirror": True}, 0.2, 4)
        hips = sk.bones["hips"]
        self.assertAlmostEqual(a[hips][0, 3], -b[hips][0, 3])

    def test_mirrored_upper_pose_compiles_in_humanoid_basis(self):
        import json
        from score_compile import compile_score

        doc = load(self.score)
        doc["sections"][0]["moves"][0].update(upperPose="hand_on_heart", mirror=True)
        self.score.write_text(json.dumps(doc))
        info = compile_score(
            self.score, self.fixture.path, "dancer", self.root / "upper", bake=True
        )
        dance = json.loads(Path(info["choreography"]).read_text())
        self.assertIn("score-mirror-hand_on_heart", dance["poseFiles"])
        pose = json.loads(
            (
                self.root / "upper" / dance["poseFiles"]["score-mirror-hand_on_heart"]
            ).read_text()
        )
        self.assertIn("chest", pose)

    def test_external_grid_offsets(self):
        from score_compile import music_grid, beat_time
        import json

        (self.root / "beats.json").write_text(json.dumps({"beats": [0, 0.4, 1, 1.8]}))
        doc = load(self.score)
        doc["music"]["beatsFile"] = "beats.json"
        grid = music_grid(doc, self.score, 30, 0.1)
        self.assertAlmostEqual(float(beat_time(grid, 1.5)), 0.6)


class DraftTests(unittest.TestCase):
    def setUp(self):
        import test_choreography as fixture
        import json

        self.fixture = fixture.ChoreographyTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.folder
        scene = json.loads(self.fixture.path.read_text())
        scene["frames"] = 192
        scene["nodes"]["dancer"].pop("choreo")
        self.fixture.path.write_text(json.dumps(scene))
        self.lyrics = self.root / "lyrics.json"
        self.lyrics.write_text(
            json.dumps(
                {
                    "version": 1,
                    "cues": [{"start": "0s", "end": "6s", "text": "きみに届ける歌"}],
                }
            )
        )

    def test_deterministic_mock_uses_lyrics_and_diverse_styles(self):
        from score_draft import mock_scores

        a = mock_scores(self.fixture.path, self.lyrics, 4, 57)
        self.assertEqual(a, mock_scores(self.fixture.path, self.lyrics, 4, 57))
        self.assertNotEqual(a, mock_scores(self.fixture.path, self.lyrics, 4, 58))
        self.assertEqual(len({s["title"] for s in a}), 4)
        self.assertTrue(
            all(
                any(
                    m["move"] == "camera_point"
                    for sec in s["sections"]
                    for m in sec["moves"]
                )
                for s in a
            )
        )
        for score in a:
            validate(score)

    def test_external_response_invalid_schema_is_logged_and_excluded(self):
        import json
        from types import SimpleNamespace
        from score_draft import draft, mock_scores

        scores = mock_scores(self.fixture.path, self.lyrics, 2, 57)
        scores[0]["unexpected"] = True
        response = self.root / "response.json"
        response.write_text(json.dumps(scores))
        args = SimpleNamespace(
            scene=self.fixture.path,
            lyrics=self.lyrics,
            node="dancer",
            out_dir=self.root / "takes",
            count=2,
            seed=57,
            responses=response,
            prompt_out=None,
            render=False,
        )
        result = draft(args)
        self.assertEqual(result["accepted"], 1)
        self.assertEqual(result["rejected"], 1)
        manifest = json.loads((args.out_dir / "manifest.json").read_text())
        self.assertEqual(manifest["generator"], "external-llm-file")
        self.assertTrue(manifest["candidates"][0]["physicalGate"]["ok"])
        from take_tournament import load_candidate

        identifier = manifest["candidates"][0]["id"]
        load_candidate(args.out_dir / "manifest.json", identifier)
        selected = args.out_dir / manifest["candidates"][0]["scoreFile"]
        selected.write_text(selected.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "スコアのハッシュ"):
            load_candidate(args.out_dir / "manifest.json", identifier)
        self.assertIn("Additional properties", manifest["rejected"][0]["reason"])


class CatalogGateTests(unittest.TestCase):
    def test_all_vocabulary_passes_master_check_physics_at_three_tempos(self):
        import test_choreography as fixture
        import json
        from move_library import MOVES
        from scene import Scene
        from score_compile import physical_gate

        f = fixture.ChoreographyTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        for bpm in [90, 120, 160]:
            for mirror in [False, True]:
                scene = json.loads(f.path.read_text())
                scene["frames"] = round(len(MOVES) * 4 * 60 / bpm * scene["fps"])
                scene["timeline"]["tempo"] = {"bpm": bpm}
                f.path.write_text(json.dumps(scene))
                doc = {
                    "version": 1,
                    "sources": {},
                    "base": [],
                    "footLock": {"floor": 0, "height": 0.055, "maxSpeed": 0.35},
                }
                for j, name in enumerate(MOVES):
                    doc["sources"][name] = {
                        "authored": {"move": name, "intensity": 0.7, "mirror": mirror},
                        "beats": 4,
                    }
                    doc["base"].append(
                        {
                            "source": name,
                            "start": round(j * 4 * 60 / bpm * scene["fps"]),
                            "end": round((j + 1) * 4 * 60 / bpm * scene["fps"]),
                        }
                    )
                (f.folder / "dance.json").write_text(json.dumps(doc))
                s = Scene(f.path, bakes=f.folder / f"bakes-{bpm}-{mirror}")
                s.choreos["dancer"].bake()
                gate = physical_gate(s)
                self.assertTrue(gate["ok"], (bpm, mirror, gate))

    def test_collision_proxy_detects_wrist_inside_torso(self):
        from types import SimpleNamespace
        import numpy as np
        from score_quality import body_collisions

        sk = SimpleNamespace(bones={"hips": 0, "chest": 1, "leftHand": 2})
        world = {i: np.eye(4) for i in range(3)}
        world[1][1, 3] = 0.4
        world[2][:3, 3] = [0, 0.2, 0]
        self.assertEqual(body_collisions(sk, world), ["left"])
        world[2][0, 3] = 0.3
        self.assertEqual(body_collisions(sk, world), [])


class HumanoidAxisTests(unittest.TestCase):
    def test_reoriented_bone_axes_preserve_authored_joint_positions(self):
        import numpy as np
        from types import SimpleNamespace
        from test_choreography import RIG
        from choreography import Skeleton
        from move_library import evaluate
        from motion import axis_rotation

        rig = RIG + [
            (side + part, parent, xyz)
            for side, sign in [("left", 1), ("right", -1)]
            for part, parent, xyz in [
                ("UpperArm", "chest", (sign * 0.18, 0.12, 0)),
                ("LowerArm", side + "UpperArm", (sign * 0.24, 0, 0)),
                ("Hand", side + "LowerArm", (sign * 0.22, 0, 0)),
            ]
        ]
        docs = []
        for altered in [False, True]:
            nodes = []
            bones = {}
            world = {}
            for i, (name, parent, xyz) in enumerate(rig):
                original = np.eye(4)
                original[:3, 3] = xyz
                original = (
                    original
                    if parent is None
                    else docs[0].world[bones[parent]["node"]] @ original
                    if altered
                    else world[bones[parent]["node"]] @ original
                )
                if altered:
                    original = docs[0].world[i].copy()
                    original[:3, :3] = axis_rotation("X", 0.37 * i) @ axis_rotation(
                        "Z", 0.21 * i
                    )
                local = (
                    original
                    if parent is None
                    else np.linalg.solve(world[bones[parent]["node"]], original)
                )
                if parent:
                    nodes[bones[parent]["node"]].setdefault("children", []).append(i)
                nodes.append({"matrix": local.T.reshape(-1).tolist()})
                bones[name] = {"node": i}
                world[i] = original
            docs.append(
                SimpleNamespace(
                    doc={
                        "nodes": nodes,
                        "extensions": {"VRMC_vrm": {"humanoid": {"humanBones": bones}}},
                    },
                    world=world,
                )
            )
        one, two = map(Skeleton, docs)
        for name in ["idle", "power_v", "heart_offer", "camera_point"]:
            for p in [0, 0.2, 0.5, 0.8, 1]:
                a = evaluate(one, {"move": name}, p, 4)
                b = evaluate(two, {"move": name}, p, 4)
                for i in one.order:
                    np.testing.assert_allclose(a[i][:3, 3], b[i][:3, 3], atol=1e-12)
        neutral = evaluate(one, {"move": "idle"}, 0, 4)
        raised = evaluate(one, {"move": "power_v"}, 0.5, 4)
        for side in ["left", "right"]:
            arm, hand = (one.bones[side + k] for k in ["UpperArm", "Hand"])
            self.assertLess(neutral[hand][1, 3] - neutral[arm][1, 3], -0.3)
            self.assertGreater(raised[hand][1, 3] - raised[arm][1, 3], 0.1)


class GestureContinuityTests(unittest.TestCase):
    def test_head_and_chest_gestures_keep_elbow_velocity_below_gate(self):
        import numpy as np
        from unittest.mock import patch
        import test_choreography as fixture
        from choreography import Skeleton
        from gltf import Model
        from move_library import evaluate
        from motion import rotation_basis

        rig = fixture.RIG + [
            (side + part, parent, xyz)
            for side, sign in [("left", 1), ("right", -1)]
            for part, parent, xyz in [
                ("UpperArm", "chest", (sign * 0.18, 0.12, 0)),
                ("LowerArm", side + "UpperArm", (sign * 0.24, 0, 0)),
                ("Hand", side + "LowerArm", (sign * 0.22, 0, 0)),
            ]
        ]
        f = fixture.ChoreographyTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        with patch.object(fixture, "RIG", rig):
            fixture.write_motion_model(f.folder / "arms.glb", 0)
        sk = Skeleton(Model(f.folder / "arms.glb"))
        for name in [
            "listen_headphones",
            "peace_sign",
            "heart_offer",
            "mic_sing",
            "salute",
        ]:
            for strength in [0.35, 0.7, 1.0]:
                prior = None
                highest = 0.0
                for frame in range(71):
                    w = evaluate(
                        sk, {"move": name, "intensity": strength}, frame / 70, 4
                    )
                    current = np.array(
                        [rotation_basis(sk.local(w, i)) for i in sk.joints]
                    )
                    if prior is not None:
                        delta = np.einsum(
                            "nij,njk->nik", prior.transpose(0, 2, 1), current
                        )
                        velocity = (
                            np.degrees(
                                np.arccos(
                                    np.clip(
                                        (np.trace(delta, axis1=1, axis2=2) - 1) / 2,
                                        -1,
                                        1,
                                    )
                                )
                            )
                            * 30
                        )
                        highest = max(highest, float(np.max(velocity)))
                    prior = current
                self.assertLess(highest, 1200, (name, strength, highest))
