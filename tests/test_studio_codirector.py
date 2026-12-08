"""Phase 7 AI Co-Director (studio_qa.py) の包括的ユニットテスト。"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from aesthetic_critic import FEATURE_NAMES, predict_critic_bonus_from_weights  # noqa: E402
from post import PostStack  # noqa: E402
from scene import Scene  # noqa: E402
from scene_io import SceneError, scene_validator  # noqa: E402
from studio_edit import History  # noqa: E402
from studio_qa import (  # noqa: E402
    TRACK_NAMES,
    TakeTray,
    append_decision,
    apply_rfc6902_patch,
    build_partial_merge_patch,
    build_qa_fix_patch,
    calibrate_preferences,
    compute_doc_hash,
    compute_qa_heatmap,
    generate_take_candidates,
    load_decisions,
    validate_scene_doc,
)
from timeline import BeatGrid  # noqa: E402


def _make_base_scene(
    *,
    frames: int = 300,
    fps: int = 30,
    resolution: list[int] | None = None,
) -> dict:
    return {
        "version": 1,
        "frames": frames,
        "fps": fps,
        "resolution": resolution or [64, 48],
        "light": {
            "direction": [0.3, -1.0, -0.4],
            "diffuse": 0.65,
            "ambient": 0.3,
        },
        "nodes": {
            "hero": {
                "shape": "sphere",
                "translation": [0.0, 1.0, 0.0],
            }
        },
        "cameras": {
            "cam_front": {
                "eye": [0.0, 1.4, 3.0],
                "target": [0.0, 1.0, 0.0],
                "fov": 40.0,
                "near": 0.05,
                "far": 80.0,
            },
            "cam_back": {
                "eye": [0.1, 1.4, -3.0],
                "target": [0.0, 1.0, 0.0],
                "fov": 42.0,
            },
            "cam_side": {
                "eye": [2.2, 1.3, 2.0],
                "target": [0.0, 1.0, 0.0],
                "fov": 38.0,
            },
        },
        "shots": [
            {"start": 0, "camera": "cam_front", "intent": "full_body"},
            {"start": 180, "camera": "cam_back", "intent": "bust"},
            {"start": 186, "camera": "cam_side", "intent": "face"},
        ],
    }


def _assert_schema_valid(tc: unittest.TestCase, doc: dict) -> None:
    errs = list(scene_validator().iter_errors(doc))
    tc.assertEqual(errs, [], f"scene.schema.json 違反: {errs[:1]}")


class TestTimelineQAHeatmapAndFixes(unittest.TestCase):
    def test_analytical_checks_detect_long_micro_and_angle_jump_deterministically(self):
        doc = _make_base_scene(frames=300, fps=30)
        # shot 0: 0..179 (6.0s -> longShot)
        # shot 1: 180..185 (0.2s -> microCut, plus ~178 deg jump from cam_front to cam_back -> angleJump)
        # shot 2: 186..299 (3.8s -> ok, plus ~130 deg jump from cam_back to cam_side -> angleJump)
        r1 = compute_qa_heatmap(doc, include_render_checks=False)
        r2 = compute_qa_heatmap(doc, include_render_checks=False)

        self.assertEqual(r1, r2)
        self.assertFalse(r1["ok"])
        self.assertEqual(r1["frames"], 300)
        self.assertEqual(len(r1["buckets"]), 60)

        kinds = [it["kind"] for it in r1["issues"]]
        self.assertIn("longShot", kinds)
        self.assertIn("microCut", kinds)
        self.assertIn("angleJump", kinds)
        for it in r1["issues"]:
            self.assertTrue(it["id"].startswith("qa_"))
            self.assertIn(it["severity"], {"warn", "error"})
            self.assertTrue(it["fixable"])

    def test_long_shot_with_camera_motion_is_not_flagged_monotonous(self):
        doc = _make_base_scene(frames=240, fps=30)
        doc["cameras"]["cam_front"]["motion"] = {
            "kind": "orbit",
            "degrees": 25.0,
        }
        doc["shots"] = [{"start": 0, "camera": "cam_front"}]
        res = compute_qa_heatmap(doc, include_render_checks=False)
        self.assertTrue(res["ok"])
        self.assertEqual(res["issues"], [])

    def test_sampled_render_checks_on_scene_and_temporal_flicker(self):
        doc = _make_base_scene(frames=60, fps=30, resolution=[32, 24])
        doc["shots"] = [
            {"start": 0, "camera": "cam_front"},
            {"start": 30, "camera": "cam_side"},
        ]
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "scene.json"
            sp.write_text(json.dumps(doc), encoding="utf-8")
            sc = Scene(sp)

            # 1. shot_quality の検出結果 (faceClipped / darkFace / whiteOut) がヒートマップへ反映されること
            def fake_measure(_scene, frame_idx):
                if frame_idx == 0:
                    return {
                        "frame": 0,
                        "camera": "cam_front",
                        "whiteFraction": 0.0,
                        "faces": [],
                        "findings": [{"code": "faceClipped", "node": "hero"}],
                    }
                if frame_idx == 20:
                    return {
                        "frame": 20,
                        "camera": "cam_front",
                        "whiteFraction": 0.0,
                        "faces": [],
                        "findings": [{"code": "faceUnderexposed", "node": "hero"}],
                    }
                return {
                    "frame": frame_idx,
                    "camera": "cam_side",
                    "whiteFraction": 0.22,
                    "faces": [],
                    "findings": [{"code": "highlightClipping", "node": None}],
                }

            class _FakeFrame:
                def __init__(self, _scene, frame_idx):
                    val = 245 if frame_idx == 20 else 60
                    self.rgb = np.full((24, 32, 3), val, dtype=np.uint8)

            with (
                mock.patch("studio_qa.measure_shot_quality", side_effect=fake_measure),
                mock.patch("studio_qa.Frame", _FakeFrame),
            ):
                hm = compute_qa_heatmap(sc, sample_step=20)
            self.assertEqual(hm["sampledFrames"], [0, 20, 40])
            self.assertEqual(hm["frames"], 60)
            found_kinds = {it["kind"] for it in hm["issues"]}
            self.assertEqual(found_kinds, {"faceClipped", "darkFace", "whiteOut"})

            # 2. LuminanceMeter の時間方向フリッカー検出が同一ショット内で発火すること
            def clean_measure(_scene, frame_idx):
                return {
                    "frame": frame_idx,
                    "camera": "cam_front",
                    "whiteFraction": 0.0,
                    "faces": [],
                    "findings": [],
                }

            class _FlickerFrame:
                def __init__(self, _scene, frame_idx):
                    # フレーム 10 で急激に暗→明へ明滅させる (delta > 0.3)
                    val = 250 if frame_idx == 10 else 20
                    self.rgb = np.full((24, 32, 3), val, dtype=np.uint8)

            with (
                mock.patch("studio_qa.measure_shot_quality", side_effect=clean_measure),
                mock.patch("studio_qa.Frame", _FlickerFrame),
            ):
                hm_flicker = compute_qa_heatmap(sc, sample_step=10)
            flicker_issues = [
                it for it in hm_flicker["issues"]
                if it["kind"] == "whiteOut" and it.get("metrics", {}).get("source") == "temporal_quality"
            ]
            self.assertTrue(flicker_issues)

            # 3. libraster.so がビルド済みの環境では実描画パスも検証する
            if (REPO / "libraster.so").is_file():
                real_hm = compute_qa_heatmap(sc, sample_step=20)
                self.assertEqual(real_hm["sampledFrames"], [0, 20, 40])

    def test_all_fix_patches_validate_against_schema_and_resolve_issues(self):
        doc = _make_base_scene(frames=300, fps=30)
        hm = compute_qa_heatmap(doc, include_render_checks=False)

        # 1. longShot -> split_shot
        long_issue = next(it for it in hm["issues"] if it["kind"] == "longShot")
        fix_long = build_qa_fix_patch(None, doc, long_issue)
        self.assertTrue(fix_long["ok"])
        patched_long = apply_rfc6902_patch(doc, fix_long["patch"])
        _assert_schema_valid(self, patched_long)
        self.assertEqual(len(patched_long["shots"]), len(doc["shots"]) + 1)
        hm_after_long = compute_qa_heatmap(patched_long, include_render_checks=False)
        self.assertNotIn("longShot", [it["kind"] for it in hm_after_long["issues"]])

        # 2. microCut -> extend_shot
        micro_issue = next(it for it in hm["issues"] if it["kind"] == "microCut")
        fix_micro = build_qa_fix_patch(None, doc, micro_issue)
        self.assertTrue(fix_micro["ok"])
        patched_micro = apply_rfc6902_patch(doc, fix_micro["patch"])
        _assert_schema_valid(self, patched_micro)
        hm_after_micro = compute_qa_heatmap(patched_micro, include_render_checks=False)
        self.assertNotIn("microCut", [it["kind"] for it in hm_after_micro["issues"]])

        # 3. angleJump -> smooth_angle
        jump_issue = next(it for it in hm["issues"] if it["kind"] == "angleJump" and it["shotIndex"] == 1)
        fix_jump = build_qa_fix_patch(None, doc, jump_issue)
        self.assertTrue(fix_jump["ok"])
        patched_jump = apply_rfc6902_patch(doc, fix_jump["patch"])
        _assert_schema_valid(self, patched_jump)
        hm_after_jump = compute_qa_heatmap(patched_jump, include_render_checks=False)
        jump_on_1 = [it for it in hm_after_jump["issues"] if it["kind"] == "angleJump" and it["shotIndex"] == 1]
        self.assertEqual(jump_on_1, [])

        # 4. faceClipped -> reframe_face (also verify studio_edit.History compatibility)
        face_issue = {
            "id": "qa_face_01",
            "kind": "faceClipped",
            "severity": "error",
            "startFrame": 10,
            "endFrame": 20,
            "shotIndex": 0,
            "camera": "cam_front",
            "message": "face clipped",
            "fixable": True,
            "fixKind": "reframe_face",
        }
        fix_face = build_qa_fix_patch(None, doc, face_issue)
        self.assertTrue(fix_face["ok"])
        patched_face = apply_rfc6902_patch(doc, fix_face["patch"])
        _assert_schema_valid(self, patched_face)
        self.assertGreater(patched_face["cameras"]["cam_front"]["fov"], doc["cameras"]["cam_front"]["fov"])
        hist = History(json.dumps(doc).encode("utf-8"))
        cand = hist.candidate(fix_face["patch"], BeatGrid({}, 30))
        _assert_schema_valid(self, cand)

        # 5. darkFace -> lift_face_light (also verify studio_edit.History compatibility)
        dark_issue = {
            "id": "qa_dark_01",
            "kind": "darkFace",
            "severity": "warn",
            "startFrame": 10,
            "endFrame": 20,
            "shotIndex": 0,
            "camera": "cam_front",
            "message": "dark face",
            "fixable": True,
            "fixKind": "lift_face_light",
        }
        fix_dark = build_qa_fix_patch(None, doc, dark_issue)
        self.assertTrue(fix_dark["ok"])
        patched_dark = apply_rfc6902_patch(doc, fix_dark["patch"])
        _assert_schema_valid(self, patched_dark)
        self.assertGreater(patched_dark["light"]["ambient"], doc["light"]["ambient"])
        self.assertTrue(patched_dark["autoRim"]["enabled"])
        cand_dark = hist.candidate(fix_dark["patch"], BeatGrid({}, 30))
        _assert_schema_valid(self, cand_dark)

        # 6. whiteOut -> trim_exposure (with existing post tone + bloom)
        doc_with_post = copy.deepcopy(doc)
        doc_with_post["post"] = [
            {"op": "tone", "ev": 0.4, "curve": "neutral"},
            {"op": "bloom", "radius": 0.2, "strength": 0.5},
        ]
        white_issue = {
            "id": "qa_white_01",
            "kind": "whiteOut",
            "severity": "warn",
            "startFrame": 10,
            "endFrame": 20,
            "shotIndex": 0,
            "camera": "cam_front",
            "message": "white out",
            "fixable": True,
            "fixKind": "trim_exposure",
        }
        fix_white = build_qa_fix_patch(None, doc_with_post, white_issue)
        self.assertTrue(fix_white["ok"])
        patched_white = apply_rfc6902_patch(doc_with_post, fix_white["patch"])
        _assert_schema_valid(self, patched_white)
        self.assertLess(patched_white["post"][0]["ev"], 0.4)
        self.assertLess(patched_white["post"][1]["strength"], 0.5)

        # Non-fixable issue returns ok=False
        non_fix = build_qa_fix_patch(None, doc, {"id": "qa_nf", "kind": "info", "fixable": False, "fixKind": None})
        self.assertFalse(non_fix["ok"])
        self.assertEqual(non_fix["patch"], [])

    def test_post_dither_remains_last_stage_in_whiteout_fix_and_take_candidates(self):
        doc = _make_base_scene(frames=240, fps=30)
        doc["post"] = [
            {"op": "resolve", "mode": "karis"},
            {"op": "dither", "seed": 7},
        ]
        # 1. whiteOut fix inserts tone before trailing dither and passes PostStack validation
        white_issue = {
            "id": "qa_white_dither",
            "kind": "whiteOut",
            "severity": "warn",
            "startFrame": 0,
            "endFrame": 30,
            "shotIndex": 0,
            "camera": "cam_front",
            "message": "white out",
            "fixable": True,
            "fixKind": "trim_exposure",
        }
        fix = build_qa_fix_patch(None, doc, white_issue)
        self.assertTrue(fix["ok"])
        patched = apply_rfc6902_patch(doc, fix["patch"])
        _assert_schema_valid(self, patched)
        self.assertEqual(patched["post"][0]["op"], "resolve")
        self.assertEqual(patched["post"][-1]["op"], "dither")
        stack = PostStack(patched["post"], object())
        self.assertTrue(stack.dither)
        self.assertTrue(stack.karis)

        # 2. generate_take_candidates inserts tone/bloom before trailing dither and passes PostStack
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "scene.json"
            sp.write_text(json.dumps(doc), encoding="utf-8")
            base_hash = compute_doc_hash(doc)
            takes = generate_take_candidates(sp, doc, count=2, seed=3, created_at="2026-12-08T00:00:00Z")
            for t in takes:
                merged = build_partial_merge_patch(t, base_hash)
                self.assertTrue(merged["ok"])
                cand_doc = apply_rfc6902_patch(doc, merged["patch"])
                _assert_schema_valid(self, cand_doc)
                self.assertEqual(cand_doc["post"][0]["op"], "resolve")
                self.assertEqual(cand_doc["post"][-1]["op"], "dither")
                st = PostStack(cand_doc["post"], object())
                self.assertTrue(st.dither)


class TestTakeTrayAndPartialMerge(unittest.TestCase):
    def test_generate_takes_partial_merge_stale_base_and_persistence(self):
        doc = _make_base_scene(frames=240, fps=30)
        base_hash = compute_doc_hash(doc)
        with tempfile.TemporaryDirectory() as td:
            scene_path = Path(td) / "scene.json"
            scene_path.write_text(json.dumps(doc), encoding="utf-8")

            takes_a = generate_take_candidates(
                scene_path,
                doc,
                count=3,
                seed=7,
                locked_shots=(0,),
                created_at="2026-12-08T00:00:00Z",
            )
            takes_b = generate_take_candidates(
                scene_path,
                doc,
                count=3,
                seed=7,
                locked_shots=(0,),
                created_at="2026-12-08T00:00:00Z",
            )
            # 決定論一致
            self.assertEqual(takes_a, takes_b)
            self.assertEqual(len(takes_a), 3)

            # フルシーンコピーを持たず、4トラックのパッチのみ格納されていること
            for t in takes_a:
                self.assertEqual(t["baseHash"], base_hash)
                self.assertEqual(set(t["tracks"].keys()), set(TRACK_NAMES))
                for forbidden in ("nodes", "frames", "resolution", "document", "scene"):
                    self.assertNotIn(forbidden, t)

            # TakeTray の原子的永続化と再読込
            tray = TakeTray.for_scene(scene_path)
            for t in takes_a:
                tray.add(t)
            self.assertTrue((Path(td) / ".cpu-render" / "takes.json").is_file())
            reloaded = TakeTray.for_scene(scene_path)
            self.assertEqual(len(reloaded.list_takes()), 3)
            self.assertEqual(reloaded.get(takes_a[0]["id"]), takes_a[0])

            # フルシーンをテイクとして入れようとすると拒否されること
            bad_take = copy.deepcopy(takes_a[0])
            bad_take["nodes"] = doc["nodes"]
            with self.assertRaises(SceneError):
                tray.add(bad_take)

            # トラック選択的部分マージ: look のみ適用 -> cameras / shots / post は不変
            pick = takes_a[0]
            look_merge = build_partial_merge_patch(pick, base_hash, layers=("look",))
            self.assertTrue(look_merge["ok"])
            self.assertFalse(look_merge["needsRebase"])
            self.assertEqual(look_merge["layers"], ["look"])
            doc_look_only = apply_rfc6902_patch(doc, look_merge["patch"])
            _assert_schema_valid(self, doc_look_only)
            self.assertEqual(doc_look_only["cameras"], doc["cameras"])
            self.assertEqual(doc_look_only["shots"], doc["shots"])
            self.assertNotEqual(doc_look_only.get("autoRim"), doc.get("autoRim"))

            # トラック選択的部分マージ: camera + shots のみ適用 -> light / autoRim / post は不変
            cam_merge = build_partial_merge_patch(pick, base_hash, layers=("shots", "camera"))
            self.assertTrue(cam_merge["ok"])
            # 適用順が camera -> shots に正規化されること
            self.assertEqual(cam_merge["layers"], ["camera", "shots"])
            doc_cam_only = apply_rfc6902_patch(doc, cam_merge["patch"])
            _assert_schema_valid(self, doc_cam_only)
            self.assertEqual(doc_cam_only["light"], doc["light"])
            self.assertEqual(doc_cam_only.get("autoRim"), doc.get("autoRim"))
            self.assertEqual(doc_cam_only.get("post"), doc.get("post"))
            # ロックしたショット0は先頭カメラ cam_front を維持
            self.assertEqual(doc_cam_only["shots"][0]["camera"], "cam_front")

            # 全トラック適用もスキーマ適合
            full_merge = build_partial_merge_patch(pick, base_hash)
            self.assertTrue(full_merge["ok"])
            doc_full = apply_rfc6902_patch(doc, full_merge["patch"])
            _assert_schema_valid(self, doc_full)

            # Stale baseHash 検出: ベース変更時は needsRebase=True で空パッチを返し破壊しない
            modified_doc = copy.deepcopy(doc)
            modified_doc["light"]["ambient"] = 0.45
            stale_hash = compute_doc_hash(modified_doc)
            stale_res = build_partial_merge_patch(pick, stale_hash, layers=("camera", "look"))
            self.assertFalse(stale_res["ok"])
            self.assertTrue(stale_res["needsRebase"])
            self.assertEqual(stale_res["patch"], [])
            self.assertEqual(stale_res["opCount"], 0)

            # 削除とクリア
            self.assertTrue(tray.remove(takes_a[0]["id"]))
            self.assertEqual(len(tray.list_takes()), 2)
            tray.clear()
            self.assertEqual(tray.list_takes(), [])


class TestBradleyTerryPreferenceCalibration(unittest.TestCase):
    def test_missing_and_malformed_decisions_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / ".cpu-render" / "decisions.jsonl"
            self.assertEqual(load_decisions(missing), [])
            empty_cal = calibrate_preferences(missing)
            self.assertEqual(empty_cal["count"], 0)
            self.assertEqual(empty_cal["acceptRate"], 0.0)
            self.assertFalse(empty_cal["fitted"])
            self.assertEqual(empty_cal["weights"], [0.0] * len(FEATURE_NAMES))

            # 不正行が混ざっても安全にスキップする
            missing.parent.mkdir(parents=True, exist_ok=True)
            missing.write_text(
                "\nnot-json\n{\"kind\": \"orphan\"}\n"
                "{\"kind\": \"qa_fix:longShot\", \"action\": \"accept\"}\n",
                encoding="utf-8",
            )
            recs = load_decisions(missing)
            self.assertEqual(len(recs), 1)
            self.assertTrue(recs[0]["accepted"])

    def test_phase4_decisions_jsonl_proposal_kind_schema(self):
        with tempfile.TemporaryDirectory() as td:
            dpath = Path(td) / ".cpu-render" / "decisions.jsonl"
            dpath.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                {
                    "timestamp": "2026-12-08T09:10:00Z",
                    "generation": 1,
                    "proposalKind": "director_draft",
                    "title": "Auto-Director v2",
                    "decision": "accept",
                },
                {
                    "timestamp": "2026-12-08T09:11:00Z",
                    "generation": 2,
                    "proposalKind": "director_draft",
                    "title": "Auto-Director v2",
                    "decision": "accept",
                },
                {
                    "timestamp": "2026-12-08T09:12:00Z",
                    "generation": 3,
                    "proposalKind": "look_preset",
                    "title": "Sunset Warm",
                    "decision": "reject",
                },
            ]
            dpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            recs = load_decisions(dpath)
            self.assertEqual(len(recs), 3)
            self.assertEqual([r["kind"] for r in recs], ["director_draft", "director_draft", "look_preset"])

            cal = calibrate_preferences(dpath)
            self.assertEqual(cal["count"], 3)
            self.assertAlmostEqual(cal["acceptRate"], 2 / 3, places=4)
            self.assertIn("director_draft", cal["preferredKinds"])
            self.assertNotIn("look_preset", cal["preferredKinds"])
            self.assertNotIn("general", cal["kindStats"])

    def test_bradley_terry_calibration_and_take_scoring_integration(self):
        with tempfile.TemporaryDirectory() as td:
            dpath = Path(td) / ".cpu-render" / "decisions.jsonl"
            # ユーザーが「暖色・寄り・左アングル (intimate_warm 系)」を複数回採用し、
            # 「引き・右アングル (energetic_neon 系)」を却下した履歴を模擬
            warm_params = {
                "yawDegrees": -20.0,
                "distance": 0.85,
                "elevation": 0.06,
                "lightGain": 1.18,
                "lightYawDegrees": -18.0,
                "motionOffsetFrames": 0.0,
            }
            neon_params = {
                "yawDegrees": 26.0,
                "distance": 1.15,
                "elevation": -0.08,
                "lightGain": 0.82,
                "lightYawDegrees": 24.0,
                "motionOffsetFrames": 0.0,
            }
            for _ in range(4):
                append_decision(
                    dpath,
                    {
                        "kind": "take:intimate_warm",
                        "action": "accept",
                        "parameters": warm_params,
                        "comparedParameters": [neon_params],
                    },
                )
            for _ in range(2):
                append_decision(
                    dpath,
                    {
                        "kind": "take:energetic_neon",
                        "action": "reject",
                        "parameters": neon_params,
                        "comparedParameters": [warm_params],
                    },
                )

            cal1 = calibrate_preferences(dpath)
            cal2 = calibrate_preferences(dpath)
            self.assertEqual(cal1, cal2)
            self.assertTrue(cal1["fitted"])
            self.assertTrue(cal1["training"]["converged"])
            self.assertEqual(cal1["count"], 6)
            self.assertAlmostEqual(cal1["acceptRate"], 4 / 6, places=4)
            self.assertIn("take:intimate_warm", cal1["preferredKinds"])
            self.assertNotIn("take:energetic_neon", cal1["preferredKinds"])
            self.assertEqual(len(cal1["weights"]), len(FEATURE_NAMES))

            # 較正された重みが warm_params を neon_params より高く評価すること
            w_arr = np.asarray(cal1["weights"], dtype=np.float64)
            warm_bonus = predict_critic_bonus_from_weights(w_arr, warm_params, scale=0.6)
            neon_bonus = predict_critic_bonus_from_weights(w_arr, neon_params, scale=0.6)
            self.assertGreater(warm_bonus, neon_bonus)

            # generate_take_candidates が較正結果をスコアへ反映すること
            doc = _make_base_scene(frames=240, fps=30)
            scene_path = Path(td) / "scene.json"
            scene_path.write_text(json.dumps(doc), encoding="utf-8")
            takes_with_pref = generate_take_candidates(
                scene_path,
                doc,
                count=3,
                seed=0,
                decisions_path=dpath,
                created_at="2026-12-08T00:00:00Z",
            )
            by_kind = {t["kind"]: t for t in takes_with_pref}
            self.assertGreater(
                by_kind["take:intimate_warm"]["scoreBreakdown"]["preferenceBonus"],
                by_kind["take:energetic_neon"]["scoreBreakdown"]["preferenceBonus"],
            )


if __name__ == "__main__":
    unittest.main()
