"""Phase 6 studio_palette の回帰テスト（ダンス差し替え・ビート同期FX・音楽時間テンプレート）。"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scene_io import SceneError, scene_validator
from studio_edit import History
from studio_palette import (
    apply_rfc6902_patch,
    apply_section_template_patch,
    build_dance_swap_patch,
    build_fx_drop_patch,
    evaluate_dance_interval_qa,
    export_section_template,
    list_dance_candidates,
    list_fx_presets,
)
from timeline import BeatGrid, Channel, pointer
from volume import validate_volume


def _base_scene(
    *,
    bpm: float = 120.0,
    fps: int = 30,
    frames: int = 360,
    actor_name: str = "sophia",
    with_existing_tracks: bool = False,
) -> dict:
    doc = {
        "version": 1,
        "fps": fps,
        "frames": frames,
        "resolution": [1280, 720],
        "nodes": {
            actor_name: {
                "model": "sophia.vrm",
                "expressions": {"happy": 0.2},
            },
            "floor": {
                "shape": "plane",
                "scale": [10, 1, 10],
            },
        },
        "cameras": {
            "main": {"eye": [0.0, 1.35, 3.2], "target": [0.0, 1.1, 0.0], "fov": 42},
            "close": {"eye": [0.4, 1.45, 1.6], "target": [0.0, 1.3, 0.0], "fov": 35},
        },
        "shots": [
            {"start": 0, "camera": "main"},
            {"start": 60, "camera": "close", "intent": "face"},
            {"start": 120, "camera": "main", "intent": "full_body"},
        ],
        "post": [
            {"op": "tone", "ev": 0.0, "curve": "neutral"},
            {"op": "bloom", "radius": 0.35, "strength": 0.18},
        ],
        "timeline": {
            "tempo": {"bpm": bpm, "beatsPerBar": 4},
            "tracks": [],
        },
    }
    if with_existing_tracks:
        doc["timeline"]["tracks"].append(
            {
                "target": "/post/1/strength",
                "keys": [{"t": 0, "v": 0.18}, {"t": 60, "v": 0.28}],
            }
        )
    return doc


def _assert_valid_and_history_roundtrip(
    tc: unittest.TestCase, doc: dict, ops: list[dict]
) -> dict:
    """パッチ適用結果が scene_validator() と studio_edit.History を完全に通ることを検証する。"""
    source = json.dumps(doc, ensure_ascii=False, indent=2).encode("utf-8")
    history = History(source)
    patched = apply_rfc6902_patch(history.current, ops)

    errors = list(scene_validator().iter_errors(patched))
    tc.assertEqual(errors, [], f"Schema validation failed: {errors}")
    if "volume" in patched:
        validate_volume(patched["volume"])

    # Timeline ランタイム制約（ターゲット重複禁止・キー昇順・範囲チェック）も検証
    if "timeline" in patched:
        tempo = patched["timeline"].get("tempo") or {}
        grid = BeatGrid(tempo, patched["fps"])
        seen_paths: list[tuple] = []
        for trk in patched["timeline"].get("tracks") or []:
            path, base = pointer(patched, trk["target"])
            for p in seen_paths:
                tc.assertFalse(
                    path[: len(p)] == p or p[: len(path)] == path,
                    f"Duplicate/overlapping timeline track target: {trk['target']}",
                )
            seen_paths.append(path)
            Channel(base, trk, grid)

    # studio_edit.History への受け入れ・バイト保存・state 差分・Undo 往復検証
    history.accept(patched)
    saved_bytes = history.bytes()
    tc.assertEqual(json.loads(saved_bytes), patched)
    state = history.state()
    tc.assertTrue(state["dirty"])
    tc.assertEqual(state["undo"], 1)
    return patched


class DancePaletteTests(unittest.TestCase):
    def test_list_dance_candidates_moves_and_bank_clips(self):
        doc = _base_scene()
        doc["nodes"]["sophia"]["clips"] = [
            {"start": 0, "end": 180, "bvh": "clips/intro.bvh", "loop": True}
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "clips").mkdir()
            (root / "clips" / "chorus_turn.bvh").write_text("HIERARCHY\n", encoding="utf-8")
            (root / "motion_library.json").write_text(
                json.dumps(
                    {
                        "phrases": [
                            {
                                "id": "lock_groove",
                                "file": "clips/lock_groove.bvh",
                                "beats": 8,
                                "energy": 0.9,
                                "tags": ["dynamic"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            scene_path = root / "scene.json"

            all_cands = list_dance_candidates(doc, 60, 120, scene_path=scene_path)
            self.assertGreaterEqual(len(all_cands), 37)
            required_keys = {"id", "label", "energy", "style", "durationBeats", "description"}
            for c in all_cands[:10]:
                self.assertTrue(required_keys.issubset(c.keys()))
                self.assertGreaterEqual(c["energy"], 0.0)
                self.assertLessEqual(c["energy"], 1.0)

            ids = {c["id"] for c in all_cands}
            self.assertIn("move:chorus_open", ids)
            self.assertIn("clip:clips/intro.bvh", ids)
            self.assertIn("clip:clips/chorus_turn.bvh", ids)
            self.assertIn("clip:clips/lock_groove.bvh", ids)

            idol_only = list_dance_candidates(doc, 60, 120, style="idol", scene_path=scene_path)
            self.assertTrue(all(c["style"] == "idol" for c in idol_only))
            self.assertGreater(len(idol_only), 5)

    def test_dance_swap_splits_clips_and_preserves_post_continuity(self):
        doc = _base_scene()
        doc["nodes"]["sophia"]["clips"] = [
            {
                "start": 0,
                "end": 240,
                "gltf": "base_dance.glb",
                "offsetSeconds": 0.5,
                "speed": 1.0,
                "loop": True,
            }
        ]
        res = build_dance_swap_patch(
            None,
            doc,
            node="sophia",
            start_frame=60,
            end_frame=120,
            candidate_id="clip:chorus_phrase.bvh",
            blend_frames=8,
            anchor_converge=True,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["mode"], "clips_swap")
        self.assertTrue(res["preservedPostContinuity"])
        patched = _assert_valid_and_history_roundtrip(self, doc, res["patch"])

        clips = patched["nodes"]["sophia"]["clips"]
        self.assertEqual(len(clips), 3)
        self.assertEqual((clips[0]["start"], clips[0]["end"]), (0, 60))
        self.assertEqual((clips[1]["start"], clips[1]["end"], clips[1]["bvh"]), (60, 120, "chorus_phrase.bvh"))
        self.assertEqual((clips[2]["start"], clips[2]["end"]), (120, 240))
        # Post-interval continuity: offsetSeconds advanced by 120f / 30fps = +4.0s
        self.assertAlmostEqual(clips[2]["offsetSeconds"], 4.5, places=5)

    def test_dance_swap_protects_external_choreo_readonly(self):
        doc = _base_scene()
        doc["nodes"]["sophia"]["choreo"] = "main.choreo"
        choreo_content = {
            "version": 1,
            "sources": {
                "idle_src": {
                    "authored": {"move": "beat_bounce", "intensity": 0.6},
                    "beats": 16,
                }
            },
            "base": [{"source": "idle_src", "start": 0, "end": 240}],
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            choreo_path = root / "main.choreo"
            orig_text = json.dumps(choreo_content, indent=2)
            choreo_path.write_text(orig_text, encoding="utf-8")
            scene_path = root / "scene.json"

            res = build_dance_swap_patch(
                scene_path,
                doc,
                node="sophia",
                start_frame=60,
                end_frame=120,
                candidate_id="move:chorus_open",
                blend_frames=6,
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["code"], "external_choreo_readonly")
            self.assertEqual(res["patch"], [])
            self.assertIn("読み取り専用", res["error"])
            self.assertIsInstance(res["proposedChoreoPatch"], list)
            self.assertTrue(len(res["proposedChoreoPatch"]) > 0)
            self.assertEqual(len(res["proposedChoreoDoc"]["base"]), 3)
            # 外部 .choreo ファイルは一切変更されていないこと
            self.assertEqual(choreo_path.read_text(encoding="utf-8"), orig_text)

    def test_dance_swap_move_on_clean_node_binds_valid_choreo(self):
        doc = _base_scene()
        res = build_dance_swap_patch(
            None,
            doc,
            node="sophia",
            start_frame=60,
            end_frame=120,
            candidate_id="move:peace_sign",
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["mode"], "choreo_bind")
        patched = _assert_valid_and_history_roundtrip(self, doc, res["patch"])
        self.assertEqual(patched["nodes"]["sophia"]["choreo"], "sophia_palette_peace_sign.choreo")

    def test_evaluate_dance_interval_qa(self):
        doc = _base_scene(bpm=120.0, fps=30)
        doc["nodes"]["sophia"]["clips"] = [
            {"start": 0, "end": 180, "bvh": "ok.bvh", "speed": 1.0}
        ]
        # 120 BPM @ 30fps -> 1 beat = 15 frames; [60, 120] is exact beat boundary
        qa_clean = evaluate_dance_interval_qa(None, doc, 60, 120)
        self.assertTrue(qa_clean["ok"])
        self.assertEqual(qa_clean["badge"], "pass")
        self.assertEqual(qa_clean["metrics"]["beatAlignmentErrorFrames"], 0)

        # Clip gap + black frame inspection via dance_qa.MotionReview
        doc["nodes"]["sophia"]["clips"] = [
            {"start": 0, "end": 80, "bvh": "a.bvh", "speed": 1.0},
            {"start": 95, "end": 180, "bvh": "b.bvh", "speed": 2.5},
        ]
        black_rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        qa_bad = evaluate_dance_interval_qa(
            None, doc, 65, 125, frames_rgb=[(70, black_rgb)]
        )
        self.assertFalse(qa_bad["ok"])
        self.assertEqual(qa_bad["badge"], "error")
        codes = {w["code"] for w in qa_bad["warnings"]}
        self.assertIn("unexpected_black", codes)
        self.assertIn("clip_gap", codes)
        self.assertIn("extreme_clip_speed", codes)
        self.assertIn("beat_misaligned", codes)


class FxPresetDropperTests(unittest.TestCase):
    def test_all_five_fx_presets_validate_and_preserve_indices(self):
        presets = list_fx_presets()
        preset_ids = [p["id"] for p in presets]
        self.assertEqual(
            preset_ids,
            [
                "chorus_laser_burst",
                "strobe_drop",
                "soft_stage_fog",
                "neon_pulse",
                "spotlight_sweep",
            ],
        )

        for pid in preset_ids:
            with self.subTest(preset_id=pid):
                doc = _base_scene(bpm=120.0, fps=30, with_existing_tracks=True)
                orig_track0 = doc["timeline"]["tracks"][0]
                orig_post = list(doc["post"])

                res = build_fx_drop_patch(
                    doc,
                    preset_id=pid,
                    start_frame=63,  # snaps to 60 (beat 4 @ 120BPM, 30fps)
                    end_frame=118,   # snaps to 120 (beat 8)
                    intensity=1.2,
                    snap_to_beat=True,
                )
                self.assertTrue(res["ok"])
                self.assertEqual(res["snappedStartFrame"], 60)
                self.assertEqual(res["snappedEndFrame"], 120)

                patched = _assert_valid_and_history_roundtrip(self, doc, res["patch"])
                # 既存の timeline.tracks[0] と post 配列が一切壊れていないこと
                self.assertEqual(patched["timeline"]["tracks"][0], orig_track0)
                self.assertEqual(patched["post"], orig_post)

    def test_stacking_multiple_presets_including_duplicate_fog_stays_valid(self):
        doc = _base_scene(bpm=120.0, fps=30, with_existing_tracks=True)
        for pid, s, e in [
            ("chorus_laser_burst", 60, 120),
            ("soft_stage_fog", 60, 120),
            ("soft_stage_fog", 180, 240),
            ("strobe_drop", 120, 150),
            ("neon_pulse", 180, 240),
            ("spotlight_sweep", 240, 300),
        ]:
            res = build_fx_drop_patch(doc, preset_id=pid, start_frame=s, end_frame=e)
            doc = _assert_valid_and_history_roundtrip(self, doc, res["patch"])

        # 重複IDがないこと
        light_ids = [l["id"] for l in doc.get("lights", [])]
        self.assertEqual(len(light_ids), len(set(light_ids)))
        particle_ids = [p["id"] for p in doc["stageEffects"]["particles"]]
        self.assertEqual(len(particle_ids), len(set(particle_ids)))

    def test_unknown_preset_raises_scene_error(self):
        doc = _base_scene()
        with self.assertRaises(SceneError):
            build_fx_drop_patch(doc, preset_id="nonexistent_fx", start_frame=0, end_frame=60)


class SectionTemplateTests(unittest.TestCase):
    def test_export_and_cross_song_apply_remaps_bar_beat_cleanly(self):
        # Song A: 120 BPM (1 beat = 15 frames @ 30fps), 8 beats = [60, 180]
        song_a = _base_scene(bpm=120.0, fps=30, frames=360, actor_name="sophia_a", with_existing_tracks=True)
        song_a["autoRim"] = {"enabled": True, "intensity": 1.6}
        song_a["shots"] = [
            {"start": 0, "camera": "main"},
            {"start": 60, "camera": "close", "intent": "face"},
            {"start": 120, "camera": "main", "intent": "full_body"},
            {"start": 240, "camera": "close"},
        ]
        song_a["timeline"]["tracks"].extend(
            [
                {
                    "target": "/cameras/close/fov",
                    "keys": [
                        {"t": 60, "v": 35, "ease": "easeInOut"},
                        {"t": 120, "v": 28},
                    ],
                },
                {
                    "target": "/nodes/sophia_a/expressions/happy",
                    "keys": [
                        {"t": 60, "v": 0.2, "ease": "easeInOut"},
                        {"t": 150, "v": 0.9},
                    ],
                },
            ]
        )
        # Drop neon_pulse in [60, 180] on Song A so template captures FX lights/particles/tracks too
        fx_res = build_fx_drop_patch(song_a, preset_id="neon_pulse", start_frame=60, end_frame=180)
        song_a = apply_rfc6902_patch(song_a, fx_res["patch"])

        tpl = export_section_template(
            song_a, 60, 180, name="chorus_signature", label="サビ王道演出"
        )
        self.assertEqual(tpl["version"], 1)
        self.assertAlmostEqual(tpl["durationBeats"], 8.0, places=4)
        self.assertEqual(tpl["durationBarBeat"], "2:0")
        self.assertEqual(len(tpl["shots"]), 2)
        self.assertAlmostEqual(tpl["shots"][0]["offsetBeats"], 0.0)
        self.assertAlmostEqual(tpl["shots"][1]["offsetBeats"], 4.0)
        self.assertEqual(tpl["shots"][1]["barBeat"], "1:0")
        self.assertGreaterEqual(len(tpl["cameraTracks"]), 1)
        self.assertGreaterEqual(len(tpl["expressions"]["tracks"]), 1)
        self.assertGreaterEqual(len(tpl["fx"]["particles"]), 1)
        self.assertGreaterEqual(len(tpl["fx"]["lights"]), 2)

        # Song B: 160 BPM (1 beat = 11.25 frames @ 30fps), different actor name & existing track
        song_b = _base_scene(bpm=160.0, fps=30, frames=360, actor_name="luna_b", with_existing_tracks=True)
        orig_b_track0 = song_b["timeline"]["tracks"][0]
        orig_b_post = list(song_b["post"])

        apply_res = apply_section_template_patch(song_b, tpl, target_start_frame=45)
        self.assertTrue(apply_res["ok"])
        # 8 beats @ 160 BPM, 30 fps = 90 frames -> targetEndFrame == 45 + 90 == 135
        self.assertEqual(apply_res["targetStartFrame"], 45)
        self.assertEqual(apply_res["targetEndFrame"], 135)

        patched_b = _assert_valid_and_history_roundtrip(self, song_b, apply_res["patch"])
        # 既存の timeline.tracks[0] と post は破壊されないこと
        self.assertEqual(patched_b["timeline"]["tracks"][0], orig_b_track0)
        self.assertEqual(patched_b["post"], orig_b_post)

        # ショットが 4拍 (= 45フレーム @ 160BPM) 間隔で再マッピングされていること
        shot_starts = [s["start"] for s in patched_b["shots"]]
        self.assertIn(45, shot_starts)
        self.assertIn(90, shot_starts)

        # 表情トラックが別曲のアクター名 luna_b へ自動再マッピングされていること
        expr_targets = [
            t["target"]
            for t in patched_b["timeline"]["tracks"]
            if t["target"].startswith("/nodes/luna_b/expressions/")
        ]
        self.assertEqual(expr_targets, ["/nodes/luna_b/expressions/happy"])

    def test_minimal_scene_no_timeline_and_3_4_time_and_determinism(self):
        minimal = {
            "version": 1,
            "fps": 30,
            "frames": 180,
            "resolution": [640, 360],
            "nodes": {"actor": {"model": "actor.vrm"}},
            "cameras": {"main": {"eye": [0, 1.3, 3], "target": [0, 1.1, 0], "fov": 40}},
            "shots": [{"start": 0, "camera": "main"}],
        }
        # Minimal scene without timeline/lights/volume/stageEffects
        r1 = build_fx_drop_patch(minimal, preset_id="spotlight_sweep", start_frame=30, end_frame=31, snap_to_beat=False)
        r2 = build_fx_drop_patch(minimal, preset_id="spotlight_sweep", start_frame=30, end_frame=31, snap_to_beat=False)
        self.assertEqual(json.dumps(r1, sort_keys=True), json.dumps(r2, sort_keys=True))
        _assert_valid_and_history_roundtrip(self, minimal, r1["patch"])

        # 3/4 time signature template reuse + merging with existing expression track
        src = _base_scene(bpm=120.0, fps=30, frames=240, actor_name="a")
        src["timeline"]["tracks"].append(
            {
                "target": "/nodes/a/expressions/happy",
                "keys": [{"t": 30, "v": 0.1}, {"t": 90, "v": 0.85}],
            }
        )
        tpl = export_section_template(src, 30, 90, name="waltz_chorus")

        dst = _base_scene(bpm=90.0, fps=30, frames=300, actor_name="b")
        dst["timeline"]["tempo"] = {"bpm": 90.0, "beatsPerBar": 3}
        dst["timeline"]["tracks"].append(
            {
                "target": "/nodes/b/expressions/happy",
                "keys": [{"t": 0, "v": 0.2}, {"t": 200, "v": 0.3}],
            }
        )
        res = apply_section_template_patch(dst, tpl, target_start_frame=40)
        patched = _assert_valid_and_history_roundtrip(self, dst, res["patch"])
        # 既存のトラック0番のインデックスが保たれつつキーがマージされること
        self.assertEqual(patched["timeline"]["tracks"][0]["target"], "/nodes/b/expressions/happy")
        self.assertGreaterEqual(len(patched["timeline"]["tracks"][0]["keys"]), 3)

    def test_dance_swap_bvh_continuity_and_clips_move_conflict(self):
        doc = _base_scene()
        doc["nodes"]["sophia"]["clips"] = [
            {
                "start": 0,
                "end": 180,
                "bvh": "base.bvh",
                "firstFrame": 10,
                "lastFrame": 300,
                "speed": 1.0,
            }
        ]
        conflict = build_dance_swap_patch(
            None,
            doc,
            node="sophia",
            start_frame=30,
            end_frame=90,
            candidate_id="move:chorus_open",
        )
        self.assertFalse(conflict["ok"])
        self.assertEqual(conflict["code"], "choreo_clips_conflict")
        self.assertEqual(conflict["patch"], [])

        swap_no_conv = build_dance_swap_patch(
            None,
            doc,
            node="sophia",
            start_frame=30,
            end_frame=90,
            candidate_id="clip:alt.bvh",
            anchor_converge=False,
        )
        patched_no_conv = _assert_valid_and_history_roundtrip(self, doc, swap_no_conv["patch"])
        self.assertEqual(patched_no_conv["nodes"]["sophia"]["clips"][2]["firstFrame"], 10)

        swap_conv = build_dance_swap_patch(
            None,
            doc,
            node="sophia",
            start_frame=30,
            end_frame=90,
            candidate_id="clip:alt.bvh",
            anchor_converge=True,
        )
        patched_conv = _assert_valid_and_history_roundtrip(self, doc, swap_conv["patch"])
        self.assertEqual(patched_conv["nodes"]["sophia"]["clips"][2]["firstFrame"], 100)


if __name__ == "__main__":
    unittest.main()
