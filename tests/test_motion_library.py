"""流体ダンス改善（滑らかなfootLock離地・beatMap区分タイムワープ・stageCenter・モーションライブラリ索引・ハイブリッド編成・表現力指標）の検証。"""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from choreography import _quintic_smoothstep, _warp_progress
from gltf import Model
from motion_library import compose_hybrid_score, index_directory, transition_cost
from scene import Scene
from score import load as load_score, validate as validate_score
from score_compile import compile_score, physical_gate
from score_quality import measure_dance_expressiveness


def _write_simple_bvh(path: Path, frames: int = 90, fps: float = 30.0, amp: float = 0.12):
    """テスト用の単純なBVH（腰上下バウンス・脚ステップ・腕スイング付き）を生成する。"""
    header = """HIERARCHY
ROOT Hips
{
  OFFSET 0.00 95.00 0.00
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0.00 12.00 0.00
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Chest
    {
      OFFSET 0.00 18.00 0.00
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT Head
      {
        OFFSET 0.00 22.00 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        End Site
        {
          OFFSET 0.00 15.00 0.00
        }
      }
      JOINT LeftArm
      {
        OFFSET 16.00 12.00 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT LeftForeArm
        {
          OFFSET 24.00 0.00 0.00
          CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT LeftHand
          {
            OFFSET 22.00 0.00 0.00
            CHANNELS 3 Zrotation Xrotation Yrotation
            End Site
            {
              OFFSET 8.00 0.00 0.00
            }
          }
        }
      }
      JOINT RightArm
      {
        OFFSET -16.00 12.00 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT RightForeArm
        {
          OFFSET -24.00 0.00 0.00
          CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT RightHand
          {
            OFFSET -22.00 0.00 0.00
            CHANNELS 3 Zrotation Xrotation Yrotation
            End Site
            {
              OFFSET -8.00 0.00 0.00
            }
          }
        }
      }
    }
  }
  JOINT LeftUpLeg
  {
    OFFSET 10.00 -5.00 0.00
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT LeftLeg
    {
      OFFSET 0.00 -42.00 0.00
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT LeftFoot
      {
        OFFSET 0.00 -42.00 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT LeftToeBase
        {
          OFFSET 0.00 -5.00 12.00
          CHANNELS 3 Zrotation Xrotation Yrotation
          End Site
          {
            OFFSET 0.00 0.00 6.00
          }
        }
      }
    }
  }
  JOINT RightUpLeg
  {
    OFFSET -10.00 -5.00 0.00
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT RightLeg
    {
      OFFSET 0.00 -42.00 0.00
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT RightFoot
      {
        OFFSET 0.00 -42.00 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT RightToeBase
        {
          OFFSET 0.00 -5.00 12.00
          CHANNELS 3 Zrotation Xrotation Yrotation
          End Site
          {
            OFFSET 0.00 0.00 6.00
          }
        }
      }
    }
  }
}
"""
    rows = []
    for f in range(frames):
        t = 2.0 * np.pi * f / 30.0
        hx = amp * 100.0 * np.sin(t)
        hy = 95.0 - 8.0 * (0.5 + 0.5 * np.cos(2.0 * t))
        hz = 0.0
        spine_z = -6.0 * np.sin(t)
        chest_y = 14.0 * np.sin(t)
        la_z = -45.0 + 35.0 * np.sin(t)
        ra_z = 45.0 + 35.0 * np.sin(t)
        l_hip_x = 18.0 * max(0.0, np.sin(t))
        l_knee_x = -24.0 * max(0.0, np.sin(t))
        r_hip_x = 18.0 * max(0.0, -np.sin(t))
        r_knee_x = -24.0 * max(0.0, -np.sin(t))
        # 18 joints = 3 pos + 18*3 rot = 57 channels
        vals = [
            hx, hy, hz, 0.0, 0.0, 0.0,         # Hips
            spine_z, 0.0, 0.0,                  # Spine
            0.0, 0.0, chest_y,                  # Chest
            0.0, 0.0, 0.0,                      # Head
            la_z, 0.0, 12.0,                    # LeftArm
            0.0, 0.0, -25.0,                    # LeftForeArm
            0.0, 0.0, 0.0,                      # LeftHand
            ra_z, 0.0, -12.0,                   # RightArm
            0.0, 0.0, 25.0,                     # RightForeArm
            0.0, 0.0, 0.0,                      # RightHand
            0.0, l_hip_x, 0.0,                  # LeftUpLeg
            0.0, l_knee_x, 0.0,                 # LeftLeg
            0.0, 0.0, 0.0,                      # LeftFoot
            0.0, 0.0, 0.0,                      # LeftToeBase
            0.0, r_hip_x, 0.0,                  # RightUpLeg
            0.0, r_knee_x, 0.0,                 # RightLeg
            0.0, 0.0, 0.0,                      # RightFoot
            0.0, 0.0, 0.0,                      # RightToeBase
        ]
        rows.append(" ".join(f"{v:.4f}" for v in vals))
    body = f"MOTION\nFrames: {frames}\nFrame Time: {1.0/fps:.6f}\n" + "\n".join(rows) + "\n"
    path.write_text(header + body)


class FluidDanceHybridTests(unittest.TestCase):
    def test_pchip_beat_warp_and_quintic_smoothstep_are_monotone_and_c1(self):
        bm = [[0.0, 0.0], [0.25, 0.20], [0.5, 0.55], [0.75, 0.72], [1.0, 1.0]]
        xs = np.linspace(0.0, 1.0, 101)
        ys = [_warp_progress(float(x), bm) for x in xs]
        self.assertAlmostEqual(ys[0], 0.0)
        self.assertAlmostEqual(ys[-1], 1.0)
        self.assertAlmostEqual(_warp_progress(0.25, bm), 0.20, places=6)
        self.assertAlmostEqual(_warp_progress(0.50, bm), 0.55, places=6)
        # 厳密単調非減少
        self.assertTrue(all(ys[i] <= ys[i + 1] + 1e-12 for i in range(len(ys) - 1)))
        # 5次スムースステップの境界微分ゼロ確認
        self.assertAlmostEqual(_quintic_smoothstep(0.0), 0.0)
        self.assertAlmostEqual(_quintic_smoothstep(0.5), 0.5)
        self.assertAlmostEqual(_quintic_smoothstep(1.0), 1.0)
        self.assertLess(_quintic_smoothstep(0.01), 0.0001)

    def test_index_hybridize_compile_and_expressiveness_end_to_end(self):
        import test_choreography as fixture
        from test_body_proxy import _arm_rig

        f = fixture.ChoreographyTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        with patch.object(fixture, "RIG", _arm_rig()):
            fixture.write_motion_model(f.folder / "actor_full.glb", 0)
        model = Model(f.folder / "actor_full.glb")

        bvh_dir = f.folder / "bvhs"
        bvh_dir.mkdir()
        _write_simple_bvh(bvh_dir / "groove_low.bvh", frames=96, amp=0.06)
        _write_simple_bvh(bvh_dir / "chorus_high.bvh", frames=96, amp=0.16)

        lib_path = f.folder / "library.json"
        lib = index_directory(
            model, bvh_dir, lib_path, preset="auto", phrase_beats=8, target_bpm=104.0, tempo_scale=2.0
        )
        self.assertGreaterEqual(lib["phraseCount"], 2)
        self.assertEqual(lib["tempoScale"], 2.0)
        # 遷移コスト関数は同一姿勢で0、異なる姿勢で正
        p0 = lib["phrases"][0]
        self.assertEqual(p0["beats"], 4)
        self.assertGreaterEqual(p0["downbeatFrame"], 1)
        self.assertAlmostEqual(transition_cost(p0["exit"], p0["exit"]), 0.0)

        base_score = {
            "version": 1,
            "music": {"bpm": 120},
            "durationBeats": 8,
            "sections": [
                {
                    "id": "chorus",
                    "kind": "Chorus",
                    "startBeat": 0,
                    "endBeat": 8,
                    "moves": [
                        {"move": "camera_point", "startBeat": 0, "endBeat": 4, "intensity": 0.8},
                        {"move": "peace_sign", "startBeat": 4, "endBeat": 8, "intensity": 0.8},
                    ],
                }
            ],
        }
        # 既定では実ダンサーの腕を upperMove で上書きしない
        hybrid_default = compose_hybrid_score(
            lib,
            base_score,
            library_dir=lib_path.parent,
            out_score_dir=f.folder,
        )
        validate_score(hybrid_default)
        self.assertNotIn("upperMove", hybrid_default["sections"][0]["moves"][0])

        # オプトイン時は upperMove が付与される
        hybrid = compose_hybrid_score(
            lib,
            base_score,
            library_dir=lib_path.parent,
            out_score_dir=f.folder,
            add_upper_accents=True,
        )
        validate_score(hybrid)
        self.assertIn("clips", hybrid)
        self.assertEqual(hybrid["sections"][0]["moves"][0]["upperMove"], "camera_point")
        hybrid_path = f.folder / "hybrid_score.json"
        hybrid_path.write_text(json.dumps(hybrid))

        scene_doc = json.loads(f.path.read_text())
        scene_doc["frames"] = 120
        scene_doc["fps"] = 30
        scene_doc["timeline"]["tempo"] = {"bpm": 120}
        scene_doc["nodes"]["dancer"]["model"] = "actor_full.glb"
        scene_doc["nodes"]["dancer"].pop("choreo", None)
        stage_path = f.folder / "hybrid_stage.json"
        stage_path.write_text(json.dumps(scene_doc))

        info = compile_score(hybrid_path, stage_path, "dancer", f.folder / "compiled_hybrid", bake=True)
        self.assertTrue(info["purchasedMotion"])
        self.assertEqual(info["externalClips"], 2)
        dance = json.loads(Path(info["choreography"]).read_text())
        self.assertIn("upper", dance)
        self.assertIn("stageCenter", dance)
        # 反復抑止ビーム探索は利用可能な全素材を偏りなく巡回する
        _write_simple_bvh(bvh_dir / "bridge_mid.bvh", frames=96, amp=0.10)
        _write_simple_bvh(bvh_dir / "outro_soft.bvh", frames=96, amp=0.08)
        lib4 = index_directory(model, bvh_dir, f.folder / "lib4.json", preset="auto", phrase_beats=8, tempo_scale=2.0)
        long_score = {
            "version": 1,
            "music": {"bpm": 120},
            "durationBeats": 24,
            "sections": [
                {
                    "id": "chorus",
                    "kind": "Chorus",
                    "startBeat": 0,
                    "endBeat": 24,
                    "moves": [
                        {"move": "chorus_open", "startBeat": i * 4, "endBeat": (i + 1) * 4}
                        for i in range(6)
                    ],
                }
            ],
        }
        seq_doc = compose_hybrid_score(lib4, long_score)
        picked = [m["move"] for m in seq_doc["sections"][0]["moves"]]
        self.assertGreaterEqual(len(set(picked)), 4, picked)

        scene = Scene(Path(info["scene"]))
        gate = physical_gate(scene)
        self.assertTrue(gate["ok"], gate)
        expr = measure_dance_expressiveness(
            scene.choreos["dancer"].skeleton,
            [scene.choreos["dancer"].pose(i) for i in range(scene.frames)],
            fps=30.0,
            bpm=120.0,
            proxy=scene.choreos["dancer"].skeleton.proxy,
        )
        self.assertIn("stepsPerBar", expr)
        self.assertIn("handPathMetresPerBeat", expr)
        self.assertIn("angularAccelP95DegPerSec2", expr)
        self.assertGreater(expr["handPathMetresPerBeat"], 0.05)

    def test_review_edge_cases_signed_accel_nonmonotone_beatmap_and_sanitized_ids(self):
        from motion import axis_rotation
        from types import SimpleNamespace

        # 1. 反転振動 (0 -> 10 -> 0 -> 10 deg) で方向付き角加速度 > 10000 deg/s^2 を検出
        sk = SimpleNamespace(
            bones={"hips": 0},
            local=lambda w, i: w[i],
        )
        w0 = {0: np.eye(4)}
        w1 = {0: np.eye(4)}
        w1[0][:3, :3] = axis_rotation("Y", np.radians(10.0))
        expr = measure_dance_expressiveness(sk, [w0, w1, w0, w1], fps=30.0, bpm=120.0)
        self.assertGreater(expr["angularAccelP95DegPerSec2"], 10000.0)
        # 不連続な frame_indices 境界をまたぐと 0 に落ちる
        expr_gap = measure_dance_expressiveness(
            sk, [w0, w1, w0, w1], fps=30.0, bpm=120.0, frame_indices=[0, 1, 10, 11]
        )
        self.assertEqual(expr_gap["angularAccelP95DegPerSec2"], 0.0)

        # 2. 非単調 beatMap（move側）と firstFrame=0 は score.validate が拒否する
        bad_move_bm = {
            "version": 1,
            "music": {"bpm": 120},
            "durationBeats": 4,
            "sections": [
                {
                    "id": "s1",
                    "kind": "Chorus",
                    "startBeat": 0,
                    "endBeat": 4,
                    "moves": [
                        {
                            "move": "idle",
                            "startBeat": 0,
                            "endBeat": 4,
                            "beatMap": [[0, 0], [0.5, 0.8], [1, 0.2]],
                        }
                    ],
                }
            ],
        }
        with self.assertRaises(ValueError):
            validate_score(bad_move_bm)
        bad_clip_zero = {
            "version": 1,
            "music": {"bpm": 120},
            "durationBeats": 4,
            "clips": {"c1": {"file": "a.bvh", "firstFrame": 0, "lastFrame": 10}},
            "sections": [
                {
                    "id": "s1",
                    "kind": "Chorus",
                    "startBeat": 0,
                    "endBeat": 4,
                    "moves": [{"move": "c1", "startBeat": 0, "endBeat": 4}],
                }
            ],
        }
        with self.assertRaises(ValueError):
            validate_score(bad_clip_zero)


if __name__ == "__main__":
    unittest.main()
