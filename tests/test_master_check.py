"""完成MP4の故障を注入し、監査の終了コードと検査内容を照合する。"""

import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from audio_master import measure
from master_check import faststart

ROOT = Path(__file__).resolve().parents[1]


def humanoid(root):
    """再配布可能な小さな骨格と、足が滑るモーションをその場で作る。"""
    nodes = [{"name": "hips", "translation": [0, 1, 0], "children": [1, 5], "mesh": 0}]
    for side, sign, base in (("left", 1, 1), ("right", -1, 5)):
        for j, (part, offset) in enumerate(
            (
                ("UpperLeg", [sign * 0.15, -0.1, 0]),
                ("LowerLeg", [0, -0.45, 0.03]),
                ("Foot", [0, -0.4, -0.03]),
                ("Toes", [0, -0.05, 0.1]),
            )
        ):
            node = {"name": side + part, "translation": offset}
            if j < 3:
                node["children"] = [base + j + 1]
            nodes.append(node)
    positions = np.array([[-0.1, -0.1, 0], [0.1, -0.1, 0], [0, 0.1, 0]], "<f4")
    data = positions.tobytes()
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "buffers": [{"byteLength": len(data)}],
        "bufferViews": [{"buffer": 0, "byteLength": len(data)}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}
        ],
        "materials": [
            {
                "doubleSided": True,
                "extensions": {"KHR_materials_unlit": {}},
                "pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.5, 0.8, 1]},
            }
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
        "extensions": {
            "VRMC_vrm": {
                "humanoid": {
                    "humanBones": {n["name"]: {"node": i} for i, n in enumerate(nodes)}
                }
            }
        },
    }
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    (root / "body.glb").write_bytes(
        struct.pack(
            "<4sIII4s", b"glTF", 2, 28 + len(text) + len(data), len(text), b"JSON"
        )
        + text
        + struct.pack("<I4s", len(data), b"BIN\0")
        + data
    )
    lines = ["HIERARCHY"]

    def joint(i):
        n = nodes[i]
        lines.extend(
            [
                ("ROOT " if i == 0 else "JOINT ") + n["name"],
                "{",
                "OFFSET " + " ".join(map(str, n["translation"])),
            ]
        )
        lines.append(
            "CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"
            if i == 0
            else "CHANNELS 3 Zrotation Xrotation Yrotation"
        )
        for child in n.get("children", []):
            joint(child)
        if not n.get("children"):
            lines.append("End Site { OFFSET 0 0 .05 }")
        lines.append("}")

    joint(0)
    lines.extend(["MOTION", "Frames: 48", "Frame Time: 0.041666666666666664"])
    for f in range(48):
        lines.append(" ".join(map(str, [f * 0.004, 0, 0, 0, 0, 0] + [0] * 24)))
    (root / "slide.bvh").write_text("\n".join(lines))
    choreo = {
        "version": 1,
        "sources": {"slide": {"file": "slide.bvh", "positionMode": "offset"}},
        "base": [{"source": "slide", "start": 0, "end": 48}],
    }
    (root / "choreo.json").write_text(json.dumps(choreo))
    scene = {
        "version": 1,
        "frames": 48,
        "fps": 24,
        "resolution": [96, 64],
        "background": [0.03, 0.04, 0.09],
        "nodes": {"doll": {"model": "body.glb", "choreo": "choreo.json"}},
        "cameras": {"front": {"eye": [0, 1, 3], "target": [0, 1, 0], "fov": 45}},
        "shots": [{"start": 0, "camera": "front", "subjects": ["doll"]}],
    }
    path = root / "scene.json"
    path.write_text(json.dumps(scene))
    return path


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg / ffprobe が必要です"
)
class MasterCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        t = np.arange(96000) / 48000
        pcm = np.repeat((0.1 * np.sin(2 * np.pi * 1000 * t))[:, None], 2, axis=1)
        pcm *= 10 ** ((-14 - measure(pcm)["integratedLufs"]) / 20)
        audio = cls.root / "tone.wav"
        with wave.open(str(audio), "wb") as f:
            f.setnchannels(2)
            f.setsampwidth(2)
            f.setframerate(48000)
            f.writeframes((pcm * 32767).astype("<i2").tobytes())
        cls.video = cls.root / "normal.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=0x263455:s=96x64:r=24:d=2",
                "-i",
                str(audio),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-bsf:v",
                "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
                "-movflags",
                "+faststart",
                str(cls.video),
            ],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def cli(self, video, *extra):
        out = self.root / "report.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "cli.py"),
                "master-check",
                str(video),
                "--out",
                str(out),
                *map(str, extra),
            ],
            capture_output=True,
            text=True,
        )
        return proc, json.loads(proc.stdout or proc.stderr)

    def transform(self, name, args):
        target = self.root / (name + ".mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(self.video),
                *args,
                "-movflags",
                "+faststart",
                str(target),
            ],
            check=True,
        )
        return target

    def test_normal_complete_and_html(self):
        proc, result = self.cli(self.video)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertTrue(result["ok"])
        self.assertEqual(result["metrics"]["decodedFrames"], 48)
        self.assertTrue(faststart(self.video))
        self.assertIn("完パケ監査 合格", (self.root / "report.html").read_text())

    def test_color_loudness_and_black_faults_return_quality_code(self):
        variants = [
            (
                "local-flash",
                [
                    "-vf",
                    "drawbox=x=iw/3:y=ih/3:w=iw/3:h=ih/3:c=white:t=fill:enable='eq(n,12)'",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "copy",
                    "-bsf:v",
                    "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
                ],
                "flicker",
            ),
            (
                "tags",
                [
                    "-c",
                    "copy",
                    "-color_primaries",
                    "unknown",
                    "-color_trc",
                    "unknown",
                    "-colorspace",
                    "unknown",
                    "-color_range",
                    "unknown",
                    "-bsf:v",
                    "h264_metadata=colour_primaries=2:transfer_characteristics=2:matrix_coefficients=2",
                ],
                "color_tags",
            ),
            (
                "quiet",
                [
                    "-c:v",
                    "copy",
                    "-af",
                    "volume=0.1",
                    "-c:a",
                    "aac",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                ],
                "audio_loudness",
            ),
            (
                "black",
                [
                    "-vf",
                    "drawbox=x=0:y=0:w=iw:h=ih:c=black:t=fill:enable='between(n,12,14)'",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "copy",
                    "-bsf:v",
                    "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
                ],
                "black_frames",
            ),
        ]
        for name, arguments, code in variants:
            with self.subTest(name=name):
                proc, result = self.cli(self.transform(name, arguments))
                self.assertEqual(proc.returncode, 3, proc.stderr or proc.stdout)
                self.assertIn(
                    code, [c["code"] for c in result["checks"] if c["status"] == "fail"]
                )
        config = self.root / "black-config.json"
        config.write_text(json.dumps({"allowedBlackRanges": [[12, 15]]}))
        proc, result = self.cli(self.root / "black.mp4", "--config", config)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_sliding_foot_fault_uses_world_poses(self):
        from scene import open_project

        path = humanoid(self.root)
        project = open_project(path)
        project.choreos["doll"].bake()
        config = self.root / "contacts.json"
        config.write_text(
            json.dumps(
                {"contactRanges": {"doll": {"left": [[0, 48]], "right": [[0, 48]]}}}
            )
        )
        proc, result = self.cli(self.video, "--scene", path, "--config", config)
        self.assertEqual(proc.returncode, 3, proc.stderr or proc.stdout)
        check = next(c for c in result["checks"] if c["code"] == "foot_drift")
        self.assertEqual(check["status"], "fail")
        self.assertGreater(check["maximumMetres"], 0.1)
        self.assertEqual(check["samples"], 96)
        self.assertEqual(
            next(c for c in result["checks"] if c["code"] == "determinism")["status"],
            "pass",
        )

    def test_caption_safe_area_fault_returns_quality_code(self):
        fonts = [
            Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]
        font = next((p for p in fonts if p.exists()), None)
        if font is None:
            self.skipTest("検証用フォントがありません")
        path = humanoid(self.root)
        scene = json.loads(path.read_bytes())
        scene["captions"] = {
            "font": str(font),
            "items": [{"start": 0, "end": 48, "text": "QA"}],
            "style": {"size": 0.12, "position": [0.98, 0.5], "anchor": "left"},
        }
        path.write_text(json.dumps(scene))
        from scene import open_project

        project = open_project(path)
        project.choreos["doll"].bake()
        proc, result = self.cli(self.video, "--scene", path)
        self.assertEqual(proc.returncode, 3, proc.stderr or proc.stdout)
        check = next(c for c in result["checks"] if c["code"] == "text_safe_area")
        self.assertEqual(check["status"], "fail")
        self.assertEqual(check["samples"], 48)
        scene["captions"]["style"]["position"] = [0.5, 0.5]
        scene["captions"]["style"]["anchor"] = "center"
        path.write_text(json.dumps(scene))
        proc, result = self.cli(self.video, "--scene", path)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_luminance_flash_and_joint_spike(self):
        video = self.transform(
            "flash",
            [
                "-vf",
                "drawbox=x=0:y=0:w=iw:h=ih:c=gray:t=fill:enable='eq(n,12)'",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-bsf:v",
                "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
            ],
        )
        proc, result = self.cli(video)
        self.assertEqual(proc.returncode, 3, proc.stderr or proc.stdout)
        self.assertEqual(
            next(c for c in result["checks"] if c["code"] == "flicker")["status"],
            "fail",
        )
        path = humanoid(self.root)
        motion = self.root / "slide.bvh"
        lines = motion.read_text().splitlines()
        first = (
            next(i for i, line in enumerate(lines) if line.startswith("Frame Time:"))
            + 1
        )
        row = lines[first + 24].split()
        row[5] = "180"
        lines[first + 24] = " ".join(row)
        motion.write_text("\n".join(lines))
        from scene import open_project

        project = open_project(path)
        project.choreos["doll"].bake()
        proc, result = self.cli(self.video, "--scene", path)
        self.assertEqual(proc.returncode, 3, proc.stderr or proc.stdout)
        self.assertEqual(
            next(c for c in result["checks"] if c["code"] == "joint_velocity")[
                "status"
            ],
            "fail",
        )

    def test_vertical_profile_reopens_same_profile_for_determinism(self):
        from scene import open_project, render

        path = humanoid(self.root)
        scene = json.loads(path.read_bytes())
        scene["audio"] = {"file": "tone.wav"}
        scene["mastering"] = {"preset": "youtube", "dither": False}
        scene["profiles"] = {
            "shorts": {
                "resolution": [36, 64],
                "reframe": True,
                "subjectArea": [0.08, 0.08, 0.85, 0.9],
                "mastering": {"audio": {"targetLufs": -18, "maxTruePeakDb": -3}},
            }
        }
        path.write_text(json.dumps(scene))
        project = open_project(path, profile="shorts")
        for s in project.scenes.values():
            for motion in s.choreos.values():
                motion.bake()
        video = self.root / "vertical.mp4"
        render(project, video)
        proc, result = self.cli(video, "--scene", path, "--profile", "shorts")
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertEqual(result["metrics"]["video"]["width"], 36)
        self.assertEqual(result["thresholds"]["targetLufs"], -18)
        self.assertEqual(result["thresholds"]["maxTruePeakDb"], -3)
        self.assertEqual(
            next(c for c in result["checks"] if c["code"] == "determinism")["samples"],
            48,
        )
        config = self.root / "override.json"
        config.write_text(json.dumps({"thresholds": {"targetLufs": -14}}))
        proc, result = self.cli(
            video, "--scene", path, "--profile", "shorts", "--config", config
        )
        self.assertEqual(proc.returncode, 3, proc.stderr or proc.stdout)
        self.assertEqual(result["thresholds"]["targetLufs"], -14)
        self.assertEqual(
            next(c for c in result["checks"] if c["code"] == "audio_loudness")[
                "status"
            ],
            "fail",
        )

    def test_moving_encoded_subject_passes_temporal_gates(self):
        frames = []
        for f in range(48):
            rgb = np.full((64, 96, 3), 45, np.uint8)
            rgb[20:44, 3 + f : 18 + f] = [185, 130, 90]
            frames.append(rgb)
        video = self.root / "moving.mp4"
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "96x64",
            "-r",
            "24",
            "-i",
            "pipe:0",
            "-i",
            str(self.root / "tone.wav"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-bsf:v",
            "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
            "-movflags",
            "+faststart",
            str(video),
        ]
        subprocess.run(command, input=np.asarray(frames).tobytes(), check=True)
        proc, result = self.cli(video)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertEqual(
            next(c for c in result["checks"] if c["code"] == "flicker")["status"],
            "pass",
        )
        self.assertEqual(
            next(c for c in result["checks"] if c["code"] == "edge_flicker")["status"],
            "pass",
        )

    def decoder_process(self, *, exit_code=0, noisy=True):
        producer = self.root / "decoder-test.py"
        producer.write_text(
            "import sys\n"
            "sys.stdout.buffer.write(bytes([40])*12);sys.stdout.buffer.flush()\n"
            + (
                "sys.stderr.buffer.write(b'recoverable decode error\\n'*100000);sys.stderr.buffer.flush()\n"
                if noisy
                else ""
            )
            + "sys.stderr.buffer.write(b'decoder diagnostic END\\n');sys.stderr.buffer.flush()\n"
            "sys.stdout.buffer.write(bytes([40])*12);sys.stdout.buffer.flush()\n"
            + f"sys.exit({exit_code})\n"
        )
        code = f"""import json,sys,subprocess
from pathlib import Path
from unittest.mock import patch
from master_check import Report,configuration,decode_video
real = subprocess.Popen
def launch(*args,**kwargs):
    return real([sys.executable,{str(producer)!r}],**kwargs)
report = Report(Path('fixture.mp4'),configuration())
try:
    with patch('master_check.subprocess.Popen',side_effect=launch):
        decode_video(report,{{'width':2,'height':2,'nb_read_frames':'2'}},None)
except (ValueError,RuntimeError) as error:
    print(json.dumps({{'ok':False,'error':str(error)}}),file=sys.stderr)
    sys.exit(2)
result = report.result()
print(json.dumps(result))
sys.exit(result['exitCode'])
"""
        return subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=8,
        )

    def test_decoder_stderr_is_drained_and_exit_zero_diagnostics_fail_quality(self):
        for noisy in (False, True):
            with self.subTest(large_stderr=noisy):
                process = self.decoder_process(noisy=noisy)
                self.assertEqual(
                    process.returncode, 3, process.stderr or process.stdout
                )
                result = json.loads(process.stdout)
                errors = next(
                    c for c in result["checks"] if c["code"] == "decode_errors"
                )
                self.assertEqual(errors["status"], "fail")
                self.assertEqual(errors["exitCode"], 0)
                self.assertGreater(errors["stderrBytes"], 1_000_000 if noisy else 0)
                self.assertIn("decoder diagnostic END", errors["diagnostics"])
                self.assertLessEqual(len(errors["diagnostics"]), 4096)
                self.assertEqual(
                    next(c for c in result["checks"] if c["code"] == "decoded_frames")[
                        "status"
                    ],
                    "pass",
                )

    def test_decoder_nonzero_exit_keeps_diagnostic_and_execution_code(self):
        process = self.decoder_process(exit_code=1, noisy=False)
        self.assertEqual(process.returncode, 2)
        self.assertIn("decoder diagnostic END", json.loads(process.stderr)["error"])
        from master_check import Report, configuration, decode_video

        broken = self.root / "broken.mp4"
        broken.write_bytes(b"broken MP4 header")
        with self.assertRaisesRegex(RuntimeError, "動画のデコードに失敗"):
            decode_video(
                Report(broken, configuration()),
                {"width": 2, "height": 2, "nb_read_frames": "2"},
                None,
            )
        process, result = self.cli(broken)
        self.assertEqual(process.returncode, 2)
        self.assertFalse(result["ok"])

    def test_real_recoverable_h264_error_is_reported_even_with_exit_zero(self):
        packets = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v",
                    "-show_packets",
                    "-show_entries",
                    "packet=pos,size",
                    "-of",
                    "json",
                    str(self.video),
                ]
            )
        )["packets"]
        packet = packets[8]
        offset, size = int(packet["pos"]), int(packet["size"])
        data = bytearray(self.video.read_bytes())
        self.assertGreater(size, 5)
        data[offset + 5 : offset + size] = bytes([255]) * (size - 5)
        corrupt = self.root / "recoverable.mp4"
        corrupt.write_bytes(data)
        decode = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(corrupt), "-f", "null", "-"],
            capture_output=True,
        )
        self.assertEqual(decode.returncode, 0, decode.stderr.decode())
        self.assertTrue(decode.stderr)
        process, result = self.cli(corrupt)
        self.assertEqual(process.returncode, 3, process.stderr or process.stdout)
        errors = next(c for c in result["checks"] if c["code"] == "decode_errors")
        self.assertEqual(errors["status"], "fail")
        self.assertEqual(errors["exitCode"], 0)
        self.assertTrue(errors["diagnostics"])
        self.assertIn("decode_errors", (self.root / "report.html").read_text())

    def test_invalid_input_has_execution_code(self):
        proc, result = self.cli(self.root / "missing.mp4")
        self.assertEqual(proc.returncode, 2)
        self.assertFalse(result["ok"])
        config = self.root / "bad.json"
        config.write_text('{"thresholds":{"maxFootDriftMetres":-1}}')
        proc, _ = self.cli(self.video, "--config", config)
        self.assertEqual(proc.returncode, 2)

    def test_manifest_determinism_and_tamper_detection(self):
        import hashlib
        from scene import open_project

        path = humanoid(self.root)
        project = open_project(path)
        project.choreos["doll"].bake()
        hashes = [
            hashlib.sha256(project.frame(i).tobytes()).hexdigest()
            for i in range(project.frames)
        ]
        manifest = self.root / "manifest.json"
        video_hash = hashlib.sha256(self.video.read_bytes()).hexdigest()
        manifest.write_text(json.dumps({"rgb_sha256": hashes, "mp4_sha256": video_hash}))
        proc, result = self.cli(
            self.video, "--scene", path, "--manifest", manifest
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        det = next(c for c in result["checks"] if c["code"] == "determinism")
        self.assertEqual(det["status"], "pass")
        self.assertEqual(det["samples"], project.frames)
        self.assertTrue(det["manifestMp4Verified"])
        self.assertEqual(result["manifestSha256"], hashlib.sha256(manifest.read_bytes()).hexdigest())
        # mp4_sha256 不一致のマニフェストは実行エラー（2）で拒否
        wrong_mp4 = self.root / "wrong-mp4-manifest.json"
        wrong_mp4.write_text(json.dumps({"rgb_sha256": hashes, "mp4_sha256": "0" * 64}))
        proc, _ = self.cli(self.video, "--scene", path, "--manifest", wrong_mp4)
        self.assertEqual(proc.returncode, 2)
        # verifyDeterminism: false と --manifest の併用は拒否
        skip_cfg = self.root / "skip-det.json"
        skip_cfg.write_text(json.dumps({"verifyDeterminism": False}))
        proc, _ = self.cli(
            self.video, "--scene", path, "--manifest", manifest, "--config", skip_cfg
        )
        self.assertEqual(proc.returncode, 2)
        bad_hashes = list(hashes)
        bad_hashes[-1] = "0" * 64
        bad_manifest = self.root / "bad-manifest.json"
        bad_manifest.write_text(json.dumps({"rgb_sha256": bad_hashes}))
        proc, result = self.cli(
            self.video, "--scene", path, "--manifest", bad_manifest
        )
        self.assertEqual(proc.returncode, 3, proc.stderr or proc.stdout)
        det = next(c for c in result["checks"] if c["code"] == "determinism")
        self.assertEqual(det["status"], "fail")
        self.assertFalse(det["manifestMp4Verified"])
