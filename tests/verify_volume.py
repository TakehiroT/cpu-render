"""実ステージの全コマで霧を独立な積分と比較し、カット前後の完成画も照合する。"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scene import Scene
from scene_draw import draw_scene

SCENE = ROOT / "examples/stage-volume.json"
OUT = ROOT / "output/stage-volume"


def numerical_reference(
    mvp, eye, background, spec, xs, ys, width, height, visibility=None
):
    # 本番の円柱との交差・Gauss積分を使わず、世界座標で等間隔の微小区間を足す。
    ndc = np.column_stack(
        (2 * (xs + 0.5) / width - 1, 1 - 2 * (ys + 0.5) / height, np.ones((len(xs), 2)))
    )
    far = np.linalg.solve(mvp, ndc.T).T
    far_ray = far[:, :3] / far[:, 3:] - eye
    far_distance = np.linalg.norm(far_ray, axis=1)
    ray = far_ray / far_distance[:, None]
    low, high = np.asarray(spec["bounds"])
    with np.errstate(divide="ignore"):
        endpoints = np.stack(((low - eye) / ray, (high - eye) / ray))
    start = np.maximum(0, np.min(endpoints, axis=0).max(axis=1))
    stop = np.minimum(far_distance, np.max(endpoints, axis=0).min(axis=1))
    length = np.maximum(stop - start, 0)
    count = 1024
    dt = length[:, None] / count
    u = (np.arange(count) + 0.5) * dt
    pos = eye + (start[:, None] + u)[:, :, None] * ray[:, None, :]
    density = spec["density"]
    transmission = np.exp(-density * length[:, None])
    ambient = transmission * background + (1 - transmission) * np.asarray(spec["color"])
    linear = ambient.copy()
    weights = np.exp(-density * (u - 0.5 * dt)) * (-np.expm1(-density * dt))
    for i, beam in enumerate(spec["shafts"]):
        axis = np.subtract(beam["end"], beam["start"], dtype=float)
        extent = np.linalg.norm(axis)
        axis /= extent
        rel = pos - beam["start"]
        along = rel @ axis
        radial = rel - along[:, :, None] * axis
        profile = (
            np.maximum(0, 1 - np.sum(radial**2, axis=2) / beam["radius"] ** 2) ** 2
        )
        if visibility is not None:
            inside = (profile > 0) & (along >= 0) & (along <= extent)
            profile[inside] *= visibility(i, rel[inside], along[inside] / extent)
        contribution = np.sum(
            weights * profile * (along >= 0) * (along <= extent), axis=1
        )
        linear += contribution[:, None] * beam["radiance"]

    def display(values):
        v = values.clip(0, 1)
        return np.rint(
            255 * np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)
        ).astype(np.int16)

    return display(linear), display(ambient)


def main():
    movie = OUT / "sophia-light-shafts.mp4"
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert manifest["mp4_sha256"] == hashlib.sha256(movie.read_bytes()).hexdigest()
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_streams",
                "-of",
                "json",
                str(movie),
            ]
        )
    )
    video, audio = info["streams"]
    assert (
        video["width"],
        video["height"],
        video["r_frame_rate"],
        int(video["nb_read_frames"]),
    ) == (960, 540, "24/1", 240)
    assert audio["codec_name"] == "aac" and all(
        abs(float(x["duration"]) - 10) < 0.03 for x in (video, audio)
    )
    source = Scene(SCENE)
    cuts = [s["start"] for s in source.shots[1:]]
    assert cuts == [24, 158]
    watch = sorted({n for cut in cuts for n in range(cut - 2, cut + 2)})
    probe_w, probe_h = 96, 54
    yy, xx = np.mgrid[2:probe_h:7, 3:probe_w:8]
    xs, ys = xx.ravel(), yy.ravel()
    residuals = []
    lit = []
    for frame in range(source.frames):
        eye = source.frame_inputs(frame)[2]["eye"]

        def measure(
            batches,
            mvp,
            width,
            height,
            samples,
            background,
            light,
            subjects,
            *,
            eye=eye,
        ):
            # 実際に評価されたカメラで媒質だけを分離する。人物・背景の動きを差分から除く。
            fog_only, _ = draw_scene([], mvp, probe_w, probe_h, 1, background, light)
            ref, ambient = numerical_reference(
                mvp, eye, background, light["volume"], xs, ys, probe_w, probe_h
            )
            residuals.append(fog_only[ys, xs].astype(np.int16) - ref)
            lit.append(int(np.count_nonzero(np.max(ref - ambient, axis=1) > 5)))
            return fog_only, subjects

        with patch("scene.draw_scene", side_effect=measure):
            source.frame(frame)
    error = np.asarray(residuals)
    delta = np.abs(np.diff(error, axis=0))
    assert np.abs(error).max() <= 2 and delta.max() <= 2, (
        np.abs(error).max(),
        delta.max(),
    )
    assert min(lit) > 0
    # カット前後を逆順かつ独立したシーン評価で描く。過去コマもキャッシュも使わない。
    reference = {}
    for f in reversed(watch):
        rgb = Scene(SCENE).frame(f)
        assert hashlib.sha256(rgb).hexdigest() == manifest["rgb_sha256"][f]
        reference[f] = rgb
    select = "+".join(f"eq(n,{f})" for f in watch)
    decoded = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(movie),
            "-vf",
            f"select='{select}'",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    frames = np.frombuffer(decoded, np.uint8).reshape(len(watch), 540, 960, 3)
    mae = {}
    sheet = Image.new("RGB", (4 * 300, 2 * 190), (22, 24, 34))
    labels = ImageDraw.Draw(sheet)
    for i, (f, rgb) in enumerate(zip(watch, frames, strict=True)):
        mae[f] = round(float(np.abs(rgb.astype(np.int16) - reference[f]).mean()), 3)
        x, y = (i % 4) * 300, (i // 4) * 190
        sheet.paste(
            Image.fromarray(rgb).resize((300, 169), Image.Resampling.LANCZOS), (x, y)
        )
        labels.text((x + 6, y + 172), f"{f:03}   {f / 24:.2f} s", fill="white")
    assert max(mae.values()) < 6, mae
    sheet.save(OUT / "cut-check.jpg", quality=92)
    report = {
        "frames": source.frames,
        "fps": source.fps,
        "seconds": float(video["duration"]),
        "cut_frames": cuts,
        "independent_render_matches": watch,
        "fog_samples_per_frame": len(xs),
        "reference_integration_steps": 1024,
        "max_fog_error_8bit": int(np.abs(error).max()),
        "max_temporal_residual_8bit": int(delta.max()),
        "cut_temporal_residual_8bit": {cut: int(delta[cut - 1].max()) for cut in cuts},
        "minimum_illuminated_probes": min(lit),
        "decoded_cut_frame_mae_8bit": mae,
    }
    (OUT / "verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
