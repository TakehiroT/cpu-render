"""実ポーズに追従する霧の影を、光源・撮影カメラ双方の座標で検証する。"""

import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verify_volume import numerical_reference

from scene import Scene, render
from scene_draw import draw_scene, shaft_shadows
from scene_output import staged_outputs

SCENE = ROOT / "examples/stage-volume-shadow.json"
OUT = ROOT / "output/stage-volume-shadow"


def lookup(shadow, rel, depth):
    if shadow is None:
        return np.ones(len(rel))
    grid = shadow.coverage
    layers, n, _ = grid.shape
    coords = np.stack(
        (
            depth * (layers - 1),
            rel @ shadow.v + n / 2 - 0.5,
            rel @ shadow.u + n / 2 - 0.5,
        )
    )
    coords = np.clip(coords, 0, np.array([layers - 1, n - 1, n - 1])[:, None])
    cell = np.minimum(coords.astype(int), np.array([layers - 2, n - 2, n - 2])[:, None])
    f = coords - cell
    blocked = np.zeros(len(rel))
    for z, y, x in np.ndindex(2, 2, 2):
        w = (
            (f[0] if z else 1 - f[0])
            * (f[1] if y else 1 - f[1])
            * (f[2] if x else 1 - f[2])
        )
        blocked += w * grid[cell[0] + z, cell[1] + y, cell[2] + x]
    return 1 - blocked


def coverage_slice(s, fraction, n):
    if s is None:
        return np.zeros((n, n))
    k = fraction * (s.coverage.shape[0] - 1)
    j = int(k)
    return (1 - (k - j)) * s.coverage[j] + (k - j) * s.coverage[j + 1]


def depth_slice(s, fraction, n):
    if s is None:
        return np.zeros((n, n))
    # 高解像度マップの深度だけから直接面積を測る。累積格子は使わない。
    pixel = s.depth < (2 * fraction - 1)
    group = len(pixel) // n
    return pixel.reshape(n, group, n, group).mean(axis=(1, 3))


def downstream_masks(spec, full, without_sophia, fine):
    """同じ世界断面で格子をサンプリングし、2倍解像度の直接深度比較と照合する。"""
    masks = []
    references = []
    for beam, shadow, control, reference in zip(
        spec["shafts"], full, without_sophia, fine, strict=True
    ):
        n = beam["shadowMap"] // 4
        y, x = np.mgrid[:n, :n]
        circle = ((x + 0.5 - n / 2) ** 2 + (y + 0.5 - n / 2) ** 2) < (0.42 * n) ** 2
        for height in (0.15, 0.55, 0.95):
            fraction = (height - beam["start"][1]) / (beam["end"][1] - beam["start"][1])

            # 対照の遮蔽物が掛からない断面だけで、Sophia自身の影を測る。
            valid = circle & (coverage_slice(control, fraction, n) < 0.01)
            masks.append(
                np.where(valid, coverage_slice(shadow, fraction, n), 0)[circle]
            )
            references.append(
                np.where(valid, depth_slice(reference, fraction, n), 0)[circle]
            )
    return np.concatenate(masks), np.concatenate(references)


def main():
    scene = Scene(SCENE)
    OUT.mkdir(exist_ok=True, parents=True)
    yy, xx = np.mgrid[2:54:6, 2:96:6]
    xs, ys = xx.ravel(), yy.ravel()
    masks, truth, errors, areas = [], [], [], []
    best = -1
    font_path = Path("/System/Library/Fonts/ヒラギノ角ゴシック W4.ttc")
    if font_path.exists():
        font = ImageFont.truetype(str(font_path), 17)
        labels = [
            "Sophiaが霧の光を遮る",
            "Sophiaの霧の影だけを外した対照",
            "霧の影による明るさの差（6倍）",
        ]
    else:
        font = ImageFont.load_default()
        labels = [
            "Sophia casts shadows in fog",
            "Sophia's fog shadow disabled",
            "Fog shadow difference (6x)",
        ]

    def frame(index):
        nonlocal best
        eye = scene.frame_inputs(index)[2]["eye"]

        def diagnostic(batches, mvp, w, h, samples, bg, light, subjects):
            nonlocal best
            spec = light["volume"]
            full = shaft_shadows(spec, batches)
            control = shaft_shadows(spec, [b for b in batches if b.owner != "sophia"])
            high_spec = spec | {
                "shafts": [
                    b | {"shadowMap": 2 * b["shadowMap"]} for b in spec["shafts"]
                ]
            }
            fine = shaft_shadows(high_spec, [b for b in batches if b.owner == "sophia"])
            m, ref = downstream_masks(spec, full, control, fine)
            masks.append(m)
            truth.append(ref)
            with patch("scene_draw.shaft_shadows", return_value=full):
                beauty, _ = draw_scene(batches, mvp, 480, 270, 1, bg, light)
                fog, _ = draw_scene([], mvp, 96, 54, 1, bg, light)
            # 直接光と舞台・人物の表面は双方で同じ。散乱光に対するSophiaの遮蔽だけを外す。
            fog_control = []
            for all_shadow, other in zip(full, control, strict=True):
                if all_shadow is None:
                    fog_control.append(None)
                else:
                    coverage = (
                        other.coverage
                        if other is not None
                        else np.zeros_like(all_shadow.coverage)
                    )
                    fog_control.append(replace(all_shadow, coverage=coverage))
            with patch("scene_draw.shaft_shadows", return_value=fog_control):
                comparison, _ = draw_scene(batches, mvp, 480, 270, 1, bg, light)
            # 影のよく見える画素も各コマで検査する。固定サンプルだけなら細い影を外し得る。
            difference = np.maximum(comparison.astype(np.int16) - beauty, 0)
            weights = difference.max(axis=2).reshape(54, 5, 96, 5).mean(axis=(1, 3))
            selected = np.argpartition(weights.ravel(), -24)[-24:]
            py, px = np.unravel_index(selected, weights.shape)
            xx = np.r_[xs, px]
            yy = np.r_[ys, py]
            expected, _ = numerical_reference(
                mvp,
                eye,
                bg,
                spec,
                xx,
                yy,
                96,
                54,
                visibility=lambda i, p, z: lookup(full[i], p, z),
            )
            errors.append(fog[yy, xx].astype(np.int16) - expected)
            areas.append(int((difference.max(axis=2) >= 4).sum()))
            canvas = Image.new("RGB", (1440, 304), (18, 21, 29))
            draw = ImageDraw.Draw(canvas)
            for j, rgb in enumerate(
                (beauty, comparison, np.minimum(255, 6 * difference).astype(np.uint8))
            ):
                canvas.paste(Image.fromarray(rgb), (480 * j, 34))
                draw.text((480 * j + 8, 4), labels[j], fill="white", font=font)
            if areas[-1] > best:
                best = areas[-1]
                canvas.save(OUT / "shadow-comparison.jpg", quality=94)
            return np.asarray(canvas), subjects

        with patch("scene.draw_scene", side_effect=diagnostic):
            return scene.frame(index)

    video = SimpleNamespace(
        w=1440, h=304, frames=scene.frames, fps=scene.fps, audio_args=scene.audio_args
    )
    with staged_outputs([OUT / "comparison.mp4"]) as staged:
        render(video, staged[0], frame)
    masks = np.asarray(masks)
    truth = np.asarray(truth)
    errors = np.asarray(errors)
    same_pose = np.abs(masks - truth).mean()
    stale_pose = np.abs(masks[1:] - truth[:-1]).mean()
    overlap = np.minimum(masks, truth).sum() / np.maximum(masks, truth).sum()
    cuts = [s["start"] for s in scene.shots[1:]]
    temporal = np.abs(np.diff(errors[:, : len(xs)], axis=0))
    cut_residual = {c: int(temporal[c - 1].max()) for c in cuts}
    movie = OUT / "sophia-shadow.mp4"
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert hashlib.sha256(movie.read_bytes()).hexdigest() == manifest["mp4_sha256"]
    watch = sorted({f for c in cuts for f in range(c - 2, c + 2)})
    for f in reversed(watch):
        assert (
            hashlib.sha256(Scene(SCENE).frame(f)).hexdigest()
            == manifest["rgb_sha256"][f]
        )
    probe = json.loads(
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
    v, a = probe["streams"]
    assert (
        int(v["nb_read_frames"]),
        v["width"],
        v["height"],
        v["r_frame_rate"],
        a["codec_name"],
    ) == (240, 960, 540, "24/1", "aac")
    assert all(abs(float(s["duration"]) - 10) < 0.03 for s in (v, a))
    report = {
        "frames": scene.frames,
        "fps": scene.fps,
        "cut_frames": cuts,
        "matched_cut_frames": watch,
        "light_space_soft_iou": round(float(overlap), 4),
        "mean_mask_error_current_pose": round(float(same_pose), 5),
        "mean_mask_error_previous_pose": round(float(stale_pose), 5),
        "max_fog_reference_error_8bit": int(np.abs(errors).max()),
        "max_temporal_residual_8bit": int(temporal.max()),
        "cut_temporal_residual_8bit": cut_residual,
        "comparison_pixels": 480 * 270,
        "frames_with_visible_sophia_fog_shadow": int(np.count_nonzero(areas)),
        "peak_shadow_frame": int(np.argmax(areas)),
        "peak_shadow_area_px": max(areas),
        "cut_shadow_area_px": {f: areas[f] for f in watch},
    }
    print(json.dumps(report, ensure_ascii=False), flush=True)
    assert overlap > 0.90 and same_pose < stale_pose
    assert (
        np.abs(errors).max() <= 3
        and temporal.max() <= 3
        and max(cut_residual.values()) <= 2
    )
    assert max(areas) > 100 and np.count_nonzero(areas) > 30
    (OUT / "verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
