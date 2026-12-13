"""Sophia の頂点を共有し、Unity URP と cpu-render の同じカットを比較する。"""

import argparse
import ctypes as ct
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from verify_v4 import ROOT, comparison_scene

EDITOR = Path(__file__).parent / "unity/SophiaComparison.cs"
STILLS = (0, 16, 45, 64, 76, 95)


def reference_scene():
    doc = comparison_scene("v4")
    # 画面上の座標を検証できるよう、レンズ歪曲と被写界深度は両方で切る。
    doc["post"] = [p for p in doc["post"] if p["op"] in ("resolve", "bloom", "tone")]
    doc["v4"]["finish"].pop("distortion", None)
    return doc


def camera_data(state, mvp, positions, width, height):
    # 追従・ロール適用後の行列から方向を復元。投影の検査点は画面内の実頂点から選ぶ。
    cam = state["camera"]
    if any(cam.get("lensShift", (0, 0))):
        raise ValueError("比較カメラにレンズシフトは使えません")
    points = positions[::37].astype(np.float64)
    clip = points @ mvp[:, :3].T + mvp[:, 3]
    hit = (clip[:, 3] > 0) & (np.abs(clip[:, :3]) < clip[:, 3:4]).all(axis=1)
    selected = np.flatnonzero(hit)
    if len(selected) < 32:
        raise ValueError("画面内の Sophia の検査点が不足しています")
    ids = selected[np.linspace(0, len(selected) - 1, 32, dtype=int)]
    xy = (clip[ids, :2] / clip[ids, 3:4] + 1) * [width / 2, height / 2]
    return {
        "eye": state["eye"],
        "forward": mvp[3, :3].tolist(),
        "up": (mvp[1, :3] / np.linalg.norm(mvp[1, :3])).tolist(),
        "fov": cam["fov"],
        "near": cam.get("near", 0.02),
        "far": cam.get("far", 100),
        "checks": np.column_stack([points[ids], xy]).ravel().tolist(),
    }


def packing_key(batch):
    return batch.owner, batch.mat_name, batch.mirror, len(batch.pos)


def visible_texture(batch):
    mat = batch.mat
    # VRM の虹彩とハイライトは発光マップに格納。Unity 用の眼球材質は BaseMap で読む。
    if (
        batch.owner == "sophia"
        and not mat.base.pixels
        and not any(mat.base_factor[:3])
        and any(mat.emission_factor)
    ):
        return mat.emission
    return mat.base


def write_meshes(folder, batches, stream):
    meshes, textures = [], {}
    for batch in batches:
        mat = batch.mat
        tex = visible_texture(batch)
        if tex.transformed or tex.face_uv or mat.cutoff != -1:
            raise ValueError(f"{batch.owner} の材質は比較用の不透明面の対象外です")
        if tex.pixels and tex.pixels not in textures:
            pixels = ct.string_at(tex.pixels, tex.width * tex.height * 4)
            name = f"{tex.width}-{tex.height}-{hashlib.sha256(pixels).hexdigest()}.rgba"
            if not (folder / name).exists():
                (folder / name).write_bytes(pixels)
            textures[tex.pixels] = name
        meshes.append(
            {
                "owner": batch.owner,
                "material": batch.mat_name,
                "texture": textures.get(tex.pixels, ""),
                "width": tex.width,
                "height": tex.height,
                "color": list(mat.base_factor),
                "emission": list(mat.emission_factor),
                "metallic": mat.metallic if mat.pbr else 0,
                "roughness": mat.roughness if mat.pbr else 1,
                "doubleSided": bool(mat.double_sided),
                "count": len(batch.pos),
                "indices": batch.ids.size,
            }
        )
        np.asarray(batch.uv, "<f4").tofile(stream)
        # Unity 側で Z を反転するため、三角形の表裏を合わせる。
        indices = batch.ids if batch.mirror else batch.ids[:, ::-1]
        np.asarray(indices, "<i4").tofile(stream)
    return meshes


def export_geometry(scene, doc, folder, indices):
    manifest = {
        "width": scene.w,
        "height": scene.h,
        "background": doc["background"],
        "sun": doc["light"],
        "lights": doc["lights"],
        "frames": [],
        "ev": next(p["ev"] for p in doc["post"] if p["op"] == "tone"),
        "bloom": next(p["strength"] for p in doc["post"] if p["op"] == "bloom"),
    }
    reference = None
    with (folder / "geometry.bin").open("wb") as stream:
        for i in indices:
            state = {}
            _, _, _, _, batches, mvp, _ = scene.frame_geometry(i, out_camera_state=state)
            # Unity では専用の輪郭パスが走る。CPU の輪郭メッシュを二重に渡さない。
            current = [b for b in batches if b.mat.mode != 4]
            if reference is None:
                reference = current
                manifest["meshes"] = write_meshes(folder, reference, stream)
            points = np.concatenate([b.pos for b in current if b.owner == "sophia"])
            frame = camera_data(state, mvp, points, scene.w, scene.h)
            manifest["frames"].append({"index": i, **frame})
            for first, b in zip(reference, current, strict=True):
                if (
                    packing_key(b) != packing_key(first)
                    or not np.array_equal(b.ids, first.ids)
                    or not np.array_equal(b.uv, first.uv)
                ):
                    raise ValueError(f"{i}コマ目で頂点構成またはUVが変化しました")
                np.asarray(b.pos, "<f4").tofile(stream)
                np.asarray(b.normal, "<f4").tofile(stream)
    (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False))


def prepare_project(source, project):
    # 元プロジェクトのシーンや Editor スクリプトを読み込まず、必要な設定と素材だけを複製する。
    for name in (
        "Packages",
        "ProjectSettings",
        "Assets/Sophia/Materials",
        "Assets/Sophia/Shaders",
        "Assets/Sophia/Textures",
    ):
        shutil.copytree(source / name, project / name)
    for pattern in ("Assets/*.asset*", "Assets/Sophia/Sophia_URP*.asset*"):
        for path in source.glob(pattern):
            shutil.copy2(path, project / path.relative_to(source))
    editor = project / "Assets/Editor"
    editor.mkdir()
    shutil.copy2(EDITOR, editor)


def render_cpu(scene, folder):
    from render import save_png

    times, hashes = [], []
    for i in range(scene.frames):
        start = time.perf_counter()
        rgb = scene.frame(i)
        times.append(1000 * (time.perf_counter() - start))
        hashes.append(hashlib.sha256(rgb).hexdigest())
        save_png(folder / f"cpu-{i:03}.png", rgb)
    for i in reversed(STILLS):
        if hashlib.sha256(scene.frame(i)).hexdigest() != hashes[i]:
            raise RuntimeError(f"{i}コマ目の再描画が一致しません")
    return {"ms": times, "hashes": hashes}


def publish(folder, output, doc, cpu):
    from PIL import Image

    from motion_blur import FlickerMeter

    unity = json.loads((folder / "unity.json").read_text())
    width, height = doc["resolution"]
    cuts = [s["start"] for s in doc["shots"]]
    frames = doc["frames"]
    if not 0 <= unity["maxErrorPixels"] < 0.01:
        raise ValueError("Unity と CPU のカメラの投影が一致しません")
    report = {
        "width": width,
        "height": height,
        "frames": frames,
        "fps": doc["fps"],
        "cuts": cuts,
        "unityVersion": unity["unity"],
        "device": unity["gpu"],
        "maxErrorPixels": unity["maxErrorPixels"],
        "stills": STILLS,
    }
    for label, data in (("cpu", cpu), ("unity", unity)):
        meter = FlickerMeter()
        if len(data["ms"]) != frames:
            raise ValueError(f"{label} の計測フレーム数が一致しません")
        for i in range(frames):
            file = folder / f"{label}-{i:03}.png"
            with Image.open(file) as im:
                if im.size != (width, height):
                    raise ValueError(f"{file.name} の解像度が一致しません")
                rgb = np.asarray(im.convert("RGB"))
                if label == "cpu" and hashlib.sha256(rgb).hexdigest() != cpu["hashes"][i]:
                    raise ValueError(f"{file.name} のRGBが一致しません")
                meter.update(rgb, i, cut=i in cuts)
            if i in STILLS:
                shutil.copy2(file, output / file.name)
        report[label] = {
            "medianMs": statistics.median(data["ms"][1:]),
            "flicker": meter.report(),
            "ms": data["ms"],
        }

    inputs = []
    for label in ("unity", "cpu"):
        inputs.extend(["-framerate", str(doc["fps"]), "-i", str(folder / f"{label}-%03d.png")])
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            *inputs,
            "-filter_complex",
            "[0:v][1:v]hstack=inputs=2",
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output / "comparison.mp4"),
        ],
        check=True,
    )
    (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    template = EDITOR.with_name("comparison.html").read_text()
    summary = {**report, **{k: {"medianMs": report[k]["medianMs"]} for k in ("cpu", "unity")}}
    payload = json.dumps(summary, ensure_ascii=False).replace("<", "\\u003c")
    (output / "index.html").write_text(template.replace("__DATA__", payload))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unity", type=Path, required=True, help="Unity エディターの実行ファイル")
    parser.add_argument("--project", type=Path, required=True, help="Sophia-Unity-Live のパス")
    parser.add_argument("--out", type=Path, required=True, help="未使用の出力先")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    from scene import Scene

    output = args.out.resolve()
    if output.exists():
        parser.error("出力先には新しいディレクトリを指定してください")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="unity-compare-") as temp:
        work = Path(temp)
        folder, project, result = work / "capture", work / "project", work / "result"
        folder.mkdir()
        result.mkdir()
        doc = reference_scene()
        path = work / "reference.json"
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=2))
        subprocess.run([sys.executable, str(ROOT / "cli.py"), "--no-build", "bake", str(path)], check=True)
        scene = Scene(path)
        export_geometry(scene, doc, folder, range(scene.frames))
        cpu = render_cpu(scene, folder)
        prepare_project(args.project.resolve(), project)
        log = work / "unity.log"
        command = [
            str(args.unity.resolve()),
            "-batchmode",
            "-projectPath",
            str(project),
            "-executeMethod",
            "SophiaComparison.Render",
            "-quit",
            "-logFile",
            str(log),
        ]
        try:
            subprocess.run(command, check=True, env={**os.environ, "SOPHIA_CAPTURE": str(folder)})
        except subprocess.CalledProcessError:
            if log.exists():
                print(log.read_text(errors="replace")[-3500:], file=sys.stderr)
            raise
        publish(folder, result, doc, cpu)
        result.rename(output)
    print(output / "index.html")


if __name__ == "__main__":
    main()
