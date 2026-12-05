"""LED反射、2000粒子予算、Sophiaの肌と接地部を実シーンで検査する。"""

import copy
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blink import rebase_scene
from render import save_png
from scene import Scene


def main():
    out = ROOT / "output/phase4/stage-effects"
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / "examples/stage.json"
    doc = json.loads(source.read_bytes())
    rebase_scene(doc, source.parent, out)
    doc["nodes"]["phase4-led"] = {
        "shape": "plane",
        "translation": [0, 1.6, -3.1],
        "scale": [4.8, 1, 2.2],
        "rotation": [2**-0.5, 0, 0, 2**-0.5],
    }
    doc["reflectors"] = [
        {
            "position": [0, -0.0005, -0.65],
            "normal": [0, 1, 0],
            "size": [5.65, 4.9],
            "reflectivity": 0.18,
            "roughness": 0.06,
            "wetness": 0.8,
        }
    ]
    doc["stageEffects"] = {
        "screens": [
            {
                "node": "phase4-led",
                "color": [0.12, 0.5, 1.0],
                "strength": 2.5,
                "speed": 0.4,
            }
        ],
        "particles": [
            {
                "id": "confetti",
                "count": 2000,
                "seed": 46,
                "origin": [0, 2, -1],
                "area": [4, 1, 2],
                "velocity": [0, 0.2, 0],
                "spread": [0.4, 0.15, 0.3],
                "gravity": [0, -0.55, 0],
                "lifetime": 3,
                "loop": True,
                "kind": "confetti",
                "size": 0.008,
                "palette": [[1, 0.15, 0.55], [0.1, 0.9, 1], [1, 0.8, 0.1]],
                "opacity": 0.8,
            }
        ],
        "contactShadows": [
            {
                "actor": "sophia",
                "groundY": -0.0005,
                "height": 0.18,
                "radius": 0.17,
                "strength": 0.75,
            }
        ],
    }
    path = out / "stage.json"
    path.write_text(json.dumps(doc, indent=2) + "\n")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "cli.py"),
            "render",
            str(path),
            "--out",
            str(out / "stage.mp4"),
        ],
        check=True,
    )
    project = Scene(path)
    project.prepare_parallel()
    frames = [7, 23, 24, 85, 157, 158, 205, 239]

    def digest(f):
        return hashlib.sha256(project.frame(f)).hexdigest()

    expected = list(map(digest, frames))
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(digest, frames[::-1])) == expected[::-1]
    for f, expected_hash in zip(frames, expected):
        assert hashlib.sha256(Scene(path).frame(f)).hexdigest() == expected_hash
    for f in (7, 85, 205):
        save_png(out / f"stage-{f:03}.png", project.frame(f))
    # 2000粒子の有無だけを変え、540p4sppで描画まで含めて交互計測する。
    base = json.loads((ROOT / "examples/orbit.json").read_bytes())
    base.update(resolution=[960, 540], samples=2)
    particle = copy.deepcopy(base)
    particle["stageEffects"] = {"particles": doc["stageEffects"]["particles"]}
    plain = Scene(path, json.dumps(base).encode())
    extra = Scene(path, json.dumps(particle).encode())
    for _ in range(8):
        plain.frame(12)
        extra.frame(12)
    times = []
    for _ in range(50):
        t = time.perf_counter()
        plain.frame(12)
        first = time.perf_counter() - t
        t = time.perf_counter()
        extra.frame(12)
        second = time.perf_counter() - t
        times.append((second - first) * 1000)
    cost = float(np.median(times))
    assert cost <= 3, cost
    # 同一MToonシーンの接地影だけを切り替え、顔アップ全画素の不変と床側の変化を確認。
    contact = json.loads(source.read_bytes())
    rebase_scene(contact, source.parent, out)
    contact["stageEffects"] = {"contactShadows": doc["stageEffects"]["contactShadows"]}
    with_contact = Scene(path, json.dumps(contact).encode())
    contact.pop("stageEffects")
    without = Scene(path, json.dumps(contact).encode())
    with_contact.prepare_parallel()
    without.prepare_parallel()
    portrait_on, portrait_off = with_contact.frame(7), without.frame(7)
    assert np.array_equal(portrait_on, portrait_off)
    changed = []
    for f in (85, 125, 205):
        on, off = with_contact.frame(f), without.frame(f)
        # 上半分にはMToonの顔と髪、下半分には靴と舞台が入る。
        assert np.array_equal(on[:270], off[:270]), f
        count = int(np.count_nonzero((on != off).any(axis=2)))
        changed.append(count)
        if count:
            assert on.astype(np.int16).sum() < off.astype(np.int16).sum()
        save_png(out / f"contact-on-{f}.png", on)
        save_png(out / f"contact-off-{f}.png", off)
    assert max(changed) > 20, changed
    report = {
        "particle_count": 2000,
        "additional_540p_4spp_ms": cost,
        "single_parallel_repeat_match": True,
        "portrait_all_pixels_unchanged": True,
        "face_upper_half_unchanged": True,
        "contact_changed_pixels": changed,
        "hashes": dict(zip(frames, expected)),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
