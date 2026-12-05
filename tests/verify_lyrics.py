"""日本語字幕・6演出の実レンダー、再現性、解像度と追加描画コストの実測。"""

import copy
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from frame_cache import FrameCache, renderer_version
from lyrics import EFFECTS
from render import save_png
from scene import Scene


def main():
    out = ROOT / "output/phase4/lyrics"
    out.mkdir(parents=True, exist_ok=True)
    scene_path = out / "stage.json"
    font = str(ROOT / "tests/fixtures/text-test.ttf")
    doc = json.loads((ROOT / "examples/orbit.json").read_bytes())
    doc.update(frames=144, fps=24, resolution=[960, 540], samples=2)
    doc["captions"] = {
        "font": font,
        "style": {"size": 0.055, "background": [0.005, 0.01, 0.03, 0.7]},
        "items": [
            {
                "text": "光の中で踊る Sophia 123",
                "start": j * 24,
                "end": (j + 1) * 24,
                "style": {"effect": effect},
            }
            for j, effect in enumerate(EFFECTS)
        ],
    }
    scene_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    subprocess.run(
        [sys.executable, str(ROOT / "cli.py"), "check", str(scene_path)], check=True
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "cli.py"),
            "render",
            str(scene_path),
            "--out",
            str(out / "six-effects.mp4"),
        ],
        check=True,
    )
    s = Scene(scene_path)
    s.prepare_parallel()
    frames = [3, 30, 57, 81, 105, 131]
    digest = lambda f: hashlib.sha256(s.frame(f)).hexdigest()
    hashes = list(map(digest, frames))
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(digest, frames[::-1])) == hashes[::-1]
    for f, h in zip(frames, hashes):
        assert hashlib.sha256(Scene(scene_path).frame(f)).hexdigest() == h
        save_png(out / f"effect-{f:03}.png", s.frame(f))
    plain = copy.deepcopy(doc)
    plain.pop("captions")
    reference = Scene(scene_path, json.dumps(plain).encode())
    reference.prepare_parallel()
    # 同じ実シーンで空のHDRポストとの差を測る。両側を同じポスト経路にする。
    plain["post"] = []
    reference = Scene(scene_path, json.dumps(plain).encode())
    reference.prepare_parallel()
    static = copy.deepcopy(doc)
    static["captions"]["items"] = [
        {"text": "光の中で踊る Sophia 123", "start": 0, "end": 144}
    ]
    test = Scene(scene_path, json.dumps(static).encode())
    test.prepare_parallel()
    for _ in range(8):
        test.frame(12)
        reference.frame(12)
    times = []
    for _ in range(40):
        start = time.perf_counter()
        reference.frame(12)
        base = time.perf_counter() - start
        start = time.perf_counter()
        test.frame(12)
        text = time.perf_counter() - start
        times.append((text - base) * 1000)
    extra = float(np.median(times))
    assert extra < 1.5, extra
    # 同じ線形被覆率で3解像度を縮小比較。
    psnrs = []
    small = None
    for w, h in [(960, 540), (1920, 1080), (3840, 2160)]:
        spec = copy.deepcopy(static)
        spec["resolution"] = [w, h]
        spec["captions"]["style"].pop("background", None)
        large = Scene(scene_path, json.dumps(spec).encode())
        hdr = np.full((h, w, 3), 0.02, np.float32)
        large.overlays.apply_hdr(hdr, 12)
        # 出力画像も保存し、字の太さと余白を確認できるようにする。
        from render import get_lib

        rgb = np.empty(hdr.shape, np.uint8)
        get_lib().post_encode(hdr.ctypes.data, rgb.ctypes.data, w, h, 0, 0, 12)
        save_png(out / f"text-{h}p.png", rgb)
        arr = np.asarray(
            Image.fromarray(hdr[:, :, 0]).resize((960, 540), Image.Resampling.LANCZOS)
        )
        if small is None:
            small = arr
        else:
            psnrs.append(float(-10 * np.log10(np.mean((small - arr) ** 2))))
    assert min(psnrs) > 35, psnrs
    # 実キャッシュを全コマ埋め、1行の差がその行だけ失効させることを確かめる。
    lyrics_path = out / "lyrics.json"
    cues = [
        {"text": "光", "start": 0, "end": 48},
        {"text": "影", "start": 48, "end": 96},
        {"text": "Sophia", "start": 96, "end": 144},
    ]
    lyrics_doc = {"version": 1, "style": {"effect": "karaoke_wipe"}, "cues": cues}
    lyrics_path.write_text(json.dumps(lyrics_doc, ensure_ascii=False))
    cached = copy.deepcopy(plain)
    cached["resolution"] = [160, 90]
    cached["lyrics"] = {"file": "lyrics.json", "font": font}
    scene_path.write_text(json.dumps(cached, ensure_ascii=False))
    cache = out / "frames.db"
    for attempt in range(5):
        revision = renderer_version()
        cues[1]["text"] = "影"
        lyrics_path.write_text(json.dumps(lyrics_doc, ensure_ascii=False))
        cache.unlink(missing_ok=True)
        with FrameCache(cache, Scene(scene_path)) as fc:
            for f in range(144):
                fc.fetch(f)
        cues[1]["text"] = "世界"
        lyrics_path.write_text(json.dumps(lyrics_doc, ensure_ascii=False))
        command = [
            sys.executable,
            str(ROOT / "cli.py"),
            "plan",
            str(scene_path),
            "--cache",
            str(cache),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        plan = json.loads(result.stdout)
        if renderer_version() == revision:
            break
    else:
        raise RuntimeError(
            "検証中にレンダラーが更新されました。編集完了後に再実行してください"
        )
    assert plan["cache"]["render_ranges"] == [[48, 96]], plan
    (out / "report.json").write_text(
        json.dumps(
            {
                "additional_540p_ms": extra,
                "scaled_linear_psnr_db": psnrs,
                "hashes": hashes,
                "single_parallel_repeat_match": True,
                "renderer_version": revision,
                "lyric_edit_plan": plan,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    # デモの正本を、動画を再実行できる状態に戻す。
    scene_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {"extra_ms": extra, "psnr": psnrs, "plan": plan["cache"]["render_ranges"]}
        )
    )


if __name__ == "__main__":
    main()
