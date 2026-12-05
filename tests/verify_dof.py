"""SophiaのステージでDoFの追加時間を、同じフレームのHDR経路と比較する。"""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scene import Scene
from test_dof import filter_patch


def main():
    path = ROOT / "examples/stage.json"
    doc = json.loads(path.read_bytes())
    doc.update(resolution=[960, 540], samples=1)
    neutral = Scene(path, json.dumps(doc | {"post": []}).encode())
    effect = Scene(
        path,
        json.dumps(
            doc
            | {
                "post": [
                    {
                        "op": "dof",
                        "focusNode": "sophia",
                        "focusBone": "head",
                        "focalLengthMm": 75,
                        "fStop": 1.8,
                        "maxRadius": 16,
                    }
                ]
            }
        ).encode(),
    )
    # 両経路で通常のフレーム呼び出しを使い、深度取得・ボーン評価・ポスト処理のすべてを含める。
    base_times = []
    dof_times = []
    differences = []
    hashes = {}
    for rep in range(9):
        for f in (0, 15, 24, 65, 150, 158, 210, 239):
            timings = {}
            for mode, scene in ((0, neutral), (1, effect))[
                :: 1 if rep % 2 == 0 else -1
            ]:
                start = perf_counter_ns()
                rgb = scene.frame(f)
                timings[mode] = (perf_counter_ns() - start) / 1e6
                if mode:
                    digest = hashlib.sha256(rgb).hexdigest()
                    assert hashes.setdefault(f, digest) == digest
            if rep:
                base_times.append(timings[0])
                dof_times.append(timings[1])
                differences.append(timings[1] - timings[0])
    a, b = filter_patch(960, 540)
    # 最大半径16pxよりも前後のオクルージョン境界から離れた合焦面。
    roi = np.s_[:, 340:620]
    mse = np.mean((a[roi] - b[roi]) ** 2)
    psnr = -10 * np.log10(mse) if mse else float("inf")
    dt = float(np.median(differences))
    print(
        json.dumps(
            {
                "pairs": len(differences),
                "hdrMs": float(np.median(base_times)),
                "dofMs": float(np.median(dof_times)),
                "extraMs": dt,
                "focusPSNRdB": "inf" if mse == 0 else float(psnr),
                "sha256": hashes,
            },
            ensure_ascii=False,
        )
    )
    assert psnr >= 50 and dt <= 5


if __name__ == "__main__":
    main()
