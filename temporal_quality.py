"""被写体の位置に依存しない輝度分布から、時間方向の明滅を測る。"""

import numpy as np
from PIL import Image

from scene_io import require


class LuminanceMeter:
    """平均輝度と輝度分位点を追跡し、物体の平行移動を画素の明滅と区別する。"""

    def __init__(self, delta_threshold=0.3, residual_threshold=0.12):
        self.delta_threshold = delta_threshold
        self.residual_threshold = residual_threshold
        self.previous = None
        self.difference = None
        self.previous_mean = None
        self.max_delta = self.max_residual = 0.0
        self.flagged = []
        self.means = []

    def update(self, rgb, frame, *, cut=False):
        rgb = np.asarray(rgb)
        require(
            rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3,
            "$.frame",
            "RGB8画像が必要です",
        )
        # BOX平均を使い、細い輪郭が標本格子を横切るときの間引きエイリアスを避ける。
        small = (
            np.asarray(
                Image.fromarray(rgb).resize((64, 64), Image.Resampling.BOX), np.float32
            )
            / 255
        )
        luminance = small @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        mean = float(np.mean(luminance))
        # 空間の順序を除くため、同じ輝度の物体が動いても分布は変わらない。
        distribution = np.quantile(luminance, np.linspace(0.01, 0.99, 99))
        if cut:
            self.previous = self.difference = self.previous_mean = None
        delta = residual = None
        if self.previous is not None:
            delta = abs(mean - self.previous_mean)
            difference = distribution - self.previous
            if self.difference is not None:
                # 分布の5%以上で起きた変化を測り、少数の極端な量子化値への依存を避ける。
                residual = float(np.quantile(abs(difference - self.difference), 0.95))
                self.max_residual = max(self.max_residual, residual)
            self.max_delta = max(self.max_delta, delta)
            if delta > self.delta_threshold or (
                residual is not None and residual > self.residual_threshold
            ):
                self.flagged.append(frame)
            self.difference = difference
        self.previous, self.previous_mean = distribution, mean
        self.means.append(mean)
        return {"meanDelta": delta, "distributionResidual": residual}

    def report(self):
        return {
            "frames": len(self.means),
            "flaggedFrames": self.flagged,
            "maximumMeanDelta": self.max_delta,
            "maximumResidual": self.max_residual,
            "minimumLuminance": min(self.means, default=0.0),
            "maximumLuminance": max(self.means, default=0.0),
            "residualMethod": "輝度分位点の時間二次差分の95パーセンタイル",
        }
