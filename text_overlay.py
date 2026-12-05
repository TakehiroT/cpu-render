"""フォント内容で識別する被覆率AAテロップと、フレーム純関数の歌詞演出。"""

import hashlib
import io
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lyrics import interval, validate
from scene_io import read_json, require
from timeline import BeatGrid, rational

CANONICAL_HEIGHT = 2160
DEFAULT = {
    "size": 0.05,
    "position": [0.5, 0.9],
    "anchor": "bottom",
    "color": [1, 1, 1],
    "opacity": 1,
    "stroke": 0.0015,
    "strokeColor": [0.015, 0.02, 0.04],
    "shadow": [0.001, 0.002],
    "shadowColor": [0, 0, 0, 0.65],
    "padding": 0.008,
    "attack": 0.2,
    "release": 0.2,
    "distance": [0, 0.045],
    "pulse": 0.055,
    "highlight": [1, 0.75, 0.1],
    "staggerSeconds": 0.045,
    "safe": [0.05, 0.05, 0.95, 0.95],
}
ANCHORS = {
    "center": (0.5, 0.5),
    "top": (0.5, 0),
    "bottom": (0.5, 1),
    "left": (0, 0.5),
    "right": (1, 0.5),
    "top_left": (0, 0),
    "top_right": (1, 0),
    "bottom_left": (0, 1),
    "bottom_right": (1, 1),
}


def linear(color):
    value = np.asarray(color, dtype=np.float32)
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


@dataclass
class Tile:
    rgb: np.ndarray
    alpha: np.ndarray
    mask: np.ndarray


class FontRaster:
    def __init__(self, data, index=0):
        self.data = data
        self.index = index
        self.digest = hashlib.sha256(data).hexdigest()
        self.cache = OrderedDict()
        self._font_cache = {}
        self._canonical_cache = OrderedDict()
        self.lock = threading.RLock()
        # 読み込み失敗は描画の途中まで遅らせない。
        self.font(32)

    def font(self, size):
        cached = self._font_cache.get(size)
        if cached is not None:
            return cached
        loaded = ImageFont.truetype(
            io.BytesIO(self.data),
            size,
            index=self.index,
            layout_engine=ImageFont.Layout.BASIC,
        )
        self._font_cache[size] = loaded
        return loaded

    def _canonical_masks(self, text, shown, font_size, stroke, pad, shadow, has_bg):
        key = (text, shown, font_size, stroke, pad, shadow, has_bg)
        cached = self._canonical_cache.get(key)
        if cached is not None:
            self._canonical_cache.move_to_end(key)
            return cached
        font = self.font(font_size)
        gap = round(font.size * 0.18)
        draw = ImageDraw.Draw(Image.new("L", (1, 1)))
        box = draw.multiline_textbbox(
            (0, 0), text, font=font, spacing=gap, stroke_width=stroke
        )
        margin_x, margin_y = (
            pad + abs(shadow[0]) + stroke + 2,
            pad + abs(shadow[1]) + stroke + 2,
        )
        size = (
            max(1, box[2] - box[0] + margin_x * 2),
            max(1, box[3] - box[1] + margin_y * 2),
        )
        # 4K→1080p→540p の半分縮小と中央アンカーで半画素の丸め差を作らない。
        size = tuple((length + 7) // 8 * 8 for length in size)
        origin = (margin_x - box[0], margin_y - box[1])
        fill, outline, shade = (Image.new("L", size) for _ in range(3))
        ImageDraw.Draw(fill).multiline_text(
            origin, shown, font=font, fill=255, spacing=gap
        )
        ImageDraw.Draw(outline).multiline_text(
            origin,
            shown,
            font=font,
            fill=255,
            spacing=gap,
            stroke_width=stroke,
            stroke_fill=255,
        )
        ImageDraw.Draw(shade).multiline_text(
            (origin[0] + shadow[0], origin[1] + shadow[1]),
            shown,
            font=font,
            fill=255,
            spacing=gap,
            stroke_width=stroke,
            stroke_fill=255,
        )
        panel = None
        if has_bg:
            panel = Image.new("L", size)
            ImageDraw.Draw(panel).rounded_rectangle(
                (0, 0, size[0] - 1, size[1] - 1), radius=pad, fill=255
            )
        result = (size, fill, outline, shade, panel)
        self._canonical_cache[key] = result
        while len(self._canonical_cache) > 16:
            self._canonical_cache.popitem(last=False)
        return result

    def raster(self, text, style, width, height, scale=1.0, visible=None):
        # 量子化した拡大率はキャッシュの上限を固定し、フレーム順への依存を作らない。
        scale = max(0.001, round(scale * 4096) / 4096)
        key = (
            text,
            tuple(
                (k, tuple(v) if isinstance(v, list) else v)
                for k, v in sorted(style.items())
            ),
            width,
            height,
            scale,
            visible,
        )
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            tile = self.build(text, style, width, height, scale, visible)
            self.cache[key] = tile
            # 4Kで動く字幕でもメモリがフレーム数に比例しない。
            while len(self.cache) > 24:
                self.cache.popitem(last=False)
            return tile

    def build(self, text, style, width, height, scale, visible):
        font_size = max(1, round(style["size"] * CANONICAL_HEIGHT))
        stroke = round(style["stroke"] * CANONICAL_HEIGHT)
        pad = round(style["padding"] * CANONICAL_HEIGHT)
        shadow = tuple(
            int(v)
            for v in np.rint(
                np.array(style["shadow"]) * [width / height, 1] * CANONICAL_HEIGHT
            )
        )
        shown = text if visible is None else text[:visible]
        background = style.get("background")
        size, fill, outline, shade, panel = self._canonical_masks(
            text, shown, font_size, stroke, pad, shadow, background is not None
        )
        target = tuple(
            max(1, round(v * height / CANONICAL_HEIGHT * scale)) for v in size
        )

        def mask(im):
            return (
                np.asarray(im.resize(target, Image.Resampling.LANCZOS), np.float32)[
                    ..., None
                ]
                / 255
            )

        glyph, border, shadow_mask = map(mask, (fill, outline, shade))
        rgb = np.zeros((*glyph.shape[:2], 3), np.float32)
        alpha = np.zeros_like(glyph)

        def over(coverage, color, opacity=1.0):
            nonlocal alpha, rgb
            a = coverage * opacity
            rgb = rgb * (1 - a) + linear(color) * a
            alpha = alpha * (1 - a) + a

        if background is not None:
            over(mask(panel), background[:3], background[3])
        over(shadow_mask, style["shadowColor"][:3], style["shadowColor"][3])
        over(border, style["strokeColor"])
        over(glyph, style["color"])
        return Tile(rgb, alpha, glyph)


class TextLayers:
    def __init__(self, scene):
        self.w, self.h, self.fps = scene.w, scene.h, scene.fps
        self.grid = scene.timeline.grid if scene.timeline else BeatGrid({}, scene.fps)
        self.layers = []
        self.fonts = {}
        self.layout = {}
        for kind in ("captions", "lyrics"):
            spec = scene.doc.get(kind)
            if spec is None:
                continue
            if kind == "captions":
                doc = spec
            else:
                path = scene.asset(spec["file"], "$.lyrics.file")
                source = path.read_bytes()
                require(
                    hashlib.sha256(source).hexdigest() == scene.hashes[spec["file"]],
                    "$.lyrics.file",
                    "読み込み中に歌詞が更新されました",
                )
                doc = read_json(path, source)
            cues = validate(doc, self.grid, captions=kind == "captions")
            path = scene.asset(spec["font"], f"$.{kind}.font")
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            require(
                digest == scene.hashes[spec["font"]],
                f"$.{kind}.font",
                "読み込み中にフォントが更新されました",
            )
            index = spec.get("fontIndex", 0)
            font = self.fonts.setdefault((digest, index), FontRaster(data, index))
            for i, cue in enumerate(cues):
                start, end = interval(cue, self.grid, f"$.{kind}[{i}]")
                require(
                    end <= rational(scene.frames) / self.grid.fps,
                    f"$.{kind}[{i}]",
                    "字幕の区間がシーンの尺を超えています",
                )
                style = {
                    **DEFAULT,
                    **doc.get("style", {}),
                    **spec.get("style", {}),
                    **cue.get("style", {}),
                }
                profile = getattr(scene, "profile", None) or {}
                if "textArea" in profile:
                    from profiles import fit_overlay

                    style["safe"] = profile["textArea"]
                    if "textPosition" in profile:
                        style["position"] = profile["textPosition"]
                    self.layout[id(cue)] = fit_overlay(
                        cue["text"], font, style, (self.w, self.h), profile
                    )
                self.layers.append((font, cue, start, end, style))

    def active(self, frame):
        now = rational(frame) / self.grid.fps
        return [(f, c, a, b, s) for f, c, a, b, s in self.layers if a <= now < b]

    def state(self, cue, start, end, style, frame):
        now = rational(frame) / self.grid.fps
        elapsed, remaining = float(now - start), float(end - now)
        effect = style.get("effect")
        opacity, scale, offset, visible, wipe = (
            style["opacity"],
            1.0,
            [0.0, 0.0],
            None,
            None,
        )
        attack, release = style["attack"], style["release"]
        enter = min(1.0, elapsed / attack) if attack else 1.0
        leave = min(1.0, remaining / release) if release else 1.0
        if effect in ("fade", "slide", "scale_pop"):
            opacity *= min(enter, leave)
        if effect == "slide":
            offset = [(1 - enter) ** 3 * x for x in style["distance"]]
        elif effect == "scale_pop":
            scale = (
                1 - (1 - enter) ** 3 + 0.12 * math.sin(math.pi * enter) * (1 - enter)
            )
        elif effect == "beat_pulse":
            beat = float(self.grid.beat(now))
            scale = 1 + style["pulse"] * math.exp(-5 * (beat - math.floor(beat)))
        elif effect == "stagger":
            step = style["staggerSeconds"]
            visible = (
                len(cue["text"])
                if step == 0
                else min(len(cue["text"]), int(elapsed / step) + 1)
            )
        elif effect == "karaoke_wipe":
            timed = cue.get("chars")
            if timed is None and cue.get("words"):
                timed = [
                    char for word in cue["words"] for char in word.get("chars", [word])
                ]
            if timed:
                count, done = sum(len(c["text"]) for c in timed), 0.0
                for c in timed:
                    low, high = (self.grid.time(c[k]) for k in ("start", "end"))
                    done += len(c["text"]) * float(
                        max(0, min(1, (now - low) / (high - low)))
                    )
                wipe = done / max(1, count)
            else:
                wipe = elapsed / float(end - start)
        return opacity, scale, offset, visible, wipe

    def positioned(self, frame):
        for font, cue, start, end, style in self.active(frame):
            opacity, scale, offset, visible, wipe = self.state(
                cue, start, end, style, frame
            )
            if opacity <= 0 or scale <= 0:
                continue
            text = cue["text"]
            if id(cue) in self.layout:
                text, offsets = self.layout[id(cue)]
                visible = offsets[visible] if visible is not None else None
            tile = font.raster(text, style, self.w, self.h, scale, visible)
            h, w = tile.alpha.shape[:2]
            ax, ay = ANCHORS[style["anchor"]]
            x = round((style["position"][0] + offset[0]) * self.w - w * ax)
            y = round((style["position"][1] + offset[1]) * self.h - h * ay)
            yield tile, x, y, opacity, wipe, style, cue

    def dependencies(self, frame):
        return [
            [
                font.digest,
                font.index,
                cue,
                style,
                self.state(cue, start, end, style, frame),
            ]
            for font, cue, start, end, style in self.active(frame)
        ]

    def bounds(self, frame):
        return [
            {
                "text": cue["text"],
                "bounds": [x, y, x + tile.alpha.shape[1], y + tile.alpha.shape[0]],
                "normalized": [
                    x / self.w,
                    y / self.h,
                    (x + tile.alpha.shape[1]) / self.w,
                    (y + tile.alpha.shape[0]) / self.h,
                ],
                "safe": style["safe"],
            }
            for tile, x, y, _, _, style, cue in self.positioned(frame)
        ]

    def apply_hdr(self, hdr, frame):
        for tile, x, y, opacity, wipe, style, _ in self.positioned(frame):
            h, w = tile.alpha.shape[:2]
            x0, y0, x1, y1 = (
                max(0, x),
                max(0, y),
                min(self.w, x + w),
                min(self.h, y + h),
            )
            if x0 >= x1 or y0 >= y1:
                continue
            cut = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
            alpha, rgb = tile.alpha[cut], tile.rgb[cut]
            if wipe is not None and wipe > 0:
                rgb = rgb.copy()
                coverage = np.clip(
                    w * wipe - np.arange(x0 - x, x1 - x, dtype=np.float32), 0, 1
                )[None, :, None]
                rgb += (
                    tile.mask[cut]
                    * (linear(style["highlight"]) - linear(style["color"]))
                    * coverage
                )
            dest = hdr[y0:y1, x0:x1]
            dest *= 1 - alpha * opacity
            dest += rgb * opacity
