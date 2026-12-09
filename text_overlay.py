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


def linear_to_srgb(color):
    value = np.clip(np.asarray(color, dtype=np.float32), 0.0, 1.0)
    return np.where(
        value <= 0.0031308,
        value * 12.92,
        1.055 * np.power(np.maximum(value, 1e-12), 1.0 / 2.4) - 0.055,
    )


def _freeze_style_value(value):
    if isinstance(value, list):
        return tuple(_freeze_style_value(v) for v in value)
    if isinstance(value, dict):
        return tuple((k, _freeze_style_value(v)) for k, v in sorted(value.items()))
    return value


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
            tuple((k, _freeze_style_value(v)) for k, v in sorted(style.items())),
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
        if style.get("vertical"):
            from lyrics_solver import raster_vertical_text

            return raster_vertical_text(self, text, style, width, height, scale, visible)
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
        self.solved_slots = []
        face_bboxes = getattr(scene, "face_bboxes", None)
        if face_bboxes is not None and any(
            s.get("avoidFace") for _, _, _, _, s in self.layers
        ):
            self.solve_face_avoidance(
                face_bboxes,
                getattr(scene, "char_coverage", None),
                pinned_slots=getattr(scene, "pinned_slots", None),
            )

    def solve_face_avoidance(
        self,
        face_bboxes,
        char_coverage=None,
        *,
        pinned_slots=None,
        **kwargs,
    ):
        """avoidFace=True の歌詞レイヤーを Viterbi DP で顔回避スロットへ固定配置する。"""
        from lyrics_solver import solve_lyric_slots

        targets = [
            (idx, layer)
            for idx, layer in enumerate(self.layers)
            if layer[4].get("avoidFace")
        ]
        if not targets:
            self.solved_slots = []
            return []

        cue_specs = []
        for _idx, (font, cue, start, end, style) in targets:
            start_f = max(0, int(round(float(start) * self.fps)))
            end_f = max(start_f + 1, int(round(float(end) * self.fps)))
            tile = font.raster(cue["text"], style, self.w, self.h, 1.0, None)
            th, tw = tile.alpha.shape[:2]
            cue_specs.append(
                (start_f, end_f, cue["text"], tw / max(1, self.w), th / max(1, self.h))
            )

        prefer_vertical = any(layer[4].get("vertical") for _, layer in targets)
        solved = solve_lyric_slots(
            cue_specs,
            face_bboxes=face_bboxes,
            char_coverage=char_coverage,
            pinned_slots=pinned_slots,
            prefer_vertical=prefer_vertical,
            **kwargs,
        )
        for (layer_idx, (font, cue, start, end, style)), res in zip(targets, solved):
            updated = dict(style)
            updated["position"] = list(res["position"])
            updated["anchor"] = res["anchor"]
            if res["needsBackdrop"] and updated.get("background") is None:
                updated["background"] = [0.02, 0.02, 0.04, 0.72]
            self.layers[layer_idx] = (font, cue, start, end, updated)
        self.solved_slots = solved
        return solved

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
                if style.get("vertical"):
                    coverage = np.clip(
                        h * wipe - np.arange(y0 - y, y1 - y, dtype=np.float32), 0, 1
                    )[:, None, None]
                else:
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


def _shift_horizontal_2d(arr, dx, pad_left, pad_right):
    """2D float32 配列を水平方向へ +dx px サブピクセル線形補間シフトする（領域外ゼロ埋め）。"""
    h, w = arr.shape
    out_w = w + pad_left + pad_right
    coords = np.arange(out_w, dtype=np.float64) - float(pad_left) - float(dx)
    i0 = np.floor(coords).astype(np.int64)
    frac = (coords - i0).astype(np.float32)
    i1 = i0 + 1

    valid0 = (i0 >= 0) & (i0 < w)
    valid1 = (i1 >= 0) & (i1 < w)
    idx0 = np.clip(i0, 0, max(0, w - 1))
    idx1 = np.clip(i1, 0, max(0, w - 1))

    v0 = arr[:, idx0] * valid0[None, :]
    v1 = arr[:, idx1] * valid1[None, :]
    return (v0 * (1.0 - frac[None, :]) + v1 * frac[None, :]).astype(np.float32)


def composite_behind_subject_callout(
    hdr,
    depth,
    subject_mask,
    tile,
    x,
    y,
    *,
    z_text=0.85,
    hdr_gain=1.6,
    chroma_px=4.0,
    hdr_mode=True,
):
    """AA キャラ被覆マスクでソフィア背後へ大型コールアウト文字を合成する。

    - subject_mask: 0.0（背景）〜1.0（被写体前景）の AA マスク。
    - chroma_px: 文字専用の水平 RGB 色収差（+chroma_px R, 0 G, -chroma_px B）。
    - z_text: depth バッファが渡された場合に書き込む仮想深度（DOF 連携用）。
    - hdr_mode=True: リニア HDR に hdr_gain を乗じて合成（>1.0 でブルーム発火）。
      hdr_mode=False: トーンマップ後 sRGB 空間でブランド色を厳密一致合成。
    """
    H, W = hdr.shape[:2]
    th, tw = tile.alpha.shape[:2]
    if th == 0 or tw == 0 or H == 0 or W == 0:
        return hdr

    chroma = float(chroma_px)
    pad = int(math.ceil(abs(chroma)))
    exp_x = int(x) - pad
    exp_y = int(y)
    exp_w = tw + pad * 2
    exp_h = th

    x0 = max(0, exp_x)
    y0 = max(0, exp_y)
    x1 = min(W, exp_x + exp_w)
    y1 = min(H, exp_y + exp_h)
    if x0 >= x1 or y0 >= y1:
        return hdr

    mask_2d = np.asarray(subject_mask, dtype=np.float32)
    if mask_2d.ndim == 3:
        mask_2d = mask_2d[..., 0]
    bg_vis = 1.0 - np.clip(mask_2d[y0:y1, x0:x1], 0.0, 1.0)

    tile_alpha = np.asarray(tile.alpha[..., 0], dtype=np.float32)
    tile_rgb = np.asarray(tile.rgb, dtype=np.float32)

    if hdr_mode:
        src_rgb = tile_rgb * float(hdr_gain)
    else:
        safe_a = np.maximum(tile_alpha[..., None], 1e-6)
        unpremul = np.where(tile_alpha[..., None] > 1e-6, tile_rgb / safe_a, 0.0)
        src_rgb = linear_to_srgb(unpremul) * tile_alpha[..., None]

    cut_y = slice(y0 - exp_y, y1 - exp_y)
    cut_x = slice(x0 - exp_x, x1 - exp_x)

    shifts = (chroma, 0.0, -chroma)
    max_alpha_out = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)

    is_u8 = hdr.dtype == np.uint8
    for c, dx in enumerate(shifts):
        ch_rgb = _shift_horizontal_2d(src_rgb[..., c], dx, pad, pad)[cut_y, cut_x]
        ch_alpha = _shift_horizontal_2d(tile_alpha, dx, pad, pad)[cut_y, cut_x]
        alpha_out = ch_alpha * bg_vis
        max_alpha_out = np.maximum(max_alpha_out, alpha_out)
        dest_c = hdr[y0:y1, x0:x1, c]
        if is_u8:
            if hdr_mode:
                unpre = np.where(ch_alpha > 1e-6, ch_rgb / np.maximum(ch_alpha, 1e-6), 0.0)
                srgb = np.where(
                    unpre <= 0.0031308,
                    unpre * 12.92,
                    1.055 * np.power(np.maximum(unpre, 0.0), 1.0 / 2.4) - 0.055,
                )
                src_u8 = np.clip(srgb, 0.0, 1.0) * 255.0
                blended = dest_c.astype(np.float32) * (1.0 - alpha_out) + src_u8 * alpha_out
            else:
                # hdr_mode=False では src_rgb がすでにプリマルチプライ済み sRGB [0..1]
                blended = (
                    dest_c.astype(np.float32) * (1.0 - alpha_out)
                    + np.clip(ch_rgb, 0.0, 1.0) * 255.0 * bg_vis
                )
            dest_c[:] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
        else:
            dest_c[:] = dest_c * (1.0 - alpha_out) + ch_rgb * bg_vis

    if depth is not None:
        z_val = np.float32(z_text)
        depth_roi = depth[y0:y1, x0:x1]
        write_mask = max_alpha_out > 0.05
        depth_roi[:] = np.where(write_mask, np.minimum(depth_roi, z_val), depth_roi)

    return hdr


def apply_letterbox(
    rgb_u8,
    *,
    aspect=None,
    slit_open=None,
    center_y=0.5,
    feather_px=0.0,
):
    """SDF アニメーション対応のシネマスコープ黒帯 / 水平スリット開口を適用する。

    入力配列は破壊せずコピーを返すため、3D フレームキャッシュへ一切影響しない。
    開口部外側は純黒 (0, 0, 0) になる。
    """
    out = np.array(rgb_u8, copy=True)
    if out.ndim < 2 or out.shape[0] == 0 or out.shape[1] == 0:
        return out
    if aspect is None and slit_open is None:
        return out

    h, w = out.shape[:2]
    aperture_h = float(h)

    if aspect is not None:
        asp = float(aspect)
        if asp > 0.0:
            frame_aspect = float(w) / float(h)
            if asp > frame_aspect:
                aperture_h = min(aperture_h, float(w) / asp)

    if slit_open is not None:
        slit = max(0.0, min(1.0, float(slit_open)))
        aperture_h = min(aperture_h, float(h) * slit)

    if aperture_h <= 0.0:
        out[...] = 0
        return out
    if aperture_h >= float(h) - 1e-6:
        return out

    y = np.arange(h, dtype=np.float64) + 0.5
    cy = float(center_y) * float(h)
    half_h = 0.5 * aperture_h
    sdf = np.abs(y - cy) - half_h

    feather = float(feather_px)
    if feather <= 0.0:
        outside = sdf > 0.0
        out[outside] = 0
        return out

    t = np.clip(1.0 - sdf / feather, 0.0, 1.0)
    weight = t * t * (3.0 - 2.0 * t)
    outside_hard = sdf >= feather
    inside_hard = sdf <= 0.0

    if np.issubdtype(out.dtype, np.integer):
        scaled = np.rint(out.astype(np.float64) * weight[:, None, None])
        scaled = np.clip(scaled, 0, np.iinfo(out.dtype).max).astype(out.dtype)
        scaled[outside_hard] = 0
        scaled[inside_hard] = out[inside_hard]
        return scaled

    scaled = (out.astype(np.float64) * weight[:, None, None]).astype(out.dtype)
    scaled[outside_hard] = 0
    scaled[inside_hard] = out[inside_hard]
    return scaled
