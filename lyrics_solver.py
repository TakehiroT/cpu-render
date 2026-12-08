"""外部依存ゼロの UAX#50 日本語縦書き組版エンジンと Viterbi DP 顔回避ソルバ。"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageChops, ImageDraw

CANONICAL_HEIGHT = 2160

# UAX#50 準拠の文字分類セット（raqm=False 環境でも決定論的に縦組変換する）
ROTATED_PUNCT: frozenset[str] = frozenset(
    "ー〜～…‥—―–－-「」『』（）【】〈〉《》〔〕［］｛｝()[]{}=＝:：;；→←↔"
)
SHIFTED_PUNCT: frozenset[str] = frozenset("、。，．")
SMALL_KANA: frozenset[str] = frozenset(
    "ぁぃぅぇぉゃゅょっゎァィゥェォャュョッヮヵヶ"
)

# JIS X 4051 ベースの行頭・行末禁則文字
GYOTO_KINSOKU: frozenset[str] = frozenset(
    "、。，．・：；！？ー〜～…‥」』）】〉》〕］｝"
    "ぁぃぅぇぉゃゅょっゎァィゥェォャュョッヮヵヶ"
    ")]}.,!?;:"
)
GYOMATSU_KINSOKU: frozenset[str] = frozenset("「『（【〈《〔［｛([{")

# 縦中横対象（2文字記号ペア & 単独1〜2桁数字）
_TATECHUYOKO_PAIRS: frozenset[str] = frozenset({"!?", "?!", "!!", "??"})
_LATIN_CHAR_RE = re.compile(r"[A-Za-z0-9]")

# text_overlay.ANCHORS と同一のアンカー定義（循環 import を避けるためローカル保持）
_ANCHORS: dict[str, tuple[float, float]] = {
    "center": (0.5, 0.5),
    "top": (0.5, 0.0),
    "bottom": (0.5, 1.0),
    "left": (0.0, 0.5),
    "right": (1.0, 0.5),
    "top_left": (0.0, 0.0),
    "top_right": (1.0, 0.0),
    "bottom_left": (0.0, 1.0),
    "bottom_right": (1.0, 1.0),
}


@dataclass(frozen=True)
class PlacedGlyph:
    """縦書きレイアウト上の1トークン（1文字・縦中横・回転欧文ラン）の配置情報。"""

    text: str
    kind: str
    col: int
    row: int
    x: float
    y: float
    width: float
    height: float
    rotation_deg: float
    offset_x: float
    offset_y: float
    char_start: int
    char_end: int


@dataclass(frozen=True)
class VerticalLayout:
    """縦書き組版の結果（右から左への列配列と全トークンの読み順リスト）。"""

    columns: list[list[PlacedGlyph]]
    glyphs: list[PlacedGlyph]
    width: int
    height: int
    font_size: int
    col_pitch: float
    line_pitch: float


@dataclass(frozen=True)
class LyricSlot:
    """タイトルセーフ内の候補歌詞スロット定義。"""

    name: str
    position: tuple[float, float]
    anchor: str
    vertical: bool
    pref_cost: float


# 画面内10候補タイトルセーフスロット（縦書き左右列・上下横書き・4隅）
CANDIDATE_SLOTS: tuple[LyricSlot, ...] = (
    LyricSlot("bottom_center", (0.50, 0.92), "bottom", False, 0.00),
    LyricSlot("top_center", (0.50, 0.08), "top", False, 0.06),
    LyricSlot("right_col", (0.93, 0.12), "top_right", True, 0.02),
    LyricSlot("left_col", (0.07, 0.12), "top_left", True, 0.03),
    LyricSlot("right_col_mid", (0.93, 0.50), "right", True, 0.04),
    LyricSlot("left_col_mid", (0.07, 0.50), "left", True, 0.05),
    LyricSlot("top_right", (0.93, 0.08), "top_right", False, 0.08),
    LyricSlot("top_left", (0.07, 0.08), "top_left", False, 0.08),
    LyricSlot("bottom_right", (0.93, 0.92), "bottom_right", False, 0.07),
    LyricSlot("bottom_left", (0.07, 0.92), "bottom_left", False, 0.07),
)


def classify_vertical_char(ch: str) -> str:
    """単一文字の UAX#50 縦組分類を返す。"""
    if ch in SHIFTED_PUNCT:
        return "shifted_punct"
    if ch in SMALL_KANA:
        return "small_kana"
    if ch in ROTATED_PUNCT:
        return "rotated_punct"
    if ch.isascii() and (ch.isalnum() or ch in "'.,/+-@#%&*_"):
        return "latin"
    return "upright"


def _tokenize_line(line: str, base_offset: int = 0) -> list[tuple[str, str, int, int]]:
    """改行を含まない1行を (token_text, kind, char_start, char_end) に決定論分割する。"""
    tokens: list[tuple[str, str, int, int]] = []
    n = len(line)
    i = 0
    while i < n:
        ch = line[i]
        # 1. !? / !! / ?! / ?? の縦中横（3文字以上の連続は除外して個別扱い）
        if (
            i + 1 < n
            and line[i : i + 2] in _TATECHUYOKO_PAIRS
            and (i == 0 or line[i - 1] not in "!?")
            and (i + 2 >= n or line[i + 2] not in "!?")
        ):
            tokens.append((line[i : i + 2], "tatechuyoko", base_offset + i, base_offset + i + 2))
            i += 2
            continue

        # 2. 単独の1〜2桁ASCII数字は縦中横（英字や3桁以上の数字に隣接する場合は欧文ランへ）
        if ch.isascii() and ch.isdigit():
            j = i
            while j < n and line[j].isascii() and line[j].isdigit():
                j += 1
            prev_is_latin = i > 0 and line[i - 1].isascii() and line[i - 1].isalpha()
            next_is_latin = j < n and line[j].isascii() and line[j].isalpha()
            if not prev_is_latin and not next_is_latin and 1 <= (j - i) <= 2:
                tokens.append((line[i:j], "tatechuyoko", base_offset + i, base_offset + j))
                i = j
                continue

        # 3. 欧文・3桁以上数字の連続ラン（単語間の単一スペースやハイフンも含める）
        if ch.isascii() and ch.isalnum():
            j = i
            while j < n:
                c = line[j]
                if c.isascii() and (c.isalnum() or c in "'-._/"):
                    j += 1
                elif (
                    c == " "
                    and j + 1 < n
                    and line[j + 1].isascii()
                    and line[j + 1].isalnum()
                ):
                    j += 1
                else:
                    break
            tokens.append((line[i:j], "latin_run", base_offset + i, base_offset + j))
            i = j
            continue

        kind = classify_vertical_char(ch)
        if kind == "latin":
            kind = "latin_run"
        tokens.append((ch, kind, base_offset + i, base_offset + i + 1))
        i += 1
    return tokens


def _break_tokens_with_kinsoku(
    tokens: list[tuple[str, str, int, int]],
    max_chars_per_col: int | None,
) -> list[list[tuple[str, str, int, int]]]:
    """行頭・行末禁則を守りながらトークン列を縦列へ折り返す。"""
    if not tokens:
        return []
    if max_chars_per_col is None or max_chars_per_col <= 0:
        return [list(tokens)]

    cols: list[list[tuple[str, str, int, int]]] = []
    cur: list[tuple[str, str, int, int]] = []

    def is_gyoto(tok: tuple[str, str, int, int]) -> bool:
        return len(tok[0]) == 1 and tok[0] in GYOTO_KINSOKU

    def is_gyomatsu(tok: tuple[str, str, int, int]) -> bool:
        return len(tok[0]) == 1 and tok[0] in GYOMATSU_KINSOKU

    for tok in tokens:
        if len(cur) < max_chars_per_col:
            cur.append(tok)
            continue

        # 行頭禁則: 次の文字が列頭に来られない場合はぶら下げ（追い出し可能なら追い出し）
        if is_gyoto(tok):
            # 句読点・閉じ括弧は1文字までぶら下げを許容し、列頭禁則を確実に防ぐ
            if tok[0] in "、。，．」』）】〉》〕］｝！？" and len(cur) == max_chars_per_col:
                cur.append(tok)
                cols.append(cur)
                cur = []
                continue
            # それ以外の行頭禁則（ー、小書き仮名など）は前トークンを次列へ追い出す
            carry: list[tuple[str, str, int, int]] = [tok]
            while len(cur) > 1 and (is_gyoto(carry[0]) or is_gyomatsu(cur[-1])):
                carry.insert(0, cur.pop())
            cols.append(cur)
            cur = carry
            continue

        # 行末禁則: 現在列の末尾が開き括弧なら次列頭へ送る
        carry = []
        while len(cur) > 1 and is_gyomatsu(cur[-1]):
            carry.insert(0, cur.pop())
        cols.append(cur)
        cur = carry + [tok]

    if cur:
        cols.append(cur)
    return cols


def _measure_latin_advance(text: str, font_size: int, font=None) -> float:
    if font is not None:
        try:
            bbox = font.getbbox(text)
            return float(max(font_size * 0.5, bbox[2] - bbox[0]))
        except Exception:
            pass
    return float(max(font_size * 0.5, len(text) * font_size * 0.56))


def layout_vertical_columns(
    text: str,
    font_size: int,
    *,
    max_chars_per_col: int | None = None,
    col_spacing: float = 0.35,
    char_spacing: float = 0.06,
    font=None,
) -> VerticalLayout:
    """日本語縦書きの列配置を決定論的に計算する（列0が最右列、上から下へ進行）。"""
    font_size = max(1, int(font_size))
    col_pitch = float(font_size) * (1.0 + float(col_spacing))
    line_pitch = float(font_size) * (1.0 + float(char_spacing))

    raw_columns: list[list[tuple[str, str, int, int]]] = []
    cursor = 0
    for part in text.split("\n"):
        toks = _tokenize_line(part, base_offset=cursor)
        cursor += len(part) + 1
        if toks:
            raw_columns.extend(_break_tokens_with_kinsoku(toks, max_chars_per_col))
        else:
            raw_columns.append([])

    if not raw_columns:
        raw_columns = [[]]

    num_cols = len(raw_columns)
    columns: list[list[PlacedGlyph]] = []
    all_glyphs: list[PlacedGlyph] = []
    max_y = float(font_size)

    for col_idx, col_tokens in enumerate(raw_columns):
        # 日本語縦書きは右から左へ列が進む（col 0 が最も右）
        col_center_x = (num_cols - 1 - col_idx) * col_pitch + font_size * 0.5
        y_cursor = 0.0
        placed_col: list[PlacedGlyph] = []

        for row_idx, (tok_text, kind, c_start, c_end) in enumerate(col_tokens):
            if kind == "latin_run":
                run_h = _measure_latin_advance(tok_text, font_size, font=font)
                glyph_h = run_h
                advance_y = run_h + font_size * float(char_spacing)
                rot = 90.0
                off_x, off_y = 0.0, 0.0
            elif kind == "rotated_punct":
                glyph_h = float(font_size)
                advance_y = line_pitch
                rot = 90.0
                off_x, off_y = 0.0, 0.0
            elif kind == "shifted_punct":
                glyph_h = float(font_size)
                advance_y = line_pitch
                rot = 0.0
                # 句読点を em ボックスの右上へ光学シフト
                off_x = font_size * 0.28
                off_y = -font_size * 0.28
            elif kind == "small_kana":
                glyph_h = float(font_size)
                advance_y = line_pitch
                rot = 0.0
                # 小書き仮名をわずかに右上へ寄せる
                off_x = font_size * 0.10
                off_y = -font_size * 0.10
            elif kind == "tatechuyoko":
                glyph_h = float(font_size)
                advance_y = line_pitch
                rot = 0.0
                off_x, off_y = 0.0, 0.0
            else:
                glyph_h = float(font_size)
                advance_y = line_pitch
                rot = 0.0
                off_x, off_y = 0.0, 0.0

            pg = PlacedGlyph(
                text=tok_text,
                kind=kind,
                col=col_idx,
                row=row_idx,
                x=col_center_x,
                y=y_cursor,
                width=float(font_size),
                height=glyph_h,
                rotation_deg=rot,
                offset_x=off_x,
                offset_y=off_y,
                char_start=c_start,
                char_end=c_end,
            )
            placed_col.append(pg)
            all_glyphs.append(pg)
            y_cursor += advance_y

        if col_tokens:
            max_y = max(max_y, y_cursor - font_size * float(char_spacing))
        columns.append(placed_col)

    total_w = max(1, int(math.ceil((num_cols - 1) * col_pitch + font_size)))
    total_h = max(1, int(math.ceil(max_y)))
    return VerticalLayout(
        columns=columns,
        glyphs=all_glyphs,
        width=total_w,
        height=total_h,
        font_size=font_size,
        col_pitch=col_pitch,
        line_pitch=line_pitch,
    )


def _render_glyph_patch(
    font,
    glyph: PlacedGlyph,
    font_size: int,
    stroke: int,
    *,
    with_stroke: bool,
    visible_text: str,
) -> Image.Image | None:
    """単一トークンを余白付きL画像として決定論ラスタライズする。"""
    if not visible_text:
        return None
    sw = stroke if with_stroke else 0
    pad = sw + max(4, font_size // 4)
    dummy = ImageDraw.Draw(Image.new("L", (1, 1)))
    bbox = dummy.textbbox((0, 0), visible_text, font=font, stroke_width=sw)
    bw = max(1, bbox[2] - bbox[0])
    bh = max(1, bbox[3] - bbox[1])
    patch_w = bw + pad * 2
    patch_h = bh + pad * 2
    patch = Image.new("L", (patch_w, patch_h), 0)
    draw = ImageDraw.Draw(patch)
    draw.text(
        (pad - bbox[0], pad - bbox[1]),
        visible_text,
        font=font,
        fill=255,
        stroke_width=sw,
        stroke_fill=255 if with_stroke else None,
    )

    # インク領域にタイトにクロップして中心基準を安定化させる
    ink_box = patch.getbbox()
    if ink_box is None:
        return None
    tight = patch.crop(ink_box)

    if glyph.kind == "tatechuyoko":
        # 縦中横は1列幅に収まるよう横幅を圧縮（高さは維持）
        max_w = max(1, int(round(font_size * 0.96 + sw * 2)))
        if tight.width > max_w:
            tight = tight.resize((max_w, tight.height), Image.Resampling.LANCZOS)
    elif glyph.rotation_deg == 90.0:
        # 時計回り90度回転（Pillow の ROTATE_270）
        tight = tight.transpose(Image.Transpose.ROTATE_270)
    return tight


def _paste_max(canvas: Image.Image, patch: Image.Image, dst_x: int, dst_y: int) -> None:
    """パッチを canvas へ max ブレンド（ImageChops.lighter）で決定論合成する。"""
    cw, ch = canvas.size
    pw, ph = patch.size
    x0 = max(0, dst_x)
    y0 = max(0, dst_y)
    x1 = min(cw, dst_x + pw)
    y1 = min(ch, dst_y + ph)
    if x0 >= x1 or y0 >= y1:
        return
    src_crop = patch.crop((x0 - dst_x, y0 - dst_y, x1 - dst_x, y1 - dst_y))
    dst_crop = canvas.crop((x0, y0, x1, y1))
    merged = ImageChops.lighter(dst_crop, src_crop)
    canvas.paste(merged, (x0, y0))


def _linear_rgb(color) -> np.ndarray:
    value = np.asarray(color, dtype=np.float32)
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def raster_vertical_text(
    font_raster,
    text: str,
    style: Mapping,
    width: int,
    height: int,
    scale: float = 1.0,
    visible: int | None = None,
):
    """日本語縦書きテキストを text_overlay.Tile(rgb, alpha, mask) として決定論ラスタライズする。"""
    from text_overlay import Tile

    font_size = max(1, round(style["size"] * CANONICAL_HEIGHT))
    stroke = round(style["stroke"] * CANONICAL_HEIGHT)
    pad = round(style["padding"] * CANONICAL_HEIGHT)
    shadow = tuple(
        int(v)
        for v in np.rint(
            np.array(style["shadow"], dtype=np.float64)
            * [width / max(1, height), 1.0]
            * CANONICAL_HEIGHT
        )
    )
    font = font_raster.font(font_size)
    layout = layout_vertical_columns(
        text,
        font_size,
        max_chars_per_col=style.get("maxCharsPerCol"),
        col_spacing=style.get("columnSpacing", 0.35),
        char_spacing=style.get("charSpacing", 0.06),
        font=font,
    )

    margin_x = pad + abs(shadow[0]) + stroke + int(math.ceil(font_size * 0.35)) + 2
    margin_y = pad + abs(shadow[1]) + stroke + int(math.ceil(font_size * 0.35)) + 2
    raw_w = max(1, layout.width + margin_x * 2)
    raw_h = max(1, layout.height + margin_y * 2)
    # 4K→1080p→540p の縮小で半画素丸め差を防ぐため8の倍数に揃える
    canvas_size = ((raw_w + 7) // 8 * 8, (raw_h + 7) // 8 * 8)

    fill_img = Image.new("L", canvas_size, 0)
    outline_img = Image.new("L", canvas_size, 0)
    shade_img = Image.new("L", canvas_size, 0)

    for glyph in layout.glyphs:
        if visible is not None:
            if glyph.char_start >= visible:
                continue
            shown_text = glyph.text[: max(0, visible - glyph.char_start)]
        else:
            shown_text = glyph.text
        if not shown_text:
            continue

        cx = margin_x + glyph.x + glyph.offset_x
        cy = margin_y + glyph.y + glyph.height * 0.5 + glyph.offset_y

        p_fill = _render_glyph_patch(
            font, glyph, font_size, stroke, with_stroke=False, visible_text=shown_text
        )
        if p_fill is not None:
            dx = int(round(cx - p_fill.width * 0.5))
            dy = int(round(cy - p_fill.height * 0.5))
            _paste_max(fill_img, p_fill, dx, dy)

        p_out = _render_glyph_patch(
            font, glyph, font_size, stroke, with_stroke=True, visible_text=shown_text
        )
        if p_out is not None:
            dx = int(round(cx - p_out.width * 0.5))
            dy = int(round(cy - p_out.height * 0.5))
            _paste_max(outline_img, p_out, dx, dy)
            _paste_max(shade_img, p_out, dx + shadow[0], dy + shadow[1])

    background = style.get("background")
    panel_img = None
    if background is not None:
        panel_img = Image.new("L", canvas_size, 0)
        ImageDraw.Draw(panel_img).rounded_rectangle(
            (0, 0, canvas_size[0] - 1, canvas_size[1] - 1), radius=pad, fill=255
        )

    target = tuple(
        max(1, round(v * height / CANONICAL_HEIGHT * scale)) for v in canvas_size
    )

    def to_mask(im: Image.Image) -> np.ndarray:
        return (
            np.asarray(im.resize(target, Image.Resampling.LANCZOS), np.float32)[
                ..., None
            ]
            / 255.0
        )

    glyph_m = to_mask(fill_img)
    border_m = to_mask(outline_img)
    shadow_m = to_mask(shade_img)

    rgb = np.zeros((*glyph_m.shape[:2], 3), np.float32)
    alpha = np.zeros_like(glyph_m)

    def over(coverage: np.ndarray, color, opacity: float = 1.0) -> None:
        nonlocal alpha, rgb
        a = coverage * opacity
        rgb = rgb * (1.0 - a) + _linear_rgb(color) * a
        alpha = alpha * (1.0 - a) + a

    if panel_img is not None:
        over(to_mask(panel_img), background[:3], background[3])
    over(shadow_m, style["shadowColor"][:3], style["shadowColor"][3])
    over(border_m, style["strokeColor"])
    over(glyph_m, style["color"])
    return Tile(rgb, alpha, glyph_m)


# ---------------------------------------------------------------------------
# Viterbi DP 顔回避スロットソルバ
# ---------------------------------------------------------------------------


def _slot_bbox(
    slot: LyricSlot,
    width_norm: float,
    height_norm: float,
    margin: float = 0.0,
) -> tuple[float, float, float, float]:
    ax, ay = _ANCHORS[slot.anchor]
    x0 = slot.position[0] - width_norm * ax - margin
    y0 = slot.position[1] - height_norm * ay - margin
    x1 = x0 + width_norm + 2.0 * margin
    y1 = y0 + height_norm + 2.0 * margin
    return (
        max(0.0, min(1.0, x0)),
        max(0.0, min(1.0, y0)),
        max(0.0, min(1.0, x1)),
        max(0.0, min(1.0, y1)),
    )


def _rect_overlap_ratio(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """矩形 a の面積に対する a∩b の被覆率 [0, 1] を返す。"""
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    area_a = max(1e-12, (a[2] - a[0]) * (a[3] - a[1]))
    return float(((ix1 - ix0) * (iy1 - iy0)) / area_a)


def _get_frame_entry(container, frame: int):
    if container is None:
        return None
    if isinstance(container, Mapping):
        return container.get(frame)
    if 0 <= frame < len(container):
        return container[frame]
    return None


def _normalize_bboxes(entry) -> list[tuple[float, float, float, float]]:
    if entry is None:
        return []
    if (
        isinstance(entry, (tuple, list, np.ndarray))
        and len(entry) == 4
        and all(isinstance(v, (int, float, np.floating, np.integer)) for v in entry)
    ):
        return [(float(entry[0]), float(entry[1]), float(entry[2]), float(entry[3]))]
    out: list[tuple[float, float, float, float]] = []
    for box in entry:
        if box is not None and len(box) == 4:
            out.append((float(box[0]), float(box[1]), float(box[2]), float(box[3])))
    return out


def _mask_overlap_ratio(
    mask: np.ndarray,
    rect: tuple[float, float, float, float],
) -> float:
    arr = np.asarray(mask, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    h, w = arr.shape[:2]
    if h == 0 or w == 0:
        return 0.0
    x0 = max(0, min(w, int(math.floor(rect[0] * w))))
    y0 = max(0, min(h, int(math.floor(rect[1] * h))))
    x1 = max(x0 + 1, min(w, int(math.ceil(rect[2] * w))))
    y1 = max(y0 + 1, min(h, int(math.ceil(rect[3] * h))))
    if x0 >= x1 or y0 >= y1:
        return 0.0
    return float(np.mean(np.clip(arr[y0:y1, x0:x1], 0.0, 1.0)))


def _transition_cost(
    prev_slot: LyricSlot,
    curr_slot: LyricSlot,
    base_penalty: float,
) -> float:
    if prev_slot.name == curr_slot.name:
        return 0.0
    dx = curr_slot.position[0] - prev_slot.position[0]
    dy = curr_slot.position[1] - prev_slot.position[1]
    dist = math.hypot(dx, dy)
    orient_pen = 0.25 if prev_slot.vertical != curr_slot.vertical else 0.0
    return float(base_penalty * (0.5 + dist + orient_pen))


def _unpack_cue(cue) -> tuple[int, int, str, float, float]:
    if isinstance(cue, Mapping):
        return (
            int(cue["start_f"]),
            int(cue["end_f"]),
            str(cue.get("text", "")),
            float(cue["width_norm"]),
            float(cue["height_norm"]),
        )
    start_f, end_f, text, width_norm, height_norm = cue
    return int(start_f), int(end_f), str(text), float(width_norm), float(height_norm)


def solve_lyric_slots(
    cues: Sequence,
    face_bboxes=None,
    char_coverage=None,
    *,
    slots: Sequence[LyricSlot] = CANDIDATE_SLOTS,
    face_margin: float = 0.02,
    w_face: float = 100.0,
    w_body: float = 10.0,
    w_pref: float = 1.0,
    transition_penalty: float = 1.5,
    face_agg: str = "max",
    backdrop_threshold: float = 0.05,
    pinned_slots: Mapping[int, int | str] | None = None,
    prefer_vertical: bool = False,
) -> list[dict]:
    """Viterbi DP で全歌詞キューの顔回避最適固定スロットを決定論的に解く。"""
    slot_list = list(slots)
    num_cues = len(cues)
    num_slots = len(slot_list)
    if num_cues == 0 or num_slots == 0:
        return []

    name_to_idx = {s.name: idx for idx, s in enumerate(slot_list)}
    pinned_map: dict[int, int] = {}
    if pinned_slots:
        for cue_idx, target in pinned_slots.items():
            ci = int(cue_idx)
            if isinstance(target, str):
                if target not in name_to_idx:
                    raise ValueError(f"未知のスロット名です: {target}")
                pinned_map[ci] = name_to_idx[target]
            else:
                si = int(target)
                if not 0 <= si < num_slots:
                    raise ValueError(f"スロット番号が範囲外です: {si}")
                pinned_map[ci] = si

    # 各キュー × 各スロットのコストと重なり量を事前計算
    unary_cost = np.zeros((num_cues, num_slots), dtype=np.float64)
    face_ov = np.zeros((num_cues, num_slots), dtype=np.float64)
    body_ov = np.zeros((num_cues, num_slots), dtype=np.float64)
    slot_bboxes: list[list[tuple[float, float, float, float]]] = []

    for ci, raw_cue in enumerate(cues):
        start_f, end_f, _text, w_norm, h_norm = _unpack_cue(raw_cue)
        frames = range(start_f, max(start_f + 1, end_f))
        cue_rects: list[tuple[float, float, float, float]] = []

        for si, slot in enumerate(slot_list):
            rect_tight = _slot_bbox(slot, w_norm, h_norm, margin=0.0)
            rect_margin = _slot_bbox(slot, w_norm, h_norm, margin=face_margin)
            cue_rects.append(rect_tight)

            f_vals: list[float] = []
            b_vals: list[float] = []
            for fr in frames:
                f_entry = _normalize_bboxes(_get_frame_entry(face_bboxes, fr))
                if f_entry:
                    # 複数顔・スプリット画面の全顔矩形との重なりを合算（上限1.0）
                    ov_sum = min(
                        1.0,
                        sum(_rect_overlap_ratio(rect_margin, fb) for fb in f_entry),
                    )
                    f_vals.append(ov_sum)
                else:
                    f_vals.append(0.0)

                c_entry = _get_frame_entry(char_coverage, fr)
                if c_entry is None:
                    b_vals.append(0.0)
                elif isinstance(c_entry, np.ndarray) and c_entry.ndim >= 2:
                    b_vals.append(_mask_overlap_ratio(c_entry, rect_tight))
                else:
                    c_boxes = _normalize_bboxes(c_entry)
                    b_vals.append(
                        min(
                            1.0,
                            sum(_rect_overlap_ratio(rect_tight, cb) for cb in c_boxes),
                        )
                    )

            if face_agg == "mean":
                f_score = float(sum(f_vals) / max(1, len(f_vals)))
            else:
                f_score = float(max(f_vals)) if f_vals else 0.0
            b_score = float(sum(b_vals) / max(1, len(b_vals))) if b_vals else 0.0

            pref = slot.pref_cost
            if prefer_vertical and slot.vertical:
                pref -= 0.03

            face_ov[ci, si] = f_score
            body_ov[ci, si] = b_score
            unary_cost[ci, si] = w_face * f_score + w_body * b_score + w_pref * pref

        slot_bboxes.append(cue_rects)

    # 遷移コスト行列
    trans = np.zeros((num_slots, num_slots), dtype=np.float64)
    for sp in range(num_slots):
        for sc in range(num_slots):
            trans[sp, sc] = _transition_cost(
                slot_list[sp], slot_list[sc], transition_penalty
            )

    # 決定論 Viterbi DP（同コスト時は小さいスロット番号を優先）
    dp = np.full((num_cues, num_slots), math.inf, dtype=np.float64)
    back = np.zeros((num_cues, num_slots), dtype=np.int64)

    for si in range(num_slots):
        if 0 in pinned_map and pinned_map[0] != si:
            continue
        dp[0, si] = unary_cost[0, si]

    for ci in range(1, num_cues):
        for si in range(num_slots):
            if ci in pinned_map and pinned_map[ci] != si:
                continue
            best_val = math.inf
            best_prev = 0
            u_cost = unary_cost[ci, si]
            for sp in range(num_slots):
                prev_val = dp[ci - 1, sp]
                if not math.isfinite(prev_val):
                    continue
                cand = prev_val + trans[sp, si] + u_cost
                if cand < best_val:
                    best_val = cand
                    best_prev = sp
            dp[ci, si] = best_val
            back[ci, si] = best_prev

    # 最終キューの最適スロットを選択（同コスト時は小さいスロット番号）
    chosen = [0] * num_cues
    best_last = 0
    best_last_val = math.inf
    for si in range(num_slots):
        if dp[num_cues - 1, si] < best_last_val:
            best_last_val = dp[num_cues - 1, si]
            best_last = si
    chosen[num_cues - 1] = best_last
    for ci in range(num_cues - 2, -1, -1):
        chosen[ci] = int(back[ci + 1, chosen[ci + 1]])

    results: list[dict] = []
    for ci in range(num_cues):
        si = chosen[ci]
        slot = slot_list[si]
        # 全スロットで重なりが閾値を超えている場合は背景座布団（needsBackdrop）を要求
        min_all_overlap = float(np.min(np.maximum(face_ov[ci], body_ov[ci])))
        needs_backdrop = bool(min_all_overlap > backdrop_threshold)
        results.append(
            {
                "cue_index": ci,
                "slot_index": si,
                "slot": slot.name,
                "position": [slot.position[0], slot.position[1]],
                "anchor": slot.anchor,
                "vertical": slot.vertical,
                "bbox": list(slot_bboxes[ci][si]),
                "face_overlap": float(face_ov[ci, si]),
                "body_overlap": float(body_ov[ci, si]),
                "cost": float(unary_cost[ci, si]),
                "pinned": ci in pinned_map,
                "needsBackdrop": needs_backdrop,
            }
        )
    return results
