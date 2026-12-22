"""Arabic text shaping, normalization, and Pillow-based rendering helpers for B1.

Pillow (PIL) is used solely to render Arabic glyph templates, printable sample grids,
and RTL Arabic UI labels because OpenCV's cv2.putText only supports ASCII.
No machine learning or external OCR libraries are used.
"""

from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ARABIC_ALPHABET = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"

_NORMALIZE_MAP: dict[str, str] = {
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ة": "ه",
    "ى": "ي",
    "ؤ": "و",
    "ئ": "ي",
}

# Arabic Presentation Forms-B: char -> (isolated, final, initial, medial)
# None means that contextual form does not exist (non-left-joining letters).
_FORMS: dict[str, tuple[str, Optional[str], Optional[str], Optional[str]]] = {
    "ء": ("\uFE80", None, None, None),
    "آ": ("\uFE81", "\uFE82", None, None),
    "أ": ("\uFE83", "\uFE84", None, None),
    "ؤ": ("\uFE85", "\uFE86", None, None),
    "إ": ("\uFE87", "\uFE88", None, None),
    "ئ": ("\uFE89", "\uFE8A", "\uFE8B", "\uFE8C"),
    "ا": ("\uFE8D", "\uFE8E", None, None),
    "ب": ("\uFE8F", "\uFE90", "\uFE91", "\uFE92"),
    "ة": ("\uFE93", "\uFE94", None, None),
    "ت": ("\uFE95", "\uFE96", "\uFE97", "\uFE98"),
    "ث": ("\uFE99", "\uFE9A", "\uFE9B", "\uFE9C"),
    "ج": ("\uFE9D", "\uFE9E", "\uFE9F", "\uFEA0"),
    "ح": ("\uFEA1", "\uFEA2", "\uFEA3", "\uFEA4"),
    "خ": ("\uFEA5", "\uFEA6", "\uFEA7", "\uFEA8"),
    "د": ("\uFEA9", "\uFEAA", None, None),
    "ذ": ("\uFEAB", "\uFEAC", None, None),
    "ر": ("\uFEAD", "\uFEAE", None, None),
    "ز": ("\uFEAF", "\uFEB0", None, None),
    "س": ("\uFEB1", "\uFEB2", "\uFEB3", "\uFEB4"),
    "ش": ("\uFEB5", "\uFEB6", "\uFEB7", "\uFEB8"),
    "ص": ("\uFEB9", "\uFEBA", "\uFEBB", "\uFEBC"),
    "ض": ("\uFEBD", "\uFEBE", "\uFEBF", "\uFEC0"),
    "ط": ("\uFEC1", "\uFEC2", "\uFEC3", "\uFEC4"),
    "ظ": ("\uFEC5", "\uFEC6", "\uFEC7", "\uFEC8"),
    "ع": ("\uFEC9", "\uFECA", "\uFECB", "\uFECC"),
    "غ": ("\uFECD", "\uFECE", "\uFECF", "\uFED0"),
    "ف": ("\uFED1", "\uFED2", "\uFED3", "\uFED4"),
    "ق": ("\uFED5", "\uFED6", "\uFED7", "\uFED8"),
    "ك": ("\uFED9", "\uFEDA", "\uFEDB", "\uFEDC"),
    "ل": ("\uFEDD", "\uFEDE", "\uFEDF", "\uFEE0"),
    "م": ("\uFEE1", "\uFEE2", "\uFEE3", "\uFEE4"),
    "ن": ("\uFEE5", "\uFEE6", "\uFEE7", "\uFEE8"),
    "ه": ("\uFEE9", "\uFEEA", "\uFEEB", "\uFEEC"),
    "و": ("\uFEED", "\uFEEE", None, None),
    "ى": ("\uFEEF", "\uFEF0", None, None),
    "ي": ("\uFEF1", "\uFEF2", "\uFEF3", "\uFEF4"),
}

_LAM_ALEF_LIGATURES: dict[str, tuple[str, str]] = {
    "آ": ("\uFEF5", "\uFEF6"),  # (isolated, final)
    "أ": ("\uFEF7", "\uFEF8"),
    "إ": ("\uFEF9", "\uFEFA"),
    "ا": ("\uFEFB", "\uFEFC"),
}

_FONT_CANDIDATES_REGULAR = (
    r"C:\Windows\Fonts\tahoma.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\simpo.ttf",
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\arial.ttf",
)

_FONT_CANDIDATES_BOLD = (
    r"C:\Windows\Fonts\tahomabd.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    r"C:\Windows\Fonts\simpbdo.ttf",
    r"C:\Windows\Fonts\timesbd.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
)


def has_arabic(text: str) -> bool:
    """Return True if `text` contains any Arabic Unicode code point."""
    for ch in text:
        cp = ord(ch)
        if (0x0600 <= cp <= 0x06FF) or (0xFE70 <= cp <= 0xFEFF):
            return True
    return False


def _is_arabic_char(ch: str) -> bool:
    cp = ord(ch)
    return (0x0600 <= cp <= 0x06FF) or (0xFE70 <= cp <= 0xFEFF)


def normalize_arabic_word(raw: str) -> str:
    """Strip diacritics/tatweel and normalize variants to the 28-letter grid alphabet."""
    out: list[str] = []
    for ch in raw.strip():
        cp = ord(ch)
        # Skip harakat / tashkeel and tatweel
        if (0x064B <= cp <= 0x065F) or cp in (0x0670, 0x0640):
            continue
        mapped = _NORMALIZE_MAP.get(ch, ch)
        if mapped in ARABIC_ALPHABET:
            out.append(mapped)
    return "".join(out)


def _shape_arabic_token(token: str) -> str:
    """Convert a logical-order Arabic token into connected Presentation Forms-B glyphs."""
    chars = [ch for ch in token if not ((0x064B <= ord(ch) <= 0x065F) or ord(ch) == 0x0670)]
    n = len(chars)
    shaped: list[str] = []
    i = 0
    while i < n:
        ch = chars[i]
        if ch not in _FORMS:
            shaped.append(ch)
            i += 1
            continue

        prev_joins = (
            i > 0
            and chars[i - 1] in _FORMS
            and _FORMS[chars[i - 1]][2] is not None
        )

        # Handle Lam-Alef ligature
        if ch == "ل" and i + 1 < n and chars[i + 1] in _LAM_ALEF_LIGATURES:
            iso_lig, fin_lig = _LAM_ALEF_LIGATURES[chars[i + 1]]
            shaped.append(fin_lig if prev_joins else iso_lig)
            i += 2
            continue

        next_joins = (
            i + 1 < n
            and chars[i + 1] in _FORMS
            and _FORMS[chars[i + 1]][1] is not None
            and _FORMS[ch][2] is not None
        )

        iso, fin, ini, med = _FORMS[ch]
        if prev_joins and next_joins and med is not None:
            shaped.append(med)
        elif prev_joins and fin is not None:
            shaped.append(fin)
        elif next_joins and ini is not None:
            shaped.append(ini)
        else:
            shaped.append(iso)
        i += 1
    return "".join(shaped)


def shape_arabic_rtl(text: str) -> str:
    """Shape Arabic text and reorder runs into visual RTL order for Pillow (without libraqm).

    Pure ASCII/English strings are returned untouched.
    """
    if not has_arabic(text):
        return text

    # Split into alternating Arabic/whitespace vs LTR (ASCII/digit) segments
    segments: list[tuple[bool, str]] = []
    cur: list[str] = []
    cur_ar: Optional[bool] = None

    for ch in text:
        if _is_arabic_char(ch):
            kind = True
        elif ch.isascii() and (ch.isalnum() or ch in "?:-_+/.()"):
            kind = False
        else:
            kind = True if cur_ar is not False else False

        if cur_ar is None or kind == cur_ar:
            cur.append(ch)
            cur_ar = kind
        else:
            segments.append((cur_ar, "".join(cur)))
            cur = [ch]
            cur_ar = kind
    if cur:
        segments.append((bool(cur_ar), "".join(cur)))

    # Convert each Arabic segment (shaped then reversed) and reverse segment order for RTL base
    _paren_mirror = str.maketrans("()[]{}", ")(][}{")
    visual_parts: list[str] = []
    for is_ar, seg in reversed(segments):
        if is_ar:
            # Shape word by word while keeping spaces in place and mirroring brackets
            words_vis = []
            buf: list[str] = []
            for ch in seg:
                if _is_arabic_char(ch):
                    buf.append(ch)
                else:
                    if buf:
                        words_vis.append(_shape_arabic_token("".join(buf))[::-1])
                        buf = []
                    words_vis.append(ch.translate(_paren_mirror))
            if buf:
                words_vis.append(_shape_arabic_token("".join(buf))[::-1])
            visual_parts.append("".join(reversed(words_vis)))
        else:
            visual_parts.append(seg)
    return "".join(visual_parts)


def find_arabic_font(bold: bool = False) -> Path:
    """Return an installed Arabic-capable TrueType font path."""
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REGULAR
    for raw in candidates:
        path = Path(raw)
        if path.is_file():
            return path
    raise FileNotFoundError("No Arabic-capable TrueType font found in C:\\Windows\\Fonts")


@lru_cache(maxsize=32)
def _load_font(font_path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_path, int(size))


def measure_pil_text(
    text: str,
    font_size: int = 16,
    bold: bool = False,
    font_path: Optional[Path] = None,
) -> tuple[int, int]:
    """Measure rendered (width, height) in pixels of shaped Arabic/mixed text."""
    fp = str(font_path or find_arabic_font(bold=bold))
    font = _load_font(fp, font_size)
    display = shape_arabic_rtl(text)
    dummy = Image.new("RGB", (8, 8))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), display, font=font)
    return int(max(1, bbox[2] - bbox[0])), int(max(1, bbox[3] - bbox[1]))


def draw_pil_text_bgr(
    img_bgr: np.ndarray,
    text: str,
    xy: tuple[int, int],
    color_bgr: tuple[int, int, int],
    font_size: int = 16,
    bold: bool = False,
    font_path: Optional[Path] = None,
    anchor_center: bool = False,
) -> np.ndarray:
    """Render shaped RTL Arabic (or mixed) text onto a BGR NumPy image via Pillow."""
    fp = str(font_path or find_arabic_font(bold=bold))
    font = _load_font(fp, font_size)
    display = shape_arabic_rtl(text)
    rgb_color = (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))

    # Render only onto a tight alpha mask crop for fast real-time compositing
    dummy = Image.new("L", (4, 4), 0)
    d0 = ImageDraw.Draw(dummy)
    bbox = d0.textbbox((0, 0), display, font=font)
    tw = max(1, int(bbox[2] - bbox[0]) + 4)
    th = max(1, int(bbox[3] - bbox[1]) + 4)

    mask_img = Image.new("L", (tw, th), 0)
    draw = ImageDraw.Draw(mask_img)
    draw.text((2 - bbox[0], 2 - bbox[1]), display, fill=255, font=font)
    mask = np.asarray(mask_img, dtype=np.float32) / 255.0

    x0, y0 = int(xy[0]), int(xy[1])
    if anchor_center:
        x0 -= tw // 2
        y0 -= th // 2

    h, w = img_bgr.shape[:2]
    ix0 = max(0, x0)
    iy0 = max(0, y0)
    ix1 = min(w, x0 + tw)
    iy1 = min(h, y0 + th)
    if ix1 <= ix0 or iy1 <= iy0:
        return img_bgr

    mx0 = ix0 - x0
    my0 = iy0 - y0
    mx1 = mx0 + (ix1 - ix0)
    my1 = my0 + (iy1 - iy0)

    a = mask[my0:my1, mx0:mx1, None]
    roi = img_bgr[iy0:iy1, ix0:ix1].astype(np.float32)
    col = np.array(color_bgr, dtype=np.float32)[None, None, :]
    img_bgr[iy0:iy1, ix0:ix1] = np.clip(roi * (1.0 - a) + col * a, 0.0, 255.0).astype(np.uint8)
    _ = rgb_color
    return img_bgr


def generate_arabic_puzzle_image(
    grid_rows: list[str],
    words: list[str],
    title: str = "البحث عن الكلمات",
    font_path: Optional[Path] = None,
    cell_px: int = 72,
    border_thickness: int = 5,
    paper_margin: int = 0,
) -> np.ndarray:
    """Render a clean printable isolated-letter Arabic Word Search sheet via Pillow."""
    fp = font_path or find_arabic_font(bold=False)
    fp_bold = find_arabic_font(bold=True)
    rows = len(grid_rows)
    cols = len(grid_rows[0])

    grid_w = cols * cell_px
    grid_h = rows * cell_px
    side_pad = 72
    top_pad = 115
    word_rows = (len(words) + 2) // 3
    bottom_pad = 95 + 42 * max(1, word_rows)

    sheet_w = grid_w + 2 * side_pad
    sheet_h = top_pad + grid_h + bottom_pad

    canvas = Image.new("RGB", (sheet_w, sheet_h), (252, 252, 250))
    draw = ImageDraw.Draw(canvas)

    # Title (outside grid frame)
    title_font = _load_font(str(fp_bold), 36)
    t_disp = shape_arabic_rtl(title)
    tb = draw.textbbox((0, 0), t_disp, font=title_font)
    tx = (sheet_w - (tb[2] - tb[0])) // 2 - tb[0]
    ty = 34 - tb[1]
    draw.text((tx, ty), t_disp, fill=(20, 20, 20), font=title_font)

    # Outer black grid frame
    gx0, gy0 = side_pad, top_pad
    gx1, gy1 = gx0 + grid_w, gy0 + grid_h
    draw.rectangle((gx0, gy0, gx1, gy1), outline=(10, 10, 10), width=border_thickness)

    # Isolated Arabic letters centered inside each cell (clear whitespace valleys for T2)
    letter_font = _load_font(str(fp), int(round(cell_px * 0.56)))
    for r, row_str in enumerate(grid_rows):
        for c, ch in enumerate(row_str):
            if ch not in ARABIC_ALPHABET:
                continue
            bbox = draw.textbbox((0, 0), ch, font=letter_font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            cx = gx0 + c * cell_px + (cell_px - tw) // 2 - bbox[0]
            cy = gy0 + r * cell_px + (cell_px - th) // 2 - bbox[1]
            draw.text((cx, cy), ch, fill=(12, 12, 12), font=letter_font)

    # Word list outside the grid frame (3 columns, RTL order)
    sub_font = _load_font(str(fp_bold), 22)
    sub_disp = shape_arabic_rtl("ابحث عن الكلمات التالية")
    sb = draw.textbbox((0, 0), sub_disp, font=sub_font)
    draw.text((gx1 - (sb[2] - sb[0]) - sb[0], gy1 + 22 - sb[1]), sub_disp, fill=(30, 30, 30), font=sub_font)

    word_font = _load_font(str(fp), 22)
    col_w = grid_w // 3
    for idx, word in enumerate(words):
        wr = idx // 3
        wc = idx % 3
        w_disp = shape_arabic_rtl(word)
        wb = draw.textbbox((0, 0), w_disp, font=word_font)
        rx = gx1 - wc * col_w - (wb[2] - wb[0]) - wb[0]
        ry = gy1 + 66 + wr * 38 - wb[1]
        draw.text((rx, ry), w_disp, fill=(25, 25, 25), font=word_font)

    sheet_bgr = np.asarray(canvas, dtype=np.uint8)[:, :, ::-1].copy()
    if paper_margin > 0:
        desk_w = sheet_w + 2 * paper_margin
        desk_h = sheet_h + 2 * paper_margin
        desk = np.full((desk_h, desk_w, 3), (145, 130, 115), dtype=np.uint8)
        desk[paper_margin:paper_margin + sheet_h, paper_margin:paper_margin + sheet_w] = sheet_bgr
        return desk
    return sheet_bgr
