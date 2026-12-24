"""B1 Classical CV Arabic Letter Recognition (Two-Step Classification).

Step 1: Separate letter body from dots using Connected Components, count dots and
        determine their position (above / below) relative to the body centroid.
Step 2: Match the normalized body against multi-font Pillow-rendered body templates
        via exact NCC, then resolve the final letter from dot count and position.

Zero machine learning, deep learning, or external OCR engines are used.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .arabic_render import ARABIC_ALPHABET
from .ocr import (
    EMPTY_FEATURES,
    CellPrediction,
    GridReadResult,
    LetterFeatures,
    _compute_features,
    _normalize_mask,
    _zero_mean_unit_norm,
)

# Canonical body glyphs (one representative per distinct Arabic isolated body shape).
# Grouped letters share a body shape and are disambiguated strictly by dot count & position.
BODY_GROUPS: dict[str, str] = {
    "ALEF": "ا",
    "BA": "ب",
    "NOON": "ن",
    "YA": "ي",
    "HA": "ح",
    "DAL": "د",
    "RA": "ر",
    "SEEN": "س",
    "SAD": "ص",
    "TAH": "ط",
    "AIN": "ع",
    "FA": "ف",
    "QAF": "ق",
    "KAF": "ك",
    "LAM": "ل",
    "MEEM": "م",
    "HEH": "ه",
    "WAW": "و",
}

# Clean expected (body_groups_tuple, dots_above, dots_below) for all 28 isolated Arabic letters.
# Secondary body groups in the tuple allow cross-font robustness within related families.
ARABIC_LETTER_SIGNATURES: dict[str, tuple[tuple[str, ...], int, int]] = {
    "ا": (("ALEF",), 0, 0),
    "ب": (("BA",), 0, 1),
    "ت": (("BA",), 2, 0),
    "ث": (("BA",), 3, 0),
    "ج": (("HA",), 0, 1),
    "ح": (("HA",), 0, 0),
    "خ": (("HA",), 1, 0),
    "د": (("DAL",), 0, 0),
    "ذ": (("DAL",), 1, 0),
    "ر": (("RA",), 0, 0),
    "ز": (("RA",), 1, 0),
    "س": (("SEEN",), 0, 0),
    "ش": (("SEEN",), 3, 0),
    "ص": (("SAD",), 0, 0),
    "ض": (("SAD",), 1, 0),
    "ط": (("TAH",), 0, 0),
    "ظ": (("TAH",), 1, 0),
    "ع": (("AIN",), 0, 0),
    "غ": (("AIN",), 1, 0),
    "ف": (("FA", "QAF"), 1, 0),
    "ق": (("QAF", "FA"), 2, 0),
    "ك": (("KAF",), 0, 0),
    "ل": (("LAM",), 0, 0),
    "م": (("MEEM",), 0, 0),
    "ن": (("NOON", "BA"), 1, 0),
    "ه": (("HEH",), 0, 0),
    "و": (("WAW",), 0, 0),
    "ي": (("YA",), 0, 2),
}

# Expected enclosed holes for Arabic isolated bodies
BODY_EXPECTED_HOLES: dict[str, set[int]] = {
    g: {0} for g in BODY_GROUPS
}
for _g in ("SAD", "TAH", "FA", "QAF", "MEEM", "HEH", "WAW"):
    BODY_EXPECTED_HOLES[_g] = {1}

DEFAULT_ARABIC_FONTS: tuple[tuple[str, str], ...] = (
    ("TAHOMA", r"C:\Windows\Fonts\tahoma.ttf"),
    ("TAHOMA_BOLD", r"C:\Windows\Fonts\tahomabd.ttf"),
    ("SEGOEUI", r"C:\Windows\Fonts\segoeui.ttf"),
    ("CALIBRI", r"C:\Windows\Fonts\calibri.ttf"),
    ("SIMPO", r"C:\Windows\Fonts\simpo.ttf"),
    ("TIMES", r"C:\Windows\Fonts\times.ttf"),
    ("ARIAL", r"C:\Windows\Fonts\arial.ttf"),
    ("ARIAL_BOLD", r"C:\Windows\Fonts\arialbd.ttf"),
)


@dataclass(frozen=True)
class ArabicSegmentation:
    """Result of Step 1: Connected Components separation of Arabic body and dots."""

    body_patch: np.ndarray       # 32x32 normalized body-only image
    body_mask: np.ndarray        # full cropped cell binary mask of body (255)
    dots_mask: np.ndarray        # full cropped cell binary mask of dots (255)
    dots_above: int
    dots_below: int
    dot_position: str            # "none", "above", "below", "mixed"
    raw_dot_components: int
    features: LetterFeatures
    has_letter: bool
    has_kaf_mark: bool = False
    bot_right_half_ink: float = 0.0


def _estimate_blob_dot_count(
    comp_mask: np.ndarray,
    comp_w: int,
    comp_h: int,
    rel_area: float,
    body_max_dim: float,
    num_side_comps: int,
) -> int:
    """Count 1, 2, or 3 dots in a single connected component (handles merged font dots)."""
    aspect = float(comp_w) / float(max(1, comp_h))
    # Two adjacent horizontal dots fuse into a wide bar (e.g., 6x3, 11x6, 12x8)
    # Require comp_w >= 5 so a tiny 3x2 single dot at low res is never miscounted as 2.
    if comp_w >= 5 and aspect >= 1.55:
        return 2
    # Merged triangular 3-dot blob (ش, ث) at 48px warp or low resolution:
    # bottom-heavy triangle (1 dot above, 2 below) unlike a symmetric blurred single dot.
    if (
        num_side_comps == 1
        and rel_area >= 0.085
        and comp_w >= max(6, int(0.18 * body_max_dim))
        and comp_h >= max(5, int(0.15 * body_max_dim))
        and aspect <= 1.55
    ):
        mid = max(1, comp_h // 2)
        top_ink = int(np.count_nonzero(comp_mask[:mid, :]))
        bot_ink = int(np.count_nonzero(comp_mask[mid:, :]))
        if bot_ink >= 1.35 * max(1, top_ink) or (aspect >= 1.32 and comp_h >= 6):
            return 3
    return 1


def segment_arabic_cell(
    cell_bin: np.ndarray,
    patch_size: int = 32,
    crop_margin_ratio: float = 0.06,
) -> ArabicSegmentation:
    """Separate an isolated Arabic letter cell into body mask + dot mask & count dots."""
    empty_patch = np.zeros((patch_size, patch_size), dtype=np.uint8)
    if cell_bin is None or cell_bin.size == 0:
        empty_m = np.zeros((1, 1), dtype=np.uint8)
        return ArabicSegmentation(
            body_patch=empty_patch,
            body_mask=empty_m,
            dots_mask=empty_m,
            dots_above=0,
            dots_below=0,
            dot_position="none",
            raw_dot_components=0,
            features=EMPTY_FEATURES,
            has_letter=False,
        )

    h, w = cell_bin.shape[:2]
    margin = int(round(crop_margin_ratio * min(h, w))) if crop_margin_ratio > 0 else 0
    if margin > 0 and h > 2 * margin + 6 and w > 2 * margin + 6:
        cropped = cell_bin[margin:h - margin, margin:w - margin]
    else:
        cropped = cell_bin

    ch, cw = cropped.shape[:2]
    binary = np.where(cropped > 0, np.uint8(255), np.uint8(0))
    body_mask = np.zeros_like(binary)
    dots_mask = np.zeros_like(binary)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if num_labels <= 1:
        return ArabicSegmentation(
            body_patch=empty_patch,
            body_mask=body_mask,
            dots_mask=dots_mask,
            dots_above=0,
            dots_below=0,
            dot_position="none",
            raw_dot_components=0,
            features=EMPTY_FEATURES,
            has_letter=False,
        )

    cell_area = float(ch * cw)
    # Dot-safe minimum area so small 3x3 Tahoma/SegoeUI dots remain detectable at 48-96px cells
    min_dot_area = max(3, int(0.0008 * cell_area))
    min_body_area = max(10, int(0.008 * cell_area))
    cx_cell = 0.5 * cw
    cy_cell = 0.5 * ch

    comps = []
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_dot_area:
            continue

        touches_tb = (y == 0) or (y + bh >= ch)
        touches_lr = (x == 0) or (x + bw >= cw)
        if touches_tb and ((bh <= 2 and bw >= 5) or (bw >= 0.65 * cw and bh <= max(5, int(0.18 * ch)))):
            continue
        if touches_lr and ((bw <= 2 and bh >= 5) or (bh >= 0.65 * ch and bw <= max(5, int(0.18 * cw)))):
            continue

        cx = float(centroids[lbl, 0])
        cy = float(centroids[lbl, 1])
        dist = float(np.hypot(cx - cx_cell, cy - cy_cell))
        # Reject left/right border corner clutter, but preserve top/bottom dots aligned with the cell center
        if touches_lr and dist > 0.44 * min(ch, cw) and area < 0.08 * cell_area:
            continue

        score = float(area) / (1.0 + 0.05 * dist)
        comps.append((lbl, score, x, y, bw, bh, area, cx, cy))

    body_candidates = [c for c in comps if c[6] >= min_body_area]
    if not body_candidates:
        return ArabicSegmentation(
            body_patch=empty_patch,
            body_mask=body_mask,
            dots_mask=dots_mask,
            dots_above=0,
            dots_below=0,
            dot_position="none",
            raw_dot_components=0,
            features=EMPTY_FEATURES,
            has_letter=False,
        )

    body_candidates.sort(key=lambda item: item[1], reverse=True)
    p_lbl, _, bx, by, bbw, bbh, b_area, b_cx, b_cy = body_candidates[0]
    bx0, by0, bx1, by1 = bx, by, bx + bbw, by + bbh
    body_labels = [p_lbl]
    body_max_dim = float(max(bbw, bbh))

    # Window around the body to collect Kaf inner mark or dots
    x_pad = max(6, int(round(0.35 * bbw)))
    y_pad = max(10, int(round(1.05 * body_max_dim)))

    above_blobs = []
    below_blobs = []
    raw_dot_count = 0
    has_kaf_mark = False
    is_alef_body = (bbw / float(max(1, bbh))) < 0.34

    for lbl, _, x, y, bw, bh, area, cx, cy in comps:
        if lbl == p_lbl:
            continue
        if not (
            x <= bx1 + x_pad
            and x + bw >= bx0 - x_pad
            and y <= by1 + y_pad
            and y + bh >= by0 - y_pad
        ):
            continue

        rel_area = float(area) / float(max(1, b_area))
        # Ignore Hamza floating directly above a narrow vertical Alif stem (أ)
        is_alef_hamza = (
            is_alef_body
            and cy < (by0 + 0.10 * bbh)
            and abs(cx - b_cx) <= max(6.0, 1.5 * bbw)
        )
        if is_alef_hamza:
            continue

        # Kaf (ك) inner hamza mark inside the upper/mid L-bowl of a tall body
        inside_kaf_box = (
            (bx0 - 0.05 * bbw) <= cx <= (bx1 - 0.15 * bbw)
            and (by0 + 0.05 * bbh) <= cy <= (by0 + 0.78 * bbh)
        )
        is_kaf_mark = bbh >= 0.85 * bbw and (
            (
                rel_area >= 0.14
                and bh >= 0.30 * bbh
                and bh >= 1.15 * bw
                and (by0 - 0.15 * bbh) <= cy <= by1
            )
            or (
                inside_kaf_box
                and rel_area >= 0.09
                and bh >= 0.22 * bbh
                and bw >= 4
                and bh >= 4
            )
        )
        # Large broken body stroke (e.g., due to heavy threshold or thin serif)
        is_body_piece = rel_area >= 0.38

        if is_kaf_mark or is_body_piece:
            if is_kaf_mark:
                has_kaf_mark = True
            body_labels.append(lbl)
            bx0 = min(bx0, x)
            by0 = min(by0, y)
            bx1 = max(bx1, x + bw)
            by1 = max(by1, y + bh)
            continue

        # Otherwise treat as a dot component
        dots_mask[labels == lbl] = 255
        raw_dot_count += 1
        dy = cy - b_cy
        entry = (lbl, x, y, bw, bh, rel_area, cx, cy)
        if dy < -0.10 * bbh:
            above_blobs.append(entry)
        else:
            below_blobs.append(entry)

    for lbl in body_labels:
        body_mask[labels == lbl] = 255

    dots_above = 0
    for lbl, x, y, bw, bh, rel_area, _, _ in above_blobs:
        c_mask = (labels[y:y + bh, x:x + bw] == lbl)
        dots_above += _estimate_blob_dot_count(
            c_mask, bw, bh, rel_area, body_max_dim, len(above_blobs)
        )

    dots_below = 0
    for lbl, x, y, bw, bh, rel_area, _, _ in below_blobs:
        c_mask = (labels[y:y + bh, x:x + bw] == lbl)
        dots_below += _estimate_blob_dot_count(
            c_mask, bw, bh, rel_area, body_max_dim, len(below_blobs)
        )

    dots_above = min(3, dots_above)
    dots_below = min(3, dots_below)

    if dots_above == 0 and dots_below == 0:
        dot_pos = "none"
    elif dots_above > 0 and dots_below == 0:
        dot_pos = "above"
    elif dots_below > 0 and dots_above == 0:
        dot_pos = "below"
    else:
        dot_pos = "mixed"

    tight_body = body_mask[by0:by1, bx0:bx1]
    tbh, tbw = tight_body.shape[:2]
    bot_right_half_ink = (
        float((tight_body[int(0.60 * tbh):, tbw // 2:] > 0).mean())
        if tbh >= 3 and tbw >= 3
        else 0.0
    )
    features = _compute_features(tight_body)
    body_patch = _normalize_mask(tight_body, patch_size=patch_size)
    return ArabicSegmentation(
        body_patch=body_patch,
        body_mask=body_mask,
        dots_mask=dots_mask,
        dots_above=dots_above,
        dots_below=dots_below,
        dot_position=dot_pos,
        raw_dot_components=raw_dot_count,
        features=features,
        has_letter=True,
        has_kaf_mark=has_kaf_mark,
        bot_right_half_ink=bot_right_half_ink,
    )


def visualize_body_and_dots(cell_bin: np.ndarray) -> np.ndarray:
    """Visualize segmented body in blue and dots in red on a white cell background."""
    seg = segment_arabic_cell(cell_bin, patch_size=32, crop_margin_ratio=0.04)
    h, w = seg.body_mask.shape[:2]
    vis = np.full((h, w, 3), 255, dtype=np.uint8)
    vis[seg.body_mask > 0] = (200, 100, 30)   # blue body
    vis[seg.dots_mask > 0] = (40, 40, 225)    # red dots
    return vis


class ArabicTemplateBank:
    """Multi-font classical body-only template bank for the 28 isolated Arabic letters."""

    lang = "ar"

    def __init__(
        self,
        patch_size: int = 32,
        fonts: tuple[tuple[str, str], ...] = DEFAULT_ARABIC_FONTS,
    ):
        self.patch_size = patch_size
        self.fonts = [(name, path) for name, path in fonts if Path(path).is_file()]
        if not self.fonts:
            raise FileNotFoundError("No Arabic TrueType fonts found for ArabicTemplateBank")
        self.templates: dict[str, list[np.ndarray]] = {}
        self._flat_matrix: np.ndarray = np.empty((0, patch_size * patch_size), dtype=np.float32)
        self._group_slices: dict[str, tuple[int, int]] = {}
        self._build()

    def _render_body_template(self, glyph: str, font_path: str, font_size: int) -> Optional[np.ndarray]:
        canvas = Image.new("L", (112, 112), 0)
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.truetype(font_path, font_size)
        bbox = draw.textbbox((0, 0), glyph, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(
            ((112 - tw) // 2 - bbox[0], (112 - th) // 2 - bbox[1]),
            glyph,
            fill=255,
            font=font,
        )
        arr = np.asarray(canvas, dtype=np.uint8)
        _, binary = cv2.threshold(arr, 96, 255, cv2.THRESH_BINARY)
        seg = segment_arabic_cell(binary, patch_size=self.patch_size, crop_margin_ratio=0.0)
        return seg.body_patch if seg.has_letter else None

    def _build(self) -> None:
        all_rows: list[np.ndarray] = []
        cursor = 0
        for group_name, glyph in BODY_GROUPS.items():
            variants: list[np.ndarray] = []
            for _, font_path in self.fonts:
                for font_size in (54, 66):
                    tmpl = self._render_body_template(glyph, font_path, font_size)
                    if tmpl is not None:
                        variants.append(tmpl)
            self.templates[group_name] = variants
            start = cursor
            for tmpl in variants:
                all_rows.append(tmpl.astype(np.float32).ravel())
                cursor += 1
            self._group_slices[group_name] = (start, cursor)

        raw_mat = np.vstack(all_rows).astype(np.float32)
        self._flat_matrix = _zero_mean_unit_norm(raw_mat)

    def match_body_ncc(self, body_patch: np.ndarray) -> dict[str, float]:
        """Return max exact TM_CCOEFF_NORMED NCC score per Arabic body group."""
        vec = _zero_mean_unit_norm(body_patch.astype(np.float32).ravel())
        all_scores = self._flat_matrix @ vec
        return {
            group: float(all_scores[s:e].max())
            for group, (s, e) in self._group_slices.items()
        }


def _adjust_body_scores(
    raw_body: dict[str, float],
    features: LetterFeatures,
    has_kaf_mark: bool = False,
    bot_right_half_ink: float = 0.0,
    has_dots: bool = False,
) -> dict[str, float]:
    """Apply lightweight classical geometry cues (holes, aspect ratio, Kaf mark, Dal/Ra, Fa/Qaf/Waw)."""
    adj = dict(raw_body)
    ar = features.aspect_ratio

    # Alef (ا) is a tall narrow vertical stroke
    if ar > 0.0:
        if ar < 0.34:
            adj["ALEF"] += 0.14
            for wide_g in ("BA", "SEEN", "SAD", "TAH", "FA", "QAF", "KAF", "LAM"):
                adj[wide_g] -= 0.08
        elif ar > 0.52:
            adj["ALEF"] -= 0.14

    # Enclosed loop hole consistency (ص ض ط ظ ف ق م ه و typically have 1 hole)
    for g, exp_holes in BODY_EXPECTED_HOLES.items():
        if features.num_holes in exp_holes:
            if features.num_holes >= 1:
                adj[g] += 0.035
        else:
            if features.num_holes >= 1 and 0 in exp_holes:
                adj[g] -= 0.06
            elif features.num_holes == 0 and 0 not in exp_holes:
                adj[g] -= 0.030

    # Kaf inner hamza mark cleanly separates ك from ل / ر when no external dots exist
    if has_kaf_mark and not has_dots:
        adj["KAF"] += 0.14
        adj["LAM"] -= 0.08
        adj["RA"] -= 0.08

    # Dal (د) vs Ra (ر): Dal sits heavy in the bottom-right bend; Ra curves left
    if features.num_holes == 0 and 0.58 <= ar <= 1.05:
        if bot_right_half_ink >= 0.56:
            adj["DAL"] += 0.045
            adj["RA"] -= 0.040
        elif bot_right_half_ink <= 0.44:
            adj["RA"] += 0.035
            adj["DAL"] -= 0.035

    # Fa (ف) vs Qaf (ق) vs Waw (و) aspect ratio separation
    if ar >= 1.32:
        adj["FA"] += 0.045
        adj["QAF"] -= 0.045
        adj["WAW"] -= 0.055
    elif 0.0 < ar <= 0.88:
        adj["FA"] -= 0.050

    return adj


def _dot_compatibility_bonus(
    obs_above: int,
    obs_below: int,
    exp_above: int,
    exp_below: int,
) -> float:
    """Score dot count & vertical position agreement in Step 2 of two-step classification."""
    if obs_above == exp_above and obs_below == exp_below:
        return 0.26

    # Same vertical side, off by 1 dot (handles 2<->3 or blurred/merged double dots)
    if obs_below == 0 and exp_below == 0 and obs_above > 0 and exp_above > 0:
        if abs(obs_above - exp_above) == 1:
            return 0.06
        return -0.10
    if obs_above == 0 and exp_above == 0 and obs_below > 0 and exp_below > 0:
        if abs(obs_below - exp_below) == 1:
            return 0.06
        return -0.10

    # Single dot lost to blur/low-res: keep plausible as rank-2/3 candidate for tolerant search
    if obs_above == 0 and obs_below == 0 and (exp_above + exp_below) == 1:
        return -0.08

    # Multiple dots lost
    if obs_above == 0 and obs_below == 0 and (exp_above + exp_below) >= 2:
        return -0.18

    # Wrong side (e.g., ج vs خ, ب vs ت/ن) or conflicting mixed dots
    return -0.24


def classify_arabic_cell_detailed(
    cell_bin: np.ndarray,
    row: int,
    col: int,
    bank: ArabicTemplateBank,
    use_secondary_features: bool = True,
) -> tuple[CellPrediction, ArabicSegmentation]:
    """Classify one Arabic cell via Step 1 (body/dots) + Step 2 (template + dot resolution)."""
    seg = segment_arabic_cell(cell_bin, patch_size=bank.patch_size)
    if not seg.has_letter:
        fallback = (("؟", 0.0), ("؟", 0.0), ("؟", 0.0))
        return (
            CellPrediction(
                row=row,
                col=col,
                letter="؟",
                confidence=0.0,
                margin=0.0,
                candidates=fallback,
                raw_candidates=fallback,
                features=seg.features,
            ),
            seg,
        )

    raw_body = bank.match_body_ncc(seg.body_patch)
    body_scores = (
        _adjust_body_scores(
            raw_body,
            seg.features,
            has_kaf_mark=seg.has_kaf_mark,
            bot_right_half_ink=seg.bot_right_half_ink,
            has_dots=(seg.dots_above + seg.dots_below) > 0,
        )
        if use_secondary_features
        else raw_body
    )

    raw_letter_scores: dict[str, float] = {}
    final_letter_scores: dict[str, float] = {}
    for ch in ARABIC_ALPHABET:
        groups, exp_above, exp_below = ARABIC_LETTER_SIGNATURES[ch]
        best_raw = max(raw_body[g] for g in groups)
        best_body = max(body_scores[g] for g in groups)
        dot_bonus = _dot_compatibility_bonus(seg.dots_above, seg.dots_below, exp_above, exp_below)
        raw_letter_scores[ch] = float(best_raw)
        final_letter_scores[ch] = float(best_body + dot_bonus)

    raw_sorted = sorted(raw_letter_scores.items(), key=lambda kv: kv[1], reverse=True)
    raw_top3 = tuple((ch, float(min(1.0, max(-1.0, sc)))) for ch, sc in raw_sorted[:3])

    final_sorted = sorted(final_letter_scores.items(), key=lambda kv: kv[1], reverse=True)
    margin = float(final_sorted[0][1] - final_sorted[1][1]) if len(final_sorted) > 1 else 0.0
    # Rescale bonus-augmented confidence into [0, 1] smoothly for downstream tolerant search
    final_top3 = tuple(
        (ch, float(min(1.0, max(0.0, sc / 1.26)))) for ch, sc in final_sorted[:3]
    )
    top1_letter, top1_conf = final_top3[0]

    pred = CellPrediction(
        row=row,
        col=col,
        letter=top1_letter,
        confidence=float(top1_conf),
        margin=float(margin / 1.26),
        candidates=final_top3,
        raw_candidates=raw_top3,
        features=seg.features,
    )
    return pred, seg


def classify_arabic_cell(
    cell_bin: np.ndarray,
    row: int,
    col: int,
    bank: ArabicTemplateBank,
    use_secondary_features: bool = True,
) -> CellPrediction:
    pred, _ = classify_arabic_cell_detailed(
        cell_bin, row, col, bank, use_secondary_features=use_secondary_features
    )
    return pred


def read_arabic_grid_detailed(
    warped_binary: np.ndarray,
    rows: int,
    cols: int,
    bank: ArabicTemplateBank,
    use_secondary_features: bool = True,
) -> tuple[GridReadResult, list[list[ArabicSegmentation]]]:
    """Read an entire Arabic grid, also returning per-cell segmentation metadata."""
    h, w = warped_binary.shape[:2]
    cell_h = h / float(rows)
    cell_w = w / float(cols)

    cells: list[list[CellPrediction]] = []
    segs: list[list[ArabicSegmentation]] = []
    letters: list[str] = []
    confs: list[float] = []

    for r in range(rows):
        y0 = int(round(r * cell_h))
        y1 = int(round((r + 1) * cell_h))
        row_preds: list[CellPrediction] = []
        row_segs: list[ArabicSegmentation] = []
        row_chars: list[str] = []
        for c in range(cols):
            x0 = int(round(c * cell_w))
            x1 = int(round((c + 1) * cell_w))
            pred, seg = classify_arabic_cell_detailed(
                warped_binary[y0:y1, x0:x1],
                r,
                c,
                bank,
                use_secondary_features=use_secondary_features,
            )
            row_preds.append(pred)
            row_segs.append(seg)
            row_chars.append(pred.letter)
            confs.append(pred.confidence)
        cells.append(row_preds)
        segs.append(row_segs)
        letters.append("".join(row_chars))

    return (
        GridReadResult(
            rows=rows,
            cols=cols,
            cells=cells,
            letters=letters,
            mean_confidence=float(np.mean(confs)) if confs else 0.0,
        ),
        segs,
    )


def read_arabic_grid(
    warped_binary: np.ndarray,
    rows: int,
    cols: int,
    bank: ArabicTemplateBank,
    use_secondary_features: bool = True,
) -> GridReadResult:
    """Drop-in Arabic counterpart of ocr.read_grid()."""
    result, _ = read_arabic_grid_detailed(
        warped_binary, rows, cols, bank, use_secondary_features=use_secondary_features
    )
    return result
