"""T3 Classical CV letter recognition using Connected Components, Template Matching,
and secondary geometric features (holes, aspect ratio, symmetry, stroke cues)."""

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .grid import _count_grid_lines, _trim_outer_border

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

DEFAULT_FONTS: tuple[tuple[str, int], ...] = (
    ("SIMPLEX", cv2.FONT_HERSHEY_SIMPLEX),
    ("DUPLEX", cv2.FONT_HERSHEY_DUPLEX),
    ("COMPLEX", cv2.FONT_HERSHEY_COMPLEX),
    ("TRIPLEX", cv2.FONT_HERSHEY_TRIPLEX),
)

EXPECTED_HOLES: dict[str, set[int]] = {
    ch: {0} for ch in ALPHABET
}
EXPECTED_HOLES["B"] = {2}
for _ch in ("A", "D", "O", "P", "R"):
    EXPECTED_HOLES[_ch] = {1}
EXPECTED_HOLES["Q"] = {1, 2}


@dataclass(frozen=True)
class LetterFeatures:
    """Classical geometric features extracted from a segmented letter mask."""

    aspect_ratio: float
    fill_ratio: float
    num_holes: int
    lr_symmetry: float
    left_corners_ink: float
    bottom_right_ink: float
    bottom_top_width_ratio: float
    mid_right_ink: float
    tb_symmetry: float = 0.0
    br_asymmetry: float = 0.0
    n_diagonal_score: float = 0.0
    mid_bar_ink: float = 0.0


@dataclass(frozen=True)
class CellPrediction:
    """Letter recognition output for a single grid cell."""

    row: int
    col: int
    letter: str
    confidence: float
    margin: float
    candidates: tuple[tuple[str, float], ...]
    raw_candidates: tuple[tuple[str, float], ...]
    features: LetterFeatures


@dataclass
class GridReadResult:
    """Letter recognition output for an entire (rows x cols) grid."""

    rows: int
    cols: int
    cells: list[list[CellPrediction]]
    letters: list[str]
    mean_confidence: float
    row_bounds: Optional[tuple[int, ...]] = None
    col_bounds: Optional[tuple[int, ...]] = None


EMPTY_FEATURES = LetterFeatures(
    aspect_ratio=0.0,
    fill_ratio=0.0,
    num_holes=0,
    lr_symmetry=0.0,
    left_corners_ink=0.0,
    bottom_right_ink=0.0,
    bottom_top_width_ratio=0.0,
    mid_right_ink=0.0,
)


def _count_holes(letter_mask: np.ndarray) -> int:
    """Count enclosed background holes inside a binary letter mask (ink = 255)."""
    h, w = letter_mask.shape[:2]
    if h < 4 or w < 4:
        return 0
    padded = cv2.copyMakeBorder(
        letter_mask, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0
    )
    contours, hierarchy = cv2.findContours(
        padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None or len(contours) == 0:
        return 0
    min_hole_area = max(4.0, 0.015 * float(h * w))
    holes = 0
    for idx, cnt in enumerate(contours):
        parent = int(hierarchy[0][idx][3])
        if parent != -1 and cv2.contourArea(cnt) >= min_hole_area:
            holes += 1
    return holes


def _compute_features(letter_mask: np.ndarray) -> LetterFeatures:
    """Compute geometric features on a tight binary mask of a single letter."""
    bh, bw = letter_mask.shape[:2]
    if bh == 0 or bw == 0:
        return EMPTY_FEATURES

    ink_bool = letter_mask > 0
    ink_count = int(np.count_nonzero(ink_bool))
    if ink_count == 0:
        return EMPTY_FEATURES

    aspect_ratio = float(bw) / float(max(1, bh))
    fill_ratio = float(ink_count) / float(max(1, bw * bh))
    num_holes = _count_holes(letter_mask)

    # Left-right mirror IoU symmetry (high for O, H, I, T, M, W, U, V, X, A; lower for D, N, Q, L)
    flipped = ink_bool[:, ::-1]
    inter = int(np.count_nonzero(ink_bool & flipped))
    union = int(np.count_nonzero(ink_bool | flipped))
    lr_symmetry = float(inter) / float(max(1, union))

    # Top-left and bottom-left corner ink (high for D/B/E/F/L, near zero for O/Q/C/G)
    cy = max(1, int(round(0.18 * bh)))
    cx = max(1, int(round(0.20 * bw)))
    tl_ink = float(ink_bool[:cy, :cx].mean())
    bl_ink = float(ink_bool[bh - cy:, :cx].mean())
    left_corners_ink = 0.5 * (tl_ink + bl_ink)

    # Bottom-right ink density (helps distinguish Q tail vs O)
    y_br = int(0.68 * bh)
    x_br = int(0.62 * bw)
    br_region = ink_bool[y_br:, x_br:]
    bottom_right_ink = float(br_region.mean()) if br_region.size else 0.0

    # Top-bottom mirror IoU symmetry (high for O/D/H/I/E/X; low for Q with descending tail)
    flipped_tb = ink_bool[::-1, :]
    tb_inter = int(np.count_nonzero(ink_bool & flipped_tb))
    tb_union = int(np.count_nonzero(ink_bool | flipped_tb))
    tb_symmetry = float(tb_inter) / float(max(1, tb_union))

    # Bottom-right quadrant excess over the other 3 quadrants (Q tail vs symmetric O)
    bl_q = float(ink_bool[y_br:, :max(1, bw - x_br)].mean())
    tr_q = float(ink_bool[:max(1, bh - y_br), x_br:].mean())
    tl_q = float(ink_bool[:max(1, bh - y_br), :max(1, bw - x_br)].mean())
    br_asymmetry = bottom_right_ink - max(bl_q, tr_q, tl_q)

    # Narrow interior (cols 30%..70%) diagonal vs middle crossbar (separates N vs H under tilt)
    ix1 = int(0.30 * bw)
    ix2 = max(ix1 + 2, int(0.70 * bw))
    ixm = (ix1 + ix2) // 2
    iy_t0 = int(0.08 * bh)
    iy_t1 = max(iy_t0 + 1, int(0.38 * bh))
    iy_b0 = min(bh - 1, int(0.62 * bh))
    iy_b1 = max(iy_b0 + 1, int(0.92 * bh))
    inner_tl = float(ink_bool[iy_t0:iy_t1, ix1:ixm].mean())
    inner_tr = float(ink_bool[iy_t0:iy_t1, ixm:ix2].mean())
    inner_bl = float(ink_bool[iy_b0:iy_b1, ix1:ixm].mean())
    inner_br = float(ink_bool[iy_b0:iy_b1, ixm:ix2].mean())
    n_diagonal_score = (inner_tl + inner_br) - (inner_tr + inner_bl)

    iy_m0 = int(0.38 * bh)
    iy_m1 = max(iy_m0 + 1, int(0.62 * bh))
    mid_bar_ink = float(ink_bool[iy_m0:iy_m1, ix1:ix2].mean())

    # Bottom vs top horizontal span ratio (U vs V, T vs I, L vs I)
    q_top = ink_bool[:max(1, int(0.25 * bh)), :]
    q_bot = ink_bool[int(0.75 * bh):, :]
    top_cols = np.where(np.any(q_top, axis=0))[0]
    bot_cols = np.where(np.any(q_bot, axis=0))[0]
    top_span = float(top_cols[-1] - top_cols[0] + 1) if len(top_cols) > 0 else 1.0
    bot_span = float(bot_cols[-1] - bot_cols[0] + 1) if len(bot_cols) > 0 else 0.0
    bottom_top_width_ratio = bot_span / max(1.0, top_span)

    # Middle-right ink density (G crossbar vs open C)
    ym0 = int(0.42 * bh)
    ym1 = max(ym0 + 1, int(0.68 * bh))
    xm0 = int(0.55 * bw)
    mr_region = ink_bool[ym0:ym1, xm0:]
    mid_right_ink = float(mr_region.mean()) if mr_region.size else 0.0

    return LetterFeatures(
        aspect_ratio=aspect_ratio,
        fill_ratio=fill_ratio,
        num_holes=num_holes,
        lr_symmetry=lr_symmetry,
        left_corners_ink=left_corners_ink,
        bottom_right_ink=bottom_right_ink,
        bottom_top_width_ratio=bottom_top_width_ratio,
        mid_right_ink=mid_right_ink,
        tb_symmetry=tb_symmetry,
        br_asymmetry=br_asymmetry,
        n_diagonal_score=n_diagonal_score,
        mid_bar_ink=mid_bar_ink,
    )


def _normalize_mask(letter_mask: np.ndarray, patch_size: int = 32) -> np.ndarray:
    """Resize a tight binary letter mask preserving aspect ratio, centered on canvas."""
    bh, bw = letter_mask.shape[:2]
    canvas = np.zeros((patch_size, patch_size), dtype=np.uint8)
    if bh == 0 or bw == 0:
        return canvas

    inner = max(8, patch_size - 6)
    scale = min(inner / float(bw), inner / float(bh))
    new_w = max(1, int(round(bw * scale)))
    new_h = max(1, int(round(bh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(letter_mask, (new_w, new_h), interpolation=interp)
    _, resized = cv2.threshold(resized, 100, 255, cv2.THRESH_BINARY)

    y_off = (patch_size - new_h) // 2
    x_off = (patch_size - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return cv2.GaussianBlur(canvas, (3, 3), 0.8)


def extract_letter_patch(
    cell_bin: np.ndarray,
    patch_size: int = 32,
    crop_margin_ratio: float = 0.06,
) -> tuple[np.ndarray, LetterFeatures, bool]:
    """Segment the letter from a binary cell via Connected Components and normalize it.

    Returns (normalized_patch, features, has_letter).
    """
    if cell_bin is None or cell_bin.size == 0:
        return np.zeros((patch_size, patch_size), dtype=np.uint8), EMPTY_FEATURES, False

    h, w = cell_bin.shape[:2]
    margin = int(round(crop_margin_ratio * min(h, w))) if crop_margin_ratio > 0 else 0
    if margin > 0 and h > 2 * margin + 6 and w > 2 * margin + 6:
        cropped = cell_bin[margin:h - margin, margin:w - margin]
    else:
        cropped = cell_bin

    ch, cw = cropped.shape[:2]
    _, binary = cv2.threshold(cropped, 0, 255, cv2.THRESH_BINARY)
    from .from_scratch import is_t6_engine

    if is_t6_engine():
        from .from_scratch.morphology import connected_components_with_stats

        num_labels, labels, stats, centroids = connected_components_with_stats(
            binary, connectivity=8
        )
    else:
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
    if num_labels <= 1:
        return np.zeros((patch_size, patch_size), dtype=np.uint8), EMPTY_FEATURES, False

    cell_area = float(ch * cw)
    min_area = max(6, int(0.010 * cell_area))
    cx_cell = 0.5 * cw
    cy_cell = 0.5 * ch

    valid: list[tuple[int, float, int, int, int, int, int]] = []
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        # Reject border-hugging frame/grid line strips
        touches_edge = (x == 0) or (y == 0) or (x + bw >= cw) or (y + bh >= ch)
        if touches_edge:
            is_h_line = bw >= 0.72 * cw and bh <= max(5, int(0.18 * ch))
            is_v_line = bh >= 0.72 * ch and bw <= max(5, int(0.18 * cw))
            if is_h_line or is_v_line:
                continue

        dx = float(centroids[lbl, 0]) - cx_cell
        dy = float(centroids[lbl, 1]) - cy_cell
        dist = float(np.hypot(dx, dy))

        if touches_edge and dist > 0.42 * min(ch, cw) and area < 0.08 * cell_area:
            continue

        score = float(area) / (1.0 + 0.06 * dist)
        valid.append((lbl, score, x, y, bw, bh, area))

    if not valid:
        return np.zeros((patch_size, patch_size), dtype=np.uint8), EMPTY_FEATURES, False

    valid.sort(key=lambda item: item[1], reverse=True)
    primary = valid[0]
    p_lbl, _, px, py, pbw, pbh, _ = primary

    kept_labels = [p_lbl]
    x0, y0, x1, y1 = px, py, px + pbw, py + pbh
    pad = max(2, int(round(0.08 * min(ch, cw))))
    for lbl, _, x, y, bw, bh, area in valid[1:]:
        if area < 0.08 * primary[6]:
            continue
        if (x <= x1 + pad and x + bw >= x0 - pad
                and y <= y1 + pad and y + bh >= y0 - pad):
            kept_labels.append(lbl)
            x0 = min(x0, x)
            y0 = min(y0, y)
            x1 = max(x1, x + bw)
            y1 = max(y1, y + bh)

    full_mask = np.zeros_like(binary)
    for lbl in kept_labels:
        full_mask[labels == lbl] = 255

    tight_mask = full_mask[y0:y1, x0:x1]
    features = _compute_features(tight_mask)
    patch = _normalize_mask(tight_mask, patch_size=patch_size)
    return patch, features, True


def _zero_mean_unit_norm(vec: np.ndarray) -> np.ndarray:
    """Normalize a 1D or 2D float32 array along last axis for exact TM_CCOEFF_NORMED."""
    centered = vec - vec.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(centered, axis=-1, keepdims=True)
    return np.divide(centered, np.maximum(norms, 1e-8))


class TemplateBank:
    """Multi-font classical OpenCV template bank for capital letters A-Z."""

    def __init__(
        self,
        patch_size: int = 32,
        fonts: tuple[tuple[str, int], ...] = DEFAULT_FONTS,
    ):
        self.patch_size = patch_size
        self.fonts = fonts
        self.templates: dict[str, list[np.ndarray]] = {}
        self._flat_matrix: np.ndarray = np.empty((0, patch_size * patch_size), dtype=np.float32)
        self._raw_stack: np.ndarray = np.empty((0, patch_size, patch_size), dtype=np.float32)
        self._letter_slices: dict[str, tuple[int, int]] = {}
        self._build()

    def _render_template(self, letter: str, font_id: int, thickness: int) -> Optional[np.ndarray]:
        canvas = np.zeros((96, 96), dtype=np.uint8)
        scale = 1.8
        (tw, th), _ = cv2.getTextSize(letter, font_id, scale, thickness)
        org = ((96 - tw) // 2, (96 + th) // 2)
        cv2.putText(canvas, letter, org, font_id, scale, 255, thickness, cv2.LINE_AA)
        _, binary = cv2.threshold(canvas, 96, 255, cv2.THRESH_BINARY)
        patch, _, ok = extract_letter_patch(
            binary, patch_size=self.patch_size, crop_margin_ratio=0.0
        )
        return patch if ok else None

    def _build(self) -> None:
        all_rows: list[np.ndarray] = []
        cursor = 0
        for letter in ALPHABET:
            variants: list[np.ndarray] = []
            for font_name, font_id in self.fonts:
                thicknesses = (2, 3, 4) if font_name in ("SIMPLEX", "DUPLEX") else (2, 3)
                for thickness in thicknesses:
                    tmpl = self._render_template(letter, font_id, thickness)
                    if tmpl is not None:
                        variants.append(tmpl)
            self.templates[letter] = variants
            start = cursor
            for tmpl in variants:
                all_rows.append(tmpl.astype(np.float32).ravel())
                cursor += 1
            self._letter_slices[letter] = (start, cursor)

        raw_imgs = [tmpl for letter in ALPHABET for tmpl in self.templates[letter]]
        self._raw_stack = np.stack(raw_imgs, axis=0).astype(np.float32)
        raw_mat = np.vstack(all_rows).astype(np.float32)
        self._flat_matrix = _zero_mean_unit_norm(raw_mat)

    def match_patch_ncc(self, patch: np.ndarray) -> dict[str, float]:
        """Compute exact TM_CCOEFF_NORMED max score per letter across all font templates."""
        from .from_scratch import is_t6_engine

        if is_t6_engine():
            from .from_scratch.template_matching import match_patches_ncc_batch

            all_scores = match_patches_ncc_batch(patch[None, ...], self._raw_stack)[0]
        else:
            vec = _zero_mean_unit_norm(patch.astype(np.float32).ravel())
            all_scores = self._flat_matrix @ vec
        return {
            letter: float(all_scores[s:e].max())
            for letter, (s, e) in self._letter_slices.items()
        }

    def match_patches_batch(self, patches: list[np.ndarray]) -> list[dict[str, float]]:
        """Compute exact TM_CCOEFF_NORMED scores for many patches in one BLAS matmul."""
        if not patches:
            return []
        from .from_scratch import is_t6_engine

        if is_t6_engine():
            from .from_scratch.template_matching import match_patches_ncc_batch

            scores_all = match_patches_ncc_batch(
                np.stack(patches, axis=0), self._raw_stack
            )
        else:
            mat = np.stack([p.astype(np.float32).ravel() for p in patches], axis=0)
            norm_mat = _zero_mean_unit_norm(mat)
            scores_all = norm_mat @ self._flat_matrix.T
        n = len(patches)
        results: list[dict[str, float]] = [{} for _ in range(n)]
        for letter, (s, e) in self._letter_slices.items():
            col_max = scores_all[:, s:e].max(axis=1)
            for i in range(n):
                results[i][letter] = float(col_max[i])
        return results

    def match_patch_cv2(self, patch: np.ndarray) -> dict[str, float]:
        """Reference OpenCV cv2.matchTemplate implementation (for unit-test verification)."""
        scores: dict[str, float] = {}
        for letter, tmpls in self.templates.items():
            best = -1.0
            for tmpl in tmpls:
                sc = float(cv2.matchTemplate(patch, tmpl, cv2.TM_CCOEFF_NORMED)[0, 0])
                if sc > best:
                    best = sc
            scores[letter] = best
        return scores


def apply_secondary_features(
    raw_scores: dict[str, float],
    features: LetterFeatures,
) -> dict[str, float]:
    """Adjust template matching scores using classical geometric features
    to disambiguate confusable letters (O/Q/D, I/L/T, U/V, C/G, N/H, B/P/R)."""
    adjusted = dict(raw_scores)

    # 1. Hole count consistency
    for ch, expected in EXPECTED_HOLES.items():
        if features.num_holes in expected:
            if features.num_holes >= 1:
                adjusted[ch] += 0.03
        else:
            if features.num_holes == 2 and ch != "B":
                adjusted[ch] -= 0.10
            elif features.num_holes == 1 and expected == {0}:
                adjusted[ch] -= 0.09
            elif features.num_holes == 0 and 0 not in expected:
                adjusted[ch] -= 0.08
            elif features.num_holes >= 1 and ch == "B":
                adjusted[ch] -= 0.06

    # 2. Aspect ratio (symmetric I vs narrow asymmetric J vs wide letters)
    ar = features.aspect_ratio
    if ar > 0.0:
        if ar < 0.36 and features.lr_symmetry >= 0.55:
            adjusted["I"] += 0.14
            for wide_ch in ("L", "T", "J", "H", "M", "W", "O", "D", "Q"):
                adjusted[wide_ch] -= 0.08
        elif ar < 0.44 and features.lr_symmetry >= 0.55:
            adjusted["I"] += 0.05
        elif ar > 0.72:
            adjusted["I"] -= 0.14

        if ar < 0.50:
            adjusted["M"] -= 0.07
            adjusted["W"] -= 0.07

        if (
            features.num_holes == 0
            and ar < 0.52
            and features.lr_symmetry <= 0.30
            and features.mid_right_ink >= 0.45
            and features.bottom_top_width_ratio >= 1.50
        ):
            adjusted["J"] = max(adjusted["J"] + 0.10, min(0.82, adjusted["I"] + 0.08))
            adjusted["I"] -= 0.08
            adjusted["K"] -= 0.05

        if features.num_holes == 0:
            if ar >= 1.02 and features.lr_symmetry >= 0.68:
                adjusted["W"] += 0.05
                adjusted["N"] -= 0.05
            elif ar <= 0.90 and features.left_corners_ink >= 0.70 and features.lr_symmetry <= 0.66:
                adjusted["W"] -= 0.05

    # 3. O vs D vs Q (gated on low center-interior ink so A/B/P/R are untouched)
    if features.num_holes >= 1 and features.mid_bar_ink <= 0.28:
        if features.left_corners_ink <= 0.32:
            if (
                features.tb_symmetry <= 0.66
                or features.br_asymmetry >= 0.08
                or (features.tb_symmetry <= 0.76 and features.br_asymmetry >= 0.06)
            ):
                adjusted["Q"] += 0.065
                adjusted["O"] -= 0.050
                adjusted["D"] -= 0.045
            elif features.tb_symmetry >= 0.70 and features.lr_symmetry >= 0.62:
                adjusted["O"] += 0.055
                adjusted["D"] -= 0.055
                adjusted["Q"] -= 0.045
        elif features.left_corners_ink >= 0.50 and features.lr_symmetry <= 0.78:
            adjusted["D"] += 0.055
            adjusted["O"] -= 0.050
            adjusted["Q"] -= 0.045

    # 4. I vs T (T is narrow at bottom; serifed or plain I has bottom_top_width_ratio ~ 1.0)
    if features.bottom_top_width_ratio >= 0.72:
        adjusted["T"] -= 0.065
        if features.num_holes == 0 and features.lr_symmetry >= 0.75 and ar <= 0.70:
            adjusted["I"] += 0.035
    elif features.bottom_top_width_ratio <= 0.48:
        adjusted["T"] += 0.035

    # 5. N vs H (tilt-robust interior diagonal vs horizontal crossbar)
    if features.num_holes == 0:
        if features.n_diagonal_score >= 0.36:
            adjusted["N"] += 0.050
            adjusted["H"] -= 0.055
        elif features.n_diagonal_score <= 0.16 and features.mid_bar_ink >= 0.28:
            adjusted["H"] += 0.035
            adjusted["N"] -= 0.045

    # 6. U vs V (V tapers sharply at the bottom)
    if features.bottom_top_width_ratio <= 0.55:
        adjusted["V"] += 0.050
        adjusted["U"] -= 0.050
    elif features.bottom_top_width_ratio >= 0.78:
        adjusted["U"] += 0.030
        adjusted["V"] -= 0.040

    # 7. I vs L (L has a wide bottom bar relative to top)
    if ar >= 0.44 and features.bottom_top_width_ratio >= 1.35:
        adjusted["L"] += 0.050
        adjusted["I"] -= 0.060

    # 8. C vs G vs Z, plus K vs J
    if features.num_holes == 0:
        if features.mid_right_ink >= 0.36:
            adjusted["G"] += 0.040
            adjusted["C"] -= 0.040
        elif features.mid_right_ink <= 0.16:
            if features.left_corners_ink <= 0.32:
                adjusted["C"] += 0.040
                adjusted["G"] -= 0.040
                adjusted["Z"] -= 0.040
            elif features.left_corners_ink >= 0.55 and 0.38 <= features.lr_symmetry <= 0.68:
                adjusted["Z"] += 0.040
                adjusted["C"] -= 0.045

        if (
            features.left_corners_ink >= 0.65
            and features.mid_right_ink <= 0.35
            and features.lr_symmetry <= 0.48
        ):
            adjusted["K"] += 0.035
            adjusted["J"] -= 0.055

    return adjusted


def classify_cell(
    cell_bin: np.ndarray,
    row: int,
    col: int,
    bank: TemplateBank,
    use_secondary_features: bool = True,
) -> CellPrediction:
    """Classify a single binary grid cell, returning top-3 candidates and confidence."""
    patch, features, has_letter = extract_letter_patch(
        cell_bin, patch_size=bank.patch_size
    )
    if not has_letter:
        fallback = (("?", 0.0), ("?", 0.0), ("?", 0.0))
        return CellPrediction(
            row=row,
            col=col,
            letter="?",
            confidence=0.0,
            margin=0.0,
            candidates=fallback,
            raw_candidates=fallback,
            features=features,
        )

    raw_scores = bank.match_patch_ncc(patch)
    raw_sorted = sorted(raw_scores.items(), key=lambda kv: kv[1], reverse=True)
    raw_top3 = tuple((ch, float(sc)) for ch, sc in raw_sorted[:3])

    if use_secondary_features:
        final_scores = apply_secondary_features(raw_scores, features)
        final_sorted = sorted(final_scores.items(), key=lambda kv: kv[1], reverse=True)
        raw_margin = (
            float(final_sorted[0][1] - final_sorted[1][1])
            if len(final_sorted) > 1
            else 0.0
        )
        final_top3 = tuple(
            (ch, float(min(1.0, max(-1.0, sc)))) for ch, sc in final_sorted[:3]
        )
    else:
        final_top3 = raw_top3
        raw_margin = (
            float(final_top3[0][1] - final_top3[1][1])
            if len(final_top3) > 1
            else 0.0
        )

    top1_letter, top1_score = final_top3[0]
    return CellPrediction(
        row=row,
        col=col,
        letter=top1_letter,
        confidence=float(top1_score),
        margin=raw_margin,
        candidates=final_top3,
        raw_candidates=raw_top3,
        features=features,
    )


def find_adaptive_boundaries(profile: np.ndarray, n: int) -> np.ndarray:
    """Snap n+1 cell boundaries to white valleys between letters (skips lined grids)."""
    L = len(profile)
    uniform = np.round(np.linspace(0, L, n + 1)).astype(int)
    if _count_grid_lines(profile) is not None or float(profile.max()) < 0.06:
        return uniform
    start, end = _trim_outer_border(profile)
    seg = profile[start:end]
    if len(seg) < n * 6:
        return uniform
    ink_idx = np.where(seg > max(0.025, 0.12 * float(seg.max())))[0]
    if len(ink_idx) < n * 2:
        return uniform
    first_ink = start + int(ink_idx[0])
    last_ink = start + int(ink_idx[-1]) + 1
    content_span = last_ink - first_ink
    if content_span < 0.55 * L:
        return uniform
    half_pad = int(round(0.22 * content_span / max(1.0, n - 0.35)))
    lo_edge = max(start, first_ink - half_pad)
    hi_edge = min(end, last_ink + half_pad)
    smooth = cv2.GaussianBlur(profile.astype(np.float32).reshape(-1, 1), (1, 5), 1.0).ravel()
    step = (hi_edge - lo_edge) / float(n)
    win = max(3, int(round(0.36 * step)))
    min_cell = max(4, int(round(0.55 * step)))
    bounds = [lo_edge]
    for i in range(1, n):
        expected = lo_edge + i * step
        lo = max(bounds[-1] + min_cell, int(round(expected - win)))
        hi = min(hi_edge - min_cell * (n - i), int(round(expected + win)))
        if lo >= hi:
            bounds.append(int(round(expected)))
            continue
        window = smooth[lo:hi + 1]
        valley_idxs = np.where(window <= float(window.min()) + 0.015)[0] + lo
        pos = int(round(float(np.median(valley_idxs))))
        if abs(pos - expected) > win:
            pos = int(valley_idxs[int(np.argmin(np.abs(valley_idxs - expected)))])
        bounds.append(pos)
    bounds.append(hi_edge)
    snapped = np.array(bounds, dtype=int)
    if float(smooth[snapped[1:-1]].mean()) > float(smooth[uniform[1:-1]].mean()) + 0.005:
        return uniform
    return snapped


def read_grid(
    warped_binary: np.ndarray,
    rows: int,
    cols: int,
    bank: TemplateBank,
    use_secondary_features: bool = True,
) -> GridReadResult:
    """Read all (rows x cols) cells from a warped binary grid image."""
    rb = find_adaptive_boundaries((warped_binary > 0).mean(axis=1), rows)
    cb = find_adaptive_boundaries((warped_binary > 0).mean(axis=0), cols)

    extracted: list[tuple[int, int, np.ndarray, LetterFeatures, bool]] = []
    valid_patches: list[np.ndarray] = []
    valid_indices: list[int] = []

    for r in range(rows):
        y0, y1 = int(rb[r]), int(rb[r + 1])
        for c in range(cols):
            x0, x1 = int(cb[c]), int(cb[c + 1])
            patch, features, has_letter = extract_letter_patch(
                warped_binary[y0:y1, x0:x1], patch_size=bank.patch_size
            )
            idx = len(extracted)
            extracted.append((r, c, patch, features, has_letter))
            if has_letter:
                valid_indices.append(idx)
                valid_patches.append(patch)

    batch_scores = bank.match_patches_batch(valid_patches)
    score_by_idx = dict(zip(valid_indices, batch_scores))
    fallback = (("?", 0.0), ("?", 0.0), ("?", 0.0))

    cells: list[list[CellPrediction]] = [[] for _ in range(rows)]
    row_chars: list[list[str]] = [[] for _ in range(rows)]
    confidences: list[float] = []

    for idx, (r, c, _patch, features, has_letter) in enumerate(extracted):
        if not has_letter:
            pred = CellPrediction(
                row=r,
                col=c,
                letter="?",
                confidence=0.0,
                margin=0.0,
                candidates=fallback,
                raw_candidates=fallback,
                features=features,
            )
        else:
            raw_scores = score_by_idx[idx]
            raw_sorted = sorted(raw_scores.items(), key=lambda kv: kv[1], reverse=True)
            raw_top3 = tuple((ch, float(sc)) for ch, sc in raw_sorted[:3])

            if use_secondary_features:
                final_scores = apply_secondary_features(raw_scores, features)
                final_sorted = sorted(final_scores.items(), key=lambda kv: kv[1], reverse=True)
                raw_margin = (
                    float(final_sorted[0][1] - final_sorted[1][1])
                    if len(final_sorted) > 1
                    else 0.0
                )
                final_top3 = tuple(
                    (ch, float(min(1.0, max(-1.0, sc)))) for ch, sc in final_sorted[:3]
                )
            else:
                final_top3 = raw_top3
                raw_margin = (
                    float(final_top3[0][1] - final_top3[1][1])
                    if len(final_top3) > 1
                    else 0.0
                )

            top1_letter, top1_score = final_top3[0]
            pred = CellPrediction(
                row=r,
                col=c,
                letter=top1_letter,
                confidence=float(top1_score),
                margin=raw_margin,
                candidates=final_top3,
                raw_candidates=raw_top3,
                features=features,
            )
        cells[r].append(pred)
        row_chars[r].append(pred.letter)
        confidences.append(pred.confidence)

    letters = ["".join(rc) for rc in row_chars]
    mean_conf = float(np.mean(confidences)) if confidences else 0.0
    return GridReadResult(
        rows=rows,
        cols=cols,
        cells=cells,
        letters=letters,
        mean_confidence=mean_conf,
        row_bounds=tuple(int(v) for v in rb),
        col_bounds=tuple(int(v) for v in cb),
    )
