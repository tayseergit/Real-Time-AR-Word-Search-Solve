"""T5 AR Projection & Final Integration:
- Cached translucent rounded-cap word highlight overlay canvas (AROverlayCache)
- Adaptive temporal pose smoothing (PoseSmoother)
- Occlusion-aware AR alpha masking (cell + pixel refinement)
- Fast ROI inverse-homography projection & alpha blending
- Integrated bottom status bar (found words in line colors, missing words, state, FPS)
- Corner reprojection error metric
"""

from typing import Optional

import cv2
import numpy as np

from .arabic_render import draw_pil_text_bgr, has_arabic, measure_pil_text
from .search import WORD_COLORS, WordSearchOutcome
from .tracking import STATE_COLORS, TrackerState


class PoseSmoother:
    """Adaptive exponential moving average smoother for the 4 tracked grid corners.

    Uses strong smoothing during small micro-jitter and fast tracking during rapid motion.
    """

    def __init__(
        self,
        alpha_min: float = 0.35,
        alpha_max: float = 0.85,
        low_disp_px: float = 2.0,
        high_disp_px: float = 14.0,
    ):
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.low_disp_px = float(low_disp_px)
        self.high_disp_px = float(high_disp_px)
        self._smoothed: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._smoothed = None

    def update(
        self,
        corners: np.ndarray,
        warped_w: int,
        warped_h: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (smoothed_corners, H_curr_to_ref, H_ref_to_curr)."""
        pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
        if self._smoothed is None:
            self._smoothed = pts.copy()
        else:
            disp = float(np.mean(np.linalg.norm(pts - self._smoothed, axis=1)))
            if disp <= self.low_disp_px:
                alpha = self.alpha_min
            elif disp >= self.high_disp_px:
                alpha = self.alpha_max
            else:
                frac = (disp - self.low_disp_px) / max(1e-6, self.high_disp_px - self.low_disp_px)
                alpha = self.alpha_min + frac * (self.alpha_max - self.alpha_min)
            self._smoothed = (alpha * pts + (1.0 - alpha) * self._smoothed).astype(np.float32)

        warped_corners = np.array(
            [[0, 0], [warped_w, 0], [warped_w, warped_h], [0, warped_h]],
            dtype=np.float32,
        )
        H_curr_to_ref = cv2.getPerspectiveTransform(self._smoothed, warped_corners)
        H_ref_to_curr = cv2.getPerspectiveTransform(warped_corners, self._smoothed)
        return self._smoothed.copy(), H_curr_to_ref, H_ref_to_curr


def compute_corner_reprojection_error(
    corners_a: np.ndarray,
    corners_b: np.ndarray,
) -> float:
    """Mean Euclidean pixel error across the 4 grid corners."""
    a = np.asarray(corners_a, dtype=np.float32).reshape(4, 2)
    b = np.asarray(corners_b, dtype=np.float32).reshape(4, 2)
    return float(np.mean(np.linalg.norm(a - b, axis=1)))


def corner_reprojection_error_from_homography(
    corners_gt: np.ndarray,
    H_ref_to_curr: np.ndarray,
    warped_w: int,
    warped_h: int,
) -> float:
    """Reproject canonical warped corners via H_ref_to_curr and compare to ground-truth corners."""
    warped_corners = np.array(
        [[[0, 0]], [[warped_w, 0]], [[warped_w, warped_h]], [[0, warped_h]]],
        dtype=np.float32,
    )
    projected = cv2.perspectiveTransform(warped_corners, H_ref_to_curr).reshape(4, 2)
    return compute_corner_reprojection_error(projected, corners_gt)


def build_word_color_map(words: list[str]) -> dict[str, tuple[int, int, int]]:
    """Deterministic BGR color mapping shared between AR strokes and status bar pills."""
    return {
        word.strip().upper(): WORD_COLORS[idx % len(WORD_COLORS)]
        for idx, word in enumerate(words)
        if word.strip()
    }


class AROverlayCache:
    """Caches the warped-space AR highlight canvas and redraws ONLY when results change."""

    def __init__(self):
        self.render_count = 0
        self.cache_hits = 0
        self._last_key: Optional[tuple] = None
        self._overlay_bgr: Optional[np.ndarray] = None
        self._overlay_alpha: Optional[np.ndarray] = None
        self._color_map: dict[str, tuple[int, int, int]] = {}

    def reset(self) -> None:
        self._last_key = None
        self._overlay_bgr = None
        self._overlay_alpha = None
        self._color_map = {}

    def get_overlay(
        self,
        rows: int,
        cols: int,
        cell_size: int,
        words: list[str],
        unrotated_outcomes: dict[str, WordSearchOutcome],
        stroke_alpha: float = 0.44,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[int, int, int]]]:
        """Return (overlay_bgr, overlay_alpha, color_map) for the canonical warped grid."""
        color_map = build_word_color_map(words)
        matches_sig = tuple(
            (
                w,
                unrotated_outcomes[w].status,
                tuple(
                    (m.cells[0], m.cells[-1], m.is_uncertain)
                    for m in unrotated_outcomes[w].matches
                ),
            )
            for w in sorted(unrotated_outcomes.keys())
        )
        words_key = tuple(w.strip().upper() for w in words if w.strip())
        key = (rows, cols, cell_size, round(stroke_alpha, 3), words_key, matches_sig)

        if key == self._last_key and self._overlay_bgr is not None and self._overlay_alpha is not None:
            self.cache_hits += 1
            return self._overlay_bgr, self._overlay_alpha, self._color_map

        self.render_count += 1
        warped_h = rows * cell_size
        warped_w = cols * cell_size
        acc_bgr = np.zeros((warped_h, warped_w, 3), dtype=np.float32)
        acc_alpha = np.zeros((warped_h, warped_w), dtype=np.float32)

        thickness = max(12, int(round(0.56 * cell_size)))
        radius = max(6, thickness // 2)

        for idx, word in enumerate(words):
            w_key = word.strip().upper()
            outcome = unrotated_outcomes.get(w_key)
            if outcome is None or not outcome.found:
                continue
            color = color_map.get(w_key, WORD_COLORS[idx % len(WORD_COLORS)])
            color_f = np.array(color, dtype=np.float32)

            for match in outcome.matches:
                r0, c0 = match.cells[0]
                r1, c1 = match.cells[-1]
                p0 = (int(round((c0 + 0.5) * cell_size)), int(round((r0 + 0.5) * cell_size)))
                p1 = (int(round((c1 + 0.5) * cell_size)), int(round((r1 + 0.5) * cell_size)))

                stroke_mask = np.zeros((warped_h, warped_w), dtype=np.uint8)
                cv2.line(stroke_mask, p0, p1, 255, thickness, cv2.LINE_AA)
                cv2.circle(stroke_mask, p0, radius, 255, -1, cv2.LINE_AA)
                cv2.circle(stroke_mask, p1, radius, 255, -1, cv2.LINE_AA)

                src_a = (stroke_mask.astype(np.float32) / 255.0) * float(stroke_alpha)
                # Porter-Duff over compositing so intersecting words blend cleanly
                out_a = src_a + acc_alpha * (1.0 - src_a)
                safe_out = np.maximum(out_a, 1e-6)
                acc_bgr = (
                    color_f[None, None, :] * src_a[:, :, None]
                    + acc_bgr * acc_alpha[:, :, None] * (1.0 - src_a[:, :, None])
                ) / safe_out[:, :, None]
                acc_alpha = out_a

                # Subtle outline accent on uncertain (tolerant) matches
                if match.is_uncertain:
                    accent_mask = np.zeros((warped_h, warped_w), dtype=np.uint8)
                    cv2.line(accent_mask, p0, p1, 255, 2, cv2.LINE_AA)
                    a_line = (accent_mask.astype(np.float32) / 255.0) * 0.70
                    accent_col = np.array((0, 200, 255), dtype=np.float32)
                    acc_bgr = acc_bgr * (1.0 - a_line[:, :, None]) + accent_col[None, None, :] * a_line[:, :, None]
                    acc_alpha = np.maximum(acc_alpha, a_line)

        self._overlay_bgr = np.clip(acc_bgr, 0.0, 255.0).astype(np.uint8)
        self._overlay_alpha = np.clip(acc_alpha, 0.0, 1.0).astype(np.float32)
        self._color_map = color_map
        self._last_key = key
        return self._overlay_bgr, self._overlay_alpha, self._color_map


def build_occlusion_alpha_mask(
    rows: int,
    cols: int,
    cell_size: int,
    occluded_cells: Optional[np.ndarray],
    frame_bgr: Optional[np.ndarray] = None,
    H_curr_to_ref: Optional[np.ndarray] = None,
    ref_warped_bgr: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build a [0, 1] warped-space occlusion mask (1.0 = hand/pen covers paper, suppress AR)."""
    warped_h = rows * cell_size
    warped_w = cols * cell_size
    if occluded_cells is None or not np.any(occluded_cells):
        return np.zeros((warped_h, warped_w), dtype=np.float32)

    cell_mask = np.zeros((warped_h, warped_w), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            if occluded_cells[r, c]:
                cell_mask[r * cell_size:(r + 1) * cell_size, c * cell_size:(c + 1) * cell_size] = 1.0

    combined = cell_mask

    # Optional fine pixel-level boundary refinement adjacent to occluded cells
    if (
        frame_bgr is not None
        and H_curr_to_ref is not None
        and ref_warped_bgr is not None
        and ref_warped_bgr.shape[:2] == (warped_h, warped_w)
    ):
        curr_warped = cv2.warpPerspective(
            frame_bgr, H_curr_to_ref, (warped_w, warped_h), flags=cv2.INTER_LINEAR
        )
        # Chromatic / luminance foreground difference inside a 1-cell neighborhood of occluded cells
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cell_size | 1, cell_size | 1))
        near_occ = cv2.dilate((cell_mask > 0.5).astype(np.uint8), dil_k) > 0

        # Paper is near-achromatic; hands/pens have higher saturation or strong luminance change
        curr_sat = np.max(curr_warped, axis=2).astype(np.int16) - np.min(curr_warped, axis=2).astype(np.int16)
        ref_sat = np.max(ref_warped_bgr, axis=2).astype(np.int16) - np.min(ref_warped_bgr, axis=2).astype(np.int16)
        sat_jump = (curr_sat - ref_sat) > 22

        curr_gray = cv2.cvtColor(curr_warped, cv2.COLOR_BGR2GRAY).astype(np.int16)
        ref_gray = cv2.cvtColor(ref_warped_bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)
        lum_drop = (ref_gray - curr_gray) > 55

        fine_bin = ((sat_jump | lum_drop) & near_occ).astype(np.uint8) * 255
        if np.any(fine_bin):
            close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            fine_bin = cv2.morphologyEx(fine_bin, cv2.MORPH_CLOSE, close_k)
            combined = np.maximum(cell_mask, fine_bin.astype(np.float32) / 255.0)

    # Smooth feather at occlusion boundary while keeping occluded cell interiors fully suppressed
    feathered = cv2.GaussianBlur(combined, (9, 9), 2.0)
    return np.clip(np.maximum(cell_mask, feathered), 0.0, 1.0).astype(np.float32)


def project_ar_overlay(
    frame_bgr: np.ndarray,
    overlay_bgr: np.ndarray,
    overlay_alpha: np.ndarray,
    H_ref_to_curr: np.ndarray,
    corners: np.ndarray,
    occlusion_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Project the warped AR overlay onto `frame_bgr` via Inverse Homography with fast ROI blending."""
    out = frame_bgr.copy()
    fh, fw = out.shape[:2]
    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)

    x0 = max(0, int(np.floor(pts[:, 0].min())) - 4)
    y0 = max(0, int(np.floor(pts[:, 1].min())) - 4)
    x1 = min(fw, int(np.ceil(pts[:, 0].max())) + 4)
    y1 = min(fh, int(np.ceil(pts[:, 1].max())) + 4)
    roi_w = x1 - x0
    roi_h = y1 - y0
    if roi_w <= 2 or roi_h <= 2:
        return out

    eff_alpha = (
        overlay_alpha * (1.0 - occlusion_mask)
        if occlusion_mask is not None
        else overlay_alpha
    )
    if float(eff_alpha.max()) < 1e-3:
        return out

    # Shift H_ref_to_curr into tight ROI coordinates to avoid full-frame warp/blend overhead
    T_roi = np.array([[1.0, 0.0, -float(x0)], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_roi = T_roi @ np.asarray(H_ref_to_curr, dtype=np.float64)

    warped_bgr = cv2.warpPerspective(
        overlay_bgr, H_roi, (roi_w, roi_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    warped_a = cv2.warpPerspective(
        eff_alpha, H_roi, (roi_w, roi_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )

    a3 = np.clip(warped_a, 0.0, 1.0)[:, :, None]
    roi = out[y0:y1, x0:x1].astype(np.float32)
    blended = roi * (1.0 - a3) + warped_bgr.astype(np.float32) * a3
    out[y0:y1, x0:x1] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    return out


def _measure_pill(text: str) -> tuple[int, int]:
    """Measure pill content (width, height) supporting both ASCII and shaped RTL Arabic."""
    if has_arabic(text):
        return measure_pil_text(text, font_size=15, bold=False)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    return int(tw), int(th)


def _draw_pill(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    fill_bgr: tuple[int, int, int],
    border_bgr: Optional[tuple[int, int, int]] = None,
    text_bgr: tuple[int, int, int] = (255, 255, 255),
) -> int:
    """Draw a compact rounded-style badge and return its total width."""
    pad_x = 8
    pad_y = 5
    if has_arabic(text):
        tw, th = measure_pil_text(text, font_size=15, bold=False)
        bw = tw + 2 * pad_x
        bh = max(21, th + 2 * pad_y)
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), fill_bgr, -1)
        if border_bgr is not None:
            cv2.rectangle(canvas, (x, y), (x + bw, y + bh), border_bgr, 1, cv2.LINE_AA)
        draw_pil_text_bgr(
            canvas, text, (x + bw // 2, y + bh // 2), text_bgr,
            font_size=15, bold=False, anchor_center=True,
        )
        return bw

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    bw = tw + 2 * pad_x
    bh = max(21, th + 2 * pad_y)
    cv2.rectangle(canvas, (x, y), (x + bw, y + bh), fill_bgr, -1)
    if border_bgr is not None:
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), border_bgr, 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        text,
        (x + pad_x, y + pad_y + th),
        font,
        scale,
        text_bgr,
        thickness,
        cv2.LINE_AA,
    )
    return bw


def draw_status_bar(
    frame_bgr: np.ndarray,
    words: list[str],
    outcomes: Optional[dict[str, WordSearchOutcome]],
    color_map: dict[str, tuple[int, int, int]],
    state: TrackerState,
    fps: float,
) -> np.ndarray:
    """Append an integrated bottom status bar showing found/missing words, state, and FPS."""
    w = frame_bgr.shape[1]
    outcomes = outcomes or {}
    found_words: list[tuple[str, str]] = []
    missing_words: list[str] = []
    for raw_w in words:
        wk = raw_w.strip().upper()
        if not wk:
            continue
        out = outcomes.get(wk)
        if out is not None and out.found:
            found_words.append((wk, out.status))
        else:
            missing_words.append(wk)

    # Reserve right side of row 1 for STATE + FPS badges
    right_reserve = 230
    font = cv2.FONT_HERSHEY_SIMPLEX

    def _layout_pills(items: list[tuple[str, tuple[int, int, int], Optional[tuple[int, int, int]]]],
                      start_x: int, max_x: int) -> list[list[tuple[str, tuple[int, int, int], Optional[tuple[int, int, int]], int]]]:
        rows_out: list[list[tuple[str, tuple[int, int, int], Optional[tuple[int, int, int]], int]]] = [[]]
        cx = start_x
        for label, fill, border in items:
            tw, _ = _measure_pill(label)
            pw = tw + 16
            if cx > start_x and cx + pw + 8 > max_x:
                rows_out.append([])
                cx = start_x
            rows_out[-1].append((label, fill, border, cx))
            cx += pw + 8
        return rows_out

    found_items = [
        (
            f"{wk}?" if st == "tolerant" else wk,
            color_map.get(wk, (80, 180, 60)),
            (0, 210, 255) if st == "tolerant" else None,
        )
        for wk, st in found_words
    ]
    missing_items = [
        (wk, (65, 58, 55), (75, 75, 220))
        for wk in missing_words
    ]

    label_x = 12
    pills_x = 126
    found_rows = _layout_pills(found_items, pills_x, max(pills_x + 120, w - right_reserve)) if found_items else [[]]
    missing_rows = _layout_pills(missing_items, pills_x, max(pills_x + 120, w - 12)) if missing_items else []

    row_h = 28
    total_rows = len(found_rows) + len(missing_rows)
    bar_h = 14 + total_rows * row_h
    bar = np.full((bar_h, w, 3), (48, 34, 24), dtype=np.uint8)
    cv2.line(bar, (0, 0), (w, 0), (95, 80, 65), 1)

    # Draw FOUND section
    cv2.putText(
        bar,
        f"FOUND {len(found_words)}/{len(words)}",
        (label_x, 25),
        font,
        0.50,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )
    for r_idx, pill_row in enumerate(found_rows):
        y = 8 + r_idx * row_h
        for label, fill, border, x in pill_row:
            _draw_pill(bar, label, x, y, fill_bgr=fill, border_bgr=border)

    # Draw STATE + FPS on top-right of bar
    state_color = STATE_COLORS.get(state, (200, 200, 200))
    fps_text = f"FPS {fps:4.1f}"
    (ftw, _), _ = cv2.getTextSize(fps_text, font, 0.48, 1)
    fps_x = max(10, w - ftw - 14)
    cv2.putText(
        bar,
        fps_text,
        (fps_x, 25),
        font,
        0.48,
        (190, 235, 190),
        1,
        cv2.LINE_AA,
    )
    state_label = state.value
    (stw, _), _ = cv2.getTextSize(state_label, font, 0.45, 1)
    state_w = stw + 16
    state_x = max(10, fps_x - state_w - 10)
    _draw_pill(bar, state_label, state_x, 8, fill_bgr=(30, 30, 30), border_bgr=state_color, text_bgr=state_color)

    # Draw NOT FOUND section (if any)
    if missing_rows:
        base_y = 8 + len(found_rows) * row_h
        cv2.putText(
            bar,
            "NOT FOUND",
            (label_x, base_y + 17),
            font,
            0.48,
            (180, 185, 195),
            1,
            cv2.LINE_AA,
        )
        for r_idx, pill_row in enumerate(missing_rows):
            y = base_y + r_idx * row_h
            for label, fill, border, x in pill_row:
                _draw_pill(bar, label, x, y, fill_bgr=fill, border_bgr=border, text_bgr=(210, 210, 215))

    return cv2.vconcat((frame_bgr, bar))
