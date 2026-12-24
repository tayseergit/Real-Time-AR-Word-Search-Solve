"""T4 Tracking and Robustness: explicit 5-state machine (SEARCH, LOCK, READ, TRACK, LOST),
Lucas-Kanade Optical Flow + RANSAC Homography tracking, temporal voting, motion blur gate,
illumination normalization (Background Normalization + CLAHE), partial occlusion mask,
and paper replacement detection."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import cv2
import numpy as np

from .grid import (
    GridDetectionResult,
    _quad_geometry_ok,
    build_cell_map,
    detect_grid,
    draw_grid_overlay,
)
from .ocr import EMPTY_FEATURES, CellPrediction, GridReadResult, TemplateBank, read_grid
from .search import (
    ROTATION_CODES,
    OrientationSearchResult,
    _unrotate_outcomes,
    search_words,
    solve_grid_with_orientation,
)
from .settings import PreprocessSettings


class TrackerState(str, Enum):
    """Explicit 5-state machine for T4."""

    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"


STATE_COLORS: dict[TrackerState, tuple[int, int, int]] = {
    TrackerState.SEARCH: (0, 215, 255),  # yellow
    TrackerState.LOCK: (255, 200, 0),    # cyan
    TrackerState.READ: (0, 140, 255),    # orange
    TrackerState.TRACK: (0, 210, 0),     # green
    TrackerState.LOST: (0, 0, 240),      # red
}


@dataclass
class TrackerConfig:
    """Tunable parameters for the T4 state machine and tracker."""

    lock_frames: int = 3
    vote_frames: int = 3
    max_lock_corner_shift: float = 14.0
    blur_thresh: float = 120.0
    max_lk_points: int = 140
    min_inliers: int = 15
    reseed_ratio: float = 0.60
    fb_max_err: float = 1.5
    ransac_reproj_thresh: float = 3.0
    max_reproj_err: float = 4.5
    cell_check_interval: int = 4
    cell_ncc_occluded_thresh: float = 0.42
    replacement_mismatch_ratio: float = 0.58
    replacement_confirm_checks: int = 3
    lost_hold_frames: int = 1
    use_illumination_norm: bool = True
    search_mode: str = "classic"
    track_refine_interval: int = 12
    track_refine_max_votes: int = 6
    track_refine_max_shift: float = 5.0
    track_refine_min_sharpness_gain: float = 1.05
    track_refine_max_occlusion: float = 0.08


@dataclass
class TrackingFrameResult:
    """Per-frame output of GridTracker.update()."""

    state: TrackerState
    corners: Optional[np.ndarray]
    homography: Optional[np.ndarray]
    inverse_homography: Optional[np.ndarray]
    rows: int
    cols: int
    cell_size: int
    grid: Optional[GridDetectionResult]
    t3_result: Optional[OrientationSearchResult]
    full_detection_ran: bool
    search_ran: bool
    num_tracked_points: int
    num_inliers: int
    reprojection_error: float
    sharpness: float
    is_blurry: bool
    occluded_cells: Optional[np.ndarray]
    occlusion_ratio: float
    paper_replaced: bool


def illumination_normalize(gray: np.ndarray) -> np.ndarray:
    """Normalize uneven lighting and hard shadows using Morphological Closing + CLAHE."""
    h, w = gray.shape[:2]
    # Estimate background illumination at 1/2 scale with elliptical closing (zero shadow-edge halo)
    sh, sw = max(16, h // 2), max(16, w // 2)
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    ksize = min(31, max(13, int(round(min(sh, sw) / 14.0)) | 1))
    from .from_scratch import is_t6_engine

    if is_t6_engine():
        from .from_scratch.morphology import closing, make_structuring_element

        kernel = make_structuring_element("ellipse", (ksize, ksize))
        bg_small = closing(small, kernel)
    else:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    norm = np.clip(
        (gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 235.0,
        0.0,
        255.0,
    ).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(norm)


def binarize_warped(
    warped_bgr: np.ndarray,
    use_illumination_norm: bool = True,
    is_arabic: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (gray_for_sharpness, binary_inv) from a warped BGR grid."""
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    proc = illumination_normalize(gray) if use_illumination_norm else gray
    if is_arabic:
        # Mild unsharp mask + tighter local window keeps small dots separated and loops open
        sharp = cv2.addWeighted(proc, 1.35, cv2.GaussianBlur(proc, (3, 3), 0), -0.35, 0)
        binary = cv2.adaptiveThreshold(
            sharp,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            17,
            15,
        )
        return gray, binary
    binary = cv2.adaptiveThreshold(
        proc,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        12 if use_illumination_norm else 10,
    )
    return gray, binary


def measure_sharpness(gray_roi: np.ndarray) -> float:
    """Measure image sharpness using Variance of Laplacian (low value = motion blur)."""
    if gray_roi is None or gray_roi.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())


def detect_grid_robust(
    frame_full: np.ndarray,
    binary_small: np.ndarray,
    scale: float,
    settings: Optional[PreprocessSettings] = None,
    use_illumination_norm: bool = True,
    is_arabic: bool = False,
) -> Optional[GridDetectionResult]:
    """Run T2 grid detection with illumination-normalized fallback for heavy shadows."""
    grid = detect_grid(frame_full, binary_small, scale)
    if grid is None and use_illumination_norm:
        small = cv2.resize(
            frame_full, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
        gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        norm_small = illumination_normalize(gray_small)
        k = settings.kernel_size if settings is not None else 5
        if k >= 3 and k % 2 == 1:
            norm_small = cv2.GaussianBlur(norm_small, (k, k), 0)
        bs = settings.block_size if settings is not None else 31
        c_val = settings.c if settings is not None else 10
        alt_bin = cv2.adaptiveThreshold(
            norm_small,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            bs,
            c_val,
        )
        grid = detect_grid(frame_full, alt_bin, scale)

    if grid is not None and use_illumination_norm:
        _, clean_bin = binarize_warped(
            grid.warped, use_illumination_norm=True, is_arabic=is_arabic
        )
        grid.warped_binary = clean_bin
    return grid


def compute_cell_similarity(
    ref_warped_norm: np.ndarray,
    curr_warped_norm: np.ndarray,
    rows: int,
    cols: int,
    occluded_thresh: float = 0.45,
) -> tuple[np.ndarray, float]:
    """Compare current warped grid cells against reference via shift-tolerant per-cell NCC.

    Allows +-2 px local alignment tolerance so fast 360-deg rotation jitter never triggers
    false occlusion or paper-replacement resets.
    """
    h, w = ref_warped_norm.shape[:2]
    if curr_warped_norm.shape[:2] != (h, w):
        curr_warped_norm = cv2.resize(curr_warped_norm, (w, h), interpolation=cv2.INTER_LINEAR)

    cell_h = h / float(rows)
    cell_w = w / float(cols)
    shift_pad = 3
    from .from_scratch import is_t6_engine

    use_t6 = is_t6_engine()
    if use_t6:
        from .from_scratch.template_matching import match_template_ncc

    def _ncc_max(haystack: np.ndarray, needle: np.ndarray) -> float:
        if use_t6:
            return float(match_template_ncc(haystack, needle, mode="ccoeff_normed").max())
        return float(cv2.matchTemplate(haystack, needle, cv2.TM_CCOEFF_NORMED).max())

    def _ncc_single(haystack: np.ndarray, needle: np.ndarray) -> float:
        if use_t6:
            return float(match_template_ncc(haystack, needle, mode="ccoeff_normed")[0, 0])
        return float(cv2.matchTemplate(haystack, needle, cv2.TM_CCOEFF_NORMED)[0, 0])

    occluded = np.zeros((rows, cols), dtype=bool)
    # Fast vectorized aligned ZNCC pass when grid divides evenly (e.g., rows*20 x cols*20)
    if h % rows == 0 and w % cols == 0 and h // rows >= 6 and w // cols >= 6:
        ch_i = h // rows
        cw_i = w // cols
        ref_cells = ref_warped_norm.reshape(rows, ch_i, cols, cw_i).transpose(0, 2, 1, 3).astype(np.float32)
        cur_cells = curr_warped_norm.reshape(rows, ch_i, cols, cw_i).transpose(0, 2, 1, 3).astype(np.float32)
        ref_mean = ref_cells.mean(axis=(2, 3), keepdims=True)
        cur_mean = cur_cells.mean(axis=(2, 3), keepdims=True)
        ref_c = ref_cells - ref_mean
        cur_c = cur_cells - cur_mean
        ref_std = np.sqrt(np.mean(ref_c * ref_c, axis=(2, 3)))
        cur_std = np.sqrt(np.mean(cur_c * cur_c, axis=(2, 3)))

        both_blank = (ref_std < 8.0) & (cur_std < 8.0)
        one_blank = (ref_std < 8.0) ^ (cur_std < 8.0)
        occluded[one_blank] = True

        cov = np.mean(ref_c * cur_c, axis=(2, 3))
        denom = np.maximum(ref_std * cur_std, 1e-6)
        aligned_ncc = cov / denom

        # Only run shift-tolerant matchTemplate on cells that failed aligned NCC
        need_shift = (~both_blank) & (~one_blank) & (aligned_ncc < occluded_thresh)
        for r, c in np.argwhere(need_shift):
            a = ref_warped_norm[r * ch_i:(r + 1) * ch_i, c * cw_i:(c + 1) * cw_i]
            b = curr_warped_norm[r * ch_i:(r + 1) * ch_i, c * cw_i:(c + 1) * cw_i]
            if a.shape[0] > 2 * shift_pad + 4 and a.shape[1] > 2 * shift_pad + 4:
                ref_inner = a[shift_pad:-shift_pad, shift_pad:-shift_pad]
                if float(ref_inner.std()) >= 6.0:
                    ncc = _ncc_max(b, ref_inner)
                else:
                    ncc = float(aligned_ncc[r, c])
            else:
                ncc = float(aligned_ncc[r, c])
            if ncc < occluded_thresh:
                occluded[r, c] = True

        mismatch_ratio = float(occluded.mean()) if occluded.size else 0.0
        return occluded, mismatch_ratio

    for r in range(rows):
        y0 = int(round(r * cell_h))
        y1 = max(y0 + 6, int(round((r + 1) * cell_h)))
        for c in range(cols):
            x0 = int(round(c * cell_w))
            x1 = max(x0 + 6, int(round((c + 1) * cell_w)))
            a = ref_warped_norm[y0:y1, x0:x1]
            b = curr_warped_norm[y0:y1, x0:x1]
            a_std = float(a.std())
            b_std = float(b.std())
            if a_std < 8.0 and b_std < 8.0:
                continue
            if a_std < 8.0 or b_std < 8.0:
                occluded[r, c] = True
                continue
            if a.shape[0] > 2 * shift_pad + 4 and a.shape[1] > 2 * shift_pad + 4:
                ref_inner = a[shift_pad:-shift_pad, shift_pad:-shift_pad]
                if float(ref_inner.std()) >= 6.0:
                    ncc = _ncc_max(b, ref_inner)
                else:
                    ncc = _ncc_single(b, a)
            else:
                ncc = _ncc_single(b, a)
            if ncc < occluded_thresh:
                occluded[r, c] = True

    mismatch_ratio = float(occluded.mean()) if occluded.size else 0.0
    return occluded, mismatch_ratio


class TemporalVoter:
    """Accumulate per-cell OCR candidate scores across multiple sharp frames."""

    def __init__(self, rows: int, cols: int):
        self.rows = rows
        self.cols = cols
        self.count = 0
        self.total_weight = 0.0
        self._scores: list[list[dict[str, float]]] = [
            [{} for _ in range(cols)] for _ in range(rows)
        ]
        self._best_sample: list[list[Optional[CellPrediction]]] = [
            [None for _ in range(cols)] for _ in range(rows)
        ]
        self._row_bounds: Optional[tuple[int, ...]] = None
        self._col_bounds: Optional[tuple[int, ...]] = None

    def add(self, grid_read: GridReadResult, weight: float = 1.0) -> None:
        if (grid_read.rows, grid_read.cols) != (self.rows, self.cols):
            raise ValueError(
                f"Voter dimension mismatch: {(grid_read.rows, grid_read.cols)} != {(self.rows, self.cols)}"
            )
        w = max(0.1, float(weight))
        self.count += 1
        self.total_weight += w
        if grid_read.row_bounds is not None and grid_read.col_bounds is not None:
            self._row_bounds = grid_read.row_bounds
            self._col_bounds = grid_read.col_bounds
        for r in range(self.rows):
            for c in range(self.cols):
                pred = grid_read.cells[r][c]
                bucket = self._scores[r][c]
                for ch, sc in pred.candidates:
                    bucket[ch] = bucket.get(ch, 0.0) + max(0.0, float(sc)) * w
                prev = self._best_sample[r][c]
                if prev is None or pred.confidence > prev.confidence:
                    self._best_sample[r][c] = pred

    def result(self) -> GridReadResult:
        denom = float(max(1e-6, self.total_weight))
        cells: list[list[CellPrediction]] = []
        letters: list[str] = []
        confs: list[float] = []

        for r in range(self.rows):
            row_preds: list[CellPrediction] = []
            row_chars: list[str] = []
            for c in range(self.cols):
                bucket = self._scores[r][c]
                sample = self._best_sample[r][c]
                ranked = sorted(bucket.items(), key=lambda kv: kv[1], reverse=True)
                top3 = tuple(
                    (ch, float(min(1.0, sc / denom))) for ch, sc in ranked[:3]
                )
                while len(top3) < 3:
                    top3 = top3 + (("?", 0.0),)
                letter, conf = top3[0]
                margin = float(top3[0][1] - top3[1][1])
                row_preds.append(
                    CellPrediction(
                        row=r,
                        col=c,
                        letter=letter,
                        confidence=conf,
                        margin=margin,
                        candidates=top3,
                        raw_candidates=sample.raw_candidates if sample else top3,
                        features=sample.features if sample else EMPTY_FEATURES,
                    )
                )
                row_chars.append(letter)
                confs.append(conf)
            cells.append(row_preds)
            letters.append("".join(row_chars))

        return GridReadResult(
            rows=self.rows,
            cols=self.cols,
            cells=cells,
            letters=letters,
            mean_confidence=float(np.mean(confs)) if confs else 0.0,
            row_bounds=self._row_bounds,
            col_bounds=self._col_bounds,
        )


class GridTracker:
    """Explicit 5-state machine tracker combining T2 detection, T3 OCR/search,
    and Lucas-Kanade + RANSAC Homography pose tracking."""

    def __init__(
        self,
        words: list[str],
        bank: Optional[TemplateBank] = None,
        config: Optional[TrackerConfig] = None,
    ):
        self.words = list(words)
        self.bank = bank if bank is not None else TemplateBank()
        self.config = config if config is not None else TrackerConfig()

        # Cumulative telemetry
        self.total_frames = 0
        self.full_detect_frames = 0
        self.search_runs = 0
        self.refine_runs = 0

        self._reset_internal()

    @property
    def full_detection_rate(self) -> float:
        return float(self.full_detect_frames) / float(max(1, self.total_frames))

    def _reset_internal(self) -> None:
        self.state = TrackerState.SEARCH
        self._lock_count = 0
        self._lost_counter = 0
        self._track_frame_idx = 0
        self._replacement_streak = 0

        self._rows = 0
        self._cols = 0
        self._cell_size = 48
        self._corners: Optional[np.ndarray] = None
        self._H_curr_to_ref: Optional[np.ndarray] = None
        self._H_ref_to_curr: Optional[np.ndarray] = None
        self._ref_grid: Optional[GridDetectionResult] = None
        self._ref_warped_norm: Optional[np.ndarray] = None

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None
        self._ref_pts: Optional[np.ndarray] = None

        self._voter: Optional[TemporalVoter] = None
        self._chosen_rotation: Optional[int] = None
        self._t3_result: Optional[OrientationSearchResult] = None
        self._last_searched_letters: Optional[tuple[str, ...]] = None
        self._occluded_cells: Optional[np.ndarray] = None
        self._occlusion_ratio = 0.0
        self._best_read_sharpness = 0.0
        self._refine_votes = 0
        self._last_refine_frame = 0

    def reset(self) -> None:
        """Reset state machine back to SEARCH (e.g., manual 'r' key)."""
        self._reset_internal()

    def _warped_size(self) -> tuple[int, int]:
        return self._cols * self._cell_size, self._rows * self._cell_size

    def _warped_corners(self) -> np.ndarray:
        w, h = self._warped_size()
        return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)

    def _seed_lk_points(
        self,
        gray: np.ndarray,
        corners: np.ndarray,
        H_curr_to_ref: np.ndarray,
        occluded_cells: Optional[np.ndarray] = None,
        existing_pts: Optional[np.ndarray] = None,
        max_new: Optional[int] = None,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Extract goodFeaturesToTrack inside unoccluded grid area and map to ref warped space."""
        h, w = gray.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        poly = np.round(corners).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillConvexPoly(mask, poly, 255)

        # Exclude occluded cells so LK doesn't attach to a hand/pen
        if occluded_cells is not None and np.any(occluded_cells) and self._H_ref_to_curr is not None:
            cs = self._cell_size
            occ_warped = np.zeros((self._rows * cs, self._cols * cs), dtype=np.uint8)
            for r in range(self._rows):
                for c in range(self._cols):
                    if occluded_cells[r, c]:
                        occ_warped[r * cs:(r + 1) * cs, c * cs:(c + 1) * cs] = 255
            occ_img = cv2.warpPerspective(
                occ_warped, self._H_ref_to_curr, (w, h), flags=cv2.INTER_NEAREST
            )
            mask[occ_img > 0] = 0

        # Avoid duplicating existing surviving anchor points during incremental re-seeding
        if existing_pts is not None and len(existing_pts) > 0:
            for pt in existing_pts.reshape(-1, 2):
                cv2.circle(mask, (int(round(pt[0])), int(round(pt[1]))), 10, 0, -1)

        target_corners = max_new if max_new is not None else self.config.max_lk_points
        if target_corners <= 0:
            return None, None

        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=target_corners,
            qualityLevel=0.01,
            minDistance=8,
            mask=mask,
            blockSize=5,
        )
        min_req = 1 if existing_pts is not None else self.config.min_inliers
        if pts is None or len(pts) < min_req:
            return None, None

        ref_pts = cv2.perspectiveTransform(pts.astype(np.float32), H_curr_to_ref)
        warped_w, warped_h = self._warped_size()
        rx = ref_pts[:, 0, 0]
        ry = ref_pts[:, 0, 1]
        valid = (rx >= 2.0) & (rx <= warped_w - 2.0) & (ry >= 2.0) & (ry <= warped_h - 2.0)
        pts = pts[valid].astype(np.float32)
        ref_pts = ref_pts[valid].astype(np.float32)
        if len(pts) < min_req:
            return None, None
        return pts, ref_pts

    def _track_lk_step(
        self,
        curr_gray: np.ndarray,
    ) -> tuple[bool, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], int, int, float]:
        """Track points with Forward-Backward LK + RANSAC Homography to reference warped grid."""
        if (
            self._prev_gray is None
            or self._prev_pts is None
            or self._ref_pts is None
            or len(self._prev_pts) < self.config.min_inliers
            or curr_gray.shape != self._prev_gray.shape
        ):
            return False, None, None, None, 0, 0, 0.0

        lk_params = dict(
            winSize=(21, 21),
            maxLevel=4,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        next_pts, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, curr_gray, self._prev_pts, None, **lk_params
        )
        if next_pts is None or st_fwd is None:
            return False, None, None, None, 0, 0, 0.0

        back_pts, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray, self._prev_gray, next_pts, None, **lk_params
        )
        if back_pts is None or st_bwd is None:
            return False, None, None, None, 0, 0, 0.0

        fb_err = np.linalg.norm(
            back_pts.reshape(-1, 2) - self._prev_pts.reshape(-1, 2), axis=1
        )
        h, w = curr_gray.shape[:2]
        nx = next_pts[:, 0, 0]
        ny = next_pts[:, 0, 1]
        in_bounds = (nx >= 0) & (nx < w) & (ny >= 0) & (ny < h)
        good = (
            (st_fwd.reshape(-1) == 1)
            & (st_bwd.reshape(-1) == 1)
            & (fb_err <= self.config.fb_max_err)
            & in_bounds
        )
        num_tracked = int(np.count_nonzero(good))
        if num_tracked < self.config.min_inliers:
            return False, None, None, None, num_tracked, 0, 0.0

        good_curr = next_pts[good].astype(np.float32)
        good_ref = self._ref_pts[good].astype(np.float32)

        from .from_scratch import is_t6_engine

        if is_t6_engine():
            from .from_scratch.homography import find_homography_ransac

            H_ref_to_curr, inlier_mask_bool = find_homography_ransac(
                good_ref.reshape(-1, 2),
                good_curr.reshape(-1, 2),
                reproj_thresh=self.config.ransac_reproj_thresh,
            )
            inlier_mask = (
                inlier_mask_bool.astype(np.uint8).reshape(-1, 1)
                if inlier_mask_bool is not None
                else None
            )
        else:
            H_ref_to_curr, inlier_mask = cv2.findHomography(
                good_ref, good_curr, cv2.RANSAC, self.config.ransac_reproj_thresh
            )
        if H_ref_to_curr is None or inlier_mask is None:
            return False, None, None, None, num_tracked, 0, 0.0

        inliers = inlier_mask.reshape(-1).astype(bool)
        num_inliers = int(np.count_nonzero(inliers))
        if num_inliers < self.config.min_inliers:
            return False, None, None, None, num_tracked, num_inliers, 0.0

        det = float(np.linalg.det(H_ref_to_curr))
        if abs(det) < 1e-8:
            return False, None, None, None, num_tracked, num_inliers, 0.0
        try:
            H_curr_to_ref = np.linalg.inv(H_ref_to_curr)
        except np.linalg.LinAlgError:
            return False, None, None, None, num_tracked, num_inliers, 0.0

        # Compute mean inlier reprojection error
        proj_inliers = cv2.perspectiveTransform(good_ref[inliers], H_ref_to_curr)
        reproj_err = float(
            np.mean(
                np.linalg.norm(
                    proj_inliers.reshape(-1, 2) - good_curr[inliers].reshape(-1, 2),
                    axis=1,
                )
            )
        )
        if reproj_err > self.config.max_reproj_err:
            return False, None, None, None, num_tracked, num_inliers, reproj_err

        new_corners = cv2.perspectiveTransform(
            self._warped_corners().reshape(-1, 1, 2), H_ref_to_curr
        ).reshape(4, 2).astype(np.float32)

        if not _quad_geometry_ok(new_corners, min_side=30.0):
            return False, None, None, None, num_tracked, num_inliers, reproj_err

        # Ensure grid center stays inside the frame
        center = new_corners.mean(axis=0)
        if not (-0.15 * w <= center[0] <= 1.15 * w and -0.15 * h <= center[1] <= 1.15 * h):
            return False, None, None, None, num_tracked, num_inliers, reproj_err

        # Keep only RANSAC inliers as active points
        self._prev_pts = good_curr[inliers]
        self._ref_pts = good_ref[inliers]
        return True, new_corners, H_curr_to_ref, H_ref_to_curr, num_tracked, num_inliers, reproj_err

    def _build_tracked_grid(
        self,
        corners: np.ndarray,
        H_curr_to_ref: np.ndarray,
        H_ref_to_curr: np.ndarray,
    ) -> GridDetectionResult:
        """Build a GridDetectionResult reflecting the live tracked pose without re-detecting."""
        assert self._ref_grid is not None
        cells = build_cell_map(self._rows, self._cols, self._cell_size, H_ref_to_curr)
        return GridDetectionResult(
            corners=corners,
            homography=H_curr_to_ref,
            inverse_homography=H_ref_to_curr,
            warped=self._ref_grid.warped,
            warped_binary=self._ref_grid.warped_binary,
            rows=self._rows,
            cols=self._cols,
            cell_size=self._cell_size,
            cells=cells,
            score=self._ref_grid.score,
        )

    def _run_read_vote(
        self,
        frame_full: np.ndarray,
        curr_gray: np.ndarray,
        grid: GridDetectionResult,
    ) -> tuple[float, bool, bool]:
        """Execute one READ step (sharpness gate + voting + cached search).

        Returns (sharpness, is_blurry, search_ran).
        """
        warped_gray, warped_bin = binarize_warped(
            grid.warped,
            use_illumination_norm=self.config.use_illumination_norm,
            is_arabic=(getattr(self.bank, "lang", "en") == "ar"),
        )
        grid.warped_binary = warped_bin
        sharpness = measure_sharpness(warped_gray)
        if sharpness < self.config.blur_thresh:
            return sharpness, True, False
        self._best_read_sharpness = max(self._best_read_sharpness, sharpness)

        search_ran = False
        need_orientation = (
            self._chosen_rotation is None
            or self._voter is None
            or (
                bool(self.words)
                and self._t3_result is not None
                and self._t3_result.found_count == 0
            )
        )
        if need_orientation:
            if self.config.search_mode == "wasla":
                from .free_path import solve_grid_free_path_with_orientation

                sol = solve_grid_free_path_with_orientation(
                    grid, self.words, self.bank, use_secondary_features=True
                )
            else:
                sol = solve_grid_with_orientation(
                    grid, self.words, self.bank, use_secondary_features=True
                )
            self.search_runs += 1
            search_ran = True
            self._chosen_rotation = sol.rotation_deg
            self._voter = TemporalVoter(sol.rows, sol.cols)
            self._voter.add(sol.grid_read)
            self._t3_result = sol
            self._last_searched_letters = tuple(sol.grid_read.letters)
        else:
            rot_code = dict(ROTATION_CODES)[self._chosen_rotation]
            if rot_code is None:
                rot_bin = warped_bin
                r_rows, r_cols = grid.rows, grid.cols
            else:
                rot_bin = cv2.rotate(warped_bin, rot_code)
                if self._chosen_rotation in (90, 270):
                    r_rows, r_cols = grid.cols, grid.rows
                else:
                    r_rows, r_cols = grid.rows, grid.cols

            if getattr(self.bank, "lang", "en") == "ar":
                from .arabic_ocr import read_arabic_grid

                grid_read = read_arabic_grid(
                    rot_bin, r_rows, r_cols, self.bank, use_secondary_features=True
                )
            else:
                grid_read = read_grid(
                    rot_bin, r_rows, r_cols, self.bank, use_secondary_features=True
                )
            self._voter.add(grid_read)
            voted_read = self._voter.result()
            voted_letters = tuple(voted_read.letters)

            # Re-run search ONLY if the voted letter matrix actually changed
            if voted_letters != self._last_searched_letters:
                if self.config.search_mode == "wasla":
                    from .free_path import search_words_free_path

                    outcomes = search_words_free_path(voted_read, self.words, allow_tolerant=True)
                else:
                    outcomes = search_words(voted_read, self.words, allow_tolerant=True)
                self.search_runs += 1
                search_ran = True
                exact_count = sum(1 for o in outcomes.values() if o.status == "exact")
                found_count = sum(1 for o in outcomes.values() if o.found)
                match_scores = [
                    m.avg_score for o in outcomes.values() for m in o.matches
                ]
                mean_match_score = float(np.mean(match_scores)) if match_scores else 0.0
                unrotated = _unrotate_outcomes(
                    outcomes, grid.rows, grid.cols, self._chosen_rotation
                )
                self._t3_result = OrientationSearchResult(
                    rotation_deg=self._chosen_rotation,
                    rows=voted_read.rows,
                    cols=voted_read.cols,
                    grid_read=voted_read,
                    outcomes=outcomes,
                    unrotated_outcomes=unrotated,
                    exact_count=exact_count,
                    found_count=found_count,
                    mean_match_score=mean_match_score,
                )
                self._last_searched_letters = voted_letters
            elif self._t3_result is not None:
                self._t3_result.grid_read = voted_read

        if self._voter is not None and self._voter.count >= self.config.vote_frames:
            # Finalize READ -> TRACK
            self._ref_grid = grid
            # Store compact 20px/cell reference for sub-millisecond occlusion & replacement checks
            self._ref_warped_norm = cv2.resize(
                warped_gray, (grid.cols * 20, grid.rows * 20), interpolation=cv2.INTER_AREA
            )
            self._occluded_cells = np.zeros((grid.rows, grid.cols), dtype=bool)
            self._occlusion_ratio = 0.0
            self._track_frame_idx = 0
            self._replacement_streak = 0
            self._H_curr_to_ref = grid.homography
            self._H_ref_to_curr = grid.inverse_homography
            self._corners = grid.corners
            pts, ref_pts = self._seed_lk_points(
                curr_gray, grid.corners, grid.homography, None
            )
            if pts is not None and ref_pts is not None:
                self._prev_pts = pts
                self._ref_pts = ref_pts
                self.state = TrackerState.TRACK
            else:
                self._prev_pts = None
                self._ref_pts = None
                self.state = TrackerState.LOST
                self._lost_counter = 0

        return sharpness, False, search_ran

    def _run_track_refine(
        self,
        frame_full: np.ndarray,
        H_c2r: np.ndarray,
        H_r2c: np.ndarray,
        corners: np.ndarray,
    ) -> tuple[float, bool]:
        """Opportunistically add a sharper steady-frame OCR vote while in TRACK.

        Only runs when some words are still missing, the grid is steady and
        unoccluded, and either sharpness improved or confidence is still soft.
        Returns (sharpness, search_ran).
        """
        if self._t3_result is None or self._voter is None:
            return 0.0, False

        # Respect track_refine_interval even if this frame fails sharpness or worthiness
        self._last_refine_frame = self._track_frame_idx

        w_w, w_h = self._warped_size()
        from .from_scratch import is_t6_engine

        if is_t6_engine():
            from .from_scratch.warp import warp_perspective_bilinear

            warped_bgr = warp_perspective_bilinear(frame_full, H_c2r, (w_w, w_h))
        else:
            warped_bgr = cv2.warpPerspective(
                frame_full, H_c2r, (w_w, w_h), flags=cv2.INTER_LINEAR
            )
        warped_gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
        sharpness = measure_sharpness(warped_gray)
        if sharpness < self.config.blur_thresh:
            return sharpness, False

        worthy = (
            sharpness >= self._best_read_sharpness * self.config.track_refine_min_sharpness_gain
            or self._t3_result.grid_read.mean_confidence < 0.85
            or self._t3_result.found_count == 0
        )
        if not worthy:
            return sharpness, False

        warped_gray, warped_bin = binarize_warped(
            warped_bgr,
            use_illumination_norm=self.config.use_illumination_norm,
            is_arabic=(getattr(self.bank, "lang", "en") == "ar"),
        )
        self._refine_votes += 1
        self.refine_runs += 1

        if sharpness > self._best_read_sharpness and self._ref_grid is not None:
            self._ref_grid.warped = warped_bgr
            self._ref_grid.warped_binary = warped_bin
            self._ref_warped_norm = cv2.resize(
                warped_gray, (self._cols * 20, self._rows * 20), interpolation=cv2.INTER_AREA
            )

        # Case A: nothing was found yet -> retry 4-rotation orientation solver
        if self._t3_result.found_count == 0:
            cells = build_cell_map(self._rows, self._cols, self._cell_size, H_r2c)
            temp_grid = GridDetectionResult(
                corners=corners,
                homography=H_c2r,
                inverse_homography=H_r2c,
                warped=warped_bgr,
                warped_binary=warped_bin,
                rows=self._rows,
                cols=self._cols,
                cell_size=self._cell_size,
                cells=cells,
                score=self._ref_grid.score if self._ref_grid else 1.0,
            )
            if self.config.search_mode == "wasla":
                from .free_path import solve_grid_free_path_with_orientation

                sol = solve_grid_free_path_with_orientation(
                    temp_grid, self.words, self.bank, use_secondary_features=True
                )
            else:
                sol = solve_grid_with_orientation(
                    temp_grid, self.words, self.bank, use_secondary_features=True
                )
            self.search_runs += 1
            if (
                sol.found_count > 0
                or sol.grid_read.mean_confidence > self._t3_result.grid_read.mean_confidence
            ):
                self._chosen_rotation = sol.rotation_deg
                self._voter = TemporalVoter(sol.rows, sol.cols)
                self._voter.add(sol.grid_read)
                self._t3_result = sol
                self._last_searched_letters = tuple(sol.grid_read.letters)
            self._best_read_sharpness = max(self._best_read_sharpness, sharpness)
            return sharpness, True

        # Case B: partial words found -> add sharpness-weighted vote at current rotation
        rot_code = dict(ROTATION_CODES)[self._chosen_rotation]
        if rot_code is None:
            rot_bin = warped_bin
            r_rows, r_cols = self._rows, self._cols
        else:
            rot_bin = cv2.rotate(warped_bin, rot_code)
            if self._chosen_rotation in (90, 270):
                r_rows, r_cols = self._cols, self._rows
            else:
                r_rows, r_cols = self._rows, self._cols

        if getattr(self.bank, "lang", "en") == "ar":
            from .arabic_ocr import read_arabic_grid

            grid_read = read_arabic_grid(
                rot_bin, r_rows, r_cols, self.bank, use_secondary_features=True
            )
        else:
            grid_read = read_grid(
                rot_bin, r_rows, r_cols, self.bank, use_secondary_features=True
            )
        weight = min(3.0, max(1.0, sharpness / max(1.0, self._best_read_sharpness)))
        self._voter.add(grid_read, weight=weight)
        self._best_read_sharpness = max(self._best_read_sharpness, sharpness)

        voted_read = self._voter.result()
        voted_letters = tuple(voted_read.letters)
        if voted_letters == self._last_searched_letters:
            self._t3_result.grid_read = voted_read
            return sharpness, False

        if self.config.search_mode == "wasla":
            from .free_path import search_words_free_path

            outcomes = search_words_free_path(voted_read, self.words, allow_tolerant=True)
        else:
            outcomes = search_words(voted_read, self.words, allow_tolerant=True)
        self.search_runs += 1
        self._last_searched_letters = voted_letters

        exact_count = sum(1 for o in outcomes.values() if o.status == "exact")
        found_count = sum(1 for o in outcomes.values() if o.found)
        match_scores = [m.avg_score for o in outcomes.values() for m in o.matches]
        mean_match_score = float(np.mean(match_scores)) if match_scores else 0.0
        unrotated = _unrotate_outcomes(
            outcomes, self._rows, self._cols, self._chosen_rotation
        )
        prev = self._t3_result
        improved = (
            found_count > prev.found_count
            or (found_count == prev.found_count and exact_count > prev.exact_count)
            or (
                found_count == prev.found_count
                and exact_count == prev.exact_count
                and voted_read.mean_confidence >= prev.grid_read.mean_confidence
            )
        )
        if improved:
            self._t3_result = OrientationSearchResult(
                rotation_deg=self._chosen_rotation,
                rows=voted_read.rows,
                cols=voted_read.cols,
                grid_read=voted_read,
                outcomes=outcomes,
                unrotated_outcomes=unrotated,
                exact_count=exact_count,
                found_count=found_count,
                mean_match_score=mean_match_score,
            )
        return sharpness, True

    def update(
        self,
        frame_full: np.ndarray,
        binary_small: np.ndarray,
        scale: float,
        settings: Optional[PreprocessSettings] = None,
    ) -> TrackingFrameResult:
        """Process one video frame through the 5-state machine."""
        self.total_frames += 1
        curr_gray = cv2.cvtColor(frame_full, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is not None and curr_gray.shape != self._prev_gray.shape:
            self._reset_internal()

        full_detection_ran = False
        search_ran = False
        num_tracked = 0
        num_inliers = 0
        reproj_err = 0.0
        sharpness = 0.0
        is_blurry = False
        paper_replaced = False
        active_grid: Optional[GridDetectionResult] = None

        # LOST -> hold briefly so state is visible, then return to SEARCH
        if self.state == TrackerState.LOST:
            self._lost_counter += 1
            if self._lost_counter >= self.config.lost_hold_frames:
                self._reset_internal()
            else:
                self._prev_gray = curr_gray
                return TrackingFrameResult(
                    state=TrackerState.LOST,
                    corners=None,
                    homography=None,
                    inverse_homography=None,
                    rows=0,
                    cols=0,
                    cell_size=self._cell_size,
                    grid=None,
                    t3_result=None,
                    full_detection_ran=False,
                    search_ran=False,
                    num_tracked_points=0,
                    num_inliers=0,
                    reprojection_error=0.0,
                    sharpness=0.0,
                    is_blurry=False,
                    occluded_cells=None,
                    occlusion_ratio=0.0,
                    paper_replaced=False,
                )

        if self.state == TrackerState.SEARCH:
            full_detection_ran = True
            self.full_detect_frames += 1
            grid = detect_grid_robust(
                frame_full,
                binary_small,
                scale,
                settings=settings,
                use_illumination_norm=self.config.use_illumination_norm,
                is_arabic=(getattr(self.bank, "lang", "en") == "ar"),
            )
            if grid is not None:
                active_grid = grid
                self._rows = grid.rows
                self._cols = grid.cols
                self._cell_size = grid.cell_size
                self._corners = grid.corners
                self._H_curr_to_ref = grid.homography
                self._H_ref_to_curr = grid.inverse_homography
                self._ref_grid = grid
                self._lock_count = 1
                warped_gray = cv2.cvtColor(grid.warped, cv2.COLOR_BGR2GRAY)
                sharpness = measure_sharpness(warped_gray)
                if sharpness < self.config.blur_thresh:
                    is_blurry = True
                    self._lock_count = 0
                    self.state = TrackerState.LOCK
                elif self.config.lock_frames <= 1:
                    self.state = TrackerState.READ
                    sharpness, is_blurry, search_ran = self._run_read_vote(
                        frame_full, curr_gray, grid
                    )
                else:
                    self.state = TrackerState.LOCK

        elif self.state == TrackerState.LOCK:
            full_detection_ran = True
            self.full_detect_frames += 1
            grid = detect_grid_robust(
                frame_full,
                binary_small,
                scale,
                settings=settings,
                use_illumination_norm=self.config.use_illumination_norm,
                is_arabic=(getattr(self.bank, "lang", "en") == "ar"),
            )
            if grid is None:
                self._reset_internal()
            else:
                active_grid = grid
                warped_gray = cv2.cvtColor(grid.warped, cv2.COLOR_BGR2GRAY)
                sharpness = measure_sharpness(warped_gray)
                same_dims = (grid.rows, grid.cols) == (self._rows, self._cols)
                shift = (
                    float(np.mean(np.linalg.norm(grid.corners - self._corners, axis=1)))
                    if self._corners is not None
                    else 0.0
                )
                self._corners = grid.corners
                self._H_curr_to_ref = grid.homography
                self._H_ref_to_curr = grid.inverse_homography
                self._ref_grid = grid

                if not same_dims:
                    self._rows, self._cols = grid.rows, grid.cols
                    self._lock_count = 1
                elif sharpness < self.config.blur_thresh:
                    is_blurry = True
                    # Do not advance lock on blurry frames
                elif shift > self.config.max_lock_corner_shift:
                    self._lock_count = 1
                else:
                    self._lock_count += 1
                    if self._lock_count >= self.config.lock_frames:
                        self.state = TrackerState.READ
                        self._voter = None
                        self._chosen_rotation = None
                        # Seed LK so READ can also track across frames
                        pts, ref_pts = self._seed_lk_points(
                            curr_gray, grid.corners, grid.homography, None
                        )
                        self._prev_pts = pts
                        self._ref_pts = ref_pts

        elif self.state == TrackerState.READ:
            # Prefer LK tracking during READ so we avoid unnecessary full detection
            tracked_ok, new_corners, H_c2r, H_r2c, num_tracked, num_inliers, reproj_err = (
                self._track_lk_step(curr_gray)
            )
            grid: Optional[GridDetectionResult] = None
            if tracked_ok and new_corners is not None and H_c2r is not None and H_r2c is not None:
                w_w, w_h = self._warped_size()
                warped = cv2.warpPerspective(
                    frame_full, H_c2r, (w_w, w_h), flags=cv2.INTER_LINEAR
                )
                self._corners = new_corners
                self._H_curr_to_ref = H_c2r
                self._H_ref_to_curr = H_r2c
                cells = build_cell_map(self._rows, self._cols, self._cell_size, H_r2c)
                grid = GridDetectionResult(
                    corners=new_corners,
                    homography=H_c2r,
                    inverse_homography=H_r2c,
                    warped=warped,
                    warped_binary=np.zeros((w_h, w_w), dtype=np.uint8),
                    rows=self._rows,
                    cols=self._cols,
                    cell_size=self._cell_size,
                    cells=cells,
                    score=self._ref_grid.score if self._ref_grid else 1.0,
                )
            else:
                full_detection_ran = True
                self.full_detect_frames += 1
                grid = detect_grid_robust(
                    frame_full,
                    binary_small,
                    scale,
                    settings=settings,
                    use_illumination_norm=self.config.use_illumination_norm,
                    is_arabic=(getattr(self.bank, "lang", "en") == "ar"),
                )
                if grid is not None and (grid.rows, grid.cols) == (self._rows, self._cols):
                    self._corners = grid.corners
                    self._H_curr_to_ref = grid.homography
                    self._H_ref_to_curr = grid.inverse_homography
                    pts, ref_pts = self._seed_lk_points(
                        curr_gray, grid.corners, grid.homography, None
                    )
                    self._prev_pts = pts
                    self._ref_pts = ref_pts
                else:
                    grid = None

            if grid is None:
                self.state = TrackerState.LOST
                self._lost_counter = 0
                self._prev_pts = None
                self._ref_pts = None
            else:
                active_grid = grid
                sharpness, is_blurry, search_ran = self._run_read_vote(
                    frame_full, curr_gray, grid
                )

        elif self.state == TrackerState.TRACK:
            tracked_ok, new_corners, H_c2r, H_r2c, num_tracked, num_inliers, reproj_err = (
                self._track_lk_step(curr_gray)
            )
            if not tracked_ok or new_corners is None or H_c2r is None or H_r2c is None:
                self.state = TrackerState.LOST
                self._lost_counter = 0
                self._prev_pts = None
                self._ref_pts = None
            else:
                corner_shift = (
                    float(np.mean(np.linalg.norm(new_corners - self._corners, axis=1)))
                    if self._corners is not None
                    else float("inf")
                )
                self._corners = new_corners
                self._H_curr_to_ref = H_c2r
                self._H_ref_to_curr = H_r2c
                self._track_frame_idx += 1
                active_grid = self._build_tracked_grid(new_corners, H_c2r, H_r2c)

                # Periodic lightweight occlusion & paper-replacement check (warp directly to 20px/cell)
                if (
                    self._ref_warped_norm is not None
                    and self._track_frame_idx % self.config.cell_check_interval == 0
                ):
                    scale_20 = 20.0 / float(max(1, self._cell_size))
                    S_20 = np.array(
                        [[scale_20, 0.0, 0.0], [0.0, scale_20, 0.0], [0.0, 0.0, 1.0]],
                        dtype=np.float64,
                    )
                    from .from_scratch import is_t6_engine

                    if is_t6_engine():
                        from .from_scratch.warp import warp_perspective_bilinear

                        curr_small = warp_perspective_bilinear(
                            curr_gray, S_20 @ H_c2r, (self._cols * 20, self._rows * 20)
                        )
                    else:
                        curr_small = cv2.warpPerspective(
                            curr_gray,
                            S_20 @ H_c2r,
                            (self._cols * 20, self._rows * 20),
                            flags=cv2.INTER_LINEAR,
                        )
                    occ_mask, mismatch_ratio = compute_cell_similarity(
                        self._ref_warped_norm,
                        curr_small,
                        self._rows,
                        self._cols,
                        occluded_thresh=self.config.cell_ncc_occluded_thresh,
                    )
                    self._occluded_cells = occ_mask
                    self._occlusion_ratio = mismatch_ratio

                    if mismatch_ratio >= self.config.replacement_mismatch_ratio:
                        w_w, w_h = self._warped_size()
                        curr_warped_gray = cv2.warpPerspective(
                            curr_gray, H_c2r, (w_w, w_h), flags=cv2.INTER_LINEAR
                        )
                        sharpness = measure_sharpness(curr_warped_gray)
                        if sharpness >= self.config.blur_thresh * 0.7:
                            self._replacement_streak += 1
                            if self._replacement_streak >= self.config.replacement_confirm_checks:
                                paper_replaced = True
                                self._reset_internal()
                                active_grid = None
                    else:
                        self._replacement_streak = 0

                # Smart background refinement: add sharper steady-frame OCR votes if words are still missing
                if (
                    self.state == TrackerState.TRACK
                    and bool(self.words)
                    and self._t3_result is not None
                    and self._t3_result.found_count < len(self.words)
                    and self._voter is not None
                    and self._refine_votes < self.config.track_refine_max_votes
                    and (self._track_frame_idx - self._last_refine_frame) >= self.config.track_refine_interval
                    and self._occlusion_ratio <= self.config.track_refine_max_occlusion
                    and corner_shift <= self.config.track_refine_max_shift
                ):
                    ref_sharp, ref_searched = self._run_track_refine(
                        frame_full, H_c2r, H_r2c, new_corners
                    )
                    if ref_sharp > 0.0:
                        sharpness = ref_sharp
                    if ref_searched:
                        search_ran = True
                    active_grid = self._build_tracked_grid(new_corners, H_c2r, H_r2c)

                # Incrementally top-up LK features on unoccluded region while keeping surviving anchors
                if (
                    self.state == TrackerState.TRACK
                    and self._prev_pts is not None
                    and self._ref_pts is not None
                    and len(self._prev_pts) < int(self.config.reseed_ratio * self.config.max_lk_points)
                ):
                    needed = self.config.max_lk_points - len(self._prev_pts)
                    add_pts, add_ref = self._seed_lk_points(
                        curr_gray,
                        new_corners,
                        H_c2r,
                        self._occluded_cells,
                        existing_pts=self._prev_pts,
                        max_new=needed,
                    )
                    if add_pts is not None and add_ref is not None:
                        self._prev_pts = np.vstack((self._prev_pts, add_pts))
                        self._ref_pts = np.vstack((self._ref_pts, add_ref))

        self._prev_gray = curr_gray
        return TrackingFrameResult(
            state=self.state,
            corners=self._corners.copy() if self._corners is not None else None,
            homography=self._H_curr_to_ref.copy() if self._H_curr_to_ref is not None else None,
            inverse_homography=(
                self._H_ref_to_curr.copy() if self._H_ref_to_curr is not None else None
            ),
            rows=self._rows,
            cols=self._cols,
            cell_size=self._cell_size,
            grid=active_grid,
            t3_result=self._t3_result,
            full_detection_ran=full_detection_ran,
            search_ran=search_ran,
            num_tracked_points=num_tracked,
            num_inliers=num_inliers,
            reprojection_error=reproj_err,
            sharpness=sharpness,
            is_blurry=is_blurry,
            occluded_cells=(
                self._occluded_cells.copy() if self._occluded_cells is not None else None
            ),
            occlusion_ratio=self._occlusion_ratio,
            paper_replaced=paper_replaced,
        )


def draw_t4_hud(
    frame: np.ndarray,
    result: TrackingFrameResult,
    tracker: GridTracker,
) -> np.ndarray:
    """Draw T4 state badge, tracked grid outline, occlusion markers, and tracking telemetry."""
    if result.grid is not None:
        draw_grid_overlay(frame, result.grid)

        # Mark occluded cells on the live frame
        if result.occluded_cells is not None and np.any(result.occluded_cells):
            for r in range(result.rows):
                for c in range(result.cols):
                    if result.occluded_cells[r, c]:
                        ix, iy = result.grid.cells[r][c].image_center
                        cv2.circle(
                            frame, (int(round(ix)), int(round(iy))), 6, (0, 0, 255), 2
                        )

    # Top-right state machine badge
    h, w = frame.shape[:2]
    badge_color = STATE_COLORS[result.state]
    label = f"STATE: {result.state.value}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
    bx0 = max(10, w - tw - 28)
    cv2.rectangle(frame, (bx0, 10), (w - 10, 18 + th + 12), (25, 25, 25), -1)
    cv2.rectangle(frame, (bx0, 10), (w - 10, 18 + th + 12), badge_color, 2)
    cv2.putText(
        frame,
        label,
        (bx0 + 9, 14 + th),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        badge_color,
        2,
        cv2.LINE_AA,
    )

    # Bottom telemetry bar
    info = (
        f"T4  FullDet={tracker.full_detection_rate * 100:.1f}%  "
        f"Inliers={result.num_inliers}  "
        f"Reproj={result.reprojection_error:.2f}px  "
        f"Occ={result.occlusion_ratio * 100:.0f}%"
    )
    if result.t3_result is not None:
        info += f"  Words={result.t3_result.found_count}/{len(tracker.words)}"
    if result.is_blurry:
        info += "  [BLUR]"
    if result.paper_replaced:
        info += "  [NEW PAPER]"

    cv2.putText(
        frame,
        info,
        (10, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 220, 255),
        2,
        cv2.LINE_AA,
    )
    return frame
