from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

MIN_GRID_DIM = 8
MAX_GRID_DIM = 16
DIRECTIONS_8 = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


@dataclass(frozen=True)
class CellInfo:
    """Metadata for a single grid cell in warped and original image space."""

    row: int
    col: int
    warped_center: tuple[float, float]
    image_center: tuple[float, float]
    neighbors: tuple[tuple[int, int], ...]


@dataclass
class GridDetectionResult:
    """Output of T2 grid detection, perspective warp, and cell mapping."""

    corners: np.ndarray          # (4, 2) float32 in full-res image: TL, TR, BR, BL
    homography: np.ndarray       # (3, 3) float64: full-res image -> warped grid
    inverse_homography: np.ndarray  # (3, 3) float64: warped grid -> full-res image
    warped: np.ndarray           # BGR warped grid image with square cells
    warped_binary: np.ndarray    # Binary warped grid image (ink = 255)
    rows: int
    cols: int
    cell_size: int
    cells: list[list[CellInfo]]  # [row][col] -> CellInfo
    score: float


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points consistently as [TL, TR, BR, BL] regardless of rotation."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    cw = pts[np.argsort(angles)]  # clockwise in image coords (+y down)
    tl_idx = int(np.argmin(cw.sum(axis=1)))
    return np.roll(cw, -tl_idx, axis=0).astype(np.float32)


def _quad_geometry_ok(pts: np.ndarray, min_side: float = 35.0) -> bool:
    """Reject degenerate or overly skewed quadrilaterals."""
    ordered = order_corners(pts)
    for i in range(4):
        p0 = ordered[i]
        p1 = ordered[(i + 1) % 4]
        p2 = ordered[(i + 2) % 4]
        v1 = p0 - p1
        v2 = p2 - p1
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < min_side or n2 < min_side:
            return False
        cos_a = float(np.dot(v1, v2) / (n1 * n2 + 1e-9))
        if abs(cos_a) > 0.88:  # angle < ~28 deg or > ~152 deg
            return False
    return True


def find_quad_candidates(binary: np.ndarray, min_area_ratio: float = 0.03) -> list[np.ndarray]:
    """Extract convex quadrilateral contours from a binary image."""
    img_area = float(binary.shape[0] * binary.shape[1])
    min_area = img_area * min_area_ratio
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[tuple[float, np.ndarray]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts = approx.reshape(4, 2).astype(np.float32)
            if _quad_geometry_ok(pts):
                candidates.append((area, order_corners(pts)))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [pts for _, pts in candidates]


def _trim_outer_border(profile: np.ndarray) -> tuple[int, int]:
    """Trim solid outer frame border ink touching profile edges if present."""
    n = len(profile)
    max_trim = max(2, int(0.08 * n))
    start = 0
    if profile[:max_trim].max() > 0.45:
        while start < max_trim and profile[start] > 0.12:
            start += 1
        while start < max_trim and profile[start] > 0.05:
            start += 1

    end = n
    if profile[n - max_trim:].max() > 0.45:
        while end > n - max_trim and profile[end - 1] > 0.12:
            end -= 1
        while end > n - max_trim and profile[end - 1] > 0.05:
            end -= 1

    if end - start < n * 0.7:
        return 0, n
    return start, end


def _count_grid_lines(profile: np.ndarray) -> Optional[int]:
    """Detect internal grid lines if present and return cell count."""
    n = len(profile)
    line_mask = profile > 0.60
    if not np.any(line_mask):
        return None
    diffs = np.diff(line_mask.astype(np.int8), prepend=0, append=0)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    centers = [0.5 * (s + e) for s, e in zip(starts, ends) if (e - s) <= max(6, 0.03 * n)]
    if len(centers) < MIN_GRID_DIM - 1:
        return None

    # Exclude outer border lines if they sit at the very edges
    internal = [c for c in centers if 0.04 * n < c < 0.96 * n]
    if MIN_GRID_DIM - 1 <= len(internal) <= MAX_GRID_DIM - 1:
        spacings = np.diff(internal)
        if len(spacings) > 0 and spacings.std() / (spacings.mean() + 1e-6) < 0.18:
            return len(internal) + 1
    return None


def _count_ink_runs(seg: np.ndarray) -> int:
    """Count distinct letter ink clusters along a 1D projection segment."""
    active = seg > max(0.04, 0.18 * float(seg.max()))
    diffs = np.diff(active.astype(np.int8), prepend=0, append=0)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    min_gap = max(3, int(len(seg) / (MAX_GRID_DIM * 5)))
    merged: list[list[int]] = []
    for st, en in zip(starts, ends):
        if en - st < 2:
            continue
        if merged and st - merged[-1][1] < min_gap:
            merged[-1][1] = int(en)
        else:
            merged.append([int(st), int(en)])
    return len(merged)


def estimate_divisions(profile: np.ndarray) -> Optional[tuple[int, float]]:
    """Estimate number of cells (8..16) and regularity score from 1D ink profile."""
    if profile.max() < 0.06 or profile.mean() < 0.02:
        return None

    line_count = _count_grid_lines(profile)
    if line_count is not None:
        return line_count, 0.95

    start, end = _trim_outer_border(profile)
    seg = profile[start:end]
    span = len(seg)
    if span < 80:
        return None

    run_count = _count_ink_runs(seg)
    best_n = None
    best_score = -1.0

    for n in range(MIN_GRID_DIM, MAX_GRID_DIM + 1):
        step = span / n
        margin = max(1, int(0.14 * step))

        boundary_vals = []
        for i in range(1, n):
            b = int(round(i * step))
            lo = max(0, b - margin)
            hi = min(span, b + margin + 1)
            boundary_vals.append(float(seg[lo:hi].min()))

        cell_peaks = []
        cell_mids = []
        for i in range(n):
            c0 = int(round((i + 0.15) * step))
            c1 = int(round((i + 0.85) * step))
            m0 = int(round((i + 0.35) * step))
            m1 = int(round((i + 0.65) * step))
            cell_slice = seg[c0:max(c0 + 1, c1)]
            mid_slice = seg[m0:max(m0 + 1, m1)]
            cell_peaks.append(float(cell_slice.max()))
            cell_mids.append(float(mid_slice.mean()))

        min_cell_peak = min(cell_peaks)
        mean_cell_peak = float(np.mean(cell_peaks))
        mean_boundary = float(np.mean(boundary_vals))
        max_boundary = float(np.max(boundary_vals))

        # Every cell must actually contain ink, and boundaries must be valleys
        if min_cell_peak < 0.05 or mean_cell_peak < 0.10:
            continue
        if mean_boundary > 0.45 * mean_cell_peak:
            continue

        # Penalize halving (e.g., N=8 when true is 16 has valleys in cell centers)
        mid_min = min(cell_mids)
        contrast = (mean_cell_peak - mean_boundary) / (mean_cell_peak + 1e-6)
        valley_clean = 1.0 - min(1.0, max_boundary / (mean_cell_peak + 1e-6))
        mid_support = min(1.0, mid_min / (0.35 * mean_cell_peak + 1e-6))
        run_bonus = 0.20 if run_count == n else (-0.05 * min(4, abs(run_count - n)))

        score = 0.45 * contrast + 0.30 * valley_clean + 0.25 * mid_support + run_bonus
        if score > best_score:
            best_score = score
            best_n = n

    if best_n is None or best_score < 0.45:
        return None
    return best_n, float(best_score)


def _score_candidate(binary_small: np.ndarray, quad_small: np.ndarray,
                     eval_size: int = 480) -> Optional[tuple[int, int, float]]:
    """Warp a candidate quad on downscaled binary and check if it is a valid grid."""
    dst = np.array(
        [[0, 0], [eval_size, 0], [eval_size, eval_size], [0, eval_size]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(quad_small, dst)
    warped_bin = cv2.warpPerspective(
        binary_small, M, (eval_size, eval_size), flags=cv2.INTER_NEAREST
    )

    col_profile = warped_bin.mean(axis=0) / 255.0
    row_profile = warped_bin.mean(axis=1) / 255.0

    col_est = estimate_divisions(col_profile)
    row_est = estimate_divisions(row_profile)
    if col_est is None or row_est is None:
        return None

    cols, col_score = col_est
    rows, row_score = row_est
    return rows, cols, 0.5 * (col_score + row_score)


def refine_corners_subpixel(gray_full: np.ndarray, corners_full: np.ndarray) -> np.ndarray:
    """Refine corner positions to sub-pixel accuracy on the full-res grayscale frame."""
    refined = corners_full.reshape(-1, 1, 2).astype(np.float32).copy()
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    cv2.cornerSubPix(gray_full, refined, (5, 5), (-1, -1), criteria)
    refined_2d = refined.reshape(4, 2)
    # Guard against wild jumps on low-contrast corners
    shifts = np.linalg.norm(refined_2d - corners_full, axis=1)
    if np.any(shifts > 10.0):
        return corners_full.astype(np.float32)
    return refined_2d


def build_cell_map(rows: int, cols: int, cell_size: int,
                   inv_homography: np.ndarray) -> list[list[CellInfo]]:
    """Build (rows x cols) CellInfo map with image-space centers and 8-neighbors."""
    warped_centers = np.array(
        [[(c + 0.5) * cell_size, (r + 0.5) * cell_size]
         for r in range(rows) for c in range(cols)],
        dtype=np.float32,
    ).reshape(-1, 1, 2)

    img_centers = cv2.perspectiveTransform(warped_centers, inv_homography).reshape(rows, cols, 2)

    cells: list[list[CellInfo]] = []
    for r in range(rows):
        row_cells: list[CellInfo] = []
        for c in range(cols):
            neighbors = tuple(
                (r + dr, c + dc)
                for dr, dc in DIRECTIONS_8
                if 0 <= r + dr < rows and 0 <= c + dc < cols
            )
            wx = float((c + 0.5) * cell_size)
            wy = float((r + 0.5) * cell_size)
            ix, iy = float(img_centers[r, c, 0]), float(img_centers[r, c, 1])
            row_cells.append(CellInfo(
                row=r,
                col=c,
                warped_center=(wx, wy),
                image_center=(ix, iy),
                neighbors=neighbors,
            ))
        cells.append(row_cells)
    return cells


def detect_grid(frame_full: np.ndarray, binary_small: np.ndarray,
                scale: float, cell_size: int = 48) -> Optional[GridDetectionResult]:
    """Detect the word-search grid, warp to square cells, and build the cell map.

    Returns None when no valid grid is present (rejection).
    """
    candidates = find_quad_candidates(binary_small)
    if not candidates:
        # Fallback with light morphological close to bridge small breaks in the frame
        from .from_scratch import is_t6_engine

        if is_t6_engine():
            from .from_scratch.morphology import closing, make_structuring_element

            closed = closing(binary_small, make_structuring_element("rect", (3, 3)))
        else:
            closed = cv2.morphologyEx(
                binary_small, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
            )
        candidates = find_quad_candidates(closed)
    if not candidates:
        return None

    best_match = None
    best_score = -1.0
    for quad in candidates[:8]:
        scored = _score_candidate(binary_small, quad)
        if scored is None:
            continue
        rows, cols, score = scored
        if score > best_score:
            best_score = score
            best_match = (quad, rows, cols, score)

    if best_match is None:
        return None

    quad_small, rows, cols, score = best_match
    corners_full = order_corners(quad_small / scale)
    gray_full = cv2.cvtColor(frame_full, cv2.COLOR_BGR2GRAY)
    corners_refined = refine_corners_subpixel(gray_full, corners_full)

    warped_w = cols * cell_size
    warped_h = rows * cell_size
    dst_pts = np.array(
        [[0, 0], [warped_w, 0], [warped_w, warped_h], [0, warped_h]],
        dtype=np.float32,
    )
    from .from_scratch import is_t6_engine

    if is_t6_engine():
        from .from_scratch.homography import compute_homography_dlt
        from .from_scratch.warp import warp_perspective_bilinear

        M = compute_homography_dlt(corners_refined, dst_pts)
        M_inv = compute_homography_dlt(dst_pts, corners_refined)
        warped = warp_perspective_bilinear(frame_full, M, (warped_w, warped_h))
    else:
        M = cv2.getPerspectiveTransform(corners_refined, dst_pts)
        M_inv = cv2.getPerspectiveTransform(dst_pts, corners_refined)
        warped = cv2.warpPerspective(
            frame_full, M, (warped_w, warped_h), flags=cv2.INTER_LINEAR
        )
    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    warped_binary = cv2.adaptiveThreshold(
        warped_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 10
    )

    cells = build_cell_map(rows, cols, cell_size, M_inv)
    return GridDetectionResult(
        corners=corners_refined,
        homography=M,
        inverse_homography=M_inv,
        warped=warped,
        warped_binary=warped_binary,
        rows=rows,
        cols=cols,
        cell_size=cell_size,
        cells=cells,
        score=score,
    )


def draw_grid_overlay(frame: np.ndarray, grid: Optional[GridDetectionResult]) -> None:
    """Draw detected grid quad, ordered corners, and cell centers on frame in-place."""
    if grid is None:
        cv2.putText(frame, "No grid detected", (10, frame.shape[0] - 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
        return

    pts = grid.corners.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 255), thickness=2)

    labels = ("1:TL", "2:TR", "3:BR", "4:BL")
    for (x, y), label in zip(grid.corners, labels):
        px, py = int(round(x)), int(round(y))
        cv2.circle(frame, (px, py), 6, (0, 0, 255), -1)
        cv2.putText(frame, label, (px + 8, py - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    for row in grid.cells:
        for cell in row:
            cx, cy = int(round(cell.image_center[0])), int(round(cell.image_center[1]))
            cv2.circle(frame, (cx, cy), 2, (255, 180, 0), -1)

    cv2.putText(frame, f"Grid: {grid.rows}x{grid.cols}  score={grid.score:.2f}",
                (10, frame.shape[0] - 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)


def draw_warped_grid(grid: GridDetectionResult) -> np.ndarray:
    """Return a copy of the warped grid with cell boundaries and centers drawn."""
    vis = grid.warped.copy()
    h, w = vis.shape[:2]
    cs = grid.cell_size
    for r in range(1, grid.rows):
        cv2.line(vis, (0, r * cs), (w, r * cs), (0, 200, 0), 1)
    for c in range(1, grid.cols):
        cv2.line(vis, (c * cs, 0), (c * cs, h), (0, 200, 0), 1)
    for row in grid.cells:
        for cell in row:
            cx, cy = int(round(cell.warped_center[0])), int(round(cell.warped_center[1]))
            cv2.circle(vis, (cx, cy), 2, (0, 0, 255), -1)
    return vis
