"""Pure-NumPy Homography estimation: Hartley Coordinate Normalization, DLT, and RANSAC.

No OpenCV or ML/scientific-vision libraries are imported in this module.
"""

import math
from typing import Optional

import numpy as np


def normalize_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply Hartley isotropic normalization to 2D points.

    Shifts points to zero centroid and scales isotropically so that the average
    Euclidean distance from the origin is sqrt(2).

    Returns (normalized_pts, T) where T is the (3, 3) float64 similarity matrix
    satisfying [x_norm, y_norm, 1]^T = T @ [x, y, 1]^T.
    """
    p = np.asarray(pts, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) == 0:
        raise ValueError(f"Expected non-empty (N, 2) array, got shape {p.shape}")

    centroid = p.mean(axis=0)
    shifted = p - centroid
    dists = np.linalg.norm(shifted, axis=1)
    mean_dist = float(dists.mean())
    if mean_dist < 1e-12:
        scale = 1.0
    else:
        scale = math.sqrt(2.0) / mean_dist

    T = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts_norm = shifted * scale
    return pts_norm, T


def apply_homography(pts: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Vectorized projective transformation of (N, 2) points via (3, 3) matrix H.

    Points whose homogeneous scale |w| < 1e-12 return (nan, nan).
    """
    p = np.asarray(pts, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) array, got shape {p.shape}")
    H64 = np.asarray(H, dtype=np.float64)
    if H64.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) homography matrix, got shape {H64.shape}")

    n = p.shape[0]
    if n == 0:
        return np.empty((0, 2), dtype=np.float64)

    hom = np.concatenate((p, np.ones((n, 1), dtype=np.float64)), axis=1)
    proj = hom @ H64.T
    w = proj[:, 2]
    out = np.full((n, 2), np.nan, dtype=np.float64)
    valid = np.abs(w) >= 1e-12
    out[valid] = proj[valid, :2] / w[valid, None]
    return out


def reprojection_errors(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    H: np.ndarray,
) -> np.ndarray:
    """Compute per-correspondence Euclidean reprojection error ||H(src) - dst||_2."""
    dst = np.asarray(dst_pts, dtype=np.float64)
    proj = apply_homography(src_pts, H)
    diff = proj - dst
    errs = np.linalg.norm(diff, axis=1)
    return np.where(np.isfinite(errs), errs, np.inf)


def compute_homography_dlt(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Compute the 3x3 homography H (src -> dst) using Normalized DLT.

    Uses Hartley coordinate normalization on both point sets, assembles the
    2N x 9 system vectorized, solves via SVD, and denormalizes H.
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ValueError(
            f"src_pts and dst_pts must have matching (N, 2) shape, got {src.shape} and {dst.shape}"
        )
    n = src.shape[0]
    if n < 4:
        raise ValueError(f"At least 4 point correspondences are required, got {n}")

    src_n, T_src = normalize_points(src)
    dst_n, T_dst = normalize_points(dst)

    x = src_n[:, 0]
    y = src_n[:, 1]
    xp = dst_n[:, 0]
    yp = dst_n[:, 1]

    A = np.zeros((2 * n, 9), dtype=np.float64)
    A[0::2, 0] = -x
    A[0::2, 1] = -y
    A[0::2, 2] = -1.0
    A[0::2, 6] = xp * x
    A[0::2, 7] = xp * y
    A[0::2, 8] = xp

    A[1::2, 3] = -x
    A[1::2, 4] = -y
    A[1::2, 5] = -1.0
    A[1::2, 6] = yp * x
    A[1::2, 7] = yp * y
    A[1::2, 8] = yp

    _, _, vt = np.linalg.svd(A, full_matrices=True)
    H_norm = vt[-1].reshape(3, 3)

    H = np.linalg.inv(T_dst) @ H_norm @ T_src
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def _has_collinear_triple(pts4: np.ndarray, area_tol: float = 1e-3) -> bool:
    """Return True if any 3 of the 4 points are nearly collinear."""
    p0, p1, p2, p3 = pts4
    triples = (
        (p0, p1, p2),
        (p0, p1, p3),
        (p0, p2, p3),
        (p1, p2, p3),
    )
    for a, b, c in triples:
        v1 = b - a
        v2 = c - a
        cross = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
        scale = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if scale < 1e-12 or cross <= area_tol * scale:
            return True
    return False


def find_homography_ransac(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    reproj_thresh: float = 3.0,
    max_iters: int = 2000,
    confidence: float = 0.995,
    seed: int = 42,
) -> tuple[Optional[np.ndarray], np.ndarray]:
    """Estimate a robust 3x3 homography H (src -> dst) using RANSAC + Normalized DLT.

    Returns (H, inlier_mask) where inlier_mask is a boolean array of shape (N,).
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ValueError(
            f"src_pts and dst_pts must have matching (N, 2) shape, got {src.shape} and {dst.shape}"
        )
    n = src.shape[0]
    if n < 4:
        return None, np.zeros(n, dtype=bool)
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if reproj_thresh <= 0.0:
        raise ValueError(f"reproj_thresh must be positive, got {reproj_thresh}")

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(n, dtype=bool)
    best_count = 0
    best_msac_score = float("inf")
    best_H: Optional[np.ndarray] = None

    num_iters = int(max_iters)
    log_one_minus_p = math.log(1.0 - confidence)
    it = 0

    while it < num_iters:
        it += 1
        idx = rng.choice(n, size=4, replace=False)
        s4 = src[idx]
        d4 = dst[idx]
        if _has_collinear_triple(s4) or _has_collinear_triple(d4):
            continue

        try:
            H_cand = compute_homography_dlt(s4, d4)
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(H_cand)) or abs(np.linalg.det(H_cand)) < 1e-12:
            continue

        errs = reprojection_errors(src, dst, H_cand)
        inliers = errs <= reproj_thresh
        count = int(np.count_nonzero(inliers))
        if count < 4:
            continue

        msac_score = float(np.minimum(errs, reproj_thresh).sum())
        if count > best_count or (count == best_count and msac_score < best_msac_score):
            best_count = count
            best_msac_score = msac_score
            best_inliers = inliers
            best_H = H_cand

            w = count / float(n)
            w4 = w ** 4
            if w4 >= 1.0 - 1e-12:
                break
            if w4 > 1e-12:
                est_iters = int(math.ceil(log_one_minus_p / math.log(1.0 - w4)))
                num_iters = min(num_iters, max(it, est_iters))

    if best_H is None or best_count < 4:
        return None, np.zeros(n, dtype=bool)

    # Refit DLT on all consensus inliers and polish once
    try:
        H_refit = compute_homography_dlt(src[best_inliers], dst[best_inliers])
        if np.all(np.isfinite(H_refit)) and abs(np.linalg.det(H_refit)) >= 1e-12:
            errs = reprojection_errors(src, dst, H_refit)
            refined_inliers = errs <= reproj_thresh
            if int(np.count_nonzero(refined_inliers)) >= best_count:
                best_inliers = refined_inliers
                best_H = compute_homography_dlt(src[best_inliers], dst[best_inliers])
    except np.linalg.LinAlgError:
        pass

    return best_H, best_inliers
