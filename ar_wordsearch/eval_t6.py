"""T6 evaluation suite: compares all 4 pure-NumPy from-scratch modules against OpenCV
and runs the classic straight-line (row, col, diagonal) puzzles in --tests-dir / --data.

Explicitly skips bent-word (Wasla-style) Gemini_Generated_Image_*.jpeg puzzles.
"""

import argparse
import csv
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .ar_overlay import AROverlayCache, draw_status_bar, project_ar_overlay
from .from_scratch import (
    apply_homography,
    closing,
    compute_homography_dlt,
    connected_components,
    connected_components_with_stats,
    dilate,
    erode,
    find_homography_ransac,
    make_structuring_element,
    match_template_ncc,
    match_template_ssd,
    opening,
    warp_perspective_bilinear,
)
from .grid import detect_grid
from .ocr import ALPHABET, TemplateBank, _compute_features, _normalize_mask, extract_letter_patch, read_grid
from .preprocess import preprocess
from .search import load_words, solve_grid_with_orientation
from .tracking import TrackerState, detect_grid_robust

AI_DS_PDF_NAME = "bb25abe36f68f73e8e64a78c9ebeec16.pdf"
AI_DS_RENDERED_NAME = "ai_datascience_15x15.png"
AI_DS_WORDS = [
    "MODEL",
    "VALIDATION",
    "FEATURE",
    "ACCURACY",
    "TRAINING",
    "CLUSTERING",
    "LABEL",
    "REGRESSION",
    "TESTING",
    "DATASET",
    "CLASSIFICATION",
    "PRECISION",
]


def _psnr_db(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    val = float(cv2.PSNR(a, b))
    return round(val, 2) if math.isfinite(val) else None


def _render_pdf_page1(pdf_path: Path, out_png: Path, dpi: int = 200) -> bool:
    """Render page 1 of a PDF to PNG using PyMuPDF (directly or via system python)."""
    if out_png.is_file():
        return True
    out_png.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fitz  # type: ignore

        doc = fitz.open(str(pdf_path))
        pix = doc[0].get_pixmap(dpi=dpi)
        pix.save(str(out_png))
        return out_png.is_file()
    except ImportError:
        pass

    cmd = [
        "python",
        "-c",
        (
            "import fitz; "
            f"doc = fitz.open(r'{pdf_path}'); "
            f"pix = doc[0].get_pixmap(dpi={dpi}); "
            f"pix.save(r'{out_png}')"
        ),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"Warning: could not render PDF {pdf_path.name}: {proc.stderr.strip()}")
        return False
    return out_png.is_file()


def _extract_letter_patch_t6(
    cell_bin: np.ndarray,
    patch_size: int = 32,
    crop_margin_ratio: float = 0.06,
) -> tuple[np.ndarray, object, bool]:
    """T3-equivalent cell segmentation using T6 connected_components_with_stats."""
    if cell_bin is None or cell_bin.size == 0:
        return np.zeros((patch_size, patch_size), dtype=np.uint8), None, False

    h, w = cell_bin.shape[:2]
    margin = int(round(crop_margin_ratio * min(h, w))) if crop_margin_ratio > 0 else 0
    if margin > 0 and h > 2 * margin + 6 and w > 2 * margin + 6:
        cropped = cell_bin[margin:h - margin, margin:w - margin]
    else:
        cropped = cell_bin

    ch, cw = cropped.shape[:2]
    binary = np.where(cropped > 0, np.uint8(255), np.uint8(0))
    num_labels, labels, stats, centroids = connected_components_with_stats(
        binary, connectivity=8
    )
    if num_labels <= 1:
        return np.zeros((patch_size, patch_size), dtype=np.uint8), None, False

    cell_area = float(ch * cw)
    min_area = max(6, int(0.010 * cell_area))
    cx_cell = 0.5 * cw
    cy_cell = 0.5 * ch

    valid = []
    for lbl in range(1, num_labels):
        x, y, bw, bh, area = [int(stats[lbl, k]) for k in range(5)]
        if area < min_area:
            continue
        touches_edge = (x == 0) or (y == 0) or (x + bw >= cw) or (y + bh >= ch)
        if touches_edge:
            if (bw >= 0.72 * cw and bh <= max(5, int(0.18 * ch))) or (
                bh >= 0.72 * ch and bw <= max(5, int(0.18 * cw))
            ):
                continue
        dist = float(np.hypot(float(centroids[lbl, 0]) - cx_cell, float(centroids[lbl, 1]) - cy_cell))
        if touches_edge and dist > 0.42 * min(ch, cw) and area < 0.08 * cell_area:
            continue
        score = float(area) / (1.0 + 0.06 * dist)
        valid.append((lbl, score, x, y, bw, bh, area))

    if not valid:
        return np.zeros((patch_size, patch_size), dtype=np.uint8), None, False

    valid.sort(key=lambda item: item[1], reverse=True)
    p_lbl, _, px, py, pbw, pbh, p_area = valid[0]
    kept = [p_lbl]
    x0, y0, x1, y1 = px, py, px + pbw, py + pbh
    pad = max(2, int(round(0.08 * min(ch, cw))))
    for lbl, _, x, y, bw, bh, area in valid[1:]:
        if area < 0.08 * p_area:
            continue
        if x <= x1 + pad and x + bw >= x0 - pad and y <= y1 + pad and y + bh >= y0 - pad:
            kept.append(lbl)
            x0 = min(x0, x)
            y0 = min(y0, y)
            x1 = max(x1, x + bw)
            y1 = max(y1, y + bh)

    full_mask = np.zeros_like(binary)
    for lbl in kept:
        full_mask[labels == lbl] = 255
    tight = full_mask[y0:y1, x0:x1]
    return _normalize_mask(tight, patch_size=patch_size), _compute_features(tight), True


def _compare_homography(grid, seed: int = 42) -> dict:
    """Compare DLT and RANSAC Homography against OpenCV on a detected puzzle grid."""
    src_corners = grid.corners.astype(np.float64)
    w_w = grid.cols * grid.cell_size
    w_h = grid.rows * grid.cell_size
    dst_corners = np.array([[0, 0], [w_w, 0], [w_w, w_h], [0, w_h]], dtype=np.float64)

    t0 = time.perf_counter()
    H_dlt = compute_homography_dlt(src_corners, dst_corners)
    t_dlt_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    H_cv = cv2.getPerspectiveTransform(
        src_corners.astype(np.float32), dst_corners.astype(np.float32)
    ).astype(np.float64)
    t_cv_ms = (time.perf_counter() - t0) * 1000.0

    proj_dlt = apply_homography(src_corners, H_dlt)
    proj_cv = apply_homography(src_corners, H_cv)
    dlt_reproj_diff = float(np.mean(np.linalg.norm(proj_dlt - proj_cv, axis=1)))
    dlt_entry_diff = float(np.max(np.abs(H_dlt - H_cv)))

    # RANSAC test with 60 correspondences (30% gross outliers) using ground-truth grid homography
    rng = np.random.default_rng(seed)
    n_total = 60
    n_outliers = 18  # 30%
    xs = rng.uniform(0.0, float(w_w), size=n_total)
    ys = rng.uniform(0.0, float(w_h), size=n_total)
    dst_pts = np.stack((xs, ys), axis=1)
    src_pts = apply_homography(dst_pts, grid.inverse_homography)
    # Add small realistic measurement noise to inliers
    src_pts += rng.normal(0.0, 0.4, size=src_pts.shape)

    true_inliers = np.ones(n_total, dtype=bool)
    out_idx = rng.choice(n_total, size=n_outliers, replace=False)
    true_inliers[out_idx] = False
    dst_pts[out_idx] += rng.uniform(45.0, 180.0, size=(n_outliers, 2)) * rng.choice(
        (-1.0, 1.0), size=(n_outliers, 2)
    )

    t0 = time.perf_counter()
    H_r_t6, mask_t6 = find_homography_ransac(
        src_pts, dst_pts, reproj_thresh=3.0, max_iters=1000, confidence=0.995, seed=seed
    )
    t_r_t6_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    H_r_cv, mask_cv_raw = cv2.findHomography(
        src_pts.astype(np.float32), dst_pts.astype(np.float32), cv2.RANSAC, 3.0
    )
    t_r_cv_ms = (time.perf_counter() - t0) * 1000.0
    mask_cv = mask_cv_raw.reshape(-1).astype(bool)

    inter = int(np.count_nonzero(mask_t6 & mask_cv))
    union = int(np.count_nonzero(mask_t6 | mask_cv))
    iou_vs_cv = inter / float(max(1, union))

    inter_gt = int(np.count_nonzero(mask_t6 & true_inliers))
    union_gt = int(np.count_nonzero(mask_t6 | true_inliers))
    iou_vs_gt = inter_gt / float(max(1, union_gt))

    gt_proj = apply_homography(src_corners, grid.homography)
    t6_corner_err = float(np.mean(np.linalg.norm(apply_homography(src_corners, H_r_t6) - gt_proj, axis=1)))
    cv_corner_err = float(np.mean(np.linalg.norm(apply_homography(src_corners, H_r_cv) - gt_proj, axis=1)))

    return {
        "dlt_max_matrix_diff": round(dlt_entry_diff, 8),
        "dlt_mean_corner_diff_px": round(dlt_reproj_diff, 6),
        "dlt_ms": round(t_dlt_ms, 3),
        "cv_dlt_ms": round(t_cv_ms, 3),
        "ransac_outliers_pct": 30.0,
        "ransac_inlier_iou_vs_cv": round(iou_vs_cv, 4),
        "ransac_inlier_iou_vs_gt": round(iou_vs_gt, 4),
        "ransac_t6_corner_err_px": round(t6_corner_err, 4),
        "ransac_cv_corner_err_px": round(cv_corner_err, 4),
        "ransac_t6_ms": round(t_r_t6_ms, 2),
        "ransac_cv_ms": round(t_r_cv_ms, 2),
    }


def _compare_warp(img: np.ndarray, grid, ov_bgr: np.ndarray) -> dict:
    """Compare pure-NumPy bilinear inverse warp against cv2.warpPerspective on T2 and T5 warps."""
    w_w = grid.cols * grid.cell_size
    w_h = grid.rows * grid.cell_size

    # T2 forward grid warp (image -> canonical warped grid)
    t0 = time.perf_counter()
    t6_t2 = warp_perspective_bilinear(img, grid.homography, (w_w, w_h))
    t_t2_t6_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    cv_t2 = cv2.warpPerspective(img, grid.homography, (w_w, w_h), flags=cv2.INTER_LINEAR)
    t_t2_cv_ms = (time.perf_counter() - t0) * 1000.0

    diff_t2 = np.abs(t6_t2.astype(np.float32) - cv_t2.astype(np.float32))

    # T5 inverse AR overlay projection onto ROI (canonical warped overlay -> image ROI)
    fh, fw = img.shape[:2]
    x0 = max(0, int(np.floor(grid.corners[:, 0].min())) - 4)
    y0 = max(0, int(np.floor(grid.corners[:, 1].min())) - 4)
    x1 = min(fw, int(np.ceil(grid.corners[:, 0].max())) + 4)
    y1 = min(fh, int(np.ceil(grid.corners[:, 1].max())) + 4)
    roi_w, roi_h = x1 - x0, y1 - y0
    T_roi = np.array([[1.0, 0.0, -float(x0)], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_roi = T_roi @ grid.inverse_homography

    t0 = time.perf_counter()
    t6_t5 = warp_perspective_bilinear(ov_bgr, H_roi, (roi_w, roi_h))
    t_t5_t6_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    cv_t5 = cv2.warpPerspective(ov_bgr, H_roi, (roi_w, roi_h), flags=cv2.INTER_LINEAR)
    t_t5_cv_ms = (time.perf_counter() - t0) * 1000.0

    diff_t5 = np.abs(t6_t5.astype(np.float32) - cv_t5.astype(np.float32))

    return {
        "t2_warp_mae": round(float(diff_t2.mean()), 4),
        "t2_warp_max_diff": int(diff_t2.max()),
        "t2_warp_psnr_db": _psnr_db(cv_t2, t6_t2),
        "t2_warp_t6_ms": round(t_t2_t6_ms, 2),
        "t2_warp_cv_ms": round(t_t2_cv_ms, 2),
        "t5_proj_mae": round(float(diff_t5.mean()), 4),
        "t5_proj_max_diff": int(diff_t5.max()),
        "t5_proj_psnr_db": _psnr_db(cv_t5, t6_t5),
        "t5_proj_t6_ms": round(t_t5_t6_ms, 2),
        "t5_proj_cv_ms": round(t_t5_cv_ms, 2),
    }


def _compare_template_matching(grid, bank: TemplateBank) -> dict:
    """Compare pure-NumPy NCC vs cv2.matchTemplate and benchmark NCC vs SSD illumination invariance."""
    cell_h = grid.warped_binary.shape[0] / float(grid.rows)
    cell_w = grid.warped_binary.shape[1] / float(grid.cols)
    sample_cells = [
        (0, 0),
        (grid.rows // 2, grid.cols // 2),
        (min(4, grid.rows - 1), min(4, grid.cols - 1)),
        (grid.rows - 1, grid.cols - 1),
    ]

    diffs = []
    t6_ms_list = []
    cv_ms_list = []
    for r, c in sample_cells:
        y0, y1 = int(round(r * cell_h)), int(round((r + 1) * cell_h))
        x0, x1 = int(round(c * cell_w)), int(round((c + 1) * cell_w))
        patch, _, ok = extract_letter_patch(grid.warped_binary[y0:y1, x0:x1], patch_size=bank.patch_size)
        if not ok:
            continue
        for ch in ALPHABET:
            tmpl = bank.templates[ch][0]
            t0 = time.perf_counter()
            s_t6 = float(match_template_ncc(patch, tmpl, mode="ccoeff_normed")[0, 0])
            t6_ms_list.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            s_cv = float(cv2.matchTemplate(patch, tmpl, cv2.TM_CCOEFF_NORMED)[0, 0])
            cv_ms_list.append((time.perf_counter() - t0) * 1000.0)
            diffs.append(abs(s_t6 - s_cv))

    # Sliding-window check on top-left 3x3 region using a real cell template
    sub_img = grid.warped_binary[:int(round(3 * cell_h)), :int(round(3 * cell_w))]
    mid_cell = grid.warped_binary[int(round(cell_h)):int(round(2 * cell_h)), int(round(cell_w)):int(round(2 * cell_w))]
    tmpl_sw, _, _ = extract_letter_patch(mid_cell, patch_size=bank.patch_size)
    sw_t6 = match_template_ncc(sub_img, tmpl_sw, mode="ccoeff_normed")
    sw_cv = cv2.matchTemplate(sub_img, tmpl_sw, cv2.TM_CCOEFF_NORMED)
    sw_max_diff = float(np.max(np.abs(sw_t6 - sw_cv)))

    # Illumination invariance ablation: NCC vs SSD on grayscale patch
    base_patch = cv2.cvtColor(grid.warped, cv2.COLOR_BGR2GRAY)[
        int(round(cell_h)):int(round(2 * cell_h)),
        int(round(cell_w)):int(round(2 * cell_w)),
    ]
    base_f = base_patch.astype(np.float32)
    bright_f = np.clip(base_f + 50.0, 0.0, 255.0)
    contrast_f = np.clip(base_f * 0.6 + 40.0, 0.0, 255.0)

    # Compare unclamped linear affine transform on float32 to verify exact mathematical invariance
    affine_f = base_f * 0.6 + 40.0
    ncc_self = float(match_template_ncc(base_f, base_f, mode="ccoeff_normed")[0, 0])
    ncc_bright = float(match_template_ncc(bright_f, base_f, mode="ccoeff_normed")[0, 0])
    ncc_contrast = float(match_template_ncc(contrast_f, base_f, mode="ccoeff_normed")[0, 0])
    ncc_affine = float(match_template_ncc(affine_f, base_f, mode="ccoeff_normed")[0, 0])

    ssd_self = float(match_template_ssd(base_f, base_f)[0, 0])
    ssd_bright = float(match_template_ssd(bright_f, base_f)[0, 0])
    ssd_contrast = float(match_template_ssd(contrast_f, base_f)[0, 0])
    ssd_affine = float(match_template_ssd(affine_f, base_f)[0, 0])

    return {
        "patch_ncc_max_diff": round(float(max(diffs)) if diffs else 0.0, 7),
        "patch_ncc_mae": round(float(np.mean(diffs)) if diffs else 0.0, 7),
        "sliding_window_ncc_max_diff": round(sw_max_diff, 7),
        "mean_patch_t6_ms": round(float(np.mean(t6_ms_list)) if t6_ms_list else 0.0, 4),
        "mean_patch_cv_ms": round(float(np.mean(cv_ms_list)) if cv_ms_list else 0.0, 4),
        "illumination_ablation": {
            "ncc_self": round(ncc_self, 6),
            "ncc_plus50_clipped": round(ncc_bright, 6),
            "ncc_06x_plus40_clipped": round(ncc_contrast, 6),
            "ncc_06x_plus40_unclipped": round(ncc_affine, 6),
            "ssd_self": round(ssd_self, 2),
            "ssd_plus50_clipped": round(ssd_bright, 2),
            "ssd_06x_plus40_clipped": round(ssd_contrast, 2),
            "ssd_06x_plus40_unclipped": round(ssd_affine, 2),
        },
    }


def _compare_morphology_and_ccl(grid) -> dict:
    """Compare pure-NumPy Morphology and Connected Components Labeling vs OpenCV."""
    wb = grid.warped_binary
    morph_results = {}
    for shape, cv_shape in (
        ("rect", cv2.MORPH_RECT),
        ("ellipse", cv2.MORPH_ELLIPSE),
        ("cross", cv2.MORPH_CROSS),
    ):
        k_t6 = make_structuring_element(shape, (3, 3))
        k_cv = cv2.getStructuringElement(cv_shape, (3, 3))
        se_diff = int(np.count_nonzero(k_t6 != k_cv))
        for op_name, fn_t6, fn_cv in (
            ("erode", erode, cv2.erode),
            ("dilate", dilate, cv2.dilate),
            ("opening", opening, lambda im, k: cv2.morphologyEx(im, cv2.MORPH_OPEN, k)),
            ("closing", closing, lambda im, k: cv2.morphologyEx(im, cv2.MORPH_CLOSE, k)),
        ):
            r_t6 = fn_t6(wb, k_t6)
            r_cv = fn_cv(wb, k_cv)
            morph_results[f"{shape}_{op_name}_diff_px"] = int(np.count_nonzero(r_t6 != r_cv))
        morph_results[f"{shape}_se_diff_px"] = se_diff

    # Connected Components Labeling (4- and 8-connectivity) on full warped binary grid
    def _ccl_bijection_metrics(n_t6, lbl_t6, n_cv, lbl_cv, st_t6=None, st_cv=None, cen_t6=None, cen_cv=None):
        raw_mismatch = int(np.count_nonzero(lbl_t6 != lbl_cv))
        pairs = np.unique(np.stack((lbl_t6.ravel(), lbl_cv.ravel()), axis=1), axis=0)
        is_bij = (
            n_t6 == n_cv
            and len(pairs) == n_t6
            and len(np.unique(pairs[:, 0])) == n_t6
            and len(np.unique(pairs[:, 1])) == n_cv
        )
        if not is_bij:
            return False, raw_mismatch, raw_mismatch, -1, -1.0
        mapping = np.zeros(n_t6, dtype=np.int32)
        mapping[pairs[:, 0]] = pairs[:, 1]
        if int(mapping[0]) != 0:
            return False, raw_mismatch, raw_mismatch, -1, -1.0
        canon_mismatch = int(np.count_nonzero(mapping[lbl_t6] != lbl_cv))
        stats_err = 0
        cen_diff = 0.0
        if st_t6 is not None and st_cv is not None and cen_t6 is not None and cen_cv is not None:
            inv_map = np.zeros(n_cv, dtype=np.int32)
            inv_map[pairs[:, 1]] = pairs[:, 0]
            stats_err = int(np.count_nonzero(st_t6[inv_map] != st_cv))
            cen_diff = float(np.max(np.abs(cen_t6[inv_map] - cen_cv)))
        return True, canon_mismatch, raw_mismatch, stats_err, cen_diff

    ccl_results = {}
    for conn in (4, 8):
        t0 = time.perf_counter()
        n_t6, lbl_t6, st_t6, cen_t6 = connected_components_with_stats(wb, connectivity=conn)
        t_t6_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        n_cv, lbl_cv, st_cv, cen_cv = cv2.connectedComponentsWithStats(wb, connectivity=conn)
        t_cv_ms = (time.perf_counter() - t0) * 1000.0

        is_bij, canon_mm, raw_mm, st_err, cen_diff = _ccl_bijection_metrics(
            n_t6, lbl_t6, n_cv, lbl_cv, st_t6, st_cv, cen_t6, cen_cv
        )
        ccl_results[f"conn{conn}"] = {
            "num_labels_t6": int(n_t6),
            "num_labels_cv": int(n_cv),
            "is_exact_bijection": is_bij,
            "label_mismatch_px": canon_mm,
            "raw_id_diff_px": raw_mm,
            "stats_mismatch_entries": st_err,
            "max_centroid_diff": round(cen_diff, 8),
            "t6_ms": round(t_t6_ms, 2),
            "cv_ms": round(t_cv_ms, 2),
        }

    # Verify plain connected_components API agrees too
    n8_plain, lbl8_plain = connected_components(wb, connectivity=8)
    n8_cv, lbl8_cv = cv2.connectedComponents(wb, connectivity=8)
    is_bij8, canon_mm8, raw_mm8, _, _ = _ccl_bijection_metrics(n8_plain, lbl8_plain, n8_cv, lbl8_cv)
    ccl_results["plain_conn8_exact_bijection"] = is_bij8
    ccl_results["plain_conn8_mismatch_px"] = canon_mm8
    ccl_results["plain_conn8_raw_id_diff_px"] = raw_mm8
    ccl_results["plain_conn8_num_labels"] = int(n8_plain)

    total_morph_diff = sum(morph_results.values())
    return {
        "total_morphology_diff_px": int(total_morph_diff),
        "morphology": morph_results,
        "connected_components": ccl_results,
    }


def _check_t6_ocr_agreement(grid, bank: TemplateBank) -> dict:
    """Compare T3 cell predictions using OpenCV vs T6 CCL + NCC (raw template scores)."""
    cv_read = read_grid(
        grid.warped_binary, grid.rows, grid.cols, bank, use_secondary_features=False
    )
    h, w = grid.warped_binary.shape[:2]
    cell_h = h / float(grid.rows)
    cell_w = w / float(grid.cols)
    agree = 0
    total = grid.rows * grid.cols
    max_score_diff = 0.0

    for r in range(grid.rows):
        y0, y1 = int(round(r * cell_h)), int(round((r + 1) * cell_h))
        for c in range(grid.cols):
            x0, x1 = int(round(c * cell_w)), int(round((c + 1) * cell_w))
            patch, _, ok = _extract_letter_patch_t6(
                grid.warped_binary[y0:y1, x0:x1], patch_size=bank.patch_size
            )
            cv_pred = cv_read.cells[r][c]
            if not ok:
                if cv_pred.letter == "?":
                    agree += 1
                continue
            best_ch = "?"
            best_sc = -2.0
            for ch in ALPHABET:
                ch_best = max(
                    float(match_template_ncc(patch, tmpl, mode="ccoeff_normed")[0, 0])
                    for tmpl in bank.templates[ch]
                )
                if ch_best > best_sc:
                    best_sc = ch_best
                    best_ch = ch
            if best_ch == cv_pred.letter:
                agree += 1
            max_score_diff = max(max_score_diff, abs(best_sc - cv_pred.confidence))

    return {
        "cells_total": total,
        "cells_agreed": agree,
        "agreement_pct": round(100.0 * agree / float(max(1, total)), 2),
        "max_top1_score_diff": round(max_score_diff, 6),
    }


def _collect_classic_puzzles(
    data_dir: Path,
    tests_dir: Optional[Path],
    output_dir: Path,
) -> tuple[list[tuple[str, Path, list[str], Optional[tuple[int, int]]]], list[str]]:
    """Collect classic straight-line (row, col, diagonal) puzzles; skip bent-word images."""
    puzzles: list[tuple[str, Path, list[str], Optional[tuple[int, int]]]] = []
    skipped: list[str] = []

    base_dir = tests_dir if (tests_dir is not None and tests_dir.is_dir()) else data_dir
    words_candidates = []
    if tests_dir is not None:
        words_candidates.append(tests_dir / "Solution" / "words.txt")
    words_candidates.append(data_dir / "words.txt")
    words_path = next((p for p in words_candidates if p.is_file()), None)
    if words_path is None:
        raise FileNotFoundError("Could not find words.txt for example_1/example_2")
    ex_words = load_words(words_path)

    for fname, dims in (("example_1.png", (10, 10)), ("example_2.jpg", (12, 12))):
        img_path = base_dir / fname
        if not img_path.is_file():
            img_path = data_dir / fname
        if img_path.is_file():
            puzzles.append((fname, img_path, ex_words, dims))

    if tests_dir is not None and tests_dir.is_dir():
        pdf_path = tests_dir / AI_DS_PDF_NAME
        if pdf_path.is_file():
            rendered_png = output_dir / AI_DS_RENDERED_NAME
            if _render_pdf_page1(pdf_path, rendered_png, dpi=200):
                puzzles.append((AI_DS_RENDERED_NAME, rendered_png, AI_DS_WORDS, (15, 15)))
            else:
                skipped.append(f"{AI_DS_PDF_NAME} (PDF render failed)")

        for p in sorted(tests_dir.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.name.startswith("Gemini_Generated_Image_"):
                skipped.append(f"{p.name} (skipped: bent/Wasla-style test)")

    return puzzles, skipped


def run_evaluation(
    data_dir: Path,
    tests_dir: Optional[Path],
    output_dir: Path,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    bank = TemplateBank()
    puzzles, skipped = _collect_classic_puzzles(data_dir, tests_dir, output_dir)
    if not puzzles:
        raise RuntimeError("No classic word-search puzzles found to evaluate.")

    per_puzzle: dict[str, dict] = {}
    cache = AROverlayCache()

    for name, img_path, words, expected_dims in puzzles:
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")

        _, binary, scale = preprocess(img)
        grid = detect_grid_robust(img, binary, scale, use_illumination_norm=True)
        if grid is None:
            per_puzzle[name] = {
                "detected": False,
                "expected_dims": list(expected_dims) if expected_dims else None,
            }
            continue

        sol = solve_grid_with_orientation(grid, words, bank, use_secondary_features=True)
        ov_bgr, ov_alpha, color_map = cache.get_overlay(
            grid.rows, grid.cols, grid.cell_size, words, sol.unrotated_outcomes
        )
        proj = project_ar_overlay(img, ov_bgr, ov_alpha, grid.inverse_homography, grid.corners)
        rendered = draw_status_bar(proj, words, sol.outcomes, color_map, TrackerState.TRACK, 60.0)
        out_img_path = output_dir / f"ar_{Path(name).stem}.png"
        cv2.imwrite(str(out_img_path), rendered)

        per_puzzle[name] = {
            "detected": True,
            "detected_dims": [grid.rows, grid.cols],
            "expected_dims": list(expected_dims) if expected_dims else None,
            "dims_match": (
                (grid.rows, grid.cols) == expected_dims if expected_dims else None
            ),
            "rotation_deg": sol.rotation_deg,
            "total_words": len(words),
            "exact_count": sol.exact_count,
            "found_count": sol.found_count,
            "statuses": {w: o.status for w, o in sol.outcomes.items()},
            "homography": _compare_homography(grid),
            "warp": _compare_warp(img, grid, ov_bgr),
            "template_matching": _compare_template_matching(grid, bank),
            "morphology_and_ccl": _compare_morphology_and_ccl(grid),
            "t6_ocr_agreement": _check_t6_ocr_agreement(grid, bank),
            "ar_output_image": str(out_img_path),
        }

    summary = {
        "skipped_files": skipped,
        "puzzles": per_puzzle,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    rows = []
    for name, info in per_puzzle.items():
        if not info.get("detected"):
            rows.append({"puzzle": name, "metric": "detected", "value": False})
            continue
        rows.extend([
            {"puzzle": name, "metric": "dims", "value": f"{info['detected_dims'][0]}x{info['detected_dims'][1]}"},
            {"puzzle": name, "metric": "words_found", "value": f"{info['found_count']}/{info['total_words']}"},
            {"puzzle": name, "metric": "dlt_mean_corner_diff_px", "value": info["homography"]["dlt_mean_corner_diff_px"]},
            {"puzzle": name, "metric": "ransac_inlier_iou_vs_cv", "value": info["homography"]["ransac_inlier_iou_vs_cv"]},
            {"puzzle": name, "metric": "ransac_t6_corner_err_px", "value": info["homography"]["ransac_t6_corner_err_px"]},
            {"puzzle": name, "metric": "t2_warp_mae", "value": info["warp"]["t2_warp_mae"]},
            {"puzzle": name, "metric": "t2_warp_psnr_db", "value": info["warp"]["t2_warp_psnr_db"]},
            {"puzzle": name, "metric": "t5_proj_mae", "value": info["warp"]["t5_proj_mae"]},
            {"puzzle": name, "metric": "t5_proj_psnr_db", "value": info["warp"]["t5_proj_psnr_db"]},
            {"puzzle": name, "metric": "patch_ncc_max_diff", "value": info["template_matching"]["patch_ncc_max_diff"]},
            {"puzzle": name, "metric": "sliding_window_ncc_max_diff", "value": info["template_matching"]["sliding_window_ncc_max_diff"]},
            {"puzzle": name, "metric": "total_morphology_diff_px", "value": info["morphology_and_ccl"]["total_morphology_diff_px"]},
            {"puzzle": name, "metric": "ccl_conn8_label_mismatch_px", "value": info["morphology_and_ccl"]["connected_components"]["conn8"]["label_mismatch_px"]},
            {"puzzle": name, "metric": "ccl_conn4_label_mismatch_px", "value": info["morphology_and_ccl"]["connected_components"]["conn4"]["label_mismatch_px"]},
            {"puzzle": name, "metric": "t6_ocr_agreement_pct", "value": info["t6_ocr_agreement"]["agreement_pct"]},
        ])

    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["puzzle", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(prog="ar_wordsearch.eval_t6")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--tests-dir", type=Path, default=None,
                        help="optional folder containing user classic tests (e.g. C:\\Users\\Pro\\Desktop\\Tests)")
    parser.add_argument("--output", type=Path, default=Path("results/t6"))
    args = parser.parse_args()

    summary = run_evaluation(args.data, args.tests_dir, args.output)
    if summary["skipped_files"]:
        print("Skipped:")
        for item in summary["skipped_files"]:
            print(f"  - {item}")

    for name, info in summary["puzzles"].items():
        if not info.get("detected"):
            print(f"\n[{name}] NOT DETECTED (expected {info.get('expected_dims')})")
            continue
        h = info["homography"]
        w = info["warp"]
        tm = info["template_matching"]
        mc = info["morphology_and_ccl"]
        ocr = info["t6_ocr_agreement"]
        missing = [k for k, v in info["statuses"].items() if v == "not_found"]
        print(
            f"\n[{name}] grid={info['detected_dims'][0]}x{info['detected_dims'][1]} "
            f"rot={info['rotation_deg']}deg  found={info['found_count']}/{info['total_words']} "
            f"(exact={info['exact_count']})  missing={missing}"
        )
        print(
            f"  Homography: DLT corner diff={h['dlt_mean_corner_diff_px']}px | "
            f"RANSAC IoU(cv)={h['ransac_inlier_iou_vs_cv']} IoU(gt)={h['ransac_inlier_iou_vs_gt']} "
            f"err={h['ransac_t6_corner_err_px']}px (cv={h['ransac_cv_corner_err_px']}px)"
        )
        print(
            f"  Warp:       T2 MAE={w['t2_warp_mae']} PSNR={w['t2_warp_psnr_db']}dB "
            f"({w['t2_warp_t6_ms']}ms vs {w['t2_warp_cv_ms']}ms) | "
            f"T5 MAE={w['t5_proj_mae']} PSNR={w['t5_proj_psnr_db']}dB"
        )
        print(
            f"  NCC:        patch max_diff={tm['patch_ncc_max_diff']} | "
            f"sliding max_diff={tm['sliding_window_ncc_max_diff']} | "
            f"illum={tm['illumination_ablation']}"
        )
        print(
            f"  Morph/CCL:  morph_diff_px={mc['total_morphology_diff_px']} | "
            f"CCL8 mismatch={mc['connected_components']['conn8']['label_mismatch_px']}px "
            f"stats_err={mc['connected_components']['conn8']['stats_mismatch_entries']} | "
            f"CCL4 mismatch={mc['connected_components']['conn4']['label_mismatch_px']}px | "
            f"T6-OCR agree={ocr['agreement_pct']}% ({ocr['cells_agreed']}/{ocr['cells_total']})"
        )

    print(f"\nSaved T6 evaluation outputs to {args.output}")


if __name__ == "__main__":
    main()
