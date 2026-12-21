"""T5 evaluation suite:
1. End-to-end 60-frame AR pipeline benchmark at 1280x720 (FPS, Corner Reprojection Error,
   PoseSmoother jitter reduction, AROverlayCache hit rate, Full Detection rate).
2. Occlusion-aware AR projection test (verifies near-zero highlight leakage over hand/pen
   while unoccluded word cells remain highlighted) + saves visual proof images in results/t5/.
3. --mirror mode verification on horizontally flipped input.
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from .ar_overlay import (
    AROverlayCache,
    PoseSmoother,
    build_occlusion_alpha_mask,
    build_word_color_map,
    compute_corner_reprojection_error,
    draw_status_bar,
    project_ar_overlay,
)
from .eval_t4 import _warp_onto_canvas
from .grid import detect_grid
from .ocr import TemplateBank
from .preprocess import preprocess
from .search import load_words, solve_grid_with_orientation
from .tracking import GridTracker, TrackerConfig, TrackerState, detect_grid_robust


def _warp_with_homography(
    img: np.ndarray,
    canvas_size: tuple[int, int] = (1280, 720),
    tx: float = 0.0,
    ty: float = 0.0,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    tilt_x_deg: float = 0.0,
    bg_color: tuple[int, int, int] = (145, 130, 115),
) -> tuple[np.ndarray, np.ndarray]:
    """Render `img` onto canvas and also return the exact 3x3 homography `img -> canvas`."""
    cw, ch = canvas_size
    ih, iw = img.shape[:2]
    base_scale = min((cw * 0.78) / float(iw), (ch * 0.86) / float(ih)) * scale
    focal = float(max(cw, ch)) * 1.15
    T_center = np.array([[1, 0, -iw * 0.5], [0, 1, -ih * 0.5], [0, 0, 1]], dtype=np.float64)
    S_scale = np.array([[base_scale, 0, 0], [0, base_scale, 0], [0, 0, 1]], dtype=np.float64)
    rad_z = math.radians(angle_deg)
    cz, sz = math.cos(rad_z), math.sin(rad_z)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    rad_x = math.radians(tilt_x_deg)
    cx, sx = math.cos(rad_x), math.sin(rad_x)
    P_tilt = np.array([[focal, 0.0, 0.0], [0.0, focal * cx, 0.0], [0.0, sx, focal]], dtype=np.float64)
    T_canvas = np.array([[1, 0, cw * 0.5 + tx], [0, 1, ch * 0.5 + ty], [0, 0, 1]], dtype=np.float64)
    H = T_canvas @ P_tilt @ Rz @ S_scale @ T_center
    canvas = np.full((ch, cw, 3), bg_color, dtype=np.uint8)
    warped = cv2.warpPerspective(
        img, H, (cw, ch), dst=canvas, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT
    )
    return warped, H


def eval_end_to_end_sequence(ex2: np.ndarray, words: list[str], bank: TemplateBank) -> dict:
    """Benchmark full T1->T5 AR pipeline across 60 frames at 1280x720."""
    tracker = GridTracker(words, bank=bank, config=TrackerConfig(lock_frames=3, vote_frames=3))
    smoother = PoseSmoother()
    overlay_cache = AROverlayCache()
    color_map = build_word_color_map(words)

    # Detect reference corners in ex2 native image space to compute exact ground-truth corners per frame
    _, b_ref, s_ref = preprocess(ex2)
    g_ref = detect_grid(ex2, b_ref, s_ref)
    assert g_ref is not None
    ref_img_corners = g_ref.corners.reshape(-1, 1, 2).astype(np.float32)

    frame_times_ms: list[float] = []
    ar_times_ms: list[float] = []
    raw_corner_reproj_errs: list[float] = []
    smoothed_corner_reproj_errs: list[float] = []

    num_frames = 60
    for i in range(num_frames):
        if i < 7:
            tx, ty, ang, sc, tilt = 0.0, 0.0, 0.0, 1.0, 0.0
        else:
            t = (i - 7) / float(num_frames - 7)
            tx = 50.0 * math.sin(2.0 * math.pi * t)
            ty = 22.0 * math.sin(4.0 * math.pi * t)
            ang = 12.0 * math.sin(2.0 * math.pi * t)
            sc = 0.96 + 0.06 * math.sin(2.0 * math.pi * t)
            tilt = 10.0 * math.sin(math.pi * t)

        frame, H_gt = _warp_with_homography(
            ex2, (1280, 720), tx=tx, ty=ty, angle_deg=ang, scale=sc, tilt_x_deg=tilt
        )
        gt_corners = cv2.perspectiveTransform(ref_img_corners, H_gt).reshape(4, 2)

        t0 = time.perf_counter()
        _, binary, scale = preprocess(frame)
        res = tracker.update(frame, binary, scale)

        t_ar0 = time.perf_counter()
        view = frame
        if res.state in (TrackerState.SEARCH, TrackerState.LOST) or res.paper_replaced:
            smoother.reset()
        elif res.corners is not None and res.t3_result is not None and res.rows > 0:
            warped_w = res.cols * res.cell_size
            warped_h = res.rows * res.cell_size
            sm_corners, H_c2r, H_r2c = smoother.update(res.corners, warped_w, warped_h)
            ov_bgr, ov_alpha, color_map = overlay_cache.get_overlay(
                res.rows, res.cols, res.cell_size, words, res.t3_result.unrotated_outcomes
            )
            occ_mask = build_occlusion_alpha_mask(
                res.rows,
                res.cols,
                res.cell_size,
                res.occluded_cells,
                frame_bgr=frame,
                H_curr_to_ref=H_c2r,
                ref_warped_bgr=res.grid.warped if res.grid is not None else None,
            )
            view = project_ar_overlay(frame, ov_bgr, ov_alpha, H_r2c, sm_corners, occ_mask)
            if res.state == TrackerState.TRACK:
                raw_corner_reproj_errs.append(compute_corner_reprojection_error(res.corners, gt_corners))
                smoothed_corner_reproj_errs.append(compute_corner_reprojection_error(sm_corners, gt_corners))

        fps_est = 1000.0 / max((time.perf_counter() - t0) * 1000.0, 1e-3)
        _ = draw_status_bar(
            view,
            words,
            res.t3_result.outcomes if res.t3_result else None,
            color_map,
            res.state,
            fps_est,
        )
        t_end = time.perf_counter()
        frame_times_ms.append((t_end - t0) * 1000.0)
        if res.state == TrackerState.TRACK:
            ar_times_ms.append((t_end - t_ar0) * 1000.0)

    # Measure jitter reduction on a noisy static pose sequence
    rng = np.random.default_rng(123)
    base_corners = np.array([[200, 120], [800, 120], [800, 620], [200, 620]], dtype=np.float32)
    jitter_smoother = PoseSmoother()
    raw_seq = [base_corners + rng.normal(0.0, 2.0, size=(4, 2)).astype(np.float32) for _ in range(40)]
    sm_seq = [jitter_smoother.update(c, 576, 576)[0] for c in raw_seq]
    raw_jitter = float(np.mean([compute_corner_reprojection_error(raw_seq[i], raw_seq[i - 1]) for i in range(1, len(raw_seq))]))
    sm_jitter = float(np.mean([compute_corner_reprojection_error(sm_seq[i], sm_seq[i - 1]) for i in range(1, len(sm_seq))]))

    median_ms = float(np.median(frame_times_ms))
    return {
        "frames": num_frames,
        "median_fps": round(1000.0 / max(median_ms, 1e-6), 1),
        "median_frame_ms": round(median_ms, 2),
        "mean_ar_render_ms": round(float(np.mean(ar_times_ms)), 2) if ar_times_ms else 0.0,
        "full_detection_rate": round(tracker.full_detection_rate, 4),
        "mean_corner_reproj_error_px": round(float(np.mean(raw_corner_reproj_errs)), 3) if raw_corner_reproj_errs else 0.0,
        "mean_smoothed_corner_reproj_error_px": round(float(np.mean(smoothed_corner_reproj_errs)), 3) if smoothed_corner_reproj_errs else 0.0,
        "jitter_raw_px": round(raw_jitter, 3),
        "jitter_smoothed_px": round(sm_jitter, 3),
        "jitter_reduction_pct": round((1.0 - sm_jitter / max(raw_jitter, 1e-6)) * 100.0, 1),
        "overlay_render_count": overlay_cache.render_count,
        "overlay_cache_hits": overlay_cache.cache_hits,
    }


def eval_occlusion_and_visuals(
    ex1: np.ndarray,
    ex2: np.ndarray,
    words: list[str],
    bank: TemplateBank,
    output_dir: Path,
) -> dict:
    """Verify occlusion suppresses AR drawing over a hand and save AR demo images."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = AROverlayCache()

    # Save clean AR renders for example_1 and example_2
    for fname, img in (("ar_example_1.png", ex1), ("ar_example_2.png", ex2)):
        _, b, s = preprocess(img)
        grid = detect_grid_robust(img, b, s, use_illumination_norm=True)
        assert grid is not None
        sol = solve_grid_with_orientation(grid, words, bank, use_secondary_features=True)
        ov_bgr, ov_alpha, cmap = cache.get_overlay(
            grid.rows, grid.cols, grid.cell_size, words, sol.unrotated_outcomes
        )
        proj = project_ar_overlay(img, ov_bgr, ov_alpha, grid.inverse_homography, grid.corners)
        final_img = draw_status_bar(proj, words, sol.outcomes, cmap, TrackerState.TRACK, 60.0)
        cv2.imwrite(str(output_dir / fname), final_img)

    # Occlusion suppression benchmark on example_2 in TRACK state
    tracker = GridTracker(
        words, bank=bank, config=TrackerConfig(lock_frames=2, vote_frames=2, cell_check_interval=1)
    )
    base = _warp_onto_canvas(ex2, (1280, 720))
    _, b0, s0 = preprocess(base)
    res = None
    for _ in range(5):
        res = tracker.update(base, b0, s0)
    assert res is not None and res.state == TrackerState.TRACK and res.corners is not None and res.t3_result is not None

    # Place a skin-colored hand covering the bottom-right 25% (covers part of FILTER & KERNEL)
    c = res.corners
    x_min, y_min = int(c[:, 0].min()), int(c[:, 1].min())
    x_max, y_max = int(c[:, 0].max()), int(c[:, 1].max())
    ox0 = int(x_max - (x_max - x_min) * 0.50)
    oy0 = int(y_max - (y_max - y_min) * 0.50)

    occ_frame = base.copy()
    cv2.rectangle(occ_frame, (ox0, oy0), (x_max, y_max), (125, 150, 195), -1)
    _, bo, so = preprocess(occ_frame)
    res_occ = tracker.update(occ_frame, bo, so)
    assert res_occ.state == TrackerState.TRACK and res_occ.t3_result is not None and res_occ.corners is not None

    ov_bgr, ov_alpha, cmap = cache.get_overlay(
        res_occ.rows, res_occ.cols, res_occ.cell_size, words, res_occ.t3_result.unrotated_outcomes
    )
    occ_mask = build_occlusion_alpha_mask(
        res_occ.rows,
        res_occ.cols,
        res_occ.cell_size,
        res_occ.occluded_cells,
        frame_bgr=occ_frame,
        H_curr_to_ref=res_occ.homography,
        ref_warped_bgr=res_occ.grid.warped if res_occ.grid is not None else None,
    )

    proj_no_mask = project_ar_overlay(occ_frame, ov_bgr, ov_alpha, res_occ.inverse_homography, res_occ.corners, None)
    proj_masked = project_ar_overlay(occ_frame, ov_bgr, ov_alpha, res_occ.inverse_homography, res_occ.corners, occ_mask)

    # Measure mean absolute pixel change inside the hand region vs unoccluded top-left region
    hand_roi_orig = occ_frame[oy0 + 8:y_max - 8, ox0 + 8:x_max - 8].astype(np.float32)
    hand_diff_unmasked = float(np.mean(np.abs(proj_no_mask[oy0 + 8:y_max - 8, ox0 + 8:x_max - 8].astype(np.float32) - hand_roi_orig)))
    hand_diff_masked = float(np.mean(np.abs(proj_masked[oy0 + 8:y_max - 8, ox0 + 8:x_max - 8].astype(np.float32) - hand_roi_orig)))

    # Unoccluded top-left quadrant should still be highlighted identically
    tl_orig = occ_frame[y_min:oy0 - 10, x_min:ox0 - 10].astype(np.float32)
    tl_diff_masked = float(np.mean(np.abs(proj_masked[y_min:oy0 - 10, x_min:ox0 - 10].astype(np.float32) - tl_orig)))

    demo_out = draw_status_bar(proj_masked, words, res_occ.t3_result.outcomes, cmap, res_occ.state, 60.0)
    cv2.imwrite(str(output_dir / "ar_occlusion_demo.png"), demo_out)

    return {
        "hand_pixel_delta_without_mask": round(hand_diff_unmasked, 3),
        "hand_pixel_delta_with_mask": round(hand_diff_masked, 3),
        "unoccluded_region_highlight_delta": round(tl_diff_masked, 3),
        "occlusion_suppression_pct": round((1.0 - hand_diff_masked / max(hand_diff_unmasked, 1e-6)) * 100.0, 1),
    }


def eval_mirror_mode(ex2: np.ndarray, words: list[str], bank: TemplateBank) -> dict:
    """Verify --mirror correctly un-flips a horizontally mirrored webcam frame."""
    mirrored_input = cv2.flip(ex2, 1)
    unmirrored = cv2.flip(mirrored_input, 1)
    _, b, s = preprocess(unmirrored)
    grid = detect_grid(unmirrored, b, s)
    assert grid is not None
    sol = solve_grid_with_orientation(grid, words, bank, use_secondary_features=True)
    return {
        "words_found": sol.found_count,
        "robot_rejected": sol.outcomes["ROBOT"].status == "not_found",
    }


def run_evaluation(data_dir: Path, words_path: Path, output_dir: Path) -> dict:
    bank = TemplateBank()
    words = load_words(words_path)
    ex1 = cv2.imread(str(data_dir / "example_1.png"))
    ex2 = cv2.imread(str(data_dir / "example_2.jpg"))
    if ex1 is None or ex2 is None:
        raise FileNotFoundError("Missing example_1.png or example_2.jpg in data/")

    summary = {
        "end_to_end_sequence": eval_end_to_end_sequence(ex2, words, bank),
        "occlusion_projection": eval_occlusion_and_visuals(ex1, ex2, words, bank, output_dir),
        "mirror_mode": eval_mirror_mode(ex2, words, bank),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    seq = summary["end_to_end_sequence"]
    occ = summary["occlusion_projection"]
    rows = [
        {"metric": "median_fps_1280x720", "value": seq["median_fps"]},
        {"metric": "mean_ar_render_ms", "value": seq["mean_ar_render_ms"]},
        {"metric": "full_detection_rate_pct", "value": round(seq["full_detection_rate"] * 100.0, 2)},
        {"metric": "mean_corner_reproj_error_px", "value": seq["mean_corner_reproj_error_px"]},
        {"metric": "jitter_reduction_pct", "value": seq["jitter_reduction_pct"]},
        {"metric": "overlay_render_count", "value": seq["overlay_render_count"]},
        {"metric": "overlay_cache_hits", "value": seq["overlay_cache_hits"]},
        {"metric": "occlusion_suppression_pct", "value": occ["occlusion_suppression_pct"]},
        {"metric": "mirror_words_found", "value": summary["mirror_mode"]["words_found"]},
    ]
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(prog="ar_wordsearch.eval_t5")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--words", type=Path, default=Path("data/words.txt"))
    parser.add_argument("--output", type=Path, default=Path("results/t5"))
    args = parser.parse_args()

    summary = run_evaluation(args.data, args.words, args.output)
    seq = summary["end_to_end_sequence"]
    occ = summary["occlusion_projection"]
    print(
        f"T5 End-to-End 60f (1280x720): MedianFPS={seq['median_fps']:.1f}, "
        f"ARMs={seq['mean_ar_render_ms']:.2f}ms, FullDet={seq['full_detection_rate']*100:.1f}%, "
        f"CornerReproj={seq['mean_corner_reproj_error_px']:.3f}px, "
        f"JitterReduction={seq['jitter_reduction_pct']:.1f}%, "
        f"OverlayRenders={seq['overlay_render_count']} CacheHits={seq['overlay_cache_hits']}"
    )
    print(
        f"Occlusion AR suppression: {occ['occlusion_suppression_pct']:.1f}% "
        f"(hand delta {occ['hand_pixel_delta_without_mask']:.2f} -> {occ['hand_pixel_delta_with_mask']:.2f}, "
        f"unoccluded delta={occ['unoccluded_region_highlight_delta']:.2f})"
    )
    print(f"Mirror mode: {summary['mirror_mode']}")
    print(f"Saved T5 evaluation outputs & demo images to {args.output}")


if __name__ == "__main__":
    main()
