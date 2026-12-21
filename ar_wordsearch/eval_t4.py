"""T4 evaluation suite:
1. 60-frame moving/rotating/tilting sequence -> Full Detection rate (<=20%) & FPS (>=15).
2. Minimum readable cell size in pixels sweep.
3. Maximum supported 3D tilt angle sweep.
4. Partial occlusion robustness (0%..30% of grid cells).
5. Uneven lighting / shadow ablation (before vs after Background Normalization + CLAHE).
6. Paper replacement detection (example_1 10x10 -> example_2 12x12).
"""

import argparse
import csv
import json
import math
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .eval_t3 import GROUND_TRUTH
from .grid import detect_grid
from .ocr import TemplateBank, read_grid
from .preprocess import preprocess
from .search import load_words, solve_grid_with_orientation
from .tracking import (
    GridTracker,
    TrackerConfig,
    TrackerState,
    detect_grid_robust,
)


def _warp_onto_canvas(
    img: np.ndarray,
    canvas_size: tuple[int, int] = (1280, 720),
    tx: float = 0.0,
    ty: float = 0.0,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    tilt_x_deg: float = 0.0,
    bg_color: tuple[int, int, int] = (145, 130, 115),
) -> np.ndarray:
    """Render `img` onto a 1280x720 canvas with 3D perspective tilt, rotation, scale, and shift."""
    cw, ch = canvas_size
    ih, iw = img.shape[:2]

    # Fit image nicely inside canvas first
    base_scale = min((cw * 0.78) / float(iw), (ch * 0.86) / float(ih)) * scale
    focal = float(max(cw, ch)) * 1.15

    # Center image at origin
    T_center = np.array(
        [[1, 0, -iw * 0.5], [0, 1, -ih * 0.5], [0, 0, 1]], dtype=np.float64
    )
    S_scale = np.array(
        [[base_scale, 0, 0], [0, base_scale, 0], [0, 0, 1]], dtype=np.float64
    )

    # In-plane rotation (Z)
    rad_z = math.radians(angle_deg)
    cz, sz = math.cos(rad_z), math.sin(rad_z)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)

    # Out-of-plane 3D pitch tilt around X-axis
    rad_x = math.radians(tilt_x_deg)
    cx, sx = math.cos(rad_x), math.sin(rad_x)
    # 3D projection of z=0 plane points: [x', y', z'] = Rx @ [x, y, 0]^T + [0, 0, focal]^T
    # Homography column 0 = [1, 0, 0], column 1 = [0, cx, sx], column 2 = [0, 0, focal]
    P_tilt = np.array(
        [
            [focal, 0.0, 0.0],
            [0.0, focal * cx, 0.0],
            [0.0, sx, focal],
        ],
        dtype=np.float64,
    )

    T_canvas = np.array(
        [[1, 0, cw * 0.5 + tx], [0, 1, ch * 0.5 + ty], [0, 0, 1]], dtype=np.float64
    )

    H = T_canvas @ P_tilt @ Rz @ S_scale @ T_center
    canvas = np.full((ch, cw, 3), bg_color, dtype=np.uint8)
    warped = cv2.warpPerspective(
        img,
        H,
        (cw, ch),
        dst=canvas,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_TRANSPARENT,
    )
    return warped


def _grid_accuracy(gt_rows: list[str], pred_letters: list[str]) -> float:
    total = len(gt_rows) * len(gt_rows[0])
    correct = sum(
        1
        for r in range(len(gt_rows))
        for c in range(len(gt_rows[0]))
        if pred_letters[r][c] == gt_rows[r][c]
    )
    return correct / float(max(1, total))


def eval_tracking_sequence(ex2: np.ndarray, words: list[str], bank: TemplateBank) -> dict:
    """Benchmark 60-frame moving/rotating/tilting sequence at 1280x720."""
    tracker = GridTracker(words, bank=bank, config=TrackerConfig(lock_frames=3, vote_frames=3))
    frame_times_ms: list[float] = []
    track_times_ms: list[float] = []
    reproj_errors: list[float] = []
    state_counts: Counter[str] = Counter()

    num_frames = 60
    for i in range(num_frames):
        # Hold steady for first 7 frames (SEARCH -> LOCK -> READ), then smoothly move/rotate/tilt
        if i < 7:
            tx, ty, ang, sc, tilt = 0.0, 0.0, 0.0, 1.0, 0.0
        else:
            t = (i - 7) / float(num_frames - 7)
            tx = 55.0 * math.sin(2.0 * math.pi * t)
            ty = 25.0 * math.sin(4.0 * math.pi * t)
            ang = 14.0 * math.sin(2.0 * math.pi * t)
            sc = 0.96 + 0.07 * math.sin(2.0 * math.pi * t)
            tilt = 12.0 * math.sin(math.pi * t)

        frame = _warp_onto_canvas(ex2, (1280, 720), tx=tx, ty=ty, angle_deg=ang, scale=sc, tilt_x_deg=tilt)
        t0 = time.perf_counter()
        _, binary, scale = preprocess(frame)
        res = tracker.update(frame, binary, scale)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        frame_times_ms.append(dt_ms)
        state_counts[res.state.value] += 1
        if res.state == TrackerState.TRACK:
            track_times_ms.append(dt_ms)
            reproj_errors.append(res.reprojection_error)

    median_ms = float(np.median(frame_times_ms))
    median_fps = 1000.0 / max(median_ms, 1e-6)
    return {
        "frames": num_frames,
        "full_detect_frames": tracker.full_detect_frames,
        "full_detection_rate": round(tracker.full_detection_rate, 4),
        "search_runs": tracker.search_runs,
        "median_frame_ms": round(median_ms, 2),
        "median_fps": round(median_fps, 1),
        "mean_track_ms": round(float(np.mean(track_times_ms)), 2) if track_times_ms else 0.0,
        "mean_reprojection_error_px": round(float(np.mean(reproj_errors)), 3) if reproj_errors else 0.0,
        "state_counts": dict(state_counts),
        "final_words_found": res.t3_result.found_count if res.t3_result else 0,
    }


def eval_min_cell_size(ex1: np.ndarray, words: list[str], bank: TemplateBank) -> dict:
    """Measure OCR accuracy and word search as cell pixel size shrinks."""
    gt = GROUND_TRUTH["example_1.png"]
    _, b0, s0 = preprocess(ex1)
    g0 = detect_grid(ex1, b0, s0)
    assert g0 is not None
    base_grid_w = float(np.linalg.norm(g0.corners[1] - g0.corners[0]))
    base_cell_px = base_grid_w / float(g0.cols)

    rows_out = []
    min_readable = None
    for target_px in (48, 36, 28, 22, 18, 15, 12, 10):
        factor = target_px / base_cell_px
        scaled = cv2.resize(
            ex1,
            (max(80, int(round(ex1.shape[1] * factor))), max(80, int(round(ex1.shape[0] * factor)))),
            interpolation=cv2.INTER_AREA if factor < 1.0 else cv2.INTER_LINEAR,
        )
        _, binary, scale = preprocess(scaled)
        grid = detect_grid_robust(scaled, binary, scale, use_illumination_norm=True)
        if grid is None or (grid.rows, grid.cols) != (10, 10):
            rows_out.append({
                "target_cell_px": target_px,
                "detected": False,
                "ocr_accuracy": 0.0,
                "words_found": 0,
            })
            continue
        sol = solve_grid_with_orientation(grid, words, bank, use_secondary_features=True)
        acc = _grid_accuracy(gt, sol.grid_read.letters) if sol.rotation_deg == 0 else 0.0
        rows_out.append({
            "target_cell_px": target_px,
            "detected": True,
            "ocr_accuracy": round(acc, 4),
            "words_found": sol.found_count,
            "robot_rejected": sol.outcomes["ROBOT"].status == "not_found",
        })
        if acc >= 0.90 and sol.found_count == 8:
            min_readable = target_px

    return {"min_readable_cell_px": min_readable, "sweep": rows_out}


def eval_max_tilt_angle(ex1: np.ndarray, words: list[str], bank: TemplateBank) -> dict:
    """Measure detection, OCR accuracy, and word search across 3D tilt angles."""
    gt = GROUND_TRUTH["example_1.png"]
    rows_out = []
    max_tilt = 0
    for tilt_deg in (0, 15, 25, 35, 45, 55, 60):
        frame = _warp_onto_canvas(ex1, (1280, 720), tilt_x_deg=float(tilt_deg), scale=0.95)
        _, binary, scale = preprocess(frame)
        grid = detect_grid_robust(frame, binary, scale, use_illumination_norm=True)
        if grid is None or (grid.rows, grid.cols) != (10, 10):
            rows_out.append({
                "tilt_deg": tilt_deg,
                "detected": False,
                "ocr_accuracy": 0.0,
                "words_found": 0,
            })
            continue
        sol = solve_grid_with_orientation(grid, words, bank, use_secondary_features=True)
        acc = _grid_accuracy(gt, sol.grid_read.letters) if sol.rotation_deg == 0 else 0.0
        rows_out.append({
            "tilt_deg": tilt_deg,
            "detected": True,
            "ocr_accuracy": round(acc, 4),
            "words_found": sol.found_count,
            "robot_rejected": sol.outcomes["ROBOT"].status == "not_found",
        })
        if sol.found_count == 8 and sol.outcomes["ROBOT"].status == "not_found":
            max_tilt = tilt_deg

    return {"max_supported_tilt_deg": max_tilt, "sweep": rows_out}


def eval_partial_occlusion(ex2: np.ndarray, words: list[str], bank: TemplateBank) -> dict:
    """Verify tracker stays in TRACK when 0%..30% of grid cells are occluded."""
    rows_out = []
    for occ_pct in (0, 10, 20, 25, 30):
        tracker = GridTracker(words, bank=bank, config=TrackerConfig(lock_frames=2, vote_frames=2))
        # Warmup to TRACK on clean frames
        base_frame = _warp_onto_canvas(ex2, (1280, 720))
        _, b0, s0 = preprocess(base_frame)
        res = None
        for _ in range(5):
            res = tracker.update(base_frame, b0, s0)
        assert res is not None and res.state == TrackerState.TRACK and res.corners is not None

        # Overlay a hand-like occluder covering target percentage of grid area over 12 moving frames
        stayed_track = True
        reproj_list = []
        occ_ratios = []
        for step in range(12):
            tx = 18.0 * math.sin(2.0 * math.pi * step / 12.0)
            ty = 8.0 * math.cos(2.0 * math.pi * step / 12.0)
            frame = _warp_onto_canvas(ex2, (1280, 720), tx=tx, ty=ty)
            if occ_pct > 0 and res.corners is not None:
                c = res.corners
                x_min, y_min = int(c[:, 0].min()), int(c[:, 1].min())
                x_max, y_max = int(c[:, 0].max()), int(c[:, 1].max())
                gw = x_max - x_min
                gh = y_max - y_min
                # Cover bottom-right fraction of grid proportional to occ_pct
                side_frac = math.sqrt(occ_pct / 100.0)
                ox0 = int(x_max - gw * side_frac)
                oy0 = int(y_max - gh * side_frac)
                cv2.rectangle(frame, (ox0, oy0), (x_max, y_max), (125, 145, 190), -1)

            _, b, s = preprocess(frame)
            res = tracker.update(frame, b, s)
            if res.state != TrackerState.TRACK:
                stayed_track = False
            else:
                reproj_list.append(res.reprojection_error)
                occ_ratios.append(res.occlusion_ratio)

        rows_out.append({
            "target_occlusion_pct": occ_pct,
            "stayed_in_track": stayed_track,
            "mean_reproj_err_px": round(float(np.mean(reproj_list)), 3) if reproj_list else None,
            "detected_occlusion_pct": round(float(np.mean(occ_ratios)) * 100.0, 1) if occ_ratios else 0.0,
        })
    return {"occlusion_sweep": rows_out}


def eval_uneven_lighting(ex2: np.ndarray, words: list[str], bank: TemplateBank) -> dict:
    """Compare T2+T3 under a sharp cast shadow without vs with morphological illumination norm."""
    gt = GROUND_TRUTH["example_2.jpg"]
    h, w = ex2.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shadow_mask = np.ones((h, w), dtype=np.float32)
    shadow_mask[xx + 0.5 * yy < 0.72 * w] = 0.22
    shadow_mask = cv2.GaussianBlur(shadow_mask, (15, 15), 4.0)
    shadowed = np.clip(ex2.astype(np.float32) * shadow_mask[:, :, None], 0, 255).astype(np.uint8)

    results = {}
    for label, use_norm in (("without_norm", False), ("with_norm", True)):
        _, binary, scale = preprocess(shadowed)
        grid = detect_grid_robust(shadowed, binary, scale, use_illumination_norm=use_norm)
        if grid is None or (grid.rows, grid.cols) != (12, 12):
            results[label] = {"detected": False, "ocr_accuracy": 0.0, "words_found": 0}
            continue
        sol = solve_grid_with_orientation(grid, words, bank, use_secondary_features=True)
        acc = _grid_accuracy(gt, sol.grid_read.letters) if sol.rotation_deg == 0 else 0.0
        results[label] = {
            "detected": True,
            "ocr_accuracy": round(acc, 4),
            "words_found": sol.found_count,
        }
    return results


def eval_360_rotation(ex2: np.ndarray, words: list[str], bank: TemplateBank) -> dict:
    """Verify continuous 360-degree rotation (72 frames, 5 deg/frame) stays in TRACK."""
    tracker = GridTracker(words, bank=bank, config=TrackerConfig(lock_frames=2, vote_frames=2))
    f0 = _warp_onto_canvas(ex2, (1280, 720), angle_deg=0.0, scale=0.92)
    _, b0, s0 = preprocess(f0)
    for _ in range(5):
        res = tracker.update(f0, b0, s0)

    stayed_all = res.state == TrackerState.TRACK
    max_reproj = 0.0
    for step in range(1, 73):
        f = _warp_onto_canvas(ex2, (1280, 720), angle_deg=step * 5.0, scale=0.92)
        _, b, s = preprocess(f)
        res = tracker.update(f, b, s)
        if res.state != TrackerState.TRACK:
            stayed_all = False
        else:
            max_reproj = max(max_reproj, res.reprojection_error)

    return {
        "frames": 72,
        "stayed_in_track_all_360": stayed_all,
        "full_detection_rate": round(tracker.full_detection_rate, 4),
        "max_reproj_err_px": round(max_reproj, 3),
    }


def eval_paper_replacement(
    ex1: np.ndarray, ex2: np.ndarray, words: list[str], bank: TemplateBank
) -> dict:
    """Verify tracker detects swapping example_1 (10x10) for example_2 (12x12) on the same desk."""
    tracker = GridTracker(words, bank=bank, config=TrackerConfig(lock_frames=2, vote_frames=2))
    frame1 = _warp_onto_canvas(ex1, (1280, 720))
    frame2 = _warp_onto_canvas(ex2, (1280, 720))

    _, b1, s1 = preprocess(frame1)
    res = None
    for _ in range(7):
        res = tracker.update(frame1, b1, s1)
    initial_dims = (res.rows, res.cols) if res else (0, 0)
    initial_state = res.state.value if res else "NONE"

    _, b2, s2 = preprocess(frame2)
    replacement_triggered = False
    for _ in range(12):
        res = tracker.update(frame2, b2, s2)
        if res.paper_replaced or res.state in (TrackerState.LOST, TrackerState.SEARCH):
            replacement_triggered = True

    return {
        "initial_state": initial_state,
        "initial_dims": list(initial_dims),
        "replacement_triggered": replacement_triggered,
        "final_state": res.state.value if res else "NONE",
        "final_dims": [res.rows, res.cols] if res else [0, 0],
        "final_words_found": res.t3_result.found_count if res and res.t3_result else 0,
    }


def run_evaluation(data_dir: Path, words_path: Path, output_dir: Path) -> dict:
    bank = TemplateBank()
    words = load_words(words_path)
    ex1 = cv2.imread(str(data_dir / "example_1.png"))
    ex2 = cv2.imread(str(data_dir / "example_2.jpg"))
    if ex1 is None or ex2 is None:
        raise FileNotFoundError("Missing example_1.png or example_2.jpg in data/")

    summary = {
        "tracking_sequence": eval_tracking_sequence(ex2, words, bank),
        "rotation_360": eval_360_rotation(ex2, words, bank),
        "min_cell_size": eval_min_cell_size(ex1, words, bank),
        "max_tilt_angle": eval_max_tilt_angle(ex1, words, bank),
        "partial_occlusion": eval_partial_occlusion(ex2, words, bank),
        "uneven_lighting": eval_uneven_lighting(ex2, words, bank),
        "paper_replacement": eval_paper_replacement(ex1, ex2, words, bank),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export key scalar metrics to CSV for quick reporting
    ts = summary["tracking_sequence"]
    ul = summary["uneven_lighting"]
    pr = summary["paper_replacement"]
    occ25 = next(
        (r for r in summary["partial_occlusion"]["occlusion_sweep"] if r["target_occlusion_pct"] == 25),
        {},
    )
    rows = [
        {"metric": "full_detection_rate_pct", "value": round(ts["full_detection_rate"] * 100.0, 2)},
        {"metric": "median_fps_1280x720", "value": ts["median_fps"]},
        {"metric": "mean_track_ms", "value": ts["mean_track_ms"]},
        {"metric": "mean_reprojection_error_px", "value": ts["mean_reprojection_error_px"]},
        {"metric": "min_readable_cell_px", "value": summary["min_cell_size"]["min_readable_cell_px"]},
        {"metric": "max_supported_tilt_deg", "value": summary["max_tilt_angle"]["max_supported_tilt_deg"]},
        {"metric": "occlusion_25pct_stayed_track", "value": occ25.get("stayed_in_track")},
        {"metric": "shadow_acc_without_norm", "value": ul["without_norm"]["ocr_accuracy"]},
        {"metric": "shadow_acc_with_norm", "value": ul["with_norm"]["ocr_accuracy"]},
        {"metric": "paper_replacement_detected", "value": pr["replacement_triggered"]},
        {"metric": "rotation_360_stayed_track", "value": summary["rotation_360"]["stayed_in_track_all_360"]},
    ]
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(prog="ar_wordsearch.eval_t4")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--words", type=Path, default=Path("data/words.txt"))
    parser.add_argument("--output", type=Path, default=Path("results/t4"))
    args = parser.parse_args()

    summary = run_evaluation(args.data, args.words, args.output)
    ts = summary["tracking_sequence"]
    print(
        f"Tracking 60f (1280x720): FullDet={ts['full_detection_rate']*100:.1f}% "
        f"({ts['full_detect_frames']}/{ts['frames']}), MedianFPS={ts['median_fps']:.1f}, "
        f"TrackMs={ts['mean_track_ms']:.2f}ms, ReprojErr={ts['mean_reprojection_error_px']:.3f}px, "
        f"SearchRuns={ts['search_runs']}, States={ts['state_counts']}"
    )
    print(f"Min readable cell size: {summary['min_cell_size']['min_readable_cell_px']} px")
    print(f"Max supported tilt angle: {summary['max_tilt_angle']['max_supported_tilt_deg']} deg")
    print(f"Occlusion sweep: {summary['partial_occlusion']['occlusion_sweep']}")
    print(f"Uneven lighting: {summary['uneven_lighting']}")
    print(f"Paper replacement: {summary['paper_replacement']}")
    print(f"360-deg rotation: {summary['rotation_360']}")
    print(f"Saved T4 evaluation outputs to {args.output}")


if __name__ == "__main__":
    main()
