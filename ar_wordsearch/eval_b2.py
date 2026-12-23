"""B2 Free-Path (Wasla-style) evaluation suite and sample dataset generator.

Generates:
  - data/wasla/example_wasla_10x10.png + words_wasla_10x10.txt (8 bending words + absent ROBOT;
    CAMERA and PIXEL each have >= 2 distinct valid paths for 'n' key cycling)
  - data/wasla/example_wasla_16x16.png + words_wasla_16x16.txt (10 bending words + absent ROBOT)
  - data/wasla/ground_truth.json

Evaluates and saves to results/b2/:
  - 16x16 + 10-word Trie backtracking latency benchmark (must fit inside 1 frame)
  - 4-rotation orientation + Wasla search check on both puzzles
  - End-to-end 1280x720 tracking + AR Polyline FPS benchmark
  - User bent-word sheet checks from --tests-dir (Gemini_Generated_Image_*)
  - Visual proofs: ar_wasla_10x10_path0.png, ar_wasla_10x10_path1.png, ar_wasla_16x16.png
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .ar_overlay import AROverlayCache, PoseSmoother, draw_status_bar, project_ar_overlay
from .eval_t4 import _warp_onto_canvas
from .free_path import (
    generate_wasla_puzzle_image,
    search_free_path_exact,
    solve_grid_free_path_with_orientation,
)
from .ocr import TemplateBank
from .preprocess import preprocess
from .search import load_words
from .tracking import GridTracker, TrackerConfig, TrackerState, detect_grid_robust

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

WORDS_10X10 = [
    "CAMERA",
    "PIXEL",
    "KERNEL",
    "FILTER",
    "CORNER",
    "VISION",
    "MATRIX",
    "EDGE",
    "ROBOT",  # absent
]

WORDS_16X16 = [
    "CAMERA",
    "PIXEL",
    "KERNEL",
    "FILTER",
    "CORNER",
    "VISION",
    "MATRIX",
    "CONTOUR",
    "TRACKER",
    "SEARCH",
    "ROBOT",  # absent
]

_PATHS_10X10: list[tuple[str, list[tuple[int, int]]]] = [
    ("CAMERA", [(0, 0), (0, 1), (0, 2), (1, 2), (1, 1), (2, 1)]),   # path 1
    ("CAMERA", [(7, 6), (7, 7), (8, 7), (8, 8), (9, 8), (9, 9)]),   # path 2 (for 'n' cycling)
    ("PIXEL",  [(0, 5), (1, 5), (1, 6), (2, 6), (2, 7)]),           # path 1
    ("PIXEL",  [(7, 0), (8, 0), (8, 1), (9, 1), (9, 2)]),           # path 2 (for 'n' cycling)
    ("KERNEL", [(3, 0), (3, 1), (4, 1), (4, 2), (5, 2), (5, 3)]),
    ("FILTER", [(0, 9), (1, 9), (2, 9), (2, 8), (3, 8), (3, 7)]),
    ("CORNER", [(4, 4), (4, 5), (5, 5), (5, 6), (6, 6), (6, 5)]),
    ("VISION", [(3, 3), (4, 3), (5, 4), (6, 4), (6, 3), (6, 2)]),
    ("MATRIX", [(4, 9), (5, 9), (6, 9), (7, 9), (7, 8), (6, 7)]),
    ("EDGE",   [(7, 2), (7, 3), (8, 3), (8, 4)]),
]

_PATHS_16X16: list[tuple[str, list[tuple[int, int]]]] = [
    ("CAMERA",  [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3)]),
    ("PIXEL",   [(0, 8), (0, 9), (1, 9), (1, 10), (2, 10)]),
    ("KERNEL",  [(0, 13), (1, 13), (1, 14), (2, 14), (3, 14), (3, 15)]),
    ("FILTER",  [(4, 0), (4, 1), (5, 1), (5, 2), (6, 2), (6, 1)]),
    ("CORNER",  [(4, 6), (4, 7), (5, 7), (5, 8), (6, 8), (6, 7)]),
    ("VISION",  [(5, 11), (6, 11), (6, 12), (7, 12), (8, 12), (8, 13)]),
    ("MATRIX",  [(8, 0), (9, 0), (9, 1), (10, 1), (10, 2), (11, 2)]),
    ("CONTOUR", [(8, 5), (8, 6), (9, 6), (9, 7), (10, 7), (10, 8), (11, 8)]),
    ("TRACKER", [(11, 11), (11, 12), (12, 12), (12, 13), (13, 13), (13, 14), (14, 14)]),
    ("SEARCH",  [(13, 1), (13, 2), (14, 2), (14, 3), (15, 3), (15, 4)]),
]

_USER_WASLA_TESTS = (
    (
        "Gemini_Generated_Image_3300557c65514fb9 (3).jpeg",
        "user_wasla_10x10",
        ["PUZZLEBOOKS", "COOLBEANS", "SEARCH", "BENTWORDS", "PUBLISHING", "ZIGZAG", "TWISTTURN"],
    ),
    (
        "Gemini_Generated_Image_3a1ccdbb57f0c1aa (5).jpeg",
        "user_wasla_16x16",
        [
            "PUZZLEBOOKS", "COOLBEANS", "SEARCH", "BENTWORDS", "PUBLISHING", "ZIGZAG",
            "TWISTTURN", "BRAINTEASERS", "MAZE", "CURLY", "WINDINGPATH", "SERPENTINE",
            "LOOPY", "COILED", "SPIRAL", "SNAKE", "CRISSCROSS", "JUMBLE",
            "ALPHABET", "HIDDEN", "CHALLENGE", "SOLVER", "BRAINGAME", "LETTER",
        ],
    ),
)


def _build_wasla_grid(
    rows: int,
    cols: int,
    placements: list[tuple[str, list[tuple[int, int]]]],
    forbidden_word: str,
    seed: int,
) -> list[str]:
    rng = np.random.default_rng(seed)
    grid = [["" for _ in range(cols)] for _ in range(rows)]
    for word, coords in placements:
        assert len(word) == len(coords), f"Length mismatch for {word}"
        for ch, (r, c) in zip(word, coords):
            if grid[r][c] not in ("", ch):
                raise ValueError(f"Conflict for {word} at {(r, c)}: {grid[r][c]} != {ch}")
            grid[r][c] = ch

    # Fill unused cells avoiding letters likely to form forbidden_word ("ROBOT")
    safe_pool = [ch for ch in ALPHABET if ch not in set(forbidden_word)]
    for r in range(rows):
        for c in range(cols):
            if not grid[r][c]:
                grid[r][c] = safe_pool[int(rng.integers(0, len(safe_pool)))]
    return ["".join(row) for row in grid]


def ensure_wasla_dataset(wasla_dir: Path, force: bool = False) -> dict:
    """Create printable Wasla bending-word puzzles in data/wasla/."""
    wasla_dir.mkdir(parents=True, exist_ok=True)
    gt_path = wasla_dir / "ground_truth.json"
    p10 = wasla_dir / "example_wasla_10x10.png"
    p16 = wasla_dir / "example_wasla_16x16.png"
    w10 = wasla_dir / "words_wasla_10x10.txt"
    w16 = wasla_dir / "words_wasla_16x16.txt"

    if not force and gt_path.is_file() and p10.is_file() and p16.is_file() and w10.is_file() and w16.is_file():
        return json.loads(gt_path.read_text(encoding="utf-8"))

    g10 = _build_wasla_grid(10, 10, _PATHS_10X10, "ROBOT", seed=303)
    g16 = _build_wasla_grid(16, 16, _PATHS_16X16, "ROBOT", seed=404)

    w10.write_text("\n".join(WORDS_10X10) + "\n", encoding="utf-8")
    w16.write_text("\n".join(WORDS_16X16) + "\n", encoding="utf-8")

    img10 = generate_wasla_puzzle_image(
        g10, WORDS_10X10, title="WASLA WORD SEARCH", cell_px=64, border_thickness=5, paper_margin=0
    )
    img16 = generate_wasla_puzzle_image(
        g16, WORDS_16X16, title="WASLA 16X16 SEARCH", cell_px=56, border_thickness=5, paper_margin=70
    )
    cv2.imwrite(str(p10), img10)
    cv2.imwrite(str(p16), img16)

    gt = {
        "example_wasla_10x10.png": {"rows": g10, "words_file": "words_wasla_10x10.txt"},
        "example_wasla_16x16.png": {"rows": g16, "words_file": "words_wasla_16x16.txt"},
    }
    gt_path.write_text(json.dumps(gt, indent=2), encoding="utf-8")
    return gt


def _benchmark_16x16_search(grid16_img: np.ndarray, words10: list[str], bank: TemplateBank) -> dict:
    """Measure Trie-pruned backtracking runtime on 16x16 grid with 10 target words (30 runs)."""
    _, binary, scale = preprocess(grid16_img)
    grid = detect_grid_robust(grid16_img, binary, scale, use_illumination_norm=True)
    assert grid is not None and (grid.rows, grid.cols) == (16, 16)
    from .ocr import read_grid

    grid_read = read_grid(grid.warped_binary, grid.rows, grid.cols, bank, use_secondary_features=True)
    times_ms = []
    nodes_last = 0
    found_words = 0
    for _ in range(30):
        t0 = time.perf_counter()
        matches, nodes_last = search_free_path_exact(grid_read, words10)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        found_words = sum(1 for v in matches.values() if v)

    med = float(np.median(times_ms))
    return {
        "grid_size": "16x16",
        "num_words": len(words10),
        "found_exact": found_words,
        "runs": len(times_ms),
        "nodes_visited": nodes_last,
        "mean_ms": round(float(np.mean(times_ms)), 3),
        "median_ms": round(med, 3),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
        "max_ms": round(float(np.max(times_ms)), 3),
        "fits_30fps_frame_33ms": med < 33.3,
        "fits_15fps_frame_66ms": med < 66.7,
    }


def _evaluate_puzzles_and_visuals(
    wasla_dir: Path,
    gt_map: dict,
    bank: TemplateBank,
    output_dir: Path,
) -> dict:
    """Verify 4-rotation orientation + multi-path cycling + save Polyline AR visuals."""
    cache = AROverlayCache()
    rot_specs = (
        (0, None),
        (90, cv2.ROTATE_90_CLOCKWISE),
        (180, cv2.ROTATE_180),
        (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
    )
    out = {}
    for fname, meta in gt_map.items():
        img = cv2.imread(str(wasla_dir / fname))
        assert img is not None
        words = load_words(wasla_dir / meta["words_file"])
        rot_checks = []
        for deg, code in rot_specs:
            rot_img = img if code is None else cv2.rotate(img, code)
            _, binary, scale = preprocess(rot_img)
            grid = detect_grid_robust(rot_img, binary, scale, use_illumination_norm=True)
            if grid is None:
                rot_checks.append({"input_rotation": deg, "detected": False})
                continue
            t0 = time.perf_counter()
            sol = solve_grid_free_path_with_orientation(grid, words, bank, use_secondary_features=True)
            solve_ms = (time.perf_counter() - t0) * 1000.0
            path_counts = {w: len(o.matches) for w, o in sol.outcomes.items() if o.found}
            rot_checks.append({
                "input_rotation": deg,
                "chosen_rotation": sol.rotation_deg,
                "dims": [grid.rows, grid.cols],
                "exact_count": sol.exact_count,
                "found_count": sol.found_count,
                "total_words": len(words),
                "robot_rejected": sol.outcomes.get("ROBOT").status == "not_found" if "ROBOT" in sol.outcomes else None,
                "multi_path_words": {w: cnt for w, cnt in path_counts.items() if cnt > 1},
                "solve_ms": round(solve_ms, 2),
            })

            if deg == 0:
                if "10x10" in fname:
                    for p_idx in (0, 1):
                        ov_bgr, ov_alpha, cmap = cache.get_overlay(
                            grid.rows, grid.cols, grid.cell_size, words,
                            sol.unrotated_outcomes, mode="wasla", path_index=p_idx,
                        )
                        proj = project_ar_overlay(rot_img, ov_bgr, ov_alpha, grid.inverse_homography, grid.corners)
                        vis = draw_status_bar(
                            proj, words, sol.outcomes, cmap, TrackerState.TRACK, 60.0,
                            mode="wasla", path_index=p_idx,
                        )
                        cv2.imwrite(str(output_dir / f"ar_wasla_10x10_path{p_idx}.png"), vis)
                else:
                    ov_bgr, ov_alpha, cmap = cache.get_overlay(
                        grid.rows, grid.cols, grid.cell_size, words,
                        sol.unrotated_outcomes, mode="wasla", path_index=0,
                    )
                    proj = project_ar_overlay(rot_img, ov_bgr, ov_alpha, grid.inverse_homography, grid.corners)
                    vis = draw_status_bar(
                        proj, words, sol.outcomes, cmap, TrackerState.TRACK, 60.0,
                        mode="wasla", path_index=0,
                    )
                    cv2.imwrite(str(output_dir / "ar_wasla_16x16.png"), vis)
        out[fname] = rot_checks
    return out


def _benchmark_live_tracking_wasla(img10: np.ndarray, words10: list[str], bank: TemplateBank) -> dict:
    """Verify full T1->T5 live tracking + AR Polyline stays >=15 median FPS at 1280x720."""
    tracker = GridTracker(
        words10, bank=bank, config=TrackerConfig(lock_frames=2, vote_frames=2, search_mode="wasla")
    )
    smoother = PoseSmoother()
    cache = AROverlayCache()
    frame_times = []
    for i in range(30):
        tx = 0.0 if i < 6 else 35.0 * math.sin(2.0 * math.pi * (i - 6) / 24.0)
        ang = 0.0 if i < 6 else 10.0 * math.sin(2.0 * math.pi * (i - 6) / 24.0)
        frame = _warp_onto_canvas(img10, (1280, 720), tx=tx, angle_deg=ang)
        t0 = time.perf_counter()
        _, b, s = preprocess(frame)
        res = tracker.update(frame, b, s)
        if res.corners is not None and res.t3_result is not None and res.rows > 0:
            sm_c, _, H_r2c = smoother.update(res.corners, res.cols * res.cell_size, res.rows * res.cell_size)
            ov_bgr, ov_a, cmap = cache.get_overlay(
                res.rows, res.cols, res.cell_size, words10, res.t3_result.unrotated_outcomes,
                mode="wasla", path_index=0,
            )
            proj = project_ar_overlay(frame, ov_bgr, ov_a, H_r2c, sm_c)
            _ = draw_status_bar(proj, words10, res.t3_result.outcomes, cmap, res.state, 30.0, mode="wasla")
        frame_times.append((time.perf_counter() - t0) * 1000.0)

    med_ms = float(np.median(frame_times))
    return {
        "frames": len(frame_times),
        "median_fps": round(1000.0 / max(med_ms, 1e-6), 1),
        "full_detection_rate": round(tracker.full_detection_rate, 4),
        "overlay_render_count": cache.render_count,
        "overlay_cache_hits": cache.cache_hits,
    }


def _evaluate_user_bent_tests(tests_dir: Optional[Path], bank: TemplateBank, output_dir: Path) -> dict:
    """Test user-supplied Gemini bent-word sheets if --tests-dir is provided."""
    if tests_dir is None or not tests_dir.is_dir():
        return {}
    cache = AROverlayCache()
    results = {}
    for fname, tag, words in _USER_WASLA_TESTS:
        path = tests_dir / fname
        if not path.is_file():
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue
        _, binary, scale = preprocess(img)
        grid = detect_grid_robust(img, binary, scale, use_illumination_norm=True)
        if grid is None:
            results[tag] = {"file": fname, "detected": False}
            continue
        sol = solve_grid_free_path_with_orientation(grid, words, bank, use_secondary_features=True)
        ov_bgr, ov_a, cmap = cache.get_overlay(
            grid.rows, grid.cols, grid.cell_size, words, sol.unrotated_outcomes,
            mode="wasla", path_index=0,
        )
        proj = project_ar_overlay(img, ov_bgr, ov_a, grid.inverse_homography, grid.corners)
        vis = draw_status_bar(proj, words, sol.outcomes, cmap, TrackerState.TRACK, 60.0, mode="wasla")
        out_path = output_dir / f"ar_{tag}.png"
        cv2.imwrite(str(out_path), vis)
        results[tag] = {
            "file": fname,
            "detected": True,
            "dims": [grid.rows, grid.cols],
            "rotation_deg": sol.rotation_deg,
            "exact_count": sol.exact_count,
            "found_count": sol.found_count,
            "total_words": len(words),
            "found_words": [w for w, o in sol.outcomes.items() if o.found],
            "missing_words": [w for w, o in sol.outcomes.items() if not o.found],
            "output_image": str(out_path),
        }
    return results


def run_evaluation(
    wasla_dir: Path,
    tests_dir: Optional[Path],
    output_dir: Path,
    regenerate: bool = False,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_map = ensure_wasla_dataset(wasla_dir, force=regenerate)
    bank = TemplateBank()

    img10 = cv2.imread(str(wasla_dir / "example_wasla_10x10.png"))
    img16 = cv2.imread(str(wasla_dir / "example_wasla_16x16.png"))
    assert img10 is not None and img16 is not None
    words10 = load_words(wasla_dir / "words_wasla_10x10.txt")
    words16_ten = [w for w in load_words(wasla_dir / "words_wasla_16x16.txt") if w != "ROBOT"]

    bench = _benchmark_16x16_search(img16, words16_ten, bank)
    rot_res = _evaluate_puzzles_and_visuals(wasla_dir, gt_map, bank, output_dir)
    live_res = _benchmark_live_tracking_wasla(img10, words10, bank)
    user_res = _evaluate_user_bent_tests(tests_dir, bank, output_dir)

    summary = {
        "benchmark_16x16_10words": bench,
        "rotation_word_search": rot_res,
        "live_tracking_1280x720": live_res,
        "user_bent_tests": user_res,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    rows = [
        {"metric": "search_16x16_10words_median_ms", "value": bench["median_ms"]},
        {"metric": "search_16x16_10words_p95_ms", "value": bench["p95_ms"]},
        {"metric": "search_16x16_10words_nodes", "value": bench["nodes_visited"]},
        {"metric": "fits_30fps_frame", "value": bench["fits_30fps_frame_33ms"]},
        {"metric": "live_wasla_median_fps", "value": live_res["median_fps"]},
        {"metric": "live_wasla_full_det_rate", "value": live_res["full_detection_rate"]},
    ]
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(prog="ar_wordsearch.eval_b2")
    parser.add_argument("--data", type=Path, default=Path("data/wasla"))
    parser.add_argument("--tests-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("results/b2"))
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()

    s = run_evaluation(args.data, args.tests_dir, args.output, regenerate=args.regenerate)
    b = s["benchmark_16x16_10words"]
    lt = s["live_tracking_1280x720"]
    print(
        f"B2 16x16 + 10 words: median={b['median_ms']}ms, p95={b['p95_ms']}ms, "
        f"max={b['max_ms']}ms, nodes={b['nodes_visited']}, found={b['found_exact']}/10, "
        f"fits_30fps={b['fits_30fps_frame_33ms']}"
    )
    print(
        f"B2 Live 1280x720: MedianFPS={lt['median_fps']}, FullDet={lt['full_detection_rate']*100:.1f}%, "
        f"OverlayRenders={lt['overlay_render_count']}, CacheHits={lt['overlay_cache_hits']}"
    )
    for fname, checks in s["rotation_word_search"].items():
        for chk in checks:
            print(
                f"  {fname} rot={chk['input_rotation']:3d} -> chosen={chk.get('chosen_rotation')} "
                f"exact={chk.get('exact_count')} found={chk.get('found_count')}/{chk.get('total_words')} "
                f"multi={chk.get('multi_path_words')} robot_rej={chk.get('robot_rejected')} ({chk.get('solve_ms')}ms)"
            )
    if s["user_bent_tests"]:
        print("User bent-word sheets:")
        for tag, info in s["user_bent_tests"].items():
            if not info.get("detected"):
                print(f"  {tag}: NOT DETECTED")
            else:
                print(
                    f"  {tag}: dims={info['dims'][0]}x{info['dims'][1]} "
                    f"found={info['found_count']}/{info['total_words']} (exact={info['exact_count']}) "
                    f"missing={info['missing_words']}"
                )
    print(f"Saved B2 evaluation outputs to {args.output}")


if __name__ == "__main__":
    main()
