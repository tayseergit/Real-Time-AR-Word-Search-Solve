"""T2 evaluation suite: grid detection, row/col accuracy, homography round-trip error,
rotation & tilt robustness, internal grid-line test, and non-grid rejection rate."""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .eval_t4 import _warp_onto_canvas
from .eval_t6 import AI_DS_PDF_NAME, AI_DS_RENDERED_NAME, _render_pdf_page1
from .grid import detect_grid
from .preprocess import preprocess


def _roundtrip_error_px(grid) -> float:
    """Mean Euclidean round-trip error mapping cell centers image -> warped -> compare."""
    errs = []
    for row in grid.cells:
        for cell in row:
            pt = np.array([[cell.image_center]], dtype=np.float32)
            back = cv2.perspectiveTransform(pt, grid.homography)[0, 0]
            errs.append(float(np.linalg.norm(back - np.asarray(cell.warped_center, dtype=np.float32))))
    return float(np.mean(errs)) if errs else 0.0


def _make_internal_line_grid(rows: int = 9, cols: int = 9, cs: int = 50, pad: int = 60) -> np.ndarray:
    w = cols * cs + 2 * pad
    h = rows * cs + 2 * pad
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    for r in range(rows + 1):
        thickness = 4 if r in (0, rows) else 2
        cv2.line(img, (pad, pad + r * cs), (pad + cols * cs, pad + r * cs), (0, 0, 0), thickness)
    for c in range(cols + 1):
        thickness = 4 if c in (0, cols) else 2
        cv2.line(img, (pad + c * cs, pad), (pad + c * cs, pad + rows * cs), (0, 0, 0), thickness)
    for r in range(rows):
        for c in range(cols):
            cv2.putText(img, "A", (pad + c * cs + 14, pad + r * cs + 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    return img


def _make_rejection_samples() -> list[tuple[str, np.ndarray]]:
    blank = np.full((600, 600, 3), 240, dtype=np.uint8)
    rng = np.random.default_rng(42)
    noise = rng.integers(0, 256, size=(600, 600, 3), dtype=np.uint8)

    text_page = np.full((700, 700, 3), 255, dtype=np.uint8)
    cv2.rectangle(text_page, (60, 60), (640, 640), (0, 0, 0), 4)
    lines = [
        "This is a normal paragraph of text",
        "with uneven word spacing across rows",
        "so columns do not align at all.",
        "Short line.",
        "Another sentence of varying length here",
        "Computer vision classical pipeline",
        "No regular grid structure exists here.",
    ]
    for i, line in enumerate(lines):
        cv2.putText(text_page, line, (85, 130 + i * 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return [("blank", blank), ("random_noise", noise), ("text_page_in_frame", text_page)]


def run_evaluation(
    data_dir: Path,
    tests_dir: Optional[Path],
    output_dir: Path,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    puzzles: list[tuple[str, np.ndarray, tuple[int, int]]] = []

    for fname, dims in (("example_1.png", (10, 10)), ("example_2.jpg", (12, 12))):
        img_path = (tests_dir / fname) if (tests_dir and (tests_dir / fname).is_file()) else (data_dir / fname)
        img = cv2.imread(str(img_path))
        if img is not None:
            puzzles.append((fname, img, dims))

    # Include 15x15 PDF puzzle if available or already rendered
    rendered_pdf = Path("results/t6") / AI_DS_RENDERED_NAME
    if not rendered_pdf.is_file() and tests_dir is not None and (tests_dir / AI_DS_PDF_NAME).is_file():
        _render_pdf_page1(tests_dir / AI_DS_PDF_NAME, rendered_pdf, dpi=200)
    if rendered_pdf.is_file():
        img15 = cv2.imread(str(rendered_pdf))
        if img15 is not None:
            puzzles.append((AI_DS_RENDERED_NAME, img15, (15, 15)))

    rot_specs = (
        (0, None),
        (90, cv2.ROTATE_90_CLOCKWISE),
        (180, cv2.ROTATE_180),
        (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
    )

    rotation_results = []
    detect_times_ms = []
    roundtrip_errs = []

    for name, img, expected_dims in puzzles:
        for deg, code in rot_specs:
            rot_img = img if code is None else cv2.rotate(img, code)
            t0 = time.perf_counter()
            _, binary, scale = preprocess(rot_img)
            grid = detect_grid(rot_img, binary, scale)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            detect_times_ms.append(dt_ms)
            if grid is None:
                rotation_results.append({
                    "puzzle": name,
                    "rotation_deg": deg,
                    "detected": False,
                    "expected_dims": list(expected_dims),
                    "dims_match": False,
                    "ms": round(dt_ms, 2),
                })
                continue
            rt_err = _roundtrip_error_px(grid)
            roundtrip_errs.append(rt_err)
            rotation_results.append({
                "puzzle": name,
                "rotation_deg": deg,
                "detected": True,
                "detected_dims": [grid.rows, grid.cols],
                "expected_dims": list(expected_dims),
                "dims_match": (grid.rows, grid.cols) == expected_dims,
                "score": round(grid.score, 4),
                "roundtrip_err_px": round(rt_err, 5),
                "ms": round(dt_ms, 2),
            })

    # Synthetic 9x9 internal-line grid
    line_img = _make_internal_line_grid(9, 9)
    _, lb, ls = preprocess(line_img)
    lg = detect_grid(line_img, lb, ls)
    internal_line_result = {
        "detected": lg is not None,
        "detected_dims": [lg.rows, lg.cols] if lg else None,
        "expected_dims": [9, 9],
        "dims_match": lg is not None and (lg.rows, lg.cols) == (9, 9),
    }

    # Perspective tilt sweep on example_2.jpg (12x12)
    tilt_results = []
    base_ex = next((im for n, im, _ in puzzles if n == "example_2.jpg"), puzzles[0][1])
    base_dims = next((d for n, _, d in puzzles if n == "example_2.jpg"), puzzles[0][2])
    for tilt_deg in (15, 30, 45):
        warped = _warp_onto_canvas(base_ex, (1280, 720), tilt_x_deg=float(tilt_deg), scale=0.95)
        t0 = time.perf_counter()
        _, tb, ts = preprocess(warped)
        tg = detect_grid(warped, tb, ts)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        tilt_results.append({
            "tilt_deg": tilt_deg,
            "detected": tg is not None,
            "detected_dims": [tg.rows, tg.cols] if tg else None,
            "dims_match": tg is not None and (tg.rows, tg.cols) == base_dims,
            "roundtrip_err_px": round(_roundtrip_error_px(tg), 5) if tg else None,
            "ms": round(dt_ms, 2),
        })

    # Non-grid rejection check
    rejection_results = []
    for label, sample in _make_rejection_samples():
        _, rb, rs = preprocess(sample)
        rg = detect_grid(sample, rb, rs)
        rejection_results.append({
            "scene": label,
            "rejected": rg is None,
        })

    rot_pass = sum(1 for r in rotation_results if r["dims_match"])
    rej_pass = sum(1 for r in rejection_results if r["rejected"])
    tilt_pass = sum(1 for r in tilt_results if r["dims_match"])

    summary = {
        "rotation_accuracy": {
            "passed": rot_pass,
            "total": len(rotation_results),
            "rate": round(rot_pass / float(max(1, len(rotation_results))), 4),
        },
        "internal_line_grid": internal_line_result,
        "tilt_accuracy": {
            "passed": tilt_pass,
            "total": len(tilt_results),
            "rate": round(tilt_pass / float(max(1, len(tilt_results))), 4),
        },
        "rejection_accuracy": {
            "passed": rej_pass,
            "total": len(rejection_results),
            "rate": round(rej_pass / float(max(1, len(rejection_results))), 4),
        },
        "mean_detect_ms": round(float(np.mean(detect_times_ms)), 2) if detect_times_ms else 0.0,
        "mean_roundtrip_err_px": round(float(np.mean(roundtrip_errs)), 5) if roundtrip_errs else 0.0,
        "rotations": rotation_results,
        "tilts": tilt_results,
        "rejections": rejection_results,
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = [
        {"metric": "rotation_dims_pass", "value": f"{rot_pass}/{len(rotation_results)}"},
        {"metric": "internal_line_9x9_match", "value": internal_line_result["dims_match"]},
        {"metric": "tilt_dims_pass", "value": f"{tilt_pass}/{len(tilt_results)}"},
        {"metric": "rejection_pass", "value": f"{rej_pass}/{len(rejection_results)}"},
        {"metric": "mean_detect_ms", "value": summary["mean_detect_ms"]},
        {"metric": "mean_roundtrip_err_px", "value": summary["mean_roundtrip_err_px"]},
    ]
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(prog="ar_wordsearch.eval_t2")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--tests-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("results/t2"))
    args = parser.parse_args()

    s = run_evaluation(args.data, args.tests_dir, args.output)
    print(
        f"T2 Benchmark: rotations={s['rotation_accuracy']['passed']}/{s['rotation_accuracy']['total']}, "
        f"internal_line_9x9={s['internal_line_grid']['dims_match']}, "
        f"tilts={s['tilt_accuracy']['passed']}/{s['tilt_accuracy']['total']}, "
        f"rejections={s['rejection_accuracy']['passed']}/{s['rejection_accuracy']['total']}, "
        f"mean_detect={s['mean_detect_ms']}ms, "
        f"roundtrip_err={s['mean_roundtrip_err_px']}px"
    )
    print(f"Saved T2 evaluation outputs to {args.output}")


if __name__ == "__main__":
    main()
