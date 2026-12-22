"""Interactive and batch T1 comparison on saved images.

Compares Gaussian, Median, and Bilateral filters by PSNR, runtime, and effect on
T3 letter reading (OCR); compares Otsu vs Adaptive threshold under uneven lighting;
and sweeps synthetic Motion Blur severity.
"""

import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from statistics import median
from typing import Optional

import cv2
import numpy as np

from .debug import PreprocessControls
from .eval_t3 import GROUND_TRUTH
from .grid import detect_grid
from .ocr import TemplateBank, read_grid
from .preprocess import apply_filter, apply_threshold, process_stages
from .search import load_words, search_words
from .settings import PreprocessSettings
from .source import IMAGE_EXTENSIONS

WINDOW = "T1 Comparison"

AI_DS_GROUND_TRUTH: list[str] = [
    "NOITACIFISSALCM",
    "CMEIIIESALLNNLC",
    "DTYCARUCCALLAAR",
    "CSLIUETUSEEARID",
    "IAVTTAOIDOTRNTS",
    "CEANLDNOISICERP",
    "CELRCAMGFIIECTL",
    "FPILNTTUCCGEPTA",
    "CIDOOAPRFFSLADB",
    "LRASOSNTACABGLE",
    "VGTIAEORCIUAIRL",
    "GNIRETSULCNLAFD",
    "CNOAREGRESSIONT",
    "EONSITATESTINGL",
    "ANTBUDOIERTNRGL",
]

ALL_GROUND_TRUTH: dict[str, list[str]] = {
    **GROUND_TRUTH,
    "ai_datascience_15x15.png": AI_DS_GROUND_TRUTH,
}


def load_images(source: Path) -> list[Path]:
    if source.is_file():
        images = [source]
    elif source.is_dir():
        images = sorted(
            path for path in source.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
            and not path.stem.endswith("_binary")
            and not path.stem.endswith("_solution")
        )
    else:
        raise ValueError(f"Image or folder not found: {source}")
    if not images:
        raise ValueError(f"No images found in: {source}")
    return images


def add_noise(image, sigma: int, noise_pattern):
    noisy = image.astype(np.float32) + noise_pattern * sigma
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_motion_blur(image, length: int, angle: int):
    if length <= 1:
        return image
    kernel = np.zeros((length, length), dtype=np.float32)
    center = length // 2
    radius = length // 2
    radians = math.radians(angle)
    dx = round(radius * math.cos(radians))
    dy = round(radius * math.sin(radians))
    cv2.line(kernel, (center - dx, center - dy),
             (center + dx, center + dy), 1, 1)
    kernel /= kernel.sum()
    return cv2.filter2D(image, -1, kernel)


def add_uneven_lighting(image: np.ndarray) -> np.ndarray:
    """Apply a realistic diagonal illumination gradient + soft cast shadow."""
    h, w = image.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / max(1.0, float(w - 1))
    yn = yy / max(1.0, float(h - 1))
    # Smooth diagonal illumination falloff from 1.0 (bottom-right) down to 0.25 (top-left)
    grad = 0.25 + 0.75 * (0.65 * xn + 0.35 * yn)
    # Soft cast shadow covering the upper-left side
    shadow = np.where(xn + 0.45 * yn < 0.62, 0.55, 1.0).astype(np.float32)
    shadow = cv2.GaussianBlur(shadow, (25, 25), 7.0)
    illum = np.clip(grad * shadow, 0.20, 1.0)
    if image.ndim == 3:
        illum = illum[:, :, None]
    return np.clip(image.astype(np.float32) * illum, 0.0, 255.0).astype(np.uint8)


def labeled(image, title: str):
    panel = cv2.resize(image, (320, 320), interpolation=cv2.INTER_AREA)
    if panel.ndim == 2:
        panel = cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(panel, (0, 0), (320, 32), (0, 0, 0), -1)
    cv2.putText(panel, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1)
    return panel


def compare(
    frame,
    settings: PreprocessSettings,
    sigma: int,
    seed: int,
    motion_length: int = 1,
    motion_angle: int = 0,
    uneven_lighting: bool = False,
):
    small, reference, _, _, _ = process_stages(frame, settings)
    noise_pattern = np.random.default_rng(seed).standard_normal(
        (*small.shape[:2], 1), dtype=np.float32
    )
    degraded = add_noise(small, sigma, noise_pattern)
    degraded = add_motion_blur(degraded, motion_length, motion_angle)
    if uneven_lighting:
        degraded = add_uneven_lighting(degraded)
    noisy_gray = cv2.cvtColor(degraded, cv2.COLOR_BGR2GRAY)
    start = time.perf_counter()
    filtered = apply_filter(noisy_gray, settings)
    filter_ms = (time.perf_counter() - start) * 1000
    binary = apply_threshold(filtered, settings)
    elapsed_ms = (time.perf_counter() - start) * 1000
    psnr = cv2.PSNR(reference, filtered)
    psnr = psnr if math.isfinite(psnr) else None
    return reference, noisy_gray, filtered, binary, elapsed_ms, filter_ms, psnr


def _degrade_full(
    frame: np.ndarray,
    sigma: int,
    seed: int,
    motion_length: int,
    motion_angle: int,
    uneven_lighting: bool,
) -> np.ndarray:
    degraded = frame
    if sigma > 0:
        pattern = np.random.default_rng(seed).standard_normal(
            (*frame.shape[:2], 1), dtype=np.float32
        )
        degraded = add_noise(degraded, sigma, pattern)
    if motion_length > 1:
        degraded = add_motion_blur(degraded, motion_length, motion_angle)
    if uneven_lighting:
        degraded = add_uneven_lighting(degraded)
    return degraded


def _evaluate_ocr_effect(
    degraded_full: np.ndarray,
    ref_grid,
    settings: PreprocessSettings,
    bank: TemplateBank,
    words: list[str],
    gt_rows: Optional[list[str]],
) -> dict:
    """Measure OCR accuracy and words found on a degraded image warped via ref_grid."""
    if ref_grid is None:
        return {
            "ocr_accuracy": None,
            "ocr_top3_recall": None,
            "words_found": None,
            "words_total": len(words),
        }
    w_w = ref_grid.cols * ref_grid.cell_size
    w_h = ref_grid.rows * ref_grid.cell_size
    warped = cv2.warpPerspective(
        degraded_full, ref_grid.homography, (w_w, w_h), flags=cv2.INTER_LINEAR
    )
    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    filtered = apply_filter(warped_gray, settings)
    binary = apply_threshold(filtered, settings)

    read_res = read_grid(
        binary, ref_grid.rows, ref_grid.cols, bank, use_secondary_features=True
    )
    outcomes = search_words(read_res, words, allow_tolerant=True)
    words_found = sum(1 for o in outcomes.values() if o.found)

    ocr_acc = None
    top3_rec = None
    if gt_rows is not None and (ref_grid.rows, ref_grid.cols) == (len(gt_rows), len(gt_rows[0])):
        total = ref_grid.rows * ref_grid.cols
        correct = 0
        top3_hits = 0
        for r in range(ref_grid.rows):
            for c in range(ref_grid.cols):
                pred = read_res.cells[r][c]
                true_ch = gt_rows[r][c]
                if pred.letter == true_ch:
                    correct += 1
                if true_ch in [ch for ch, _ in pred.candidates]:
                    top3_hits += 1
        ocr_acc = round(correct / float(max(1, total)), 4)
        top3_rec = round(top3_hits / float(max(1, total)), 4)

    return {
        "ocr_accuracy": ocr_acc,
        "ocr_top3_recall": top3_rec,
        "words_found": words_found,
        "words_total": len(words),
    }


def _resolve_words(words_arg: Optional[Path]) -> list[str]:
    candidates = []
    if words_arg is not None:
        candidates.append(words_arg)
    candidates.extend([Path("words.txt"), Path("data/words.txt")])
    for path in candidates:
        if path.is_file():
            loaded = load_words(path)
            if loaded:
                return loaded
    return []


def _save_otsu_vs_adaptive_visual(frame: np.ndarray, out_path: Path) -> None:
    """Save side-by-side Original | Uneven Lighting | Otsu | Adaptive visual proof."""
    s_adaptive = PreprocessSettings(filter_name="gaussian", threshold="adaptive")
    s_otsu = PreprocessSettings(filter_name="gaussian", threshold="otsu")
    ref, uneven_g, _, bin_a, _, _, _ = compare(
        frame, s_adaptive, sigma=0, seed=0, uneven_lighting=True
    )
    _, _, _, bin_o, _, _, _ = compare(
        frame, s_otsu, sigma=0, seed=0, uneven_lighting=True
    )
    top = cv2.hconcat((labeled(ref, "Original"), labeled(uneven_g, "Uneven Lighting")))
    bottom = cv2.hconcat((labeled(bin_o, "Otsu Threshold"), labeled(bin_a, "Adaptive Threshold")))
    panel = cv2.vconcat((top, bottom))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), panel)


def save_result(output: Path, source: Path, settings: PreprocessSettings,
                sigma: int, motion_length: int, motion_angle: int,
                elapsed_ms: float, filter_ms: float, psnr, filtered, binary):
    output.mkdir(parents=True, exist_ok=True)
    stem = f"{source.stem}_{time.time_ns()}"
    filtered_path = output / f"{stem}_filtered.png"
    binary_path = output / f"{stem}_binary.png"
    if not cv2.imwrite(str(filtered_path), filtered):
        raise OSError(f"Failed to save {filtered_path}")
    if not cv2.imwrite(str(binary_path), binary):
        raise OSError(f"Failed to save {binary_path}")
    record = {
        "source": str(source),
        "settings": asdict(settings),
        "noise_sigma": sigma,
        "motion_length": motion_length,
        "motion_angle": motion_angle,
        "processing_ms": elapsed_ms,
        "filter_ms": filter_ms,
        "psnr_db": psnr,
    }
    (output / f"{stem}.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print(f"Saved comparison: {stem}")


def run_batch(
    images: list[Path],
    output: Path,
    noise_sigma: int,
    motion_length: int,
    motion_angle: int,
    words: Optional[list[str]] = None,
):
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "comparison.csv"
    summary_path = output / "summary.json"
    bank = TemplateBank()
    word_list = words if words is not None else _resolve_words(None)

    rows = []
    motion_sweep = []
    scenarios = (
        ("clean", 0, 1, False),
        ("noise", noise_sigma, 1, False),
        ("motion", 0, motion_length, False),
        ("uneven_lighting", 0, 1, True),
    )

    for index, image_path in enumerate(images):
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"Cannot read image: {image_path}")

        if index == 0:
            _save_otsu_vs_adaptive_visual(frame, output / "otsu_vs_adaptive_uneven.png")

        # Reference grid on clean frame for consistent OCR-impact measurement
        default_s = PreprocessSettings()
        _, _, _, ref_bin, ref_scale = process_stages(frame, default_s)
        ref_grid = detect_grid(frame, ref_bin, ref_scale)
        gt_rows = ALL_GROUND_TRUTH.get(image_path.name)

        for scenario, sigma, length, uneven in scenarios:
            degraded_full = _degrade_full(frame, sigma, index, length, motion_angle, uneven)
            for filter_name in PreprocessControls.FILTERS:
                for threshold in PreprocessControls.THRESHOLDS:
                    settings = PreprocessSettings(
                        filter_name=filter_name, threshold=threshold
                    )
                    runs = [
                        compare(
                            frame,
                            settings,
                            sigma,
                            index,
                            length,
                            motion_angle,
                            uneven_lighting=uneven,
                        )
                        for _ in range(3)
                    ]
                    # Check whether T2 detects the grid with these preprocessing settings
                    _, _, _, det_bin, det_scale = process_stages(degraded_full, settings)
                    grid_ok = detect_grid(degraded_full, det_bin, det_scale) is not None
                    ocr_metrics = _evaluate_ocr_effect(
                        degraded_full, ref_grid, settings, bank, word_list, gt_rows
                    )
                    rows.append({
                        "image": str(image_path),
                        "scenario": scenario,
                        "filter": filter_name,
                        "threshold": threshold,
                        "kernel_size": settings.kernel_size,
                        "bilateral_sigma": settings.bilateral_sigma,
                        "noise_sigma": sigma,
                        "motion_length": length,
                        "motion_angle": motion_angle,
                        "uneven_lighting": uneven,
                        "psnr_db": round(runs[0][6], 3) if runs[0][6] is not None else None,
                        "filter_ms_median": round(median(run[5] for run in runs), 3),
                        "processing_ms_median": round(median(run[4] for run in runs), 3),
                        "grid_detected": grid_ok,
                        **ocr_metrics,
                    })

        # Synthetic Motion Blur length sweep (Gaussian + Adaptive)
        for m_len in (1, 5, 9, 13, 17):
            s_sweep = PreprocessSettings(filter_name="gaussian", threshold="adaptive")
            deg_m = _degrade_full(frame, 0, index, m_len, motion_angle, False)
            _, _, _, _, elapsed_ms, filter_ms, psnr = compare(
                frame, s_sweep, 0, index, m_len, motion_angle, uneven_lighting=False
            )
            _, _, _, det_bin, det_scale = process_stages(deg_m, s_sweep)
            det_ok = detect_grid(deg_m, det_bin, det_scale) is not None
            sharp = float(cv2.Laplacian(cv2.cvtColor(deg_m, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            ocr_m = _evaluate_ocr_effect(deg_m, ref_grid, s_sweep, bank, word_list, gt_rows)
            motion_sweep.append({
                "image": image_path.name,
                "motion_length": m_len,
                "motion_angle": motion_angle,
                "psnr_db": round(psnr, 3) if psnr is not None else None,
                "sharpness": round(sharp, 2),
                "grid_detected": det_ok,
                **ocr_m,
            })

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Aggregate concise summary tables for reporting
    filter_summary = {}
    for filt in PreprocessControls.FILTERS:
        subset = [r for r in rows if r["filter"] == filt and r["threshold"] == "adaptive" and r["scenario"] == "noise"]
        psnrs = [r["psnr_db"] for r in subset if r["psnr_db"] is not None]
        ocrs = [r["ocr_accuracy"] for r in subset if r["ocr_accuracy"] is not None]
        filter_summary[filt] = {
            "noise_psnr_db_mean": round(float(np.mean(psnrs)), 2) if psnrs else None,
            "filter_ms_mean": round(float(np.mean([r["filter_ms_median"] for r in subset])), 3) if subset else None,
            "noise_ocr_acc_mean": round(float(np.mean(ocrs)), 4) if ocrs else None,
            "noise_words_found_sum": sum(r["words_found"] or 0 for r in subset),
        }

    uneven_summary = {}
    for thresh in PreprocessControls.THRESHOLDS:
        subset = [r for r in rows if r["scenario"] == "uneven_lighting" and r["threshold"] == thresh]
        ocrs = [r["ocr_accuracy"] for r in subset if r["ocr_accuracy"] is not None]
        det_rate = sum(1 for r in subset if r["grid_detected"]) / float(max(1, len(subset)))
        uneven_summary[thresh] = {
            "grid_detection_rate": round(det_rate, 4),
            "ocr_acc_mean": round(float(np.mean(ocrs)), 4) if ocrs else None,
            "words_found_sum": sum(r["words_found"] or 0 for r in subset),
            "words_total_sum": sum(r["words_total"] for r in subset),
        }

    summary = {
        "num_images": len(images),
        "total_comparisons": len(rows),
        "noise_sigma": noise_sigma,
        "motion_length": motion_length,
        "motion_angle": motion_angle,
        "filter_comparison_on_noise_adaptive": filter_summary,
        "otsu_vs_adaptive_uneven_lighting": uneven_summary,
        "motion_blur_sweep": motion_sweep,
        "visual_comparison": str(output / "otsu_vs_adaptive_uneven.png"),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved {len(rows)} comparisons to {csv_path} and summary to {summary_path}")
    print(f"Filter comparison (noise, adaptive): {filter_summary}")
    print(f"Otsu vs Adaptive (uneven lighting): {uneven_summary}")


def main():
    parser = argparse.ArgumentParser(prog="ar_wordsearch.experiments")
    parser.add_argument("--source", type=Path, default=Path("snapshots"),
                        help="saved image or folder of images")
    parser.add_argument("--output", type=Path, default=Path("results/t1"),
                        help="folder for selected comparison results")
    parser.add_argument("--words", type=Path, default=None,
                        help="words file for OCR/search impact evaluation in batch mode")
    parser.add_argument("--batch", action="store_true",
                        help="measure every image with every filter and threshold")
    parser.add_argument("--noise-sigma", type=int, default=20,
                        help="synthetic noise strength for batch mode")
    parser.add_argument("--motion-length", type=int, default=9,
                        help="odd motion blur length for batch mode")
    parser.add_argument("--motion-angle", type=int, default=0,
                        help="motion blur angle in degrees for batch mode")
    args = parser.parse_args()

    images = load_images(args.source)
    if args.batch:
        if not 0 <= args.noise_sigma <= 50:
            parser.error("--noise-sigma must be between 0 and 50")
        if args.motion_length < 1 or args.motion_length % 2 == 0:
            parser.error("--motion-length must be a positive odd number")
        if not 0 <= args.motion_angle <= 180:
            parser.error("--motion-angle must be between 0 and 180")
        words = _resolve_words(args.words)
        run_batch(images, args.output, args.noise_sigma,
                  args.motion_length, args.motion_angle, words=words)
        return

    controls = PreprocessControls(PreprocessSettings(), include_noise=True)
    index = 0
    loaded_index = None
    frame = None

    try:
        while True:
            if index != loaded_index:
                frame = cv2.imread(str(images[index]))
                if frame is None:
                    raise ValueError(f"Cannot read image: {images[index]}")
                loaded_index = index

            settings = controls.read()
            sigma = controls.noise_sigma()
            motion_length, motion_angle = controls.motion()
            reference, noisy, filtered, binary, elapsed_ms, filter_ms, psnr = compare(
                frame, settings, sigma, index, motion_length, motion_angle
            )
            top = cv2.hconcat((labeled(reference, "Original"),
                               labeled(noisy, f"Noise sigma={sigma}")))
            bottom = cv2.hconcat((labeled(filtered, settings.filter_name),
                                  labeled(binary, settings.threshold)))
            view = cv2.vconcat((top, bottom))
            score = "inf" if psnr is None else f"{psnr:.1f} dB"
            cv2.putText(view, f"{index + 1}/{len(images)}  "
                        f"filter {filter_ms:.1f} ms  total {elapsed_ms:.1f} ms  "
                        f"PSNR {score}", (8, 606),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.47, (0, 255, 0), 1)
            cv2.putText(view, f"Motion length={motion_length} "
                        f"angle={motion_angle}  N next  B back  S save  Q quit",
                        (8, 627), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 255, 0), 1)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key == ord("n"):
                index = min(index + 1, len(images) - 1)
            elif key == ord("b"):
                index = max(index - 1, 0)
            elif key == ord("s"):
                save_result(args.output, images[index], settings, sigma,
                            motion_length, motion_angle, elapsed_ms,
                            filter_ms, psnr, filtered, binary)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
