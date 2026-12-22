"""B1 evaluation suite and printable Arabic sample puzzle generator.

Produces:
  - data/arabic/ (words_ar.txt, example_ar_1.png 10x10 Tahoma, example_ar_2.png 12x12 Calibri, ground_truth.json)
  - results/b1/confusion_matrix_arabic_body_only.csv (28x28)
  - results/b1/confusion_matrix_arabic_twostep.csv (28x28)
  - results/b1/dot_loss_analysis.csv
  - results/b1/body_dots_separation.png (blue body / red dots diagram like PDF p.7)
  - results/b1/ar_example_ar_1.png, results/b1/ar_example_ar_2.png
  - results/b1/summary.json, results/b1/metrics.csv
"""

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .ar_overlay import AROverlayCache, draw_status_bar, project_ar_overlay
from .arabic_ocr import (
    ARABIC_LETTER_SIGNATURES,
    ArabicTemplateBank,
    classify_arabic_cell_detailed,
    read_arabic_grid_detailed,
    segment_arabic_cell,
    visualize_body_and_dots,
)
from .arabic_render import (
    ARABIC_ALPHABET,
    draw_pil_text_bgr,
    generate_arabic_puzzle_image,
    normalize_arabic_word,
    shape_arabic_rtl,
)
from .grid import detect_grid
from .preprocess import preprocess
from .search import load_words, solve_grid_with_orientation
from .tracking import TrackerState, detect_grid_robust

AR_RAW_WORDS = [
    "كاميرا",
    "صورة",
    "شبكة",
    "حروف",
    "رؤية",
    "بحث",
    "تتبع",
    "نقطة",
    "روبوت",  # absent word (must be rejected)
]

_PLACEMENTS_10X10 = [
    ("كاميرا", (1, 8), (0, -1)),   # RTL horizontal
    ("صوره",   (3, 1), (0, 1)),    # LTR horizontal
    ("شبكه",   (2, 9), (1, 0)),    # vertical down
    ("حروف",   (8, 0), (-1, 0)),   # vertical up
    ("رويه",   (5, 8), (1, -1)),   # diagonal SW (RTL down)
    ("بحث",    (4, 2), (1, 1)),    # diagonal SE
    ("تتبع",   (9, 4), (0, -1)),   # RTL horizontal bottom
    ("نقطه",   (9, 9), (-1, -1)),  # diagonal NW
]

_PLACEMENTS_12X12 = [
    ("كاميرا", (1, 10), (0, -1)),   # RTL horizontal
    ("صوره",   (3, 2),  (0, 1)),    # LTR horizontal
    ("شبكه",   (1, 0),  (1, 0)),    # vertical down
    ("حروف",   (10, 11), (-1, 0)),  # vertical up
    ("رويه",   (4, 9),  (1, -1)),   # diagonal SW
    ("بحث",    (5, 3),  (1, 1)),    # diagonal SE
    ("تتبع",   (10, 6), (0, -1)),   # RTL horizontal
    ("نقطه",   (9, 9),  (-1, -1)),  # diagonal NW
]

AR_TO_IDX = {ch: i for i, ch in enumerate(ARABIC_ALPHABET)}


def _build_grid(rows: int, cols: int, placements: list[tuple[str, tuple[int, int], tuple[int, int]]], seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    grid = [["" for _ in range(cols)] for _ in range(rows)]
    for raw_word, (r0, c0), (dr, dc) in placements:
        word = normalize_arabic_word(raw_word)
        for i, ch in enumerate(word):
            r = r0 + i * dr
            c = c0 + i * dc
            if grid[r][c] not in ("", ch):
                raise ValueError(f"Placement conflict for {word} at {(r, c)}: {grid[r][c]} != {ch}")
            grid[r][c] = ch

    # Fill empty cells deterministically with balanced coverage of all 28 Arabic letters
    pool = list(ARABIC_ALPHABET)
    for r in range(rows):
        for c in range(cols):
            if not grid[r][c]:
                # Avoid accidentally creating the absent word روبوت
                grid[r][c] = pool[int(rng.integers(0, len(pool)))]
    # Quick safety check: replace any accidental first letter of absent word sequence
    absent = normalize_arabic_word("روبوت")
    for r in range(rows):
        for c in range(cols):
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    er, ec = r + dr * (len(absent) - 1), c + dc * (len(absent) - 1)
                    if 0 <= er < rows and 0 <= ec < cols:
                        word_found = "".join(grid[r + i * dr][c + i * dc] for i in range(len(absent)))
                        if word_found == absent:
                            grid[r][c] = "ع"
    return ["".join(row) for row in grid]


def ensure_arabic_dataset(ar_dir: Path, force: bool = False) -> dict[str, list[str]]:
    """Create printable Arabic Word Search sheets and ground_truth.json in data/arabic/."""
    ar_dir.mkdir(parents=True, exist_ok=True)
    gt_path = ar_dir / "ground_truth.json"
    words_path = ar_dir / "words_ar.txt"
    ex1_path = ar_dir / "example_ar_1.png"
    ex2_path = ar_dir / "example_ar_2.png"

    if not force and gt_path.is_file() and words_path.is_file() and ex1_path.is_file() and ex2_path.is_file():
        return json.loads(gt_path.read_text(encoding="utf-8"))

    words_path.write_text("\n".join(AR_RAW_WORDS) + "\n", encoding="utf-8")

    gt1 = _build_grid(10, 10, _PLACEMENTS_10X10, seed=101)
    gt2 = _build_grid(12, 12, _PLACEMENTS_12X12, seed=202)

    img1 = generate_arabic_puzzle_image(
        gt1,
        AR_RAW_WORDS,
        title="لعبة البحث عن الكلمات",
        font_path=Path(r"C:\Windows\Fonts\tahoma.ttf"),
        cell_px=72,
        border_thickness=5,
        paper_margin=0,
    )
    img2 = generate_arabic_puzzle_image(
        gt2,
        AR_RAW_WORDS,
        title="البحث عن الكلمات العربية",
        font_path=Path(r"C:\Windows\Fonts\calibri.ttf"),
        cell_px=72,
        border_thickness=5,
        paper_margin=80,  # tests ignoring outer paper margin
    )

    cv2.imwrite(str(ex1_path), img1)
    cv2.imwrite(str(ex2_path), img2)
    gt = {
        "example_ar_1.png": gt1,
        "example_ar_2.png": gt2,
    }
    gt_path.write_text(json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
    return gt


def _save_confusion_csv(matrix: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + list(ARABIC_ALPHABET))
        for i, ch in enumerate(ARABIC_ALPHABET):
            writer.writerow([ch] + [int(v) for v in matrix[i]])


def _render_single_glyph_cell(ch: str, font_path: str, cell_px: int = 64) -> np.ndarray:
    canvas = Image.new("L", (cell_px, cell_px), 255)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(font_path, int(round(cell_px * 0.56)))
    bbox = draw.textbbox((0, 0), ch, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(
        ((cell_px - tw) // 2 - bbox[0], (cell_px - th) // 2 - bbox[1]),
        ch,
        fill=0,
        font=font,
    )
    gray = np.asarray(canvas, dtype=np.uint8)
    _, binary = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY_INV)
    return binary


def _save_body_dots_diagram(out_path: Path) -> None:
    """Create a PDF Page 7 style visualization: blue body + red dots + detected count/pos."""
    sample_letters = list("بتثنيجحخفقسشصضطظعغك")
    font_path = r"C:\Windows\Fonts\tahoma.ttf"
    tile_w, tile_h = 112, 146
    cols = 5
    rows = (len(sample_letters) + cols - 1) // cols
    sheet = np.full((rows * tile_h + 44, cols * tile_w, 3), 248, dtype=np.uint8)
    draw_pil_text_bgr(
        sheet,
        "فصل جسم الحرف عن النقاط",
        (sheet.shape[1] // 2, 16),
        (20, 20, 20),
        font_size=16,
        bold=True,
        anchor_center=True,
    )
    cv2.putText(
        sheet,
        "Connected Components: Blue = Body, Red = Dots",
        (sheet.shape[1] // 2 - 175, 40),
        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 80, 80), 1, cv2.LINE_AA
    )

    for idx, ch in enumerate(sample_letters):
        r = idx // cols
        c = idx % cols
        x0 = c * tile_w
        y0 = 44 + r * tile_h
        cv2.rectangle(sheet, (x0 + 4, y0 + 4), (x0 + tile_w - 4, y0 + tile_h - 4), (210, 210, 210), 1)
        cell_bin = _render_single_glyph_cell(ch, font_path, cell_px=84)
        seg = segment_arabic_cell(cell_bin, patch_size=32, crop_margin_ratio=0.04)
        vis = visualize_body_and_dots(cell_bin)
        vh, vw = vis.shape[:2]
        px = x0 + (tile_w - vw) // 2
        py = y0 + 12
        sheet[py:py + vh, px:px + vw] = vis
        total_dots = seg.dots_above + seg.dots_below
        caption = f"{total_dots} {seg.dot_position}"
        cv2.putText(
            sheet, caption, (x0 + 14, y0 + tile_h - 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA
        )
        draw_pil_text_bgr(sheet, ch, (x0 + 12, y0 + 8), (60, 60, 60), font_size=16)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)


def _evaluate_confusion(
    ar_dir: Path,
    gt_map: dict[str, list[str]],
    bank: ArabicTemplateBank,
    output_dir: Path,
) -> dict:
    """Evaluate 28x28 Arabic confusion matrix (body-only vs two-step) across puzzles + 4 fonts."""
    cm_body = np.zeros((28, 28), dtype=np.int32)
    cm_two = np.zeros((28, 28), dtype=np.int32)
    total = 0
    correct_body = 0
    correct_two = 0
    top3_two = 0
    dot_exact = 0
    confused_pairs: Counter[tuple[str, str]] = Counter()
    errors = []

    def _record(source: str, r: int, c: int, true_ch: str, pred, seg):
        nonlocal total, correct_body, correct_two, top3_two, dot_exact
        total += 1
        ti = AR_TO_IDX[true_ch]
        body_pred = pred.raw_candidates[0][0]
        if body_pred in AR_TO_IDX:
            cm_body[ti, AR_TO_IDX[body_pred]] += 1
        if body_pred == true_ch:
            correct_body += 1

        if pred.letter in AR_TO_IDX:
            cm_two[ti, AR_TO_IDX[pred.letter]] += 1
        if pred.letter == true_ch:
            correct_two += 1
        else:
            confused_pairs[(true_ch, pred.letter)] += 1
            _, ea, eb = ARABIC_LETTER_SIGNATURES[true_ch]
            errors.append({
                "source": source,
                "row": r,
                "col": c,
                "true": true_ch,
                "pred": pred.letter,
                "obs_dots": [seg.dots_above, seg.dots_below],
                "exp_dots": [ea, eb],
                "confidence": round(pred.confidence, 4),
                "top3": [(ch, round(sc, 3)) for ch, sc in pred.candidates],
            })
        if true_ch in [ch for ch, _ in pred.candidates]:
            top3_two += 1
        _, exp_a, exp_b = ARABIC_LETTER_SIGNATURES[true_ch]
        if (seg.dots_above, seg.dots_below) == (exp_a, exp_b):
            dot_exact += 1

    # 1. Both printable puzzles
    for fname, gt_rows in gt_map.items():
        img = cv2.imread(str(ar_dir / fname))
        assert img is not None
        _, binary, scale = preprocess(img)
        grid = detect_grid_robust(img, binary, scale, use_illumination_norm=True)
        assert grid is not None, f"T2 failed to detect Arabic grid {fname}"
        read_res, segs = read_arabic_grid_detailed(
            grid.warped_binary, grid.rows, grid.cols, bank, use_secondary_features=True
        )
        for r in range(grid.rows):
            for c in range(grid.cols):
                _record(fname, r, c, gt_rows[r][c], read_res.cells[r][c], segs[r][c])

    # 2. Multi-font 28-letter isolated benchmark across 4 Windows Arabic fonts
    bench_fonts = (
        ("tahoma", r"C:\Windows\Fonts\tahoma.ttf"),
        ("segoeui", r"C:\Windows\Fonts\segoeui.ttf"),
        ("calibri", r"C:\Windows\Fonts\calibri.ttf"),
        ("simpo", r"C:\Windows\Fonts\simpo.ttf"),
    )
    for fname, fpath in bench_fonts:
        for idx, ch in enumerate(ARABIC_ALPHABET):
            cell_bin = _render_single_glyph_cell(ch, fpath, cell_px=64)
            pred, seg = classify_arabic_cell_detailed(
                cell_bin, 0, idx, bank, use_secondary_features=True
            )
            _record(f"font:{fname}", 0, idx, ch, pred, seg)

    _save_confusion_csv(cm_body, output_dir / "confusion_matrix_arabic_body_only.csv")
    _save_confusion_csv(cm_two, output_dir / "confusion_matrix_arabic_twostep.csv")

    return {
        "total_cells": total,
        "body_only_correct": correct_body,
        "body_only_accuracy": round(correct_body / float(max(1, total)), 4),
        "twostep_correct": correct_two,
        "twostep_accuracy": round(correct_two / float(max(1, total)), 4),
        "twostep_top3_recall": round(top3_two / float(max(1, total)), 4),
        "dot_count_pos_exact_accuracy": round(dot_exact / float(max(1, total)), 4),
        "top_confused_pairs": [
            {"true": a, "pred": b, "count": cnt}
            for (a, b), cnt in confused_pairs.most_common(12)
        ],
        "error_samples": errors[:20],
    }


def _evaluate_cell_size_and_dot_loss(
    ex1_img: np.ndarray,
    gt1: list[str],
    words: list[str],
    bank: ArabicTemplateBank,
    output_dir: Path,
) -> dict:
    """Measure min Arabic cell size and honest dot-loss error breakdown under blur & low res."""
    _, b0, s0 = preprocess(ex1_img)
    g0 = detect_grid(ex1_img, b0, s0)
    assert g0 is not None
    base_cell_px = float(np.linalg.norm(g0.corners[1] - g0.corners[0])) / float(g0.cols)

    size_sweep = []
    min_dot_cell_px = None
    dot_loss_rows = []

    for target_px in (48, 40, 32, 26, 22, 18, 15, 12):
        factor = target_px / base_cell_px
        scaled = cv2.resize(
            ex1_img,
            (max(80, int(round(ex1_img.shape[1] * factor))), max(80, int(round(ex1_img.shape[0] * factor)))),
            interpolation=cv2.INTER_AREA if factor < 1.0 else cv2.INTER_LINEAR,
        )
        # Warp using scaled reference homography so low-res OCR & dots are measured cleanly even if border fades
        _, b, s = preprocess(scaled)
        det = detect_grid_robust(scaled, b, s, use_illumination_norm=True)
        detected = det is not None and (det.rows, det.cols) == (10, 10)
        if detected:
            wb = det.warped_binary
            sol = solve_grid_with_orientation(det, words, bank, use_secondary_features=True)
            words_found = sol.found_count
        else:
            S_mat = np.diag([factor, factor, 1.0])
            w_w, w_h = 10 * target_px, 10 * target_px
            H_scaled = np.diag([target_px / 48.0, target_px / 48.0, 1.0]) @ g0.homography @ np.linalg.inv(S_mat)
            warped = cv2.warpPerspective(scaled, H_scaled, (w_w, w_h), flags=cv2.INTER_LINEAR)
            wb = cv2.adaptiveThreshold(
                cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 10
            )
            words_found = 0

        res, segs = read_arabic_grid_detailed(wb, 10, 10, bank, use_secondary_features=True)
        letter_ok = 0
        dot_ok = 0
        dot_loss_errs = 0
        dot_merge_errs = 0
        body_errs = 0
        for r in range(10):
            for c in range(10):
                true_ch = gt1[r][c]
                pred = res.cells[r][c]
                seg = segs[r][c]
                groups, ea, eb = ARABIC_LETTER_SIGNATURES[true_ch]
                obs_tot = seg.dots_above + seg.dots_below
                exp_tot = ea + eb
                if (seg.dots_above, seg.dots_below) == (ea, eb):
                    dot_ok += 1
                if pred.letter == true_ch:
                    letter_ok += 1
                else:
                    if obs_tot < exp_tot:
                        dot_loss_errs += 1
                    elif obs_tot > exp_tot:
                        dot_merge_errs += 1
                    else:
                        body_errs += 1

        row = {
            "condition": "cell_size_px",
            "value": target_px,
            "grid_detected": detected,
            "dot_accuracy": round(dot_ok / 100.0, 4),
            "letter_accuracy": round(letter_ok / 100.0, 4),
            "words_found": words_found,
            "dot_loss_errors": dot_loss_errs,
            "dot_merge_errors": dot_merge_errs,
            "body_confusion_errors": body_errs,
        }
        size_sweep.append(row)
        dot_loss_rows.append(row)
        if dot_ok >= 90 and letter_ok >= 90:
            min_dot_cell_px = target_px

    # Gaussian blur dot-loss sweep on example_ar_1.png
    blur_sweep = []
    for sigma in (0.0, 0.8, 1.2, 1.6, 2.0):
        img_b = ex1_img if sigma == 0.0 else cv2.GaussianBlur(ex1_img, (0, 0), sigma)
        _, b, s = preprocess(img_b)
        det = detect_grid_robust(img_b, b, s, use_illumination_norm=True)
        assert det is not None
        res, segs = read_arabic_grid_detailed(det.warped_binary, 10, 10, bank, use_secondary_features=True)
        sol = solve_grid_with_orientation(det, words, bank, use_secondary_features=True)
        letter_ok = 0
        dot_ok = 0
        dot_loss_errs = 0
        dot_merge_errs = 0
        body_errs = 0
        for r in range(10):
            for c in range(10):
                true_ch = gt1[r][c]
                pred = res.cells[r][c]
                seg = segs[r][c]
                _, ea, eb = ARABIC_LETTER_SIGNATURES[true_ch]
                if (seg.dots_above, seg.dots_below) == (ea, eb):
                    dot_ok += 1
                if pred.letter == true_ch:
                    letter_ok += 1
                else:
                    if (seg.dots_above + seg.dots_below) < (ea + eb):
                        dot_loss_errs += 1
                    elif (seg.dots_above + seg.dots_below) > (ea + eb):
                        dot_merge_errs += 1
                    else:
                        body_errs += 1

        row = {
            "condition": "gaussian_blur_sigma",
            "value": sigma,
            "grid_detected": True,
            "dot_accuracy": round(dot_ok / 100.0, 4),
            "letter_accuracy": round(letter_ok / 100.0, 4),
            "words_found": sol.found_count,
            "dot_loss_errors": dot_loss_errs,
            "dot_merge_errors": dot_merge_errs,
            "body_confusion_errors": body_errs,
        }
        blur_sweep.append(row)
        dot_loss_rows.append(row)

    with (output_dir / "dot_loss_analysis.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=dot_loss_rows[0].keys())
        writer.writeheader()
        writer.writerows(dot_loss_rows)

    return {
        "min_readable_cell_px_for_dots": min_dot_cell_px,
        "cell_size_sweep": size_sweep,
        "blur_sweep": blur_sweep,
    }


def _evaluate_rotations_and_render(
    ar_dir: Path,
    gt_map: dict[str, list[str]],
    words: list[str],
    bank: ArabicTemplateBank,
    output_dir: Path,
) -> dict:
    """Verify 4-rotation orientation + 8-direction RTL search and save AR solution visuals."""
    cache = AROverlayCache()
    results = {}
    rot_specs = (
        (0, None),
        (90, cv2.ROTATE_90_CLOCKWISE),
        (180, cv2.ROTATE_180),
        (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
    )
    absent = normalize_arabic_word("روبوت")

    for fname in gt_map:
        img = cv2.imread(str(ar_dir / fname))
        assert img is not None
        rot_checks = []
        for deg, code in rot_specs:
            rot_img = img if code is None else cv2.rotate(img, code)
            _, binary, scale = preprocess(rot_img)
            grid = detect_grid_robust(rot_img, binary, scale, use_illumination_norm=True)
            if grid is None:
                rot_checks.append({"input_rotation": deg, "detected": False})
                continue
            t0 = time.perf_counter()
            sol = solve_grid_with_orientation(grid, words, bank, use_secondary_features=True)
            solve_ms = (time.perf_counter() - t0) * 1000.0
            rot_checks.append({
                "input_rotation": deg,
                "chosen_rotation": sol.rotation_deg,
                "exact_count": sol.exact_count,
                "found_count": sol.found_count,
                "total_words": len(words),
                "absent_rejected": sol.outcomes.get(absent).status == "not_found" if absent in sol.outcomes else None,
                "solve_ms": round(solve_ms, 2),
                "statuses": {w: o.status for w, o in sol.outcomes.items()},
            })
            if deg == 0:
                ov_bgr, ov_alpha, cmap = cache.get_overlay(
                    grid.rows, grid.cols, grid.cell_size, words, sol.unrotated_outcomes
                )
                proj = project_ar_overlay(rot_img, ov_bgr, ov_alpha, grid.inverse_homography, grid.corners)
                out_img = draw_status_bar(proj, words, sol.outcomes, cmap, TrackerState.TRACK, 60.0)
                cv2.imwrite(str(output_dir / f"ar_{Path(fname).stem}.png"), out_img)
        results[fname] = rot_checks
    return results


def run_evaluation(
    ar_dir: Path,
    output_dir: Path,
    regenerate: bool = False,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_map = ensure_arabic_dataset(ar_dir, force=regenerate)
    words = load_words(ar_dir / "words_ar.txt", lang="ar")
    bank = ArabicTemplateBank()

    _save_body_dots_diagram(output_dir / "body_dots_separation.png")
    conf_metrics = _evaluate_confusion(ar_dir, gt_map, bank, output_dir)
    ex1 = cv2.imread(str(ar_dir / "example_ar_1.png"))
    assert ex1 is not None
    dot_metrics = _evaluate_cell_size_and_dot_loss(
        ex1, gt_map["example_ar_1.png"], words, bank, output_dir
    )
    rot_metrics = _evaluate_rotations_and_render(ar_dir, gt_map, words, bank, output_dir)

    # Pull English comparison metrics from results/t3/summary.json if available
    english_ref = None
    t3_summary = Path("results/t3/summary.json")
    if t3_summary.is_file():
        t3_data = json.loads(t3_summary.read_text(encoding="utf-8"))
        english_ref = {
            "clean_raw_accuracy": t3_data["clean_raw"]["accuracy"],
            "clean_enhanced_accuracy": t3_data["clean_enhanced"]["accuracy"],
            "clean_top3_recall": t3_data["clean_enhanced"]["top3_recall"],
            "degraded_enhanced_accuracy": t3_data["degraded_enhanced"]["accuracy"],
        }

    summary = {
        "arabic_confusion": conf_metrics,
        "english_comparison": english_ref,
        "min_cell_and_dot_loss": dot_metrics,
        "rotation_word_search": rot_metrics,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rows = [
        {"metric": "arabic_total_cells", "value": conf_metrics["total_cells"]},
        {"metric": "arabic_body_only_acc", "value": conf_metrics["body_only_accuracy"]},
        {"metric": "arabic_twostep_acc", "value": conf_metrics["twostep_accuracy"]},
        {"metric": "arabic_twostep_top3", "value": conf_metrics["twostep_top3_recall"]},
        {"metric": "arabic_dot_exact_acc", "value": conf_metrics["dot_count_pos_exact_accuracy"]},
        {"metric": "min_readable_cell_px_for_dots", "value": dot_metrics["min_readable_cell_px_for_dots"]},
    ]
    if english_ref:
        rows.append({"metric": "english_clean_enhanced_acc", "value": english_ref["clean_enhanced_accuracy"]})
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(prog="ar_wordsearch.eval_b1")
    parser.add_argument("--data", type=Path, default=Path("data/arabic"))
    parser.add_argument("--output", type=Path, default=Path("results/b1"))
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()

    s = run_evaluation(args.data, args.output, regenerate=args.regenerate)
    ac = s["arabic_confusion"]
    dm = s["min_cell_and_dot_loss"]
    print(
        f"Arabic 28-letter OCR ({ac['total_cells']} cells): "
        f"body_only={ac['body_only_accuracy']*100:.2f}% -> "
        f"two_step={ac['twostep_accuracy']*100:.2f}% "
        f"(top3={ac['twostep_top3_recall']*100:.2f}%, "
        f"dot_exact={ac['dot_count_pos_exact_accuracy']*100:.2f}%)"
    )
    print(f"Top confused pairs: {ac['top_confused_pairs'][:8]}")
    print(f"Min cell size for reliable dots: {dm['min_readable_cell_px_for_dots']} px")
    if s["english_comparison"]:
        print(f"English T3 reference: {s['english_comparison']}")
    for fname, checks in s["rotation_word_search"].items():
        for chk in checks:
            print(
                f"  {fname} rot={chk['input_rotation']:3d} -> chosen={chk.get('chosen_rotation')} "
                f"exact={chk.get('exact_count')} found={chk.get('found_count')}/{chk.get('total_words')} "
                f"absent_rejected={chk.get('absent_rejected')} ({chk.get('solve_ms')}ms)"
            )
    print(f"Saved B1 evaluation outputs to {args.output}")


if __name__ == "__main__":
    main()
