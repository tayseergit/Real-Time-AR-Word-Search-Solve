"""T3 evaluation tool: confusion matrices (raw vs secondary features), error analysis,
4-rotation orientation & word search verification, and timing benchmarks."""

import argparse
import csv
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .grid import detect_grid
from .ocr import ALPHABET, TemplateBank, read_grid
from .preprocess import preprocess
from .search import load_words, solve_grid_with_orientation
from .source import IMAGE_EXTENSIONS

GROUND_TRUTH: dict[str, list[str]] = {
    "example_1.png": [
        "ELSBKQGBCN",
        "NGCHCERNBS",
        "DHDUUSRBSS",
        "MBHEBRMNEJ",
        "CAMERAROEN",
        "PERDTESIJL",
        "IRVRTFDSSS",
        "XUILGLDIRW",
        "EXICSBTVGP",
        "LFVRRENROC",
    ],
    "example_2.jpg": [
        "MQLEXVGIOCAH",
        "TOADICWPNOAQ",
        "UXNSCLYBGRZB",
        "SLIVFATGXNLS",
        "YOLSJVMKSECP",
        "NFWPSEZEORVU",
        "FFZFRKGVRXQL",
        "GLEXIPSDIADE",
        "CDNBSISREISN",
        "KDLJRJTYORGR",
        "IEDTZADWZPHE",
        "KREXMFILTERK",
    ],
}

LETTER_TO_IDX = {ch: i for i, ch in enumerate(ALPHABET)}


def _save_confusion_csv(matrix: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true\\pred"] + list(ALPHABET))
        for i, ch in enumerate(ALPHABET):
            writer.writerow([ch] + [int(v) for v in matrix[i]])


def _evaluate_dataset(
    samples: list[tuple[str, np.ndarray, list[str]]],
    bank: TemplateBank,
    use_secondary_features: bool,
) -> dict:
    cm = np.zeros((26, 26), dtype=np.int32)
    total = 0
    correct = 0
    top3_hits = 0
    errors: list[dict] = []
    confused_pairs: Counter[tuple[str, str]] = Counter()
    per_image: dict[str, dict] = {}
    read_times_ms: list[float] = []

    for name, img, gt_rows in samples:
        _, binary, scale = preprocess(img)
        grid = detect_grid(img, binary, scale)
        if grid is None:
            raise RuntimeError(f"T2 failed to detect grid on {name}")
        if (grid.rows, grid.cols) != (len(gt_rows), len(gt_rows[0])):
            raise RuntimeError(
                f"Grid size mismatch on {name}: got {(grid.rows, grid.cols)}, "
                f"expected {(len(gt_rows), len(gt_rows[0]))}"
            )

        t0 = time.perf_counter()
        result = read_grid(
            grid.warped_binary,
            grid.rows,
            grid.cols,
            bank,
            use_secondary_features=use_secondary_features,
        )
        read_ms = (time.perf_counter() - t0) * 1000.0
        read_times_ms.append(read_ms)

        img_total = 0
        img_correct = 0
        img_top3 = 0
        for r in range(grid.rows):
            for c in range(grid.cols):
                true_ch = gt_rows[r][c]
                pred = result.cells[r][c]
                pred_ch = pred.letter
                total += 1
                img_total += 1

                if true_ch in LETTER_TO_IDX and pred_ch in LETTER_TO_IDX:
                    cm[LETTER_TO_IDX[true_ch], LETTER_TO_IDX[pred_ch]] += 1

                top3_letters = [ch for ch, _ in pred.candidates]
                if true_ch in top3_letters:
                    top3_hits += 1
                    img_top3 += 1

                if pred_ch == true_ch:
                    correct += 1
                    img_correct += 1
                else:
                    confused_pairs[(true_ch, pred_ch)] += 1
                    errors.append({
                        "image": name,
                        "row": r,
                        "col": c,
                        "true": true_ch,
                        "predicted": pred_ch,
                        "confidence": round(pred.confidence, 4),
                        "margin": round(pred.margin, 4),
                        "top3": [(ch, round(sc, 4)) for ch, sc in pred.candidates],
                        "raw_top3": [(ch, round(sc, 4)) for ch, sc in pred.raw_candidates],
                        "true_in_top3": true_ch in top3_letters,
                        "features": asdict(pred.features),
                    })

        per_image[name] = {
            "cells": img_total,
            "correct": img_correct,
            "accuracy": round(img_correct / max(1, img_total), 4),
            "top3_recall": round(img_top3 / max(1, img_total), 4),
            "read_ms": round(read_ms, 2),
        }

    return {
        "confusion_matrix": cm,
        "total_cells": total,
        "correct_cells": correct,
        "accuracy": round(correct / max(1, total), 4),
        "top3_recall": round(top3_hits / max(1, total), 4),
        "mean_read_ms": round(float(np.mean(read_times_ms)), 2) if read_times_ms else 0.0,
        "per_image": per_image,
        "top_confused_pairs": [
            {"true": pair[0], "predicted": pair[1], "count": count}
            for pair, count in confused_pairs.most_common(10)
        ],
        "errors": errors,
    }


def _make_degraded_sample(img: np.ndarray) -> np.ndarray:
    """Create a realistic mildly noisy + blurred camera-like sample for error analysis."""
    rng = np.random.default_rng(7)
    blurred = cv2.GaussianBlur(img, (5, 5), 1.4)
    noise = rng.normal(0.0, 14.0, size=blurred.shape).astype(np.float32)
    return np.clip(blurred.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def run_evaluation(data_dir: Path, words_path: Path, output_dir: Path) -> dict:
    bank = TemplateBank()
    words = load_words(words_path)

    clean_samples: list[tuple[str, np.ndarray, list[str]]] = []
    for filename, gt in GROUND_TRUTH.items():
        img = cv2.imread(str(data_dir / filename))
        if img is None:
            raise FileNotFoundError(f"Missing sample image: {data_dir / filename}")
        clean_samples.append((filename, img, gt))

    # Also evaluate a degraded copy of example_2 so error analysis covers realistic noise/blur
    ex2_img = clean_samples[1][1]
    degraded_samples = [
        ("example_2_degraded.jpg", _make_degraded_sample(ex2_img), GROUND_TRUTH["example_2.jpg"])
    ]

    raw_clean = _evaluate_dataset(clean_samples, bank, use_secondary_features=False)
    enh_clean = _evaluate_dataset(clean_samples, bank, use_secondary_features=True)

    raw_deg = _evaluate_dataset(degraded_samples, bank, use_secondary_features=False)
    enh_deg = _evaluate_dataset(degraded_samples, bank, use_secondary_features=True)

    _save_confusion_csv(raw_clean["confusion_matrix"], output_dir / "confusion_matrix_raw.csv")
    _save_confusion_csv(enh_clean["confusion_matrix"], output_dir / "confusion_matrix_enhanced.csv")

    # 4-rotation orientation + word search check on both clean examples
    rotation_checks: dict[str, list[dict]] = {}
    rot_specs = (
        (0, None),
        (90, cv2.ROTATE_90_CLOCKWISE),
        (180, cv2.ROTATE_180),
        (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
    )
    for filename, img, _ in clean_samples:
        checks = []
        for deg, code in rot_specs:
            rot_img = img if code is None else cv2.rotate(img, code)
            _, binary, scale = preprocess(rot_img)
            grid = detect_grid(rot_img, binary, scale)
            if grid is None:
                checks.append({"input_rotation": deg, "detected": False})
                continue
            t0 = time.perf_counter()
            sol = solve_grid_with_orientation(grid, words, bank, use_secondary_features=True)
            solve_ms = (time.perf_counter() - t0) * 1000.0
            checks.append({
                "input_rotation": deg,
                "chosen_rotation": sol.rotation_deg,
                "exact_count": sol.exact_count,
                "found_count": sol.found_count,
                "robot_status": sol.outcomes.get("ROBOT").status if "ROBOT" in sol.outcomes else "n/a",
                "solve_ms": round(solve_ms, 2),
                "statuses": {w: o.status for w, o in sol.outcomes.items()},
            })
        rotation_checks[filename] = checks

    # Combine error cases (>= 5 cases for report analysis)
    analyzed_errors = (
        raw_clean["errors"]
        + enh_clean["errors"]
        + raw_deg["errors"]
        + enh_deg["errors"]
    )
    # Deduplicate by (image, row, col, predicted) preserving order
    unique_errors: list[dict] = []
    seen_err = set()
    for err in analyzed_errors:
        key = (err["image"], err["row"], err["col"], err["predicted"])
        if key not in seen_err:
            seen_err.add(key)
            unique_errors.append(err)

    summary = {
        "clean_raw": {k: v for k, v in raw_clean.items() if k != "confusion_matrix"},
        "clean_enhanced": {k: v for k, v in enh_clean.items() if k != "confusion_matrix"},
        "degraded_raw": {k: v for k, v in raw_deg.items() if k != "confusion_matrix"},
        "degraded_enhanced": {k: v for k, v in enh_deg.items() if k != "confusion_matrix"},
        "rotation_word_search": rotation_checks,
        "error_analysis_count": len(unique_errors),
        "error_analysis_samples": unique_errors[:15],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def evaluate_snapshots(snapshots_dir: Path, words_path: Path, output_dir: Path) -> dict:
    """Evaluate grid detection, orientation, and word search on live camera snapshots."""
    if not snapshots_dir.is_dir():
        raise FileNotFoundError(f"Snapshots folder not found: {snapshots_dir}")
    paths = sorted(
        p for p in snapshots_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS and not p.stem.endswith("_binary")
    )
    if not paths:
        raise ValueError(f"No snapshot images found in {snapshots_dir}")

    bank = TemplateBank()
    words = load_words(words_path)
    gt_by_dims = {(len(rows), len(rows[0])): rows for rows in GROUND_TRUTH.values()}

    items = []
    detected_count = 0
    for path in paths:
        img = cv2.imread(str(path))
        if img is None:
            continue
        _, binary, scale = preprocess(img)
        grid = detect_grid(img, binary, scale)
        if grid is None:
            items.append({"image": path.name, "detected": False})
            continue
        detected_count += 1
        t0 = time.perf_counter()
        sol = solve_grid_with_orientation(grid, words, bank, use_secondary_features=True)
        solve_ms = (time.perf_counter() - t0) * 1000.0

        ocr_acc = None
        gt = gt_by_dims.get((sol.rows, sol.cols))
        if gt is not None:
            total = sol.rows * sol.cols
            correct = sum(
                1
                for r in range(sol.rows)
                for c in range(sol.cols)
                if sol.grid_read.cells[r][c].letter == gt[r][c]
            )
            ocr_acc = round(correct / float(max(1, total)), 4)

        items.append({
            "image": path.name,
            "detected": True,
            "dims": [grid.rows, grid.cols],
            "rotation_deg": sol.rotation_deg,
            "found_count": sol.found_count,
            "exact_count": sol.exact_count,
            "total_words": len(words),
            "mean_confidence": round(sol.grid_read.mean_confidence, 4),
            "ocr_accuracy_if_known_puzzle": ocr_acc,
            "solve_ms": round(solve_ms, 2),
            "statuses": {w: o.status for w, o in sol.outcomes.items()},
        })

    result = {
        "snapshots_dir": str(snapshots_dir),
        "total_images": len(paths),
        "detected_count": detected_count,
        "detection_rate": round(detected_count / float(max(1, len(paths))), 4),
        "items": items,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "snapshots_eval.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(prog="ar_wordsearch.eval_t3")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--words", type=Path, default=Path("data/words.txt"))
    parser.add_argument("--snapshots", type=Path, default=None,
                        help="evaluate live camera snapshots folder and write snapshots_eval.json")
    parser.add_argument("--output", type=Path, default=Path("results/t3"))
    args = parser.parse_args()

    if args.snapshots is not None:
        snap_res = evaluate_snapshots(args.snapshots, args.words, args.output)
        print(
            f"Snapshots T3: detected={snap_res['detected_count']}/{snap_res['total_images']} "
            f"({snap_res['detection_rate']*100:.1f}%) -> {args.output / 'snapshots_eval.json'}"
        )
        return

    summary = run_evaluation(args.data, args.words, args.output)
    cr = summary["clean_raw"]
    ce = summary["clean_enhanced"]
    dr = summary["degraded_raw"]
    de = summary["degraded_enhanced"]
    print(f"Clean Raw:      {cr['correct_cells']}/{cr['total_cells']} ({cr['accuracy']*100:.2f}%), top3={cr['top3_recall']*100:.2f}%, read={cr['mean_read_ms']:.1f}ms")
    print(f"Clean Enhanced: {ce['correct_cells']}/{ce['total_cells']} ({ce['accuracy']*100:.2f}%), top3={ce['top3_recall']*100:.2f}%, read={ce['mean_read_ms']:.1f}ms")
    print(f"Degraded Raw:      {dr['correct_cells']}/{dr['total_cells']} ({dr['accuracy']*100:.2f}%), top3={dr['top3_recall']*100:.2f}%")
    print(f"Degraded Enhanced: {de['correct_cells']}/{de['total_cells']} ({de['accuracy']*100:.2f}%), top3={de['top3_recall']*100:.2f}%")
    print(f"Clean raw errors ({len(cr['errors'])}): {[(e['image'], e['row'], e['col'], e['true'], '->', e['predicted']) for e in cr['errors']]}")
    print(f"Clean enh errors ({len(ce['errors'])}): {[(e['image'], e['row'], e['col'], e['true'], '->', e['predicted']) for e in ce['errors']]}")
    for fname, checks in summary["rotation_word_search"].items():
        for chk in checks:
            print(f"  {fname} rot={chk['input_rotation']:3d} -> chosen={chk.get('chosen_rotation')} exact={chk.get('exact_count')} found={chk.get('found_count')} ROBOT={chk.get('robot_status')} ({chk.get('solve_ms')}ms)")
    print(f"Saved T3 evaluation outputs to {args.output}")


if __name__ == "__main__":
    main()
