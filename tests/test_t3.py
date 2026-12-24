import unittest
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.grid import detect_grid
from ar_wordsearch.ocr import (
    ALPHABET,
    EMPTY_FEATURES,
    CellPrediction,
    GridReadResult,
    TemplateBank,
    classify_cell,
    extract_letter_patch,
    read_grid,
)
from ar_wordsearch.preprocess import preprocess
from ar_wordsearch.search import (
    load_words,
    search_word_exact,
    search_word_tolerant,
    search_words,
    solve_grid_with_orientation,
    unrotate_cell,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _make_synthetic_grid(
    rows_str: list[str],
    overrides: dict[tuple[int, int], tuple[str, float, tuple[tuple[str, float], ...]]] | None = None,
) -> GridReadResult:
    """Helper to build a synthetic GridReadResult for search engine unit tests."""
    overrides = overrides or {}
    rows = len(rows_str)
    cols = len(rows_str[0])
    cells: list[list[CellPrediction]] = []
    for r in range(rows):
        row_preds = []
        for c in range(cols):
            if (r, c) in overrides:
                ch, conf, cands = overrides[(r, c)]
            else:
                ch = rows_str[r][c]
                conf = 0.92
                cands = ((ch, 0.92), ("X", 0.50), ("Z", 0.40))
            margin = cands[0][1] - cands[1][1]
            row_preds.append(
                CellPrediction(
                    row=r,
                    col=c,
                    letter=ch,
                    confidence=conf,
                    margin=margin,
                    candidates=cands,
                    raw_candidates=cands,
                    features=EMPTY_FEATURES,
                )
            )
        cells.append(row_preds)
    return GridReadResult(
        rows=rows,
        cols=cols,
        cells=cells,
        letters=["".join(p.letter for p in row) for row in cells],
        mean_confidence=0.90,
    )


def _render_cell(letter: str, font_id: int = cv2.FONT_HERSHEY_DUPLEX, thickness: int = 2) -> np.ndarray:
    cell = np.zeros((48, 48), dtype=np.uint8)
    (tw, th), _ = cv2.getTextSize(letter, font_id, 1.0, thickness)
    org = ((48 - tw) // 2, (48 + th) // 2)
    cv2.putText(cell, letter, org, font_id, 1.0, 255, thickness, cv2.LINE_AA)
    _, cell = cv2.threshold(cell, 96, 255, cv2.THRESH_BINARY)
    return cell


class TestT3LetterRecognitionAndSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = TemplateBank()
        cls.words = load_words(DATA_DIR / "words.txt")

    def test_template_bank_coverage_and_ncc_equivalence(self):
        self.assertGreaterEqual(len(self.bank.fonts), 4)
        self.assertEqual(set(self.bank.templates.keys()), set(ALPHABET))
        for ch in ALPHABET:
            self.assertGreaterEqual(len(self.bank.templates[ch]), 4)

        # Verify vectorized NCC matches OpenCV cv2.matchTemplate to numerical precision
        patch, _, ok = extract_letter_patch(_render_cell("Q"))
        self.assertTrue(ok)
        fast_scores = self.bank.match_patch_ncc(patch)
        cv2_scores = self.bank.match_patch_cv2(patch)
        for ch in ALPHABET:
            self.assertAlmostEqual(fast_scores[ch], cv2_scores[ch], places=4)

    def test_top3_candidates_and_secondary_features(self):
        # Holes: B=2, O/D/P/A/R=1, I/L/C/G/U/V=0
        _, feat_b, _ = extract_letter_patch(_render_cell("B"))
        _, feat_o, _ = extract_letter_patch(_render_cell("O"))
        _, feat_d, _ = extract_letter_patch(_render_cell("D"))
        _, feat_i, _ = extract_letter_patch(_render_cell("I", cv2.FONT_HERSHEY_SIMPLEX))
        _, feat_l, _ = extract_letter_patch(_render_cell("L", cv2.FONT_HERSHEY_SIMPLEX))

        self.assertEqual(feat_b.num_holes, 2)
        self.assertEqual(feat_o.num_holes, 1)
        self.assertEqual(feat_d.num_holes, 1)
        self.assertEqual(feat_i.num_holes, 0)
        self.assertLess(feat_i.aspect_ratio, 0.35)
        self.assertGreater(feat_l.aspect_ratio, feat_i.aspect_ratio)
        self.assertGreater(feat_o.lr_symmetry, feat_d.lr_symmetry)

        # Check top-3 candidates returned on a real grid
        img = cv2.imread(str(DATA_DIR / "example_1.png"))
        _, binary, scale = preprocess(img)
        grid = detect_grid(img, binary, scale)
        self.assertIsNotNone(grid)
        res = read_grid(grid.warped_binary, grid.rows, grid.cols, self.bank)
        for row in res.cells:
            for pred in row:
                self.assertEqual(len(pred.candidates), 3)
                self.assertEqual(pred.letter, pred.candidates[0][0])
                self.assertGreaterEqual(pred.candidates[0][1], pred.candidates[1][1])
                self.assertGreaterEqual(pred.candidates[1][1], pred.candidates[2][1])

    def test_exact_search_8_directions_repeats_intersections_and_palindrome(self):
        # 6x6 grid containing:
        # - CAT twice: row 0 (E) and col 0 (S) intersecting at (0,0)='C'
        # - RADAR palindrome along row 5 (E and W cover the exact same cells -> must return 1 match)
        # - DOG diagonally (SE from (1,1) to (3,3))
        grid_read = _make_synthetic_grid([
            "CATXYZ",
            "ADPQRS",
            "TMOWUV",
            "KLMGNP",
            "QRSTUV",
            "RADARX",
        ])

        cat_matches = search_word_exact(grid_read, "CAT")
        self.assertEqual(len(cat_matches), 2)
        self.assertEqual({m.direction_name for m in cat_matches}, {"E", "S"})

        dog_matches = search_word_exact(grid_read, "DOG")
        self.assertEqual(len(dog_matches), 1)
        self.assertEqual(dog_matches[0].direction_name, "SE")
        self.assertEqual(dog_matches[0].cells, ((1, 1), (2, 2), (3, 3)))

        # Palindrome must NOT be duplicated in reverse direction for the same cell span
        radar_matches = search_word_exact(grid_read, "RADAR")
        self.assertEqual(len(radar_matches), 1)

    def test_tolerant_search_recovers_1_and_2_errors_and_rejects_missing(self):
        # Grid has CAMERA with 2 low-confidence OCR errors: C->G at (0,0) and R->P at (0,4)
        # and does NOT contain ROBOT.
        overrides = {
            (0, 0): ("G", 0.74, (("G", 0.74), ("C", 0.71), ("O", 0.60))),
            (0, 4): ("P", 0.73, (("P", 0.73), ("R", 0.69), ("B", 0.61))),
        }
        grid_read = _make_synthetic_grid(
            [
                "GAMEPA",
                "XQZLMN",
                "WKVJHY",
                "SDCFGB",
                "PLMKNJ",
                "ZXCVBN",
            ],
            overrides=overrides,
        )

        # Exact search misses CAMERA; tolerant search recovers it as uncertain
        self.assertEqual(len(search_word_exact(grid_read, "CAMERA")), 0)
        tol = search_word_tolerant(grid_read, "CAMERA")
        self.assertEqual(len(tol), 1)
        self.assertTrue(tol[0].is_uncertain)
        self.assertEqual(len(tol[0].substitutions), 2)
        self.assertEqual(tol[0].cells[0], (0, 0))
        self.assertEqual(tol[0].cells[-1], (0, 5))

        # Non-existent word must NOT be falsely declared found
        outcomes = search_words(grid_read, ["CAMERA", "ROBOT"], allow_tolerant=True)
        self.assertEqual(outcomes["CAMERA"].status, "tolerant")
        self.assertEqual(outcomes["ROBOT"].status, "not_found")

    def test_unrotate_cell_roundtrip_square_and_rectangular(self):
        for orig_rows, orig_cols in ((10, 10), (8, 12)):
            # Encode each cell with its unique original index
            grid = np.arange(orig_rows * orig_cols, dtype=np.int32).reshape(orig_rows, orig_cols)
            for deg, code in (
                (0, None),
                (90, cv2.ROTATE_90_CLOCKWISE),
                (180, cv2.ROTATE_180),
                (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
            ):
                rot = grid if code is None else cv2.rotate(grid, code)
                for r_rot in range(rot.shape[0]):
                    for c_rot in range(rot.shape[1]):
                        r_orig, c_orig = unrotate_cell(r_rot, c_rot, orig_rows, orig_cols, deg)
                        self.assertEqual(int(grid[r_orig, c_orig]), int(rot[r_rot, c_rot]))

    def test_example_1_and_example_2_all_4_rotations(self):
        expected_found = {
            "CAMERA", "PIXEL", "KERNEL", "FILTER",
            "CORNER", "VISION", "MATRIX", "EDGE",
        }
        for filename in ("example_1.png", "example_2.jpg"):
            img = cv2.imread(str(DATA_DIR / filename))
            self.assertIsNotNone(img)
            for deg, code in (
                (0, None),
                (90, cv2.ROTATE_90_CLOCKWISE),
                (180, cv2.ROTATE_180),
                (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
            ):
                rot_img = img if code is None else cv2.rotate(img, code)
                _, binary, scale = preprocess(rot_img)
                grid = detect_grid(rot_img, binary, scale)
                self.assertIsNotNone(grid, f"T2 failed on {filename} rot={deg}")
                sol = solve_grid_with_orientation(
                    grid, self.words, self.bank, use_secondary_features=True
                )
                found_words = {w for w, o in sol.outcomes.items() if o.found}
                self.assertEqual(
                    found_words,
                    expected_found,
                    f"Mismatch on {filename} rot={deg}: {sol.outcomes}",
                )
                self.assertEqual(sol.outcomes["ROBOT"].status, "not_found")
                self.assertEqual(sol.unrotated_outcomes["ROBOT"].status, "not_found")

    def test_tilted_h_vs_n_and_q_vs_o_disambiguation(self):
        # Verify OpenCV fonts (clean and tilted 5 deg) never flip H->N or Q->O
        for font_id in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
            for ch in ("H", "N", "Q", "O"):
                for tilt in (0, 5):
                    canvas = np.zeros((64, 64), dtype=np.uint8)
                    (tw, th), _ = cv2.getTextSize(ch, font_id, 1.3, 2)
                    cv2.putText(
                        canvas, ch, ((64 - tw) // 2, (64 + th) // 2),
                        font_id, 1.3, 255, 2, cv2.LINE_AA,
                    )
                    if tilt:
                        M = cv2.getRotationMatrix2D((32, 32), tilt, 1.0)
                        canvas = cv2.warpAffine(canvas, M, (64, 64))
                    _, binary = cv2.threshold(canvas, 110, 255, cv2.THRESH_BINARY)
                    pred = classify_cell(binary, 0, 0, self.bank, use_secondary_features=True)
                    self.assertEqual(
                        pred.letter, ch,
                        f"cv2 font={font_id} tilt={tilt} expected {ch} got {pred.letter} ({pred.candidates})",
                    )

        # Also check Windows Arial (clean and tilted 5 deg) when available
        arial_path = Path("C:/Windows/Fonts/arial.ttf")
        if arial_path.is_file():
            try:
                from PIL import Image, ImageDraw, ImageFont
            except ImportError:
                return
            font = ImageFont.truetype(str(arial_path), 30)
            for ch, tilt in (("H", 5), ("N", 0), ("Q", 0), ("O", 0), ("O", 5)):
                pil = Image.new("L", (48, 48), 0)
                draw = ImageDraw.Draw(pil)
                bbox = draw.textbbox((0, 0), ch, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                draw.text(((48 - tw) // 2 - bbox[0], (48 - th) // 2 - bbox[1]), ch, fill=255, font=font)
                arr = np.array(pil)
                if tilt:
                    M = cv2.getRotationMatrix2D((24, 24), tilt, 1.0)
                    arr = cv2.warpAffine(arr, M, (48, 48))
                _, binary = cv2.threshold(arr, 110, 255, cv2.THRESH_BINARY)
                pred = classify_cell(binary, 0, 0, self.bank, use_secondary_features=True)
                self.assertEqual(
                    pred.letter, ch,
                    f"Arial tilt={tilt} expected {ch} got {pred.letter} ({pred.candidates})",
                )


if __name__ == "__main__":
    unittest.main()
