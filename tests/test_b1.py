import ast
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.__main__ import build_arg_parser
from ar_wordsearch.ar_overlay import AROverlayCache, build_word_color_map, draw_status_bar, project_ar_overlay
from ar_wordsearch.arabic_ocr import (
    ARABIC_LETTER_SIGNATURES,
    ArabicTemplateBank,
    classify_arabic_cell,
    read_arabic_grid,
    segment_arabic_cell,
)
from ar_wordsearch.arabic_render import (
    ARABIC_ALPHABET,
    has_arabic,
    normalize_arabic_word,
    shape_arabic_rtl,
)
from ar_wordsearch.eval_b1 import _render_single_glyph_cell, ensure_arabic_dataset
from ar_wordsearch.eval_t4 import _warp_onto_canvas
from ar_wordsearch.ocr import EMPTY_FEATURES, CellPrediction, GridReadResult
from ar_wordsearch.preprocess import preprocess
from ar_wordsearch.search import (
    load_words,
    search_word_exact,
    search_word_tolerant,
    search_words,
    solve_grid_with_orientation,
)
from ar_wordsearch.tracking import GridTracker, TrackerConfig, TrackerState, detect_grid_robust

ROOT = Path(__file__).resolve().parent.parent
AR_DATA = ROOT / "data" / "arabic"
FORBIDDEN_ML_OCR = {"sklearn", "torch", "tensorflow", "keras", "pytesseract", "easyocr", "paddleocr"}


class TestB1ArabicSupport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gt_map = ensure_arabic_dataset(AR_DATA)
        cls.bank = ArabicTemplateBank()
        cls.words = load_words(AR_DATA / "words_ar.txt", lang="ar")
        cls.ex1 = cv2.imread(str(AR_DATA / "example_ar_1.png"))
        cls.ex2 = cv2.imread(str(AR_DATA / "example_ar_2.png"))
        assert cls.ex1 is not None and cls.ex2 is not None

    def test_no_ml_or_external_ocr_imports(self):
        for name in ("arabic_render.py", "arabic_ocr.py"):
            path = ROOT / "ar_wordsearch" / name
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], FORBIDDEN_ML_OCR)
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    self.assertNotIn(node.module.split(".")[0], FORBIDDEN_ML_OCR)

    def test_arabic_normalization_and_shaping(self):
        self.assertTrue(has_arabic("كاميرا"))
        self.assertFalse(has_arabic("CAMERA"))
        self.assertEqual(normalize_arabic_word("صُورَةٌ"), "صوره")
        self.assertEqual(normalize_arabic_word("رُؤْيَة"), "رويه")
        self.assertEqual(normalize_arabic_word("إبراهيم"), "ابراهيم")
        self.assertEqual(normalize_arabic_word("أمل"), "امل")
        self.assertEqual(len(ARABIC_ALPHABET), 28)
        self.assertEqual(len(self.words), 9)
        self.assertIn("صوره", self.words)
        self.assertIn("روبوت", self.words)

        shaped = shape_arabic_rtl("كاميرا")
        self.assertNotEqual(shaped, "كاميرا")
        self.assertEqual(shape_arabic_rtl("CAMERA"), "CAMERA")

    def test_body_and_dot_separation_separated_and_merged_fonts(self):
        for font_path in (
            r"C:\Windows\Fonts\tahoma.ttf",
            r"C:\Windows\Fonts\calibri.ttf",
        ):
            for ch in "بتثنيجحخدذرزسشصضطظعغفقك":
                cell_bin = _render_single_glyph_cell(ch, font_path, cell_px=64)
                seg = segment_arabic_cell(cell_bin, patch_size=32, crop_margin_ratio=0.04)
                self.assertTrue(seg.has_letter, f"Missing letter {ch} in {font_path}")
                _, exp_a, exp_b = ARABIC_LETTER_SIGNATURES[ch]
                self.assertEqual(
                    (seg.dots_above, seg.dots_below),
                    (exp_a, exp_b),
                    f"Dot mismatch for {ch} ({font_path}): got {(seg.dots_above, seg.dots_below)}, expected {(exp_a, exp_b)}",
                )

    def test_two_step_multifont_classification_and_top3(self):
        total = 0
        correct = 0
        for font_path in (
            r"C:\Windows\Fonts\tahoma.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\calibri.ttf",
            r"C:\Windows\Fonts\simpo.ttf",
        ):
            for idx, ch in enumerate(ARABIC_ALPHABET):
                cell_bin = _render_single_glyph_cell(ch, font_path, cell_px=64)
                pred = classify_arabic_cell(cell_bin, 0, idx, self.bank, use_secondary_features=True)
                self.assertEqual(len(pred.candidates), 3)
                self.assertGreaterEqual(pred.candidates[0][1], pred.candidates[1][1])
                self.assertGreaterEqual(pred.candidates[1][1], pred.candidates[2][1])
                total += 1
                if pred.letter == ch:
                    correct += 1
        acc = correct / float(total)
        self.assertGreaterEqual(acc, 0.95, f"Arabic multi-font accuracy too low: {acc:.3f}")

    def test_arabic_rtl_search_palindrome_tolerant_and_absent(self):
        rows = [
            "ساريمك",
            "ابحثمد",
            "لتوتبع",
            "حروفصط",
            "عغفقلم",
            "نهويضظ",
        ]
        # Inject one low-confidence dot-loss substitution: ن->ب at (0,?) actually test on ب/ح/ث in row 1
        # Place كاميرا RTL in row 0? Let's build an exact 6x6 row grid explicitly:
        rows = [
            "اريماك",  # كاميرا RTL from (0,5) to (0,0)
            "توتلصع",  # palindrome توت from (1,0) to (1,2)
            "حروفدذ",  # حروف LTR from (2,0) to (2,3)
            "بسجحخز",  # ج instead of ح error test? keep clean
            "شصضطظغ",
            "فقلمنه",
        ]
        cells = []
        for r, rstr in enumerate(rows):
            row_preds = []
            for c, ch in enumerate(rstr):
                # Make (1,0)='ب' with 'ت' rank 2? No, keep clean first then override.
                row_preds.append(
                    CellPrediction(
                        row=r, col=c, letter=ch, confidence=0.92, margin=0.25,
                        candidates=((ch, 0.92), ("س", 0.5), ("م", 0.4)),
                        raw_candidates=((ch, 0.92), ("س", 0.5), ("م", 0.4)),
                        features=EMPTY_FEATURES,
                    )
                )
            cells.append(row_preds)
        grid_read = GridReadResult(rows=6, cols=6, cells=cells, letters=rows, mean_confidence=0.92)

        # RTL horizontal word
        cam = search_word_exact(grid_read, "كاميرا")
        self.assertEqual(len(cam), 1)
        self.assertEqual(cam[0].direction_name, "W")
        self.assertEqual(cam[0].start, (0, 5))

        # Palindrome deduplicated to 1 match
        pal = search_word_exact(grid_read, "توت")
        self.assertEqual(len(pal), 1)

        # Absent word rejected
        self.assertEqual(search_words(grid_read, ["روبوت"])["روبوت"].status, "not_found")

        # Tolerant search recovers 1 dot-loss error: (0,5) ك->ل? Test on ب->ت in توت->بوت
        grid_read.cells[1][0] = CellPrediction(
            row=1, col=0, letter="ب", confidence=0.72, margin=0.05,
            candidates=(("ب", 0.72), ("ت", 0.67), ("ن", 0.60)),
            raw_candidates=(("ب", 0.72), ("ت", 0.67), ("ن", 0.60)),
            features=EMPTY_FEATURES,
        )
        self.assertEqual(search_word_exact(grid_read, "توت"), [])
        tol = search_word_tolerant(grid_read, "توت")
        self.assertEqual(len(tol), 1)
        self.assertTrue(tol[0].is_uncertain)

    def test_end_to_end_arabic_puzzles_4_rotations_tracking_and_ar(self):
        expected_found = {normalize_arabic_word(w) for w in self.words if normalize_arabic_word(w) != "روبوت"}
        for fname, img in (("example_ar_1.png", self.ex1), ("example_ar_2.png", self.ex2)):
            for deg, code in (
                (0, None),
                (90, cv2.ROTATE_90_CLOCKWISE),
                (180, cv2.ROTATE_180),
                (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
            ):
                rot_img = img if code is None else cv2.rotate(img, code)
                _, binary, scale = preprocess(rot_img)
                grid = detect_grid_robust(rot_img, binary, scale, use_illumination_norm=True)
                self.assertIsNotNone(grid, f"T2 failed on {fname} rot={deg}")
                sol = solve_grid_with_orientation(grid, self.words, self.bank, use_secondary_features=True)
                found = {w for w, o in sol.outcomes.items() if o.found}
                self.assertEqual(found, expected_found, f"Mismatch on {fname} rot={deg}: {sol.outcomes}")
                self.assertEqual(sol.outcomes["روبوت"].status, "not_found")

        # T4 tracking + T5 AR overlay + Pillow Arabic status bar
        tracker = GridTracker(
            self.words, bank=self.bank, config=TrackerConfig(lock_frames=2, vote_frames=2)
        )
        frame = _warp_onto_canvas(self.ex1, (1280, 720))
        _, b, s = preprocess(frame)
        res = None
        for _ in range(6):
            res = tracker.update(frame, b, s)
        self.assertIsNotNone(res)
        self.assertEqual(res.state, TrackerState.TRACK)
        self.assertEqual(res.t3_result.found_count, 8)

        cache = AROverlayCache()
        ov_bgr, ov_alpha, cmap = cache.get_overlay(
            res.rows, res.cols, res.cell_size, self.words, res.t3_result.unrotated_outcomes
        )
        proj = project_ar_overlay(frame, ov_bgr, ov_alpha, res.inverse_homography, res.corners)
        bar_img = draw_status_bar(proj, self.words, res.t3_result.outcomes, cmap, res.state, 30.0)
        self.assertGreater(bar_img.shape[0], frame.shape[0] + 40)

    def test_cli_lang_option(self):
        parser = build_arg_parser()
        args = parser.parse_args(["--source", "0", "--words", "data/arabic/words_ar.txt", "--lang", "ar"])
        self.assertEqual(args.lang, "ar")

    def test_kaf_dal_kha_qaf_dad_alef_hamza_and_gridline_robustness(self):
        from PIL import Image, ImageDraw, ImageFont

        from ar_wordsearch.arabic_ocr import classify_arabic_cell, segment_arabic_cell

        arial = Path(r"C:\Windows\Fonts\arial.ttf")
        if not arial.is_file():
            self.skipTest("Arial font not installed")
        font = ImageFont.truetype(str(arial), 34)

        def _render(glyph: str, size: int = 56) -> np.ndarray:
            canvas = Image.new("L", (size, size), 0)
            draw = ImageDraw.Draw(canvas)
            bbox = draw.textbbox((0, 0), glyph, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text(((size - tw) // 2 - bbox[0], (size - th) // 2 - bbox[1]), glyph, fill=255, font=font)
            _, binary = cv2.threshold(np.asarray(canvas, dtype=np.uint8), 96, 255, cv2.THRESH_BINARY)
            return binary

        # 1. Arial target letters classify cleanly
        for ch in ("ك", "د", "ذ", "خ", "ق", "ف", "و"):
            pred = classify_arabic_cell(_render(ch), 0, 0, self.bank)
            self.assertEqual(pred.letter, ch, f"Arial {ch} misclassified as {pred.letter} ({pred.candidates})")

        # 2. Plump single dot (7x6) above ض must count as 1 dot (ض, not ش)
        dad_bin = _render("ض", size=56)
        seg_dad = segment_arabic_cell(dad_bin, crop_margin_ratio=0.0)
        ys_d, xs_d = np.where(seg_dad.dots_mask > 0)
        self.assertGreater(len(ys_d), 0)
        dcx, dcy = int(round(float(xs_d.mean()))), int(round(float(ys_d.mean())))
        dad_fat = dad_bin.copy()
        dad_fat[max(0, dcy - 3):dcy + 3, max(0, dcx - 3):dcx + 4] = 255
        pred_dad = classify_arabic_cell(dad_fat, 0, 0, self.bank)
        self.assertEqual(pred_dad.letter, "ض", f"Plump-dot ض got {pred_dad.letter} ({pred_dad.candidates})")

        # 3. Partial 1px border slivers must not become fake dots, and centered أ touching y=0 stays ا
        alef_bin = _render("أ", size=48)
        ys_a, xs_a = np.where(alef_bin > 0)
        # Shift أ up to touch y=0 and add partial top/left 1px grid-line slivers
        alef_shift = np.zeros_like(alef_bin)
        shift_y = int(ys_a.min())
        alef_shift[:48 - shift_y, :] = alef_bin[shift_y:, :]
        alef_shift[0, 5:25] = 255
        alef_shift[10:30, 0] = 255
        pred_alef = classify_arabic_cell(alef_shift, 0, 0, self.bank)
        self.assertEqual(pred_alef.letter, "ا", f"Edge-touching أ got {pred_alef.letter} ({pred_alef.candidates})")

        # 4. Compact square-ish Kaf inner mark inside L-bowl classifies as ك
        kaf_bin = np.zeros((48, 48), dtype=np.uint8)
        # Simple isolated ك L-bowl + compact 6x6 inner hamza mark
        kaf_bin[8:34, 28:32] = 255
        kaf_bin[30:34, 12:32] = 255
        kaf_bin[24:34, 12:15] = 255
        kaf_bin[17:23, 18:24] = 255
        seg_kaf = segment_arabic_cell(kaf_bin, crop_margin_ratio=0.0)
        self.assertTrue(seg_kaf.has_kaf_mark)
        pred_kaf = classify_arabic_cell(kaf_bin, 0, 0, self.bank)
        self.assertEqual(pred_kaf.letter, "ك", f"Compact-mark ك got {pred_kaf.letter} ({pred_kaf.candidates})")


if __name__ == "__main__":
    unittest.main()
