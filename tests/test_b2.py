import ast
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.__main__ import build_arg_parser
from ar_wordsearch.ar_overlay import AROverlayCache, build_word_color_map, draw_status_bar, project_ar_overlay
from ar_wordsearch.eval_b2 import ensure_wasla_dataset
from ar_wordsearch.eval_t4 import _warp_onto_canvas
from ar_wordsearch.free_path import (
    WordTrie,
    search_free_path_exact,
    search_free_path_tolerant,
    search_words_free_path,
    solve_grid_free_path_with_orientation,
)
from ar_wordsearch.ocr import EMPTY_FEATURES, CellPrediction, GridReadResult, TemplateBank
from ar_wordsearch.preprocess import preprocess
from ar_wordsearch.search import load_words
from ar_wordsearch.tracking import GridTracker, TrackerConfig, TrackerState, detect_grid_robust

ROOT = Path(__file__).resolve().parent.parent
WASLA_DATA = ROOT / "data" / "wasla"
FORBIDDEN_ML_OCR = {"sklearn", "torch", "tensorflow", "keras", "pytesseract", "easyocr", "paddleocr"}


def _make_grid(rows: list[str], overrides=None) -> GridReadResult:
    overrides = overrides or {}
    r_cnt = len(rows)
    c_cnt = len(rows[0])
    cells = []
    for r in range(r_cnt):
        row_preds = []
        for c in range(c_cnt):
            if (r, c) in overrides:
                ch, conf, cands = overrides[(r, c)]
            else:
                ch = rows[r][c]
                conf = 0.94
                cands = ((ch, 0.94), ("Q", 0.45), ("Z", 0.35))
            row_preds.append(
                CellPrediction(
                    row=r, col=c, letter=ch, confidence=conf,
                    margin=cands[0][1] - cands[1][1],
                    candidates=cands, raw_candidates=cands,
                    features=EMPTY_FEATURES,
                )
            )
        cells.append(row_preds)
    return GridReadResult(rows=r_cnt, cols=c_cnt, cells=cells, letters=rows, mean_confidence=0.94)


class TestB2FreePathWasla(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gt_map = ensure_wasla_dataset(WASLA_DATA)
        cls.bank = TemplateBank()
        cls.words10 = load_words(WASLA_DATA / "words_wasla_10x10.txt")
        cls.words16 = load_words(WASLA_DATA / "words_wasla_16x16.txt")
        cls.img10 = cv2.imread(str(WASLA_DATA / "example_wasla_10x10.png"))
        cls.img16 = cv2.imread(str(WASLA_DATA / "example_wasla_16x16.png"))
        assert cls.img10 is not None and cls.img16 is not None

    def test_no_ml_or_external_ocr_imports(self):
        path = ROOT / "ar_wordsearch" / "free_path.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename="free_path.py")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], FORBIDDEN_ML_OCR)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                self.assertNotIn(node.module.split(".")[0], FORBIDDEN_ML_OCR)

    def test_word_trie_prefix_and_membership(self):
        trie = WordTrie(["CAMERA", "CAR", "PIXEL"])
        self.assertTrue(trie.has_prefix("CAM"))
        self.assertTrue(trie.has_prefix("PIX"))
        self.assertFalse(trie.has_prefix("CAT"))
        self.assertTrue(trie.contains("CAR"))
        self.assertTrue(trie.contains("CAMERA"))
        self.assertFalse(trie.contains("CAM"))

    def test_bending_no_reuse_multipath_palindrome_and_tolerant(self):
        # Grid with:
        # - Unique bending CAMERA in rows 0-1 (right -> diag -> right)
        # - NO reuse test: "ABAB" with only one A and one B adjacent must NOT match
        # - Palindrome "RADAR" must deduplicate reverse duplicate to 1 match
        grid_read = _make_grid([
            "CAMQQQ",
            "QQQERQ",
            "ZZZZZA",
            "QQQQQQ",
            "RADARQ",
            "ABQQQQ",
        ])
        res, _ = search_free_path_exact(grid_read, ["CAMERA", "ABAB", "RADAR", "ROBOT"])
        self.assertEqual(len(res["CAMERA"]), 1)
        self.assertEqual(res["CAMERA"][0].direction_name, "PATH")
        # Check every consecutive step is an 8-neighbor and no cell is revisited
        cells = res["CAMERA"][0].cells
        self.assertEqual(len(cells), len(set(cells)))
        for (r0, c0), (r1, c1) in zip(cells, cells[1:]):
            self.assertLessEqual(max(abs(r1 - r0), abs(c1 - c0)), 1)
            self.assertGreaterEqual(abs(r1 - r0) + abs(c1 - c0), 1)

        # ABAB cannot reuse A or B
        self.assertEqual(res["ABAB"], [])
        # Palindrome deduplicated
        self.assertEqual(len(res["RADAR"]), 1)
        # Absent word rejected
        self.assertEqual(res["ROBOT"], [])

        # Multiple distinct paths for a single word
        mp_grid = _make_grid([
            "CATQ",
            "AQZQ",
            "TQQQ",
            "QQQQ",
        ])
        mp_res, _ = search_free_path_exact(mp_grid, ["CAT"])
        self.assertGreaterEqual(len(mp_res["CAT"]), 2)
        for m in mp_res["CAT"]:
            self.assertEqual(len(m.cells), len(set(m.cells)))

        # Tolerant search recovers 1 low-confidence error in a bending word
        tol_grid = _make_grid(
            [
                "GAMQQQ",
                "QQQERQ",
                "ZZZZZA",
            ],
            overrides={
                (0, 0): ("G", 0.72, (("G", 0.72), ("C", 0.68), ("O", 0.55))),
            },
        )
        outcomes = search_words_free_path(tol_grid, ["CAMERA", "ROBOT"], allow_tolerant=True)
        self.assertEqual(outcomes["CAMERA"].status, "tolerant")
        self.assertTrue(outcomes["CAMERA"].matches[0].is_uncertain)
        self.assertEqual(outcomes["ROBOT"].status, "not_found")

    def test_16x16_10_words_within_one_frame(self):
        gt_rows = self.gt_map["example_wasla_16x16.png"]["rows"]
        grid_read = _make_grid(gt_rows)
        words10 = [w for w in self.words16 if w != "ROBOT"]
        t0 = time.perf_counter()
        matches, _ = search_free_path_exact(grid_read, words10)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(sum(1 for v in matches.values() if v), 10)
        self.assertLess(elapsed_ms, 33.3, f"16x16 10-word search took {elapsed_ms:.2f}ms (> 33.3ms frame budget)")

    def test_overlay_cache_cycles_paths_with_n_index(self):
        _, b, s = preprocess(self.img10)
        grid = detect_grid_robust(self.img10, b, s, use_illumination_norm=True)
        self.assertIsNotNone(grid)
        sol = solve_grid_free_path_with_orientation(grid, self.words10, self.bank)
        self.assertGreaterEqual(len(sol.outcomes["CAMERA"].matches), 2)
        self.assertGreaterEqual(len(sol.outcomes["PIXEL"].matches), 2)

        cache = AROverlayCache()
        ov0, _, cmap = cache.get_overlay(
            grid.rows, grid.cols, grid.cell_size, self.words10, sol.unrotated_outcomes,
            mode="wasla", path_index=0,
        )
        ov0_again, _, _ = cache.get_overlay(
            grid.rows, grid.cols, grid.cell_size, self.words10, sol.unrotated_outcomes,
            mode="wasla", path_index=0,
        )
        self.assertIs(ov0, ov0_again)
        self.assertEqual(cache.cache_hits, 1)

        ov1, _, _ = cache.get_overlay(
            grid.rows, grid.cols, grid.cell_size, self.words10, sol.unrotated_outcomes,
            mode="wasla", path_index=1,
        )
        self.assertEqual(cache.render_count, 2)
        self.assertFalse(np.array_equal(ov0, ov1))

        bar = draw_status_bar(
            self.img10, self.words10, sol.outcomes, cmap, TrackerState.TRACK, 40.0,
            mode="wasla", path_index=0,
        )
        self.assertGreater(bar.shape[0], self.img10.shape[0] + 40)

    def test_end_to_end_wasla_10x10_and_16x16_4_rotations_and_tracking(self):
        for fname, img, words in (
            ("example_wasla_10x10.png", self.img10, self.words10),
            ("example_wasla_16x16.png", self.img16, self.words16),
        ):
            expected = {w for w in words if w != "ROBOT"}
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
                sol = solve_grid_free_path_with_orientation(grid, words, self.bank)
                found = {w for w, o in sol.outcomes.items() if o.found}
                self.assertEqual(found, expected, f"Mismatch on {fname} rot={deg}")
                self.assertEqual(sol.outcomes["ROBOT"].status, "not_found")

        # T4 tracking in wasla mode + AR polyline projection
        tracker = GridTracker(
            self.words10, bank=self.bank, config=TrackerConfig(lock_frames=2, vote_frames=2, search_mode="wasla")
        )
        frame = _warp_onto_canvas(self.img10, (1280, 720))
        _, b, s = preprocess(frame)
        res = None
        for _ in range(6):
            res = tracker.update(frame, b, s)
        self.assertEqual(res.state, TrackerState.TRACK)
        self.assertEqual(res.t3_result.found_count, 8)
        cache = AROverlayCache()
        ov_bgr, ov_a, _ = cache.get_overlay(
            res.rows, res.cols, res.cell_size, self.words10, res.t3_result.unrotated_outcomes,
            mode="wasla", path_index=0,
        )
        proj = project_ar_overlay(frame, ov_bgr, ov_a, res.inverse_homography, res.corners)
        self.assertEqual(proj.shape, frame.shape)

    def test_cli_mode_wasla_flag(self):
        parser = build_arg_parser()
        args = parser.parse_args(["--source", "0", "--words", "data/wasla/words_wasla_10x10.txt", "--mode", "wasla"])
        self.assertEqual(args.mode, "wasla")


if __name__ == "__main__":
    unittest.main()
