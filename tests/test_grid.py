import unittest
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.grid import detect_grid, order_corners
from ar_wordsearch.preprocess import preprocess

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestT2GridDetection(unittest.TestCase):
    def test_order_corners_permutations_and_rotation(self):
        base = np.array([[100, 120], [400, 130], [390, 420], [90, 410]], dtype=np.float32)
        for perm in ([0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
            ordered = order_corners(base[perm])
            np.testing.assert_allclose(ordered, base, atol=1e-4)

    def test_example_1_detects_10x10(self):
        img = cv2.imread(str(DATA_DIR / "example_1.png"))
        self.assertIsNotNone(img)
        _, binary, scale = preprocess(img)
        res = detect_grid(img, binary, scale)
        self.assertIsNotNone(res)
        self.assertEqual((res.rows, res.cols), (10, 10))
        self.assertEqual(res.warped.shape[:2], (10 * res.cell_size, 10 * res.cell_size))
        self.assertEqual(len(res.cells[0][0].neighbors), 3)
        self.assertEqual(len(res.cells[0][5].neighbors), 5)
        self.assertEqual(len(res.cells[5][6].neighbors), 8)

        # Verify homography and inverse homography round-trip at cell centers
        c56 = res.cells[5][6]
        pt = np.array([[c56.image_center]], dtype=np.float32)
        back = cv2.perspectiveTransform(pt, res.homography)[0, 0]
        np.testing.assert_allclose(back, c56.warped_center, atol=1e-2)

    def test_example_2_detects_12x12_ignoring_paper_border(self):
        img = cv2.imread(str(DATA_DIR / "example_2.jpg"))
        self.assertIsNotNone(img)
        _, binary, scale = preprocess(img)
        res = detect_grid(img, binary, scale)
        self.assertIsNotNone(res)
        self.assertEqual((res.rows, res.cols), (12, 12))

    def test_example_2_rotations(self):
        img = cv2.imread(str(DATA_DIR / "example_2.jpg"))
        for rot in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE):
            rotated = cv2.rotate(img, rot)
            _, binary, scale = preprocess(rotated)
            res = detect_grid(rotated, binary, scale)
            self.assertIsNotNone(res, f"Failed on rotation {rot}")
            self.assertEqual((res.rows, res.cols), (12, 12))

    def test_rejection_blank_and_noise(self):
        blank = np.full((600, 600, 3), 240, dtype=np.uint8)
        _, binary, scale = preprocess(blank)
        self.assertIsNone(detect_grid(blank, binary, scale))

        rng = np.random.default_rng(42)
        noise = rng.integers(0, 256, size=(600, 600, 3), dtype=np.uint8)
        _, binary, scale = preprocess(noise)
        self.assertIsNone(detect_grid(noise, binary, scale))

    def test_rejection_text_page_inside_frame(self):
        page = np.full((700, 700, 3), 255, dtype=np.uint8)
        cv2.rectangle(page, (60, 60), (640, 640), (0, 0, 0), 4)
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
            cv2.putText(page, line, (85, 130 + i * 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        _, binary, scale = preprocess(page)
        self.assertIsNone(detect_grid(page, binary, scale))

    def test_grid_with_internal_lines(self):
        rows, cols, cs = 9, 9, 50
        pad = 60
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
        _, binary, scale = preprocess(img)
        res = detect_grid(img, binary, scale)
        self.assertIsNotNone(res)
        self.assertEqual((res.rows, res.cols), (rows, cols))


if __name__ == "__main__":
    unittest.main()
