import ast
import unittest
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.from_scratch import (
    apply_homography,
    closing,
    compute_homography_dlt,
    connected_components,
    connected_components_with_stats,
    dilate,
    erode,
    find_homography_ransac,
    make_structuring_element,
    match_template_ncc,
    match_template_ssd,
    normalize_points,
    opening,
    warp_perspective_bilinear,
)
from ar_wordsearch.grid import detect_grid
from ar_wordsearch.ocr import ALPHABET, TemplateBank, extract_letter_patch
from ar_wordsearch.preprocess import preprocess

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FROM_SCRATCH_DIR = ROOT / "ar_wordsearch" / "from_scratch"

FORBIDDEN_IMPORTS = {
    "cv2",
    "scipy",
    "sklearn",
    "torch",
    "tensorflow",
    "keras",
    "skimage",
    "PIL",
    "pytesseract",
    "easyocr",
}


class TestT6FromScratch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ex1 = cv2.imread(str(DATA_DIR / "example_1.png"))
        cls.ex2 = cv2.imread(str(DATA_DIR / "example_2.jpg"))
        assert cls.ex1 is not None and cls.ex2 is not None
        _, b1, s1 = preprocess(cls.ex1)
        _, b2, s2 = preprocess(cls.ex2)
        cls.grid1 = detect_grid(cls.ex1, b1, s1)
        cls.grid2 = detect_grid(cls.ex2, b2, s2)
        assert cls.grid1 is not None and cls.grid2 is not None
        cls.bank = TemplateBank()

    def test_import_purity_and_warp_vectorization(self):
        py_files = sorted(FROM_SCRATCH_DIR.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 5)

        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(
                            top, FORBIDDEN_IMPORTS,
                            f"Forbidden import {top!r} in {path.name}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    top = node.module.split(".")[0]
                    self.assertNotIn(
                        top, FORBIDDEN_IMPORTS,
                        f"Forbidden import-from {top!r} in {path.name}"
                    )

            # warp.py must contain zero Python loops (for/while)
            if path.name == "warp.py":
                loops = [
                    node for node in ast.walk(tree)
                    if isinstance(node, (ast.For, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp))
                ]
                self.assertEqual(loops, [], f"warp.py must be fully vectorized with zero loops, found: {loops}")

    def test_hartley_normalization_properties(self):
        pts = np.array([[500, 300], [920, 310], [910, 740], [490, 725]], dtype=np.float64)
        norm_pts, T = normalize_points(pts)
        np.testing.assert_allclose(norm_pts.mean(axis=0), [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(norm_pts, axis=1).mean(), np.sqrt(2.0), atol=1e-12)
        # Verify T reproduces norm_pts exactly
        hom = np.concatenate((pts, np.ones((len(pts), 1))), axis=1)
        mapped = (hom @ T.T)[:, :2]
        np.testing.assert_allclose(mapped, norm_pts, atol=1e-12)

    def test_homography_dlt_matches_opencv(self):
        for grid in (self.grid1, self.grid2):
            src = grid.corners.astype(np.float64)
            w_w = grid.cols * grid.cell_size
            w_h = grid.rows * grid.cell_size
            dst = np.array([[0, 0], [w_w, 0], [w_w, w_h], [0, w_h]], dtype=np.float64)

            H_dlt = compute_homography_dlt(src, dst)
            H_cv = cv2.getPerspectiveTransform(
                src.astype(np.float32), dst.astype(np.float32)
            ).astype(np.float64)
            err = np.mean(np.linalg.norm(apply_homography(src, H_dlt) - apply_homography(src, H_cv), axis=1))
            self.assertLess(err, 1e-3)
            np.testing.assert_allclose(H_dlt, H_cv, atol=1e-5, rtol=1e-5)

            # Overdetermined 25-point test vs cv2.findHomography(..., method=0)
            rng = np.random.default_rng(7)
            dst25 = np.stack((rng.uniform(0, w_w, 25), rng.uniform(0, w_h, 25)), axis=1)
            src25 = apply_homography(dst25, grid.inverse_homography)
            H_dlt25 = compute_homography_dlt(src25, dst25)
            H_cv25, _ = cv2.findHomography(src25.astype(np.float32), dst25.astype(np.float32), 0)
            err25 = np.mean(np.linalg.norm(apply_homography(src, H_dlt25) - apply_homography(src, H_cv25), axis=1))
            self.assertLess(err25, 1e-3)

    def test_homography_ransac_rejects_35_percent_outliers(self):
        rng = np.random.default_rng(123)
        grid = self.grid2
        w_w = grid.cols * grid.cell_size
        w_h = grid.rows * grid.cell_size
        n_total = 80
        n_outliers = 28  # 35%

        dst_pts = np.stack((rng.uniform(0, w_w, n_total), rng.uniform(0, w_h, n_total)), axis=1)
        src_pts = apply_homography(dst_pts, grid.inverse_homography)
        src_pts += rng.normal(0.0, 0.35, size=src_pts.shape)

        true_inliers = np.ones(n_total, dtype=bool)
        out_idx = rng.choice(n_total, size=n_outliers, replace=False)
        true_inliers[out_idx] = False
        dst_pts[out_idx] += rng.uniform(50.0, 200.0, size=(n_outliers, 2)) * rng.choice((-1.0, 1.0), size=(n_outliers, 2))

        H_t6, mask_t6 = find_homography_ransac(
            src_pts, dst_pts, reproj_thresh=3.0, max_iters=1500, confidence=0.995, seed=123
        )
        H_cv, mask_cv_raw = cv2.findHomography(
            src_pts.astype(np.float32), dst_pts.astype(np.float32), cv2.RANSAC, 3.0
        )
        mask_cv = mask_cv_raw.reshape(-1).astype(bool)

        self.assertIsNotNone(H_t6)
        self.assertIsNotNone(H_cv)

        # Inlier F1 vs true inliers and vs OpenCV RANSAC
        for ref in (true_inliers, mask_cv):
            tp = int(np.count_nonzero(mask_t6 & ref))
            fp = int(np.count_nonzero(mask_t6 & ~ref))
            fn = int(np.count_nonzero(~mask_t6 & ref))
            f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
            self.assertGreater(f1, 0.95)

        gt_corners = apply_homography(grid.corners, grid.homography)
        corner_err = float(np.mean(np.linalg.norm(apply_homography(grid.corners, H_t6) - gt_corners, axis=1)))
        self.assertLess(corner_err, 1.0)

    def test_warp_perspective_bilinear_matches_opencv(self):
        grid = self.grid1
        w_w = grid.cols * grid.cell_size
        w_h = grid.rows * grid.cell_size

        # BGR T2 warp
        t6_bgr = warp_perspective_bilinear(self.ex1, grid.homography, (w_w, w_h))
        cv_bgr = cv2.warpPerspective(self.ex1, grid.homography, (w_w, w_h), flags=cv2.INTER_LINEAR)
        self.assertEqual(t6_bgr.shape, cv_bgr.shape)
        self.assertEqual(t6_bgr.dtype, cv_bgr.dtype)
        mae_bgr = float(np.mean(np.abs(t6_bgr.astype(np.float32) - cv_bgr.astype(np.float32))))
        psnr_bgr = float(cv2.PSNR(cv_bgr, t6_bgr))
        self.assertLess(mae_bgr, 1.5)
        self.assertGreater(psnr_bgr, 35.0)

        # Grayscale inverse warp (T5 direction) with out-of-bounds border
        gray_warped = cv2.cvtColor(cv_bgr, cv2.COLOR_BGR2GRAY)
        out_size = (self.ex1.shape[1], self.ex1.shape[0])
        t6_gray = warp_perspective_bilinear(gray_warped, grid.inverse_homography, out_size, border_value=0)
        cv_gray = cv2.warpPerspective(gray_warped, grid.inverse_homography, out_size, flags=cv2.INTER_LINEAR)
        self.assertEqual(t6_gray.shape, cv_gray.shape)
        mae_gray = float(np.mean(np.abs(t6_gray.astype(np.float32) - cv_gray.astype(np.float32))))
        psnr_gray = float(cv2.PSNR(cv_gray, t6_gray))
        self.assertLess(mae_gray, 1.5)
        self.assertGreater(psnr_gray, 35.0)

    def test_template_matching_ncc_paths_and_illumination_invariance(self):
        # 1. Exact same-size 32x32 match against cv2.matchTemplate for all 26 letters
        cell = self.grid1.warped_binary[:48, :48]
        patch, _, ok = extract_letter_patch(cell, patch_size=32)
        self.assertTrue(ok)
        for mode, cv_mode in (
            ("ccoeff_normed", cv2.TM_CCOEFF_NORMED),
            ("ccorr_normed", cv2.TM_CCORR_NORMED),
        ):
            for ch in ALPHABET:
                tmpl = self.bank.templates[ch][0]
                t6_val = float(match_template_ncc(patch, tmpl, mode=mode)[0, 0])
                cv_val = float(cv2.matchTemplate(patch, tmpl, cv_mode)[0, 0])
                self.assertAlmostEqual(t6_val, cv_val, delta=1e-4)

        # 2. Small sliding-window path (sliding_window_view)
        small_img = self.grid1.warped_binary[:120, :120]
        sw_t6 = match_template_ncc(small_img, patch, mode="ccoeff_normed")
        sw_cv = cv2.matchTemplate(small_img, patch, cv2.TM_CCOEFF_NORMED)
        self.assertLess(float(np.max(np.abs(sw_t6 - sw_cv))), 1e-4)

        # 3. Large sliding-window path (FFT + integral images: work > 8_000_000)
        large_img = self.grid2.warped_binary[:160, :160]
        self.assertGreater((large_img.shape[0] - 31) * (large_img.shape[1] - 31) * 32 * 32, 8_000_000)
        for mode, cv_mode in (
            ("ccoeff_normed", cv2.TM_CCOEFF_NORMED),
            ("ccorr_normed", cv2.TM_CCORR_NORMED),
        ):
            lg_t6 = match_template_ncc(large_img, patch, mode=mode)
            lg_cv = cv2.matchTemplate(large_img, patch, cv_mode)
            self.assertLess(float(np.max(np.abs(lg_t6 - lg_cv))), 1e-4)

        # 4. Linear illumination invariance: NCC unchanged under 0.6*I + 40 while SSD spikes
        base_gray = cv2.cvtColor(self.grid1.warped, cv2.COLOR_BGR2GRAY)[:48, :48].astype(np.float32)
        shifted = base_gray * 0.6 + 40.0
        ncc_before = float(match_template_ncc(base_gray, base_gray, mode="ccoeff_normed")[0, 0])
        ncc_after = float(match_template_ncc(shifted, base_gray, mode="ccoeff_normed")[0, 0])
        ssd_before = float(match_template_ssd(base_gray, base_gray)[0, 0])
        ssd_after = float(match_template_ssd(shifted, base_gray)[0, 0])
        self.assertAlmostEqual(ncc_before, 1.0, delta=1e-4)
        self.assertAlmostEqual(ncc_after, 1.0, delta=1e-4)
        self.assertEqual(ssd_before, 0.0)
        self.assertGreater(ssd_after, 100_000.0)

    def test_morphology_exact_match_with_opencv(self):
        bin_img = self.grid1.warped_binary[:180, :180]
        gray_img = cv2.cvtColor(self.grid2.warped, cv2.COLOR_BGR2GRAY)[:180, :180]

        for img in (bin_img, gray_img):
            for ksize in ((3, 3), (5, 5)):
                for shape, cv_shape in (
                    ("rect", cv2.MORPH_RECT),
                    ("ellipse", cv2.MORPH_ELLIPSE),
                    ("cross", cv2.MORPH_CROSS),
                ):
                    k_t6 = make_structuring_element(shape, ksize)
                    k_cv = cv2.getStructuringElement(cv_shape, ksize)
                    np.testing.assert_array_equal(k_t6, k_cv)
                    np.testing.assert_array_equal(erode(img, k_t6), cv2.erode(img, k_cv))
                    np.testing.assert_array_equal(dilate(img, k_t6), cv2.dilate(img, k_cv))
                    np.testing.assert_array_equal(
                        opening(img, k_t6),
                        cv2.morphologyEx(img, cv2.MORPH_OPEN, k_cv),
                    )
                    np.testing.assert_array_equal(
                        closing(img, k_t6),
                        cv2.morphologyEx(img, cv2.MORPH_CLOSE, k_cv),
                    )

    def test_connected_components_and_stats_exact_match_with_opencv(self):
        def _assert_ccl_equivalent(n_t6, lbl_t6, n_cv, lbl_cv, st_t6=None, st_cv=None, cen_t6=None, cen_cv=None):
            self.assertEqual(n_t6, n_cv)
            # Check exact 1-to-1 partition bijection (OpenCV 5 BBDT/Spaghetti can permute
            # 8-connected label IDs relative to strict raster order while preserving components)
            pairs = np.unique(np.stack((lbl_t6.ravel(), lbl_cv.ravel()), axis=1), axis=0)
            self.assertEqual(len(pairs), n_t6)
            self.assertEqual(len(np.unique(pairs[:, 0])), n_t6)
            self.assertEqual(len(np.unique(pairs[:, 1])), n_cv)
            mapping = np.zeros(n_t6, dtype=np.int32)
            mapping[pairs[:, 0]] = pairs[:, 1]
            self.assertEqual(int(mapping[0]), 0)
            np.testing.assert_array_equal(mapping[lbl_t6], lbl_cv)
            if st_t6 is not None and st_cv is not None:
                inv_map = np.zeros(n_cv, dtype=np.int32)
                inv_map[pairs[:, 1]] = pairs[:, 0]
                np.testing.assert_array_equal(st_t6[inv_map], st_cv)
            if cen_t6 is not None and cen_cv is not None:
                inv_map = np.zeros(n_cv, dtype=np.int32)
                inv_map[pairs[:, 1]] = pairs[:, 0]
                np.testing.assert_allclose(cen_t6[inv_map], cen_cv, atol=1e-5)

        cell = self.grid1.warped_binary[:48, :48]
        full = self.grid2.warped_binary

        for img in (cell, full):
            for conn in (4, 8):
                n_plain, lbl_plain = connected_components(img, connectivity=conn)
                n_cv, lbl_cv, st_cv, cen_cv = cv2.connectedComponentsWithStats(img, connectivity=conn)
                _assert_ccl_equivalent(n_plain, lbl_plain, n_cv, lbl_cv)

                n_t6, lbl_t6, st_t6, cen_t6 = connected_components_with_stats(img, connectivity=conn)
                _assert_ccl_equivalent(n_t6, lbl_t6, n_cv, lbl_cv, st_t6, st_cv, cen_t6, cen_cv)

        # Edge case: all-zero empty image
        empty = np.zeros((32, 32), dtype=np.uint8)
        n_e, lbl_e, st_e, cen_e = connected_components_with_stats(empty, connectivity=8)
        n_ecv, lbl_ecv, st_ecv, cen_ecv = cv2.connectedComponentsWithStats(empty, connectivity=8)
        _assert_ccl_equivalent(n_e, lbl_e, n_ecv, lbl_ecv, st_e, st_ecv, cen_e, cen_ecv)

    def test_live_t6_engine_switch_end_to_end(self):
        from ar_wordsearch.__main__ import build_arg_parser
        from ar_wordsearch.ar_overlay import (
            AROverlayCache,
            PoseSmoother,
            build_word_color_map,
            draw_status_bar,
            project_ar_overlay,
        )
        from ar_wordsearch.from_scratch import is_t6_engine, set_t6_engine
        from ar_wordsearch.grid import detect_grid
        from ar_wordsearch.ocr import TemplateBank
        from ar_wordsearch.preprocess import preprocess
        from ar_wordsearch.search import load_words, solve_grid_with_orientation
        from ar_wordsearch.tracking import GridTracker, TrackerConfig

        parser = build_arg_parser()
        self.assertEqual(parser.parse_args([]).engine, "cv")
        self.assertEqual(parser.parse_args(["--engine", "t6"]).engine, "t6")

        words = load_words(DATA_DIR / "words.txt")
        _, binary, scale = preprocess(self.ex2)

        try:
            set_t6_engine(True)
            self.assertTrue(is_t6_engine())

            grid = detect_grid(self.ex2, binary, scale)
            self.assertIsNotNone(grid)
            self.assertEqual((grid.rows, grid.cols), (12, 12))

            sol = solve_grid_with_orientation(grid, words, self.bank, use_secondary_features=True)
            self.assertEqual(sol.found_count, 8)
            self.assertFalse(sol.outcomes["ROBOT"].found)

            tracker = GridTracker(words, bank=self.bank, config=TrackerConfig(lock_frames=1, vote_frames=1))
            res = tracker.update(self.ex2, binary, scale)
            self.assertIsNotNone(res.t3_result)
            self.assertEqual(res.t3_result.found_count, 8)
            # Exercise live T6 TRACK step (RANSAC homography + occlusion check warp)
            res_track = tracker.update(self.ex2, binary, scale)
            self.assertEqual(res_track.state.value, "TRACK")
            self.assertIsNotNone(res_track.corners)

            warped_w = res.cols * res.cell_size
            warped_h = res.rows * res.cell_size
            smoother = PoseSmoother()
            sm_corners, _, H_r2c = smoother.update(res.corners, warped_w, warped_h)
            cache = AROverlayCache()
            ov_bgr, ov_alpha, color_map = cache.get_overlay(
                res.rows, res.cols, res.cell_size, words, res.t3_result.unrotated_outcomes
            )
            ar_frame = project_ar_overlay(self.ex2, ov_bgr, ov_alpha, H_r2c, sm_corners, None)
            self.assertFalse(np.array_equal(ar_frame, self.ex2))

            bar_frame = draw_status_bar(
                ar_frame, words, res.t3_result.outcomes, color_map, res.state, 10.0, engine="t6"
            )
            self.assertGreater(bar_frame.shape[0], ar_frame.shape[0])
            self.assertEqual(bar_frame.shape[1], ar_frame.shape[1])
            self.assertEqual(len(build_word_color_map(words)), len(words))
        finally:
            set_t6_engine(False)
        self.assertFalse(is_t6_engine())


if __name__ == "__main__":
    unittest.main()
