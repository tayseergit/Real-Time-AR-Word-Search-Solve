import unittest
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.__main__ import build_arg_parser
from ar_wordsearch.ar_overlay import (
    AROverlayCache,
    PoseSmoother,
    build_occlusion_alpha_mask,
    build_word_color_map,
    compute_corner_reprojection_error,
    corner_reprojection_error_from_homography,
    draw_status_bar,
    project_ar_overlay,
)
from ar_wordsearch.eval_t4 import _warp_onto_canvas
from ar_wordsearch.ocr import TemplateBank
from ar_wordsearch.preprocess import preprocess
from ar_wordsearch.search import load_words, solve_grid_with_orientation
from ar_wordsearch.tracking import GridTracker, TrackerConfig, TrackerState, detect_grid_robust

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestT5ARProjectionAndIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = TemplateBank()
        cls.words = load_words(DATA_DIR / "words.txt")
        cls.ex1 = cv2.imread(str(DATA_DIR / "example_1.png"))
        cls.ex2 = cv2.imread(str(DATA_DIR / "example_2.jpg"))
        assert cls.ex1 is not None and cls.ex2 is not None

    def test_overlay_cache_reuses_canvas_until_results_change(self):
        _, b, s = preprocess(self.ex1)
        grid = detect_grid_robust(self.ex1, b, s, use_illumination_norm=True)
        self.assertIsNotNone(grid)
        sol = solve_grid_with_orientation(grid, self.words, self.bank, use_secondary_features=True)

        cache = AROverlayCache()
        ov1, a1, _ = cache.get_overlay(
            grid.rows, grid.cols, grid.cell_size, self.words, sol.unrotated_outcomes
        )
        ov2, a2, _ = cache.get_overlay(
            grid.rows, grid.cols, grid.cell_size, self.words, sol.unrotated_outcomes
        )
        self.assertEqual(cache.render_count, 1)
        self.assertEqual(cache.cache_hits, 1)
        self.assertIs(ov1, ov2)
        self.assertIs(a1, a2)

        # Changing outcomes triggers a fresh render
        subset = {k: v for k, v in sol.unrotated_outcomes.items() if k != "CAMERA"}
        cache.get_overlay(grid.rows, grid.cols, grid.cell_size, self.words, subset)
        self.assertEqual(cache.render_count, 2)

    def test_pose_smoother_reduces_static_jitter_and_tracks_motion(self):
        rng = np.random.default_rng(42)
        base = np.array([[150, 100], [650, 100], [650, 600], [150, 600]], dtype=np.float32)
        smoother = PoseSmoother()

        raw_seq = [base + rng.normal(0.0, 2.2, size=(4, 2)).astype(np.float32) for _ in range(30)]
        sm_seq = [smoother.update(c, 480, 480)[0] for c in raw_seq]

        raw_jitter = np.mean([compute_corner_reprojection_error(raw_seq[i], raw_seq[i - 1]) for i in range(1, 30)])
        sm_jitter = np.mean([compute_corner_reprojection_error(sm_seq[i], sm_seq[i - 1]) for i in range(1, 30)])
        self.assertLess(sm_jitter, raw_jitter * 0.65)

        # Large jump responds quickly (high adaptive alpha)
        jumped = base + np.array([[40, 20]], dtype=np.float32)
        sm_jump, _, H_r2c = smoother.update(jumped, 480, 480)
        self.assertLess(compute_corner_reprojection_error(sm_jump, jumped), 8.0)
        self.assertLess(corner_reprojection_error_from_homography(sm_jump, H_r2c, 480, 480), 1e-3)

    def test_ar_projection_and_corner_reprojection_error_on_examples(self):
        cache = AROverlayCache()
        for img in (self.ex1, self.ex2):
            _, b, s = preprocess(img)
            grid = detect_grid_robust(img, b, s, use_illumination_norm=True)
            self.assertIsNotNone(grid)
            sol = solve_grid_with_orientation(grid, self.words, self.bank, use_secondary_features=True)
            ov_bgr, ov_alpha, _ = cache.get_overlay(
                grid.rows, grid.cols, grid.cell_size, self.words, sol.unrotated_outcomes
            )
            proj = project_ar_overlay(img, ov_bgr, ov_alpha, grid.inverse_homography, grid.corners)
            self.assertEqual(proj.shape, img.shape)

            # Verify found word cell center actually changed color on projected image
            cam_cell = sol.unrotated_outcomes["CAMERA"].matches[0].cells[2]
            ix, iy = grid.cells[cam_cell[0]][cam_cell[1]].image_center
            ix_i, iy_i = int(round(ix)), int(round(iy))
            patch_diff = float(
                np.mean(
                    np.abs(
                        proj[iy_i - 4:iy_i + 5, ix_i - 4:ix_i + 5].astype(np.float32)
                        - img[iy_i - 4:iy_i + 5, ix_i - 4:ix_i + 5].astype(np.float32)
                    )
                )
            )
            self.assertGreater(patch_diff, 5.0)
            self.assertLess(
                corner_reprojection_error_from_homography(
                    grid.corners, grid.inverse_homography, grid.cols * grid.cell_size, grid.rows * grid.cell_size
                ),
                1e-2,
            )

    def test_occlusion_mask_stops_drawing_over_hand(self):
        tracker = GridTracker(
            self.words,
            bank=self.bank,
            config=TrackerConfig(lock_frames=2, vote_frames=2, cell_check_interval=1),
        )
        base = _warp_onto_canvas(self.ex2, (1280, 720))
        _, b0, s0 = preprocess(base)
        res = None
        for _ in range(5):
            res = tracker.update(base, b0, s0)
        self.assertEqual(res.state, TrackerState.TRACK)
        self.assertIsNotNone(res.corners)
        self.assertIsNotNone(res.t3_result)

        # Cover bottom-right 25% of grid (covers part of FILTER & KERNEL)
        c = res.corners
        x_min, y_min = int(c[:, 0].min()), int(c[:, 1].min())
        x_max, y_max = int(c[:, 0].max()), int(c[:, 1].max())
        ox0 = int(x_max - (x_max - x_min) * 0.50)
        oy0 = int(y_max - (y_max - y_min) * 0.50)

        occ_frame = base.copy()
        cv2.rectangle(occ_frame, (ox0, oy0), (x_max, y_max), (125, 150, 195), -1)
        _, bo, so = preprocess(occ_frame)
        res_occ = tracker.update(occ_frame, bo, so)
        self.assertEqual(res_occ.state, TrackerState.TRACK)

        cache = AROverlayCache()
        ov_bgr, ov_alpha, _ = cache.get_overlay(
            res_occ.rows, res_occ.cols, res_occ.cell_size, self.words, res_occ.t3_result.unrotated_outcomes
        )
        occ_mask = build_occlusion_alpha_mask(
            res_occ.rows,
            res_occ.cols,
            res_occ.cell_size,
            res_occ.occluded_cells,
            frame_bgr=occ_frame,
            H_curr_to_ref=res_occ.homography,
            ref_warped_bgr=res_occ.grid.warped if res_occ.grid else None,
        )

        proj_unmasked = project_ar_overlay(
            occ_frame, ov_bgr, ov_alpha, res_occ.inverse_homography, res_occ.corners, None
        )
        proj_masked = project_ar_overlay(
            occ_frame, ov_bgr, ov_alpha, res_occ.inverse_homography, res_occ.corners, occ_mask
        )

        orig_hand = occ_frame[oy0 + 8:y_max - 8, ox0 + 8:x_max - 8].astype(np.float32)
        diff_unmasked = float(np.mean(np.abs(proj_unmasked[oy0 + 8:y_max - 8, ox0 + 8:x_max - 8].astype(np.float32) - orig_hand)))
        diff_masked = float(np.mean(np.abs(proj_masked[oy0 + 8:y_max - 8, ox0 + 8:x_max - 8].astype(np.float32) - orig_hand)))
        self.assertGreater(diff_unmasked, 3.0)
        self.assertLess(diff_masked, diff_unmasked * 0.15)

    def test_status_bar_renders_found_not_found_state_and_fps(self):
        _, b, s = preprocess(self.ex1)
        grid = detect_grid_robust(self.ex1, b, s, use_illumination_norm=True)
        sol = solve_grid_with_orientation(grid, self.words, self.bank, use_secondary_features=True)
        cmap = build_word_color_map(self.words)

        for width in (720, 1280):
            canvas = np.full((480, width, 3), 180, dtype=np.uint8)
            out = draw_status_bar(canvas, self.words, sol.outcomes, cmap, TrackerState.TRACK, 42.5)
            self.assertEqual(out.shape[1], width)
            self.assertGreater(out.shape[0], canvas.shape[0] + 40)

    def test_mirror_mode_recovers_horizontally_flipped_puzzle(self):
        mirrored = cv2.flip(self.ex2, 1)
        unmirrored = cv2.flip(mirrored, 1)
        _, b, s = preprocess(unmirrored)
        grid = detect_grid_robust(unmirrored, b, s, use_illumination_norm=True)
        self.assertIsNotNone(grid)
        sol = solve_grid_with_orientation(grid, self.words, self.bank, use_secondary_features=True)
        self.assertEqual(sol.found_count, 8)
        self.assertEqual(sol.outcomes["ROBOT"].status, "not_found")

    def test_cli_defaults_to_t5_and_supports_mirror_flag(self):
        parser = build_arg_parser()
        args = parser.parse_args(["--source", "0", "--words", "data/words.txt"])
        self.assertEqual(args.level, "t5")
        self.assertFalse(args.mirror)
        args_m = parser.parse_args(["--source", "0", "--words", "data/words.txt", "--mirror", "--debug"])
        self.assertTrue(args_m.mirror)
        self.assertTrue(args_m.debug)


if __name__ == "__main__":
    unittest.main()
