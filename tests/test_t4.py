import math
import unittest
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.eval_t4 import _warp_onto_canvas
from ar_wordsearch.ocr import TemplateBank
from ar_wordsearch.preprocess import preprocess
from ar_wordsearch.search import load_words, solve_grid_with_orientation
from ar_wordsearch.tracking import (
    GridTracker,
    TrackerConfig,
    TrackerState,
    detect_grid_robust,
    illumination_normalize,
    measure_sharpness,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestT4TrackingAndRobustness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = TemplateBank()
        cls.words = load_words(DATA_DIR / "words.txt")
        cls.ex1 = cv2.imread(str(DATA_DIR / "example_1.png"))
        cls.ex2 = cv2.imread(str(DATA_DIR / "example_2.jpg"))
        assert cls.ex1 is not None and cls.ex2 is not None

    def test_explicit_5_state_lifecycle_and_recovery(self):
        tracker = GridTracker(
            self.words, bank=self.bank, config=TrackerConfig(lock_frames=2, vote_frames=2)
        )
        self.assertEqual(tracker.state, TrackerState.SEARCH)

        # 1. Blank frame stays in SEARCH
        blank = np.full((720, 1280, 3), 235, dtype=np.uint8)
        _, b_blank, s_blank = preprocess(blank)
        res = tracker.update(blank, b_blank, s_blank)
        self.assertEqual(res.state, TrackerState.SEARCH)

        # 2. Steady puzzle frames advance SEARCH -> LOCK -> READ -> TRACK
        frame = _warp_onto_canvas(self.ex2, (1280, 720))
        _, b, s = preprocess(frame)
        seen_states = [TrackerState.SEARCH]
        for _ in range(6):
            res = tracker.update(frame, b, s)
            if res.state != seen_states[-1]:
                seen_states.append(res.state)
        self.assertEqual(
            seen_states,
            [TrackerState.SEARCH, TrackerState.LOCK, TrackerState.READ, TrackerState.TRACK],
        )
        self.assertIsNotNone(res.t3_result)
        self.assertEqual(res.t3_result.found_count, 8)
        self.assertEqual(res.t3_result.outcomes["ROBOT"].status, "not_found")

        # 3. Suddenly removing paper triggers LOST, then returns to SEARCH
        res_lost = tracker.update(blank, b_blank, s_blank)
        self.assertEqual(res_lost.state, TrackerState.LOST)
        res_search = tracker.update(blank, b_blank, s_blank)
        self.assertEqual(res_search.state, TrackerState.SEARCH)

        # 4. Manual reset works cleanly
        tracker.reset()
        self.assertEqual(tracker.state, TrackerState.SEARCH)

    def test_lk_tracking_full_detection_under_20_percent_and_cached_search(self):
        tracker = GridTracker(
            self.words, bank=self.bank, config=TrackerConfig(lock_frames=2, vote_frames=3)
        )
        for i in range(35):
            if i < 6:
                tx, ty, ang = 0.0, 0.0, 0.0
            else:
                t = (i - 6) / 29.0
                tx = 45.0 * math.sin(2.0 * math.pi * t)
                ty = 20.0 * math.sin(4.0 * math.pi * t)
                ang = 12.0 * math.sin(2.0 * math.pi * t)
            frame = _warp_onto_canvas(self.ex2, (1280, 720), tx=tx, ty=ty, angle_deg=ang)
            _, b, s = preprocess(frame)
            res = tracker.update(frame, b, s)

        self.assertEqual(res.state, TrackerState.TRACK)
        self.assertLessEqual(tracker.full_detection_rate, 0.20)
        # Search should NOT re-run when voted letter matrix stays identical
        self.assertEqual(tracker.search_runs, 1)
        self.assertLess(res.reprojection_error, 3.0)

    def test_motion_blur_rejected_during_read(self):
        tracker = GridTracker(
            self.words, bank=self.bank, config=TrackerConfig(lock_frames=2, vote_frames=2)
        )
        sharp_frame = _warp_onto_canvas(self.ex2, (1280, 720))
        _, b_sharp, s_sharp = preprocess(sharp_frame)

        # Advance to READ (frame 1 -> LOCK, frame 2 -> READ)
        tracker.update(sharp_frame, b_sharp, s_sharp)
        res = tracker.update(sharp_frame, b_sharp, s_sharp)
        self.assertEqual(res.state, TrackerState.READ)

        # Heavy motion-blurred frame must be rejected and must NOT advance voting
        kernel = np.zeros((21, 21), dtype=np.float32)
        kernel[10, :] = 1.0 / 21.0
        blurry_frame = cv2.filter2D(sharp_frame, -1, kernel)
        _, b_blur, s_blur = preprocess(blurry_frame)
        res_blur = tracker.update(blurry_frame, b_blur, s_blur)
        self.assertTrue(res_blur.is_blurry)
        self.assertEqual(res_blur.state, TrackerState.READ)
        self.assertEqual(tracker.search_runs, 0)
        self.assertLess(
            measure_sharpness(cv2.cvtColor(blurry_frame, cv2.COLOR_BGR2GRAY)),
            measure_sharpness(cv2.cvtColor(sharp_frame, cv2.COLOR_BGR2GRAY)),
        )

    def test_partial_occlusion_25_percent_stays_in_track(self):
        tracker = GridTracker(
            self.words,
            bank=self.bank,
            config=TrackerConfig(lock_frames=2, vote_frames=2, cell_check_interval=1),
        )
        base_frame = _warp_onto_canvas(self.ex2, (1280, 720))
        _, b0, s0 = preprocess(base_frame)
        res = None
        for _ in range(5):
            res = tracker.update(base_frame, b0, s0)
        self.assertEqual(res.state, TrackerState.TRACK)
        self.assertIsNotNone(res.corners)

        # Cover ~25% of grid area with an occluder over 8 slightly moving frames
        c = res.corners
        x_min, y_min = int(c[:, 0].min()), int(c[:, 1].min())
        x_max, y_max = int(c[:, 0].max()), int(c[:, 1].max())
        ox0 = int(x_max - (x_max - x_min) * 0.5)
        oy0 = int(y_max - (y_max - y_min) * 0.5)

        for step in range(8):
            frame = _warp_onto_canvas(self.ex2, (1280, 720), tx=float(step * 2), ty=0.0)
            cv2.rectangle(frame, (ox0 + step * 2, oy0), (x_max + step * 2, y_max), (120, 140, 185), -1)
            _, b, s = preprocess(frame)
            res = tracker.update(frame, b, s)
            self.assertEqual(res.state, TrackerState.TRACK)

        self.assertIsNotNone(res.occluded_cells)
        self.assertGreater(res.occlusion_ratio, 0.12)
        self.assertLess(res.occlusion_ratio, 0.40)

    def test_uneven_lighting_and_shadow_normalization(self):
        h, w = self.ex2.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        shadow_mask = np.ones((h, w), dtype=np.float32)
        shadow_mask[xx + 0.5 * yy < 0.72 * w] = 0.22
        shadow_mask = cv2.GaussianBlur(shadow_mask, (15, 15), 4.0)
        shadowed = np.clip(self.ex2.astype(np.float32) * shadow_mask[:, :, None], 0, 255).astype(np.uint8)

        norm = illumination_normalize(cv2.cvtColor(shadowed, cv2.COLOR_BGR2GRAY))
        self.assertEqual(norm.shape, (h, w))

        _, b, s = preprocess(shadowed)
        # Without illumination normalization, hard cast shadow breaks T2 detection
        grid_raw = detect_grid_robust(shadowed, b, s, use_illumination_norm=False)
        self.assertIsNone(grid_raw)

        # With morphological-closing illumination normalization, detection & OCR succeed
        grid = detect_grid_robust(shadowed, b, s, use_illumination_norm=True)
        self.assertIsNotNone(grid)
        self.assertEqual((grid.rows, grid.cols), (12, 12))
        sol = solve_grid_with_orientation(grid, self.words, self.bank, use_secondary_features=True)
        self.assertEqual(sol.found_count, 8)
        self.assertEqual(sol.outcomes["ROBOT"].status, "not_found")

    def test_continuous_360_degree_rotation_stays_in_track(self):
        tracker = GridTracker(
            self.words, bank=self.bank, config=TrackerConfig(lock_frames=2, vote_frames=2)
        )
        f0 = _warp_onto_canvas(self.ex2, (1280, 720), angle_deg=0.0, scale=0.92)
        _, b0, s0 = preprocess(f0)
        res = None
        for _ in range(5):
            res = tracker.update(f0, b0, s0)
        self.assertEqual(res.state, TrackerState.TRACK)

        for step in range(1, 73):
            f = _warp_onto_canvas(self.ex2, (1280, 720), angle_deg=step * 5.0, scale=0.92)
            _, b, s = preprocess(f)
            res = tracker.update(f, b, s)
            self.assertEqual(res.state, TrackerState.TRACK, f"Lost track at angle {step * 5} deg")

        self.assertLessEqual(tracker.full_detection_rate, 0.15)

    def test_paper_replacement_detected_and_reacquired(self):
        tracker = GridTracker(
            self.words,
            bank=self.bank,
            config=TrackerConfig(lock_frames=2, vote_frames=2, cell_check_interval=2),
        )
        frame1 = _warp_onto_canvas(self.ex1, (1280, 720))
        frame2 = _warp_onto_canvas(self.ex2, (1280, 720))

        _, b1, s1 = preprocess(frame1)
        res = None
        for _ in range(6):
            res = tracker.update(frame1, b1, s1)
        self.assertEqual(res.state, TrackerState.TRACK)
        self.assertEqual((res.rows, res.cols), (10, 10))

        _, b2, s2 = preprocess(frame2)
        triggered = False
        for _ in range(12):
            res = tracker.update(frame2, b2, s2)
            if res.paper_replaced or res.state in (TrackerState.LOST, TrackerState.SEARCH):
                triggered = True
        self.assertTrue(triggered)
        self.assertEqual(res.state, TrackerState.TRACK)
        self.assertEqual((res.rows, res.cols), (12, 12))
        self.assertIsNotNone(res.t3_result)
        self.assertEqual(res.t3_result.found_count, 8)

    def test_track_refinement_recovers_words_when_hand_steadies(self):
        # Start with 3 interior cells of CAMERA obscured so the tracker enters TRACK
        # at 12x12 with only 7/8 present words found, then feed clean steady frames.
        sharp_frame = _warp_onto_canvas(self.ex2, (1280, 720))
        _, b0, s0 = preprocess(sharp_frame)
        g0 = detect_grid_robust(sharp_frame, b0, s0)
        self.assertIsNotNone(g0)
        sol_ref = solve_grid_with_orientation(g0, self.words, self.bank, use_secondary_features=True)
        cam_cells = sol_ref.unrotated_outcomes["CAMERA"].matches[0].cells

        soft_frame = sharp_frame.copy()
        for (rr, cc) in cam_cells[:3]:
            ix, iy = g0.cells[rr][cc].image_center
            x0, y0 = max(0, int(ix) - 14), max(0, int(iy) - 14)
            x1, y1 = min(1280, int(ix) + 14), min(720, int(iy) + 14)
            cv2.rectangle(soft_frame, (x0, y0), (x1, y1), (245, 245, 245), -1)

        tracker = GridTracker(
            self.words,
            bank=self.bank,
            config=TrackerConfig(
                lock_frames=2,
                vote_frames=2,
                track_refine_interval=6,
                track_refine_max_votes=6,
                track_refine_max_shift=5.0,
                track_refine_min_sharpness_gain=1.0,
            ),
        )
        _, b_soft, s_soft = preprocess(soft_frame)
        res = None
        for _ in range(5):
            res = tracker.update(soft_frame, b_soft, s_soft)
        self.assertEqual(res.state, TrackerState.TRACK)
        self.assertEqual((res.rows, res.cols), (12, 12))
        initial_found = res.t3_result.found_count
        self.assertLess(initial_found, 8)

        # Moving frames (shift > 5px) must NOT trigger refinement
        _, b_sharp, s_sharp = preprocess(sharp_frame)
        for step in range(1, 8):
            moved = _warp_onto_canvas(self.ex2, (1280, 720), tx=float(step * 8))
            _, bm, sm = preprocess(moved)
            res = tracker.update(moved, bm, sm)
        self.assertEqual(tracker.refine_runs, 0)

        # Occluded frames (> 8% occluded) must NOT trigger refinement
        c = res.corners
        x_min, y_min = int(c[:, 0].min()), int(c[:, 1].min())
        x_max, y_max = int(c[:, 0].max()), int(c[:, 1].max())
        occ_frame = sharp_frame.copy()
        cv2.rectangle(occ_frame, ((x_min + x_max) // 2, (y_min + y_max) // 2), (x_max, y_max), (120, 140, 185), -1)
        _, b_occ, s_occ = preprocess(occ_frame)
        tracker_occ = GridTracker(
            self.words,
            bank=self.bank,
            config=TrackerConfig(
                lock_frames=2,
                vote_frames=2,
                cell_check_interval=1,
                track_refine_interval=4,
                track_refine_min_sharpness_gain=1.0,
            ),
        )
        for _ in range(5):
            tracker_occ.update(soft_frame, b_soft, s_soft)
        for _ in range(6):
            tracker_occ.update(occ_frame, b_occ, s_occ)
        self.assertEqual(tracker_occ.refine_runs, 0)

        # Steady sharp frames recover all 8/8 words automatically in TRACK without resetting
        tracker_ok = GridTracker(
            self.words,
            bank=self.bank,
            config=TrackerConfig(
                lock_frames=2,
                vote_frames=2,
                track_refine_interval=6,
                track_refine_max_votes=6,
                track_refine_max_shift=5.0,
                track_refine_min_sharpness_gain=1.0,
            ),
        )
        for _ in range(5):
            res = tracker_ok.update(soft_frame, b_soft, s_soft)
        self.assertEqual(res.state, TrackerState.TRACK)
        self.assertLess(res.t3_result.found_count, 8)
        for _ in range(30):
            res = tracker_ok.update(sharp_frame, b_sharp, s_sharp)
            self.assertEqual(res.state, TrackerState.TRACK)
        self.assertGreaterEqual(tracker_ok.refine_runs, 1)
        self.assertLessEqual(tracker_ok.full_detection_rate, 0.20)
        self.assertEqual(res.t3_result.found_count, 8)
        self.assertEqual(res.t3_result.outcomes["ROBOT"].status, "not_found")


if __name__ == "__main__":
    unittest.main()
