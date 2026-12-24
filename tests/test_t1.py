import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.__main__ import build_arg_parser, fit_display_frame
from ar_wordsearch.eval_t3 import GROUND_TRUTH
from ar_wordsearch.experiments import (
    add_motion_blur,
    add_noise,
    add_uneven_lighting,
    compare,
    load_images,
)
from ar_wordsearch.grid import detect_grid
from ar_wordsearch.ocr import TemplateBank, read_grid
from ar_wordsearch.preprocess import apply_filter, apply_threshold, preprocess
from ar_wordsearch.profiler import Profiler
from ar_wordsearch.search import load_words
from ar_wordsearch.settings import PreprocessSettings
from ar_wordsearch.source import (
    VideoSource,
    _LatestFrameGrabber,
    clamp_live_resolution,
    is_live_source,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


class TestT1VideoPipelineAndPreprocessing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ex2 = cv2.imread(str(DATA_DIR / "example_2.jpg"))
        assert cls.ex2 is not None
        cls.bank = TemplateBank()

    def test_video_source_folder_and_video_file_same_interface(self):
        # Image folder interface
        src_dir = VideoSource(str(DATA_DIR))
        try:
            ok, frame = src_dir.read()
            self.assertTrue(ok)
            self.assertIsNotNone(frame)
            self.assertEqual(frame.ndim, 3)
        finally:
            src_dir.release()

        # Temporary video file interface
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "test_clip.avi"
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(str(vid_path), fourcc, 15.0, (320, 240))
            try:
                for val in (50, 120, 200):
                    writer.write(np.full((240, 320, 3), val, dtype=np.uint8))
            finally:
                writer.release()

            src_vid = VideoSource(str(vid_path))
            frames_read = 0
            try:
                while True:
                    ok, frame = src_vid.read()
                    if not ok:
                        break
                    self.assertEqual(frame.shape, (240, 320, 3))
                    frames_read += 1
            finally:
                src_vid.release()
            self.assertEqual(frames_read, 3)

    def test_video_source_single_image_file(self):
        src = VideoSource(str(DATA_DIR / "example_1.png"))
        try:
            self.assertIsNone(src.cap)
            self.assertEqual(len(src.images), 1)
            self.assertFalse(src.is_live)
            ok1, frame1 = src.read()
            self.assertTrue(ok1)
            self.assertIsNotNone(frame1)
            self.assertEqual(frame1.ndim, 3)
            ok2, frame2 = src.read()
            self.assertFalse(ok2)
            self.assertIsNone(frame2)
        finally:
            src.release()

    def test_profiler_tracks_median_fps_and_stages(self):
        prof = Profiler(window=10)
        for _ in range(4):
            prof.tick()
            with prof.stage("work"):
                time.sleep(0.005)
        self.assertGreater(prof.fps(), 0.0)
        lines = prof.report()
        self.assertTrue(any(line.startswith("FPS:") for line in lines))
        self.assertTrue(any(line.startswith("work:") for line in lines))

    def test_preprocess_all_filters_and_thresholds(self):
        for filt in ("gaussian", "median", "bilateral"):
            for thresh in ("adaptive", "otsu"):
                small, binary, scale = preprocess(
                    self.ex2, width=480, filter_name=filt, threshold=thresh
                )
                self.assertEqual(small.shape[:2], binary.shape)
                self.assertLessEqual(small.shape[1], 480)
                self.assertGreater(scale, 0.0)
                self.assertEqual(binary.dtype, np.uint8)

    def test_synthetic_noise_motion_blur_and_uneven_lighting(self):
        pat = np.random.default_rng(0).standard_normal((*self.ex2.shape[:2], 1), dtype=np.float32)
        noisy = add_noise(self.ex2, 20, pat)
        self.assertEqual(noisy.shape, self.ex2.shape)
        self.assertGreater(float(np.mean(np.abs(noisy.astype(np.float32) - self.ex2.astype(np.float32)))), 5.0)

        blurred = add_motion_blur(self.ex2, 11, 0)
        sharp_orig = cv2.Laplacian(cv2.cvtColor(self.ex2, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        sharp_blur = cv2.Laplacian(cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        self.assertLess(sharp_blur, sharp_orig)

        uneven = add_uneven_lighting(self.ex2)
        self.assertEqual(uneven.shape, self.ex2.shape)
        # Adaptive threshold must outperform Otsu on OCR accuracy under uneven lighting
        _, b_ref, s_ref = preprocess(self.ex2)
        ref_grid = detect_grid(self.ex2, b_ref, s_ref)
        self.assertIsNotNone(ref_grid)
        warped = cv2.warpPerspective(
            uneven,
            ref_grid.homography,
            (ref_grid.cols * ref_grid.cell_size, ref_grid.rows * ref_grid.cell_size),
        )
        w_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        gt = GROUND_TRUTH["example_2.jpg"]

        accs = {}
        for thresh in ("otsu", "adaptive"):
            s = PreprocessSettings(filter_name="gaussian", threshold=thresh)
            b_th = apply_threshold(apply_filter(w_gray, s), s)
            res = read_grid(b_th, ref_grid.rows, ref_grid.cols, self.bank, use_secondary_features=True)
            correct = sum(
                1 for r in range(len(gt)) for c in range(len(gt[0]))
                if res.cells[r][c].letter == gt[r][c]
            )
            accs[thresh] = correct / float(len(gt) * len(gt[0]))

        self.assertGreater(accs["adaptive"], accs["otsu"])

        # Compare helper returns finite PSNR and positive timings
        _, _, _, _, total_ms, filter_ms, psnr = compare(
            self.ex2, PreprocessSettings(), sigma=15, seed=1, motion_length=5, uneven_lighting=True
        )
        self.assertGreater(total_ms, 0.0)
        self.assertGreater(filter_ms, 0.0)
        self.assertIsNotNone(psnr)

    def test_load_images_skips_solution_files(self):
        imgs = load_images(DATA_DIR)
        names = [p.name for p in imgs]
        self.assertIn("example_1.png", names)
        self.assertIn("example_2.jpg", names)
        self.assertFalse(any("_solution" in n for n in names))

    def test_root_words_txt_and_full_1280x720_cli_default(self):
        root_words = load_words(ROOT / "words.txt")
        self.assertEqual(len(root_words), 9)
        self.assertIn("CAMERA", root_words)
        self.assertIn("ROBOT", root_words)

        parser = build_arg_parser()
        args = parser.parse_args(["--source", "0", "--words", "words.txt"])
        self.assertFalse(args.square)
        self.assertEqual(args.level, "t5")
        self.assertEqual(args.backend, "auto")
        self.assertEqual(args.max_width, 1280)
        args_cam = parser.parse_args(["--source", "1", "--backend", "dshow", "--max-width", "960"])
        self.assertEqual(args_cam.backend, "dshow")
        self.assertEqual(args_cam.max_width, 960)

    def test_is_live_source_and_clamp_live_resolution(self):
        self.assertTrue(is_live_source("0"))
        self.assertTrue(is_live_source("2"))
        self.assertTrue(is_live_source("http://192.168.1.5:8080/video"))
        self.assertTrue(is_live_source("rtsp://127.0.0.1:8554/cam"))
        self.assertFalse(is_live_source("data"))
        self.assertFalse(is_live_source("sample.mp4"))

        hd = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertIs(clamp_live_resolution(hd, 1280), hd)

        fhd = np.zeros((1080, 1920, 3), dtype=np.uint8)
        clamped = clamp_live_resolution(fhd, 1280)
        self.assertEqual(clamped.shape, (720, 1280, 3))

    def test_fit_display_frame_scales_portrait_and_keeps_720p_untouched(self):
        hd = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertIs(fit_display_frame(hd), hd)

        portrait = np.zeros((2304, 1728, 3), dtype=np.uint8)
        fitted = fit_display_frame(portrait, max_w=1280, max_h=740)
        fh, fw = fitted.shape[:2]
        self.assertLessEqual(fh, 740)
        self.assertLessEqual(fw, 1280)
        orig_ratio = 1728.0 / 2304.0
        new_ratio = float(fw) / float(fh)
        self.assertLess(abs(orig_ratio - new_ratio), 0.01)

    def test_latest_frame_grabber_drops_stale_frames(self):
        class _FakeCap:
            def __init__(self):
                self.n = 0

            def read(self):
                time.sleep(0.005)
                self.n += 1
                return True, np.full((16, 16, 3), self.n % 255, dtype=np.uint8)

        fake = _FakeCap()
        grabber = _LatestFrameGrabber(fake)
        try:
            ok1, f1 = grabber.read(timeout=1.0)
            self.assertTrue(ok1)
            self.assertIsNotNone(f1)
            v1 = int(f1[0, 0, 0])

            # Simulate slow consumer (80ms) while camera keeps emitting frames every ~5ms
            time.sleep(0.08)
            ok2, f2 = grabber.read(timeout=1.0)
            self.assertTrue(ok2)
            v2 = int(f2[0, 0, 0])
            # Must have skipped stale intermediate frames instead of reading v1 + 1
            self.assertGreater(v2 - v1, 3)
        finally:
            grabber.stop()


if __name__ == "__main__":
    unittest.main()
