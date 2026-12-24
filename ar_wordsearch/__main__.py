import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2

from .ar_overlay import (
    AROverlayCache,
    PoseSmoother,
    build_occlusion_alpha_mask,
    build_word_color_map,
    draw_status_bar,
    project_ar_overlay,
    unrotate_bounds,
)
from .arabic_ocr import ArabicTemplateBank
from .arabic_render import has_arabic
from .debug import PreprocessControls
from .free_path import solve_grid_free_path_with_orientation
from .from_scratch import set_t6_engine
from .grid import detect_grid, draw_grid_overlay, draw_warped_grid
from .ocr import TemplateBank
from .preprocess import preprocess
from .profiler import Profiler
from .search import draw_t3_warped, load_words, solve_grid_with_orientation
from .settings import PreprocessSettings, load_latest_settings
from .source import VideoSource
from .tracking import GridTracker, TrackerConfig, TrackerState, binarize_warped, draw_t4_hud

WINDOW = "AR Word Search"
SNAPSHOTS = Path("snapshots")


def center_square(frame):
    height, width = frame.shape[:2]
    side = min(height, width)
    top = (height - side) // 2
    left = (width - side) // 2
    return frame[top:top + side, left:left + side]


def fit_display_frame(frame, max_w: int = 1280, max_h: int = 740):
    """Downscale oversized frames for display only (leaves <= 1280x740 untouched)."""
    if frame is None:
        return frame
    h, w = frame.shape[:2]
    if w <= max_w and h <= max_h:
        return frame
    scale = min(max_w / float(w), max_h / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _show_main_window(
    view,
    initialized: bool,
    last_size: tuple[int, int],
    max_w: int = 1280,
    max_h: int = 900,
) -> tuple[bool, tuple[int, int]]:
    """Display `view` in a resizable WINDOW_NORMAL window fitted to the screen."""
    if not initialized:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        initialized = True
    cv2.imshow(WINDOW, view)
    h, w = view.shape[:2]
    if w > max_w or h > max_h:
        scale = min(max_w / float(w), max_h / float(h))
        target = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    else:
        target = (w, h)
    if target != last_size:
        cv2.resizeWindow(WINDOW, target[0], target[1])
        last_size = target
    return initialized, last_size


def draw_stats(frame, lines):
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (10, 30 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)


def save_snapshot(frame, binary=None, settings=None):
    SNAPSHOTS.mkdir(exist_ok=True)
    stem = f"snap_{time.time_ns()}"
    path = SNAPSHOTS / f"{stem}.png"
    ok = cv2.imwrite(str(path), frame)
    if ok and binary is not None and settings is not None:
        binary_path = SNAPSHOTS / f"{stem}_binary.png"
        if cv2.imwrite(str(binary_path), binary):
            (SNAPSHOTS / f"{stem}.json").write_text(
                json.dumps(asdict(settings), indent=2), encoding="utf-8"
            )
        else:
            print(f"Failed to save {binary_path}")
    print(f"Saved {path}" if ok else f"Failed to save {path}")


def _close_window_safe(name: str) -> None:
    try:
        cv2.destroyWindow(name)
    except cv2.error:
        pass


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ar_wordsearch")
    parser.add_argument("--source", default="0",
                        help="camera index, video file or image folder")
    parser.add_argument("--words", help="path to words text file (used in t3+)")
    parser.add_argument("--lang", choices=("auto", "en", "ar"), default="auto",
                        help="puzzle alphabet language (auto-detected from words file by default)")
    parser.add_argument("--level", choices=("t1", "t2", "t3", "t4", "t5"), default="t5",
                        help="last processing stage to run (default: t5)")
    parser.add_argument("--mode", choices=("classic", "wasla"), default="classic",
                        help="word search mode: classic (straight lines) or wasla (free-path bending words)")
    parser.add_argument("--engine", choices=("cv", "t6"), default="cv",
                        help="algorithm backend: cv (OpenCV, fast) or t6 (T6 from-scratch pure NumPy)")
    parser.add_argument("--mirror", action="store_true",
                        help="horizontally flip input frames (for mirrored webcams)")
    parser.add_argument("--square", action="store_true",
                        help="crop webcam frames to a centered square instead of full 1280x720")
    parser.add_argument("--backend", choices=("auto", "dshow", "msmf", "any"), default="auto",
                        help="camera capture backend on Windows (default: auto -> DirectShow then fallback)")
    parser.add_argument("--max-width", type=int, default=1280,
                        help="max live frame dimension in pixels (downscales 1080p/4K phone streams)")
    parser.add_argument("--debug", action="store_true",
                        help="show diagnostic windows, telemetry, and live T1 controls")
    parser.add_argument("--resume-last", action="store_true",
                        help="start with the most recently saved T1 comparison settings")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    settings = PreprocessSettings()
    if args.resume_last:
        try:
            settings, settings_path = load_latest_settings(Path("results/t1"))
        except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
            parser.error(f"Cannot load last T1 settings: {error}")
        print(f"Loaded T1 settings from {settings_path}")

    video = VideoSource(args.source, backend=args.backend, max_live_dim=args.max_width)
    profiler = Profiler()
    debug_mode = args.debug
    controls = PreprocessControls(settings) if args.debug else None
    words = []
    if args.level in ("t3", "t4", "t5"):
        if args.words is not None:
            words_path = Path(args.words)
            if not words_path.is_file():
                parser.error(f"Words file not found: {args.words}")
            words = load_words(words_path, lang=args.lang)
            print(f"Loaded {len(words)} words from {words_path}")
        else:
            default_words = Path("data/words.txt")
            if default_words.is_file():
                words = load_words(default_words, lang=args.lang)
                print(f"Loaded {len(words)} words from {default_words}")
            else:
                print(f"Warning: default words file not found ({default_words}); running OCR without word list.")

    active_lang = args.lang
    if active_lang == "auto":
        active_lang = "ar" if any(has_arabic(w) for w in words) else "en"
    template_bank = None
    if args.level in ("t3", "t4", "t5"):
        template_bank = ArabicTemplateBank() if active_lang == "ar" else TemplateBank()
        print(f"Language mode: {active_lang}")

    engine = args.engine
    set_t6_engine(engine == "t6")
    if engine == "t6":
        print("Engine: T6 (from-scratch pure NumPy)")

    tracker = None
    smoother = None
    overlay_cache = None
    color_map = build_word_color_map(words)
    if args.level in ("t4", "t5"):
        cfg = (
            TrackerConfig(lock_frames=1, vote_frames=1, search_mode=args.mode)
            if video.images
            else TrackerConfig(search_mode=args.mode)
        )
        tracker = GridTracker(words, bank=template_bank, config=cfg)
    if args.level == "t5":
        smoother = PoseSmoother()
        overlay_cache = AROverlayCache()

    delay = 500 if video.images else 1
    single_image = len(video.images) == 1
    needs_redraw = False
    force_rerun = False
    paused = False
    path_index = 0
    frame = None
    binary = None
    last_t4_result = None
    window_shown = False
    last_win_size = (0, 0)

    try:
        while True:
            if not paused:
                with profiler.stage("read"):
                    ok, frame = video.read()
                if not ok:
                    break
                profiler.tick()

                if args.source.isdigit() and args.square:
                    frame = center_square(frame)
                if args.mirror:
                    frame = cv2.flip(frame, 1)

            if frame is not None and (not paused or debug_mode or needs_redraw or force_rerun):
                rerun_now = force_rerun
                force_rerun = False
                needs_redraw = False
                if controls is not None:
                    settings = controls.read()

                skip_preprocess = (
                    args.level == "t5"
                    and not debug_mode
                    and tracker is not None
                    and tracker.state == TrackerState.TRACK
                )
                if skip_preprocess:
                    binary = None
                    scale = 1.0
                else:
                    with profiler.stage("preprocess"):
                        _, binary, scale = preprocess(
                            frame, width=settings.width,
                            block_size=settings.block_size, c=settings.c,
                            filter_name=settings.filter_name,
                            kernel_size=settings.kernel_size,
                            bilateral_sigma=settings.bilateral_sigma,
                            threshold=settings.threshold,
                        )

                grid = None
                t3_result = None
                t4_result = None
                if args.level in ("t2", "t3"):
                    with profiler.stage("grid"):
                        grid = detect_grid(frame, binary, scale)
                if args.level == "t3" and grid is not None and template_bank is not None:
                    with profiler.stage("t3"):
                        if active_lang == "ar":
                            _, grid.warped_binary = binarize_warped(
                                grid.warped, use_illumination_norm=True, is_arabic=True
                            )
                        if args.mode == "wasla":
                            t3_result = solve_grid_free_path_with_orientation(
                                grid, words, template_bank, use_secondary_features=True
                            )
                        else:
                            t3_result = solve_grid_with_orientation(
                                grid, words, template_bank, use_secondary_features=True
                            )
                elif args.level in ("t4", "t5") and tracker is not None:
                    if not paused or rerun_now:
                        if video.images:
                            tracker.reset()
                            if smoother is not None:
                                smoother.reset()
                        with profiler.stage("track" if args.level == "t5" else "t4"):
                            last_t4_result = tracker.update(frame, binary, scale, settings=settings)
                    t4_result = last_t4_result
                    if t4_result is not None:
                        grid = t4_result.grid
                        t3_result = t4_result.t3_result

                with profiler.stage("draw"):
                    if args.level == "t5" and t4_result is not None and tracker is not None:
                        view = frame.copy()
                        if (
                            t4_result.state in (TrackerState.SEARCH, TrackerState.LOST)
                            or t4_result.paper_replaced
                        ):
                            if smoother is not None:
                                smoother.reset()
                        elif (
                            t4_result.corners is not None
                            and t3_result is not None
                            and t4_result.rows > 0
                            and smoother is not None
                            and overlay_cache is not None
                        ):
                            warped_w = t4_result.cols * t4_result.cell_size
                            warped_h = t4_result.rows * t4_result.cell_size
                            sm_corners, H_c2r, H_r2c = smoother.update(
                                t4_result.corners, warped_w, warped_h
                            )
                            urb, ucb = unrotate_bounds(
                                t3_result.grid_read.row_bounds,
                                t3_result.grid_read.col_bounds,
                                t3_result.rotation_deg,
                                warped_h,
                                warped_w,
                            )
                            ov_bgr, ov_alpha, color_map = overlay_cache.get_overlay(
                                t4_result.rows,
                                t4_result.cols,
                                t4_result.cell_size,
                                words,
                                t3_result.unrotated_outcomes,
                                mode=args.mode,
                                path_index=path_index,
                                row_bounds=urb,
                                col_bounds=ucb,
                            )
                            occ_mask = build_occlusion_alpha_mask(
                                t4_result.rows,
                                t4_result.cols,
                                t4_result.cell_size,
                                t4_result.occluded_cells,
                                frame_bgr=frame,
                                H_curr_to_ref=H_c2r,
                                ref_warped_bgr=grid.warped if grid is not None else None,
                            )
                            view = project_ar_overlay(
                                view, ov_bgr, ov_alpha, H_r2c, sm_corners, occ_mask
                            )

                        if debug_mode:
                            draw_t4_hud(view, t4_result, tracker)
                            draw_stats(view, profiler.report())
                        view = fit_display_frame(view)
                        view = draw_status_bar(
                            view,
                            words,
                            t3_result.outcomes if t3_result is not None else None,
                            color_map,
                            t4_result.state,
                            profiler.fps(),
                            mode=args.mode,
                            path_index=path_index,
                            engine=engine,
                        )
                        window_shown, last_win_size = _show_main_window(
                            view, window_shown, last_win_size
                        )
                        if debug_mode:
                            cv2.imshow("Binary", binary)
                            if grid is not None and t3_result is not None:
                                cv2.imshow(
                                    "Warped Grid",
                                    fit_display_frame(
                                        draw_t3_warped(grid, t3_result, path_index=path_index),
                                        max_w=760,
                                        max_h=760,
                                    ),
                                )
                    else:
                        view = frame.copy()  # keep the original clean
                        if args.level in ("t2", "t3"):
                            draw_grid_overlay(view, grid)
                        if args.level == "t3" and t3_result is not None:
                            cv2.putText(
                                view,
                                f"T3 rot={t3_result.rotation_deg}deg  "
                                f"found={t3_result.found_count}/{len(words)} "
                                f"(exact={t3_result.exact_count})",
                                (10, view.shape[0] - 42),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2,
                            )
                        elif args.level == "t4" and t4_result is not None and tracker is not None:
                            draw_t4_hud(view, t4_result, tracker)
                        draw_stats(view, profiler.report())
                        if debug_mode:
                            cv2.putText(view, f"{args.level.upper()}  {settings.filter_name} "
                                        f"k={settings.kernel_size}  "
                                        f"{settings.threshold}  "
                                        f"width={settings.width}  "
                                        f"block={settings.block_size}  C={settings.c}",
                                        (10, view.shape[0] - 15),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        view = fit_display_frame(view)
                        window_shown, last_win_size = _show_main_window(
                            view, window_shown, last_win_size
                        )
                        cv2.imshow("Binary", binary)
                        if args.level == "t2" and grid is not None:
                            cv2.imshow("Warped Grid", fit_display_frame(draw_warped_grid(grid), max_w=760, max_h=760))
                        elif args.level in ("t3", "t4") and grid is not None and t3_result is not None:
                            cv2.imshow(
                                "Warped Grid",
                                fit_display_frame(
                                    draw_t3_warped(grid, t3_result, path_index=path_index),
                                    max_w=760,
                                    max_h=760,
                                ),
                            )

                if single_image and frame is not None and not paused:
                    paused = True

            key = cv2.waitKey(30 if paused else delay) & 0xFF
            if window_shown:
                try:
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
            if key in (ord("q"), 27):
                break
            elif key == ord("p"):
                paused = not paused
                profiler.skip()
            elif key == ord("r") and tracker is not None:
                tracker.reset()
                path_index = 0
                last_t4_result = None
                if smoother is not None:
                    smoother.reset()
                if overlay_cache is not None:
                    overlay_cache.reset()
                print("Tracker reset to SEARCH")
            elif key == ord("t"):
                engine = "t6" if engine == "cv" else "cv"
                set_t6_engine(engine == "t6")
                needs_redraw = True
                if single_image:
                    force_rerun = True
                print(f"Switched engine to {engine.upper()}")
            elif key == ord("n") and args.mode == "wasla":
                path_index += 1
                needs_redraw = True
                print(f"Switched to alternate path index: {path_index}")
            elif key == ord("d") and args.level == "t5":
                debug_mode = not debug_mode
                needs_redraw = True
                if not debug_mode:
                    _close_window_safe("Binary")
                    _close_window_safe("Warped Grid")
                print(f"Debug mode: {'ON' if debug_mode else 'OFF'}")
            elif key == ord("s"):
                if frame is not None:
                    save_snapshot(frame, binary if debug_mode else None,
                                  settings if debug_mode else None)
    except KeyboardInterrupt:
        pass
    finally:
        set_t6_engine(False)
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
