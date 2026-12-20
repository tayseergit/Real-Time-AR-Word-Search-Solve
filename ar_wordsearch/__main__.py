import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2

from .debug import PreprocessControls
from .grid import detect_grid, draw_grid_overlay, draw_warped_grid
from .preprocess import preprocess
from .profiler import Profiler
from .settings import PreprocessSettings, load_latest_settings
from .source import VideoSource

WINDOW = "AR Word Search"
SNAPSHOTS = Path("snapshots")


def center_square(frame):
    height, width = frame.shape[:2]
    side = min(height, width)
    top = (height - side) // 2
    left = (width - side) // 2
    return frame[top:top + side, left:left + side]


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


def main():
    parser = argparse.ArgumentParser(prog="ar_wordsearch")
    parser.add_argument("--source", default="0",
                        help="camera index, video file or image folder")
    parser.add_argument("--words", help="words file (used later)")
    parser.add_argument("--level", choices=("t1", "t2"), default="t1",
                        help="last processing stage to run")
    parser.add_argument("--debug", action="store_true",
                        help="show live T1 preprocessing controls")
    parser.add_argument("--resume-last", action="store_true",
                        help="start with the most recently saved T1 comparison settings")
    args = parser.parse_args()

    settings = PreprocessSettings()
    if args.resume_last:
        try:
            settings, settings_path = load_latest_settings(Path("results/t1"))
        except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
            parser.error(f"Cannot load last T1 settings: {error}")
        print(f"Loaded T1 settings from {settings_path}")

    video = VideoSource(args.source)
    profiler = Profiler()
    controls = PreprocessControls(settings) if args.debug else None
    delay = 500 if video.images else 1
    paused = False
    frame = None
    binary = None

    try:
        while True:
            if not paused:
                with profiler.stage("read"):
                    ok, frame = video.read()
                if not ok:
                    break
                profiler.tick()

                if args.source.isdigit():
                    frame = center_square(frame)

            if frame is not None and (not paused or args.debug):
                if controls is not None:
                    settings = controls.read()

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
                if args.level == "t2":
                    with profiler.stage("grid"):
                        grid = detect_grid(frame, binary, scale)

                with profiler.stage("draw"):
                    view = frame.copy()  # keep the original clean
                    if args.level == "t2":
                        draw_grid_overlay(view, grid)
                    draw_stats(view, profiler.report())
                    if args.debug:
                        cv2.putText(view, f"{args.level.upper()}  {settings.filter_name} "
                                    f"k={settings.kernel_size}  "
                                    f"{settings.threshold}  "
                                    f"width={settings.width}  "
                                    f"block={settings.block_size}  C={settings.c}",
                                    (10, view.shape[0] - 15),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.imshow(WINDOW, view)
                    cv2.imshow("Binary", binary)
                    if args.level == "t2" and grid is not None:
                        cv2.imshow("Warped Grid", draw_warped_grid(grid))

            key = cv2.waitKey(30 if paused else delay) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("p"):
                paused = not paused
                profiler.skip()
            elif key == ord("s"):
                if frame is not None:
                    save_snapshot(frame, binary if args.debug else None,
                                  settings if args.debug else None)
    finally:
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
