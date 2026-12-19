import argparse
import time
from pathlib import Path

import cv2

from .preprocess import preprocess
from .profiler import Profiler
from .source import VideoSource

WINDOW = "AR Word Search"
SNAPSHOTS = Path("snapshots")


def draw_stats(frame, lines):
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (10, 30 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)


def save_snapshot(frame):
    SNAPSHOTS.mkdir(exist_ok=True)
    path = SNAPSHOTS / f"snap_{time.time_ns()}.png"
    ok = cv2.imwrite(str(path), frame)
    print(f"Saved {path}" if ok else f"Failed to save {path}")


def main():
    parser = argparse.ArgumentParser(prog="ar_wordsearch")
    parser.add_argument("--source", default="0",
                        help="camera index, video file or image folder")
    parser.add_argument("--words", help="words file (used later)")
    args = parser.parse_args()

    video = VideoSource(args.source)
    profiler = Profiler()
    delay = 500 if video.images else 1
    paused = False
    frame = None

    try:
        while True:
            if not paused:
                with profiler.stage("read"):
                    ok, frame = video.read()
                if not ok:
                    break
                profiler.tick()

                with profiler.stage("preprocess"):
                    small, binary, scale = preprocess(frame)

                with profiler.stage("draw"):
                    view = frame.copy()  # keep the original clean
                    draw_stats(view, profiler.report())
                    cv2.imshow(WINDOW, view)
                    cv2.imshow("Binary", binary)

            key = cv2.waitKey(30 if paused else delay) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("p"):
                paused = not paused
                profiler.skip()
            elif key == ord("s"):
                save_snapshot(frame)
    finally:
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()