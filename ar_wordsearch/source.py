import os
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
_NETWORK_PREFIXES = ("http://", "https://", "rtsp://")


def is_live_source(source: str) -> bool:
    """Return True for numeric camera indices and live HTTP/RTSP streams."""
    return source.isdigit() or source.lower().startswith(_NETWORK_PREFIXES)


def clamp_live_resolution(frame: np.ndarray, max_dim: int = 1280) -> np.ndarray:
    """Downscale oversized live frames (e.g., 1080p/4K phone streams) to max_dim."""
    if max_dim <= 0 or frame is None:
        return frame
    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return frame
    scale = float(max_dim) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


class _LatestFrameGrabber:
    """Continuously drains a live VideoCapture on a daemon thread, keeping only the latest frame.

    Prevents stale FIFO buffer lag when OCR/detection occasionally takes longer than one frame.
    """

    def __init__(self, cap):
        self._cap = cap
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._latest_frame: Optional[np.ndarray] = None
        self._seq = 0
        self._last_returned_seq = 0
        self._eof = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                with self._cond:
                    self._eof = True
                    self._cond.notify_all()
                break
            with self._cond:
                self._latest_frame = frame
                self._seq += 1
                self._cond.notify_all()

    def read(self, timeout: float = 3.0) -> tuple[bool, Optional[np.ndarray]]:
        with self._cond:
            ready = self._cond.wait_for(
                lambda: (
                    self._seq != self._last_returned_seq
                    or self._eof
                    or self._stop_event.is_set()
                ),
                timeout=timeout,
            )
            if not ready or self._seq == self._last_returned_seq or self._latest_frame is None:
                return False, None
            self._last_returned_seq = self._seq
            return True, self._latest_frame

    def stop(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)


def _open_camera(index: int, backend: str = "auto"):
    """Open a numeric camera index with low-latency Windows backend selection."""
    b = backend.lower()
    if b == "dshow" and hasattr(cv2, "CAP_DSHOW"):
        return cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if b == "msmf" and hasattr(cv2, "CAP_MSMF"):
        return cv2.VideoCapture(index, cv2.CAP_MSMF)
    if b == "any":
        return cv2.VideoCapture(index)

    # auto: prefer DirectShow on Windows to avoid MSMF buffering/delay on virtual USB webcams
    if os.name == "nt" and hasattr(cv2, "CAP_DSHOW"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(index)


class VideoSource:
    """Camera, network stream, video file, single image, or image folder behind the same interface."""

    def __init__(self, source: str, backend: str = "auto", max_live_dim: int = 1280):
        self.cap = None      # used for camera, stream, and video
        self.images = []     # used for image folder
        self.index = 0
        self.is_live = is_live_source(source)
        self.max_live_dim = int(max_live_dim)
        self._grabber: Optional[_LatestFrameGrabber] = None

        if source.isdigit():
            self.cap = _open_camera(int(source), backend=backend)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        elif source.lower().startswith(_NETWORK_PREFIXES):
            self.cap = cv2.VideoCapture(source)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        elif Path(source).is_dir():
            self.images = sorted(
                p for p in Path(source).iterdir()
                if p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not self.images:
                raise ValueError(f"No images found in folder: {source}")
        elif Path(source).is_file() and Path(source).suffix.lower() in IMAGE_EXTENSIONS:
            self.images = [Path(source)]
        else:
            self.cap = cv2.VideoCapture(source)

        if self.cap is not None and not self.cap.isOpened():
            raise ValueError(f"Cannot open source: {source}")

        if self.cap is not None and self.is_live:
            self._grabber = _LatestFrameGrabber(self.cap)

    def read(self):
        """Return (ok, frame)."""
        if self._grabber is not None:
            ok, frame = self._grabber.read()
            if ok and frame is not None and self.max_live_dim > 0:
                frame = clamp_live_resolution(frame, self.max_live_dim)
            return ok, frame

        if self.cap is not None:
            return self.cap.read()

        if self.index >= len(self.images):
            return False, None
        frame = cv2.imread(str(self.images[self.index]))
        self.index += 1
        return frame is not None, frame

    def release(self):
        if self._grabber is not None:
            self._grabber.stop()
            self._grabber = None
        if self.cap is not None:
            self.cap.release()
