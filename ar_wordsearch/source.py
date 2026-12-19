from pathlib import Path

import cv2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


class VideoSource:
    """Camera, video file or image folder behind the same interface."""

    def __init__(self, source: str):
        self.cap = None      # used for camera and video
        self.images = []     # used for image folder
        self.index = 0

        if source.isdigit():
            self.cap = cv2.VideoCapture(int(source))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        elif Path(source).is_dir():
            self.images = sorted(
                p for p in Path(source).iterdir()
                if p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not self.images:
                raise ValueError(f"No images in folder: {source}")
        else:
            self.cap = cv2.VideoCapture(source)

        if self.cap is not None and not self.cap.isOpened():
            raise ValueError(f"Cannot open source: {source}")

    def read(self):
        """Return (ok, frame)."""
        if self.cap is not None:
            return self.cap.read()

        if self.index >= len(self.images):
            return False, None
        frame = cv2.imread(str(self.images[self.index]))
        self.index += 1
        return frame is not None, frame

    def release(self):
        if self.cap is not None:
            self.cap.release()