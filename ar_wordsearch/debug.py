import cv2

from .settings import PreprocessSettings


class PreprocessControls:
    """Live controls for the T1 preprocessing parameters."""

    WINDOW = "T1 Controls"

    FILTERS = ("gaussian", "median", "bilateral")
    THRESHOLDS = ("adaptive", "otsu")

    def __init__(self, settings: PreprocessSettings, include_noise=False):
        cv2.namedWindow(self.WINDOW)
        cv2.createTrackbar("Width (+320)", self.WINDOW, settings.width - 320, 960,
                           lambda _: None)
        cv2.createTrackbar("Block size (odd)", self.WINDOW,
                           (settings.block_size - 3) // 2, 49, lambda _: None)
        cv2.createTrackbar("C (+20)", self.WINDOW, settings.c + 20, 60,
                           lambda _: None)
        cv2.createTrackbar("Filter 0=G 1=M 2=B", self.WINDOW,
                           self.FILTERS.index(settings.filter_name), 2,
                           lambda _: None)
        cv2.createTrackbar("Kernel (odd)", self.WINDOW,
                           (settings.kernel_size - 1) // 2, 7, lambda _: None)
        cv2.createTrackbar("Bilateral sigma", self.WINDOW,
                           settings.bilateral_sigma, 150, lambda _: None)
        cv2.createTrackbar("Threshold 0=A 1=O", self.WINDOW,
                           self.THRESHOLDS.index(settings.threshold), 1,
                           lambda _: None)
        self.include_noise = include_noise
        if include_noise:
            cv2.createTrackbar("Noise sigma", self.WINDOW, 0, 50,
                               lambda _: None)
            cv2.createTrackbar("Motion length (odd)", self.WINDOW, 0, 15,
                               lambda _: None)
            cv2.createTrackbar("Motion angle", self.WINDOW, 0, 180,
                               lambda _: None)

    def read(self) -> PreprocessSettings:
        return PreprocessSettings(
            width=320 + cv2.getTrackbarPos("Width (+320)", self.WINDOW),
            block_size=3 + 2 * cv2.getTrackbarPos("Block size (odd)", self.WINDOW),
            c=cv2.getTrackbarPos("C (+20)", self.WINDOW) - 20,
            filter_name=self.FILTERS[
                cv2.getTrackbarPos("Filter 0=G 1=M 2=B", self.WINDOW)
            ],
            kernel_size=1 + 2 * cv2.getTrackbarPos("Kernel (odd)", self.WINDOW),
            bilateral_sigma=max(1, cv2.getTrackbarPos("Bilateral sigma", self.WINDOW)),
            threshold=self.THRESHOLDS[
                cv2.getTrackbarPos("Threshold 0=A 1=O", self.WINDOW)
            ],
        )

    def noise_sigma(self) -> int:
        return cv2.getTrackbarPos("Noise sigma", self.WINDOW)

    def motion(self) -> tuple[int, int]:
        length = 1 + 2 * cv2.getTrackbarPos("Motion length (odd)", self.WINDOW)
        angle = cv2.getTrackbarPos("Motion angle", self.WINDOW)
        return length, angle
