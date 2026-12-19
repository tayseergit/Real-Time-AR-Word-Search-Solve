import cv2

from .settings import PreprocessSettings


def process_stages(frame, settings: PreprocessSettings):
    """Return resized color, grayscale, filtered, binary image and scale."""
    scale = min(1.0, settings.width / frame.shape[1])
    small = cv2.resize(frame, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    filtered = apply_filter(gray, settings)
    binary = apply_threshold(filtered, settings)
    return small, gray, filtered, binary, scale


def apply_filter(gray, settings: PreprocessSettings):
    if settings.filter_name == "gaussian":
        return cv2.GaussianBlur(gray, (settings.kernel_size,) * 2, 0)
    elif settings.filter_name == "median":
        return cv2.medianBlur(gray, settings.kernel_size)
    elif settings.filter_name == "bilateral":
        return cv2.bilateralFilter(
            gray, settings.kernel_size, settings.bilateral_sigma,
            settings.bilateral_sigma
        )
    else:
        raise ValueError(f"Unknown filter: {settings.filter_name}")


def apply_threshold(filtered, settings: PreprocessSettings):
    if settings.threshold == "adaptive":
        return cv2.adaptiveThreshold(
            filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, settings.block_size, settings.c
        )
    elif settings.threshold == "otsu":
        _, binary = cv2.threshold(
            filtered, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        return binary
    else:
        raise ValueError(f"Unknown threshold: {settings.threshold}")


def preprocess(frame, width=640, block_size=31, c=10,
               filter_name="gaussian", kernel_size=5,
               bilateral_sigma=75, threshold="adaptive"):
    """Return (small, binary, scale). Ink is white in `binary`."""
    settings = PreprocessSettings(width, block_size, c, filter_name,
                                  kernel_size, bilateral_sigma, threshold)
    small, _, _, binary, scale = process_stages(frame, settings)
    return small, binary, scale
