import cv2


def preprocess(frame, width=640, block_size=31, c=10):
    """Return (small, binary, scale). Ink is white in `binary`."""
    scale = min(1.0, width / frame.shape[1])
    small = cv2.resize(frame, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    binary = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block_size, c)
    return small, binary, scale