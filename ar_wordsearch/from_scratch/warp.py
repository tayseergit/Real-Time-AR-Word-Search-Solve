"""Pure-NumPy vectorized inverse perspective warping with bilinear interpolation.

Contains zero Python loops over pixels and no OpenCV/SciPy/ML imports.
"""

import numpy as np


def _normalize_border_value(
    border_value: int | float | tuple | list | np.ndarray,
    is_color: bool,
    channels: int,
) -> np.ndarray:
    if not is_color:
        arr = np.asarray(border_value, dtype=np.float64).ravel()
        return arr[:1].reshape(())
    arr = np.asarray(border_value, dtype=np.float64).ravel()
    if arr.size == 1:
        return np.full((channels,), float(arr[0]), dtype=np.float64)
    if arr.size != channels:
        raise ValueError(
            f"border_value length {arr.size} does not match image channels {channels}"
        )
    return arr.astype(np.float64)


def warp_perspective_bilinear(
    image: np.ndarray,
    H: np.ndarray,
    dsize: tuple[int, int],
    border_value: int | float | tuple | list | np.ndarray = 0,
) -> np.ndarray:
    """Warp an image via inverse homography mapping with vectorized bilinear interpolation.

    Matches cv2.warpPerspective(image, H, dsize, flags=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_CONSTANT, borderValue=border_value) semantics where
    H maps source coordinates to destination coordinates and dsize = (out_w, out_h).
    """
    src = np.asarray(image)
    if src.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image, got shape {src.shape}")

    H64 = np.asarray(H, dtype=np.float64)
    if H64.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) homography matrix, got shape {H64.shape}")

    out_w, out_h = int(dsize[0]), int(dsize[1])
    if out_w <= 0 or out_h <= 0:
        raise ValueError(f"dsize must be positive (width, height), got {dsize}")

    is_color = src.ndim == 3
    in_h, in_w = src.shape[:2]
    channels = src.shape[2] if is_color else 1
    bv = _normalize_border_value(border_value, is_color, channels)

    H_inv = np.linalg.inv(H64)

    # Pure 1D broadcasting over destination coordinates (zero pixel loops)
    xs = np.arange(out_w, dtype=np.float64)[None, :]  # (1, out_w)
    ys = np.arange(out_h, dtype=np.float64)[:, None]  # (out_h, 1)

    denom = H_inv[2, 0] * xs + H_inv[2, 1] * ys + H_inv[2, 2]
    valid_denom = np.abs(denom) > 1e-12
    safe_denom = np.where(valid_denom, denom, 1.0)

    src_x = (H_inv[0, 0] * xs + H_inv[0, 1] * ys + H_inv[0, 2]) / safe_denom
    src_y = (H_inv[1, 0] * xs + H_inv[1, 1] * ys + H_inv[1, 2]) / safe_denom

    inside_support = (
        valid_denom
        & (src_x > -1.0)
        & (src_x < float(in_w))
        & (src_y > -1.0)
        & (src_y < float(in_h))
    )

    fx = np.floor(src_x)
    fy = np.floor(src_y)
    dx = src_x - fx
    dy = src_y - fy

    x0 = fx.astype(np.int64)
    y0 = fy.astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1

    # Clipped indices for safe vectorized gather; out-of-bounds neighbors use border_value
    x0_c = np.clip(x0, 0, in_w - 1)
    x1_c = np.clip(x1, 0, in_w - 1)
    y0_c = np.clip(y0, 0, in_h - 1)
    y1_c = np.clip(y1, 0, in_h - 1)

    vx0 = (x0 >= 0) & (x0 < in_w)
    vx1 = (x1 >= 0) & (x1 < in_w)
    vy0 = (y0 >= 0) & (y0 < in_h)
    vy1 = (y1 >= 0) & (y1 < in_h)

    m00 = (vy0 & vx0) & inside_support
    m01 = (vy0 & vx1) & inside_support
    m10 = (vy1 & vx0) & inside_support
    m11 = (vy1 & vx1) & inside_support

    w00 = (1.0 - dx) * (1.0 - dy)
    w01 = dx * (1.0 - dy)
    w10 = (1.0 - dx) * dy
    w11 = dx * dy

    src_f = src.astype(np.float64)
    if is_color:
        p00 = np.where(m00[:, :, None], src_f[y0_c, x0_c], bv[None, None, :])
        p01 = np.where(m01[:, :, None], src_f[y0_c, x1_c], bv[None, None, :])
        p10 = np.where(m10[:, :, None], src_f[y1_c, x0_c], bv[None, None, :])
        p11 = np.where(m11[:, :, None], src_f[y1_c, x1_c], bv[None, None, :])
        out = (
            w00[:, :, None] * p00
            + w01[:, :, None] * p01
            + w10[:, :, None] * p10
            + w11[:, :, None] * p11
        )
        out = np.where(inside_support[:, :, None], out, bv[None, None, :])
    else:
        p00 = np.where(m00, src_f[y0_c, x0_c], bv)
        p01 = np.where(m01, src_f[y0_c, x1_c], bv)
        p10 = np.where(m10, src_f[y1_c, x0_c], bv)
        p11 = np.where(m11, src_f[y1_c, x1_c], bv)
        out = w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11
        out = np.where(inside_support, out, bv)

    if np.issubdtype(src.dtype, np.unsignedinteger) or np.issubdtype(src.dtype, np.signedinteger):
        info = np.iinfo(src.dtype)
        return np.clip(np.rint(out), info.min, info.max).astype(src.dtype)
    return out.astype(src.dtype)
