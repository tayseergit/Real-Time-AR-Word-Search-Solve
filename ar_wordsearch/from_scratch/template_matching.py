"""Pure-NumPy Template Matching: Normalized Cross-Correlation (NCC) and SSD.

Supports both exact sliding-window evaluation for small/medium inputs and
2D FFT + integral-image evaluation for large images. No OpenCV/SciPy/ML imports.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_DIRECT_WORK_THRESHOLD = 8_000_000


def _validate_inputs(image: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    img = np.asarray(image, dtype=np.float64)
    tmpl = np.asarray(template, dtype=np.float64)
    if img.ndim != 2 or tmpl.ndim != 2:
        raise ValueError(
            f"Expected 2D grayscale image and template, got {img.shape} and {tmpl.shape}"
        )
    if tmpl.shape[0] > img.shape[0] or tmpl.shape[1] > img.shape[1]:
        raise ValueError(
            f"Template {tmpl.shape} must not be larger than image {img.shape}"
        )
    if tmpl.size == 0:
        raise ValueError("Template must be non-empty")
    return img, tmpl


def _box_sums(arr: np.ndarray, kh: int, kw: int) -> np.ndarray:
    """Exact 2D sliding-window sums over (kh, kw) via padded integral image."""
    h, w = arr.shape
    sat = np.zeros((h + 1, w + 1), dtype=np.float64)
    sat[1:, 1:] = np.cumsum(np.cumsum(arr, axis=0), axis=1)
    return sat[kh:, kw:] - sat[:-kh, kw:] - sat[kh:, :-kw] + sat[:-kh, :-kw]


def _correlate2d_fft(img: np.ndarray, tmpl: np.ndarray) -> np.ndarray:
    """Valid-mode 2D cross-correlation using real 2D FFT."""
    ih, iw = img.shape
    th, tw = tmpl.shape
    fh = 1 << int(np.ceil(np.log2(max(1, ih + th - 1))))
    fw = 1 << int(np.ceil(np.log2(max(1, iw + tw - 1))))
    kernel_flipped = tmpl[::-1, ::-1]
    conv = np.fft.irfft2(
        np.fft.rfft2(img, s=(fh, fw)) * np.fft.rfft2(kernel_flipped, s=(fh, fw)),
        s=(fh, fw),
    )
    return conv[th - 1:ih, tw - 1:iw]


def match_template_ncc(
    image: np.ndarray,
    template: np.ndarray,
    mode: str = "ccoeff_normed",
) -> np.ndarray:
    """Compute Normalized Cross-Correlation matching cv2.TM_CCOEFF_NORMED / TM_CCORR_NORMED.

    Args:
        image: 2D grayscale image of shape (H, W).
        template: 2D grayscale template of shape (h, w).
        mode: "ccoeff_normed" (zero-mean NCC) or "ccorr_normed" (uncentered NCC).

    Returns:
        float32 correlation map of shape (H - h + 1, W - w + 1).
    """
    if mode not in ("ccoeff_normed", "ccorr_normed"):
        raise ValueError(f"Unsupported mode: {mode!r}; use 'ccoeff_normed' or 'ccorr_normed'")

    img, tmpl = _validate_inputs(image, template)
    ih, iw = img.shape
    th, tw = tmpl.shape
    out_h = ih - th + 1
    out_w = iw - tw + 1
    if out_h == 1 and out_w == 1:
        if mode == "ccoeff_normed":
            w_eff = img - img.mean()
            t_eff = tmpl - tmpl.mean()
        else:
            w_eff = img
            t_eff = tmpl
        denom = float(np.sqrt(np.sum(w_eff * w_eff) * np.sum(t_eff * t_eff)))
        val = float(np.clip(np.sum(w_eff * t_eff) / denom, -1.0, 1.0)) if denom > 1e-12 else 0.0
        return np.array([[val]], dtype=np.float32)

    work = out_h * out_w * th * tw

    if mode == "ccoeff_normed":
        t_eff = tmpl - tmpl.mean()
        t_energy = float(np.sum(t_eff * t_eff))
        if t_energy <= 1e-12:
            return np.zeros((out_h, out_w), dtype=np.float32)

        if work <= _DIRECT_WORK_THRESHOLD:
            windows = sliding_window_view(img, (th, tw))
            w_centered = windows - windows.mean(axis=(-2, -1), keepdims=True)
            num = np.sum(w_centered * t_eff, axis=(-2, -1))
            w_energy = np.sum(w_centered * w_centered, axis=(-2, -1))
        else:
            n_pix = float(th * tw)
            sum_i = _box_sums(img, th, tw)
            sum_i2 = _box_sums(img * img, th, tw)
            w_energy = np.maximum(0.0, sum_i2 - (sum_i * sum_i) / n_pix)
            num = _correlate2d_fft(img, t_eff)
    else:
        t_energy = float(np.sum(tmpl * tmpl))
        if t_energy <= 1e-12:
            return np.zeros((out_h, out_w), dtype=np.float32)

        if work <= _DIRECT_WORK_THRESHOLD:
            windows = sliding_window_view(img, (th, tw))
            num = np.sum(windows * tmpl, axis=(-2, -1))
            w_energy = np.sum(windows * windows, axis=(-2, -1))
        else:
            w_energy = np.maximum(0.0, _box_sums(img * img, th, tw))
            num = _correlate2d_fft(img, tmpl)

    denom = np.sqrt(w_energy * t_energy)
    out = np.zeros((out_h, out_w), dtype=np.float64)
    valid = denom > 1e-12
    out[valid] = np.clip(num[valid] / denom[valid], -1.0, 1.0)
    return out.astype(np.float32)


def match_template_ssd(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Compute Sum of Squared Differences matching cv2.TM_SQDIFF.

    Returns float32 SSD map of shape (H - h + 1, W - w + 1).
    """
    img, tmpl = _validate_inputs(image, template)
    ih, iw = img.shape
    th, tw = tmpl.shape
    out_h = ih - th + 1
    out_w = iw - tw + 1
    if out_h == 1 and out_w == 1:
        diff = img - tmpl
        return np.array([[float(np.sum(diff * diff))]], dtype=np.float32)

    work = out_h * out_w * th * tw

    if work <= _DIRECT_WORK_THRESHOLD:
        windows = sliding_window_view(img, (th, tw))
        diff = windows - tmpl
        ssd = np.sum(diff * diff, axis=(-2, -1))
    else:
        sum_i2 = _box_sums(img * img, th, tw)
        t_energy = float(np.sum(tmpl * tmpl))
        cross = _correlate2d_fft(img, tmpl)
        ssd = np.maximum(0.0, sum_i2 + t_energy - 2.0 * cross)
    return ssd.astype(np.float32)


def match_patches_ncc_batch(patches: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """Compute exact zero-mean NCC between N patches (N, H, W) and M templates (M, H, W).

    Pure-NumPy vectorized equivalent of calling match_template_ncc(..., 'ccoeff_normed')
    for every (patch, template) pair of identical shape.
    """
    p_arr = np.asarray(patches, dtype=np.float64)
    t_arr = np.asarray(templates, dtype=np.float64)
    if p_arr.ndim != 3 or t_arr.ndim != 3:
        raise ValueError(
            f"Expected 3D arrays (N, H, W) and (M, H, W), got {p_arr.shape} and {t_arr.shape}"
        )
    if p_arr.shape[1:] != t_arr.shape[1:]:
        raise ValueError(
            f"Patch spatial shape {p_arr.shape[1:]} must match template shape {t_arr.shape[1:]}"
        )
    p_flat = p_arr.reshape(p_arr.shape[0], -1)
    t_flat = t_arr.reshape(t_arr.shape[0], -1)

    p_c = p_flat - p_flat.mean(axis=1, keepdims=True)
    t_c = t_flat - t_flat.mean(axis=1, keepdims=True)

    p_norm = np.linalg.norm(p_c, axis=1, keepdims=True)
    t_norm = np.linalg.norm(t_c, axis=1, keepdims=True)

    p_unit = np.zeros_like(p_c)
    t_unit = np.zeros_like(t_c)
    p_valid = p_norm[:, 0] > 1e-12
    t_valid = t_norm[:, 0] > 1e-12
    p_unit[p_valid] = p_c[p_valid] / p_norm[p_valid]
    t_unit[t_valid] = t_c[t_valid] / t_norm[t_valid]

    scores = np.clip(p_unit @ t_unit.T, -1.0, 1.0)
    return scores.astype(np.float32)
