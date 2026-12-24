"""T6 Optional Make-up: Core Classical Computer Vision Algorithms from Scratch (NumPy only).

No OpenCV, SciPy, or ML imports are permitted anywhere inside this subpackage.
"""

from .homography import (
    apply_homography,
    compute_homography_dlt,
    find_homography_ransac,
    normalize_points,
    reprojection_errors,
)
from .morphology import (
    closing,
    connected_components,
    connected_components_with_stats,
    dilate,
    erode,
    make_structuring_element,
    opening,
)
from .template_matching import (
    match_patches_ncc_batch,
    match_template_ncc,
    match_template_ssd,
)
from .warp import warp_perspective_bilinear

_USE_T6_ENGINE: bool = False


def set_t6_engine(enabled: bool) -> None:
    """Enable or disable live routing of core operations through T6 pure-NumPy modules."""
    global _USE_T6_ENGINE
    _USE_T6_ENGINE = bool(enabled)


def is_t6_engine() -> bool:
    """Return True when the live T6 pure-NumPy backend is active."""
    return _USE_T6_ENGINE


__all__ = [
    "is_t6_engine",
    "set_t6_engine",
    "normalize_points",
    "apply_homography",
    "reprojection_errors",
    "compute_homography_dlt",
    "find_homography_ransac",
    "warp_perspective_bilinear",
    "match_template_ncc",
    "match_patches_ncc_batch",
    "match_template_ssd",
    "make_structuring_element",
    "erode",
    "dilate",
    "opening",
    "closing",
    "connected_components",
    "connected_components_with_stats",
]
