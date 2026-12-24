"""Pure-NumPy Morphological operations and Two-Pass Connected Components Labeling.

Matches OpenCV structuring elements, border handling, and raster-order canonical
component labeling. No OpenCV/SciPy/ML imports.
"""

import math

import numpy as np


def make_structuring_element(shape: str, ksize: tuple[int, int]) -> np.ndarray:
    """Create a binary {0, 1} uint8 structuring element matching OpenCV.

    Follows OpenCV's ksize = (width, height) convention.
    Supported shapes: "rect", "cross", "ellipse".
    """
    kw, kh = int(ksize[0]), int(ksize[1])
    if kw <= 0 or kh <= 0:
        raise ValueError(f"ksize must be positive (width, height), got {ksize}")

    shape_l = shape.lower()
    if shape_l == "rect":
        return np.ones((kh, kw), dtype=np.uint8)

    anchor_x = kw // 2
    anchor_y = kh // 2
    if shape_l == "cross":
        se = np.zeros((kh, kw), dtype=np.uint8)
        se[anchor_y, :] = 1
        se[:, anchor_x] = 1
        return se

    if shape_l == "ellipse":
        se = np.zeros((kh, kw), dtype=np.uint8)
        r = kh // 2
        c = kw // 2
        inv_r2 = (1.0 / (r * r)) if r > 0 else 0.0
        for i in range(kh):
            dy = i - r
            if abs(dy) <= r:
                dx = int(round(c * math.sqrt(max(0.0, (r * r - dy * dy) * inv_r2)))) if r > 0 else c
            else:
                dx = -1
            j0 = max(c - dx, 0)
            j1 = min(c + dx + 1, kw)
            if j1 > j0:
                se[i, j0:j1] = 1
        return se

    raise ValueError(f"Unknown structuring element shape: {shape!r}")


def _morph_op(image: np.ndarray, kernel: np.ndarray, is_dilate: bool) -> np.ndarray:
    """Vectorized erosion/dilation via offset slice reductions over active kernel cells."""
    img = np.asarray(image)
    if img.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image, got shape {img.shape}")
    k = np.asarray(kernel)
    if k.ndim != 2 or k.size == 0:
        raise ValueError(f"Expected non-empty 2D kernel, got shape {k.shape}")

    kh, kw = k.shape
    ay, ax = kh // 2, kw // 2
    h, w = img.shape[:2]

    if np.issubdtype(img.dtype, np.unsignedinteger) or np.issubdtype(img.dtype, np.signedinteger):
        info = np.iinfo(img.dtype)
        pad_val = info.min if is_dilate else info.max
    else:
        pad_val = -np.inf if is_dilate else np.inf

    pad_top = ay
    pad_bottom = kh - 1 - ay
    pad_left = ax
    pad_right = kw - 1 - ax

    if img.ndim == 2:
        padded = np.pad(
            img,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="constant",
            constant_values=pad_val,
        )
    else:
        padded = np.pad(
            img,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode="constant",
            constant_values=pad_val,
        )

    active = np.argwhere(k != 0)
    if active.size == 0:
        return img.copy()

    out = np.full_like(img, pad_val)
    reducer = np.maximum if is_dilate else np.minimum
    for ky, kx in active:
        shifted = padded[ky:ky + h, kx:kx + w]
        reducer(out, shifted, out=out)
    return out


def erode(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Morphological erosion matching cv2.erode with default border semantics."""
    return _morph_op(image, kernel, is_dilate=False)


def dilate(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Morphological dilation matching cv2.dilate with default border semantics."""
    return _morph_op(image, kernel, is_dilate=True)


def opening(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Morphological opening: erosion followed by dilation."""
    return dilate(erode(image, kernel), kernel)


def closing(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Morphological closing: dilation followed by erosion."""
    return erode(dilate(image, kernel), kernel)


def _find(parent: list[int], x: int) -> int:
    """Disjoint-set Find with path halving."""
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _union(parent: list[int], rank: list[int], a: int, b: int) -> None:
    """Disjoint-set Union by rank."""
    ra = _find(parent, a)
    rb = _find(parent, b)
    if ra == rb:
        return
    if rank[ra] < rank[rb]:
        parent[ra] = rb
    elif rank[ra] > rank[rb]:
        parent[rb] = ra
    else:
        parent[rb] = ra
        rank[ra] += 1


def connected_components(
    binary: np.ndarray,
    connectivity: int = 8,
) -> tuple[int, np.ndarray]:
    """Two-pass Connected Components Labeling with Union-Find (4- or 8-connectivity).

    Returns (num_labels, labels) where label 0 is background and foreground labels
    are numbered sequentially 1..(num_labels - 1) in raster scan order (exact match
    with cv2.connectedComponents).
    """
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")
    arr = np.asarray(binary)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D binary image, got shape {arr.shape}")

    h, w = arr.shape
    mask = (arr != 0).astype(np.int8)
    labels = np.zeros((h, w), dtype=np.int32)
    if h == 0 or w == 0 or not np.any(mask):
        return 1, labels

    # Vectorized horizontal run extraction per row: [start, end)
    padded = np.pad(mask, ((0, 0), (1, 1)), mode="constant", constant_values=0)
    diffs = np.diff(padded, axis=1)
    start_rows, start_cols = np.where(diffs == 1)
    end_cols = np.where(diffs == -1)[1]

    # Group runs by row
    row_starts: list[list[int]] = [[] for _ in range(h)]
    row_ends: list[list[int]] = [[] for _ in range(h)]
    row_ids: list[list[int]] = [[] for _ in range(h)]

    # Pass 1: provisional labels per run + Union-Find merges with previous row
    parent = [0]
    rank = [0]
    next_label = 1
    eight = connectivity == 8

    for r, sc, ec in zip(start_rows.tolist(), start_cols.tolist(), end_cols.tolist()):
        row_starts[r].append(sc)
        row_ends[r].append(ec)
        row_ids[r].append(next_label)
        parent.append(next_label)
        rank.append(0)
        next_label += 1

    for r in range(1, h):
        ps = row_starts[r - 1]
        pe = row_ends[r - 1]
        pid = row_ids[r - 1]
        cs = row_starts[r]
        ce = row_ends[r]
        cid = row_ids[r]
        if not ps or not cs:
            continue

        j = 0
        n_prev = len(ps)
        for i in range(len(cs)):
            s2 = cs[i]
            e2 = ce[i]
            lbl2 = cid[i]
            if eight:
                while j < n_prev and pe[j] < s2:
                    j += 1
                k = j
                while k < n_prev and ps[k] <= e2:
                    _union(parent, rank, lbl2, pid[k])
                    k += 1
            else:
                while j < n_prev and pe[j] <= s2:
                    j += 1
                k = j
                while k < n_prev and ps[k] < e2:
                    _union(parent, rank, lbl2, pid[k])
                    k += 1

    # Pass 2: assign sequential canonical labels in raster order
    remap = np.zeros(next_label, dtype=np.int32)
    canonical = 1
    for lbl in range(1, next_label):
        root = _find(parent, lbl)
        if remap[root] == 0:
            remap[root] = canonical
            canonical += 1
        remap[lbl] = remap[root]

    for r in range(h):
        rs = row_starts[r]
        if not rs:
            continue
        re = row_ends[r]
        rid = row_ids[r]
        row_out = labels[r]
        for s, e, lbl in zip(rs, re, rid):
            row_out[s:e] = remap[lbl]

    return canonical, labels


def connected_components_with_stats(
    binary: np.ndarray,
    connectivity: int = 8,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Connected Components Labeling with bounding-box stats and centroids.

    Returns (num_labels, labels, stats, centroids) matching cv2.connectedComponentsWithStats:
      - stats: (num_labels, 5) int32 columns [left, top, width, height, area]
      - centroids: (num_labels, 2) float64 columns [cx, cy]
    """
    num_labels, labels = connected_components(binary, connectivity=connectivity)
    h, w = labels.shape
    stats = np.zeros((num_labels, 5), dtype=np.int32)
    centroids = np.zeros((num_labels, 2), dtype=np.float64)
    if h == 0 or w == 0:
        return num_labels, labels, stats, centroids

    flat_lbl = labels.ravel()
    areas = np.bincount(flat_lbl, minlength=num_labels).astype(np.int32)
    stats[:, 4] = areas

    ys = np.repeat(np.arange(h, dtype=np.int64), w)
    xs = np.tile(np.arange(w, dtype=np.int64), h)

    sum_x = np.bincount(flat_lbl, weights=xs, minlength=num_labels)
    sum_y = np.bincount(flat_lbl, weights=ys, minlength=num_labels)
    nonzero = areas > 0
    centroids[nonzero, 0] = sum_x[nonzero] / areas[nonzero]
    centroids[nonzero, 1] = sum_y[nonzero] / areas[nonzero]

    # Exact bounding boxes using vectorized np.minimum.at / np.maximum.at
    min_x = np.full(num_labels, w, dtype=np.int32)
    max_x = np.full(num_labels, -1, dtype=np.int32)
    min_y = np.full(num_labels, h, dtype=np.int32)
    max_y = np.full(num_labels, -1, dtype=np.int32)

    xs32 = xs.astype(np.int32)
    ys32 = ys.astype(np.int32)
    np.minimum.at(min_x, flat_lbl, xs32)
    np.maximum.at(max_x, flat_lbl, xs32)
    np.minimum.at(min_y, flat_lbl, ys32)
    np.maximum.at(max_y, flat_lbl, ys32)

    stats[nonzero, 0] = min_x[nonzero]
    stats[nonzero, 1] = min_y[nonzero]
    stats[nonzero, 2] = max_x[nonzero] - min_x[nonzero] + 1
    stats[nonzero, 3] = max_y[nonzero] - min_y[nonzero] + 1
    return num_labels, labels, stats, centroids
