# T6 Theoretical Q&A — Core Vision Algorithms from Scratch

Short, defense-ready written answers corresponding to the four pure-NumPy modules in `ar_wordsearch/from_scratch/`.

---

## 1. Template Matching: Why does NCC (`TM_CCOEFF_NORMED`) tolerate illumination changes better than SSD?

For an image patch $I$ and template $T$ of $N$ pixels:

- **SSD (`TM_SQDIFF`)** computes:
  $$\text{SSD}(I, T) = \sum_{p} (I_p - T_p)^2$$
  Under a linear illumination change $I' = aI + b$ ($a > 0$), SSD changes drastically because it subtracts raw pixel intensities directly. A simple brightness shift $+b$ adds $Nb^2$ even when the letter shape is identical, so a bright correct letter can score worse than a dark wrong letter.

- **Uncentered NCC (`TM_CCORR_NORMED`)** divides by $\sqrt{\sum I_p^2 \sum T_p^2}$, making it invariant to pure multiplicative gain ($I' = aI, a > 0$), but **not** to additive brightness offsets ($+b$).

- **Zero-Mean NCC (`TM_CCOEFF_NORMED`)** subtracts each patch's mean and divides by its L2 norm:
  $$\text{NCC}(I, T) = \frac{\sum_p (I_p - \bar{I})(T_p - \bar{T})}{\sqrt{\sum_p (I_p - \bar{I})^2 \sum_p (T_p - \bar{T})^2}} \in [-1, 1]$$
  Under any affine intensity change $I' = aI + b$ with $a > 0$:
  - $I'_p - \bar{I}' = a(I_p - \bar{I})$ (the additive offset $b$ cancels completely).
  - The positive gain $a$ cancels between numerator and denominator ($\frac{a}{a} = 1$).
  - Therefore $\text{NCC}(aI + b, T) = \text{NCC}(I, T)$ identically (except for uint8 clipping/quantization).

### Measured Illumination Ablation (`results/t6/summary.json`)

| Puzzle (grayscale cell patch) | Transform | NCC (`ccoeff_normed`) | SSD (`TM_SQDIFF`) |
|---|---|---:|---:|
| `example_1.png` (10×10) | Original (self-match) | `1.000000` | `0.0` |
| `example_1.png` (10×10) | Brightness `+50` (clipped `[0,255]`) | `0.997127` | `641,950.0` |
| `example_1.png` (10×10) | Contrast `×0.6 + 40` | `1.000000` | `7,837,559.5` |
| `example_2.jpg` (12×12) | Brightness `+50` (clipped `[0,255]`) | `0.993059` | `1,916,327.0` |
| `example_2.jpg` (12×12) | Contrast `×0.6 + 40` | `1.000000` | `5,678,437.5` |
| `ai_datascience_15x15.png` (15×15) | Brightness `+50` (clipped `[0,255]`) | `0.993221` | `626,559.0` |
| `ai_datascience_15x15.png` (15×15) | Contrast `×0.6 + 40` | `1.000000` | `8,120,910.5` |

Even under severe contrast and brightness shifts where SSD explodes to millions, zero-mean NCC stays at `1.000` (or `≥ 0.993` when saturated highlights clip at `255`).

---

## 2. Homography DLT: Why is Hartley Coordinate Normalization critical before SVD?

In pixel coordinates (e.g., $x, y \in [0, 1280]$), the columns of the DLT matrix $A$:
$$[-x, -y, -1, 0, 0, 0, x'x, x'y, x']$$
mix entries of scale $\approx 1$ (constant `-1`), $\approx 10^3$ ($x, y$), and $\approx 10^6$ ($x'x, x'y$). This gives $A$ an extremely large condition number ($\kappa(A) \sim 10^6\text{–}10^8$), causing SVD to amplify rounding error and noise.

**Hartley isotropic normalization** applies a similarity transform $T$ to each point set so that:
1. The centroid is shifted to $(0, 0)$.
2. The average Euclidean distance from the origin is $\sqrt{2}$ (typical coordinates $\sim O(1)$).

We solve SVD on the well-conditioned normalized system to obtain $\tilde{H}$, then denormalize via:
$$H = T_{\text{dst}}^{-1}\,\tilde{H}\,T_{\text{src}}$$
This dramatically reduces $\kappa(A)$, makes the solution numerically stable, and makes DLT invariant to the choice of coordinate origin and scale.

---

## 3. RANSAC Homography: Why is it needed on top of DLT, what is degenerate, and how many iterations?

- **Why RANSAC is needed:** DLT minimizes algebraic error across **all** correspondences (least squares). Even a single mismatched feature (outlier, e.g., from a hand, pen, or repetitive letter) pulls the homography severely off. RANSAC repeatedly samples minimal 4-point subsets, fits a hypothesis $H$, scores all points by Euclidean reprojection error $\|H(x_i) - x'_i\|_2 \le \tau$, and finally refits DLT using **only** the largest consensus inlier set.
- **Degenerate samples:** Four points do not uniquely determine a projective homography if any 3 of them are collinear (or nearly collinear) in either source or destination. We reject such subsets via the 2D cross product test before solving SVD.
- **Iteration bound:** If the true inlier fraction is $w$ and we want probability $p$ of drawing at least one outlier-free 4-point sample:
  $$k = \left\lceil \frac{\ln(1 - p)}{\ln(1 - w^4)} \right\rceil$$
  For example, at $p = 0.995$ and $w = 0.70$ (30% outliers), $w^4 \approx 0.2401$, giving $k \approx 20$ iterations. Our implementation updates $k$ adaptively whenever a larger inlier ratio $w$ is found, and breaks ties with an MSAC truncated-error score.

---

## 4. Inverse Warping & Bilinear Interpolation: Why inverse instead of forward?

- **Forward warping** maps each source pixel $(x, y) \to H(x, y)$ in the destination. Because destination pixels are integers and mapped coordinates are fractional/unevenly spaced under perspective distortion, forward warping leaves **holes** (unwritten pixels) and **overlaps** (multiple source pixels hitting the same destination pixel).
- **Inverse warping** iterates over every valid destination pixel $(u, v)$, maps it backward via $(x, y) = H^{-1}(u, v)$, and samples the source image at that fractional coordinate. Every destination pixel is guaranteed exactly one value (no holes).
- **Bilinear vs Nearest Neighbor:** Nearest neighbor rounds $(x, y)$ to the closest integer, producing jagged/staircase letter strokes that degrade OCR. Bilinear interpolation computes a weighted average of the 4 surrounding integer neighbors $(x_0,y_0), (x_0+1,y_0), (x_0,y_0+1), (x_0+1,y_0+1)$ using fractional offsets $dx = x - \lfloor x \rfloor$ and $dy = y - \lfloor y \rfloor$, yielding smooth anti-aliased strokes.
- **NumPy Vectorization:** Computing `src_x`, `src_y`, neighbor indices, weights, and gathers via 1D broadcasting (`xs[None, :]`, `ys[:, None]`) executes in compiled C loops with **zero Python loops over pixels**, achieving orders-of-magnitude speedup over naive nested loops.

---

## 5. Morphology & Connected Components Labeling (CCL)

- **Erosion** replaces each pixel with the local minimum over the structuring element (shrinks white foreground, breaks thin noise spurs).
- **Dilation** replaces each pixel with the local maximum (expands white foreground, bridges broken strokes/frame gaps).
- **Opening** (`dilate(erode(I))`) removes small isolated white noise specks while approximately preserving the size of larger letters (useful in T1/T3 cell cleanup).
- **Closing** (`erode(dilate(I))`) fills small dark holes and connects tiny breaks inside letter strokes or grid borders (used in T2 border recovery and T4 background estimation).
- **Two-Pass Connected Components Labeling (Union-Find):**
  - **4-connectivity** connects pixels sharing an edge (N, S, E, W).
  - **8-connectivity** also connects diagonal neighbors (NW, NE, SW, SE), which prevents thin diagonal strokes (like `X`, `K`, `Z`, `V`, `W`) from splitting into separate components.
  - **Pass 1** scans in raster order (accelerated in our module via vectorized horizontal run extraction per row) and merges overlapping runs from the previous row using Union-Find with path compression and union by rank.
  - **Pass 2** resolves every provisional label to its canonical root numbered sequentially $1 \dots K$ in raster order (exact match with `cv2.connectedComponents`). Vectorized `np.bincount` and `np.minimum.at`/`maximum.at` then compute exact bounding boxes `[left, top, width, height, area]` and centroids `[cx, cy]`.
