## T1

- AI assistance: reviewed the existing video loop and preprocessing, then added
  named preprocessing settings, live debug trackbars, a T1 level option, and
  debug snapshot output.
- Accepted: separate settings and UI controls from image processing; retain the
  existing `preprocess` function signature and normal snapshot behavior.
- Rejected: adding empty T2-T5 modules before their algorithms exist.
- AI assistance: added a manual image comparison tool with filter, threshold and
  synthetic noise controls, visual panels, processing time, PSNR, and saved
  selected results. The existing camera preprocessing calls the same processing
  code used by the comparison tool.
- AI assistance: added synthetic motion blur controls and a batch comparison
  that records filter time, full processing time and PSNR across the same images
  and settings in a CSV file.
- AI assistance: added an option to load the most recently saved manual T1
  settings when starting the live camera test.

## T2

- AI assistance: designed and implemented `ar_wordsearch/grid.py` for convex
  quadrilateral candidate extraction, projection-profile grid scoring and
  row/column counting (8x8 to 16x16, plus internal grid-line detection),
  consistent corner ordering, sub-pixel corner refinement (`cornerSubPix`),
  square-cell perspective warping with forward/inverse homographies, 8-neighbor
  cell mapping, and non-grid frame rejection.
- Accepted: downscaled detection paired with full-resolution corner refinement
  and warping; CLI integration via `--level t2` and unit tests in
  `tests/test_grid.py`.

## T3

- AI assistance: designed and implemented `ar_wordsearch/ocr.py` (Connected
  Components cell segmentation, aspect-ratio-preserving normalization, 4-font
  OpenCV `TemplateBank` with exact vectorized `TM_CCOEFF_NORMED` NCC, top-3
  candidates per cell, and secondary geometric features: hole count, aspect
  ratio, left-right symmetry, corner ink, width ratios, and crossbar cues),
  `ar_wordsearch/search.py` (8-direction exact search with repeat/intersection/
  palindrome handling, confidence-gated tolerant search with false-positive
  guards, 4-way orientation selection by words found, and coordinate unrotation),
  `ar_wordsearch/eval_t3.py` (26x26 confusion matrices, before/after ablation,
  error analysis, and 4-rotation benchmarks), CLI integration (`--level t3`),
  and `tests/test_t3.py`.
- Accepted: calibrated secondary feature rules (using left-right symmetry and
  left-corner ink for O/D and N/H, and bottom/top width ratio for serifed I vs T)
  that improved clean accuracy from 95.49% to 100.00% (244/244) and degraded
  accuracy from 95.14% to 97.92% while achieving ~44ms per grid read.
- Rejected: initial naive left-edge straightness threshold and unconditional
  wide-I penalty that hurt accuracy on bold O and serifed monospace I; also
  replaced slow per-template Python loop calls with mathematically identical
  vectorized NCC verified against `cv2.matchTemplate`.

## T4

- AI assistance: designed and implemented `ar_wordsearch/tracking.py` (explicit
  5-state machine `SEARCH/LOCK/READ/TRACK/LOST`, forward-backward Lucas-Kanade
  Optical Flow + RANSAC Homography against fixed reference warped points with
  periodic unoccluded re-seeding, Laplacian-variance motion blur gate,
  `TemporalVoter` with cached search execution, fast 1/4-scale Background
  Normalization + CLAHE illumination normalization, per-cell NCC occlusion mask
  and paper-replacement detection), `ar_wordsearch/eval_t4.py` (6 quantitative
  benchmarks saved to `results/t4/`), CLI integration (`--level t4` + `r` reset),
  and `tests/test_t4.py`.
- Accepted: tracking against fixed warped reference coordinates with incremental
  LK re-seeding (preserving surviving zero-drift anchors), shift-tolerant (+-2px)
  20px/cell NCC for occlusion and paper-replacement checks, 1/2-scale
  morphological-closing background normalization + CLAHE (handling hard cast
  shadows without edge halos), and per-image reset in static image-folder mode.
  Achieved 5.0% full detection rate, >100 FPS at 1280x720, continuous 360-deg
  rotation tracking, 18 px min cell size, 55 deg max tilt, and 25-30% occlusion.
- Rejected: full-replacement LK re-seeding (caused gradual drift during 360-deg
  rotation) and Gaussian-blur background estimation (created edge halos on sharp
  cast shadows).

## T5

- AI assistance: designed and implemented `ar_wordsearch/ar_overlay.py`
  (`AROverlayCache` for cached rounded-cap translucent word highlight strokes,
  `PoseSmoother` adaptive EMA corner smoothing, `build_occlusion_alpha_mask`
  combining T4 cell occlusion with fine warped-space foreground refinement,
  fast ROI inverse-homography projection & alpha blending, integrated bottom
  `draw_status_bar` with matching word colors / state / FPS, and corner
  reprojection error metrics), `ar_wordsearch/eval_t5.py`, final single-command
  CLI integration in `ar_wordsearch/__main__.py` (default `--level t5`,
  `--mirror`, `--debug`, `d` debug toggle, `r` reset), and `tests/test_t5.py`.
- Accepted: ROI-bounded inverse-homography warping + Porter-Duff overlay caching
  so full T1-T5 AR projection runs well above 15 FPS at 1280x720 with smooth
  pose stabilization and occlusion-aware line suppression over hands/pens.
