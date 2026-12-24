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
- AI assistance (completion pass): extended `ar_wordsearch/experiments.py` to
  measure filter impact on T3 OCR accuracy and word search, compare Otsu vs
  Adaptive thresholding under synthetic uneven lighting/shadow (with a saved
  side-by-side visual proof `results/t1/otsu_vs_adaptive_uneven.png`), run a
  synthetic Motion Blur length sweep (1..17 px), skip `*_solution` images in
  batch mode, and export `results/t1/summary.json`. Added `tests/test_t1.py`
  covering `VideoSource` (folder + video file), `Profiler`, all filters and
  thresholds, uneven lighting ablation, root `words.txt`, and full 1280x720
  webcam default (`--square` made optional in `ar_wordsearch/__main__.py`).

## T2

- AI assistance: designed and implemented `ar_wordsearch/grid.py` for convex
  quadrilateral candidate extraction, projection-profile grid scoring and
  row/column counting (8x8 to 16x16, plus internal grid-line detection),
  consistent corner ordering, sub-pixel corner refinement (`cornerSubPix`),
  square-cell perspective warping with forward/inverse homographies, 8-neighbor
  cell mapping, and non-grid frame rejection.
- AI assistance (benchmark pass): added `ar_wordsearch/eval_t2.py` to quantify
  4-rotation detection, internal-line 9x9 grid detection, perspective tilt
  accuracy, homography round-trip error, runtime, and non-grid rejection rate
  in `results/t2/`.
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
- AI assistance (snapshot hook): added `--snapshots` mode to
  `ar_wordsearch/eval_t3.py` to evaluate detection, orientation, words found,
  and OCR accuracy on live-captured printed-sheet snapshots.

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

## T6

- AI assistance: designed and implemented the optional pure-NumPy from-scratch
  subpackage `ar_wordsearch/from_scratch/` with zero OpenCV/SciPy/ML imports:
  `homography.py` (Hartley isotropic coordinate normalization, vectorized DLT
  via SVD, degenerate collinear-triple rejection, and adaptive RANSAC with MSAC
  tie-breaking and inlier refit), `warp.py` (fully vectorized inverse
  perspective warping with bilinear interpolation and zero Python loops),
  `template_matching.py` (dual-path `sliding_window_view` and FFT+integral-image
  NCC matching `TM_CCOEFF_NORMED`/`TM_CCORR_NORMED` plus SSD), and
  `morphology.py` (exact OpenCV-compatible structuring elements, vectorized
  erosion/dilation/opening/closing, and run-based Two-Pass Union-Find Connected
  Components Labeling with stats and centroids). Added `T6_THEORY.md`,
  `ar_wordsearch/eval_t6.py`, and `tests/test_t6.py` (including an AST purity
  and zero-loop verification test).
- Accepted: kept `from_scratch/` strictly isolated from the real-time T1-T5
  pipeline and verified exact/near-exact equivalence against OpenCV across
  classic straight-line word-search puzzles (`example_1.png`, `example_2.jpg`,
  and the 15x15 PDF puzzle). Updated `.gitignore` to ignore `__pycache__/`,
  `*.py[cod]`, virtual environments, and `.vscode/powershell_history.txt`, and
  untracked legacy cached `.pyc` files.

## B1

- AI assistance: implemented optional bonus task B1 (Arabic Letters Support) on
  branch `b1-arabic-support` using classical CV + Pillow (approved by the
  professor for rendering Arabic templates, sample grids, and RTL UI labels):
  `ar_wordsearch/arabic_render.py` (UTF-8 normalization to the 28 isolated
  Arabic letters, pure-Python Presentation Forms-B contextual shaper + RTL
  reordering for Pillow without libraqm, and printable puzzle sheet generator),
  `ar_wordsearch/arabic_ocr.py` (Step 1: Connected Components separation of
  body vs dots with dot-safe area threshold, Kaf inner-mark handling, merged
  double-dot bar counting, and vertical above/below classification; Step 2:
  multi-font body-only NCC template bank across 6 Windows Arabic fonts +
  decisive dot count/position scoring), minimal backward-compatible Arabic
  dispatch hooks in `search.py`, `tracking.py`, `ar_overlay.py`, and
  `__main__.py` (`--lang auto|en|ar`), `ar_wordsearch/eval_b1.py`, and
  `tests/test_b1.py`.
- Accepted: zero ML/DL/external OCR; full T2-T5 integration including 4-rotation
  RTL 8-direction search, 28x28 Arabic vs English confusion matrices, minimum
  cell size sweep for dots, and honest dot-loss error reporting under blur and
  low resolution.

## B2

- AI assistance: implemented optional bonus task B2 (Free-Path / Wasla-style
  words) on branch `b2-free-path-wasla` branched from `t6-from-scratch`:
  `ar_wordsearch/free_path.py` (prefix `WordTrie`, Trie-pruned 8-neighbor DFS
  backtracking with zero cell reuse and palindrome deduplication, multiple path
  collection, low-confidence tolerant fallback, 4-rotation orientation solver,
  and printable Wasla sheet generator), polyline + directional arrow + start/end
  (`1`..`N`) overlay rendering in `ar_overlay.py` and `search.py`,
  `search_mode="wasla"` support in `tracking.py`, `--mode wasla` and `n` key
  alternative-path cycling in `__main__.py`, `data/wasla/` sample puzzles
  (10x10 multi-path and 16x16 with 10 bending words), `ar_wordsearch/eval_b2.py`,
  and `tests/test_b2.py`.
- Accepted: zero ML/DL/external OCR; verified 16x16 + 10-word search fits well
  within a single 30 FPS frame budget and full T1-T5 AR Polyline tracking runs
  above 15 FPS at 1280x720.


