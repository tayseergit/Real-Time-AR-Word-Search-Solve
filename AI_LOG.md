## T1 — Video & Preprocessing
- AI assistance: code for the video source, filter and threshold comparison, and tests.
- one interface for camera, video and images; Adaptive thresholding instead of Otsu.

## T2 — Grid Detection
- AI assistance: code for grid detection, perspective warp, evaluation and tests.
- detecting on a reduced image, then refining the corners at full resolution.

## T3 — Letter Recognition & Search
- AI assistance: code for template matching, word search, evaluation and tests; later fix for absent words reported as found.
- geometric features to separate similar letters; stricter tolerant search.

## T4 — Tracking
- AI assistance: code for the state machine, optical flow tracking, evaluation and tests.
- tracking against fixed reference points; voting over several readings.

## T5 — AR Display
- AI assistance: code for the overlay, pose smoothing, hand occlusion, evaluation and tests.
- redrawing only when results change; hiding the drawing under the hand.

## T6 — From Scratch
- AI assistance: NumPy code for the core algorithms, theory notes, evaluation and tests.
- comparing every algorithm with its OpenCV equivalent.

## B1 — Arabic Letters
- AI assistance: code for Arabic reading and display, evaluation and tests. Pillow was approved by the professor for rendering Arabic text.
- classifying the letter body first, then its dots.

## B2 — Free-Path Words
- AI assistance: code for the Trie search, path drawing, evaluation and tests.
- Trie pruning; tolerant search only for words of 6 letters or more.


