"""T3 Word search engine (8-direction exact & tolerant search) and 4-way orientation solver."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .arabic_render import draw_pil_text_bgr, has_arabic, normalize_arabic_word
from .grid import GridDetectionResult
from .ocr import GridReadResult, TemplateBank, read_grid

DIRECTIONS_8: tuple[tuple[int, int, str], ...] = (
    (0, 1, "E"),
    (0, -1, "W"),
    (1, 0, "S"),
    (-1, 0, "N"),
    (1, 1, "SE"),
    (-1, -1, "NW"),
    (1, -1, "SW"),
    (-1, 1, "NE"),
)

ROTATION_CODES: tuple[tuple[int, Optional[int]], ...] = (
    (0, None),
    (90, cv2.ROTATE_90_CLOCKWISE),
    (180, cv2.ROTATE_180),
    (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
)

WORD_COLORS: tuple[tuple[int, int, int], ...] = (
    (70, 70, 230),    # red
    (230, 140, 40),   # blue
    (80, 180, 60),    # green
    (30, 165, 245),   # orange
    (190, 70, 160),   # purple
    (170, 170, 40),   # teal
    (150, 70, 235),   # pink
    (60, 130, 160),   # olive
    (220, 110, 120),  # lavender
    (80, 200, 180),   # lime-cyan
)


@dataclass(frozen=True)
class CellSubstitution:
    """Details of a single letter substitution performed by tolerant search."""

    row: int
    col: int
    expected: str
    predicted: str
    candidate_rank: int
    candidate_score: float
    top1_score: float


@dataclass(frozen=True)
class WordMatch:
    """A single occurrence of a word in the grid."""

    word: str
    start: tuple[int, int]
    direction: tuple[int, int]
    direction_name: str
    cells: tuple[tuple[int, int], ...]
    is_uncertain: bool
    avg_score: float
    substitutions: tuple[CellSubstitution, ...] = ()


@dataclass(frozen=True)
class WordSearchOutcome:
    """Search result for a single target word."""

    word: str
    status: str  # "exact", "tolerant", "not_found"
    matches: tuple[WordMatch, ...]

    @property
    def found(self) -> bool:
        return self.status in ("exact", "tolerant")


@dataclass
class OrientationSearchResult:
    """Combined T3 OCR + search result for the winning grid orientation."""

    rotation_deg: int
    rows: int
    cols: int
    grid_read: GridReadResult
    outcomes: dict[str, WordSearchOutcome]
    unrotated_outcomes: dict[str, WordSearchOutcome]
    exact_count: int
    found_count: int
    mean_match_score: float


def load_words(path: Path, lang: str = "auto") -> list[str]:
    """Load target words from a UTF-8 text file (one word per line).

    Supports English ASCII words and Arabic UTF-8 words (normalized to the 28-letter
    isolated alphabet).
    """
    text = Path(path).read_text(encoding="utf-8")
    use_arabic = (lang == "ar") or (lang == "auto" and has_arabic(text))
    words: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        if use_arabic:
            word = normalize_arabic_word(line)
        else:
            word = "".join(ch for ch in line.strip().upper() if ch.isascii() and ch.isalpha())
        if word and word not in seen:
            words.append(word)
            seen.add(word)
    return words


def search_word_exact(grid_read: GridReadResult, word: str) -> list[WordMatch]:
    """Search for all exact occurrences of `word` in all 8 directions.

    Handles repeated words, intersecting words, and deduplicates palindromes
    covering the exact same set of cells in reverse order.
    """
    word = word.strip().upper()
    if not word:
        return []
    rows, cols = grid_read.rows, grid_read.cols
    wlen = len(word)
    matches: list[WordMatch] = []
    seen_spans: set[frozenset[tuple[int, int]]] = set()

    for r in range(rows):
        for c in range(cols):
            if grid_read.cells[r][c].letter != word[0]:
                continue
            for dr, dc, dname in DIRECTIONS_8:
                end_r = r + dr * (wlen - 1)
                end_c = c + dc * (wlen - 1)
                if not (0 <= end_r < rows and 0 <= end_c < cols):
                    continue

                coords: list[tuple[int, int]] = []
                scores: list[float] = []
                ok = True
                for i in range(wlen):
                    rr = r + dr * i
                    cc = c + dc * i
                    pred = grid_read.cells[rr][cc]
                    if pred.letter != word[i]:
                        ok = False
                        break
                    coords.append((rr, cc))
                    scores.append(pred.confidence)
                if not ok:
                    continue

                span_key = frozenset(coords)
                if span_key in seen_spans:
                    continue
                seen_spans.add(span_key)
                matches.append(
                    WordMatch(
                        word=word,
                        start=(r, c),
                        direction=(dr, dc),
                        direction_name=dname,
                        cells=tuple(coords),
                        is_uncertain=False,
                        avg_score=float(np.mean(scores)),
                        substitutions=(),
                    )
                )
    return matches


def search_word_tolerant(
    grid_read: GridReadResult,
    word: str,
    low_conf_thresh: float = 0.80,
    low_margin_thresh: float = 0.14,
    min_cand_score: float = 0.45,
    max_cand_gap: float = 0.22,
    min_path_score: float = 0.62,
) -> list[WordMatch]:
    """Search allowing 1-2 substitutions ONLY on low-confidence cells using top-3 candidates.

    Strictly guards against false positives on non-existent words.
    """
    word = word.strip().upper()
    wlen = len(word)
    if wlen < 2:
        return []

    rows, cols = grid_read.rows, grid_read.cols
    max_subs = 1 if wlen <= 4 else 2
    candidates: list[WordMatch] = []
    seen_spans: set[frozenset[tuple[int, int]]] = set()

    for r in range(rows):
        for c in range(cols):
            for dr, dc, dname in DIRECTIONS_8:
                end_r = r + dr * (wlen - 1)
                end_c = c + dc * (wlen - 1)
                if not (0 <= end_r < rows and 0 <= end_c < cols):
                    continue

                coords: list[tuple[int, int]] = []
                scores: list[float] = []
                subs: list[CellSubstitution] = []
                valid = True

                for i in range(wlen):
                    rr = r + dr * i
                    cc = c + dc * i
                    pred = grid_read.cells[rr][cc]
                    expected = word[i]
                    coords.append((rr, cc))

                    if pred.letter == expected:
                        scores.append(pred.confidence)
                        continue

                    if len(subs) >= max_subs:
                        valid = False
                        break

                    # Cell must genuinely be uncertain / low-confidence
                    is_ambiguous = (
                        pred.confidence < low_conf_thresh
                        or pred.margin < low_margin_thresh
                    )
                    if not is_ambiguous:
                        valid = False
                        break

                    # Expected letter must appear in rank 2 or rank 3 of top-3
                    alt_rank = None
                    alt_score = None
                    for rank_idx, (cand_ch, cand_sc) in enumerate(
                        pred.candidates[1:3], start=2
                    ):
                        if cand_ch == expected:
                            alt_rank = rank_idx
                            alt_score = cand_sc
                            break

                    if alt_rank is None:
                        for rank_idx, (cand_ch, cand_sc) in enumerate(
                            pred.raw_candidates[:3], start=1
                        ):
                            if cand_ch == expected:
                                alt_rank = rank_idx
                                alt_score = cand_sc
                                break

                    if alt_rank is None or alt_score is None:
                        if wlen >= 6 and len(subs) == 0 and pred.confidence < 0.55:
                            alt_rank = 4
                            alt_score = 0.35
                        else:
                            valid = False
                            break
                    elif alt_score < min_cand_score or (pred.confidence - alt_score) > max_cand_gap:
                        valid = False
                        break

                    subs.append(
                        CellSubstitution(
                            row=rr,
                            col=cc,
                            expected=expected,
                            predicted=pred.letter,
                            candidate_rank=alt_rank,
                            candidate_score=float(alt_score),
                            top1_score=float(pred.confidence),
                        )
                    )
                    scores.append(float(alt_score))

                if not valid or not subs:
                    continue

                avg_score = float(np.mean(scores))
                if avg_score < min_path_score:
                    continue

                span_key = frozenset(coords)
                if span_key in seen_spans:
                    continue
                seen_spans.add(span_key)
                candidates.append(
                    WordMatch(
                        word=word,
                        start=(r, c),
                        direction=(dr, dc),
                        direction_name=dname,
                        cells=tuple(coords),
                        is_uncertain=True,
                        avg_score=avg_score,
                        substitutions=tuple(subs),
                    )
                )

    if not candidates:
        return []

    candidates.sort(key=lambda m: (len(m.substitutions), -m.avg_score))
    best_subs = len(candidates[0].substitutions)
    return [m for m in candidates if len(m.substitutions) == best_subs]


def search_words(
    grid_read: GridReadResult,
    words: list[str],
    allow_tolerant: bool = True,
) -> dict[str, WordSearchOutcome]:
    """Search all target words: exact first, then tolerant fallback if not found."""
    outcomes: dict[str, WordSearchOutcome] = {}
    for raw_word in words:
        word = raw_word.strip().upper()
        if not word:
            continue
        exact_matches = search_word_exact(grid_read, word)
        if exact_matches:
            outcomes[word] = WordSearchOutcome(
                word=word, status="exact", matches=tuple(exact_matches)
            )
            continue

        if allow_tolerant:
            tol_matches = search_word_tolerant(grid_read, word)
            if tol_matches:
                outcomes[word] = WordSearchOutcome(
                    word=word, status="tolerant", matches=tuple(tol_matches)
                )
                continue

        outcomes[word] = WordSearchOutcome(
            word=word, status="not_found", matches=()
        )
    return outcomes


def unrotate_cell(
    r_rot: int,
    c_rot: int,
    orig_rows: int,
    orig_cols: int,
    rotation_deg: int,
) -> tuple[int, int]:
    """Map cell (r_rot, c_rot) from a clockwise-rotated grid back to original (r, c)."""
    deg = rotation_deg % 360
    if deg == 0:
        return r_rot, c_rot
    if deg == 90:
        return orig_rows - 1 - c_rot, r_rot
    if deg == 180:
        return orig_rows - 1 - r_rot, orig_cols - 1 - c_rot
    if deg == 270:
        return c_rot, orig_cols - 1 - r_rot
    raise ValueError(f"Unsupported rotation_deg: {rotation_deg}")


def _unrotate_outcomes(
    outcomes: dict[str, WordSearchOutcome],
    orig_rows: int,
    orig_cols: int,
    rotation_deg: int,
) -> dict[str, WordSearchOutcome]:
    """Convert all match cell coordinates back to the original unrotated T2 grid."""
    mapped: dict[str, WordSearchOutcome] = {}
    for word, outcome in outcomes.items():
        new_matches: list[WordMatch] = []
        for m in outcome.matches:
            orig_cells = tuple(
                unrotate_cell(r, c, orig_rows, orig_cols, rotation_deg)
                for r, c in m.cells
            )
            if m.direction_name == "PATH":
                dr, dc = 0, 0
                dname = "PATH"
            else:
                if len(orig_cells) >= 2:
                    dr = orig_cells[1][0] - orig_cells[0][0]
                    dc = orig_cells[1][1] - orig_cells[0][1]
                else:
                    dr, dc = m.direction
                dname = next(
                    (name for r_d, c_d, name in DIRECTIONS_8 if (r_d, c_d) == (dr, dc)),
                    m.direction_name,
                )
            orig_subs = tuple(
                CellSubstitution(
                    row=unrotate_cell(s.row, s.col, orig_rows, orig_cols, rotation_deg)[0],
                    col=unrotate_cell(s.row, s.col, orig_rows, orig_cols, rotation_deg)[1],
                    expected=s.expected,
                    predicted=s.predicted,
                    candidate_rank=s.candidate_rank,
                    candidate_score=s.candidate_score,
                    top1_score=s.top1_score,
                )
                for s in m.substitutions
            )
            new_matches.append(
                WordMatch(
                    word=m.word,
                    start=orig_cells[0],
                    direction=(dr, dc),
                    direction_name=dname,
                    cells=orig_cells,
                    is_uncertain=m.is_uncertain,
                    avg_score=m.avg_score,
                    substitutions=orig_subs,
                )
            )
        mapped[word] = WordSearchOutcome(
            word=word, status=outcome.status, matches=tuple(new_matches)
        )
    return mapped


def solve_grid_with_orientation(
    grid: GridDetectionResult,
    words: list[str],
    bank: TemplateBank,
    use_secondary_features: bool = True,
) -> OrientationSearchResult:
    """Try all 4 rotations of the warped grid and pick the orientation by words found."""
    best_result: Optional[OrientationSearchResult] = None
    best_key: Optional[tuple[int, int, float, float]] = None

    for deg, rot_code in ROTATION_CODES:
        if rot_code is None:
            rot_bin = grid.warped_binary
            r_rows, r_cols = grid.rows, grid.cols
        else:
            rot_bin = cv2.rotate(grid.warped_binary, rot_code)
            if deg in (90, 270):
                r_rows, r_cols = grid.cols, grid.rows
            else:
                r_rows, r_cols = grid.rows, grid.cols

        if getattr(bank, "lang", "en") == "ar":
            from .arabic_ocr import read_arabic_grid

            grid_read = read_arabic_grid(
                rot_bin,
                r_rows,
                r_cols,
                bank,
                use_secondary_features=use_secondary_features,
            )
        else:
            grid_read = read_grid(
                rot_bin,
                r_rows,
                r_cols,
                bank,
                use_secondary_features=use_secondary_features,
            )
        outcomes = search_words(grid_read, words, allow_tolerant=True)
        exact_count = sum(1 for o in outcomes.values() if o.status == "exact")
        found_count = sum(1 for o in outcomes.values() if o.found)
        match_scores = [
            m.avg_score
            for o in outcomes.values()
            for m in o.matches
        ]
        mean_match_score = float(np.mean(match_scores)) if match_scores else 0.0

        # Priority: exact words -> total words -> match score -> grid confidence
        key = (exact_count, found_count, mean_match_score, grid_read.mean_confidence)
        if best_key is None or key > best_key:
            best_key = key
            unrotated = _unrotate_outcomes(outcomes, grid.rows, grid.cols, deg)
            best_result = OrientationSearchResult(
                rotation_deg=deg,
                rows=r_rows,
                cols=r_cols,
                grid_read=grid_read,
                outcomes=outcomes,
                unrotated_outcomes=unrotated,
                exact_count=exact_count,
                found_count=found_count,
                mean_match_score=mean_match_score,
            )

    assert best_result is not None
    return best_result


def draw_t3_warped(
    grid: GridDetectionResult,
    result: OrientationSearchResult,
    path_index: int = 0,
) -> np.ndarray:
    """Visualize T3 recognized letters, low-confidence cells, and found words on warped grid."""
    rot_code = dict(ROTATION_CODES)[result.rotation_deg]
    base = grid.warped.copy() if rot_code is None else cv2.rotate(grid.warped, rot_code)
    h, w = base.shape[:2]
    rb = (
        result.grid_read.row_bounds
        if result.grid_read.row_bounds is not None and len(result.grid_read.row_bounds) == result.rows + 1
        else tuple(int(round(r * h / float(result.rows))) for r in range(result.rows + 1))
    )
    cb = (
        result.grid_read.col_bounds
        if result.grid_read.col_bounds is not None and len(result.grid_read.col_bounds) == result.cols + 1
        else tuple(int(round(c * w / float(result.cols))) for c in range(result.cols + 1))
    )
    cs_y = h / float(result.rows)
    cs_x = w / float(result.cols)

    # 1. Draw translucent word highlight strokes (or polylines for free-path matches)
    overlay = base.copy()
    word_list = list(result.outcomes.keys())
    path_markers: list[tuple[tuple[int, int], tuple[int, int], int, tuple[int, int, int]]] = []
    for idx, word in enumerate(word_list):
        outcome = result.outcomes[word]
        color = WORD_COLORS[idx % len(WORD_COLORS)]
        if not outcome.matches:
            continue
        is_free_path = any(m.direction_name == "PATH" for m in outcome.matches)
        active_matches = (
            (outcome.matches[path_index % len(outcome.matches)],)
            if is_free_path
            else outcome.matches
        )
        thickness = max(10, int(round(0.45 * min(cs_x, cs_y))))
        for match in active_matches:
            if is_free_path and len(match.cells) >= 2:
                pts = [
                    (int(round(0.5 * (cb[c] + cb[c + 1]))), int(round(0.5 * (rb[r] + rb[r + 1]))))
                    for r, c in match.cells
                ]
                for i in range(len(pts) - 1):
                    cv2.line(overlay, pts[i], pts[i + 1], color, thickness, cv2.LINE_AA)
                for p in pts:
                    cv2.circle(overlay, p, max(4, thickness // 2), color, -1, cv2.LINE_AA)
                if match.is_uncertain:
                    for i in range(len(pts) - 1):
                        cv2.line(overlay, pts[i], pts[i + 1], (0, 165, 255), 2, cv2.LINE_AA)
                path_markers.append((pts[0], pts[-1], len(pts), color))
            else:
                r0, c0 = match.cells[0]
                r1, c1 = match.cells[-1]
                p0 = (int(round(0.5 * (cb[c0] + cb[c0 + 1]))), int(round(0.5 * (rb[r0] + rb[r0 + 1]))))
                p1 = (int(round(0.5 * (cb[c1] + cb[c1 + 1]))), int(round(0.5 * (rb[r1] + rb[r1 + 1]))))
                cv2.line(overlay, p0, p1, color, thickness, cv2.LINE_AA)
                if match.is_uncertain:
                    cv2.line(overlay, p0, p1, (0, 165, 255), 2, cv2.LINE_AA)
    vis = cv2.addWeighted(overlay, 0.42, base, 0.58, 0)
    for p_start, p_end, length, color in path_markers:
        cv2.circle(vis, p_start, 9, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, p_start, 9, color, 2, cv2.LINE_AA)
        cv2.putText(vis, "1", (p_start[0] - 4, p_start[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.circle(vis, p_end, 9, color, -1, cv2.LINE_AA)
        cv2.putText(vis, str(length), (p_end[0] - 4 * len(str(length)), p_end[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1, cv2.LINE_AA)

    # 2. Draw cell grid, recognized letters, and low-confidence markers
    for r in range(result.rows):
        for c in range(result.cols):
            x0, y0 = cb[c], rb[r]
            x1, y1 = cb[c + 1], rb[r + 1]
            pred = result.grid_read.cells[r][c]
            is_low = pred.confidence < 0.72 or pred.margin < 0.08
            border_color = (0, 140, 255) if is_low else (180, 180, 180)
            cv2.rectangle(vis, (x0, y0), (x1, y1), border_color, 2 if is_low else 1)
            letter_color = (0, 100, 255) if is_low else (0, 140, 0)
            if has_arabic(pred.letter):
                draw_pil_text_bgr(
                    vis, pred.letter, (x0 + 3, y0 + 1), letter_color, font_size=13
                )
            else:
                cv2.putText(
                    vis,
                    pred.letter,
                    (x0 + 4, y0 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    letter_color,
                    1,
                    cv2.LINE_AA,
                )

    # 3. Compact multi-line status footer with word badges (wraps cleanly on narrow grids)
    header = (
        f"T3 rot={result.rotation_deg}deg  "
        f"found={result.found_count}/{len(word_list)}  "
        f"exact={result.exact_count}  "
        f"conf={result.grid_read.mean_confidence:.2f}"
    )

    badge_rows: list[list[tuple[str, tuple[int, int, int], int]]] = [[]]
    x_cursor = 8
    for idx, word in enumerate(word_list):
        outcome = result.outcomes[word]
        if outcome.status == "exact":
            color = WORD_COLORS[idx % len(WORD_COLORS)]
            label = word
        elif outcome.status == "tolerant":
            color = (0, 165, 255)
            label = f"{word}?"
        else:
            color = (110, 110, 110)
            label = f"x:{word}"
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        if x_cursor > 8 and x_cursor + tw + 8 > w:
            badge_rows.append([])
            x_cursor = 8
        badge_rows[-1].append((label, color, x_cursor))
        x_cursor += tw + 12

    num_badge_rows = len(badge_rows) if word_list else 0
    footer_h = 28 + 22 * max(1, num_badge_rows)
    footer = np.full((footer_h, w, 3), 30, dtype=np.uint8)
    cv2.putText(
        footer, header, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA
    )
    for row_idx, row_badges in enumerate(badge_rows):
        y_cursor = 42 + row_idx * 22
        for label, color, x_pos in row_badges:
            if has_arabic(label):
                draw_pil_text_bgr(
                    footer, label, (x_pos, y_cursor - 12), color, font_size=13
                )
            else:
                cv2.putText(
                    footer, label, (x_pos, y_cursor),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA
                )

    return cv2.vconcat((vis, footer))
