"""B2 Free-Path (Wasla-style) Word Search Engine using Trie + Backtracking.

Supports bending words across all 8 neighbors without revisiting any cell,
multiple distinct paths per word, Trie prefix pruning, tolerant low-confidence
fallback, 4-rotation orientation selection, and printable Wasla sheet generation.

Pure Python + OpenCV + NumPy (zero ML/DL/external OCR).
"""

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .grid import GridDetectionResult
from .ocr import GridReadResult, TemplateBank, read_grid
from .search import (
    DIRECTIONS_8,
    ROTATION_CODES,
    CellSubstitution,
    OrientationSearchResult,
    WordMatch,
    WordSearchOutcome,
    _unrotate_outcomes,
)

NEIGHBORS_8: tuple[tuple[int, int], ...] = tuple((dr, dc) for dr, dc, _ in DIRECTIONS_8)


@dataclass
class TrieNode:
    """Single node of the prefix tree (Trie) for early DFS branch pruning."""

    children: dict[str, "TrieNode"] = field(default_factory=dict)
    words: list[str] = field(default_factory=list)


class WordTrie:
    """Prefix tree (Trie) indexing all target words for fast backtracking search."""

    def __init__(self, words: Optional[list[str]] = None):
        self.root = TrieNode()
        if words:
            for w in words:
                self.insert(w)

    def insert(self, word: str) -> None:
        clean = word.strip().upper()
        if not clean:
            return
        node = self.root
        for ch in clean:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = TrieNode()
                node.children[ch] = nxt
            node = nxt
        if clean not in node.words:
            node.words.append(clean)

    def has_prefix(self, prefix: str) -> bool:
        node = self.root
        for ch in prefix.strip().upper():
            node = node.children.get(ch)
            if node is None:
                return False
        return True

    def contains(self, word: str) -> bool:
        node = self.root
        for ch in word.strip().upper():
            node = node.children.get(ch)
            if node is None:
                return False
        return word.strip().upper() in node.words


def search_free_path_exact(
    grid_read: GridReadResult,
    words: list[str],
    max_paths_per_word: int = 32,
    max_nodes: int = 200_000,
) -> tuple[dict[str, list[WordMatch]], int]:
    """Find all exact free-path matches for `words` via Trie-pruned DFS backtracking.

    Never reuses any cell within a path. Deduplicates exact palindrome reversals.
    Returns (matches_by_word, nodes_visited).
    """
    clean_words = []
    seen_w = set()
    for w in words:
        cw = w.strip().upper()
        if cw and cw not in seen_w:
            clean_words.append(cw)
            seen_w.add(cw)

    matches_by_word: dict[str, list[WordMatch]] = {w: [] for w in clean_words}
    if not clean_words:
        return matches_by_word, 0

    trie = WordTrie(clean_words)
    rows, cols = grid_read.rows, grid_read.cols
    letters = [[grid_read.cells[r][c].letter for c in range(cols)] for r in range(rows)]
    confs = [[float(grid_read.cells[r][c].confidence) for c in range(cols)] for r in range(rows)]
    visited = [[False] * cols for _ in range(rows)]
    seen_paths: dict[str, set[tuple[tuple[int, int], ...]]] = {w: set() for w in clean_words}

    # Precompute neighbor lists for zero bounds-checking inside recursion
    adj: list[list[list[tuple[int, int]]]] = [
        [
            [
                (r + dr, c + dc)
                for dr, dc in NEIGHBORS_8
                if 0 <= r + dr < rows and 0 <= c + dc < cols
            ]
            for c in range(cols)
        ]
        for r in range(rows)
    ]

    path: list[tuple[int, int]] = []
    score_sum = 0.0
    nodes_visited = 0
    root_children = trie.root.children

    def _dfs(r: int, c: int, node: TrieNode, cur_score: float) -> None:
        nonlocal nodes_visited
        nodes_visited += 1
        if nodes_visited > max_nodes:
            return

        path.append((r, c))
        visited[r][c] = True

        if node.words:
            avg_sc = cur_score / float(len(path))
            pt = tuple(path)
            pt_rev = pt[::-1]
            for w in node.words:
                bucket = matches_by_word[w]
                if len(bucket) < max_paths_per_word:
                    seen_set = seen_paths[w]
                    if pt not in seen_set and pt_rev not in seen_set:
                        seen_set.add(pt)
                        bucket.append(
                            WordMatch(
                                word=w,
                                start=pt[0],
                                direction=(0, 0),
                                direction_name="PATH",
                                cells=pt,
                                is_uncertain=False,
                                avg_score=avg_sc,
                                substitutions=(),
                            )
                        )

        nxt_children = node.children
        if nxt_children:
            for nr, nc in adj[r][c]:
                if visited[nr][nc]:
                    continue
                child = nxt_children.get(letters[nr][nc])
                if child is not None:
                    _dfs(nr, nc, child, cur_score + confs[nr][nc])
                    if nodes_visited > max_nodes:
                        break

        visited[r][c] = False
        path.pop()

    for r in range(rows):
        for c in range(cols):
            start_node = root_children.get(letters[r][c])
            if start_node is not None:
                _dfs(r, c, start_node, score_sum + confs[r][c])
                if nodes_visited > max_nodes:
                    break
        if nodes_visited > max_nodes:
            break

    for w in clean_words:
        matches_by_word[w].sort(key=lambda m: (-m.avg_score, m.start, m.cells))
    return matches_by_word, nodes_visited


def search_free_path_tolerant(
    grid_read: GridReadResult,
    word: str,
    low_conf_thresh: float = 0.80,
    low_margin_thresh: float = 0.14,
    min_cand_score: float = 0.45,
    max_cand_gap: float = 0.22,
    min_path_score: float = 0.64,
    max_paths: int = 16,
    max_nodes: int = 8000,
) -> list[WordMatch]:
    """Tolerant free-path backtracking allowing 1-2 substitutions on low-confidence cells."""
    word = word.strip().upper()
    wlen = len(word)
    if wlen < 2:
        return []

    max_subs = 1 if wlen <= 5 else 2
    rows, cols = grid_read.rows, grid_read.cols
    cells = grid_read.cells
    visited = [[False] * cols for _ in range(rows)]
    candidates: list[WordMatch] = []
    seen_paths: set[tuple[tuple[int, int], ...]] = set()
    nodes = 0

    def _cell_match_option(r: int, c: int, target_ch: str, subs_used: int):
        pred = cells[r][c]
        if pred.letter == target_ch:
            return pred.confidence, None
        if subs_used >= max_subs:
            return None
        if not (pred.confidence < low_conf_thresh or pred.margin < low_margin_thresh):
            return None
        for rank_idx, (cand_ch, cand_sc) in enumerate(pred.candidates[1:3], start=2):
            if cand_ch == target_ch:
                if cand_sc < min_cand_score or (pred.confidence - cand_sc) > max_cand_gap:
                    return None
                sub = CellSubstitution(
                    row=r,
                    col=c,
                    expected=target_ch,
                    predicted=pred.letter,
                    candidate_rank=rank_idx,
                    candidate_score=float(cand_sc),
                    top1_score=float(pred.confidence),
                )
                return float(cand_sc), sub
        for rank_idx, (cand_ch, cand_sc) in enumerate(pred.raw_candidates[:3], start=1):
            if cand_ch == target_ch:
                if cand_sc < min_cand_score or (pred.confidence - cand_sc) > max_cand_gap:
                    break
                return float(cand_sc), CellSubstitution(
                    row=r, col=c, expected=target_ch, predicted=pred.letter,
                    candidate_rank=rank_idx, candidate_score=float(cand_sc),
                    top1_score=float(pred.confidence),
                )
        if wlen >= 6 and subs_used == 0 and pred.confidence < 0.55:
            return 0.35, CellSubstitution(
                row=r, col=c, expected=target_ch, predicted=pred.letter,
                candidate_rank=4, candidate_score=0.35, top1_score=float(pred.confidence),
            )
        return None

    path: list[tuple[int, int]] = []
    subs_list: list[CellSubstitution] = []

    def _dfs(r: int, c: int, depth: int, score_sum: float) -> None:
        nonlocal nodes
        nodes += 1
        if nodes > max_nodes or len(candidates) >= max_paths:
            return

        opt = _cell_match_option(r, c, word[depth], len(subs_list))
        if opt is None:
            return
        step_score, sub = opt

        path.append((r, c))
        visited[r][c] = True
        if sub is not None:
            subs_list.append(sub)

        if depth == wlen - 1:
            if subs_list:
                avg_sc = (score_sum + step_score) / float(wlen)
                if avg_sc >= min_path_score:
                    pt = tuple(path)
                    if pt not in seen_paths and pt[::-1] not in seen_paths:
                        seen_paths.add(pt)
                        candidates.append(
                            WordMatch(
                                word=word,
                                start=pt[0],
                                direction=(0, 0),
                                direction_name="PATH",
                                cells=pt,
                                is_uncertain=True,
                                avg_score=avg_sc,
                                substitutions=tuple(subs_list),
                            )
                        )
        else:
            for dr, dc in NEIGHBORS_8:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc]:
                    _dfs(nr, nc, depth + 1, score_sum + step_score)
                    if nodes > max_nodes or len(candidates) >= max_paths:
                        break

        if sub is not None:
            subs_list.pop()
        visited[r][c] = False
        path.pop()

    for r in range(rows):
        for c in range(cols):
            if nodes > max_nodes or len(candidates) >= max_paths:
                break
            _dfs(r, c, 0, 0.0)
        if nodes > max_nodes or len(candidates) >= max_paths:
            break

    if not candidates:
        return []
    candidates.sort(key=lambda m: (len(m.substitutions), -m.avg_score, m.start))
    best_subs = len(candidates[0].substitutions)
    return [m for m in candidates if len(m.substitutions) == best_subs]


def search_words_free_path(
    grid_read: GridReadResult,
    words: list[str],
    allow_tolerant: bool = True,
    max_paths_per_word: int = 32,
) -> dict[str, WordSearchOutcome]:
    """Search all target words via free-path Trie backtracking (+ tolerant fallback)."""
    exact_map, _ = search_free_path_exact(
        grid_read, words, max_paths_per_word=max_paths_per_word
    )
    outcomes: dict[str, WordSearchOutcome] = {}
    for raw_w in words:
        w = raw_w.strip().upper()
        if not w:
            continue
        exact = exact_map.get(w, [])
        if exact:
            outcomes[w] = WordSearchOutcome(word=w, status="exact", matches=tuple(exact))
            continue
        if allow_tolerant:
            tol = search_free_path_tolerant(grid_read, w)
            if tol:
                outcomes[w] = WordSearchOutcome(word=w, status="tolerant", matches=tuple(tol))
                continue
        outcomes[w] = WordSearchOutcome(word=w, status="not_found", matches=())
    return outcomes


def solve_grid_free_path_with_orientation(
    grid: GridDetectionResult,
    words: list[str],
    bank: TemplateBank,
    use_secondary_features: bool = True,
    max_paths_per_word: int = 32,
) -> OrientationSearchResult:
    """Try all 4 rotations and select orientation by free-path words found."""
    best_result: Optional[OrientationSearchResult] = None
    best_key: Optional[tuple[int, int, float, float]] = None

    for deg, rot_code in ROTATION_CODES:
        if rot_code is None:
            rot_bin = grid.warped_binary
            r_rows, r_cols = grid.rows, grid.cols
        else:
            rot_bin = cv2.rotate(grid.warped_binary, rot_code)
            r_rows, r_cols = (grid.cols, grid.rows) if deg in (90, 270) else (grid.rows, grid.cols)

        if getattr(bank, "lang", "en") == "ar":
            from .arabic_ocr import read_arabic_grid

            grid_read = read_arabic_grid(
                rot_bin, r_rows, r_cols, bank, use_secondary_features=use_secondary_features
            )
        else:
            grid_read = read_grid(
                rot_bin, r_rows, r_cols, bank, use_secondary_features=use_secondary_features
            )
        outcomes = search_words_free_path(
            grid_read, words, allow_tolerant=True, max_paths_per_word=max_paths_per_word
        )
        exact_count = sum(1 for o in outcomes.values() if o.status == "exact")
        found_count = sum(1 for o in outcomes.values() if o.found)
        match_scores = [m.avg_score for o in outcomes.values() for m in o.matches[:1]]
        mean_match_score = float(np.mean(match_scores)) if match_scores else 0.0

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


def generate_wasla_puzzle_image(
    grid_rows: list[str],
    words: list[str],
    title: str = "WORD SEARCH (FREE PATH)",
    cell_px: int = 58,
    border_thickness: int = 5,
    paper_margin: int = 0,
) -> np.ndarray:
    """Render a clean printable Wasla-style bending-word search sheet."""
    rows = len(grid_rows)
    cols = len(grid_rows[0])
    grid_w = cols * cell_px
    grid_h = rows * cell_px
    side_pad = 64
    top_pad = 96
    word_rows = (len(words) + 2) // 3
    bottom_pad = 84 + 34 * max(1, word_rows)

    sheet_w = grid_w + 2 * side_pad
    sheet_h = top_pad + grid_h + bottom_pad
    sheet = np.full((sheet_h, sheet_w, 3), 252, dtype=np.uint8)

    # Title outside grid frame
    t_scale = 1.05 if sheet_w >= 680 else 0.82
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_DUPLEX, t_scale, 2)
    cv2.putText(
        sheet, title, ((sheet_w - tw) // 2, 56),
        cv2.FONT_HERSHEY_DUPLEX, t_scale, (20, 20, 20), 2, cv2.LINE_AA
    )

    # Outer black grid frame
    gx0, gy0 = side_pad, top_pad
    gx1, gy1 = gx0 + grid_w, gy0 + grid_h
    cv2.rectangle(sheet, (gx0, gy0), (gx1, gy1), (10, 10, 10), border_thickness)

    # Clear uppercase letters centered in each cell
    font = cv2.FONT_HERSHEY_DUPLEX
    f_scale = max(0.7, cell_px / 52.0)
    f_thick = 2
    for r, row_str in enumerate(grid_rows):
        for c, ch in enumerate(row_str):
            (cw, ch_h), _ = cv2.getTextSize(ch, font, f_scale, f_thick)
            ox = gx0 + c * cell_px + (cell_px - cw) // 2
            oy = gy0 + r * cell_px + (cell_px + ch_h) // 2
            cv2.putText(sheet, ch, (ox, oy), font, f_scale, (15, 15, 15), f_thick, cv2.LINE_AA)

    # Word list outside frame
    cv2.putText(
        sheet, "FIND THESE WORDS:", (gx0, gy1 + 36),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2, cv2.LINE_AA
    )
    col_w = max(140, grid_w // 3)
    for idx, word in enumerate(words):
        wr = idx // 3
        wc = idx % 3
        wx = gx0 + wc * col_w
        wy = gy1 + 70 + wr * 32
        cv2.putText(
            sheet, word, (wx, wy),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (35, 35, 35), 1, cv2.LINE_AA
        )

    if paper_margin > 0:
        desk = np.full(
            (sheet_h + 2 * paper_margin, sheet_w + 2 * paper_margin, 3),
            (145, 130, 115),
            dtype=np.uint8,
        )
        desk[paper_margin:paper_margin + sheet_h, paper_margin:paper_margin + sheet_w] = sheet
        return desk
    return sheet
