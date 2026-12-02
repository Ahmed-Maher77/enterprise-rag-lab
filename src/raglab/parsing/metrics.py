"""Per-parser metrics computed against saved ground truth."""

from __future__ import annotations

import re
from collections import Counter


def _toks(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def text_coverage(parsed_text: str, truth_paragraphs: list[str], truth_tables: list) -> float:
    """Fraction of ground-truth word tokens (multiset) present in parsed output."""
    gt = Counter()
    for p in truth_paragraphs:
        gt.update(_toks(p))
    for t in truth_tables:
        for r in t:
            for c in r:
                gt.update(_toks(c))
    got = Counter(_toks(parsed_text))
    total = sum(gt.values())
    return sum(min(n, got[w]) for w, n in gt.items()) / total if total else 1.0


def _norm_cell(c: str) -> str:
    return " ".join(_toks(c))


def table_cell_accuracy(pred_tables: list, truth_tables: list) -> float | None:
    """Share of ground-truth cells reproduced at the same (row, col) in the best predicted table.

    Returns None when the document has no ground-truth tables.
    """
    if not truth_tables:
        return None
    total = hit = 0
    for gt in truth_tables:
        best = 0
        for pt in pred_tables:
            m = sum(1 for i, r in enumerate(gt) for j, c in enumerate(r)
                    if i < len(pt) and j < len(pt[i]) and _norm_cell(pt[i][j]) == _norm_cell(c))
            best = max(best, m)
        hit += best
        total += sum(len(r) for r in gt)
    return hit / total


def reading_order_errors(parsed_text: str, truth_paragraphs: list[str]) -> tuple[int, int]:
    """(inversions, missing). Locate each ground-truth paragraph by its first 4 tokens in the
    parsed token stream; count pairs of paragraphs emitted in the wrong relative order."""
    stream = _toks(parsed_text)
    pos = []
    missing = 0
    for p in truth_paragraphs:
        head = _toks(p)[:4]
        idx = next((i for i in range(len(stream) - len(head) + 1)
                    if stream[i:i + len(head)] == head), None)
        if idx is None:
            missing += 1
        else:
            pos.append(idx)
    inv = sum(1 for i in range(len(pos)) for j in range(i + 1, len(pos)) if pos[i] > pos[j])
    return inv, missing

