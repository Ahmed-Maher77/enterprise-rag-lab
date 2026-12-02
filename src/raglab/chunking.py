"""Chunking strategies: fixed-size with overlap, and parent-child."""

from __future__ import annotations

from dataclasses import dataclass, field

from .corpus import Doc


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    start: int
    end: int
    meta: dict = field(default_factory=dict)
    parent_id: str | None = None


def chunk_text(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Return (start, end) char spans, preferring to cut at whitespace."""
    assert 0 <= overlap < size
    spans, i, n = [], 0, len(text)
    while i < n:
        j = min(i + size, n)
        if j < n:
            k = text.rfind(" ", i + size // 2, j)
            j = k if k != -1 else j
        spans.append((i, j))
        if j >= n:
            break
        i = max(j - overlap, i + 1)
        while i < n and text[i] != " " and i > 0 and text[i - 1] != " ":
            i += 1  # start on a word boundary
    return spans


def chunk_docs(docs: list[Doc], size: int = 800, overlap: int = 100) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        for idx, (s, e) in enumerate(chunk_text(d.text, size, overlap)):
            out.append(Chunk(f"{d.doc_id}::c{idx}", d.doc_id, d.text[s:e].strip(), s, e,
                             dict(d.meta)))
    return out


def parent_child(docs: list[Doc], parent_size: int = 1600, child_size: int = 400,
                 child_overlap: int = 50) -> tuple[list[Chunk], dict[str, Chunk]]:
    """Small child chunks for matching; large parent chunks returned as context."""
    parents = chunk_docs(docs, parent_size, 0)
    pmap = {p.chunk_id: p for p in parents}
    kids: list[Chunk] = []
    for p in parents:
        for idx, (s, e) in enumerate(chunk_text(p.text, child_size, child_overlap)):
            kids.append(Chunk(f"{p.chunk_id}.k{idx}", p.doc_id, p.text[s:e].strip(),
                              p.start + s, p.start + e, dict(p.meta), parent_id=p.chunk_id))
    return kids, pmap
