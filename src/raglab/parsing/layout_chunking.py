"""Layout-aware chunking: respects element types and keeps tables intact.

Rules
* a ``title`` element starts a new section and is carried as ``section`` metadata
* ``text`` elements are packed into chunks up to ``max_chars`` within one section (never across)
* a ``table`` becomes its own chunk(s) rendered as markdown; if too large it is split by rows
  and the header row is repeated in every piece, so no row is ever cut in half
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LayoutChunk:
    text: str
    element_type: str  # "text" | "table"
    section: str = ""
    page: int = 1
    meta: dict = field(default_factory=dict)


def table_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    pad = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(pad[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in pad[1:]]
    return "\n".join(lines)


def layout_chunks(elements: list[dict], max_chars: int = 500) -> list[LayoutChunk]:
    out: list[LayoutChunk] = []
    section = ""
    buf: list[str] = []
    buf_page = 1

    def flush():
        nonlocal buf
        if buf:
            out.append(LayoutChunk(" ".join(buf), "text", section, buf_page))
            buf = []

    for e in elements:
        t = e["type"]
        if t == "title":
            flush()
            section = e["text"]
            buf_page = e.get("page", 1)
        elif t == "table":
            flush()
            rows = e["rows"] or []
            md = table_to_markdown(rows)
            if len(md) <= max_chars or len(rows) <= 2:
                out.append(LayoutChunk(md, "table", section, e.get("page", 1),
                                       {"n_rows": len(rows)}))
            else:
                header, body, piece = rows[0], rows[1:], []
                for r in body:
                    if piece and len(table_to_markdown([header] + piece + [r])) > max_chars:
                        out.append(LayoutChunk(table_to_markdown([header] + piece), "table",
                                               section, e.get("page", 1),
                                               {"n_rows": len(piece) + 1, "split": True}))
                        piece = []
                    piece.append(r)
                if piece:
                    out.append(LayoutChunk(table_to_markdown([header] + piece), "table", section,
                                           e.get("page", 1),
                                           {"n_rows": len(piece) + 1, "split": True}))
        else:
            if buf and len(" ".join(buf)) + len(e["text"]) > max_chars:
                flush()
            if not buf:
                buf_page = e.get("page", 1)
            buf.append(e["text"])
    flush()
    return out

