"""Parser adapters. Each returns ``Parsed(text, tables, elements)``.

* text     - the document text in the order the parser emits it
* tables   - list of tables, each a list of rows of cell strings
* elements - [{"type": "title|text|table", "text": str, "rows": [[..]] | None, "page": int}]

Adapters: PyMuPDF, pdfplumber, Unstructured, RapidOCR (OCR), plus native DOCX/HTML readers.
LlamaParse is documented as a plug-in (``LlamaParseAdapter``) and only runs with LLAMA_CLOUD_API_KEY.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Parsed:
    text: str = ""
    tables: list[list[list[str]]] = field(default_factory=list)
    elements: list[dict] = field(default_factory=list)


def _clean(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def _rows(table) -> list[list[str]]:
    return [[_clean(c) for c in r] for r in table]


# ----------------------------------------------------------------------------- PyMuPDF
def parse_pymupdf(path: Path) -> Parsed:
    import pymupdf as fitz

    out = Parsed()
    texts = []
    with fitz.open(path) as doc:
        for pno, page in enumerate(doc, 1):
            tabs = page.find_tables().tables
            boxes = [fitz.Rect(t.bbox) for t in tabs]
            sizes = {}
            for b in page.get_text("dict")["blocks"]:
                for ln in b.get("lines", []):
                    for sp in ln["spans"]:
                        sizes[round(sp["size"])] = sizes.get(round(sp["size"]), 0) + len(sp["text"])
            body = max(sizes, key=sizes.get) if sizes else 10
            items = []  # (y, x, element)
            for b in page.get_text("dict")["blocks"]:
                if b["type"] != 0 or any(fitz.Rect(b["bbox"]).intersects(bx) for bx in boxes):
                    continue
                txt = _clean(" ".join(sp["text"] for ln in b["lines"] for sp in ln["spans"]))
                if not txt:
                    continue
                big = max(sp["size"] for ln in b["lines"] for sp in ln["spans"])
                items.append((b["bbox"][1], b["bbox"][0],
                              {"type": "title" if big >= body + 3 else "text", "text": txt,
                               "rows": None, "page": pno}))
            order = list(range(len(items)))  # content-stream order (keeps column order)
            elems = [items[i][2] for i in order]
            for t, bx in zip(tabs, boxes):
                rows = _rows(t.extract())
                out.tables.append(rows)
                pos = sum(1 for it in items if it[0] < bx.y0)
                elems.insert(min(pos, len(elems)), {"type": "table", "text": "", "rows": rows,
                                                    "page": pno})
            out.elements += elems
            texts.append(" ".join(e["text"] for e in elems if e["type"] != "table") + " "
                         + " ".join(" ".join(" ".join(r) for r in rr) for rr in
                                    [e["rows"] for e in elems if e["type"] == "table"]))
    out.text = " ".join(texts)
    return out


# ----------------------------------------------------------------------------- pdfplumber
def parse_pdfplumber(path: Path) -> Parsed:
    import pdfplumber

    out = Parsed()
    texts = []
    with pdfplumber.open(path) as pdf:
        for pno, page in enumerate(pdf.pages, 1):
            txt = page.extract_text() or ""  # line-based: interleaves columns
            texts.append(txt)
            for t in page.extract_tables():
                out.tables.append(_rows(t))
                out.elements.append({"type": "table", "text": "", "rows": _rows(t), "page": pno})
            for ln in txt.splitlines():
                if ln.strip():
                    out.elements.append({"type": "text", "text": _clean(ln), "rows": None,
                                         "page": pno})
    out.text = _clean(" ".join(texts))
    return out


# ----------------------------------------------------------------------------- Unstructured
def parse_unstructured(path: Path) -> Parsed:
    from bs4 import BeautifulSoup

    ext = path.suffix.lower()
    if ext == ".pdf":
        from unstructured.partition.pdf import partition_pdf

        els = partition_pdf(filename=str(path), strategy="fast")
    elif ext == ".docx":
        from unstructured.partition.docx import partition_docx

        els = partition_docx(filename=str(path))
    else:
        from unstructured.partition.html import partition_html

        els = partition_html(filename=str(path))
    out = Parsed()
    parts = []
    for e in els:
        cat = type(e).__name__
        if cat == "Table":
            html = getattr(e.metadata, "text_as_html", None)
            rows = []
            if html:
                soup = BeautifulSoup(html, "html.parser")
                rows = _rows([[c.get_text() for c in tr.find_all(["td", "th"])]
                              for tr in soup.find_all("tr")])
            else:
                rows = [[_clean(e.text)]]
            out.tables.append(rows)
            out.elements.append({"type": "table", "text": _clean(e.text), "rows": rows, "page": 1})
        else:
            out.elements.append({"type": "title" if cat == "Title" else "text",
                                 "text": _clean(e.text), "rows": None, "page": 1})
        parts.append(_clean(e.text))
    out.text = _clean(" ".join(parts))
    return out


# ----------------------------------------------------------------------------- OCR
def parse_ocr(path: Path) -> Parsed:
    """RapidOCR on a 2x render of each page. Text only (no table structure)."""
    import numpy as np
    import pymupdf as fitz
    from rapidocr_onnxruntime import RapidOCR

    eng = RapidOCR()
    out = Parsed()
    with fitz.open(path) as doc:
        for pno, page in enumerate(doc, 1):
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width,
                                                                       pix.n)[:, :, :3]
            res, _ = eng(img)
            lines = sorted(res or [], key=lambda r: (round(r[0][0][1] / 12), r[0][0][0]))
            for r in lines:
                out.elements.append({"type": "text", "text": _clean(r[1]), "rows": None,
                                     "page": pno})
    out.text = _clean(" ".join(e["text"] for e in out.elements))
    return out


# ----------------------------------------------------------------------------- native office
def parse_docx_native(path: Path) -> Parsed:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(str(path))
    out = Parsed()
    parts = []
    for child in d.element.body.iterchildren():
        if child.tag.endswith("}p"):
            p = Paragraph(child, d)
            if p.text.strip():
                typ = "title" if p.style.name.lower().startswith(("heading", "title")) else "text"
                out.elements.append({"type": typ, "text": _clean(p.text), "rows": None, "page": 1})
                parts.append(_clean(p.text))
        elif child.tag.endswith("}tbl"):
            t = Table(child, d)
            rows = _rows([[c.text for c in r.cells] for r in t.rows])
            out.tables.append(rows)
            out.elements.append({"type": "table", "text": "", "rows": rows, "page": 1})
            parts.append(" ".join(" ".join(r) for r in rows))
    out.text = _clean(" ".join(parts))
    return out


def parse_html_native(path: Path) -> Parsed:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    out = Parsed()
    parts = []
    for el in soup.body.find_all(["h1", "h2", "h3", "p", "table"], recursive=False):
        if el.name == "table":
            rows = _rows([[c.get_text() for c in tr.find_all(["td", "th"])]
                          for tr in el.find_all("tr")])
            out.tables.append(rows)
            out.elements.append({"type": "table", "text": "", "rows": rows, "page": 1})
            parts.append(" ".join(" ".join(r) for r in rows))
        else:
            out.elements.append({"type": "title" if el.name.startswith("h") else "text",
                                 "text": _clean(el.get_text()), "rows": None, "page": 1})
            parts.append(_clean(el.get_text()))
    out.text = _clean(" ".join(parts))
    return out


# ----------------------------------------------------------------------------- LlamaParse
class LlamaParseAdapter:
    """Plug-in point for LlamaParse (needs ``pip install llama-parse`` and LLAMA_CLOUD_API_KEY).

    Usage::

        from raglab.parsing.parsers import LlamaParseAdapter, REGISTRY
        REGISTRY["llamaparse"] = (LlamaParseAdapter(), {".pdf", ".docx", ".html"})

    Not executed in this repo's reports: no key was available.
    """

    @staticmethod
    def available() -> bool:
        return bool(os.environ.get("LLAMA_CLOUD_API_KEY"))

    def __call__(self, path: Path) -> Parsed:
        from llama_parse import LlamaParse

        docs = LlamaParse(result_type="markdown").load_data(str(path))
        text = "\n".join(d.text for d in docs)
        tables = []
        for block in re.findall(r"((?:^\|.*\|\s*$\n?)+)", text, flags=re.MULTILINE):
            rows = [[_clean(c) for c in ln.strip().strip("|").split("|")]
                    for ln in block.strip().splitlines() if not re.match(r"^\|[-\s|:]+\|$", ln)]
            tables.append(rows)
        return Parsed(text=_clean(text), tables=tables,
                      elements=[{"type": "text", "text": _clean(text), "rows": None, "page": 1}])


PDF, DOCX, HTML = {".pdf"}, {".docx"}, {".html"}
REGISTRY = {
    "pymupdf": (parse_pymupdf, PDF),
    "pdfplumber": (parse_pdfplumber, PDF),
    "unstructured": (parse_unstructured, PDF | DOCX | HTML),
    "ocr-rapidocr": (parse_ocr, PDF),
    "python-docx (native)": (parse_docx_native, DOCX),
    "bs4 (native html)": (parse_html_native, HTML),
}

