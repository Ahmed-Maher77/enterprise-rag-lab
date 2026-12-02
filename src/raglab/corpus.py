"""Real document corpus: the Python Language Reference help topics.

Source: ``pydoc_data.topics`` shipped inside CPython 3.12 (text of the Python Language
Reference / library docs, (c) Python Software Foundation, PSF licence). It is offline,
deterministic and real prose, so no download is needed.  See docs/corpus.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# topic key -> department (used as the metadata filter / tenant routing field)
_DEPT = {
    "statements": ["assert", "assignment", "augassign", "async", "break", "continue", "del", "for", "global", "if", "import", "nonlocal", "pass", "raise", "return", "try", "while", "with", "yield", "compound", "class", "function", "lambda"],
    "expressions": ["atom-identifiers", "atom-literals", "attribute-references", "await", "binary", "bitwise", "booleans", "calls", "comparisons", "dict", "exprlists", "in", "lists", "power", "shifting", "slicings", "subscriptions", "unary", "operator-summary", "conversions"],
    "lexical": ["floating", "id-classes", "identifiers", "imaginary", "integers", "numbers", "strings"],
    "data-model": ["attribute-access", "callable-types", "context-managers", "customization", "dynamic-features", "exceptions", "execmodel", "naming", "numeric-types", "objects", "sequence-types", "specialattrs", "specialnames", "types"],
    "builtin-types": ["bltin-code-objects", "bltin-ellipsis-object", "bltin-null-object", "bltin-type-objects", "truth", "typesfunctions", "typesmethods", "typesmodules", "typesseq", "typesseq-mutable", "typesmapping", "string-methods", "formatstrings"],
    "tools": ["debugger"],
}
DEPARTMENT = {k: d for d, ks in _DEPT.items() for k in ks}
RESTRICTED_DEPTS = {"tools"}  # treated as "restricted" in governance demos


@dataclass
class Doc:
    doc_id: str
    text: str
    meta: dict = field(default_factory=dict)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def load_corpus() -> list[Doc]:
    from pydoc_data.topics import topics

    docs: list[Doc] = []
    seen: set[str] = set()
    for key in sorted(topics):
        if key == "else":  # alias of 'if' (identical text)
            continue
        text = normalize(topics[key])
        if text in seen:  # 'if' and 'else' share the same text
            continue
        seen.add(text)
        dept = DEPARTMENT.get(key, "data-model")
        docs.append(Doc(key, text, {"doc_id": key, "department": dept,
                                    "title": text.split(" ****")[0][:80],
                                    "source": "pydoc_data.topics (CPython 3.12)"}))
    return docs
