"""Real document corpus: the Python Language Reference help topics.

Source: ``pydoc_data.topics`` from CPython 3.12.13, pinned as a snapshot in
``data/pydoc_topics_cpython-3.12.13.json.gz`` (text of the Python Language
Reference / library docs, (c) Python Software Foundation, PSF licence). It is offline,
deterministic and real prose, so no download is needed.  See docs/corpus.md.
"""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field

from raglab.config import DATA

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


CORPUS_SNAPSHOT = DATA / "pydoc_topics_cpython-3.12.13.json.gz"


def load_topics() -> dict[str, str]:
    """Return the pinned ``pydoc_data.topics`` snapshot.

    The topics text changes between CPython patch releases, so reading the installed module
    would make labels, baselines and reports depend on the local Python patch version.
    The snapshot was taken from CPython 3.12.13 and is the corpus every report was built on.
    """
    with gzip.open(CORPUS_SNAPSHOT, "rt", encoding="utf-8") as f:
        return json.load(f)["topics"]


def load_corpus() -> list[Doc]:
    topics = load_topics()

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
                                    "source": "pydoc_data.topics (CPython 3.12.13 snapshot)"}))
    return docs
