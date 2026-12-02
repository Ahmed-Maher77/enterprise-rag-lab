"""Labeled query set.

How the labels were made (also documented in docs/corpus.md):
  1. Each question was written by hand as a *paraphrase* of one fact in one corpus document.
  2. The fact is anchored by an ``evidence`` string copied verbatim from the document text.
  3. ``build_queries`` locates the evidence span in the whitespace-normalised document and
     asserts it exists exactly once. A chunk is *relevant* iff it overlaps the span by at least
     half of the span (or contains it) - so labels are recomputed consistently for every
     chunk size / overlap in the grid search.
Relevant chunk IDs for the default chunking are saved in data/queries.json.
"""

from __future__ import annotations

from .chunking import Chunk
from .config import DATA, read_json, write_json
from .corpus import Doc, load_corpus

# (question, doc_id, evidence-substring)
SPEC: list[tuple[str, str, str]] = [
    ("What is a simple assert statement equivalent to?", "assert", "if __debug__: if not expression: raise AssertionError"),
    ("At what points can a Python coroutine be paused and resumed?", "async",
     "can be suspended and resumed at many points"),
    ("What does evaluating a name that is bound to an object produce?", "atom-identifiers",
     "evaluation of the atom yields that object"),
    ("What kind of object may appear before the dot in an attribute reference?", "attribute-references",
     "supports attribute references"),
    ("How is augmented assignment defined in terms of other operations?", "augassign",
     "combination, in a single statement, of a binary operation and an assignment statement"),
    ("What does the await expression do to the running coroutine?", "await",
     "Suspend the execution of"),
    ("How many priority levels do binary arithmetic operators have besides power?", "binary",
     "there are only two levels"),
    ("Do the three bitwise operators share one precedence level?", "bitwise",
     "Each of the three bitwise operations has a different priority level"),
    ("What are code objects used for by the interpreter?", "bltin-code-objects",
     "Code objects are used by the implementation"),
    ("How many ellipsis objects exist in Python?", "bltin-ellipsis-object",
     "There is exactly one ellipsis object"),
    ("Which object do functions without an explicit return value give back?", "bltin-null-object",
     "This object is returned by functions that"),
    ("How do you obtain the type of an object?", "bltin-type-objects",
     "Type objects represent the various object types"),
    ("Which values count as false in boolean contexts?", "booleans",
     "the following values are interpreted as false"),
    ("Which loops can a break statement appear in?", "break", "It terminates the nearest enclosing loop"),
    ("How do I make an instance callable like a function?", "callable-types",
     "object.__call__(self[, args...])"),
    ("What is a call expression?", "calls", "A call calls a callable object"),
    ("Is a class definition executed at runtime?", "class",
     "A class definition is an executable statement."),
    ("Is the priority of comparison operators the same as in C?", "comparisons",
     "all comparison operations in Python have the same priority"),
    ("What does a context manager establish for a with block?", "context-managers",
     "is an object that defines the runtime context to be established"),
    ("What does continue do inside a loop?", "continue",
     "It continues with the next cycle of the nearest enclosing loop"),
    ("What happens when one numeric argument is complex?", "conversions",
     "If either argument is a complex number, the other is converted to complex"),
    ("In what order are targets deleted by a del statement?", "del",
     "recursively deletes each target, from left to right"),
    ("What is a dict display?", "dict", "A dictionary display is a possibly empty series of dict items"),
    ("When are free variables resolved - compile time or runtime?", "dynamic-features",
     "Name resolution of free variables occurs at runtime, not at compile time"),
    ("How does an if statement choose which block to run?", "if",
     "It selects exactly one of the suites by evaluating the expressions one by one"),
    ("What are exceptions for in Python?", "exceptions",
     "Exceptions are a means of breaking out of the normal flow of control"),
    ("How are floating-point literals defined lexically?", "floating",
     "Floating-point literals are described by the following lexical definitions"),
    ("What is the for statement used to do?", "for",
     "is used to iterate over the elements of a sequence"),
    ("What does a function definition create?", "function",
     "A function definition defines a user-defined function object"),
    ("What does the global statement do to listed identifiers?", "global",
     "causes the listed identifiers to be interpreted as globals"),
    ("Which names are not imported by from module import star?", "id-classes", "Not imported by"),
    ("Which Unicode standard underlies identifier syntax?", "identifiers",
     "based on the Unicode standard annex UAX-31"),
    ("What does an imaginary literal evaluate to?", "imaginary",
     "yields a complex number with a real part of 0.0"),
    ("Which operators test membership?", "in", "test for membership."),
    ("How are integer literals described?", "integers",
     "Integer literals are described by the following lexical definitions"),
    ("What are lambda expressions for?", "lambda", "are used to create anonymous functions"),
    ("What does a list display produce?", "lists", "A list display yields a new list object"),
    ("How are names related to objects?", "naming",
     "refer to objects. Names are introduced by name binding operations."),
    ("Which scopes does nonlocal refer to?", "nonlocal",
     "its nonlocal scopes are the local scopes of the enclosing functions"),
    ("Are there literals for complex numbers?", "numbers", "There are no complex literals"),
    ("What should be done with numeric methods that a type does not support?", "numeric-types",
     "should be left undefined"),
    ("How is all data represented in a Python program?", "objects",
     "All data in a Python program is represented by objects or by relations between objects."),
    ("How are operators in the same precedence box grouped?", "operator-summary",
     "Operators in the same box have the same precedence."),
    ("What does the pass statement do?", "pass", "is a null operation"),
    ("How tightly does the power operator bind relative to unary operators?", "power",
     "binds more tightly than unary operators on its left"),
    ("What does a bare raise do?", "raise",
     "re-raises the exception that is currently being handled"),
    ("What does return do to the current function call?", "return",
     "leaves the current function call with the expression list"),
    ("Does the object class provide container methods?", "sequence-types",
     "None of them are provided by the"),
    ("How are bits shifted by the shifting operators?", "shifting",
     "shift the first argument to the left or right by the number of bits"),
    ("What does a slicing select?", "slicings",
     "A slicing selects a range of items in a sequence object"),
    ("Which attributes are added as read-only by the implementation?", "specialattrs",
     "special read-only attributes"),
    ("How are string literals described lexically?", "strings",
     "String literals are described by the following lexical definitions"),
    ("What does subscripting a generic class return?", "subscriptions",
     "will generally return a GenericAlias object"),
    ("When is an object considered true by default?", "truth",
     "By default, an object is considered true unless its class defines either"),
    ("What does the try statement specify?", "try",
     "specifies exception handlers and/or cleanup code"),
    ("What is the only operation on a function object?", "typesfunctions",
     "The only operation on a function object is to call it"),
    ("What is a method in Python?", "typesmethods",
     "Methods are functions that are called using the attribute notation."),
    ("What is the only special operation on a module?", "typesmodules",
     "The only special operation on a module is attribute access"),
    ("Which operations exist on mutable sequence types?", "typesseq-mutable",
     "The operations in the following table are defined on mutable sequence types."),
    ("What does unary minus yield?", "unary", "yields the negation of its numeric argument"),
    ("When does a while loop stop repeating?", "while",
     "repeated execution as long as an expression is true"),
    ("Why was the with statement introduced?", "with", "encapsulated for convenient reuse"),
    ("Is a yield statement different from a yield expression?", "yield",
     "semantically equivalent to a yield expression"),
]


def locate(doc: Doc, evidence: str) -> tuple[int, int]:
    n = doc.text.count(evidence)
    if n != 1:
        raise ValueError(f"{doc.doc_id}: evidence {evidence!r} occurs {n} times")
    s = doc.text.index(evidence)
    return s, s + len(evidence)


def relevant_chunks(chunks: list[Chunk], doc_id: str, span: tuple[int, int]) -> list[str]:
    s, e = span
    need = 0.5 * (e - s)
    out = []
    for c in chunks:
        if c.doc_id != doc_id:
            continue
        ov = min(c.end, e) - max(c.start, s)
        if ov >= need:
            out.append(c.chunk_id)
    return out


def build_queries(docs: list[Doc] | None = None) -> list[dict]:
    from .chunking import chunk_docs

    docs = docs or load_corpus()
    dmap = {d.doc_id: d for d in docs}
    chunks = chunk_docs(docs)
    out = []
    for i, (q, doc_id, ev) in enumerate(SPEC):
        span = locate(dmap[doc_id], ev)
        rel = relevant_chunks(chunks, doc_id, span)
        assert rel, f"no relevant chunk for {q}"
        out.append({"qid": f"q{i:03d}", "question": q, "doc_id": doc_id, "evidence": ev,
                    "span": list(span), "department": dmap[doc_id].meta["department"],
                    "relevant_chunk_ids": rel})
    return out


QUERIES_PATH = DATA / "queries.json"


def load_queries() -> list[dict]:
    return read_json(QUERIES_PATH)


if __name__ == "__main__":
    qs = build_queries()
    write_json(QUERIES_PATH, qs)
    print(f"wrote {len(qs)} queries -> {QUERIES_PATH}")
