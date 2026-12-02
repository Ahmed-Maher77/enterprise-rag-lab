"""Shared pipeline helpers: build an index for a chunking config and relabel the queries."""

from __future__ import annotations

from functools import lru_cache

from .chunking import Chunk, chunk_docs
from .corpus import Doc, load_corpus
from .embedders import Embedder, get_embedder
from .queries import load_queries, relevant_chunks
from .retrieval import Index


@lru_cache(maxsize=1)
def corpus() -> list[Doc]:
    return load_corpus()


def relabel(queries: list[dict], chunks: list[Chunk]) -> list[dict]:
    """Recompute relevant chunk ids for an arbitrary chunking (span overlap rule)."""
    out = []
    for q in queries:
        rel = relevant_chunks(chunks, q["doc_id"], tuple(q["span"]))
        out.append({**q, "relevant_chunk_ids": rel})
    return out


def build(size: int = 800, overlap: int = 100, embedder: Embedder | None = None,
          docs: list[Doc] | None = None):
    docs = docs or corpus()
    chunks = chunk_docs(docs, size, overlap)
    emb = embedder or get_embedder()
    return Index(chunks, emb), relabel(load_queries(), chunks)


def split_dev_test(queries: list[dict]) -> tuple[list[dict], list[dict]]:
    """Deterministic split: even positions = dev (tuning), odd = held-out test."""
    return queries[0::2], queries[1::2]
