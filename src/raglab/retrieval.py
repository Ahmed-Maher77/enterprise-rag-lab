"""Dense + BM25 + hybrid retrieval over chunks, with metadata filters and re-rankers."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .embedders import Embedder

_TOK = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
STOP = {"a", "an", "the", "of", "to", "is", "are", "was", "be", "in", "on", "for", "and", "or", "it", "its", "that", "this", "what", "which", "how", "do", "does", "can", "with", "as", "by", "at", "from", "when", "why", "who"}


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOK.findall(text) if t.lower() not in STOP]


Filter = dict[str, Any] | Callable[[Chunk], bool] | None


def make_mask(chunks: list[Chunk], flt: Filter) -> np.ndarray:
    """Metadata filter -> boolean mask. dict values: scalar equality or list/set membership."""
    if flt is None:
        return np.ones(len(chunks), dtype=bool)
    if callable(flt):
        return np.array([bool(flt(c)) for c in chunks])

    def ok(c: Chunk) -> bool:
        for k, v in flt.items():
            have = c.meta.get(k)
            if isinstance(v, (list, set, tuple, frozenset)):
                if have not in v:
                    return False
            elif have != v:
                return False
        return True

    return np.array([ok(c) for c in chunks])


def _minmax(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x, dtype="float64")
    if mask.any():
        v = x[mask]
        lo, hi = v.min(), v.max()
        out[mask] = (v - lo) / (hi - lo) if hi > lo else 0.0
    return out


class Index:
    def __init__(self, chunks: list[Chunk], embedder: Embedder):
        self.chunks = chunks
        self.embedder = embedder
        texts = [c.text for c in chunks]
        embedder.fit(texts)
        self.emb = embedder.encode(texts)
        self._query_vectors: dict[str, np.ndarray] = {}
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        self.pos = {c.chunk_id: i for i, c in enumerate(chunks)}

    # -- raw score vectors -------------------------------------------------
    def dense_scores(self, query: str) -> np.ndarray:
        if query not in self._query_vectors:
            self._query_vectors[query] = self.embedder.encode([query])[0]
        return self.emb @ self._query_vectors[query]

    def bm25_scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype="float64")

    # -- ranking -----------------------------------------------------------
    def search(self, query: str, k: int = 10, mode: str = "dense", alpha: float = 0.5,
               flt: Filter = None, rrf_k: int = 60, mask: np.ndarray | None = None
               ) -> list[tuple[Chunk, float]]:
        """mode: dense | bm25 | hybrid (alpha*dense + (1-alpha)*bm25, min-max) | rrf."""
        mask = make_mask(self.chunks, flt) if mask is None else mask
        d = self.dense_scores(query) if mode != "bm25" else None
        b = self.bm25_scores(query) if mode != "dense" else None
        if mode == "dense":
            s = d
        elif mode == "bm25":
            s = b
        elif mode == "hybrid":
            s = alpha * _minmax(d, mask) + (1 - alpha) * _minmax(b, mask)
        elif mode == "rrf":
            s = self.rrf_from([d, b], mask, rrf_k)
        else:
            raise ValueError(mode)
        s = np.where(mask, s, -np.inf)
        k = min(k, int(mask.sum()))
        if k <= 0:
            return []
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top], kind="stable")]
        return [(self.chunks[i], float(s[i])) for i in top]

    @staticmethod
    def rrf_from(score_lists: list[np.ndarray], mask: np.ndarray, k: int = 60,
                 weights: list[float] | None = None) -> np.ndarray:
        weights = weights or [1.0] * len(score_lists)
        total = np.zeros(len(mask), dtype="float64")
        for w, s in zip(weights, score_lists):
            s = np.where(mask, s, -np.inf)
            order = np.argsort(-s, kind="stable")
            ranks = np.empty(len(s), dtype="int64")
            ranks[order] = np.arange(1, len(s) + 1)
            total += w / (k + ranks)
        return total


# --------------------------------------------------------------------------- re-rankers
class Reranker:
    name = "base"

    def score(self, query: str, texts: list[str]) -> list[float]:
        raise NotImplementedError

    def rerank(self, query: str, hits: list[tuple[Chunk, float]], k: int = 10):
        sc = self.score(query, [c.text for c, _ in hits])
        order = np.argsort(-np.asarray(sc), kind="stable")[:k]
        return [(hits[i][0], float(sc[i])) for i in order]


class CrossEncoderReranker(Reranker):
    """Local cross-encoder (sentence-transformers). Real model."""

    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model, device="cpu")
        self.name = model.split("/")[-1]

    def score(self, query, texts):
        return list(self.model.predict([(query, t) for t in texts], show_progress_bar=False))


class LexicalReranker(Reranker):
    """Fallback when no cross-encoder is available: query-term coverage + BM25 on candidates."""

    name = "lexical-overlap-fallback"

    def score(self, query, texts):
        q = set(tokenize(query))
        if not texts:
            return []
        bm = BM25Okapi([tokenize(t) for t in texts]).get_scores(list(q))
        cov = [len(q & set(tokenize(t))) / max(1, len(q)) for t in texts]
        return [float(b) / (1 + max(bm)) + c for b, c in zip(bm, cov)]


class CohereReranker(Reranker):
    """Adapter for Cohere Rerank (needs COHERE_API_KEY and the ``cohere`` package).

    Not exercised in CI or in the generated reports (no key available); see docs.
    """

    def __init__(self, model: str = "rerank-english-v3.0", api_key: str | None = None):
        import cohere  # optional dependency

        key = api_key or os.environ.get("COHERE_API_KEY")
        if not key:
            raise RuntimeError("COHERE_API_KEY not set")
        self.client = cohere.Client(key)
        self.model = model
        self.name = f"cohere-{model}"

    def score(self, query, texts):
        res = self.client.rerank(model=self.model, query=query, documents=texts, top_n=len(texts))
        out = [0.0] * len(texts)
        for r in res.results:
            out[r.index] = float(r.relevance_score)
        return out


def get_reranker() -> Reranker:
    try:
        return CrossEncoderReranker()
    except Exception as e:  # noqa: BLE001
        print(f"[reranker] cross-encoder unavailable ({type(e).__name__}); using lexical fallback")
        return LexicalReranker()
