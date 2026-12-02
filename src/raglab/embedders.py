"""Embedder interface with a real local model and a tiny CI fallback.

* ``MiniLMEmbedder``  - sentence-transformers all-MiniLM-L6-v2 (real local model, 384-d)
* ``TfidfSvdEmbedder`` - TF-IDF + truncated SVD (no downloads; used in CI)

Selection: env ``RAGLAB_EMBEDDER`` = ``minilm`` | ``tfidf`` | ``auto`` (default: minilm if
importable and loadable, else tfidf).  Every report prints ``embedder.name``.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    name: str = "base"
    dim: int = 0

    @abstractmethod
    def fit(self, texts: list[str]) -> Embedder:
        """Learn corpus statistics (no-op for pretrained models)."""

    @abstractmethod
    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised float32 matrix (n, dim)."""


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


class TfidfSvdEmbedder(Embedder):
    def __init__(self, dim: int = 128, seed: int = 0):
        self.target_dim = dim
        self.seed = seed
        self.name = f"tfidf-svd-{dim}"
        self._vec = None
        self._svd = None

    def fit(self, texts):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=1,
                                    token_pattern=r"(?u)\b\w+\b")
        m = self._vec.fit_transform(texts)
        k = max(2, min(self.target_dim, m.shape[0] - 1, m.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=k, random_state=self.seed).fit(m)
        self.dim = k
        return self

    def encode(self, texts):
        assert self._vec is not None, "call fit() first"
        return _l2(self._svd.transform(self._vec.transform(texts)))


class MiniLMEmbedder(Embedder):
    MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self._m = SentenceTransformer(self.MODEL, device="cpu")
        self.name = "all-MiniLM-L6-v2"
        self.dim = self._m.get_sentence_embedding_dimension()

    def fit(self, texts):
        return self

    def encode(self, texts):
        return _l2(self._m.encode(texts, batch_size=64, show_progress_bar=False))


_CACHE: dict[str, Embedder] = {}


def get_embedder(kind: str | None = None) -> Embedder:
    kind = (kind or os.environ.get("RAGLAB_EMBEDDER", "auto")).lower()
    if kind in _CACHE:
        return _CACHE[kind]
    emb: Embedder | None = None
    if kind in ("minilm", "auto"):
        try:
            emb = MiniLMEmbedder()
        except Exception as e:
            if kind == "minilm":
                raise
            print(f"[embedder] MiniLM unavailable ({type(e).__name__}); using TF-IDF+SVD fallback")
    if emb is None:
        return TfidfSvdEmbedder()  # stateful (fit per corpus): never cached
    _CACHE[kind] = emb
    return emb
