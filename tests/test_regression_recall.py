"""Retrieval regression: fails if recall drops below the stored baseline (data/baselines.json).

Update the baseline deliberately with:  python -m raglab.exp_rag --baseline-only
"""

import numpy as np
import pytest

from raglab.config import read_json
from raglab.embedders import Embedder, get_embedder
from raglab.exp_rag import BASELINES, eval_baselines

# Tighter than 1 query across the 63-query set (1/63 ~= 0.0159) so even a single-query
# regression fails while still absorbing 4-decimal rounding in data/baselines.json.
TOLERANCE = 0.001
METRICS = ("recall@1", "recall@3", "recall@5", "recall@10", "mrr")


def assert_no_regression(
    emb: Embedder, baselines: dict | None = None, tolerance: float = TOLERANCE
) -> None:
    entry = (baselines or read_json(BASELINES))[emb.name]
    now = eval_baselines(emb)
    for mode, base_key in (("dense", "metrics"), ("hybrid", "hybrid")):
        base = entry[base_key]
        for key in METRICS:
            assert now[mode][key] >= base[key] - tolerance, (
                f"{emb.name} ({mode}): {key} regressed {now[mode][key]:.4f} "
                f"< baseline {base[key]:.4f} (tol={tolerance})"
            )


def test_recall_does_not_regress_tfidf():
    assert_no_regression(get_embedder("tfidf"))


def test_regression_check_fails_on_degraded_retrieval():
    class _BrokenEmbedder(Embedder):
        name = "tfidf-svd-128"
        dim = 8

        def fit(self, texts: list[str]) -> Embedder:
            return self

        def encode(self, texts: list[str]) -> np.ndarray:
            # Constant vector destroys dense similarity and degrades hybrid ranking too.
            out = np.zeros((len(texts), self.dim), dtype="float32")
            out[:, 0] = 1.0
            return out

    with pytest.raises(AssertionError, match="regressed"):
        assert_no_regression(_BrokenEmbedder())


@pytest.mark.slow
def test_recall_does_not_regress_minilm():
    pytest.importorskip("sentence_transformers")
    baselines = read_json(BASELINES)
    if "all-MiniLM-L6-v2" not in baselines:
        pytest.skip("MiniLM baseline is not stored")
    try:
        emb = get_embedder("minilm")
    except Exception as exc:  # noqa: BLE001 - model files not cached / no network (e.g. CI)
        pytest.skip(f"MiniLM model is unavailable: {type(exc).__name__}")
    assert_no_regression(emb, baselines)
