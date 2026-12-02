"""Retrieval regression: fails if recall drops below the stored baseline (data/baselines.json).

Update the baseline deliberately with:  python -m raglab.exp_rag --baseline-only
"""

import pytest

from raglab.config import read_json
from raglab.embedders import get_embedder
from raglab.exp_rag import BASELINES, default_eval

TOLERANCE = 0.02  # absorbs tiny numeric differences between platforms


def _check(embedder_kind):
    emb = get_embedder(embedder_kind)
    base = read_json(BASELINES)[emb.name]["metrics"]
    now = default_eval(emb)
    for key in ("recall@1", "recall@3", "recall@5", "recall@10", "mrr"):
        assert now[key] >= base[key] - TOLERANCE, (
            f"{emb.name}: {key} regressed {now[key]:.4f} < baseline {base[key]:.4f}")


def test_recall_does_not_regress_tfidf():
    _check("tfidf")


@pytest.mark.slow
def test_recall_does_not_regress_minilm():
    pytest.importorskip("sentence_transformers")
    if "all-MiniLM-L6-v2" not in read_json(BASELINES):
        pytest.skip("MiniLM baseline is not stored")
    try:
        get_embedder("minilm")
    except Exception as exc:  # noqa: BLE001 - model files not cached / no network (e.g. CI)
        pytest.skip(f"MiniLM model is unavailable: {type(exc).__name__}")
    _check("minilm")
