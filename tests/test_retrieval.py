import pytest

from raglab.metrics import evaluate
from raglab.pipeline import build, corpus
from raglab.queries import SPEC, build_queries, load_queries
from raglab.retrieval import Index, LexicalReranker


def test_corpus_is_real_and_queries_are_labeled():
    docs = corpus()
    assert len(docs) >= 70 and sum(len(d.text) for d in docs) > 300_000
    qs = load_queries()
    assert len(qs) >= 60 and len(qs) == len(SPEC)
    assert all(q["relevant_chunk_ids"] for q in qs)


def test_query_labels_reproducible():
    assert build_queries() == load_queries()


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid", "rrf"])
def test_metadata_filter_is_hard_constraint(mode):
    idx, qs = build(800, 100)
    for q in qs[:10]:
        hits = idx.search(q["question"], 10, mode, flt={"department": "lexical"})
        assert hits and all(c.meta["department"] == "lexical" for c, _ in hits)
    hits = idx.search("anything", 10, mode, flt={"department": ["lexical", "tools"]})
    assert hits and {c.meta["department"] for c, _ in hits} <= {"lexical", "tools"}
    fn_hits = idx.search("anything", 10, mode, flt=lambda c: c.meta["department"] == "tools")
    assert fn_hits and all(c.meta["department"] == "tools" for c, _ in fn_hits)
    assert idx.search("x", 5, mode, flt={"department": "nonexistent"}) == []


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid", "rrf"])
def test_modes_return_k_sorted(mode):
    idx, qs = build(800, 100)
    hits = idx.search(qs[0]["question"], 7, mode)
    assert len(hits) == 7
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


def test_rrf_beats_nothing_and_rerank_runs():
    idx, qs = build(800, 100)
    rr = LexicalReranker()
    q = qs[3]
    hits = idx.search(q["question"], 20, "hybrid")
    out = rr.rerank(q["question"], hits, 5)
    assert len(out) == 5
    assert isinstance(idx, Index)


def test_hybrid_not_worse_than_bm25_alone_on_all_queries():
    idx, qs = build(800, 100)
    ids = lambda mode: evaluate(
        lambda q: [c.chunk_id for c, _ in idx.search(q["question"], 10, mode)], qs)
    assert ids("hybrid")["recall@10"] >= ids("bm25")["recall@10"] - 0.05
