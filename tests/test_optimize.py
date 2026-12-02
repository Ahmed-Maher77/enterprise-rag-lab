import numpy as np

from raglab.chunking import parent_child
from raglab.corpus import Doc
from raglab.embedders import Embedder
from raglab.exp_optimize import compress, multi_query, pc_search, rrf_weighted, tune_fusion
from raglab.retrieval import Index
from raglab.stubs import StubLLM


class _KeywordEmbedder(Embedder):
    """Tiny deterministic bag-of-keywords embedder for fast synthetic S16 tests."""

    def __init__(self, vocab: list[str]):
        self.vocab = vocab
        self.dim = len(vocab)
        self.name = "keyword-test"

    def fit(self, texts: list[str]) -> Embedder:
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, txt in enumerate(texts):
            low = txt.lower()
            for j, tok in enumerate(self.vocab):
                out[i, j] = float(low.count(tok))
            n = float(np.linalg.norm(out[i]))
            if n > 0:
                out[i] /= n
        return out


def _synthetic_docs() -> list[Doc]:
    return [
        Doc(
            "d0",
            "Alpha widgets run quickly. Beta gadgets handle storage. "
            "Gamma routers balance network traffic across zones.",
            {"department": "eng"},
        ),
        Doc(
            "d1",
            "Delta invoices require manager approval. Epsilon audits track every receipt. "
            "Zeta ledgers reconcile monthly balances.",
            {"department": "fin"},
        ),
        Doc(
            "d2",
            "Theta tokens guard tenant boundaries. Iota permissions enforce strict access control. "
            "Kappa policies rotate keys every quarter.",
            {"department": "sec"},
        ),
    ]


def test_rrf_from_and_rrf_weighted_respect_weights():
    mask = np.array([True, True, True])
    s_dense = np.array([10.0, 1.0, 0.0])  # ranks: 0->1, 1->2, 2->3
    s_bm25 = np.array([0.0, 10.0, 1.0])   # ranks: 1->1, 2->2, 0->3
    dense_heavy = Index.rrf_from([s_dense, s_bm25], mask, k=10, weights=[3.0, 1.0])
    bm25_heavy = Index.rrf_from([s_dense, s_bm25], mask, k=10, weights=[1.0, 3.0])
    assert int(np.argmax(dense_heavy)) == 0
    assert int(np.argmax(bm25_heavy)) == 1

    emb = _KeywordEmbedder(["alpha", "delta", "theta", "gamma"])
    from raglab.chunking import chunk_docs

    idx = Index(chunk_docs(_synthetic_docs(), size=400, overlap=0), emb)
    hits_d = rrf_weighted(idx, "alpha", wd=4.0, wb=0.5, k=10, top=3)
    hits_b = rrf_weighted(idx, "receipt", wd=0.5, wb=4.0, k=10, top=3)
    assert hits_d[0][0].doc_id == "d0"
    assert hits_b[0][0].doc_id == "d1"


def test_multi_query_dedupes_and_accumulates_rrf():
    from raglab.chunking import chunk_docs

    emb = _KeywordEmbedder(["alpha", "beta", "delta", "theta"])
    idx = Index(chunk_docs(_synthetic_docs(), size=400, overlap=0), emb)
    hits = multi_query(idx, StubLLM(), "How do alpha widgets work?", top=3, k=60)
    ids = [c.chunk_id for c, _ in hits]
    assert len(ids) == len(set(ids))
    assert hits[0][0].doc_id == "d0"
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


def test_compress_extracts_relevant_sentences_and_reduces_length():
    from raglab.chunking import chunk_docs

    emb = _KeywordEmbedder(["alpha", "gamma", "routers", "network", "delta"])
    chunks = chunk_docs(_synthetic_docs(), size=400, overlap=0)
    idx = Index(chunks, emb)
    hits = [(chunks[0], 1.0)]
    out = compress(idx, "gamma routers network", hits, max_sent=1)
    assert "Gamma routers balance network traffic" in out
    assert len(out) < len(chunks[0].text)
    assert compress(idx, "gamma", [], max_sent=2) == ""


def test_parent_child_and_pc_search_deduplicates_parents():
    long_doc = Doc(
        "long",
        ("alpha " * 30) + ("beta " * 30) + ("gamma " * 30) + ("delta " * 30),
        {"department": "eng"},
    )
    other_doc = Doc("other", "theta " * 40, {"department": "sec"})
    kids, pmap = parent_child([long_doc, other_doc], parent_size=400, child_size=120, child_overlap=20)
    assert len(kids) > len(pmap)
    assert all(k.parent_id in pmap for k in kids)

    emb = _KeywordEmbedder(["alpha", "beta", "gamma", "delta", "theta"])
    kidx = Index(kids, emb)
    parent_ids = pc_search(kidx, "alpha beta", child_k=10, mode="hybrid")
    assert len(parent_ids) == len(set(parent_ids))
    assert parent_ids[0].startswith("long::")


def test_tune_fusion_on_synthetic_fixture():
    from raglab.chunking import chunk_docs

    emb = _KeywordEmbedder(["alpha", "delta", "theta"])
    chunks = chunk_docs(_synthetic_docs(), size=400, overlap=0)
    idx = Index(chunks, emb)
    dev = [
        {"question": "alpha widgets", "relevant_chunk_ids": ["d0::c0"]},
        {"question": "delta invoices", "relevant_chunk_ids": ["d1::c0"]},
        {"question": "theta tokens", "relevant_chunk_ids": ["d2::c0"]},
    ]
    tuned = tune_fusion(idx, dev)
    assert 0.0 <= tuned["alpha"]["alpha"] <= 1.0
    assert tuned["alpha"]["score"][0] == 1.0
    assert tuned["rrf"]["k"] in (10, 60)
    assert tuned["rrf"]["score"][0] == 1.0
