import gradio as gr
import pytest

from raglab import dashboard
from raglab.embedders import get_embedder


def test_report_loaders_return_non_empty_content():
    prov = dashboard.parse_report_provenance()
    assert prov["primary_embedder"] == "all-MiniLM-L6-v2"
    assert prov["reranker"] == "ms-marco-MiniLM-L-6-v2"
    assert prov["embedder_txt"]

    overview = dashboard.load_overview_markdown()
    assert "all-MiniLM-L6-v2" in overview
    assert "ms-marco-MiniLM-L-6-v2" in overview
    assert "Deterministic stub" in overview

    ret_md, grid_headers, grid_rows = dashboard.load_retrieval_data()
    assert "RAG pipeline evaluation" in ret_md
    assert grid_headers and grid_rows

    opt_real, opt_stub, ragas_stub = dashboard.load_optimization_data()
    assert "Recall@k uplift report" in opt_real
    assert "deterministic stub model" in opt_stub
    assert "deterministic stub model" in ragas_stub

    faiss_data = dashboard.load_faiss_data()
    assert faiss_data["real_png"] and faiss_data["synthetic_png"]
    assert faiss_data["real_headers"] and faiss_data["real_rows"]
    assert faiss_data["synthetic_headers"] and faiss_data["synthetic_rows"]
    assert "Index selection guide" in faiss_data["guide_md"]

    parsing_data = dashboard.load_parsing_data()
    assert "Parser comparison" in parsing_data["comparison_md"]
    assert parsing_data["coverage_png"]
    assert "Parser strategy matrix" in parsing_data["strategy_md"]
    assert "Layout-aware chunks" in parsing_data["layout_md"]

    gov_md = dashboard.load_governance_data()
    assert "Knowledge-base governance quality report" in gov_md


def test_build_app_returns_blocks_without_launching():
    dashboard._reset_search_state()
    app = dashboard.build_app()
    assert isinstance(app, gr.Blocks)
    # Index construction must stay lazy until a search runs.
    assert dashboard._STATE.index is None


def test_search_hybrid_and_department_filter_fallback():
    dashboard._reset_search_state()
    status, rows = dashboard.run_search(
        "What is a simple assert statement equivalent to?",
        department="All",
        top_k=5,
        use_reranker=False,
        embedder_kind="tfidf",
    )
    assert "tfidf-svd-128" in status
    assert len(rows) == 5
    scores = [float(r[2]) for r in rows]
    assert scores == sorted(scores, reverse=True)
    assert all(r[1] and r[5] for r in rows)

    _, filtered = dashboard.run_search(
        "floating point literals",
        department="lexical",
        top_k=5,
        use_reranker=False,
        embedder_kind="tfidf",
    )
    assert filtered and all(r[4] == "lexical" for r in filtered)


@pytest.mark.slow
def test_search_with_minilm_embedder():
    pytest.importorskip("sentence_transformers")
    try:
        get_embedder("minilm")
    except Exception as exc:  # noqa: BLE001 - model unavailable offline/in CI
        pytest.skip(f"MiniLM model is unavailable: {type(exc).__name__}")

    dashboard._reset_search_state()
    status, rows = dashboard.run_search(
        "What is a simple assert statement equivalent to?",
        department="All",
        top_k=5,
        use_reranker=False,
        embedder_kind="minilm",
    )
    assert "all-MiniLM-L6-v2" in status
    assert len(rows) == 5
    assert "assert" in [r[3] for r in rows]
