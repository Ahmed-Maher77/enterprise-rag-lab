import gradio as gr
import pytest

from raglab import dashboard
from raglab.embedders import get_embedder


def test_report_loaders_return_non_empty_content():
    prov = dashboard.parse_report_provenance()
    assert prov["primary_embedder"]
    assert prov["reranker"]
    assert prov["embedder_txt"]
    assert prov["query_count"] and prov["query_count"] > 0
    assert prov["synthetic_vectors"] and prov["synthetic_vectors"] > 0

    overview = dashboard.load_overview_markdown()
    assert prov["primary_embedder"] in overview
    assert prov["reranker"] in overview
    assert f"{prov['query_count']} labeled questions" in overview
    assert f"{prov['synthetic_vectors']:,} synthetic vectors" in overview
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


def test_dashboard_reads_dynamic_provenance_from_custom_reports(tmp_path):
    (tmp_path / "EMBEDDER.txt").write_text("tfidf-svd-128\n", encoding="utf-8")
    (tmp_path / "rag_eval.md").write_text(
        "# RAG pipeline evaluation\n\n"
        "- Embedder: **tfidf-svd-128** (dim 128)\n"
        "- Corpus: 100 chunks from 10 documents; 17 labeled queries (9 dev / 8 held-out)\n",
        encoding="utf-8",
    )
    (tmp_path / "recall_uplift.md").write_text(
        "# Recall@k uplift report\n\n"
        "- Embedder: **tfidf-svd-128**; reranker: **lexical-overlap-fallback**\n",
        encoding="utf-8",
    )
    (tmp_path / "faiss_tuning.md").write_text(
        "# FAISS index tuning\n"
        "- Real corpus: 120 vectors x 128 dims from **tfidf-svd-128**\n"
        "- Synthetic: 5000 clustered unit vectors x 96 dims, 100 queries.\n"
        "## Index selection guide\n\nGuide body.\n",
        encoding="utf-8",
    )

    prov = dashboard.parse_report_provenance(tmp_path)
    assert prov["primary_embedder"] == "tfidf-svd-128"
    assert prov["faiss_real_embedder"] == "tfidf-svd-128"
    assert prov["reranker"] == "lexical-overlap-fallback"
    assert prov["query_count"] == 17
    assert prov["synthetic_vectors"] == 5000

    overview = dashboard.load_overview_markdown(tmp_path)
    assert "17 labeled questions" in overview
    assert "5,000 synthetic vectors" in overview
    assert "all-MiniLM-L6-v2" not in overview
    assert "200,000" not in overview

    app = dashboard.build_app(reports_dir=tmp_path)
    assert isinstance(app, gr.Blocks)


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
