"""Gradio results dashboard and interactive corpus search for enterprise-rag-lab.

Run with:
    uv run python -m raglab.dashboard
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import threading
import time
from pathlib import Path

import gradio as gr

from .config import REPORTS
from .corpus import DEPARTMENT
from .embedders import get_embedder
from .pipeline import build
from .retrieval import Index, Reranker, get_reranker

DEFAULT_QUERY = "What is a simple assert statement equivalent to?"
EXAMPLE_QUERIES = [
    DEFAULT_QUERY,
    "How is augmented assignment defined in terms of other operations?",
    "Which values count as false in boolean contexts?",
    "At what points can a Python coroutine be paused and resumed?",
]
DEPARTMENTS = ["All", *sorted(set(DEPARTMENT.values()))]
VALID_TABS = {"overview", "retrieval", "optimization", "faiss", "parsing", "governance", "search"}
SEARCH_COLUMNS = ["Rank", "Chunk ID", "Score", "Doc ID", "Department", "Source", "Excerpt"]

_PROVENANCE_FILES = (
    "rag_eval.md",
    "recall_uplift.md",
    "recall_uplift-stub.md",
    "faiss_tuning.md",
    "governance_quality.md",
    "ragas-stub.md",
)
_STUB_PREFIX = "Generated with a deterministic stub model"


class _SearchState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.index: Index | None = None
        self.embedder_kind: str | None = None
        self.reranker: Reranker | None = None


_STATE = _SearchState()


def _reset_search_state() -> None:
    """Reset lazy search caches (primarily for unit tests)."""
    with _STATE.lock:
        _STATE.index = None
        _STATE.embedder_kind = None
        _STATE.reranker = None


def read_markdown(filename: str, reports_dir: Path = REPORTS) -> str:
    """Read a Markdown report from ``reports_dir`` verbatim."""
    path = reports_dir / filename
    if not path.exists():
        return f"_Missing report file: `{path.name}`._"
    return path.read_text(encoding="utf-8")


def _format_cell(value: str) -> str:
    """Keep integers/strings exact and format long floats to 4 decimal places."""
    if not value:
        return ""
    if re.fullmatch(r"-?\d+", value):
        return value
    try:
        num = float(value)
    except ValueError:
        return value
    if "." in value and len(value.split(".", 1)[1]) > 4:
        return f"{num:.4f}"
    return value


def read_csv_table(
    filename: str, reports_dir: Path = REPORTS
) -> tuple[list[str], list[list[str]]]:
    """Read a CSV report into (headers, rows) for Gradio Dataframe display."""
    path = reports_dir / filename
    if not path.exists():
        return ["Error"], [[f"Missing CSV file: {path.name}"]]
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows:
        return [], []
    headers = rows[0]
    body = [[_format_cell(cell) for cell in row] for row in rows[1:]]
    return headers, body


def parse_report_provenance(reports_dir: Path = REPORTS) -> dict:
    """Extract embedder, reranker, and stub status from ``reports/`` headers."""
    embedder_txt_path = reports_dir / "EMBEDDER.txt"
    embedder_txt = (
        embedder_txt_path.read_text(encoding="utf-8").strip()
        if embedder_txt_path.exists()
        else "unknown"
    )

    entries: list[dict[str, str | bool]] = []
    rerankers: list[str] = []
    for filename in _PROVENANCE_FILES:
        path = reports_dir / filename
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        head = "\n".join(lines[:20])
        is_stub = bool(lines and lines[0].startswith(_STUB_PREFIX))
        emb_match = re.search(
            r"(?:Embedder[^:\n]*:\s*\*\*([^*]+)\*\*|from\s+\*\*([^*]+)\*\*)", head
        )
        embedder_name = (
            (emb_match.group(1) or emb_match.group(2)).strip()
            if emb_match
            else "n/a"
        )
        rr_match = re.search(r"reranker:\s*\*\*([^*]+)\*\*|rerank \(([^)]+)\)", head)
        if rr_match:
            rr_name = (rr_match.group(1) or rr_match.group(2)).strip()
            if rr_name not in rerankers:
                rerankers.append(rr_name)
        entries.append(
            {
                "report": filename,
                "embedder": embedder_name,
                "is_stub": is_stub,
                "status": "Deterministic stub (no LLM)" if is_stub else "Measured",
            }
        )

    eval_entry = next((e for e in entries if e["report"] == "rag_eval.md"), None)
    faiss_entry = next((e for e in entries if e["report"] == "faiss_tuning.md"), None)
    primary_embedder = (
        str(eval_entry["embedder"])
        if eval_entry and eval_entry["embedder"] != "n/a"
        else embedder_txt
    )
    faiss_real_embedder = (
        str(faiss_entry["embedder"])
        if faiss_entry and faiss_entry["embedder"] != "n/a"
        else primary_embedder
    )

    rag_eval_path = reports_dir / "rag_eval.md"
    query_count: int | None = None
    if rag_eval_path.exists():
        q_match = re.search(
            r"(\d+)\s+labeled queries", rag_eval_path.read_text(encoding="utf-8")
        )
        if q_match:
            query_count = int(q_match.group(1))

    synthetic_vectors: int | None = None
    faiss_md_path = reports_dir / "faiss_tuning.md"
    if faiss_md_path.exists():
        syn_match = re.search(
            r"Synthetic:\s*(\d+)\s+", faiss_md_path.read_text(encoding="utf-8")
        )
        if syn_match:
            synthetic_vectors = int(syn_match.group(1))
    if synthetic_vectors is None:
        syn_headers, syn_rows = read_csv_table("faiss_synthetic.csv", reports_dir)
        if syn_rows and "n_vectors" in syn_headers:
            idx_nv = syn_headers.index("n_vectors")
            try:
                synthetic_vectors = int(float(syn_rows[0][idx_nv]))
            except (ValueError, IndexError):
                synthetic_vectors = None

    return {
        "embedder_txt": embedder_txt,
        "primary_embedder": primary_embedder,
        "faiss_real_embedder": faiss_real_embedder,
        "reranker": rerankers[0] if rerankers else "none",
        "query_count": query_count,
        "synthetic_vectors": synthetic_vectors,
        "reports": entries,
    }


def _short_count(n: int | None) -> str:
    if n is None:
        return "synthetic"
    if n >= 1000 and n % 1000 == 0:
        return f"{n // 1000}k"
    return f"{n:,}"


def load_overview_markdown(reports_dir: Path = REPORTS) -> str:
    """Build the Overview tab Markdown from report headers and EMBEDDER.txt."""
    prov = parse_report_provenance(reports_dir)
    q_desc = f"{prov['query_count']} labeled questions" if prov["query_count"] else "labeled questions"
    syn_desc = (
        f"{prov['synthetic_vectors']:,} synthetic vectors"
        if prov["synthetic_vectors"]
        else "synthetic vectors"
    )
    lines = [
        "## What This Lab Measures",
        "",
        (
            "**enterprise-rag-lab** is an executable evaluation suite covering five areas of "
            "production RAG systems:"
        ),
        (
            "- **Parsing & layout-aware chunking:** PyMuPDF, pdfplumber, Unstructured, "
            "RapidOCR, python-docx, and BeautifulSoup compared against ground truth."
        ),
        (
            "- **RAG retrieval:** dense, BM25, weighted hybrid, RRF, department metadata "
            "filtering, cross-encoder re-ranking, and chunk size/overlap grid search on "
            f"CPython 3.12 `pydoc_data.topics` ({q_desc})."
        ),
        (
            "- **Retrieval optimization:** dev-tuned fusion weights, parent-child chunking, "
            "extractive contextual compression, and stubbed LLM-dependent baselines "
            "(HyDE, multi-query, non-LLM RAGAS)."
        ),
        (
            "- **FAISS ANN tuning:** HNSW, IVF, PQ, and SQ recall-vs-latency-vs-memory sweeps "
            f"on both the real corpus and {syn_desc}."
        ),
        (
            "- **Knowledge-base governance:** content-hash incremental re-ingest, tenant and "
            "clearance pre-filters, and JSONL audit logging."
        ),
        "",
        "## Model Provenance (Read From `reports/`)",
        "",
        f"- **Report header embedder (`rag_eval.md`):** `{prov['primary_embedder']}`",
        f"- **Reranker in reports:** `{prov['reranker']}`",
        f"- **`reports/EMBEDDER.txt`:** `{prov['embedder_txt']}`",
        "",
        "| Report | Embedder in header | Kind |",
        "|---|---|---|",
    ]
    for entry in prov["reports"]:
        lines.append(
            f"| `{entry['report']}` | `{entry['embedder']}` | {entry['status']} |"
        )
    lines.extend(
        [
            "",
            (
                "> **Note on stubs:** `recall_uplift-stub.md` (HyDE / multi-query) and "
                "`ragas-stub.md` use a deterministic rule-based stub (`src/raglab/stubs.py`) "
                "because no usable local LLM is available on CPU; DiskANN is guidance-only."
            ),
        ]
    )
    return "\n".join(lines)


def load_retrieval_data(
    reports_dir: Path = REPORTS,
) -> tuple[str, list[str], list[list[str]]]:
    """Load Retrieval tab Markdown and grid-search CSV."""
    md = read_markdown("rag_eval.md", reports_dir)
    headers, rows = read_csv_table("rag_grid_search.csv", reports_dir)
    return md, headers, rows


def load_optimization_data(reports_dir: Path = REPORTS) -> tuple[str, str, str]:
    """Load Optimization tab real uplift, stub uplift, and stub RAGAS Markdown."""
    real_md = read_markdown("recall_uplift.md", reports_dir)
    stub_md = read_markdown("recall_uplift-stub.md", reports_dir)
    ragas_md = read_markdown("ragas-stub.md", reports_dir)
    return real_md, stub_md, ragas_md


def load_faiss_data(reports_dir: Path = REPORTS) -> dict:
    """Load FAISS plots, sweep CSVs, and selection guide from reports/."""
    real_headers, real_rows = read_csv_table("faiss_real_corpus.csv", reports_dir)
    syn_headers, syn_rows = read_csv_table("faiss_synthetic.csv", reports_dir)
    tuning_md = read_markdown("faiss_tuning.md", reports_dir)
    marker = "## Index selection guide"
    guide_md = tuning_md[tuning_md.index(marker) :] if marker in tuning_md else tuning_md
    real_png = reports_dir / "faiss_recall_latency_real.png"
    syn_png = reports_dir / "faiss_recall_latency_synthetic.png"
    return {
        "real_png": str(real_png) if real_png.exists() else None,
        "synthetic_png": str(syn_png) if syn_png.exists() else None,
        "real_headers": real_headers,
        "real_rows": real_rows,
        "synthetic_headers": syn_headers,
        "synthetic_rows": syn_rows,
        "guide_md": guide_md,
    }


def load_parsing_data(reports_dir: Path = REPORTS) -> dict:
    """Load Parsing comparison, coverage chart, strategy matrix, and layout chunks."""
    cov_png = reports_dir / "parser_text_coverage.png"
    return {
        "comparison_md": read_markdown("parser_comparison.md", reports_dir),
        "coverage_png": str(cov_png) if cov_png.exists() else None,
        "strategy_md": read_markdown("parser_strategy_matrix.md", reports_dir),
        "layout_md": read_markdown("layout_chunks.md", reports_dir),
    }


def load_governance_data(reports_dir: Path = REPORTS) -> str:
    """Load Governance tab Markdown."""
    return read_markdown("governance_quality.md", reports_dir)


def _preferred_embedder_kind(reports_dir: Path = REPORTS) -> str:
    """Match the embedder that produced the checked-in reports when not overridden."""
    env_kind = os.environ.get("RAGLAB_EMBEDDER")
    if env_kind:
        return env_kind.lower()
    primary = parse_report_provenance(reports_dir)["primary_embedder"].lower()
    if "minilm" in primary:
        return "auto"
    if "tfidf" in primary:
        return "tfidf"
    return "auto"


def get_search_index(
    embedder_kind: str | None = None, reports_dir: Path = REPORTS
) -> Index:
    """Lazily build and cache the in-memory 800/100 hybrid Index using raglab.pipeline."""
    kind = (embedder_kind or _preferred_embedder_kind(reports_dir)).lower()
    with _STATE.lock:
        if _STATE.index is not None and _STATE.embedder_kind == kind:
            return _STATE.index
        idx, _ = build(800, 100, get_embedder(kind))
        _STATE.index = idx
        _STATE.embedder_kind = kind
        return idx


def get_search_reranker() -> Reranker:
    """Lazily load and cache the cross-encoder reranker via raglab.retrieval."""
    with _STATE.lock:
        if _STATE.reranker is None:
            _STATE.reranker = get_reranker()
        return _STATE.reranker


def run_search(
    query: str,
    department: str = "All",
    top_k: int = 5,
    use_reranker: bool = False,
    embedder_kind: str | None = None,
    reports_dir: Path = REPORTS,
) -> tuple[str, list[list[str]]]:
    """Run hybrid (dense + BM25) search with optional metadata filter and reranking."""
    cleaned = (query or "").strip()
    if not cleaned:
        return "Enter a query to search the corpus.", []

    idx = get_search_index(embedder_kind, reports_dir=reports_dir)
    flt = None if (not department or department == "All") else {"department": department}
    k = max(1, int(top_k))

    t0 = time.perf_counter()
    if use_reranker:
        candidates = idx.search(
            cleaned, k=max(30, k), mode="hybrid", alpha=0.5, flt=flt
        )
        rr = get_search_reranker()
        hits = rr.rerank(cleaned, candidates, k=k) if candidates else []
        mode_desc = f"Hybrid (dense+BM25, alpha=0.5) + Rerank (`{rr.name}`)"
    else:
        hits = idx.search(cleaned, k=k, mode="hybrid", alpha=0.5, flt=flt)
        mode_desc = "Hybrid (dense+BM25, alpha=0.5)"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    filter_desc = department if (department and department != "All") else "none"
    status = (
        f"**Embedder:** `{idx.embedder.name}` (dim {idx.embedder.dim}) | "
        f"**Chunks:** {len(idx.chunks)} (800/100) | **Mode:** {mode_desc} | "
        f"**Filter:** `{filter_desc}` | **Hits:** {len(hits)} in {elapsed_ms:.1f} ms"
    )
    rows: list[list[str]] = []
    for rank, (chunk, score) in enumerate(hits, start=1):
        excerpt = chunk.text[:320] + ("..." if len(chunk.text) > 320 else "")
        rows.append(
            [
                str(rank),
                chunk.chunk_id,
                f"{score:.4f}",
                chunk.doc_id,
                str(chunk.meta.get("department", "")),
                str(chunk.meta.get("source", "")),
                excerpt,
            ]
        )
    return status, rows


def build_app(
    reports_dir: Path = REPORTS,
    default_tab: str = "overview",
    autoload_query: str | None = None,
) -> gr.Blocks:
    """Construct the Gradio Blocks application without launching it."""
    selected_tab = default_tab if default_tab in VALID_TABS else "overview"
    prov = parse_report_provenance(reports_dir)
    syn_short = _short_count(prov["synthetic_vectors"])
    rerank_label = (
        f"Rerank top-30 with cross-encoder ({prov['reranker']})"
        if prov["reranker"] != "none"
        else "Rerank top-30 candidates"
    )
    ret_md, grid_headers, grid_rows = load_retrieval_data(reports_dir)
    opt_real_md, opt_stub_md, ragas_stub_md = load_optimization_data(reports_dir)
    faiss_data = load_faiss_data(reports_dir)
    parsing_data = load_parsing_data(reports_dir)
    gov_md = load_governance_data(reports_dir)

    with gr.Blocks(title="Enterprise RAG Lab", analytics_enabled=False) as demo:
        gr.Markdown(
            "# Enterprise RAG Lab — Results & Search Dashboard\n"
            "Metrics below are loaded directly from `reports/`; "
            "interactive Search builds its in-memory index lazily on first query."
        )

        with gr.Tabs(selected=selected_tab) as tabs:
            with gr.Tab("Overview", id="overview"):
                gr.Markdown(load_overview_markdown(reports_dir))

            with gr.Tab("Retrieval", id="retrieval"):
                gr.Markdown(ret_md)
                gr.Markdown("### Chunk Size / Overlap Grid (`rag_grid_search.csv`)")
                gr.Dataframe(
                    headers=grid_headers,
                    value=grid_rows,
                    interactive=False,
                    wrap=True,
                )

            with gr.Tab("Optimization", id="optimization"):
                gr.Markdown(opt_real_md)
                gr.Markdown(
                    "---\n"
                    "## Deterministic Stub Reports (Not Real Model Quality)\n"
                    "> **Warning:** The HyDE, multi-query, and RAGAS reports below use a "
                    "deterministic rule-based stub (`stubs.py`) because no local LLM was run."
                )
                gr.Markdown(opt_stub_md)
                with gr.Accordion("RAGAS Evaluation (Deterministic Stub)", open=False):
                    gr.Markdown(ragas_stub_md)

            with gr.Tab("FAISS", id="faiss"):
                gr.Markdown("# FAISS ANN Index Tuning")
                with gr.Row():
                    gr.Image(
                        value=faiss_data["real_png"],
                        label=f"Real Corpus Recall vs Latency ({prov['faiss_real_embedder']})",
                        interactive=False,
                    )
                    gr.Image(
                        value=faiss_data["synthetic_png"],
                        label=f"Synthetic {syn_short} Recall vs Latency",
                        interactive=False,
                    )
                gr.Markdown("### Real Corpus Sweep (`faiss_real_corpus.csv`)")
                gr.Dataframe(
                    headers=faiss_data["real_headers"],
                    value=faiss_data["real_rows"],
                    interactive=False,
                    max_height=340,
                )
                gr.Markdown(f"### Synthetic {syn_short} Sweep (`faiss_synthetic.csv`)")
                gr.Dataframe(
                    headers=faiss_data["synthetic_headers"],
                    value=faiss_data["synthetic_rows"],
                    interactive=False,
                    max_height=340,
                )
                gr.Markdown(faiss_data["guide_md"])

            with gr.Tab("Parsing", id="parsing"):
                gr.Markdown(parsing_data["comparison_md"])
                gr.Image(
                    value=parsing_data["coverage_png"],
                    label="Parser Text Coverage (`parser_text_coverage.png`)",
                    interactive=False,
                )
                gr.Markdown(parsing_data["strategy_md"])
                with gr.Accordion(
                    "Layout-Aware Chunks Sample (`layout_chunks.md`)", open=False
                ):
                    gr.Markdown(parsing_data["layout_md"])

            with gr.Tab("Governance", id="governance"):
                gr.Markdown(gov_md)

            with gr.Tab("Search", id="search"):
                gr.Markdown(
                    "### Interactive Hybrid Search Over the Python Reference Corpus\n"
                    "Reuses `raglab.pipeline.build` (800-char chunks, 100 overlap) and "
                    "`raglab.retrieval.Index` (hybrid dense + BM25, alpha=0.5)."
                )
                with gr.Row():
                    query_box = gr.Textbox(
                        label="Query",
                        value=autoload_query or DEFAULT_QUERY,
                        placeholder="Ask a question about Python syntax or built-in types...",
                        scale=4,
                    )
                    dept_dd = gr.Dropdown(
                        choices=DEPARTMENTS,
                        value="All",
                        label="Department filter",
                        scale=1,
                    )
                    topk_slider = gr.Slider(
                        minimum=1, maximum=20, value=5, step=1, label="Top-k", scale=1
                    )
                with gr.Row():
                    rerank_cb = gr.Checkbox(
                        value=False,
                        label=rerank_label,
                    )
                    search_btn = gr.Button("Search", variant="primary")
                gr.Examples(
                    examples=[[q] for q in EXAMPLE_QUERIES],
                    inputs=[query_box],
                    label="Sample labeled queries",
                )
                if autoload_query:
                    initial_status, initial_rows = run_search(
                        autoload_query,
                        department="All",
                        top_k=5,
                        use_reranker=False,
                        reports_dir=reports_dir,
                    )
                else:
                    initial_status = (
                        "_Ready. Submit a query to build the in-memory index and search._"
                    )
                    initial_rows = []
                search_status = gr.Markdown(initial_status)
                search_table = gr.Dataframe(
                    headers=SEARCH_COLUMNS,
                    value=initial_rows,
                    interactive=False,
                    wrap=True,
                )

                def _search_action(q_text: str, dept: str, k_val: int, rr_flag: bool):
                    return run_search(
                        q_text,
                        department=dept,
                        top_k=k_val,
                        use_reranker=rr_flag,
                        reports_dir=reports_dir,
                    )

                search_btn.click(
                    fn=_search_action,
                    inputs=[query_box, dept_dd, topk_slider, rerank_cb],
                    outputs=[search_status, search_table],
                )
                query_box.submit(
                    fn=_search_action,
                    inputs=[query_box, dept_dd, topk_slider, rerank_cb],
                    outputs=[search_status, search_table],
                )

        def _on_load(request: gr.Request):
            params = request.query_params if request is not None else {}
            tab_param = params.get("tab")
            q_param = params.get("q")

            if q_param or tab_param == "search":
                q_run = q_param or autoload_query or DEFAULT_QUERY
                status, rows = run_search(
                    q_run,
                    department="All",
                    top_k=5,
                    use_reranker=False,
                    reports_dir=reports_dir,
                )
                return gr.update(selected="search"), q_run, status, rows

            if tab_param in VALID_TABS:
                return (
                    gr.update(selected=tab_param),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )

            return gr.update(), gr.update(), gr.update(), gr.update()

        demo.load(
            fn=_on_load,
            inputs=None,
            outputs=[tabs, query_box, search_status, search_table],
        )

    return demo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Launch the enterprise-rag-lab dashboard.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Port number (default: 7860)")
    parser.add_argument(
        "--default-tab",
        default="overview",
        choices=sorted(VALID_TABS),
        help="Initial active tab (default: overview)",
    )
    parser.add_argument(
        "--autoload-query",
        default=None,
        help="Optional query to run automatically on page load",
    )
    parser.add_argument(
        "--warm-search",
        action="store_true",
        help="Pre-build the in-memory search index before serving",
    )
    args = parser.parse_args(argv)

    if args.warm_search:
        get_search_index()

    app = build_app(
        default_tab=args.default_tab,
        autoload_query=args.autoload_query,
    )
    app.launch(
        server_name=args.host,
        server_port=args.port,
        allowed_paths=[str(REPORTS)],
        show_error=True,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
