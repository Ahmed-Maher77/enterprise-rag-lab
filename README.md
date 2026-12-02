# enterprise-rag-lab

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI](https://github.com/Ahmed-Maher77/enterprise-rag-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/Ahmed-Maher77/enterprise-rag-lab/actions/workflows/tests.yml)

An end-to-end, reproducible Python engineering lab for **enterprise Retrieval-Augmented Generation (RAG)**: multi-format document parsing, layout-aware chunking, dense/BM25/hybrid retrieval evaluation, retrieval optimization (RRF, tuned fusion, cross-encoder re-ranking, parent-child chunking, contextual compression), FAISS ANN index tuning up to 200k vectors, multi-tenant knowledge-base governance, and an interactive Gradio results and search dashboard.

Checked-in retrieval, optimization, FAISS, and governance reports were generated using the local **`all-MiniLM-L6-v2`** embedder (384-d, CPU) and **`ms-marco-MiniLM-L-6-v2`** cross-encoder reranker via `RAGLAB_EMBEDDER=minilm uv run python -m raglab.run_all`.

---

## Dashboard Preview

| Overview & Model Provenance | Interactive Hybrid Search |
|---|---|
| ![Dashboard Overview](docs/images/dashboard-overview.png) | ![Dashboard Search](docs/images/dashboard-search.png) |

---

## Architecture

```mermaid
flowchart LR
    A["Source Documents (PDF, DOCX, HTML, pydoc_data.topics)"] --> B["Parsing Adapters (PyMuPDF, pdfplumber, Unstructured, RapidOCR, python-docx, BS4)"]
    B --> C["Chunking & Layout Preservation (Fixed, Overlap, Parent-Child, Tables)"]
    C --> D["Embedder Interface (all-MiniLM-L6-v2 / TF-IDF+SVD fallback)"]
    C --> E["BM25 Index (rank-bm25)"]

    subgraph Lab["Ungoverned Lab Index (retrieval.Index)"]
        F["Dense / FAISS Index (Flat, HNSW, IVF, PQ, SQ)"]
        G["Hybrid Fusion (Weighted Sum / RRF / Multi-Query)"]
        H["Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)"]
        F --> G --> H
    end

    subgraph Gov["Governed Multi-Tenant Path (governance.TenantStore / GovernedKB)"]
        P["ACL & Tenant Pre-filters (Tenant, Clearance, Group ACL) BEFORE Ranking"]
        Q["Hybrid Ranking (TenantStore alpha=0.5)"]
        J["JSONL Audit Log (clearance, groups, filtered_out)"]
        P --> Q --> J
    end

    D --> F
    E --> G
    D --> P
    E --> P
    L["Ground Truth & 63 Labeled Queries"] --> M["Experiment Runners"]
    F --> M
    G --> M
    Q --> M
    M --> N["Reports (Markdown, CSV, PNG)"]
    N --> O["Gradio Dashboard (Overview, Reports & Live Search)"]
    H --> O
```

> **Governance scope:** ACL, clearance, and tenant pre-filters are enforced *before ranking* only on the **`TenantStore` / `GovernedKB` hybrid path** (`src/raglab/governance.py`). Cross-encoder re-ranking, RRF, multi-query, parent-child retrieval, and the interactive dashboard Search tab run on the ungoverned lab index (`src/raglab/retrieval.py`).

---

## Features by Area

- **Document Parsing & Layout-Aware Chunking (`src/raglab/parsing/`)**
  - Benchmarks PyMuPDF, pdfplumber, Unstructured, RapidOCR, python-docx, and BeautifulSoup on a generated multi-format corpus (multi-column PDF, table-heavy PDF, scanned image PDF, DOCX, HTML) with per-file ground truth.
  - Measures text coverage, table cell accuracy, reading-order errors, missing paragraphs, and runtime; derives an automated routing matrix (`reports/parser_strategy_matrix.md`) and preserves table boundaries (`src/raglab/parsing/layout_chunking.py`).
- **Core RAG Retrieval & Chunking Grid (`src/raglab/retrieval.py`, `src/raglab/exp_rag.py`)**
  - Evaluates Dense, BM25, weighted Hybrid (`alpha=0.5`), Reciprocal Rank Fusion (RRF), metadata-filtered search, and two-stage Hybrid + Cross-Encoder re-ranking over 63 hand-labeled questions on a pinned snapshot of CPython 3.12.13 `pydoc_data.topics` (78 documents).
  - Sweeps chunk sizes (`400`, `800`, `1200`) and overlaps (`0`, `100`) with dynamic span-based relevance relabeling (`src/raglab/pipeline.py`).
- **Retrieval Optimization (`src/raglab/exp_optimize.py`, `src/raglab/chunking.py`)**
  - Dev/held-out split (`32` dev / `31` held-out) tuning for fusion `alpha` and weighted RRF, cross-encoder re-ranking of top-30 candidates, parent-child chunking (`400 -> 1600` chars), and extractive sentence-level contextual compression.
- **FAISS ANN Index Tuning (`src/raglab/exp_faiss.py`)**
  - Sweeps HNSW (`M`, `efConstruction`, `efSearch`), IVF (`nlist`, `nprobe`), and PQ/SQ quantization across recall@10 vs exact, p95 single-query latency, serialized memory, and build time on both the real corpus (`1,992` x `384`) and a `200,000` x `96` synthetic clustered dataset.
- **Knowledge-Base Governance (`src/raglab/governance.py`, `src/raglab/exp_governance.py`)**
  - SHA-256 content-hash + canonical metadata fingerprint diffing for incremental re-ingest (metadata-only changes patch chunks in place without re-embedding), document versioning, per-tenant namespace isolation, query-time clearance/group ACL pre-filtering (enforced before ranking), hash- vs age-staleness tracking, and JSONL search audit logging.
- **Interactive Gradio Dashboard (`src/raglab/dashboard.py`)**
  - Multi-tab Gradio UI (`Overview`, `Retrieval`, `Optimization`, `FAISS`, `Parsing`, `Governance`, `Search`) reading all tables, Markdown reports, and plots directly from `reports/`, plus lazy in-memory hybrid search with department filtering and optional cross-encoder re-ranking.

---

## Quick Start

```sh
# 1. Install core dependencies (Python 3.12, fast CI/offline mode)
uv sync --python 3.12

# 2. Optional: install full local ML, OCR, Unstructured, and RAGAS dependencies
uv sync --python 3.12 --extra full

# 3. Launch the Gradio results & search dashboard (http://127.0.0.1:7860)
uv run python -m raglab.dashboard

# 4. Run the test suite and linter
uv run ruff check src tests
uv run pytest -q

# 5. Regenerate all reports with all-MiniLM-L6-v2 (CPU-intensive) or TF-IDF fallback
RAGLAB_EMBEDDER=minilm uv run python -m raglab.run_all
RAGLAB_FAST=1 RAGLAB_EMBEDDER=tfidf uv run python -m raglab.run_all
```

> On PowerShell, set environment variables with `$env:RAGLAB_EMBEDDER='minilm'` before invoking `uv run`.

---

## Measured Results

All numbers below are copied verbatim from the generated reports in [`reports/`](reports/).

### 1. Document Parsing (`reports/parser_comparison.md`)

| doc_type | file | parser | status | text_coverage | table_cell_acc | order_errors | paras_missing | seconds | composite |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| PDF multi-column | multicolumn.pdf | pymupdf | ok | 1.0000 | n/a | 0 | 0 | 3.6660 | 1.0000 |
| PDF multi-column | multicolumn.pdf | pdfplumber | ok | 1.0000 | n/a | 6 | 0 | 1.2260 | 0.5714 |
| PDF multi-column | multicolumn.pdf | unstructured | ok | 1.0000 | n/a | 6 | 0 | 43.4920 | 0.5714 |
| PDF multi-column | multicolumn.pdf | ocr-rapidocr | ok | 0.5283 | n/a | 2 | 4 | 8.1130 | 0.3356 |
| PDF with tables | tables.pdf | pymupdf | ok | 1.0000 | 1.0000 | 0 | 0 | 0.6170 | 1.0000 |
| PDF with tables | tables.pdf | pdfplumber | ok | 1.0000 | 1.0000 | 0 | 0 | 0.0520 | 1.0000 |
| PDF with tables | tables.pdf | unstructured | ok | 1.0000 | 0.0000 | 0 | 0 | 0.1610 | 0.6667 |
| PDF with tables | tables.pdf | ocr-rapidocr | ok | 0.7547 | 0.0000 | 0 | 1 | 6.4480 | 0.4182 |
| Scanned (image) PDF | scanned.pdf | pymupdf | ok | 0.0000 | n/a | 0 | 3 | 0.3660 | 0.1250 |
| Scanned (image) PDF | scanned.pdf | pdfplumber | ok | 0.0000 | n/a | 0 | 3 | 0.0070 | 0.1250 |
| Scanned (image) PDF | scanned.pdf | unstructured | ok | 0.0000 | n/a | 0 | 3 | 0.0180 | 0.1250 |
| Scanned (image) PDF | scanned.pdf | ocr-rapidocr | ok | 0.6923 | n/a | 0 | 1 | 3.9170 | 0.5961 |
| DOCX | memo.docx | unstructured | ok | 1.0000 | 1.0000 | 0 | 0 | 0.1460 | 1.0000 |
| DOCX | memo.docx | python-docx (native) | ok | 1.0000 | 1.0000 | 0 | 0 | 0.0550 | 1.0000 |
| HTML | notes.html | unstructured | ok | 1.0000 | 1.0000 | 0 | 0 | 0.8310 | 1.0000 |
| HTML | notes.html | bs4 (native html) | ok | 1.0000 | 1.0000 | 0 | 0 | 0.0040 | 1.0000 |

> Caveats: Unstructured runs PDFs with `strategy="fast"` (no table inference or OCR). PyMuPDF preserves reading order on `multicolumn.pdf` only because `docgen.py` writes column 1 before column 2 in the PDF content stream.

### 2. RAG Retrieval Evaluation (`reports/rag_eval.md`)

Embedder: **`all-MiniLM-L6-v2`** (dim 384) | Corpus: `710` chunks (`800` chars / `100` overlap) from `78` documents | `63` labeled queries (`32` dev / `31` held-out). Query embeddings are warmed in `Index.dense_scores` before timing all rows so `ms/query` excludes one-time query encoding.

| method | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ms/query |
|---|---:|---:|---:|---:|---:|---:|
| dense | 0.6032 | 0.8730 | 0.9206 | 0.9524 | 0.7310 | 0.4768 |
| bm25 | 0.5397 | 0.7619 | 0.7937 | 0.8571 | 0.6522 | 2.6079 |
| hybrid (alpha=0.5) | 0.6825 | 0.9048 | 0.9206 | 0.9524 | 0.7976 | 3.8077 |
| hybrid RRF | 0.6032 | 0.8889 | 0.9524 | 0.9683 | 0.7523 | 4.4343 |
| dense + dept filter (oracle) | 0.7460 | 0.9365 | 0.9683 | 0.9683 | 0.8352 | 2.5746 |
| hybrid + dept filter (oracle) | 0.8730 | 0.9683 | 0.9841 | 0.9841 | 0.9185 | 5.6677 |
| hybrid top30 -> rerank (ms-marco-MiniLM-L-6-v2) | 0.7937 | 0.9365 | 1.0000 | 1.0000 | 0.8767 | 2512.0759 |

> Dept filter `(oracle)` rows use each query's ground-truth department as an oracle metadata filter (an upper bound for routing/filters). Best hybrid config across the chunk size / overlap grid (`reports/rag_grid_search.csv`): `chunk_size=800`, `overlap=0` (`hybrid_recall@5=0.9365`, `hybrid_mrr=0.8065`).

### 3. Retrieval Optimization Uplift (`reports/recall_uplift.md`)

Embedder: **`all-MiniLM-L6-v2`**; reranker: **`ms-marco-MiniLM-L-6-v2`** (fusion weights tuned on `32` dev queries).

**Held-out (`31` queries):** note that `Δ recall@5 vs baseline = 0.0323` on the held-out split represents **1 query of 31** (`1 / 31 = 0.0323`).

| technique | recall@1 | recall@5 | recall@10 | mrr | Δ recall@5 vs baseline | Δ mrr vs baseline |
|---|---:|---:|---:|---:|---:|---:|
| baseline: dense | 0.6774 | 0.9677 | 1.0000 | 0.8062 | 0.0000 | 0.0000 |
| RRF fusion (dense+BM25, k=60) | 0.7419 | 1.0000 | 1.0000 | 0.8575 | 0.0323 | 0.0513 |
| weighted fusion (alpha=0.7, tuned on dev) | 0.9032 | 1.0000 | 1.0000 | 0.9462 | 0.0323 | 0.1401 |
| weighted RRF (w=2:1, k=60, tuned on dev) | 0.6774 | 1.0000 | 1.0000 | 0.8387 | 0.0323 | 0.0325 |
| re-rank top30 (ms-marco-MiniLM-L-6-v2) | 0.9032 | 1.0000 | 1.0000 | 0.9462 | 0.0323 | 0.1401 |

**All `63` queries** (includes the `32` dev queries used for tuning fusion weights):

| technique | recall@1 | recall@5 | recall@10 | mrr | Δ recall@5 vs baseline | Δ mrr vs baseline |
|---|---:|---:|---:|---:|---:|---:|
| baseline: dense | 0.6032 | 0.9206 | 0.9524 | 0.7310 | 0.0000 | 0.0000 |
| RRF fusion (dense+BM25, k=60) | 0.6032 | 0.9524 | 0.9683 | 0.7523 | 0.0317 | 0.0213 |
| weighted fusion (alpha=0.7, tuned on dev) | 0.7143 | 0.9683 | 0.9683 | 0.8220 | 0.0476 | 0.0910 |
| weighted RRF (w=2:1, k=60, tuned on dev) | 0.5873 | 0.9683 | 0.9841 | 0.7591 | 0.0476 | 0.0281 |
| re-rank top30 (ms-marco-MiniLM-L-6-v2) | 0.7937 | 1.0000 | 1.0000 | 0.8767 | 0.0794 | 0.1457 |

- **Parent-child chunking (`400 -> 1600`, hybrid):** `recall@5=0.9683`, `mrr=0.7800` vs flat `1600`-char hybrid (`recall@5=0.9365`, `mrr=0.7692`).
- **Extractive contextual compression (top-5 hybrid, 2 sentences/chunk):** `0.9374` evidence token retention at `0.3547` compressed/raw character ratio.

### 4. FAISS ANN Index Tuning (`reports/faiss_tuning.md`)

| Dataset | family | params | recall@10 | p95_ms | memory_MB |
|---|---|---|---:|---:|---:|
| Real corpus (`all-MiniLM-L6-v2`, `1992` x `384`, `363` queries) | Flat (exact) | - | 1.0000 | 0.4540 | 3.0598 |
| Real corpus (`all-MiniLM-L6-v2`, `1992` x `384`, `363` queries) | HNSW (baseline) | M=16 efC=100 efS=64 | 0.9972 | 0.2837 | 3.3466 |
| Synthetic (`200000` x `96`, `500` queries) | Flat (exact) | - | 1.0000 | 14.0209 | 76.8000 |
| Synthetic (`200000` x `96`, `500` queries) | HNSW (baseline) | M=16 efC=100 efS=64 | 0.9970 | 0.4043 | 105.6593 |
| Synthetic (`200000` x `96`, cheapest >= 0.95) | HNSW | M=16 efC=100 efS=32 | 0.9704 | 0.3173 | 105.6593 |
| Synthetic (`200000` x `96`, cheapest >= 0.95) | IVFFlat | nlist=1024 nprobe=2 | 0.9564 | 0.1370 | 78.8015 |

### 5. KB Governance (`reports/governance_quality.md`)

Embedder: **`all-MiniLM-L6-v2`** across `78` docs split over `tenant-a` and `tenant-b` (3 edited, 1 deleted, 1 added) and `69` queries (`63` general + `6` targeting restricted docs `debugger`, `execmodel`, `specialnames`).

| metric | value |
|---|---:|
| freshness rate before re-ingest | 0.8846 |
| hash/metadata-stale rate before re-ingest | 0.0513 |
| age-stale rate (>365d) before re-ingest | 0.0641 |
| freshness rate after hash-diff re-ingest | 0.9359 |
| hash/metadata-stale rate after re-ingest | 0.0000 |
| age-stale rate (>365d) after re-ingest | 0.0641 |
| chunks embedded, full ingest | 710 |
| chunks embedded, incremental re-ingest | 5 |
| chunks embedded, repeat (idempotent) | 0 |
| seconds full ingest | 37.5791 |
| seconds incremental ingest | 0.4076 |

| user | tenant | clearance | queries | answerable | restricted queries | restricted recall@5 | answerable recall@5 | precision@5 | leakage count |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| alice | tenant-a | internal | 34 | 34 | 0 | n/a | 0.9706 | 0.1941 | 0 |
| bob | tenant-b | restricted | 35 | 35 | 6 | 1.0000 | 0.9429 | 0.1886 | 0 |
| carol | tenant-b | public | 35 | 29 | 6 | 0.0000 | 0.9310 | 0.1543 | 0 |

---

## What's Real vs Stubbed

- **Real & measured locally:** Document parsers (`pymupdf`, `pdfplumber`, `unstructured`, `rapidocr-onnxruntime`, `python-docx`, `beautifulsoup4`), `all-MiniLM-L6-v2` embeddings, `BM25Okapi`, `ms-marco-MiniLM-L-6-v2` cross-encoder re-ranking, `faiss-cpu` index sweeps, tenant/ACL/hash-diff governance, and the interactive Gradio dashboard.
- **Deterministic stubs (no local LLM):** `reports/ragas-stub.md` and `reports/recall_uplift-stub.md` (HyDE and multi-query paraphrasing) use rule-based stubs in [`src/raglab/stubs.py`](src/raglab/stubs.py); they have not yet been run with a real LLM (a run with local `llama3.2` on CPU is planned). Only non-LLM RAGAS metrics ran (`non_llm_context_precision_with_reference`, `non_llm_context_recall`, `non_llm_string_similarity`); LLM-judged RAGAS metrics and real LLM query rewrites were not run.
- **Guidance only / unconfigured adapters:** DiskANN is documented in [`reports/faiss_tuning.md`](reports/faiss_tuning.md) as architectural guidance only (not benchmarked; FAISS does not ship DiskANN). [`LlamaParseAdapter`](src/raglab/parsing/parsers.py) (`LLAMA_CLOUD_API_KEY`) and [`CohereReranker`](src/raglab/retrieval.py) (`COHERE_API_KEY`) are implemented as adapters and not exercised without API keys.
- **CI fallback embedder:** `tfidf-svd-128` (`TfidfSvdEmbedder`) exists for fast offline CI tests (`RAGLAB_EMBEDDER=tfidf`) so CI does not need model downloads.

---

## Project Structure

```text
enterprise-rag-lab/
├── .github/workflows/tests.yml   # Fast CI lint + pytest workflow
├── data/
│   ├── baselines.json            # Stored recall regression baselines
│   ├── queries.json              # 63 labeled evaluation queries
│   ├── pydoc_topics_cpython-3.12.13.json.gz  # Pinned corpus snapshot (same results on any Python 3.12.x)
│   └── parse_corpus/             # Generated multi-format documents + truth JSON
├── docs/
│   ├── corpus.md                 # Corpus provenance & labeling protocol
│   ├── kb-governance-runbook.md  # Governance, ACL, audit & migration runbook
│   ├── skills-evidence.md        # Implementation & verification map
│   └── images/                   # Dashboard screenshots
├── reports/                      # Generated MD/CSV/PNG experiment reports
├── src/raglab/
│   ├── parsing/                  # Multi-format docgen, parsers, metrics & layout chunking
│   ├── chunking.py               # Fixed-size & parent-child chunkers
│   ├── config.py                 # Paths, JSON & markdown table helpers
│   ├── corpus.py                 # Loader for the pinned pydoc_data.topics snapshot
│   ├── dashboard.py              # Gradio results dashboard & interactive Search
│   ├── embedders.py              # all-MiniLM-L6-v2 & TF-IDF+SVD fallback
│   ├── exp_faiss.py              # FAISS HNSW/IVF/PQ/SQ benchmark sweeps
│   ├── exp_governance.py         # Multi-tenant governance & freshness experiment
│   ├── exp_optimize.py           # Uplift, parent-child & compression experiments
│   ├── exp_rag.py                # Retrieval methods & chunking grid experiment
│   ├── exp_ragas.py              # Non-LLM RAGAS evaluation plumbing (stub generator)
│   ├── governance.py             # Hash-diff ingest, ACL prefilters & JSONL audit
│   ├── metrics.py                # Recall@k and MRR evaluators
│   ├── pipeline.py               # Shared index build & query relabeling helpers
│   ├── queries.py                # 63 hand-written question/evidence specs
│   ├── retrieval.py              # Hybrid dense+BM25 Index & rerankers
│   ├── run_all.py                # End-to-end report generator CLI
│   └── stubs.py                  # Deterministic stub LLM & banner
└── tests/                        # Unit, integration, regression & dashboard tests
```

---

## Documentation & Runbooks

- [Skills Evidence Map](docs/skills-evidence.md) — implementation and verification trace across all modules
- [KB Governance Runbook](docs/kb-governance-runbook.md) — metadata contracts, hash-diff refresh, ACL enforcement, audit logs, and incident playbooks
- [Corpus & Labeling Notes](docs/corpus.md) — `pydoc_data.topics` source details, span-overlap labeling, and evaluation caveats
- [Generated Reports](reports/) — full Markdown, CSV, and PNG outputs

---

## License

Licensed under the [MIT License](LICENSE).
