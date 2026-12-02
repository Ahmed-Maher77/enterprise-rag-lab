# enterprise-rag-lab

An executable Python lab for document parsing, retrieval evaluation, retrieval optimization, FAISS tuning, and knowledge-base governance. Run the fast, offline-friendly suite with `RAGLAB_FAST=1 RAGLAB_EMBEDDER=tfidf uv run python -m raglab.run_all` (PowerShell: `$env:RAGLAB_FAST='1'; $env:RAGLAB_EMBEDDER='tfidf'; uv run python -m raglab.run_all`). Reports and plots are written to `reports/`. Each report identifies its embedder; the checked-in benchmark set was generated with `tfidf-svd-128`. Optional `full` dependencies enable sentence-transformers, OCR, Unstructured, and RAGAS. LlamaParse and Cohere adapters require credentials and are not exercised here.

## Architecture

```mermaid
flowchart LR
    A[Source documents] --> B[Parsing adapters]
    B --> C[Layout-aware chunks + metadata]
    C --> D[Embedder interface]
    C --> E[BM25]
    D --> F[Dense index]
    E --> G[Hybrid fusion / RRF]
    F --> G
    G --> H[Optional reranker]
    H --> I[ACL and tenant-filtered results]
    I --> J[Stub or configured generation]
    I --> K[JSONL audit]
    L[Ground truth + labeled queries] --> M[Experiments and metrics]
    F --> M
    G --> M
    M --> N[CSV, Markdown, PNG reports]
```

## Measured snapshots

Values below are copied from generated reports; regenerate them with the command above.

**Parser comparison** (`reports/parser_comparison.md`; generated corpus):

| Document | Parser | Text coverage | Table cell accuracy | Reading-order errors |
|---|---|---:|---:|---:|
| Multi-column PDF | PyMuPDF | 1.0000 | n/a | 0 |
| Multi-column PDF | pdfplumber | 1.0000 | n/a | 6 |
| Table PDF | PyMuPDF | 1.0000 | 1.0000 | 0 |
| Table PDF | Unstructured | 1.0000 | 0.0000 | 0 |
| Scanned PDF | RapidOCR | 0.6923 | n/a | 0 |
| DOCX / HTML | Native parser | 1.0000 | 1.0000 | 0 |

**RAG retrieval** (`reports/rag_eval.md`; tfidf-svd-128, 63 labeled questions):

| Method | Recall@5 | MRR |
|---|---:|---:|
| Dense | 0.7937 | 0.5794 |
| BM25 | 0.7937 | 0.6522 |
| Hybrid, alpha=0.5 | 0.8730 | 0.6794 |
| Hybrid + oracle department filter | 0.9841 | 0.8153 |
| Hybrid top-30 + local cross-encoder | 0.9841 | 0.8780 |

**FAISS HNSW baseline** (`reports/faiss_tuning.md`; synthetic set is fast-mode size):

| Dataset | Vectors | Recall@10 | p95 latency (ms) |
|---|---:|---:|---:|
| Real Python reference corpus | 1,992 | 0.9989 | 0.2614 |
| Synthetic clustered vectors | 20,000 | 1.0000 | 0.1287 |

**Governance** (`reports/governance_quality.md`):

| Metric | Measured value |
|---|---:|
| Freshness before changed-document re-ingest | 0.8846 |
| Freshness after re-ingest | 0.9359 |
| Document coverage | 1.0000 |
| Chunks embedded on incremental update | 5 |

For the complete measured tables, CSVs, and recall-vs-latency plots, see [`reports/`](reports/). The RAGAS report uses an extractive deterministic stub generator and non-LLM metrics; it does not measure real generation quality.

## Corpus and evaluation notes

The retrieval corpus is CPython 3.12 `pydoc_data.topics`; source details, query labeling, and limitations are in [docs/corpus.md](docs/corpus.md). Parsing examples and truth data are generated in code into `data/parse_corpus/`. Retrieval labels anchor a hand-written question to an evidence span; chunk relevance is recomputed for each grid configuration. The stored fast CI regression baseline is checked by pytest.

See the [KB governance runbook](docs/kb-governance-runbook.md) for versioning, hash-diff ingestion, tenant/access filters, audit logging, and operational limitations. A part-by-part implementation and evidence map is in [docs/skills-evidence.md](docs/skills-evidence.md).

## Development

```sh
uv sync --python 3.12
uv run pytest -q
uv run ruff check src tests
uv run python -m raglab.run_all
```

CI runs lint and the fast test set. Set `RAGLAB_EMBEDDER=minilm` to use the local sentence-transformers embedding model when installed; the default auto mode falls back to local TF-IDF plus SVD. `RAGLAB_FAST=1` uses the reduced 20,000-vector FAISS synthetic sweep. The full sweep uses 300,000 synthetic vectors and is more expensive.
