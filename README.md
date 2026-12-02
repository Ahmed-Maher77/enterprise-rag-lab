# enterprise-rag-lab

An executable Python lab for document parsing, retrieval evaluation, retrieval optimization, FAISS tuning, and knowledge-base governance. Reports and plots are written to `reports/`; every report states the embedder (or stub model) that produced it. The checked-in retrieval, optimization, FAISS and governance reports were generated with the real local embedder `all-MiniLM-L6-v2` (sentence-transformers, CPU): `RAGLAB_EMBEDDER=minilm uv run python -m raglab.run_all`. TF-IDF+SVD (`tfidf-svd-128`) is kept only as the CI / offline fallback (`RAGLAB_FAST=1 RAGLAB_EMBEDDER=tfidf`). Generation is a deterministic stub (no LLM was run): `reports/ragas-stub.md` and `reports/recall_uplift-stub.md` (HyDE / multi-query) are labeled stubs and do not measure real model quality. LlamaParse and Cohere adapters require credentials and are not exercised here.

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

**RAG retrieval** (`reports/rag_eval.md`; embedder all-MiniLM-L6-v2, 63 labeled questions):

| Method | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|
| Dense | 0.6032 | 0.9206 | 0.9524 | 0.7310 |
| BM25 | 0.5397 | 0.7937 | 0.8571 | 0.6522 |
| Hybrid, alpha=0.5 | 0.6825 | 0.9206 | 0.9524 | 0.7976 |
| Hybrid RRF | 0.6032 | 0.9524 | 0.9683 | 0.7523 |
| Hybrid + oracle department filter | 0.8730 | 0.9841 | 0.9841 | 0.9185 |
| Hybrid top-30 + cross-encoder (ms-marco-MiniLM-L-6-v2) | 0.7937 | 1.0000 | 1.0000 | 0.8767 |

**FAISS HNSW baseline** (`reports/faiss_tuning.md`; M=16, efConstruction=100, efSearch=64; recall@10 vs exact, p95 single-query, 1 thread):

| Dataset | Vectors | Recall@10 | p95 latency (ms) |
|---|---:|---:|---:|
| Real corpus (all-MiniLM-L6-v2, 384-d) | 1,992 | 0.9972 | 0.4719 |
| Synthetic clustered vectors (96-d) | 200,000 | 0.9970 | 0.7134 |

**Governance** (`reports/governance_quality.md`; embedder all-MiniLM-L6-v2):

| Metric | Measured value |
|---|---:|
| Freshness before changed-document re-ingest | 0.8846 |
| Freshness after re-ingest | 0.9359 |
| Document coverage | 1.0000 |
| Chunks embedded on incremental update | 5 |

For the complete measured tables, CSVs, and recall-vs-latency plots, see [`reports/`](reports/). The RAGAS report and the HyDE / multi-query uplift report use a deterministic stub (no LLM; the only local LLM, llama3.2 on CPU, was too slow to run), so they do not measure real generation or query-rewrite quality.

## Corpus and evaluation notes

The retrieval corpus is CPython 3.12 `pydoc_data.topics`; source details, query labeling, and limitations are in [docs/corpus.md](docs/corpus.md). Parsing examples and truth data are generated in code into `data/parse_corpus/`. Retrieval labels anchor a hand-written question to an evidence span; chunk relevance is recomputed for each grid configuration. Stored regression baselines for both embedders are in `data/baselines.json`; the MiniLM test skips cleanly when the model is not available.

See the [KB governance runbook](docs/kb-governance-runbook.md) for versioning, hash-diff ingestion, tenant/access filters, audit logging, and operational limitations. A part-by-part implementation and evidence map is in [docs/skills-evidence.md](docs/skills-evidence.md).

## Development

```sh
uv sync --python 3.12
uv run pytest -q
uv run ruff check src tests
uv run python -m raglab.run_all
```

CI runs lint and the fast test set with the TF-IDF fallback. `RAGLAB_EMBEDDER=minilm` uses the local sentence-transformers model; `auto` (default) tries MiniLM and falls back to TF-IDF. `RAGLAB_FAST=1` uses a reduced 20,000-vector FAISS synthetic sweep; the default sweep uses 200,000 synthetic vectors. Index and vector files are never committed.
