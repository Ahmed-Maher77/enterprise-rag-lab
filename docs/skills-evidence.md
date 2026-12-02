# Skills evidence map

Command used to generate the checked-in reports: `RAGLAB_FAST=1 RAGLAB_EMBEDDER=tfidf uv run python -m raglab.run_all` (PowerShell equivalent is documented in the README). The generated reports identify the embedder as `tfidf-svd-128`. Test proof: `uv run pytest -q` → **27 passed, 1 skipped**; `uv run ruff check src tests` → **All checks passed**. The optional LlamaParse and Cohere integrations were not exercised because no credentials were available. The fast FAISS report uses 20,000 synthetic vectors; the full configured sweep is 300,000.

| Part | Status | Implementation, tests, commands, and reports |
|---|---|---|
| S15-P1 | Covered | Generated mixed PDF/DOCX/HTML corpus and per-file truth in `src/raglab/parsing/docgen.py`, `data/parse_corpus/`; adapters and comparison in `src/raglab/parsing/parsers.py`, `src/raglab/parsing/experiment.py`; `tests/test_parsing.py`; `uv run python -m raglab.parsing.experiment`; `reports/parser_comparison.md`, `.csv`, `reports/parser_strategy_matrix.md`. PyMuPDF, pdfplumber, Unstructured, and RapidOCR were measured. LlamaParse adapter is documented but not run without `LLAMA_CLOUD_API_KEY`. |
| S15-P2 | Covered | Layout elements and table-aware chunks in `src/raglab/parsing/layout_chunking.py`; `tests/test_metrics_and_layout.py`; report `reports/layout_chunks.md`. |
| S15-P3 | Partly covered | Code computes text coverage, table-cell accuracy, and paragraph-order errors; parser strategy follows measured outcomes in `reports/parser_strategy_matrix.md`. Corpus has one generated document per type, so these results are indicative rather than broadly representative. |
| S14-P2 | Covered | CPython 3.12 `pydoc_data.topics` source and labeling procedure in `docs/corpus.md`; 63 query specs in `src/raglab/queries.py`, generated set in `data/queries.json`; filters and dense/BM25/hybrid retrieval in `src/raglab/retrieval.py`; `tests/test_retrieval.py`; report `reports/rag_eval.md` includes MRR, Recall@k, metadata-filter cases, and chunk size/overlap grid in `reports/rag_grid_search.csv`. |
| S14-P3 | Partly covered | Local cross-encoder and Cohere reranker adapter are in `src/raglab/retrieval.py`; end-to-end RAGAS plumbing is in `src/raglab/exp_ragas.py`; `reports/ragas-stub.md`. The generator is a deterministic extractive stub and only non-LLM RAGAS metrics ran; LLM-judged metrics and Cohere API were not run. |
| S16-P1 | Covered | RRF, weighted RRF, weight tuning, reranking, HyDE, multi-query deduplication, parent-child retrieval, and extractive contextual compression in `src/raglab/exp_optimize.py` and `src/raglab/retrieval.py`; `reports/recall_uplift.md`, `reports/recall_uplift-stub.md`. HyDE and query rewrites use the clearly labeled deterministic stub. |
| S16-P2 | Covered | Parent-child chunks and multi-query deduplication in `src/raglab/chunking.py`, `src/raglab/retrieval.py`; uplift tables in `reports/recall_uplift.md` and `reports/recall_uplift-stub.md`. |
| S16-P3 | Covered | Contextual compression and measured retention/size comparison in `src/raglab/exp_optimize.py`; uplift report `reports/recall_uplift.md`. |
| S17-P1 | Covered | HNSW baseline and M/efConstruction/efSearch sweeps in `src/raglab/exp_faiss.py`; tests in `tests/test_faiss.py`; `reports/faiss_tuning.md`, `reports/faiss_real_corpus.csv`, `reports/faiss_recall_latency_real.png`. |
| S17-P2 | Covered | IVF nlist/nprobe and PQ/SQ recall and serialized memory sweeps in `src/raglab/exp_faiss.py`; `tests/test_faiss.py`; `reports/faiss_tuning.md` and CSV outputs. |
| S17-P3 | Partly covered | Real-corpus and synthetic recall-latency CSV/PNG outputs and HNSW/IVF/DiskANN selection, sharding, hybrid-index, rebuild guidance in `reports/faiss_tuning.md`. Current checked-in fast report has 20,000 synthetic vectors; use the full command without `RAGLAB_FAST=1` to generate the requested 300,000-vector sweep. DiskANN is guidance only and was not benchmarked. |
| S18-P1 | Covered | Content hash, version, last-modified metadata, hash-diff and changed-only re-ingest in `src/raglab/governance.py`; `tests/test_governance.py`; `reports/governance_quality.md`; runbook `docs/kb-governance-runbook.md`. |
| S18-P2 | Covered | Tenant namespaces, query-time tenant/access/group prefilters, audit JSONL in `src/raglab/governance.py`; denial tests in `tests/test_governance.py`; sample `reports/audit_log_sample.jsonl`; quality report `reports/governance_quality.md`. |
| S18-P3 | Covered | Freshness, precision, coverage report in `src/raglab/exp_governance.py`, `reports/governance_quality.md`; operational procedures and limitations in `docs/kb-governance-runbook.md`. |

## Reproduction

```sh
uv run pytest -q
uv run ruff check src tests
RAGLAB_FAST=1 RAGLAB_EMBEDDER=tfidf uv run python -m raglab.run_all
```

On PowerShell, set `$env:RAGLAB_FAST='1'` and `$env:RAGLAB_EMBEDDER='tfidf'` before the report command. Full report generation can be substantially slower, especially local cross-encoder reranking and the full FAISS sweep.
