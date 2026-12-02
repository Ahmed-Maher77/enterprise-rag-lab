# Skills evidence map

Commands used to generate the checked-in reports: retrieval (S14), optimization (S16, no-LLM techniques), FAISS (S17) and governance (S18) reports were generated with the real local embedder `all-MiniLM-L6-v2` (`RAGLAB_EMBEDDER=minilm`, default non-fast settings; FAISS synthetic sweep = 200,000 vectors, 500 queries). Parsing reports (S15) do not use an embedder. TF-IDF (`tfidf-svd-128`) is only the CI / offline fallback. No LLM was run: `reports/ragas-stub.md` and `reports/recall_uplift-stub.md` are deterministic-stub outputs that start with the stub banner. Test proof: `uv run pytest -q` -> **48 passed, 0 skipped** (the MiniLM regression and search tests run locally; they skip when the model or its baseline is unavailable); `uv run ruff check src tests` -> **All checks passed**. LlamaParse and Cohere integrations were not exercised (no credentials).

| Part | Status | Implementation, tests, commands, and reports |
|---|---|---|
| S15-P1 | Covered | Generated mixed PDF/DOCX/HTML corpus and per-file truth in `src/raglab/parsing/docgen.py`, `data/parse_corpus/`; adapters and comparison in `src/raglab/parsing/parsers.py`, `src/raglab/parsing/experiment.py`; `tests/test_parsing.py`; `uv run python -m raglab.parsing.experiment`; `reports/parser_comparison.md`, `.csv`, `reports/parser_strategy_matrix.md`. PyMuPDF, pdfplumber, Unstructured, and RapidOCR were measured. LlamaParse adapter is documented but not run without `LLAMA_CLOUD_API_KEY`. |
| S15-P2 | Covered | Layout elements and table-aware chunks in `src/raglab/parsing/layout_chunking.py`; `tests/test_metrics_and_layout.py`; report `reports/layout_chunks.md`. |
| S15-P3 | Partly covered | Code computes text coverage, table-cell accuracy, and paragraph-order errors; parser strategy follows measured outcomes in `reports/parser_strategy_matrix.md`. Corpus has one generated document per type, so these results are indicative rather than broadly representative. |
| S14-P2 | Covered | CPython 3.12 `pydoc_data.topics` source and labeling procedure in `docs/corpus.md`; 63 query specs in `src/raglab/queries.py`, generated set in `data/queries.json`; filters and dense/BM25/hybrid retrieval in `src/raglab/retrieval.py`; `tests/test_retrieval.py`; report `reports/rag_eval.md` includes MRR, Recall@k, metadata-filter cases, and chunk size/overlap grid in `reports/rag_grid_search.csv`. |
| S14-P3 | Partly covered | Hybrid search and local cross-encoder re-ranking (measured with MiniLM, `reports/rag_eval.md`), Cohere reranker adapter (not run), regression test `tests/test_regression_recall.py` with baselines in `data/baselines.json`; end-to-end RAGAS plumbing in `src/raglab/exp_ragas.py`, `reports/ragas-stub.md`. Missing: a real LLM-based RAGAS run. The only local LLM (llama3.2 on CPU) is too slow, so the generator is a deterministic extractive stub and only non-LLM RAGAS metrics ran. |
| S16-P1 | Partly covered | RRF, weighted RRF, weight tuning, reranking, HyDE, multi-query deduplication, parent-child retrieval, and extractive contextual compression in `src/raglab/exp_optimize.py` and `src/raglab/retrieval.py`; tests in `tests/test_optimize.py`; `reports/recall_uplift.md` (RRF, weight tuning, re-rank; MiniLM), `reports/recall_uplift-stub.md`. Missing: real-LLM HyDE; it uses the labeled deterministic stub (local LLM too slow). |
| S16-P2 | Partly covered | Parent-child chunks and multi-query deduplication in `src/raglab/chunking.py`, `src/raglab/retrieval.py`, and `src/raglab/exp_optimize.py`; tests in `tests/test_optimize.py`; parent-child results in `reports/recall_uplift.md` (MiniLM); multi-query dedup is measured only with the stub paraphraser (`reports/recall_uplift-stub.md`); real-LLM multi-query was not run. |
| S16-P3 | Covered | Contextual compression and measured retention/size comparison in `src/raglab/exp_optimize.py`; tests in `tests/test_optimize.py`; uplift report `reports/recall_uplift.md`. |
| S17-P1 | Covered | HNSW baseline and M/efConstruction/efSearch sweeps in `src/raglab/exp_faiss.py`; tests in `tests/test_faiss.py`; `reports/faiss_tuning.md`, `reports/faiss_real_corpus.csv`, `reports/faiss_recall_latency_real.png`. |
| S17-P2 | Covered | IVF nlist/nprobe and PQ/SQ recall and serialized memory sweeps in `src/raglab/exp_faiss.py`; `tests/test_faiss.py`; `reports/faiss_tuning.md` and CSV outputs. |
| S17-P3 | Partly covered | Real-corpus (MiniLM) and 200,000-vector (500-query) synthetic recall-latency CSV/PNG outputs (`reports/faiss_real_corpus.csv`, `reports/faiss_synthetic.csv`, `reports/faiss_recall_latency_*.png`) and HNSW/IVF/DiskANN selection, sharding, hybrid-index, rebuild guidance in `reports/faiss_tuning.md`. Missing: DiskANN is guidance only and was not benchmarked. |
| S18-P1 | Covered | Content hash + canonical metadata fingerprint, version, last-modified metadata, metadata-only in-place updates (no re-embedding), and changed-only re-ingest in `src/raglab/governance.py`; `tests/test_governance.py`; `reports/governance_quality.md`; runbook `docs/kb-governance-runbook.md`. |
| S18-P2 | Covered | Tenant namespaces, query-time tenant/access/group prefilters (applied only on the `TenantStore` hybrid path), validation at ingest, audit JSONL with `clearance`, `groups`, and `filtered_out` in `src/raglab/governance.py`; denial, reclassification, move, and rename tests in `tests/test_governance.py`; sample `reports/audit_log_sample.jsonl`; quality report `reports/governance_quality.md`. |
| S18-P3 | Covered | Separate hash/metadata-staleness vs age-staleness, precision, restricted-query recall, and zero-leakage report in `src/raglab/exp_governance.py`, `reports/governance_quality.md`; operational procedures and limitations in `docs/kb-governance-runbook.md`. |
| — | Covered | Interactive Gradio results dashboard and live hybrid/reranked corpus search in `src/raglab/dashboard.py`; `tests/test_dashboard.py`; `uv run python -m raglab.dashboard`; screenshots in `docs/images/dashboard-overview.png` and `docs/images/dashboard-search.png`. |

## Reproduction

```sh
uv run ruff check src tests
uv run pytest -q
uv run python -m raglab.dashboard
RAGLAB_EMBEDDER=minilm uv run python -m raglab.run_all          # real embedder, full sweeps (slow)
RAGLAB_FAST=1 RAGLAB_EMBEDDER=tfidf uv run python -m raglab.run_all  # CI-size fallback
```

On PowerShell, set the environment variables with `$env:NAME='value'` first. The MiniLM run is CPU-heavy (cross-encoder re-ranking and the 200,000-vector FAISS sweep take the longest).
