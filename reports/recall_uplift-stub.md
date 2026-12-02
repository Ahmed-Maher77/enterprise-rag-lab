Generated with a deterministic stub model — not real model quality

# Recall@k uplift: HyDE and multi-query

- Embedder: **all-MiniLM-L6-v2**; reranker: **ms-marco-MiniLM-L-6-v2**
- 63 queries; parameters tuned on 32 dev queries (even positions); tables report the 31 held-out queries and all 63.
- LLM: **deterministic stub** (rule-based rewrite / paraphrase, see `stubs.py`). Real HyDE needs an LLM to write the hypothetical passage; these numbers only show the plumbing.
- Baseline note: `multi-query + dedup` retrieves with **hybrid** (`alpha=0.5`) per paraphrase before RRF deduplication, whereas the table baseline row is **dense-only** (so its delta conflates hybrid retrieval with query expansion; compare against hybrid rows in `recall_uplift.md` as well).

## HyDE / multi-query: held-out (31 queries)

| technique | recall@1 | recall@5 | recall@10 | mrr | Δ recall@5 vs baseline | Δ mrr vs baseline |
|---|---|---|---|---|---|---|
| baseline: dense | 0.6774 | 0.9677 | 1.0000 | 0.8062 | 0.0000 | 0.0000 |
| HyDE (stub generator) | 0.6129 | 0.9355 | 1.0000 | 0.7675 | -0.0323 | -0.0387 |
| multi-query + dedup (stub paraphraser) | 0.8387 | 0.9355 | 0.9355 | 0.8871 | -0.0323 | 0.0809 |

## HyDE / multi-query: all 63 queries

| technique | recall@1 | recall@5 | recall@10 | mrr | Δ recall@5 vs baseline | Δ mrr vs baseline |
|---|---|---|---|---|---|---|
| baseline: dense | 0.6032 | 0.9206 | 0.9524 | 0.7310 | 0.0000 | 0.0000 |
| HyDE (stub generator) | 0.5714 | 0.8889 | 0.9524 | 0.7116 | -0.0317 | -0.0194 |
| multi-query + dedup (stub paraphraser) | 0.6667 | 0.8889 | 0.9048 | 0.7761 | -0.0317 | 0.0451 |

