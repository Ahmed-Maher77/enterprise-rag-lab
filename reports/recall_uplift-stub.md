Generated with a deterministic stub model — not real model quality

# Recall@k uplift: HyDE and multi-query

- Embedder: **tfidf-svd-128**; reranker: **ms-marco-MiniLM-L-6-v2**
- 63 queries; parameters tuned on 32 dev queries (even positions); tables report the 31 held-out queries and all 63.
- LLM: **deterministic stub** (rule-based rewrite / paraphrase, see `stubs.py`). Real HyDE needs an LLM to write the hypothetical passage; these numbers only show the plumbing.

## HyDE / multi-query: held-out (31 queries)

| technique | recall@1 | recall@5 | recall@10 | mrr | Δ recall@5 vs baseline | Δ mrr vs baseline |
|---|---|---|---|---|---|---|
| baseline: dense | 0.0645 | 0.0968 | 0.1613 | 0.0817 | 0.0000 | 0.0000 |
| HyDE (stub generator) | 0.0323 | 0.0968 | 0.1290 | 0.0637 | 0.0000 | -0.0180 |
| multi-query + dedup (stub paraphraser) | 0.6452 | 0.9032 | 0.9032 | 0.7333 | 0.8065 | 0.6516 |

## HyDE / multi-query: all 63 queries

| technique | recall@1 | recall@5 | recall@10 | mrr | Δ recall@5 vs baseline | Δ mrr vs baseline |
|---|---|---|---|---|---|---|
| baseline: dense | 0.0317 | 0.0794 | 0.1587 | 0.0591 | 0.0000 | 0.0000 |
| HyDE (stub generator) | 0.0159 | 0.0952 | 0.1270 | 0.0464 | 0.0159 | -0.0126 |
| multi-query + dedup (stub paraphraser) | 0.5079 | 0.8095 | 0.8571 | 0.6367 | 0.7302 | 0.5776 |

