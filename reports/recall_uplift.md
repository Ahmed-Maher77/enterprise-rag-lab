# Recall@k uplift report (no-LLM techniques)

- Embedder: **tfidf-svd-128**; reranker: **ms-marco-MiniLM-L-6-v2**
- 63 queries; parameters tuned on 32 dev queries (even positions); tables report the 31 held-out queries and all 63.

## Techniques: held-out (31 queries)

| technique | recall@1 | recall@5 | recall@10 | mrr | Δ recall@5 vs baseline | Δ mrr vs baseline |
|---|---|---|---|---|---|---|
| baseline: dense | 0.0645 | 0.0968 | 0.1613 | 0.0817 | 0.0000 | 0.0000 |
| RRF fusion (dense+BM25, k=60) | 0.1935 | 0.4194 | 0.6129 | 0.2942 | 0.3226 | 0.2125 |
| weighted fusion (alpha=0.3, tuned on dev) | 0.6129 | 0.9032 | 0.9355 | 0.7331 | 0.8065 | 0.6514 |
| weighted RRF (w=1:1, k=10, tuned on dev) | 0.2903 | 0.8387 | 0.9355 | 0.5057 | 0.7419 | 0.4240 |
| re-rank top30 (ms-marco-MiniLM-L-6-v2) | 0.9032 | 1.0000 | 1.0000 | 0.9516 | 0.9032 | 0.8699 |

## Techniques: all 63 queries

| technique | recall@1 | recall@5 | recall@10 | mrr | Δ recall@5 vs baseline | Δ mrr vs baseline |
|---|---|---|---|---|---|---|
| baseline: dense | 0.0317 | 0.0794 | 0.1587 | 0.0591 | 0.0000 | 0.0000 |
| RRF fusion (dense+BM25, k=60) | 0.1587 | 0.3968 | 0.6190 | 0.2668 | 0.3175 | 0.2077 |
| weighted fusion (alpha=0.3, tuned on dev) | 0.5079 | 0.8254 | 0.8889 | 0.6486 | 0.7460 | 0.5895 |
| weighted RRF (w=1:1, k=10, tuned on dev) | 0.2698 | 0.7619 | 0.8413 | 0.4583 | 0.6825 | 0.3992 |
| re-rank top30 (ms-marco-MiniLM-L-6-v2) | 0.7937 | 0.9524 | 0.9683 | 0.8669 | 0.8730 | 0.8079 |

## Parent-child chunking (children 400 chars match, parents 1600 chars returned)

Compared with flat 1600-char chunks (same context size), labels recomputed for 1600-char chunks.

| method | recall@1 | recall@3 | recall@5 | recall@10 | mrr |
|---|---|---|---|---|---|
| flat 1600, hybrid | 0.4603 | 0.7143 | 0.8889 | 0.9365 | 0.6257 |
| parent-child (400 -> 1600), hybrid | 0.4762 | 0.7460 | 0.7937 | 0.8413 | 0.6151 |

## Contextual compression (extractive, top-5 hybrid chunks, 2 sentences/chunk)

| evidence token retention | compressed/raw chars |
|---|---|
| 0.8310 | 0.3386 |

