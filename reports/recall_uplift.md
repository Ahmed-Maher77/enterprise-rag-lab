# Recall@k uplift report (no-LLM techniques)

- Embedder: **all-MiniLM-L6-v2**; reranker: **ms-marco-MiniLM-L-6-v2**
- 63 queries; parameters tuned on 32 dev queries (even positions); tables report the 31 held-out queries and all 63.

## Techniques: held-out (31 queries)

| technique | recall@1 | recall@5 | recall@10 | mrr | Δ recall@5 vs baseline | Δ mrr vs baseline |
|---|---|---|---|---|---|---|
| baseline: dense | 0.6774 | 0.9677 | 1.0000 | 0.8062 | 0.0000 | 0.0000 |
| RRF fusion (dense+BM25, k=60) | 0.7419 | 1.0000 | 1.0000 | 0.8575 | 0.0323 | 0.0513 |
| weighted fusion (alpha=0.7, tuned on dev) | 0.9032 | 1.0000 | 1.0000 | 0.9462 | 0.0323 | 0.1401 |
| weighted RRF (w=2:1, k=60, tuned on dev) | 0.6774 | 1.0000 | 1.0000 | 0.8387 | 0.0323 | 0.0325 |
| re-rank top30 (ms-marco-MiniLM-L-6-v2) | 0.9032 | 1.0000 | 1.0000 | 0.9462 | 0.0323 | 0.1401 |

## Techniques: all 63 queries

| technique | recall@1 | recall@5 | recall@10 | mrr | Δ recall@5 vs baseline | Δ mrr vs baseline |
|---|---|---|---|---|---|---|
| baseline: dense | 0.6032 | 0.9206 | 0.9524 | 0.7310 | 0.0000 | 0.0000 |
| RRF fusion (dense+BM25, k=60) | 0.6032 | 0.9524 | 0.9683 | 0.7523 | 0.0317 | 0.0213 |
| weighted fusion (alpha=0.7, tuned on dev) | 0.7143 | 0.9683 | 0.9683 | 0.8220 | 0.0476 | 0.0910 |
| weighted RRF (w=2:1, k=60, tuned on dev) | 0.5873 | 0.9683 | 0.9841 | 0.7591 | 0.0476 | 0.0281 |
| re-rank top30 (ms-marco-MiniLM-L-6-v2) | 0.7937 | 1.0000 | 1.0000 | 0.8767 | 0.0794 | 0.1457 |

## Parent-child chunking (children 400 chars match, parents 1600 chars returned)

Compared with flat 1600-char chunks (same context size), labels recomputed for 1600-char chunks.

| method | recall@1 | recall@3 | recall@5 | recall@10 | mrr |
|---|---|---|---|---|---|
| flat 1600, hybrid | 0.6508 | 0.8730 | 0.9365 | 0.9841 | 0.7692 |
| parent-child (400 -> 1600), hybrid | 0.6667 | 0.8730 | 0.9683 | 0.9841 | 0.7800 |

## Contextual compression (extractive, top-5 hybrid chunks, 2 sentences/chunk)

| evidence token retention | compressed/raw chars |
|---|---|
| 0.9374 | 0.3547 |

