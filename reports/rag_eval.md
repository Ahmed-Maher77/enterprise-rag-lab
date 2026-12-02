# RAG pipeline evaluation

- Embedder: **all-MiniLM-L6-v2** (dim 384)
- Corpus: 710 chunks (800 chars / 100 overlap) from 78 documents; 63 labeled queries (32 dev / 31 held-out; see docs/corpus.md)
- Recall@k = 1 if any relevant chunk is in the top k (each query has >=1 answer chunk); MRR over the first relevant chunk.
- Timing: query embeddings are pre-encoded (warmed in `Index.dense_scores`) before timing all rows so `ms/query` reflects retrieval/scoring uniformly without charging the first dense row for one-time query encoding.

## Methods

| method | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ms/query |
|---|---|---|---|---|---|---|
| dense | 0.6032 | 0.8730 | 0.9206 | 0.9524 | 0.7310 | 0.4768 |
| bm25 | 0.5397 | 0.7619 | 0.7937 | 0.8571 | 0.6522 | 2.6079 |
| hybrid (alpha=0.5) | 0.6825 | 0.9048 | 0.9206 | 0.9524 | 0.7976 | 3.8077 |
| hybrid RRF | 0.6032 | 0.8889 | 0.9524 | 0.9683 | 0.7523 | 4.4343 |
| dense + dept filter (oracle) | 0.7460 | 0.9365 | 0.9683 | 0.9683 | 0.8352 | 2.5746 |
| hybrid + dept filter (oracle) | 0.8730 | 0.9683 | 0.9841 | 0.9841 | 0.9185 | 5.6677 |
| hybrid top30 -> rerank (ms-marco-MiniLM-L-6-v2) | 0.7937 | 0.9365 | 1.0000 | 1.0000 | 0.8767 | 2512.0759 |

*Dept filter (oracle) rows use each query's ground-truth department as an oracle metadata filter (an upper bound for what routing/filters can give).*

## Chunk size / overlap grid

| embedder | chunk_size | overlap | n_chunks | avg_relevant_chunks/query | dense_recall@5 | dense_mrr | hybrid_recall@5 | hybrid_mrr |
|---|---|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | 400 | 0 | 1247 | 1.0000 | 0.9206 | 0.7468 | 0.9206 | 0.8028 |
| all-MiniLM-L6-v2 | 400 | 100 | 1605 | 1.0317 | 0.8889 | 0.6960 | 0.8730 | 0.7745 |
| all-MiniLM-L6-v2 | 800 | 0 | 640 | 1.0000 | 0.9206 | 0.7322 | 0.9365 | 0.8065 |
| all-MiniLM-L6-v2 | 800 | 100 | 710 | 1.0000 | 0.9206 | 0.7310 | 0.9206 | 0.7976 |
| all-MiniLM-L6-v2 | 1200 | 0 | 438 | 1.0000 | 0.9365 | 0.7806 | 0.9365 | 0.7582 |
| all-MiniLM-L6-v2 | 1200 | 100 | 466 | 1.0000 | 0.9365 | 0.7753 | 0.9206 | 0.7669 |

Best hybrid config by recall@5 then MRR: size=800, overlap=0.

## Stored regression baseline

`data/baselines.json` entry for all-MiniLM-L6-v2 (dense): recall@1=0.6032, recall@3=0.873, recall@5=0.9206, recall@10=0.9524, mrr=0.731

`data/baselines.json` entry for all-MiniLM-L6-v2 (hybrid): recall@1=0.6825, recall@3=0.9048, recall@5=0.9206, recall@10=0.9524, mrr=0.7976
