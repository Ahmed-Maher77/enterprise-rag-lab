# RAG pipeline evaluation

- Embedder: **tfidf-svd-128** (dim 128)
- Corpus: 710 chunks (800 chars / 100 overlap) from 78 documents; 63 labeled queries (32 dev / 31 held-out; see docs/corpus.md)
- Recall@k = 1 if any relevant chunk is in the top k (each query has >=1 answer chunk); MRR over the first relevant chunk.

## Methods

| method | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ms/query |
|---|---|---|---|---|---|---|
| dense | 0.4286 | 0.7143 | 0.7937 | 0.9048 | 0.5794 | 17.7740 |
| bm25 | 0.5397 | 0.7619 | 0.7937 | 0.8571 | 0.6522 | 0.9418 |
| hybrid (alpha=0.5) | 0.5556 | 0.8095 | 0.8730 | 0.9206 | 0.6794 | 16.0394 |
| hybrid RRF | 0.5238 | 0.7460 | 0.8730 | 0.9206 | 0.6564 | 16.1600 |
| dense + dept filter | 0.5397 | 0.8571 | 0.8889 | 0.9841 | 0.7027 | 16.6402 |
| hybrid + dept filter | 0.6984 | 0.9365 | 0.9841 | 0.9841 | 0.8153 | 19.6196 |
| hybrid top30 -> rerank (ms-marco-MiniLM-L-6-v2) | 0.7937 | 0.9365 | 0.9841 | 1.0000 | 0.8780 | 4970.7946 |

*Dept filter rows use the query's true department as an oracle metadata filter (an upper bound for what routing/filters can give).*

## Chunk size / overlap grid

| embedder | chunk_size | overlap | n_chunks | avg_relevant_chunks/query | dense_recall@5 | dense_mrr | hybrid_recall@5 | hybrid_mrr |
|---|---|---|---|---|---|---|---|---|
| tfidf-svd-128 | 400 | 0 | 1247 | 1.0000 | 0.7778 | 0.5867 | 0.8571 | 0.6974 |
| tfidf-svd-128 | 400 | 100 | 1605 | 1.0317 | 0.7143 | 0.5548 | 0.8254 | 0.6899 |
| tfidf-svd-128 | 800 | 0 | 640 | 1.0000 | 0.7937 | 0.5959 | 0.8571 | 0.6756 |
| tfidf-svd-128 | 800 | 100 | 710 | 1.0000 | 0.7937 | 0.5794 | 0.8730 | 0.6794 |

Best hybrid config by recall@5 then MRR: size=800, overlap=100.

## Stored regression baseline

`data/baselines.json` entry for tfidf-svd-128: recall@1=0.4286, recall@3=0.7143, recall@5=0.7937, recall@10=0.9048, mrr=0.5794
