# FAISS index tuning
- Real corpus: 1992 vectors x 384 dims from **all-MiniLM-L6-v2** (250-char chunks of the Python reference corpus), 363 queries (63 labeled questions + sampled corpus sentences). Real corpus is small, so absolute latencies are tiny.
- Synthetic: 200000 clustered unit vectors x 96 dims, 500 queries.
- recall@10 is vs exact search; latency = p95 of single-query calls, 1 thread; memory = serialised index size.

## Real corpus

### HNSW baseline (M=16, efC=100, efSearch=64)

| family | params | recall@10 | p95_ms | memory_MB |
|---|---|---|---|---|
| HNSW | M=16 efC=100 efS=64 | 0.9972 | 0.2837 | 3.3466 |

### HNSW sweeps (M, efConstruction, efSearch)

| family | params | recall@10 | p95_ms | memory_MB | build_s |
|---|---|---|---|---|---|
| HNSW | M=16 efC=100 efS=8 | 0.9380 | 0.0694 | 3.3466 | 0.4365 |
| HNSW | M=16 efC=100 efS=16 | 0.9758 | 0.0910 | 3.3466 | 0.4365 |
| HNSW | M=16 efC=100 efS=32 | 0.9926 | 0.2045 | 3.3466 | 0.4365 |
| HNSW | M=16 efC=100 efS=64 | 0.9972 | 0.2837 | 3.3466 | 0.4365 |
| HNSW | M=16 efC=100 efS=128 | 0.9989 | 0.6538 | 3.3466 | 0.4365 |
| HNSW | M=16 efC=100 efS=256 | 0.9992 | 1.0040 | 3.3466 | 0.4365 |
| HNSW | M=4 efC=100 efS=8 | 0.7895 | 0.0719 | 3.1582 | 0.3434 |
| HNSW | M=4 efC=100 efS=16 | 0.8857 | 0.0869 | 3.1582 | 0.3434 |
| HNSW | M=4 efC=100 efS=32 | 0.9556 | 0.0975 | 3.1582 | 0.3434 |
| HNSW | M=4 efC=100 efS=64 | 0.9802 | 0.1526 | 3.1582 | 0.3434 |
| HNSW | M=4 efC=100 efS=128 | 0.9882 | 0.3443 | 3.1582 | 0.3434 |
| HNSW | M=4 efC=100 efS=256 | 0.9950 | 0.6886 | 3.1582 | 0.3434 |
| HNSW | M=8 efC=100 efS=8 | 0.8939 | 0.0711 | 3.2207 | 0.4143 |
| HNSW | M=8 efC=100 efS=16 | 0.9562 | 0.0748 | 3.2207 | 0.4143 |
| HNSW | M=8 efC=100 efS=32 | 0.9843 | 0.1234 | 3.2207 | 0.4143 |
| HNSW | M=8 efC=100 efS=64 | 0.9945 | 0.2588 | 3.2207 | 0.4143 |
| HNSW | M=8 efC=100 efS=128 | 0.9981 | 0.4226 | 3.2207 | 0.4143 |
| HNSW | M=8 efC=100 efS=256 | 0.9989 | 1.0701 | 3.2207 | 0.4143 |
| HNSW | M=32 efC=100 efS=8 | 0.9380 | 0.1015 | 3.6011 | 0.4308 |
| HNSW | M=32 efC=100 efS=16 | 0.9780 | 0.0835 | 3.6011 | 0.4308 |
| HNSW | M=32 efC=100 efS=32 | 0.9928 | 0.1457 | 3.6011 | 0.4308 |
| HNSW | M=32 efC=100 efS=64 | 0.9972 | 0.3046 | 3.6011 | 0.4308 |
| HNSW | M=32 efC=100 efS=128 | 0.9983 | 0.5646 | 3.6011 | 0.4308 |
| HNSW | M=32 efC=100 efS=256 | 0.9986 | 1.0041 | 3.6011 | 0.4308 |
| HNSW | M=64 efC=100 efS=8 | 0.9876 | 0.1676 | 4.1119 | 0.4889 |
| HNSW | M=64 efC=100 efS=16 | 0.9953 | 0.2208 | 4.1119 | 0.4889 |
| HNSW | M=64 efC=100 efS=32 | 0.9989 | 0.3119 | 4.1119 | 0.4889 |
| HNSW | M=64 efC=100 efS=64 | 0.9992 | 0.3956 | 4.1119 | 0.4889 |
| HNSW | M=64 efC=100 efS=128 | 0.9992 | 0.6789 | 4.1119 | 0.4889 |
| HNSW | M=64 efC=100 efS=256 | 0.9992 | 1.2594 | 4.1119 | 0.4889 |
| HNSW | M=16 efC=20 efS=8 | 0.9325 | 0.0652 | 3.3466 | 0.1270 |
| HNSW | M=16 efC=20 efS=16 | 0.9667 | 0.1137 | 3.3466 | 0.1270 |
| HNSW | M=16 efC=20 efS=32 | 0.9876 | 0.2004 | 3.3466 | 0.1270 |
| HNSW | M=16 efC=20 efS=64 | 0.9948 | 0.3285 | 3.3466 | 0.1270 |
| HNSW | M=16 efC=20 efS=128 | 0.9972 | 0.5432 | 3.3466 | 0.1270 |
| HNSW | M=16 efC=20 efS=256 | 0.9989 | 1.0345 | 3.3466 | 0.1270 |
| HNSW | M=16 efC=40 efS=8 | 0.9207 | 0.0705 | 3.3466 | 0.2014 |
| HNSW | M=16 efC=40 efS=16 | 0.9664 | 0.1059 | 3.3466 | 0.2014 |
| HNSW | M=16 efC=40 efS=32 | 0.9879 | 0.1760 | 3.3466 | 0.2014 |
| HNSW | M=16 efC=40 efS=64 | 0.9956 | 0.2589 | 3.3466 | 0.2014 |
| HNSW | M=16 efC=40 efS=128 | 0.9972 | 0.5150 | 3.3466 | 0.2014 |
| HNSW | M=16 efC=40 efS=256 | 0.9986 | 0.9678 | 3.3466 | 0.2014 |
| HNSW | M=16 efC=200 efS=8 | 0.9350 | 0.0738 | 3.3466 | 0.7225 |
| HNSW | M=16 efC=200 efS=16 | 0.9755 | 0.0884 | 3.3466 | 0.7225 |
| HNSW | M=16 efC=200 efS=32 | 0.9928 | 0.1848 | 3.3466 | 0.7225 |
| HNSW | M=16 efC=200 efS=64 | 0.9978 | 0.3064 | 3.3466 | 0.7225 |
| HNSW | M=16 efC=200 efS=128 | 0.9989 | 0.5111 | 3.3466 | 0.7225 |
| HNSW | M=16 efC=200 efS=256 | 0.9992 | 0.9567 | 3.3466 | 0.7225 |
| HNSW | M=16 efC=400 efS=8 | 0.9342 | 0.0881 | 3.3466 | 1.0903 |
| HNSW | M=16 efC=400 efS=16 | 0.9755 | 0.1259 | 3.3466 | 1.0903 |
| HNSW | M=16 efC=400 efS=32 | 0.9937 | 0.1775 | 3.3466 | 1.0903 |
| HNSW | M=16 efC=400 efS=64 | 0.9981 | 0.2835 | 3.3466 | 1.0903 |
| HNSW | M=16 efC=400 efS=128 | 0.9992 | 0.5411 | 3.3466 | 1.0903 |
| HNSW | M=16 efC=400 efS=256 | 0.9992 | 0.9689 | 3.3466 | 1.0903 |

### IVF (nlist / nprobe)

| family | params | recall@10 | p95_ms | memory_MB | build_s |
|---|---|---|---|---|---|
| IVFFlat | nlist=8 nprobe=1 | 0.6893 | 0.1039 | 3.0881 | 0.0246 |
| IVFFlat | nlist=8 nprobe=2 | 0.8595 | 0.1636 | 3.0881 | 0.0246 |
| IVFFlat | nlist=8 nprobe=4 | 0.9697 | 0.2127 | 3.0881 | 0.0246 |
| IVFFlat | nlist=8 nprobe=8 | 0.9989 | 0.3771 | 3.0881 | 0.0246 |
| IVFFlat | nlist=16 nprobe=1 | 0.6474 | 0.0793 | 3.1005 | 0.0187 |
| IVFFlat | nlist=16 nprobe=2 | 0.8080 | 0.1064 | 3.1005 | 0.0187 |
| IVFFlat | nlist=16 nprobe=4 | 0.9138 | 0.1931 | 3.1005 | 0.0187 |
| IVFFlat | nlist=16 nprobe=8 | 0.9747 | 0.3162 | 3.1005 | 0.0187 |
| IVFFlat | nlist=16 nprobe=16 | 0.9992 | 0.5636 | 3.1005 | 0.0187 |
| IVFFlat | nlist=32 nprobe=1 | 0.6383 | 0.0545 | 3.1252 | 0.0232 |
| IVFFlat | nlist=32 nprobe=2 | 0.7824 | 0.0833 | 3.1252 | 0.0232 |
| IVFFlat | nlist=32 nprobe=4 | 0.8780 | 0.1194 | 3.1252 | 0.0232 |
| IVFFlat | nlist=32 nprobe=8 | 0.9477 | 0.1664 | 3.1252 | 0.0232 |
| IVFFlat | nlist=32 nprobe=16 | 0.9868 | 0.3169 | 3.1252 | 0.0232 |
| IVFFlat | nlist=32 nprobe=32 | 0.9992 | 0.5334 | 3.1252 | 0.0232 |
| IVFFlat | nlist=64 nprobe=1 | 0.5694 | 0.0635 | 3.1746 | 0.0351 |
| IVFFlat | nlist=64 nprobe=2 | 0.7344 | 0.0797 | 3.1746 | 0.0351 |
| IVFFlat | nlist=64 nprobe=4 | 0.8421 | 0.0934 | 3.1746 | 0.0351 |
| IVFFlat | nlist=64 nprobe=8 | 0.9168 | 0.1437 | 3.1746 | 0.0351 |
| IVFFlat | nlist=64 nprobe=16 | 0.9705 | 0.2111 | 3.1746 | 0.0351 |
| IVFFlat | nlist=64 nprobe=32 | 0.9931 | 0.3497 | 3.1746 | 0.0351 |
| IVFFlat | nlist=64 nprobe=64 | 0.9989 | 0.6229 | 3.1746 | 0.0351 |

### Compression: PQ and SQ impact

| family | params | recall@10 | p95_ms | memory_MB |
|---|---|---|---|---|
| Flat (exact) | - | 1.0000 | 0.4540 | 3.0598 |
| PQ | m=24 nbits=8 | 0.7140 | 0.3591 | 0.4411 |
| PQ | m=48 nbits=8 | 0.8116 | 0.4740 | 0.4889 |
| SQ8 | flat scan | 0.9961 | 3.5030 | 0.7681 |
| SQ4 | flat scan | 0.9598 | 5.8628 | 0.3856 |
| SQfp16 | flat scan | 1.0000 | 5.6146 | 1.5299 |
| IVFPQ | nlist=32 nprobe=4 | 0.7802 | 0.2819 | 0.5544 |
| IVFPQ | nlist=32 nprobe=16 | 0.8264 | 0.3835 | 0.5544 |
| IVFPQ | nlist=32 nprobe=32 | 0.8289 | 0.5244 | 0.5544 |
| IVFSQ8 | nlist=32 nprobe=4 | 0.8769 | 0.6307 | 0.8335 |
| IVFSQ8 | nlist=32 nprobe=16 | 0.9846 | 1.8072 | 0.8335 |
| IVFSQ8 | nlist=32 nprobe=32 | 0.9970 | 3.6811 | 0.8335 |

## Synthetic

### HNSW baseline (M=16, efC=100, efSearch=64)

| family | params | recall@10 | p95_ms | memory_MB |
|---|---|---|---|---|
| HNSW | M=16 efC=100 efS=64 | 0.9970 | 0.4043 | 105.6593 |

### HNSW sweeps (M, efConstruction, efSearch)

| family | params | recall@10 | p95_ms | memory_MB | build_s |
|---|---|---|---|---|---|
| HNSW | M=16 efC=100 efS=8 | 0.7316 | 0.1488 | 105.6593 | 10.7117 |
| HNSW | M=16 efC=100 efS=16 | 0.8918 | 0.2399 | 105.6593 | 10.7117 |
| HNSW | M=16 efC=100 efS=32 | 0.9704 | 0.3173 | 105.6593 | 10.7117 |
| HNSW | M=16 efC=100 efS=64 | 0.9970 | 0.4043 | 105.6593 | 10.7117 |
| HNSW | M=16 efC=100 efS=128 | 1.0000 | 0.5825 | 105.6593 | 10.7117 |
| HNSW | M=16 efC=100 efS=256 | 1.0000 | 0.9868 | 105.6593 | 10.7117 |
| HNSW | M=8 efC=100 efS=8 | 0.4952 | 0.1045 | 92.9174 | 8.2604 |
| HNSW | M=8 efC=100 efS=16 | 0.6910 | 0.1822 | 92.9174 | 8.2604 |
| HNSW | M=8 efC=100 efS=32 | 0.8620 | 0.2276 | 92.9174 | 8.2604 |
| HNSW | M=8 efC=100 efS=64 | 0.9634 | 0.4093 | 92.9174 | 8.2604 |
| HNSW | M=8 efC=100 efS=128 | 0.9942 | 0.5852 | 92.9174 | 8.2604 |
| HNSW | M=8 efC=100 efS=256 | 0.9990 | 1.1072 | 92.9174 | 8.2604 |
| HNSW | M=32 efC=100 efS=8 | 0.8120 | 0.2697 | 131.2281 | 13.5253 |
| HNSW | M=32 efC=100 efS=16 | 0.9322 | 0.2412 | 131.2281 | 13.5253 |
| HNSW | M=32 efC=100 efS=32 | 0.9916 | 0.3208 | 131.2281 | 13.5253 |
| HNSW | M=32 efC=100 efS=64 | 0.9996 | 0.4379 | 131.2281 | 13.5253 |
| HNSW | M=32 efC=100 efS=128 | 1.0000 | 0.7363 | 131.2281 | 13.5253 |
| HNSW | M=32 efC=100 efS=256 | 1.0000 | 1.0461 | 131.2281 | 13.5253 |
| HNSW | M=16 efC=40 efS=8 | 0.6360 | 0.1081 | 105.6593 | 4.3387 |
| HNSW | M=16 efC=40 efS=16 | 0.7762 | 0.1684 | 105.6593 | 4.3387 |
| HNSW | M=16 efC=40 efS=32 | 0.8682 | 2.3708 | 105.6593 | 4.3387 |
| HNSW | M=16 efC=40 efS=64 | 0.9268 | 0.5566 | 105.6593 | 4.3387 |
| HNSW | M=16 efC=40 efS=128 | 0.9590 | 5.5287 | 105.6593 | 4.3387 |
| HNSW | M=16 efC=40 efS=256 | 0.9868 | 6.2140 | 105.6593 | 4.3387 |
| HNSW | M=16 efC=200 efS=8 | 0.7586 | 0.1750 | 105.6593 | 40.5074 |
| HNSW | M=16 efC=200 efS=16 | 0.9004 | 0.2422 | 105.6593 | 40.5074 |
| HNSW | M=16 efC=200 efS=32 | 0.9788 | 0.3581 | 105.6593 | 40.5074 |
| HNSW | M=16 efC=200 efS=64 | 0.9978 | 0.5173 | 105.6593 | 40.5074 |
| HNSW | M=16 efC=200 efS=128 | 1.0000 | 0.6561 | 105.6593 | 40.5074 |
| HNSW | M=16 efC=200 efS=256 | 1.0000 | 1.2149 | 105.6593 | 40.5074 |

### IVF (nlist / nprobe)

| family | params | recall@10 | p95_ms | memory_MB | build_s |
|---|---|---|---|---|---|
| IVFFlat | nlist=256 nprobe=1 | 1.0000 | 0.1604 | 78.5005 | 1.2461 |
| IVFFlat | nlist=256 nprobe=2 | 1.0000 | 0.2151 | 78.5005 | 1.2461 |
| IVFFlat | nlist=256 nprobe=4 | 1.0000 | 0.3860 | 78.5005 | 1.2461 |
| IVFFlat | nlist=256 nprobe=8 | 1.0000 | 0.6672 | 78.5005 | 1.2461 |
| IVFFlat | nlist=256 nprobe=16 | 1.0000 | 1.0573 | 78.5005 | 1.2461 |
| IVFFlat | nlist=256 nprobe=32 | 1.0000 | 2.0096 | 78.5005 | 1.2461 |
| IVFFlat | nlist=256 nprobe=64 | 1.0000 | 4.0360 | 78.5005 | 1.2461 |
| IVFFlat | nlist=1024 nprobe=1 | 0.7476 | 0.1235 | 78.8015 | 8.3403 |
| IVFFlat | nlist=1024 nprobe=2 | 0.9564 | 0.1370 | 78.8015 | 8.3403 |
| IVFFlat | nlist=1024 nprobe=4 | 0.9994 | 0.1834 | 78.8015 | 8.3403 |
| IVFFlat | nlist=1024 nprobe=8 | 1.0000 | 0.2439 | 78.8015 | 8.3403 |
| IVFFlat | nlist=1024 nprobe=16 | 1.0000 | 0.4206 | 78.8015 | 8.3403 |
| IVFFlat | nlist=1024 nprobe=32 | 1.0000 | 0.7301 | 78.8015 | 8.3403 |
| IVFFlat | nlist=1024 nprobe=64 | 1.0000 | 1.2388 | 78.8015 | 8.3403 |

### Compression: PQ and SQ impact

| family | params | recall@10 | p95_ms | memory_MB |
|---|---|---|---|---|
| Flat (exact) | - | 1.0000 | 14.0209 | 76.8000 |
| PQ | m=6 nbits=8 | 0.0474 | 4.1668 | 1.2984 |
| PQ | m=12 nbits=8 | 0.1348 | 6.6697 | 2.4984 |
| SQ8 | flat scan | 0.9640 | 78.9518 | 19.2008 |
| SQ4 | flat scan | 0.5386 | 133.1821 | 9.6008 |
| SQfp16 | flat scan | 0.9980 | 115.3662 | 38.4001 |
| IVFPQ | nlist=1024 nprobe=4 | 0.2612 | 0.0867 | 4.4999 |
| IVFPQ | nlist=1024 nprobe=16 | 0.2612 | 0.1541 | 4.4999 |
| IVFPQ | nlist=1024 nprobe=64 | 0.2612 | 0.3291 | 4.4999 |
| IVFSQ8 | nlist=1024 nprobe=4 | 0.9760 | 0.2761 | 21.2024 |
| IVFSQ8 | nlist=1024 nprobe=16 | 0.9766 | 0.8485 | 21.2024 |
| IVFSQ8 | nlist=1024 nprobe=64 | 0.9766 | 2.6166 | 21.2024 |

![real](faiss_recall_latency_real.png)
![synthetic](faiss_recall_latency_synthetic.png)

## Index selection guide
Measured on the synthetic set (200000 vectors; cheapest config reaching recall@10 >= 0.95):
| family | params | recall@10 | p95_ms | memory_MB |
|---|---|---|---|---|
| HNSW | M=16 efC=100 efS=32 | 0.9704 | 0.3173 | 105.6593 |
| IVFFlat | nlist=1024 nprobe=2 | 0.9564 | 0.1370 | 78.8015 |

Flat float32 memory for reference: 76.8 MB.

| Index | Use when | Trade-offs |
|---|---|---|
| Flat | < ~50k vectors or you need exact results / ground truth | linear scan, full memory |
| HNSW | default for RAM-resident, latency-sensitive search up to ~10M vectors | highest memory (vectors + graph); slow build; deletes are awkward; recall tuned by efSearch |
| IVF (Flat/PQ/SQ) | larger sets where memory or build time matters; supports training-time compression | needs training; recall depends on nprobe; boundary misses |
| IVF-PQ / SQ | memory-bound deployments (see memory column above) | recall loss from quantisation; mitigate with re-scoring of top-N using full vectors |
| DiskANN (Vamana graph on SSD) | > RAM-sized sets (hundreds of millions+) where SSD latency is acceptable | **Not benchmarked here** - FAISS has no DiskANN; evaluate with the `diskannpy` library or a managed service (AlloyDB ScaNN / Azure / pgvector-diskann) before choosing |

### Operational notes

- **Sharding:** shard by tenant/namespace first (also gives isolation), then by hash of doc id once
  one shard exceeds RAM or build-time budget. Query all shards of a tenant and merge by score
  (top-k of top-k); keep shards of similar size so p95 is not dominated by one shard.
- **Hybrid dense + sparse indexes:** keep BM25/sparse postings next to the dense index (as in
  `retrieval.Index`) and fuse with RRF or a tuned weighted sum (see `recall_uplift.md`); for
  scale use an engine with native sparse+dense support instead of fusing in the app.
- **Rebuild / migration:** build the new index (new embedder or new parameters) offline under a
  versioned name, replay the labeled query set and the regression test against it, then switch an
  alias atomically and keep the old index for rollback. Re-embed only changed documents when the
  model is unchanged (see governance hash-diff); a model change requires a full rebuild because
  vectors from different models are not comparable.
