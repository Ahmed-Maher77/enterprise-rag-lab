# FAISS index tuning
- Real corpus: 1992 vectors x 384 dims from **all-MiniLM-L6-v2** (250-char chunks of the Python reference corpus), 363 queries (63 labeled questions + sampled corpus sentences). Real corpus is small, so absolute latencies are tiny.
- Synthetic: 200000 clustered unit vectors x 96 dims, 100 queries.
- recall@10 is vs exact search; latency = p95 of single-query calls, 1 thread; memory = serialised index size.

## Real corpus

### HNSW baseline (M=16, efC=100, efSearch=64)

| family | params | recall@10 | p95_ms | memory_MB |
|---|---|---|---|---|
| HNSW | M=16 efC=100 efS=64 | 0.9972 | 0.4719 | 3.3466 |

### HNSW sweeps (M, efConstruction, efSearch)

| family | params | recall@10 | p95_ms | memory_MB | build_s |
|---|---|---|---|---|---|
| HNSW | M=16 efC=100 efS=8 | 0.9380 | 0.1441 | 3.3466 | 0.6247 |
| HNSW | M=16 efC=100 efS=16 | 0.9758 | 0.1831 | 3.3466 | 0.6247 |
| HNSW | M=16 efC=100 efS=32 | 0.9926 | 0.2200 | 3.3466 | 0.6247 |
| HNSW | M=16 efC=100 efS=64 | 0.9972 | 0.4719 | 3.3466 | 0.6247 |
| HNSW | M=16 efC=100 efS=128 | 0.9989 | 0.6936 | 3.3466 | 0.6247 |
| HNSW | M=16 efC=100 efS=256 | 0.9992 | 1.2203 | 3.3466 | 0.6247 |
| HNSW | M=4 efC=100 efS=8 | 0.7895 | 0.1341 | 3.1582 | 0.4781 |
| HNSW | M=4 efC=100 efS=16 | 0.8857 | 0.1772 | 3.1582 | 0.4781 |
| HNSW | M=4 efC=100 efS=32 | 0.9556 | 0.1810 | 3.1582 | 0.4781 |
| HNSW | M=4 efC=100 efS=64 | 0.9802 | 0.2493 | 3.1582 | 0.4781 |
| HNSW | M=4 efC=100 efS=128 | 0.9882 | 0.6547 | 3.1582 | 0.4781 |
| HNSW | M=4 efC=100 efS=256 | 0.9950 | 1.6205 | 3.1582 | 0.4781 |
| HNSW | M=8 efC=100 efS=8 | 0.8939 | 0.1572 | 3.2207 | 0.5796 |
| HNSW | M=8 efC=100 efS=16 | 0.9562 | 0.2465 | 3.2207 | 0.5796 |
| HNSW | M=8 efC=100 efS=32 | 0.9843 | 0.2107 | 3.2207 | 0.5796 |
| HNSW | M=8 efC=100 efS=64 | 0.9945 | 0.2316 | 3.2207 | 0.5796 |
| HNSW | M=8 efC=100 efS=128 | 0.9981 | 0.7804 | 3.2207 | 0.5796 |
| HNSW | M=8 efC=100 efS=256 | 0.9989 | 2.0629 | 3.2207 | 0.5796 |
| HNSW | M=32 efC=100 efS=8 | 0.9380 | 0.1966 | 3.6011 | 0.4758 |
| HNSW | M=32 efC=100 efS=16 | 0.9780 | 0.2587 | 3.6011 | 0.4758 |
| HNSW | M=32 efC=100 efS=32 | 0.9928 | 0.4649 | 3.6011 | 0.4758 |
| HNSW | M=32 efC=100 efS=64 | 0.9972 | 0.5420 | 3.6011 | 0.4758 |
| HNSW | M=32 efC=100 efS=128 | 0.9983 | 1.3154 | 3.6011 | 0.4758 |
| HNSW | M=32 efC=100 efS=256 | 0.9986 | 3.7655 | 3.6011 | 0.4758 |
| HNSW | M=64 efC=100 efS=8 | 0.9876 | 0.4080 | 4.1119 | 1.0190 |
| HNSW | M=64 efC=100 efS=16 | 0.9953 | 0.3234 | 4.1119 | 1.0190 |
| HNSW | M=64 efC=100 efS=32 | 0.9989 | 0.4527 | 4.1119 | 1.0190 |
| HNSW | M=64 efC=100 efS=64 | 0.9992 | 0.8861 | 4.1119 | 1.0190 |
| HNSW | M=64 efC=100 efS=128 | 0.9992 | 1.0995 | 4.1119 | 1.0190 |
| HNSW | M=64 efC=100 efS=256 | 0.9992 | 2.2726 | 4.1119 | 1.0190 |
| HNSW | M=16 efC=20 efS=8 | 0.9325 | 0.1562 | 3.3466 | 0.2234 |
| HNSW | M=16 efC=20 efS=16 | 0.9667 | 0.1903 | 3.3466 | 0.2234 |
| HNSW | M=16 efC=20 efS=32 | 0.9876 | 0.2990 | 3.3466 | 0.2234 |
| HNSW | M=16 efC=20 efS=64 | 0.9948 | 0.4407 | 3.3466 | 0.2234 |
| HNSW | M=16 efC=20 efS=128 | 0.9972 | 0.8977 | 3.3466 | 0.2234 |
| HNSW | M=16 efC=20 efS=256 | 0.9989 | 1.6277 | 3.3466 | 0.2234 |
| HNSW | M=16 efC=40 efS=8 | 0.9207 | 0.1477 | 3.3466 | 0.2871 |
| HNSW | M=16 efC=40 efS=16 | 0.9664 | 0.1369 | 3.3466 | 0.2871 |
| HNSW | M=16 efC=40 efS=32 | 0.9879 | 0.2584 | 3.3466 | 0.2871 |
| HNSW | M=16 efC=40 efS=64 | 0.9956 | 0.5484 | 3.3466 | 0.2871 |
| HNSW | M=16 efC=40 efS=128 | 0.9972 | 0.8261 | 3.3466 | 0.2871 |
| HNSW | M=16 efC=40 efS=256 | 0.9986 | 1.7211 | 3.3466 | 0.2871 |
| HNSW | M=16 efC=200 efS=8 | 0.9350 | 0.1095 | 3.3466 | 0.9216 |
| HNSW | M=16 efC=200 efS=16 | 0.9755 | 0.2182 | 3.3466 | 0.9216 |
| HNSW | M=16 efC=200 efS=32 | 0.9928 | 0.3861 | 3.3466 | 0.9216 |
| HNSW | M=16 efC=200 efS=64 | 0.9978 | 0.7122 | 3.3466 | 0.9216 |
| HNSW | M=16 efC=200 efS=128 | 0.9989 | 1.2554 | 3.3466 | 0.9216 |
| HNSW | M=16 efC=200 efS=256 | 0.9992 | 1.5860 | 3.3466 | 0.9216 |
| HNSW | M=16 efC=400 efS=8 | 0.9344 | 0.1815 | 3.3466 | 1.3800 |
| HNSW | M=16 efC=400 efS=16 | 0.9755 | 0.1470 | 3.3466 | 1.3800 |
| HNSW | M=16 efC=400 efS=32 | 0.9937 | 0.4521 | 3.3466 | 1.3800 |
| HNSW | M=16 efC=400 efS=64 | 0.9981 | 0.4633 | 3.3466 | 1.3800 |
| HNSW | M=16 efC=400 efS=128 | 0.9992 | 1.2229 | 3.3466 | 1.3800 |
| HNSW | M=16 efC=400 efS=256 | 0.9992 | 2.2465 | 3.3466 | 1.3800 |

### IVF (nlist / nprobe)

| family | params | recall@10 | p95_ms | memory_MB | build_s |
|---|---|---|---|---|---|
| IVFFlat | nlist=8 nprobe=1 | 0.6893 | 0.3881 | 3.0881 | 0.0732 |
| IVFFlat | nlist=8 nprobe=2 | 0.8595 | 0.8311 | 3.0881 | 0.0732 |
| IVFFlat | nlist=8 nprobe=4 | 0.9697 | 0.7579 | 3.0881 | 0.0732 |
| IVFFlat | nlist=8 nprobe=8 | 0.9989 | 1.5536 | 3.0881 | 0.0732 |
| IVFFlat | nlist=16 nprobe=1 | 0.6474 | 0.1921 | 3.1005 | 0.0636 |
| IVFFlat | nlist=16 nprobe=2 | 0.8080 | 0.3000 | 3.1005 | 0.0636 |
| IVFFlat | nlist=16 nprobe=4 | 0.9138 | 0.4478 | 3.1005 | 0.0636 |
| IVFFlat | nlist=16 nprobe=8 | 0.9747 | 0.7153 | 3.1005 | 0.0636 |
| IVFFlat | nlist=16 nprobe=16 | 0.9992 | 1.4030 | 3.1005 | 0.0636 |
| IVFFlat | nlist=32 nprobe=1 | 0.6383 | 0.1014 | 3.1252 | 0.1169 |
| IVFFlat | nlist=32 nprobe=2 | 0.7824 | 0.2296 | 3.1252 | 0.1169 |
| IVFFlat | nlist=32 nprobe=4 | 0.8780 | 0.4425 | 3.1252 | 0.1169 |
| IVFFlat | nlist=32 nprobe=8 | 0.9477 | 0.3762 | 3.1252 | 0.1169 |
| IVFFlat | nlist=32 nprobe=16 | 0.9868 | 1.1983 | 3.1252 | 0.1169 |
| IVFFlat | nlist=32 nprobe=32 | 0.9992 | 1.4059 | 3.1252 | 0.1169 |
| IVFFlat | nlist=64 nprobe=1 | 0.5694 | 0.1080 | 3.1746 | 0.1226 |
| IVFFlat | nlist=64 nprobe=2 | 0.7344 | 0.2140 | 3.1746 | 0.1226 |
| IVFFlat | nlist=64 nprobe=4 | 0.8421 | 0.2485 | 3.1746 | 0.1226 |
| IVFFlat | nlist=64 nprobe=8 | 0.9168 | 1.1276 | 3.1746 | 0.1226 |
| IVFFlat | nlist=64 nprobe=16 | 0.9705 | 0.6380 | 3.1746 | 0.1226 |
| IVFFlat | nlist=64 nprobe=32 | 0.9931 | 2.1747 | 3.1746 | 0.1226 |
| IVFFlat | nlist=64 nprobe=64 | 0.9989 | 3.0007 | 3.1746 | 0.1226 |

### Compression: PQ and SQ impact

| family | params | recall@10 | p95_ms | memory_MB |
|---|---|---|---|---|
| Flat (exact) | - | 1.0000 | 0.9156 | 3.0598 |
| PQ | m=24 nbits=8 | 0.7140 | 0.7128 | 0.4411 |
| PQ | m=48 nbits=8 | 0.8116 | 1.0663 | 0.4889 |
| SQ8 | flat scan | 0.9961 | 6.6999 | 0.7681 |
| SQ4 | flat scan | 0.9598 | 14.3399 | 0.3856 |
| SQfp16 | flat scan | 1.0000 | 9.8982 | 1.5299 |
| IVFPQ | nlist=32 nprobe=4 | 0.7802 | 0.6305 | 0.5544 |
| IVFPQ | nlist=32 nprobe=16 | 0.8264 | 1.2405 | 0.5544 |
| IVFPQ | nlist=32 nprobe=32 | 0.8289 | 0.7153 | 0.5544 |
| IVFSQ8 | nlist=32 nprobe=4 | 0.8769 | 0.6883 | 0.8335 |
| IVFSQ8 | nlist=32 nprobe=16 | 0.9846 | 3.5994 | 0.8335 |
| IVFSQ8 | nlist=32 nprobe=32 | 0.9970 | 7.5753 | 0.8335 |

## Synthetic

### HNSW baseline (M=16, efC=100, efSearch=64)

| family | params | recall@10 | p95_ms | memory_MB |
|---|---|---|---|---|
| HNSW | M=16 efC=100 efS=64 | 0.9970 | 0.7134 | 105.6593 |

### HNSW sweeps (M, efConstruction, efSearch)

| family | params | recall@10 | p95_ms | memory_MB | build_s |
|---|---|---|---|---|---|
| HNSW | M=16 efC=100 efS=8 | 0.7160 | 0.2400 | 105.6593 | 111.9576 |
| HNSW | M=16 efC=100 efS=16 | 0.8760 | 0.2957 | 105.6593 | 111.9576 |
| HNSW | M=16 efC=100 efS=32 | 0.9780 | 0.6562 | 105.6593 | 111.9576 |
| HNSW | M=16 efC=100 efS=64 | 0.9970 | 0.7134 | 105.6593 | 111.9576 |
| HNSW | M=16 efC=100 efS=128 | 1.0000 | 1.1360 | 105.6593 | 111.9576 |
| HNSW | M=16 efC=100 efS=256 | 1.0000 | 1.7042 | 105.6593 | 111.9576 |
| HNSW | M=8 efC=100 efS=8 | 0.4530 | 0.2096 | 92.9174 | 95.6960 |
| HNSW | M=8 efC=100 efS=16 | 0.6630 | 0.3868 | 92.9174 | 95.6960 |
| HNSW | M=8 efC=100 efS=32 | 0.8390 | 0.6227 | 92.9174 | 95.6960 |
| HNSW | M=8 efC=100 efS=64 | 0.9040 | 0.6661 | 92.9174 | 95.6960 |
| HNSW | M=8 efC=100 efS=128 | 0.9670 | 0.8406 | 92.9174 | 95.6960 |
| HNSW | M=8 efC=100 efS=256 | 1.0000 | 1.4260 | 92.9174 | 95.6960 |
| HNSW | M=32 efC=100 efS=8 | 0.7870 | 0.3002 | 131.2281 | 150.8111 |
| HNSW | M=32 efC=100 efS=16 | 0.9280 | 0.8123 | 131.2281 | 150.8111 |
| HNSW | M=32 efC=100 efS=32 | 0.9860 | 2.6535 | 131.2281 | 150.8111 |
| HNSW | M=32 efC=100 efS=64 | 0.9980 | 1.3474 | 131.2281 | 150.8111 |
| HNSW | M=32 efC=100 efS=128 | 1.0000 | 1.8358 | 131.2281 | 150.8111 |
| HNSW | M=32 efC=100 efS=256 | 1.0000 | 2.7743 | 131.2281 | 150.8111 |
| HNSW | M=16 efC=40 efS=8 | 0.5860 | 0.2063 | 105.6593 | 56.9111 |
| HNSW | M=16 efC=40 efS=16 | 0.7350 | 0.5897 | 105.6593 | 56.9111 |
| HNSW | M=16 efC=40 efS=32 | 0.8660 | 1.5123 | 105.6593 | 56.9111 |
| HNSW | M=16 efC=40 efS=64 | 0.9330 | 1.0737 | 105.6593 | 56.9111 |
| HNSW | M=16 efC=40 efS=128 | 0.9730 | 1.4129 | 105.6593 | 56.9111 |
| HNSW | M=16 efC=40 efS=256 | 0.9850 | 2.1707 | 105.6593 | 56.9111 |
| HNSW | M=16 efC=200 efS=8 | 0.7490 | 0.1910 | 105.6593 | 256.9678 |
| HNSW | M=16 efC=200 efS=16 | 0.8980 | 0.3569 | 105.6593 | 256.9678 |
| HNSW | M=16 efC=200 efS=32 | 0.9750 | 0.3405 | 105.6593 | 256.9678 |
| HNSW | M=16 efC=200 efS=64 | 0.9980 | 0.4363 | 105.6593 | 256.9678 |
| HNSW | M=16 efC=200 efS=128 | 1.0000 | 0.6672 | 105.6593 | 256.9678 |
| HNSW | M=16 efC=200 efS=256 | 1.0000 | 1.1342 | 105.6593 | 256.9678 |

### IVF (nlist / nprobe)

| family | params | recall@10 | p95_ms | memory_MB | build_s |
|---|---|---|---|---|---|
| IVFFlat | nlist=256 nprobe=1 | 1.0000 | 0.2784 | 78.5005 | 1.5256 |
| IVFFlat | nlist=256 nprobe=2 | 1.0000 | 0.3497 | 78.5005 | 1.5256 |
| IVFFlat | nlist=256 nprobe=4 | 1.0000 | 0.4032 | 78.5005 | 1.5256 |
| IVFFlat | nlist=256 nprobe=8 | 1.0000 | 0.6249 | 78.5005 | 1.5256 |
| IVFFlat | nlist=256 nprobe=16 | 1.0000 | 1.2439 | 78.5005 | 1.5256 |
| IVFFlat | nlist=256 nprobe=32 | 1.0000 | 2.2756 | 78.5005 | 1.5256 |
| IVFFlat | nlist=256 nprobe=64 | 1.0000 | 4.1602 | 78.5005 | 1.5256 |
| IVFFlat | nlist=1024 nprobe=1 | 0.7340 | 0.1129 | 78.8015 | 10.9609 |
| IVFFlat | nlist=1024 nprobe=2 | 0.9470 | 0.1971 | 78.8015 | 10.9609 |
| IVFFlat | nlist=1024 nprobe=4 | 0.9980 | 0.2107 | 78.8015 | 10.9609 |
| IVFFlat | nlist=1024 nprobe=8 | 1.0000 | 0.3487 | 78.8015 | 10.9609 |
| IVFFlat | nlist=1024 nprobe=16 | 1.0000 | 0.5666 | 78.8015 | 10.9609 |
| IVFFlat | nlist=1024 nprobe=32 | 1.0000 | 1.1555 | 78.8015 | 10.9609 |
| IVFFlat | nlist=1024 nprobe=64 | 1.0000 | 2.0513 | 78.8015 | 10.9609 |

### Compression: PQ and SQ impact

| family | params | recall@10 | p95_ms | memory_MB |
|---|---|---|---|---|
| Flat (exact) | - | 1.0000 | 33.5191 | 76.8000 |
| PQ | m=6 nbits=8 | 0.0440 | 5.8347 | 1.2984 |
| PQ | m=12 nbits=8 | 0.1210 | 9.3599 | 2.4984 |
| SQ8 | flat scan | 0.9480 | 114.3171 | 19.2008 |
| SQ4 | flat scan | 0.5170 | 234.6941 | 9.6008 |
| SQfp16 | flat scan | 0.9990 | 173.6441 | 38.4001 |
| IVFPQ | nlist=1024 nprobe=4 | 0.2520 | 0.2837 | 4.4999 |
| IVFPQ | nlist=1024 nprobe=16 | 0.2520 | 0.5125 | 4.4999 |
| IVFPQ | nlist=1024 nprobe=64 | 0.2520 | 1.1832 | 4.4999 |
| IVFSQ8 | nlist=1024 nprobe=4 | 0.9760 | 0.8412 | 21.2024 |
| IVFSQ8 | nlist=1024 nprobe=16 | 0.9780 | 3.0554 | 21.2024 |
| IVFSQ8 | nlist=1024 nprobe=64 | 0.9780 | 9.5884 | 21.2024 |

![real](faiss_recall_latency_real.png)
![synthetic](faiss_recall_latency_synthetic.png)

## Index selection guide
Measured on the synthetic set (200000 vectors; cheapest config reaching recall@10 >= 0.95):
| family | params | recall@10 | p95_ms | memory_MB |
|---|---|---|---|---|
| HNSW | M=16 efC=200 efS=32 | 0.9750 | 0.3405 | 105.6593 |
| IVFFlat | nlist=1024 nprobe=4 | 0.9980 | 0.2107 | 78.8015 |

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
