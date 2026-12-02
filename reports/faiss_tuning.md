# FAISS index tuning
- Real corpus: 1992 vectors x 128 dims from **tfidf-svd-128** (250-char chunks of the Python reference corpus), 363 queries (63 labeled questions + sampled corpus sentences). Real corpus is small, so absolute latencies are tiny.
- Synthetic: 20000 clustered unit vectors x 96 dims, 500 queries.
- recall@10 is vs exact search; latency = p95 of single-query calls, 1 thread; memory = serialised index size.

## Real corpus

### HNSW baseline (M=16, efC=100, efSearch=64)

| family | params | recall@10 | p95_ms | memory_MB |
|---|---|---|---|---|
| HNSW | M=16 efC=100 efS=64 | 0.9989 | 0.2614 | 1.3068 |

### HNSW sweeps (M, efConstruction, efSearch)

| family | params | recall@10 | p95_ms | memory_MB | build_s |
|---|---|---|---|---|---|
| HNSW | M=16 efC=100 efS=8 | 0.9471 | 0.0863 | 1.3068 | 0.4259 |
| HNSW | M=16 efC=100 efS=16 | 0.9854 | 0.0869 | 1.3068 | 0.4259 |
| HNSW | M=16 efC=100 efS=32 | 0.9967 | 0.1234 | 1.3068 | 0.4259 |
| HNSW | M=16 efC=100 efS=64 | 0.9989 | 0.2614 | 1.3068 | 0.4259 |
| HNSW | M=16 efC=100 efS=128 | 0.9992 | 0.5220 | 1.3068 | 0.4259 |
| HNSW | M=16 efC=100 efS=256 | 0.9992 | 1.0922 | 1.3068 | 0.4259 |
| HNSW | M=4 efC=100 efS=8 | 0.8039 | 0.0708 | 1.1184 | 0.3673 |
| HNSW | M=4 efC=100 efS=16 | 0.9011 | 0.0960 | 1.1184 | 0.3673 |
| HNSW | M=4 efC=100 efS=32 | 0.9529 | 0.1248 | 1.1184 | 0.3673 |
| HNSW | M=4 efC=100 efS=64 | 0.9846 | 0.1869 | 1.1184 | 0.3673 |
| HNSW | M=4 efC=100 efS=128 | 0.9939 | 0.3470 | 1.1184 | 0.3673 |
| HNSW | M=4 efC=100 efS=256 | 0.9978 | 0.8818 | 1.1184 | 0.3673 |
| HNSW | M=8 efC=100 efS=8 | 0.9204 | 0.0841 | 1.1808 | 0.4243 |
| HNSW | M=8 efC=100 efS=16 | 0.9730 | 0.0835 | 1.1808 | 0.4243 |
| HNSW | M=8 efC=100 efS=32 | 0.9926 | 0.1458 | 1.1808 | 0.4243 |
| HNSW | M=8 efC=100 efS=64 | 0.9978 | 0.2474 | 1.1808 | 0.4243 |
| HNSW | M=8 efC=100 efS=128 | 0.9992 | 0.5316 | 1.1808 | 0.4243 |
| HNSW | M=8 efC=100 efS=256 | 0.9992 | 1.1424 | 1.1808 | 0.4243 |
| HNSW | M=32 efC=100 efS=8 | 0.9603 | 0.0961 | 1.5613 | 0.4823 |
| HNSW | M=32 efC=100 efS=16 | 0.9890 | 0.1294 | 1.5613 | 0.4823 |
| HNSW | M=32 efC=100 efS=32 | 0.9986 | 0.1921 | 1.5613 | 0.4823 |
| HNSW | M=32 efC=100 efS=64 | 0.9997 | 0.3184 | 1.5613 | 0.4823 |
| HNSW | M=32 efC=100 efS=128 | 0.9994 | 0.6347 | 1.5613 | 0.4823 |
| HNSW | M=32 efC=100 efS=256 | 0.9997 | 1.1773 | 1.5613 | 0.4823 |
| HNSW | M=64 efC=100 efS=8 | 0.9904 | 0.1516 | 2.0721 | 0.8092 |
| HNSW | M=64 efC=100 efS=16 | 0.9972 | 0.2187 | 2.0721 | 0.8092 |
| HNSW | M=64 efC=100 efS=32 | 0.9989 | 0.3107 | 2.0721 | 0.8092 |
| HNSW | M=64 efC=100 efS=64 | 0.9994 | 0.4849 | 2.0721 | 0.8092 |
| HNSW | M=64 efC=100 efS=128 | 0.9994 | 0.7844 | 2.0721 | 0.8092 |
| HNSW | M=64 efC=100 efS=256 | 0.9994 | 1.3120 | 2.0721 | 0.8092 |
| HNSW | M=16 efC=20 efS=8 | 0.9267 | 0.0917 | 1.3068 | 0.1793 |
| HNSW | M=16 efC=20 efS=16 | 0.9645 | 0.0886 | 1.3068 | 0.1793 |
| HNSW | M=16 efC=20 efS=32 | 0.9884 | 0.1549 | 1.3068 | 0.1793 |
| HNSW | M=16 efC=20 efS=64 | 0.9975 | 0.2420 | 1.3068 | 0.1793 |
| HNSW | M=16 efC=20 efS=128 | 0.9992 | 0.4919 | 1.3068 | 0.1793 |
| HNSW | M=16 efC=20 efS=256 | 0.9994 | 0.9271 | 1.3068 | 0.1793 |
| HNSW | M=16 efC=40 efS=8 | 0.9444 | 0.0738 | 1.3068 | 0.1865 |
| HNSW | M=16 efC=40 efS=16 | 0.9813 | 0.0901 | 1.3068 | 0.1865 |
| HNSW | M=16 efC=40 efS=32 | 0.9934 | 0.1189 | 1.3068 | 0.1865 |
| HNSW | M=16 efC=40 efS=64 | 0.9989 | 0.2011 | 1.3068 | 0.1865 |
| HNSW | M=16 efC=40 efS=128 | 0.9992 | 0.4388 | 1.3068 | 0.1865 |
| HNSW | M=16 efC=40 efS=256 | 0.9992 | 0.8565 | 1.3068 | 0.1865 |
| HNSW | M=16 efC=200 efS=8 | 0.9468 | 0.1073 | 1.3068 | 0.6128 |
| HNSW | M=16 efC=200 efS=16 | 0.9860 | 0.1114 | 1.3068 | 0.6128 |
| HNSW | M=16 efC=200 efS=32 | 0.9961 | 0.1921 | 1.3068 | 0.6128 |
| HNSW | M=16 efC=200 efS=64 | 0.9989 | 0.3587 | 1.3068 | 0.6128 |
| HNSW | M=16 efC=200 efS=128 | 0.9992 | 0.5708 | 1.3068 | 0.6128 |
| HNSW | M=16 efC=200 efS=256 | 0.9992 | 1.1897 | 1.3068 | 0.6128 |
| HNSW | M=16 efC=400 efS=8 | 0.9452 | 0.0575 | 1.3068 | 1.0572 |
| HNSW | M=16 efC=400 efS=16 | 0.9871 | 0.0702 | 1.3068 | 1.0572 |
| HNSW | M=16 efC=400 efS=32 | 0.9967 | 0.1409 | 1.3068 | 1.0572 |
| HNSW | M=16 efC=400 efS=64 | 0.9994 | 0.2511 | 1.3068 | 1.0572 |
| HNSW | M=16 efC=400 efS=128 | 0.9997 | 0.4820 | 1.3068 | 1.0572 |
| HNSW | M=16 efC=400 efS=256 | 0.9997 | 0.9945 | 1.3068 | 1.0572 |

### IVF (nlist / nprobe)

| family | params | recall@10 | p95_ms | memory_MB | build_s |
|---|---|---|---|---|---|
| IVFFlat | nlist=8 nprobe=1 | 0.6689 | 0.0704 | 1.0401 | 0.0185 |
| IVFFlat | nlist=8 nprobe=2 | 0.8275 | 0.1171 | 1.0401 | 0.0185 |
| IVFFlat | nlist=8 nprobe=4 | 0.9386 | 0.1903 | 1.0401 | 0.0185 |
| IVFFlat | nlist=8 nprobe=8 | 1.0000 | 0.2773 | 1.0401 | 0.0185 |
| IVFFlat | nlist=16 nprobe=1 | 0.6383 | 0.0610 | 1.0443 | 0.0163 |
| IVFFlat | nlist=16 nprobe=2 | 0.7904 | 0.0849 | 1.0443 | 0.0163 |
| IVFFlat | nlist=16 nprobe=4 | 0.8997 | 0.1248 | 1.0443 | 0.0163 |
| IVFFlat | nlist=16 nprobe=8 | 0.9664 | 0.1822 | 1.0443 | 0.0163 |
| IVFFlat | nlist=16 nprobe=16 | 0.9997 | 0.2882 | 1.0443 | 0.0163 |
| IVFFlat | nlist=32 nprobe=1 | 0.6129 | 0.0442 | 1.0526 | 0.0256 |
| IVFFlat | nlist=32 nprobe=2 | 0.7565 | 0.0549 | 1.0526 | 0.0256 |
| IVFFlat | nlist=32 nprobe=4 | 0.8601 | 0.0871 | 1.0526 | 0.0256 |
| IVFFlat | nlist=32 nprobe=8 | 0.9331 | 0.1227 | 1.0526 | 0.0256 |
| IVFFlat | nlist=32 nprobe=16 | 0.9793 | 0.1759 | 1.0526 | 0.0256 |
| IVFFlat | nlist=32 nprobe=32 | 0.9997 | 0.2663 | 1.0526 | 0.0256 |
| IVFFlat | nlist=64 nprobe=1 | 0.5923 | 0.0544 | 1.0693 | 0.0238 |
| IVFFlat | nlist=64 nprobe=2 | 0.7303 | 0.0611 | 1.0693 | 0.0238 |
| IVFFlat | nlist=64 nprobe=4 | 0.8482 | 0.0765 | 1.0693 | 0.0238 |
| IVFFlat | nlist=64 nprobe=8 | 0.9179 | 0.0946 | 1.0693 | 0.0238 |
| IVFFlat | nlist=64 nprobe=16 | 0.9631 | 0.1314 | 1.0693 | 0.0238 |
| IVFFlat | nlist=64 nprobe=32 | 0.9876 | 0.1809 | 1.0693 | 0.0238 |
| IVFFlat | nlist=64 nprobe=64 | 0.9997 | 0.3030 | 1.0693 | 0.0238 |

### Compression: PQ and SQ impact

| family | params | recall@10 | p95_ms | memory_MB |
|---|---|---|---|---|
| Flat (exact) | - | 1.0000 | 0.2661 | 1.0199 |
| PQ | m=8 nbits=8 | 0.7124 | 0.2210 | 0.1471 |
| PQ | m=16 nbits=8 | 0.7992 | 0.2114 | 0.1630 |
| SQ8 | flat scan | 0.9953 | 1.4975 | 0.2561 |
| SQ4 | flat scan | 0.9435 | 3.0687 | 0.1286 |
| SQfp16 | flat scan | 0.9997 | 1.1804 | 0.5100 |
| IVFPQ | nlist=32 nprobe=4 | 0.7375 | 0.0626 | 0.1957 |
| IVFPQ | nlist=32 nprobe=16 | 0.7882 | 0.0905 | 0.1957 |
| IVFPQ | nlist=32 nprobe=32 | 0.7920 | 0.1117 | 0.1957 |
| IVFSQ8 | nlist=32 nprobe=4 | 0.8587 | 0.1190 | 0.2888 |
| IVFSQ8 | nlist=32 nprobe=16 | 0.9752 | 0.3248 | 0.2888 |
| IVFSQ8 | nlist=32 nprobe=32 | 0.9950 | 0.6544 | 0.2888 |

## Synthetic

### HNSW baseline (M=16, efC=100, efSearch=64)

| family | params | recall@10 | p95_ms | memory_MB |
|---|---|---|---|---|
| HNSW | M=16 efC=100 efS=64 | 1.0000 | 0.1287 | 10.5638 |

### HNSW sweeps (M, efConstruction, efSearch)

| family | params | recall@10 | p95_ms | memory_MB | build_s |
|---|---|---|---|---|---|
| HNSW | M=16 efC=100 efS=8 | 0.9492 | 0.0431 | 10.5638 | 3.1524 |
| HNSW | M=16 efC=100 efS=16 | 0.9942 | 0.0636 | 10.5638 | 3.1524 |
| HNSW | M=16 efC=100 efS=32 | 1.0000 | 0.0816 | 10.5638 | 3.1524 |
| HNSW | M=16 efC=100 efS=64 | 1.0000 | 0.1287 | 10.5638 | 3.1524 |
| HNSW | M=16 efC=100 efS=128 | 1.0000 | 0.3608 | 10.5638 | 3.1524 |
| HNSW | M=16 efC=100 efS=256 | 1.0000 | 0.6542 | 10.5638 | 3.1524 |
| HNSW | M=4 efC=100 efS=8 | 0.6512 | 0.0337 | 8.6673 | 1.7434 |
| HNSW | M=4 efC=100 efS=16 | 0.8220 | 0.0440 | 8.6673 | 1.7434 |
| HNSW | M=4 efC=100 efS=32 | 0.9322 | 0.0558 | 8.6673 | 1.7434 |
| HNSW | M=4 efC=100 efS=64 | 0.9894 | 0.0957 | 8.6673 | 1.7434 |
| HNSW | M=4 efC=100 efS=128 | 0.9942 | 0.1777 | 8.6673 | 1.7434 |
| HNSW | M=4 efC=100 efS=256 | 0.9946 | 0.3842 | 8.6673 | 1.7434 |
| HNSW | M=8 efC=100 efS=8 | 0.9212 | 0.0399 | 9.2926 | 2.3957 |
| HNSW | M=8 efC=100 efS=16 | 0.9846 | 0.0532 | 9.2926 | 2.3957 |
| HNSW | M=8 efC=100 efS=32 | 0.9994 | 0.0676 | 9.2926 | 2.3957 |
| HNSW | M=8 efC=100 efS=64 | 0.9996 | 0.1153 | 9.2926 | 2.3957 |
| HNSW | M=8 efC=100 efS=128 | 0.9996 | 0.2293 | 9.2926 | 2.3957 |
| HNSW | M=8 efC=100 efS=256 | 0.9998 | 0.4998 | 9.2926 | 2.3957 |
| HNSW | M=32 efC=100 efS=8 | 0.9652 | 0.0375 | 13.1225 | 3.6259 |
| HNSW | M=32 efC=100 efS=16 | 0.9976 | 0.0659 | 13.1225 | 3.6259 |
| HNSW | M=32 efC=100 efS=32 | 1.0000 | 0.1093 | 13.1225 | 3.6259 |
| HNSW | M=32 efC=100 efS=64 | 1.0000 | 0.2032 | 13.1225 | 3.6259 |
| HNSW | M=32 efC=100 efS=128 | 1.0000 | 0.3637 | 13.1225 | 3.6259 |
| HNSW | M=32 efC=100 efS=256 | 1.0000 | 0.7457 | 13.1225 | 3.6259 |
| HNSW | M=64 efC=100 efS=8 | 0.9996 | 0.1309 | 18.2432 | 5.9385 |
| HNSW | M=64 efC=100 efS=16 | 1.0000 | 0.2467 | 18.2432 | 5.9385 |
| HNSW | M=64 efC=100 efS=32 | 1.0000 | 0.2242 | 18.2432 | 5.9385 |
| HNSW | M=64 efC=100 efS=64 | 1.0000 | 0.5504 | 18.2432 | 5.9385 |
| HNSW | M=64 efC=100 efS=128 | 1.0000 | 0.6377 | 18.2432 | 5.9385 |
| HNSW | M=64 efC=100 efS=256 | 1.0000 | 1.1680 | 18.2432 | 5.9385 |
| HNSW | M=16 efC=20 efS=8 | 0.8424 | 0.0357 | 10.5638 | 0.8254 |
| HNSW | M=16 efC=20 efS=16 | 0.9068 | 0.0517 | 10.5638 | 0.8254 |
| HNSW | M=16 efC=20 efS=32 | 0.9684 | 0.0759 | 10.5638 | 0.8254 |
| HNSW | M=16 efC=20 efS=64 | 0.9862 | 0.1539 | 10.5638 | 0.8254 |
| HNSW | M=16 efC=20 efS=128 | 0.9886 | 0.2730 | 10.5638 | 0.8254 |
| HNSW | M=16 efC=20 efS=256 | 0.9914 | 0.5889 | 10.5638 | 0.8254 |
| HNSW | M=16 efC=40 efS=8 | 0.9476 | 0.0399 | 10.5638 | 1.1477 |
| HNSW | M=16 efC=40 efS=16 | 0.9904 | 0.0495 | 10.5638 | 1.1477 |
| HNSW | M=16 efC=40 efS=32 | 1.0000 | 0.0535 | 10.5638 | 1.1477 |
| HNSW | M=16 efC=40 efS=64 | 1.0000 | 0.1045 | 10.5638 | 1.1477 |
| HNSW | M=16 efC=40 efS=128 | 1.0000 | 0.2388 | 10.5638 | 1.1477 |
| HNSW | M=16 efC=40 efS=256 | 1.0000 | 0.6126 | 10.5638 | 1.1477 |
| HNSW | M=16 efC=200 efS=8 | 0.9394 | 0.0566 | 10.5638 | 6.7239 |
| HNSW | M=16 efC=200 efS=16 | 0.9928 | 0.0533 | 10.5638 | 6.7239 |
| HNSW | M=16 efC=200 efS=32 | 0.9998 | 0.1187 | 10.5638 | 6.7239 |
| HNSW | M=16 efC=200 efS=64 | 0.9998 | 0.1891 | 10.5638 | 6.7239 |
| HNSW | M=16 efC=200 efS=128 | 1.0000 | 0.3043 | 10.5638 | 6.7239 |
| HNSW | M=16 efC=200 efS=256 | 1.0000 | 1.1851 | 10.5638 | 6.7239 |
| HNSW | M=16 efC=400 efS=8 | 0.9322 | 0.0365 | 10.5638 | 10.5326 |
| HNSW | M=16 efC=400 efS=16 | 0.9910 | 0.0482 | 10.5638 | 10.5326 |
| HNSW | M=16 efC=400 efS=32 | 0.9998 | 0.0910 | 10.5638 | 10.5326 |
| HNSW | M=16 efC=400 efS=64 | 0.9998 | 0.2520 | 10.5638 | 10.5326 |
| HNSW | M=16 efC=400 efS=128 | 0.9998 | 0.3111 | 10.5638 | 10.5326 |
| HNSW | M=16 efC=400 efS=256 | 1.0000 | 0.6839 | 10.5638 | 10.5326 |

### IVF (nlist / nprobe)

| family | params | recall@10 | p95_ms | memory_MB | build_s |
|---|---|---|---|---|---|
| IVFFlat | nlist=8 nprobe=1 | 0.7242 | 0.1156 | 7.8433 | 0.0188 |
| IVFFlat | nlist=8 nprobe=2 | 0.8660 | 0.1737 | 7.8433 | 0.0188 |
| IVFFlat | nlist=8 nprobe=4 | 0.9702 | 0.5535 | 7.8433 | 0.0188 |
| IVFFlat | nlist=8 nprobe=8 | 1.0000 | 0.6072 | 7.8433 | 0.0188 |
| IVFFlat | nlist=16 nprobe=1 | 0.7472 | 0.0653 | 7.8464 | 0.0275 |
| IVFFlat | nlist=16 nprobe=2 | 0.8744 | 0.1451 | 7.8464 | 0.0275 |
| IVFFlat | nlist=16 nprobe=4 | 0.9590 | 0.2267 | 7.8464 | 0.0275 |
| IVFFlat | nlist=16 nprobe=8 | 0.9960 | 0.3892 | 7.8464 | 0.0275 |
| IVFFlat | nlist=16 nprobe=16 | 1.0000 | 0.6430 | 7.8464 | 0.0275 |
| IVFFlat | nlist=32 nprobe=1 | 0.8710 | 0.0349 | 7.8527 | 0.0393 |
| IVFFlat | nlist=32 nprobe=2 | 0.9308 | 0.1284 | 7.8527 | 0.0393 |
| IVFFlat | nlist=32 nprobe=4 | 0.9758 | 0.1921 | 7.8527 | 0.0393 |
| IVFFlat | nlist=32 nprobe=8 | 0.9916 | 0.2982 | 7.8527 | 0.0393 |
| IVFFlat | nlist=32 nprobe=16 | 0.9990 | 0.4849 | 7.8527 | 0.0393 |
| IVFFlat | nlist=32 nprobe=32 | 1.0000 | 1.0149 | 7.8527 | 0.0393 |
| IVFFlat | nlist=64 nprobe=1 | 0.9570 | 0.0368 | 7.8652 | 0.0734 |
| IVFFlat | nlist=64 nprobe=2 | 0.9792 | 0.0450 | 7.8652 | 0.0734 |
| IVFFlat | nlist=64 nprobe=4 | 0.9902 | 0.0589 | 7.8652 | 0.0734 |
| IVFFlat | nlist=64 nprobe=8 | 0.9970 | 0.0993 | 7.8652 | 0.0734 |
| IVFFlat | nlist=64 nprobe=16 | 0.9994 | 0.2000 | 7.8652 | 0.0734 |
| IVFFlat | nlist=64 nprobe=32 | 1.0000 | 0.2794 | 7.8652 | 0.0734 |
| IVFFlat | nlist=64 nprobe=64 | 1.0000 | 0.7611 | 7.8652 | 0.0734 |

### Compression: PQ and SQ impact

| family | params | recall@10 | p95_ms | memory_MB |
|---|---|---|---|---|
| Flat (exact) | - | 1.0000 | 0.6550 | 7.6800 |
| PQ | m=6 nbits=8 | 0.3248 | 0.2642 | 0.2184 |
| PQ | m=12 nbits=8 | 0.4638 | 0.6758 | 0.3384 |
| SQ8 | flat scan | 0.9822 | 6.5881 | 1.9208 |
| SQ4 | flat scan | 0.7604 | 10.6037 | 0.9608 |
| SQfp16 | flat scan | 0.9996 | 9.1549 | 3.8401 |
| IVFPQ | nlist=32 nprobe=4 | 0.4034 | 0.4770 | 0.5110 |
| IVFPQ | nlist=32 nprobe=16 | 0.4046 | 1.4116 | 0.5110 |
| IVFPQ | nlist=32 nprobe=32 | 0.4046 | 3.3348 | 0.5110 |
| IVFSQ8 | nlist=32 nprobe=4 | 0.9566 | 2.6175 | 2.0935 |
| IVFSQ8 | nlist=32 nprobe=16 | 0.9776 | 10.6521 | 2.0935 |
| IVFSQ8 | nlist=32 nprobe=32 | 0.9784 | 17.1056 | 2.0935 |

![real](faiss_recall_latency_real.png)
![synthetic](faiss_recall_latency_synthetic.png)

## Index selection guide
Measured on the synthetic set (20000 vectors; cheapest config reaching recall@10 >= 0.95):
| family | params | recall@10 | p95_ms | memory_MB |
|---|---|---|---|---|
| HNSW | M=32 efC=100 efS=8 | 0.9652 | 0.0375 | 13.1225 |
| IVFFlat | nlist=64 nprobe=1 | 0.9570 | 0.0368 | 7.8652 |

Flat float32 memory for reference: 7.7 MB.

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
