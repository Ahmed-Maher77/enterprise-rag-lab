"""S17: FAISS index tuning on (a) the real corpus embeddings and (b) a synthetic vector set.

Reports: reports/faiss_tuning.md, faiss_real_corpus.csv, faiss_synthetic.csv,
faiss_recall_latency_real.png, faiss_recall_latency_synthetic.png.
Recall@10 is measured against exact (IndexFlatIP) neighbours; p95 latency is per single query,
single-threaded. Memory is the size of the serialised index.
"""

from __future__ import annotations

import csv
import time

import faiss
import numpy as np

from .chunking import chunk_docs
from .config import REPORTS, ensure_dirs, fast_mode, md_table
from .embedders import get_embedder
from .pipeline import corpus
from .queries import load_queries

K = 10


def mem_bytes(index) -> int:
    return int(faiss.serialize_index(index).size)


def exact_gt(xb, xq):
    flat = faiss.IndexFlatIP(xb.shape[1])
    flat.add(xb)
    return flat.search(xq, K)[1]


def measure(index, xq, gt, label: dict) -> dict:
    prev_threads = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        index.search(xq[:5], K)  # warm-up
        lat = []
        found = np.empty_like(gt)
        for i in range(len(xq)):
            t0 = time.perf_counter()
            found[i] = index.search(xq[i:i + 1], K)[1][0]
            lat.append((time.perf_counter() - t0) * 1000)
        rec = np.mean([len(set(found[i]) & set(gt[i])) / K for i in range(len(xq))])
    finally:
        faiss.omp_set_num_threads(prev_threads)
    return {**label, "recall@10": float(rec), "p95_ms": float(np.percentile(lat, 95)),
            "mean_ms": float(np.mean(lat)), "memory_MB": mem_bytes(index) / 1e6}


def sweep(xb, xq, gt, tag: str) -> list[dict]:
    n, d = xb.shape
    ip = faiss.METRIC_INNER_PRODUCT
    rows: list[dict] = []
    ef_search = [8, 16, 32, 64, 128, 256]
    big = n >= 100_000

    # ---- exact reference
    flat = faiss.IndexFlatIP(d)
    flat.add(xb)
    rows.append(measure(flat, xq, gt, {"family": "Flat (exact)", "params": "-"}))

    # ---- HNSW baseline + sweeps of M, efConstruction, efSearch
    configs = [(16, 100)]  # baseline
    configs += [(m, 100) for m in ((8, 32) if big else (4, 8, 32, 64))]
    configs += [(16, e) for e in ((40, 200) if big else (20, 40, 200, 400))]
    for M, efc in configs:
        t0 = time.perf_counter()
        h = faiss.IndexHNSWFlat(d, M, ip)
        h.hnsw.efConstruction = efc
        h.add(xb)
        build = time.perf_counter() - t0
        for efs in ef_search:
            h.hnsw.efSearch = efs
            r = measure(h, xq, gt, {"family": "HNSW", "params": f"M={M} efC={efc} efS={efs}",
                                    "baseline": (M, efc) == (16, 100) and efs == 64})
            r["build_s"] = build
            rows.append(r)

    # ---- IVF nlist / nprobe
    for nlist in ((256, 1024) if big else (8, 16, 32, 64)):
        q = faiss.IndexFlatIP(d)
        ivf = faiss.IndexIVFFlat(q, d, nlist, ip)
        t0 = time.perf_counter()
        ivf.train(xb)
        ivf.add(xb)
        build = time.perf_counter() - t0
        for nprobe in [1, 2, 4, 8, 16, 32, 64]:
            if nprobe > nlist:
                continue
            ivf.nprobe = nprobe
            r = measure(ivf, xq, gt, {"family": "IVFFlat", "params": f"nlist={nlist} nprobe={nprobe}"})
            r["build_s"] = build
            rows.append(r)

    # ---- compression: PQ and SQ (flat scan) and IVF+PQ / IVF+SQ
    for m in (d // 16, d // 8):
        pq = faiss.IndexPQ(d, m, 8, ip)
        pq.train(xb)
        pq.add(xb)
        rows.append(measure(pq, xq, gt, {"family": "PQ", "params": f"m={m} nbits=8"}))
    for name, qt in (("SQ8", faiss.ScalarQuantizer.QT_8bit), ("SQ4", faiss.ScalarQuantizer.QT_4bit),
                     ("SQfp16", faiss.ScalarQuantizer.QT_fp16)):
        sq = faiss.IndexScalarQuantizer(d, qt, ip)
        sq.train(xb)
        sq.add(xb)
        rows.append(measure(sq, xq, gt, {"family": name, "params": "flat scan"}))
    nlist = 1024 if big else 32
    for kind in ("PQ", "SQ8"):
        q = faiss.IndexFlatIP(d)
        if kind == "PQ":
            idx = faiss.IndexIVFPQ(q, d, nlist, d // 8, 8, ip)
        else:
            idx = faiss.IndexIVFScalarQuantizer(q, d, nlist, faiss.ScalarQuantizer.QT_8bit, ip)
        idx.train(xb)
        idx.add(xb)
        for nprobe in (4, 16, 64):
            idx.nprobe = min(nprobe, nlist)
            rows.append(measure(idx, xq, gt, {"family": f"IVF{kind}",
                                              "params": f"nlist={nlist} nprobe={idx.nprobe}"}))
    for r in rows:
        r["dataset"] = tag
        r["n_vectors"] = n
        r["dim"] = d
    return rows


def real_vectors(emb):
    chunks = chunk_docs(corpus(), 250, 0)
    emb.fit([c.text for c in chunks])
    xb = emb.encode([c.text for c in chunks])
    qs = [q["question"] for q in load_queries()]
    rng = np.random.default_rng(0)
    sents = [s.strip() for c in chunks for s in c.text.split(". ") if 30 < len(s) < 200]
    qs += [sents[i] for i in rng.choice(len(sents), min(300, len(sents)), replace=False)]
    return np.ascontiguousarray(xb), np.ascontiguousarray(emb.encode(qs))


def synthetic_vectors(n: int, d: int = 96, n_clusters: int = 500, nq: int = 500, seed: int = 0):
    """Clustered gaussian vectors (L2-normalised) so IVF/HNSW behave like on real embeddings."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_clusters, d)).astype("float32")
    assign = rng.integers(0, n_clusters, size=n)
    xb = centers[assign] + 0.6 * rng.normal(size=(n, d)).astype("float32")
    qa = rng.integers(0, n_clusters, size=nq)
    xq = centers[qa] + 0.6 * rng.normal(size=(nq, d)).astype("float32")
    for x in (xb, xq):
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(xb), np.ascontiguousarray(xq)


def plot(rows, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    fams = {}
    for r in rows:
        if r["family"] in ("HNSW", "IVFFlat"):
            key = r["family"] + " " + r["params"].split(" efS")[0].split(" nprobe")[0]
            fams.setdefault(key, []).append(r)
        else:
            fams.setdefault(r["family"], []).append(r)
    for key, rs in fams.items():
        rs = sorted(rs, key=lambda r: r["p95_ms"])
        ax.plot([r["p95_ms"] for r in rs], [r["recall@10"] for r in rs],
                marker="o", ms=3, lw=1 if len(rs) > 1 else 0, label=key)
    ax.set_xscale("log")
    ax.set_xlabel("p95 latency per query (ms, single thread)")
    ax.set_ylabel("recall@10 vs exact")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=5, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _write_csv(rows, path):
    cols = ["dataset", "n_vectors", "dim", "family", "params", "recall@10", "p95_ms", "mean_ms",
            "memory_MB", "build_s", "baseline"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _best_at(rows, family, target=0.95):
    c = [r for r in rows if r["family"] == family and r["recall@10"] >= target]
    return min(c, key=lambda r: r["p95_ms"]) if c else None


def run() -> dict:
    ensure_dirs()
    emb = get_embedder()
    xb, xq = real_vectors(emb)
    gt = exact_gt(xb, xq)
    real = sweep(xb, xq, gt, f"real corpus ({emb.name})")
    n_syn = 20_000 if fast_mode() else 200_000
    n_syn_queries = 100 if fast_mode() else 500
    sb, sq = synthetic_vectors(n_syn, nq=n_syn_queries)
    syn = sweep(sb, sq, exact_gt(sb, sq), f"synthetic {n_syn}")

    _write_csv(real, REPORTS / "faiss_real_corpus.csv")
    _write_csv(syn, REPORTS / "faiss_synthetic.csv")
    plot(real, f"Recall vs latency - real corpus ({len(xb)} vectors, {emb.name})",
         REPORTS / "faiss_recall_latency_real.png")
    plot(syn, f"Recall vs latency - synthetic ({n_syn} vectors)",
         REPORTS / "faiss_recall_latency_synthetic.png")

    def view(rows, fams):
        return [r for r in rows if r["family"] in fams]

    cols = ["family", "params", "recall@10", "p95_ms", "memory_MB"]
    md = ["# FAISS index tuning\n",
          (f"- Real corpus: {len(xb)} vectors x {xb.shape[1]} dims from **{emb.name}** (250-char chunks "
           f"of the Python reference corpus), {len(xq)} queries (63 labeled questions + sampled "
           f"corpus sentences). Real corpus is small, so absolute latencies are tiny.\n"
          f"- Synthetic: {n_syn} clustered unit vectors x 96 dims, {n_syn_queries} queries.\n"
           f"- recall@10 is vs exact search; latency = p95 of single-query calls, 1 thread; "
           f"memory = serialised index size.\n")]
    for rows, name in ((real, "Real corpus"), (syn, "Synthetic")):
        base = next(r for r in rows if r.get("baseline"))
        md.append(f"\n## {name}\n\n### HNSW baseline (M=16, efC=100, efSearch=64)\n\n"
                  + md_table([base], cols))
        md.append("\n### HNSW sweeps (M, efConstruction, efSearch)\n\n"
                  + md_table(view(rows, {"HNSW"}), cols + ["build_s"]))
        md.append("\n### IVF (nlist / nprobe)\n\n" + md_table(view(rows, {"IVFFlat"}),
                                                              cols + ["build_s"]))
        md.append("\n### Compression: PQ and SQ impact\n\n"
                  + md_table(view(rows, {"Flat (exact)", "PQ", "SQ8", "SQ4", "SQfp16", "IVFPQ",
                                          "IVFSQ8"}), cols))
    md.append("\n![real](faiss_recall_latency_real.png)\n![synthetic](faiss_recall_latency_synthetic.png)\n")

    # ---- selection guide: numbers pulled from the measured synthetic sweep
    h = _best_at(syn, "HNSW")
    i = _best_at(syn, "IVFFlat")
    ip_ = _best_at(syn, "IVFPQ")
    flat_mem = next(r for r in syn if r["family"] == "Flat (exact)")["memory_MB"]
    guide = ["\n## Index selection guide\n"]
    guide.append(f"Measured on the synthetic set ({n_syn} vectors; cheapest config reaching "
                 f"recall@10 >= 0.95):\n")
    guide.append(md_table([r for r in (h, i, ip_) if r], cols))
    guide.append(f"\nFlat float32 memory for reference: {flat_mem:.1f} MB.\n")
    guide.append("""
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
""")
    (REPORTS / "faiss_tuning.md").write_text("".join(md) + "".join(guide), encoding="utf-8")
    return {"real": real, "syn": syn}


if __name__ == "__main__":
    run()
