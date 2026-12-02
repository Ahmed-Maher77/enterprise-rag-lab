import faiss
import numpy as np

from raglab.exp_faiss import K, exact_gt, measure, sweep, synthetic_vectors


def test_synthetic_set_shape_and_norm():
    xb, _xq = synthetic_vectors(3000, d=32, n_clusters=20, nq=20)
    assert xb.shape == (3000, 32) and np.allclose(np.linalg.norm(xb, axis=1), 1, atol=1e-4)


def test_hnsw_recall_and_sweep_columns():
    xb, xq = synthetic_vectors(4000, d=32, n_clusters=20, nq=40)
    gt = exact_gt(xb, xq)
    rows = sweep(xb, xq, gt, "test")
    fam = {r["family"] for r in rows}
    assert {"Flat (exact)", "HNSW", "IVFFlat", "PQ", "SQ8"} <= fam
    flat = next(r for r in rows if r["family"] == "Flat (exact)")
    assert flat["recall@10"] == 1.0
    best_hnsw = max(r["recall@10"] for r in rows if r["family"] == "HNSW")
    assert best_hnsw >= 0.9
    sq8 = next(r for r in rows if r["family"] == "SQ8")
    assert sq8["memory_MB"] < flat["memory_MB"] * 0.5  # SQ8 ~ 4x smaller
    assert all(0 <= r["recall@10"] <= 1 and r["p95_ms"] >= 0 for r in rows)
    assert K == 10 and measure is not None


def test_measure_restores_omp_threads():
    orig = faiss.omp_get_max_threads()
    xb, xq = synthetic_vectors(200, d=16, n_clusters=5, nq=5)
    gt = exact_gt(xb, xq)
    flat = faiss.IndexFlatIP(16)
    flat.add(xb)
    try:
        faiss.omp_set_num_threads(2)
        measure(flat, xq, gt, {"family": "Flat"})
        assert faiss.omp_get_max_threads() == 2
    finally:
        faiss.omp_set_num_threads(orig)
