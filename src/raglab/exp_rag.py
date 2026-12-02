"""S14: RAG pipeline evaluation - baselines, metadata filters, chunk grid search, re-ranking.

Writes reports/rag_eval.md, rag_grid_search.csv/.md and updates data/baselines.json.
"""

from __future__ import annotations

import csv
import itertools
import sys
import time

from .config import DATA, REPORTS, ensure_dirs, fast_mode, md_table, read_json, write_json
from .embedders import get_embedder
from .metrics import evaluate
from .pipeline import build, split_dev_test
from .retrieval import get_reranker

BASELINES = DATA / "baselines.json"
KS = (1, 3, 5, 10)


def default_eval(embedder=None) -> dict:
    idx, qs = build(800, 100, embedder)
    return evaluate(lambda q: [c.chunk_id for c, _ in idx.search(q["question"], 10, "dense")],
                    qs, KS)


def update_baseline(embedder=None) -> dict:
    emb = embedder or get_embedder()
    m = default_eval(emb)
    cur = read_json(BASELINES) if BASELINES.exists() else {}
    cur[emb.name] = {"config": {"chunk_size": 800, "overlap": 100, "mode": "dense"},
                     "metrics": {k: round(v, 4) for k, v in m.items()}}
    write_json(BASELINES, cur)
    return cur[emb.name]


def run() -> dict:
    ensure_dirs()
    emb = get_embedder()
    idx, qs = build(800, 100, emb)
    n = len(qs)

    def ev(fn, queries=qs):
        return evaluate(fn, queries, KS)

    rows = []
    modes = {
        "dense": lambda q: idx.search(q["question"], 10, "dense"),
        "bm25": lambda q: idx.search(q["question"], 10, "bm25"),
        "hybrid (alpha=0.5)": lambda q: idx.search(q["question"], 10, "hybrid", alpha=0.5),
        "hybrid RRF": lambda q: idx.search(q["question"], 10, "rrf"),
        "dense + dept filter": lambda q: idx.search(q["question"], 10, "dense",
                                                    flt={"department": q["department"]}),
        "hybrid + dept filter": lambda q: idx.search(q["question"], 10, "hybrid", alpha=0.5,
                                                     flt={"department": q["department"]}),
    }
    for name, fn in modes.items():
        t0 = time.perf_counter()
        m = ev(lambda q, fn=fn: [c.chunk_id for c, _ in fn(q)])
        rows.append({"method": name, **m, "ms/query": 1000 * (time.perf_counter() - t0) / n})

    rr = get_reranker()
    t0 = time.perf_counter()
    m = ev(lambda q: [c.chunk_id for c, _ in rr.rerank(
        q["question"], idx.search(q["question"], 30, "hybrid", alpha=0.5), 10)])
    rows.append({"method": f"hybrid top30 -> rerank ({rr.name})", **m,
                 "ms/query": 1000 * (time.perf_counter() - t0) / n})

    # ---- chunk size / overlap grid search (dense and hybrid), dev-agnostic: all queries
    # modest grid (6 builds) so the real-embedder run stays tractable on a shared CPU
    sizes = [400, 800] if fast_mode() else [400, 800, 1200]
    overlaps = [0, 100]
    grid = []
    for size, ov in itertools.product(sizes, overlaps):
        if ov >= size:
            continue
        gi, gq = build(size, ov, emb)
        md = evaluate(lambda q, gi=gi: [c.chunk_id for c, _ in gi.search(q["question"], 10, "dense")],
                      gq, KS)
        mh = evaluate(lambda q, gi=gi: [c.chunk_id for c, _ in gi.search(q["question"], 10, "hybrid")],
                      gq, KS)
        grid.append({"embedder": emb.name, "chunk_size": size, "overlap": ov,
                     "n_chunks": len(gi.chunks), "avg_relevant_chunks/query":
                     sum(len(q["relevant_chunk_ids"]) for q in gq) / len(gq),
                     "dense_recall@5": md["recall@5"], "dense_mrr": md["mrr"],
                     "hybrid_recall@5": mh["recall@5"], "hybrid_mrr": mh["mrr"]})
    with open(REPORTS / "rag_grid_search.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(grid[0]))
        w.writeheader()
        w.writerows(grid)
    best = max(grid, key=lambda r: (r["hybrid_recall@5"], r["hybrid_mrr"]))

    dev, test = split_dev_test(qs)
    base = update_baseline(emb)

    (REPORTS / "rag_eval.md").write_text(
        f"# RAG pipeline evaluation\n\n- Embedder: **{emb.name}** (dim {emb.dim})\n"
        f"- Corpus: {len(idx.chunks)} chunks (800 chars / 100 overlap) from "
        f"{len({c.doc_id for c in idx.chunks})} documents; {n} labeled queries "
        f"({len(dev)} dev / {len(test)} held-out; see docs/corpus.md)\n"
        f"- Recall@k = 1 if any relevant chunk is in the top k (each query has >=1 answer "
        f"chunk); MRR over the first relevant chunk.\n\n## Methods\n\n" + md_table(rows) +
        "\n*Dept filter rows use the query's true department as an oracle metadata filter "
        "(an upper bound for what routing/filters can give).*\n\n## Chunk size / overlap grid\n\n"
        + md_table(grid) + f"\nBest hybrid config by recall@5 then MRR: size={best['chunk_size']}, "
        f"overlap={best['overlap']}.\n\n## Stored regression baseline\n\n"
        f"`data/baselines.json` entry for {emb.name}: " +
        ", ".join(f"{k}={v}" for k, v in base["metrics"].items()) + "\n", encoding="utf-8")
    return {"methods": rows, "grid": grid, "best": best}


if __name__ == "__main__":
    if "--baseline-only" in sys.argv:
        print(update_baseline())
    else:
        run()
