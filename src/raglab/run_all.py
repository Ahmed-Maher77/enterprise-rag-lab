"""One entry point: ``python -m raglab.run_all`` regenerates every report in reports/.

Env: RAGLAB_EMBEDDER=minilm|tfidf|auto, RAGLAB_FAST=1 for small sweeps.
"""

from __future__ import annotations

import os
import time

from .config import REPORTS, ensure_dirs
from .embedders import get_embedder


def main() -> None:
    ensure_dirs()
    os.environ.setdefault("UNSTRUCTURED_DISABLE_NOTICE", "1")
    from . import exp_faiss, exp_governance, exp_optimize, exp_rag, exp_ragas, queries
    from .parsing import experiment as exp_parsing

    emb = get_embedder()
    print(f"[run_all] embedder: {emb.name}")
    queries_path = queries.QUERIES_PATH
    queries.write_json(queries_path, queries.build_queries())
    steps = [("S15 parsing", exp_parsing.run), ("S14 RAG eval", exp_rag.run),
             ("S14 RAGAS (stub)", exp_ragas.run), ("S16 optimisation", exp_optimize.run),
             ("S17 FAISS tuning", exp_faiss.run), ("S18 governance", exp_governance.run)]
    for name, fn in steps:
        t0 = time.perf_counter()
        print(f"[run_all] {name} ...", flush=True)
        fn()
        print(f"[run_all] {name} done in {time.perf_counter() - t0:.1f}s", flush=True)
    (REPORTS / "EMBEDDER.txt").write_text(f"{emb.name}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
