"""S16: retrieval optimisation techniques and their Recall@k uplift vs the dense baseline.

Two reports are written:
* reports/recall_uplift.md       - techniques that need no LLM (RRF, tuned fusion, rerank,
                                   parent-child, contextual compression)
* reports/recall_uplift-stub.md  - HyDE and multi-query, which normally need an LLM; here they use
                                   the deterministic stub (see stubs.py) and are labelled as such
Fusion weights are tuned on the dev half of the queries and reported on the held-out half.
"""

from __future__ import annotations

import re

import numpy as np

from .chunking import parent_child
from .config import REPORTS, ensure_dirs, md_table
from .embedders import get_embedder
from .metrics import evaluate
from .pipeline import build, corpus, relabel, split_dev_test
from .queries import load_queries
from .retrieval import Index, get_reranker, tokenize
from .stubs import STUB_BANNER, StubLLM

KS = (1, 3, 5, 10)


def ids(hits):
    return [c.chunk_id for c, _ in hits]


def _row(name, m, base):
    return {"technique": name, "recall@1": m["recall@1"], "recall@5": m["recall@5"],
            "recall@10": m["recall@10"], "mrr": m["mrr"],
            "Δ recall@5 vs baseline": m["recall@5"] - base["recall@5"],
            "Δ mrr vs baseline": m["mrr"] - base["mrr"]}


def tune_fusion(idx: Index, dev: list[dict]) -> dict:
    best = {"score": (-1, -1)}
    for a in np.linspace(0, 1, 11):
        m = evaluate(lambda q, a=a: ids(idx.search(q["question"], 10, "hybrid", alpha=float(a))),
                     dev, KS)
        sc = (m["recall@5"], m["mrr"])
        if sc > best["score"]:
            best = {"score": sc, "alpha": float(a)}
    best_rrf = {"score": (-1, -1)}
    for wd, wb in [(1, 1), (2, 1), (1, 2), (3, 1), (1, 3)]:
        for k in (10, 60):
            def fn(q, wd=wd, wb=wb, k=k):
                return ids(rrf_weighted(idx, q["question"], wd, wb, k))
            m = evaluate(fn, dev, KS)
            sc = (m["recall@5"], m["mrr"])
            if sc > best_rrf["score"]:
                best_rrf = {"score": sc, "w_dense": wd, "w_bm25": wb, "k": k}
    return {"alpha": best, "rrf": best_rrf}


def rrf_weighted(idx: Index, query: str, wd: float, wb: float, k: int, top: int = 10):
    mask = np.ones(len(idx.chunks), dtype=bool)
    s = Index.rrf_from([idx.dense_scores(query), idx.bm25_scores(query)], mask, k, [wd, wb])
    order = np.argsort(-s, kind="stable")[:top]
    return [(idx.chunks[i], float(s[i])) for i in order]


def hyde(idx: Index, llm: StubLLM, query: str, top: int = 10):
    s = idx.dense_scores(query) + idx.dense_scores(llm.hyde(query))
    order = np.argsort(-s, kind="stable")[:top]
    return [(idx.chunks[i], float(s[i])) for i in order]


def multi_query(idx: Index, llm: StubLLM, query: str, top: int = 10, k: int = 60):
    """Retrieve for the query + paraphrases, fuse with RRF, dedupe by chunk id."""
    acc: dict[str, float] = {}
    for qq in [query] + llm.paraphrases(query):
        for rank, (c, _) in enumerate(idx.search(qq, 20, "hybrid"), 1):
            acc[c.chunk_id] = acc.get(c.chunk_id, 0.0) + 1.0 / (k + rank)
    best = sorted(acc, key=lambda i: -acc[i])[:top]
    return [(idx.chunks[idx.pos[i]], acc[i]) for i in best]


def compress(idx: Index, query: str, hits, max_sent: int = 2) -> str:
    """Extractive contextual compression: keep the most query-similar sentences per chunk."""
    qv = idx.embedder.encode([query])[0]
    out = []
    for c, _ in hits:
        sents = [s for s in re.split(r"(?<=[.!?:])\s+", c.text) if s.strip()]
        if not sents:
            continue
        sv = idx.embedder.encode(sents) @ qv
        keep = sorted(np.argsort(-sv)[:max_sent])
        out.append(" ".join(sents[i] for i in keep))
    return " ".join(out)


def pc_search(kidx: Index, query: str, child_k: int = 20, mode: str = "hybrid") -> list[str]:
    """Retrieve matching child chunks and return unique parent chunk IDs in rank order."""
    seen, out = set(), []
    for c, _ in kidx.search(query, child_k, mode):
        if c.parent_id not in seen:
            seen.add(c.parent_id)
            out.append(c.parent_id)
    return out


def run() -> dict:
    ensure_dirs()
    emb = get_embedder()
    llm = StubLLM()
    idx, qs = build(800, 100, emb)
    dev, test = split_dev_test(qs)
    tuned = tune_fusion(idx, dev)
    alpha = tuned["alpha"]["alpha"]
    rr = tuned["rrf"]
    reranker = get_reranker()

    def techniques(qset):
        res = {}
        res["baseline: dense"] = evaluate(lambda q: ids(idx.search(q["question"], 10, "dense")),
                                          qset, KS)
        res["RRF fusion (dense+BM25, k=60)"] = evaluate(
            lambda q: ids(idx.search(q["question"], 10, "rrf")), qset, KS)
        res[f"weighted fusion (alpha={alpha:.1f}, tuned on dev)"] = evaluate(
            lambda q: ids(idx.search(q["question"], 10, "hybrid", alpha=alpha)), qset, KS)
        res[f"weighted RRF (w={rr['w_dense']}:{rr['w_bm25']}, k={rr['k']}, tuned on dev)"] = \
            evaluate(lambda q: ids(rrf_weighted(idx, q["question"], rr["w_dense"], rr["w_bm25"],
                                                rr["k"])), qset, KS)
        res[f"re-rank top30 ({reranker.name})"] = evaluate(
            lambda q: ids(reranker.rerank(q["question"],
                                          idx.search(q["question"], 30, "hybrid", alpha=alpha),
                                          10)), qset, KS)
        return res

    def stub_techniques(qset):
        return {"baseline: dense": evaluate(
                    lambda q: ids(idx.search(q["question"], 10, "dense")), qset, KS),
                "HyDE (stub generator)": evaluate(
                    lambda q: ids(hyde(idx, llm, q["question"])), qset, KS),
                "multi-query + dedup (stub paraphraser)": evaluate(
                    lambda q: ids(multi_query(idx, llm, q["question"])), qset, KS)}

    # ---- parent-child vs flat 1600 (same context granularity)
    kids, pmap = parent_child(corpus(), 1600, 400, 50)
    kidx = Index(kids, emb)
    parents = list(pmap.values())
    flat1600 = Index(parents, emb)
    pq = relabel(load_queries(), parents)

    pc = evaluate(lambda q: pc_search(kidx, q["question"]), pq, KS)
    flat = evaluate(lambda q: ids(flat1600.search(q["question"], 10, "hybrid")), pq, KS)

    # ---- contextual compression: evidence retention vs size
    kept = tot_chars = comp_chars = 0
    for q in qs:
        hits = idx.search(q["question"], 5, "hybrid", alpha=alpha)
        ctx = compress(idx, q["question"], hits)
        raw = " ".join(c.text for c, _ in hits)
        ev_toks = set(tokenize(q["evidence"]))
        kept += len(ev_toks & set(tokenize(ctx))) / max(1, len(ev_toks))
        tot_chars += len(raw)
        comp_chars += len(ctx)
    comp = {"evidence token retention": kept / len(qs),
            "compressed/raw chars": comp_chars / tot_chars}

    head = (f"- Embedder: **{emb.name}**; reranker: **{reranker.name}**\n"
            f"- {len(qs)} queries; parameters tuned on {len(dev)} dev queries (even positions); "
            f"tables report the {len(test)} held-out queries and all {len(qs)}.\n")

    def section(title, res_fn):
        t, a = res_fn(test), res_fn(qs)
        bt, ba = next(iter(t.values())), next(iter(a.values()))
        return (f"## {title}: held-out ({len(test)} queries)\n\n"
                + md_table([_row(k, v, bt) for k, v in t.items()])
                + f"\n## {title}: all {len(qs)} queries\n\n"
                + md_table([_row(k, v, ba) for k, v in a.items()]) + "\n")

    body = section("Techniques", techniques)
    body += ("## Parent-child chunking (children 400 chars match, parents 1600 chars returned)\n\n"
             "Compared with flat 1600-char chunks (same context size), labels recomputed for "
             "1600-char chunks.\n\n"
             + md_table([{"method": "flat 1600, hybrid", **flat},
                         {"method": "parent-child (400 -> 1600), hybrid", **pc}]) + "\n")
    body += ("## Contextual compression (extractive, top-5 hybrid chunks, 2 sentences/chunk)\n\n"
             + md_table([comp]) + "\n")
    (REPORTS / "recall_uplift.md").write_text(
        "# Recall@k uplift report (no-LLM techniques)\n\n" + head + "\n" + body, encoding="utf-8")
    stub_body = section("HyDE / multi-query", stub_techniques)
    (REPORTS / "recall_uplift-stub.md").write_text(
        STUB_BANNER + "\n\n# Recall@k uplift: HyDE and multi-query\n\n" + head +
        "- LLM: **deterministic stub** (rule-based rewrite / paraphrase, see `stubs.py`). Real HyDE "
        "needs an LLM to write the hypothetical passage; these numbers only show the plumbing.\n"
        "- Baseline note: `multi-query + dedup` retrieves with **hybrid** (`alpha=0.5`) per "
        "paraphrase before RRF deduplication, whereas the table baseline row is **dense-only** "
        "(so its delta conflates hybrid retrieval with query expansion; compare against hybrid rows "
        "in `recall_uplift.md` as well).\n\n"
        + stub_body, encoding="utf-8")
    return {"tuned": tuned, "pc": pc, "flat": flat, "comp": comp}


if __name__ == "__main__":
    run()
