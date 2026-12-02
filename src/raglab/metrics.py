"""Retrieval metrics. Relevance is judged by chunk-id membership."""

from __future__ import annotations

from collections.abc import Callable, Sequence


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Binary recall: 1 if any relevant chunk is in the top-k (each query has >=1 answer chunk)."""
    return 1.0 if relevant & set(ranked[:k]) else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    for i, r in enumerate(ranked, 1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def evaluate(search: Callable[[dict], list[str]], queries: list[dict],
             ks: Sequence[int] = (1, 3, 5, 10),
             rel_key: str = "relevant_chunk_ids") -> dict[str, float]:
    """``search(query_dict)`` -> ranked chunk ids (at least max(ks) long ideally)."""
    n = len(queries)
    res = {f"recall@{k}": 0.0 for k in ks}
    res["mrr"] = 0.0
    for q in queries:
        ranked = search(q)
        rel = set(q[rel_key])
        for k in ks:
            res[f"recall@{k}"] += recall_at_k(ranked, rel, k)
        res["mrr"] += reciprocal_rank(ranked, rel)
    return {k: v / n for k, v in res.items()}
