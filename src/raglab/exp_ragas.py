"""End-to-end RAGAS evaluation (reports/ragas-stub.md).

LLM status: NO real LLM was available when this was written (no API key supplied for this task,
Ollama could not start), so:
* generation uses ``StubLLM.answer`` (extractive, deterministic) -> report labelled stub
* only RAGAS metrics that need no LLM are run (NonLLMContextPrecisionWithReference,
  NonLLMContextRecall, NonLLMStringSimilarity, BleuScore/RougeScore if their deps exist)
* LLM-judged metrics (Faithfulness, ResponseRelevancy, LLMContextPrecision/Recall) are NOT run.
Plug a real LLM in by passing ``llm=`` to ragas metrics (see docs/skills-evidence.md).
"""

from __future__ import annotations

from .config import REPORTS, ensure_dirs, md_table
from .embedders import get_embedder
from .pipeline import build, corpus
from .retrieval import Index  # noqa: F401
from .stubs import STUB_BANNER, StubLLM


def reference_sentence(doc_text: str, span: tuple[int, int]) -> str:
    """Ground-truth reference = the corpus sentence that contains the evidence span."""
    import re

    for m in re.finditer(r"[^.!?]+[.!?]?", doc_text):
        if m.start() <= span[0] < m.end() or (span[0] <= m.start() < span[1]):
            return m.group().strip()
    return doc_text[span[0]:span[1]]


def run() -> dict:
    ensure_dirs()
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import (
        NonLLMContextPrecisionWithReference,
        NonLLMContextRecall,
        NonLLMStringSimilarity,
    )

    emb = get_embedder()
    llm = StubLLM()
    idx, qs = build(800, 100, emb)
    dmap = {d.doc_id: d for d in corpus()}
    samples = []
    for q in qs:
        hits = [c for c, _ in idx.search(q["question"], 5, "hybrid")]
        ctx = [c.text for c in hits]
        ref = reference_sentence(dmap[q["doc_id"]].text, tuple(q["span"]))
        samples.append({"user_input": q["question"], "retrieved_contexts": ctx,
                        "response": llm.answer(q["question"], ctx), "reference": ref,
                        "reference_contexts": [ref]})
    metrics = [NonLLMContextPrecisionWithReference(), NonLLMContextRecall(),
               NonLLMStringSimilarity()]
    res = evaluate(EvaluationDataset.from_list(samples), metrics=metrics, show_progress=False)
    df = res.to_pandas()
    cols = [c for c in df.columns if c not in ("user_input", "retrieved_contexts", "response",
                                               "reference", "reference_contexts")]
    summary = [{"ragas metric": c, "mean": float(df[c].mean())} for c in cols]
    (REPORTS / "ragas-stub.md").write_text(
        STUB_BANNER + "\n\n# End-to-end RAGAS evaluation\n\n"
        f"- ragas version: {__import__('ragas').__version__}\n- Embedder (retrieval): **{emb.name}**\n"
        f"- Generator: **deterministic stub** (`StubLLM.answer`, extractive: best-overlap sentence "
        f"from the top-5 hybrid chunks). No real LLM was used.\n"
        f"- Judge LLM: **none**. Only RAGAS metrics that do not call an LLM were run; LLM-judged "
        f"metrics (faithfulness, answer relevancy, LLM context precision/recall) were not run.\n"
        f"- {len(qs)} queries; reference = the corpus sentence containing the labeled evidence.\n\n"
        + md_table(summary) + "\n", encoding="utf-8")
    return {"summary": summary}


if __name__ == "__main__":
    run()
