Generated with a deterministic stub model — not real model quality

# End-to-end RAGAS evaluation

- ragas version: 0.4.4
- Embedder (retrieval): **all-MiniLM-L6-v2**
- Generator: **deterministic stub** (`StubLLM.answer`, extractive: best-overlap sentence from the top-5 hybrid chunks). No real LLM was used.
- Judge LLM: **none**. Only RAGAS metrics that do not call an LLM were run; LLM-judged metrics (faithfulness, answer relevancy, LLM context precision/recall) were not run.
- 63 queries; reference = the corpus sentence containing the labeled evidence.

| ragas metric | mean |
|---|---|
| non_llm_context_precision_with_reference | 0.1349 |
| non_llm_context_recall | 0.1587 |
| non_llm_string_similarity | 0.3933 |

