# Corpus and labeled query set

## Document corpus (S14)

- **Source:** `pydoc_data.topics` from CPython 3.12 — the text of the Python Language Reference
  and library help topics that ships inside the standard library. © Python Software Foundation,
  distributed under the PSF licence. Nothing is downloaded; the corpus is loaded in code by
  `raglab.corpus.load_corpus()`.
- **Pinned snapshot:** the topics text changes between CPython patch releases (3.12.3 and
  3.12.13 differ), which made labels and baselines depend on the local Python version. The
  corpus is therefore read from `data/pydoc_topics_cpython-3.12.13.json.gz`, a snapshot of
  CPython 3.12.13's `pydoc_data.topics`, so every machine indexes the same text.
- **Size:** 78 topic documents (`else` is dropped: it is an alias with text identical to `if`),
  ~0.5 M characters. Each document gets metadata: `doc_id`, `department` (statements,
  expressions, lexical, data-model, builtin-types, tools — assigned by a static map in
  `corpus.py`), `title`, `source`.
- **Limitations:** one language / domain, English technical prose, no tables or images.
  Embedding models have probably seen this text, so absolute numbers are optimistic.

## Labeled query set (`data/queries.json`, 63 questions)

How the labels were made:

1. Each question was **written by hand** as a paraphrase of one fact in one document
   (`SPEC` in `src/raglab/queries.py`). Questions deliberately avoid copying the sentence.
2. Each question is anchored by an `evidence` string copied verbatim from the (whitespace
   normalised) document. `build_queries` asserts that it occurs exactly once in that document and
   stores its character span.
3. A chunk is **relevant** iff it overlaps the evidence span by at least half of the span's
   length (or contains it). Relevant chunk IDs are therefore recomputed for any chunk size /
   overlap (`pipeline.relabel`), which is what makes the chunk-size grid search fair.
   `data/queries.json` stores the relevant chunk IDs for the default config (800 chars / 100
   overlap). `tests/test_retrieval.py::test_query_labels_reproducible` checks the file is exactly
   what the code produces.
4. Weaknesses: single annotator (the repo author, no inter-annotator check); one evidence
   span per question, so other chunks that also answer the question count as misses; recall@k is
   "any relevant chunk in the top k". Parameters that are tuned (fusion weights) use the even-position
   half of the queries ("dev") and are reported on the odd half ("held-out").

## Parsing corpus (S15)

Generated in code by `raglab.parsing.docgen` into `data/parse_corpus/` with ground truth saved
beside each file (`*.truth.json`: ordered paragraphs + table cells): a 2-column PDF, a PDF with
two ruled tables, a scanned (image-only) PDF, a DOCX and an HTML file. One document per type.
