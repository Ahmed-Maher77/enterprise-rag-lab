# Parser comparison

Parsers compared on a *generated* corpus (one document per type, ground truth saved in `data/parse_corpus/*.truth.json`). Small corpus: treat differences as indicative.

| doc_type | file | parser | status | text_coverage | table_cell_acc | order_errors | paras_missing | seconds | composite |
|---|---|---|---|---|---|---|---|---|---|
| PDF multi-column | multicolumn.pdf | pymupdf | ok | 1.0000 | n/a | 0 | 0 | 3.6660 | 1.0000 |
| PDF multi-column | multicolumn.pdf | pdfplumber | ok | 1.0000 | n/a | 6 | 0 | 1.2260 | 0.5714 |
| PDF multi-column | multicolumn.pdf | unstructured | ok | 1.0000 | n/a | 6 | 0 | 43.4920 | 0.5714 |
| PDF multi-column | multicolumn.pdf | ocr-rapidocr | ok | 0.5283 | n/a | 2 | 4 | 8.1130 | 0.3356 |
| PDF with tables | tables.pdf | pymupdf | ok | 1.0000 | 1.0000 | 0 | 0 | 0.6170 | 1.0000 |
| PDF with tables | tables.pdf | pdfplumber | ok | 1.0000 | 1.0000 | 0 | 0 | 0.0520 | 1.0000 |
| PDF with tables | tables.pdf | unstructured | ok | 1.0000 | 0.0000 | 0 | 0 | 0.1610 | 0.6667 |
| PDF with tables | tables.pdf | ocr-rapidocr | ok | 0.7547 | 0.0000 | 0 | 1 | 6.4480 | 0.4182 |
| Scanned (image) PDF | scanned.pdf | pymupdf | ok | 0.0000 | n/a | 0 | 3 | 0.3660 | 0.1250 |
| Scanned (image) PDF | scanned.pdf | pdfplumber | ok | 0.0000 | n/a | 0 | 3 | 0.0070 | 0.1250 |
| Scanned (image) PDF | scanned.pdf | unstructured | ok | 0.0000 | n/a | 0 | 3 | 0.0180 | 0.1250 |
| Scanned (image) PDF | scanned.pdf | ocr-rapidocr | ok | 0.6923 | n/a | 0 | 1 | 3.9170 | 0.5961 |
| DOCX | memo.docx | unstructured | ok | 1.0000 | 1.0000 | 0 | 0 | 0.1460 | 1.0000 |
| DOCX | memo.docx | python-docx (native) | ok | 1.0000 | 1.0000 | 0 | 0 | 0.0550 | 1.0000 |
| HTML | notes.html | unstructured | ok | 1.0000 | 1.0000 | 0 | 0 | 0.8310 | 1.0000 |
| HTML | notes.html | bs4 (native html) | ok | 1.0000 | 1.0000 | 0 | 0 | 0.0040 | 1.0000 |

**LlamaParse:** not run (no `LLAMA_CLOUD_API_KEY`); plug in via `raglab.parsing.parsers.LlamaParseAdapter`.

Metrics: *text_coverage* = multiset word recall vs ground truth; *table_cell_acc* = ground-truth cells reproduced at the same (row, col); *order_errors* = pairwise inversions of ground-truth paragraphs; *paras_missing* = paragraphs not found.

Notes / caveats:
- Unstructured PDF partitioning runs with `strategy="fast"` (text extraction only; no table-structure inference or OCR), which explains `table_cell_acc = 0.0000` on `tables.pdf` and `text_coverage = 0.0000` on `scanned.pdf`.
- PyMuPDF (`parse_pymupdf`) preserves reading order (`order_errors = 0`) on `multicolumn.pdf` only because `docgen.py` writes column 1 completely before column 2 in the PDF content stream; real-world multi-column PDFs with interleaved content streams require geometric column sorting.
