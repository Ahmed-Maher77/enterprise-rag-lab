# Parser comparison

Parsers compared on a *generated* corpus (one document per type, ground truth saved in `data/parse_corpus/*.truth.json`). Small corpus: treat differences as indicative.

| doc_type | file | parser | status | text_coverage | table_cell_acc | order_errors | paras_missing | seconds | composite |
|---|---|---|---|---|---|---|---|---|---|
| PDF multi-column | multicolumn.pdf | pymupdf | ok | 1.0000 | n/a | 0 | 0 | 1.7670 | 1.0000 |
| PDF multi-column | multicolumn.pdf | pdfplumber | ok | 1.0000 | n/a | 6 | 0 | 0.6490 | 0.5714 |
| PDF multi-column | multicolumn.pdf | unstructured | ok | 1.0000 | n/a | 6 | 0 | 36.2300 | 0.5714 |
| PDF multi-column | multicolumn.pdf | ocr-rapidocr | ok | 0.5283 | n/a | 2 | 4 | 15.6760 | 0.3356 |
| PDF with tables | tables.pdf | pymupdf | ok | 1.0000 | 1.0000 | 0 | 0 | 1.1900 | 1.0000 |
| PDF with tables | tables.pdf | pdfplumber | ok | 1.0000 | 1.0000 | 0 | 0 | 0.1250 | 1.0000 |
| PDF with tables | tables.pdf | unstructured | ok | 1.0000 | 0.0000 | 0 | 0 | 0.4530 | 0.6667 |
| PDF with tables | tables.pdf | ocr-rapidocr | ok | 0.7547 | 0.0000 | 0 | 1 | 13.3270 | 0.4182 |
| Scanned (image) PDF | scanned.pdf | pymupdf | ok | 0.0000 | n/a | 0 | 3 | 0.6530 | 0.1250 |
| Scanned (image) PDF | scanned.pdf | pdfplumber | ok | 0.0000 | n/a | 0 | 3 | 0.0150 | 0.1250 |
| Scanned (image) PDF | scanned.pdf | unstructured | ok | 0.0000 | n/a | 0 | 3 | 0.0320 | 0.1250 |
| Scanned (image) PDF | scanned.pdf | ocr-rapidocr | ok | 0.6923 | n/a | 0 | 1 | 10.3100 | 0.5961 |
| DOCX | memo.docx | unstructured | ok | 1.0000 | 1.0000 | 0 | 0 | 0.3190 | 1.0000 |
| DOCX | memo.docx | python-docx (native) | ok | 1.0000 | 1.0000 | 0 | 0 | 0.1000 | 1.0000 |
| HTML | notes.html | unstructured | ok | 1.0000 | 1.0000 | 0 | 0 | 1.6450 | 1.0000 |
| HTML | notes.html | bs4 (native html) | ok | 1.0000 | 1.0000 | 0 | 0 | 0.0040 | 1.0000 |

**LlamaParse:** not run (no `LLAMA_CLOUD_API_KEY`); plug in via `raglab.parsing.parsers.LlamaParseAdapter`.

Metrics: *text_coverage* = multiset word recall vs ground truth; *table_cell_acc* = ground-truth cells reproduced at the same (row, col); *order_errors* = pairwise inversions of ground-truth paragraphs; *paras_missing* = paragraphs not found.
