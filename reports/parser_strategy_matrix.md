# Parser strategy matrix (doc type → parser)

Derived automatically from `parser_comparison.csv` (highest composite score; ties are marked explicitly and broken deterministically by parser registry order rather than runtime).

| doc_type | parser | why (measured) |
|---|---|---|
| PDF multi-column | pymupdf | composite 1.000 (coverage 1.000, table acc n/a, order errors 0, missing paragraphs 0); runners-up: pdfplumber 0.571, unstructured 0.571, ocr-rapidocr 0.336 |
| PDF with tables | pymupdf (tie: pymupdf, pdfplumber) | composite 1.000 (tie on composite=1.000 broken by registry order; coverage 1.000, table acc 1.0, order errors 0, missing paragraphs 0); runners-up: pdfplumber 1.000, unstructured 0.667, ocr-rapidocr 0.418 |
| Scanned (image) PDF | ocr-rapidocr | composite 0.596 (coverage 0.692, table acc n/a, order errors 0, missing paragraphs 1); runners-up: pymupdf 0.125, pdfplumber 0.125, unstructured 0.125 |
| DOCX | unstructured (tie: unstructured, python-docx (native)) | composite 1.000 (tie on composite=1.000 broken by registry order; coverage 1.000, table acc 1.0, order errors 0, missing paragraphs 0); runners-up: python-docx (native) 1.000 |
| HTML | unstructured (tie: unstructured, bs4 (native html)) | composite 1.000 (tie on composite=1.000 broken by registry order; coverage 1.000, table acc 1.0, order errors 0, missing paragraphs 0); runners-up: bs4 (native html) 1.000 |

Caveats: Unstructured runs PDFs with `strategy="fast"` (no table inference/OCR); PyMuPDF matches column order on `multicolumn.pdf` only because the generator writes column 1 then column 2.

Routing rules outside the measured set: born-digital PDF without tables → PyMuPDF (fast); no text layer detected (`len(page.get_text()) < 20`) → OCR; DOCX/HTML → native readers when structure matters, Unstructured for uniform element output.
