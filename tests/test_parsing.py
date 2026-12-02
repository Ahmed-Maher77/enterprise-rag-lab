import pytest

from raglab.config import read_json
from raglab.parsing import docgen
from raglab.parsing.metrics import reading_order_errors, table_cell_accuracy, text_coverage
from raglab.parsing.parsers import parse_html_native, parse_pdfplumber, parse_pymupdf


@pytest.fixture(scope="module")
def corpus_files():
    docgen.generate()
    return docgen.OUT


def truth(d, name):
    return read_json(d / f"{name}.truth.json")


def test_corpus_has_all_types_with_ground_truth(corpus_files):
    for f in ("multicolumn.pdf", "tables.pdf", "scanned.pdf", "memo.docx", "notes.html"):
        assert (corpus_files / f).stat().st_size > 0
        assert (corpus_files / (f.rsplit(".", 1)[0] + ".truth.json")).exists()


def test_pymupdf_keeps_column_order_pdfplumber_does_not(corpus_files):
    t = truth(corpus_files, "multicolumn")
    mu = parse_pymupdf(corpus_files / "multicolumn.pdf")
    pl = parse_pdfplumber(corpus_files / "multicolumn.pdf")
    assert reading_order_errors(mu.text, t["paragraphs"]) == (0, 0)
    inv, _ = reading_order_errors(pl.text, t["paragraphs"])
    assert inv > 0  # line-based extraction interleaves the two columns


def test_table_extraction_exact_on_ruled_tables(corpus_files):
    t = truth(corpus_files, "tables")
    for fn in (parse_pymupdf, parse_pdfplumber):
        p = fn(corpus_files / "tables.pdf")
        assert table_cell_accuracy(p.tables, t["tables"]) == 1.0
        assert text_coverage(p.text, t["paragraphs"], t["tables"]) > 0.95


def test_scanned_pdf_has_no_text_layer(corpus_files):
    assert parse_pymupdf(corpus_files / "scanned.pdf").text.strip() == ""


def test_html_native_tables(corpus_files):
    t = truth(corpus_files, "notes")
    p = parse_html_native(corpus_files / "notes.html")
    assert table_cell_accuracy(p.tables, t["tables"]) == 1.0
