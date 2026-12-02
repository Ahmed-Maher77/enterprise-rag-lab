from raglab.metrics import evaluate, recall_at_k, reciprocal_rank
from raglab.parsing.layout_chunking import layout_chunks, table_to_markdown
from raglab.parsing.metrics import reading_order_errors, table_cell_accuracy, text_coverage


def test_retrieval_metrics_math():
    assert recall_at_k(["a", "b", "c"], {"c"}, 2) == 0.0
    assert recall_at_k(["a", "b", "c"], {"c"}, 3) == 1.0
    assert reciprocal_rank(["a", "b", "c"], {"b", "c"}) == 0.5
    qs = [{"relevant_chunk_ids": ["x"]}, {"relevant_chunk_ids": ["y"]}]
    res = evaluate(lambda q: ["x"] if q is qs[0] else ["z", "y"], qs, (1, 2))
    assert res["recall@1"] == 0.5 and res["recall@2"] == 1.0 and res["mrr"] == 0.75


def test_text_coverage_and_order():
    paras = ["alpha beta gamma delta", "one two three four"]
    assert text_coverage("alpha beta gamma delta one two three four", paras, []) == 1.0
    assert text_coverage("alpha beta", paras, []) == 0.25
    assert reading_order_errors("alpha beta gamma delta one two three four", paras) == (0, 0)
    assert reading_order_errors("one two three four alpha beta gamma delta", paras) == (1, 0)
    assert reading_order_errors("alpha beta gamma delta", paras) == (0, 1)


def test_table_cell_accuracy():
    gt = [[["a", "b"], ["1", "2"]]]
    assert table_cell_accuracy(gt, gt) == 1.0
    assert table_cell_accuracy([[["a", "b"], ["1", "9"]]], gt) == 0.75
    assert table_cell_accuracy([], gt) == 0.0
    assert table_cell_accuracy([], []) is None


def test_layout_chunking_keeps_types_and_table_rows():
    rows = [["h1", "h2"]] + [[f"r{i}", f"v{i}"] for i in range(30)]
    els = [{"type": "title", "text": "Intro", "page": 1},
           {"type": "text", "text": "Some text.", "page": 1},
           {"type": "table", "text": "", "rows": rows, "page": 1},
           {"type": "title", "text": "Next", "page": 2},
           {"type": "text", "text": "More text.", "page": 2}]
    chunks = layout_chunks(els, max_chars=200)
    types = [c.element_type for c in chunks]
    assert types.count("text") == 2 and types.count("table") >= 2
    assert chunks[0].section == "Intro" and chunks[-1].section == "Next"
    header = table_to_markdown([rows[0]]).splitlines()[0]
    seen_rows = 0
    for c in chunks:
        if c.element_type == "table":
            assert c.text.splitlines()[0] == header  # header repeated in every piece
            assert all(line.count("|") == 3 for line in c.text.splitlines())  # no cut rows
            seen_rows += len(c.text.splitlines()) - 2
    assert seen_rows == 30
