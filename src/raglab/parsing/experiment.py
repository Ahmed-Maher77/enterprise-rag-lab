"""S15: compare parsers on the generated corpus -> reports + strategy matrix + chart."""

from __future__ import annotations

import csv
import time
import traceback

from ..config import REPORTS, ensure_dirs, md_table, read_json
from . import docgen
from .layout_chunking import layout_chunks
from .metrics import reading_order_errors, table_cell_accuracy, text_coverage
from .parsers import REGISTRY, LlamaParseAdapter

DOC_TYPE = {"multicolumn.pdf": "PDF multi-column", "tables.pdf": "PDF with tables",
            "scanned.pdf": "Scanned (image) PDF", "memo.docx": "DOCX", "notes.html": "HTML"}


def run() -> dict:
    ensure_dirs()
    docgen.generate()
    rows, parsed_cache = [], {}
    for fname, dtype in DOC_TYPE.items():
        path = docgen.OUT / fname
        truth = read_json(docgen.OUT / (fname.rsplit(".", 1)[0] + ".truth.json"))
        for pname, (fn, exts) in REGISTRY.items():
            if path.suffix.lower() not in exts:
                continue
            row = {"doc_type": dtype, "file": fname, "parser": pname, "status": "ok"}
            try:
                t0 = time.perf_counter()
                p = fn(path)
                row["seconds"] = round(time.perf_counter() - t0, 3)
                parsed_cache[(fname, pname)] = p
                row["text_coverage"] = round(text_coverage(p.text, truth["paragraphs"],
                                                           truth["tables"]), 4)
                tca = table_cell_accuracy(p.tables, truth["tables"])
                row["table_cell_acc"] = "n/a" if tca is None else round(tca, 4)
                inv, miss = reading_order_errors(p.text, truth["paragraphs"])
                row["order_errors"], row["paras_missing"] = inv, miss
            except Exception as e:  # noqa: BLE001  (report honestly, do not hide)
                row["status"] = f"error: {type(e).__name__}: {str(e)[:60]}"
                traceback.print_exc()
            rows.append(row)

    # ---- CSV
    cols = ["doc_type", "file", "parser", "status", "text_coverage", "table_cell_acc",
            "order_errors", "paras_missing", "seconds"]
    with open(REPORTS / "parser_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # ---- strategy matrix: composite = mean(coverage, table acc if any, order score)
    def composite(r):
        if r["status"] != "ok":
            return -1.0
        parts = [r["text_coverage"]]
        if r["table_cell_acc"] != "n/a":
            parts.append(r["table_cell_acc"])
        parts.append(1.0 / (1 + r["order_errors"] + r["paras_missing"]))
        return sum(parts) / len(parts)

    matrix = []
    for dtype in DOC_TYPE.values():
        cand = [r for r in rows if r["doc_type"] == dtype]
        for r in cand:
            r["composite"] = round(composite(r), 4)
        best = min(cand, key=lambda r: (-r["composite"], r.get("seconds", 9)))
        why = (f"composite {best['composite']:.3f} (coverage {best['text_coverage']:.3f}, "
               f"table acc {best['table_cell_acc']}, order errors {best['order_errors']}, "
               f"missing paragraphs {best['paras_missing']}); runners-up: "
               + ", ".join(f"{r['parser']} {r['composite']:.3f}"
                           for r in sorted(cand, key=lambda r: -r["composite"])[1:]))
        matrix.append({"doc_type": dtype, "parser": best["parser"], "why (measured)": why})

    hdr = ("Parsers compared on a *generated* corpus (one document per type, ground truth saved in "
           "`data/parse_corpus/*.truth.json`). Small corpus: treat differences as indicative.\n\n")
    cmp_rows = [{**r, "composite": r.get("composite", "")} for r in rows]
    (REPORTS / "parser_comparison.md").write_text(
        "# Parser comparison\n\n" + hdr + md_table(cmp_rows, cols + ["composite"]) +
        "\n**LlamaParse:** " + ("key present but not run in this report." if
                                 LlamaParseAdapter.available() else
                                 "not run (no `LLAMA_CLOUD_API_KEY`); plug in via "
                                 "`raglab.parsing.parsers.LlamaParseAdapter`.") + "\n"
        "\nMetrics: *text_coverage* = multiset word recall vs ground truth; *table_cell_acc* = "
        "ground-truth cells reproduced at the same (row, col); *order_errors* = pairwise "
        "inversions of ground-truth paragraphs; *paras_missing* = paragraphs not found.\n",
        encoding="utf-8")
    (REPORTS / "parser_strategy_matrix.md").write_text(
        "# Parser strategy matrix (doc type → parser)\n\nDerived automatically from "
        "`parser_comparison.csv` (highest composite score).\n\n" + md_table(matrix) +
        "\nRouting rules outside the measured set: born-digital PDF without tables → PyMuPDF "
        "(fast); no text layer detected (`len(page.get_text()) < 20`) → OCR; DOCX/HTML → native "
        "readers when structure matters, Unstructured for uniform element output.\n",
        encoding="utf-8")

    # ---- layout-aware chunking demo using each doc's best parser
    demo = []
    for m in matrix:
        fname = next(k for k, v in DOC_TYPE.items() if v == m["doc_type"])
        p = parsed_cache.get((fname, m["parser"]))
        if not p:
            continue
        for c in layout_chunks(p.elements, max_chars=400):
            demo.append({"file": fname, "parser": m["parser"], "element_type": c.element_type,
                         "section": c.section, "chars": len(c.text),
                         "preview": c.text.replace("\n", " / ")[:70]})
    (REPORTS / "layout_chunks.md").write_text(
        "# Layout-aware chunks (best parser per document)\n\nElement types and table structure "
        "are preserved; tables are never split mid-row.\n\n" + md_table(demo), encoding="utf-8")

    _chart(rows)
    return {"rows": rows, "matrix": matrix}


def _chart(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [r for r in rows if r["status"] == "ok"]
    labels = [f"{r['file']}\n{r['parser']}" for r in ok]
    fig, ax = plt.subplots(figsize=(max(8, len(ok) * 0.7), 4.5))
    ax.bar(range(len(ok)), [r["text_coverage"] for r in ok], color="#4c78a8")
    ax.set_xticks(range(len(ok)))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_ylabel("text coverage vs ground truth")
    ax.set_ylim(0, 1.05)
    ax.set_title("Parser text coverage by document")
    fig.tight_layout()
    fig.savefig(REPORTS / "parser_text_coverage.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    run()


