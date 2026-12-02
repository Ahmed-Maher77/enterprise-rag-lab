"""Generate the mixed parsing test corpus in code, with ground truth saved alongside.

Files written to ``data/parse_corpus/``:
  multicolumn.pdf, tables.pdf, scanned.pdf, memo.docx, notes.html  +  <name>.truth.json
Ground truth schema: {"paragraphs": [ordered strings], "tables": [[[cell, ...], ...]]}
"""

from __future__ import annotations

from pathlib import Path

from ..config import DATA, write_json

OUT = DATA / "parse_corpus"

# Deterministic text (no randomness). Paragraph order = true reading order.
TITLE = "Quarterly Platform Reliability Review"
PARAS_MC = [
    "The ingestion service processed forty million events during the quarter without data loss.",
    "Latency percentiles improved after the queue partitioning change was rolled out in March.",
    "Storage costs fell because cold partitions are now compacted every night automatically.",
    "Operators reported fewer paging incidents once alert thresholds were tuned against baselines.",
    "A second region will be added next quarter to satisfy the residency requirements of customers.",
    "Failover drills completed successfully and recovery time stayed below the agreed objective.",
    "The security team closed all high severity findings from the external penetration test.",
    "Documentation for onboarding new engineers was rewritten and reviewed by three teams.",
]
TABLE_1 = [["Service", "Owner", "Uptime"],
           ["ingest", "Platform", "99.95"],
           ["search", "Retrieval", "99.90"],
           ["billing", "Finance", "99.99"]]
TABLE_2 = [["Region", "Nodes", "Cost"],
           ["eu-west", "12", "4100"],
           ["us-east", "18", "6200"]]
PARAS_TBL = ["The table below lists the owner and measured uptime for each production service.",
             "Regional capacity and monthly cost are summarised in the second table."]
PARAS_SCAN = [
    "Scanned memo: the archive migration finished on schedule and all boxes were verified.",
    "Please keep the paper originals for seven years in line with the retention policy.",
    "Contact the records office if any scanned page is unreadable or missing.",
]
PARAS_DOCX = ["Invoices are approved by the department head before payment is released.",
              "Late approvals are escalated to finance after five working days."]
TABLE_DOCX = [["Step", "Role", "Days"], ["Submit", "Requester", "1"], ["Approve", "Manager", "2"],
              ["Pay", "Finance", "3"]]
PARAS_HTML = ["Release notes summarise changes shipped to the retrieval platform this month.",
              "Breaking changes are announced two weeks before they take effect."]
TABLE_HTML = [["Version", "Date", "Change"], ["1.2", "2026-01-10", "Hybrid search"],
              ["1.3", "2026-02-14", "Reranking"]]


def _pdf_multicolumn(path: Path) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=A4)
    _w, h = A4
    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, h - 60, TITLE)
    c.setFont("Helvetica", 10)
    col_w, gap = 230, 30
    half = len(PARAS_MC) // 2
    for ci, paras in enumerate((PARAS_MC[:half], PARAS_MC[half:])):
        x = 50 + ci * (col_w + gap)
        y = h - 110
        for p in paras:  # column 1 fully, then column 2 -> true reading order
            words, line = p.split(), ""
            for wd in words:
                if c.stringWidth(line + " " + wd, "Helvetica", 10) > col_w:
                    c.drawString(x, y, line.strip())
                    y -= 14
                    line = wd
                else:
                    line += " " + wd
            c.drawString(x, y, line.strip())
            y -= 26
    c.save()


def _pdf_tables(path: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    st = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4)
    style = TableStyle([("GRID", (0, 0), (-1, -1), 0.8, colors.black),
                        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)])
    flow = [Paragraph("Service Uptime Report", st["Title"]), Paragraph(PARAS_TBL[0], st["Normal"]),
            Spacer(1, 12), Table(TABLE_1, style=style), Spacer(1, 18),
            Paragraph(PARAS_TBL[1], st["Normal"]), Spacer(1, 12), Table(TABLE_2, style=style)]
    doc.build(flow)


def _pdf_scanned(path: Path) -> None:
    """Render text to a raster image and embed it as the only page content (no text layer)."""
    import pymupdf as fitz
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("L", (1240, 700), 255)
    d = ImageDraw.Draw(img)
    font = None
    for cand in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            font = ImageFont.truetype(cand, 30)
            break
        except OSError:
            continue
    font = font or ImageFont.load_default(size=30)
    y = 60
    for p in PARAS_SCAN:
        words, line = p.split(), ""
        for wd in words:
            if d.textlength(line + " " + wd, font=font) > 1100:
                d.text((70, y), line.strip(), fill=0, font=font)
                y += 44
                line = wd
            else:
                line += " " + wd
        d.text((70, y), line.strip(), fill=0, font=font)
        y += 80
    png = path.with_suffix(".png")
    img.save(png)
    doc = fitz.open()
    page = doc.new_page(width=595, height=340)
    page.insert_image(page.rect, filename=str(png))
    doc.save(str(path))
    doc.close()
    png.unlink()


def _docx(path: Path) -> None:
    import docx

    d = docx.Document()
    d.add_heading("Invoice Approval Policy", level=1)
    d.add_paragraph(PARAS_DOCX[0])
    t = d.add_table(rows=len(TABLE_DOCX), cols=3)
    t.style = "Table Grid"
    for i, row in enumerate(TABLE_DOCX):
        for j, v in enumerate(row):
            t.cell(i, j).text = v
    d.add_paragraph(PARAS_DOCX[1])
    d.save(str(path))


def _html(path: Path) -> None:
    rows = "".join("<tr>" + "".join(f"<{'th' if i == 0 else 'td'}>{v}</{'th' if i == 0 else 'td'}>"
                                    for v in r) + "</tr>" for i, r in enumerate(TABLE_HTML))
    path.write_text(
        f"<html><body><h1>Release Notes</h1><p>{PARAS_HTML[0]}</p><table>{rows}</table>"
        f"<p>{PARAS_HTML[1]}</p></body></html>", encoding="utf-8")


def generate() -> dict[str, dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = {
        "multicolumn.pdf": (_pdf_multicolumn, {"paragraphs": [TITLE] + PARAS_MC, "tables": []}),
        "tables.pdf": (_pdf_tables, {"paragraphs": ["Service Uptime Report"] + PARAS_TBL,
                                     "tables": [TABLE_1, TABLE_2]}),
        "scanned.pdf": (_pdf_scanned, {"paragraphs": PARAS_SCAN, "tables": []}),
        "memo.docx": (_docx, {"paragraphs": ["Invoice Approval Policy"] + PARAS_DOCX,
                                "tables": [TABLE_DOCX]}),
        "notes.html": (_html, {"paragraphs": ["Release Notes"] + PARAS_HTML,
                                "tables": [TABLE_HTML]}),
    }
    truths = {}
    for name, (fn, truth) in spec.items():
        fn(OUT / name)
        write_json(OUT / (name.rsplit(".", 1)[0] + ".truth.json"), truth)
        truths[name] = truth
    return truths



