"""Publish the partial results on pages 3 and 4 of the supplied English layout."""
from io import BytesIO
from pathlib import Path
import hashlib
import re
import pymupdf as fitz
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph


def publish():
    template = Path("Proposal-EN-refined.pdf")
    assert hashlib.sha256(template.read_bytes()).hexdigest() == "76b7e76037400ecdfe8d5e73302cd3613a68698bd42a525e166a469c5308b970"
    pages = Path("Proposal-EN.md").read_text(encoding="utf8").split("\n---\n")
    doc = fitz.open(template)
    # Change only the total in the original page-number strings.
    for i, page in enumerate(doc, 1):
        old = f"({i}   /   8)".encode()
        new = f"({i}   /   10)".encode()
        stream, = page.get_contents()
        data = doc.xref_stream(stream)
        assert data.count(old) == 1
        doc.update_stream(stream, data.replace(old, new).replace(b"522.4858 26 Tm", b"517.48 26 Tm"))
    # Keep the original illustrations, other paragraphs and link annotations.
    for index, start, stop, top, bottom in [(2, 4, 9, 414, 780), (3, 6, 7, 575, 655)]:
        page = doc[index]
        region = fitz.Rect(43, top, 552, bottom)
        page.add_redact_annot(region, fill=False)
        page.apply_redactions(images=0, graphics=0)
        data = BytesIO()
        layer = Canvas(data, pagesize=(595, 842), initialFontName="Arial")
        y = 842 - top
        for text in pages[index].strip().split("\n\n")[start:stop]:
            heading = text.startswith("### ")
            text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text.removeprefix("### "))
            text = text.replace("[Appendix A](#appendix-a-longbench-v1-results)", '<font color="#265FA8"><u>Appendix A</u></font>')
            style = ParagraphStyle("block", fontName="Arial-Bold" if heading else "Arial",
                                   fontSize=16.65 if heading else 12.52,
                                   leading=20 if heading else 17.28,
                                   textColor=HexColor("#00776d" if heading else "#163049"))
            para = Paragraph(text, style)
            y -= para.wrap(505, 842)[1]
            assert y >= 842-bottom, (index, y)
            para.drawOn(layer, 45, y)
            y -= 11
        layer.save()
        overlay = fitz.open(stream=data.getvalue(), filetype="pdf")
        page.show_pdf_page(page.rect, overlay, 0)
    from results import add_appendix
    add_appendix(doc, "EN")
