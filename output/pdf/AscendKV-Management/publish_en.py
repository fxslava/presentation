"""Apply the approved edits to the supplied English layout and append the plan and evidence."""
from io import BytesIO
from pathlib import Path
import hashlib
import re
import pymupdf as fitz
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph


# Page and paragraph numbers are zero-based. The protected artwork, tables and
# original link regions stay in place outside the text bands below.
BANDS = [
    (0, 1, 6, 140, 540, 12.52, 16.9),
    (1, 7, 8, 719, 782, 12.52, 17.28),
    (2, 4, 9, 414, 780, 12.52, 17.28),
    (3, 4, 5, 449, 534, 12.52, 17.28),
    (3, 6, 7, 575, 655, 12.52, 17.28),
    (4, 1, 2, 108, 178, 12.52, 16.9),
    (5, 1, 2, 108, 190, 12.52, 17.28),
    (5, 6, 8, 607, 780, 12.52, 17.28),
    (7, 1, 2, 102, 171, 11.1, 15.2),
    (7, 4, 5, 289, 361, 11.1, 15.2),
    (7, 11, 12, 725, 786, 11.1, 15.2),
]


def fit_paragraphs(texts, top, bottom, size, leading):
    for step in range(10):
        blocks = []
        for text in texts:
            heading = text.startswith("### ")
            text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text.removeprefix("### "))
            text = text.replace("[Appendix A](#appendix-a-longbench-v1-results)", '<font color="#265FA8"><u>Appendix A</u></font>')
            style = ParagraphStyle("block", fontName="Arial-Bold" if heading else "Arial",
                                   fontSize=16.65 if heading else size-step*0.1,
                                   leading=20 if heading else leading-step*0.14,
                                   textColor=HexColor("#00776d" if heading else "#163049"))
            para = Paragraph(text, style)
            blocks.append((para,para.wrap(505,842)[1]))
        spare = bottom-top-sum(height for _,height in blocks)
        if spare >= 8*(len(blocks)-1):
            gap = min(16,spare/max(1,len(blocks)-1))
            return blocks,gap
    raise ValueError(f"Text does not fit band {top}–{bottom}")


def publish():
    template = Path("Proposal-EN-refined.pdf")
    assert hashlib.sha256(template.read_bytes()).hexdigest() == "76b7e76037400ecdfe8d5e73302cd3613a68698bd42a525e166a469c5308b970"
    pages = Path("Proposal-EN.md").read_text(encoding="utf8").split("\n---\n")
    doc = fitz.open(template)
    for i, page in enumerate(doc, 1):
        old = f"({i}   /   8)".encode()
        new = f"({i}   /   12)".encode()
        stream, = page.get_contents()
        data = doc.xref_stream(stream)
        assert data.count(old) == 1
        footer = b"ENGINEERING PROPOSAL     /     E8 VQ  +  KVarN  +  FlashKV"
        assert data.count(footer) == 1
        data = data.replace(footer, rb"ENGINEERING PROPOSAL     /     VQ \(E8\)  +  KVarN  +  MFlashKV")
        if i == 2:
            # Three-bit L24 phase error, from the original four-length sweep.
            assert data.count(b"(4.60\\003)") == 1
            data = data.replace(b"(4.60\\003)",b"(4.57\\003)")
        doc.update_stream(stream, data.replace(old, new).replace(b"522.4858 26 Tm", b"517.48 26 Tm"))
        bands = [band for band in BANDS if band[0] == i-1]
        if not bands:
            continue
        data = BytesIO()
        layer = Canvas(data, pagesize=(595,842),initialFontName="Arial")
        for index,start,stop,top,bottom,size,leading in bands:
            page.add_redact_annot(fitz.Rect(43,top,552,bottom),fill=False)
            texts = pages[index].strip().split("\n\n")[start:stop]
            blocks,gap = fit_paragraphs(texts,top,bottom,size,leading)
            y = 842-top
            for para,height in blocks:
                y -= height
                para.drawOn(layer,45,y)
                y -= gap
        page.apply_redactions(images=0,graphics=0)
        layer.save()
        with fitz.open(stream=data.getvalue(),filetype="pdf") as overlay:
            page.show_pdf_page(page.rect,overlay,0)
    from results import add_appendix
    add_appendix(doc, "EN")
