"""Typeset the four glossary sections from the Markdown proposal."""
from io import BytesIO
import re
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

INK = "#162D43"
TEAL = "#00796E"
RULE = "#CCDCE6"
GREY = "#516577"


def navigation(doc, ru):
    import pymupdf as fitz
    page = doc[0]
    target = BytesIO()
    canvas = Canvas(target, pagesize=tuple(page.rect)[2:], initialFontName="Arial")
    word = "Глоссарий" if ru else "Glossary"
    x = 306 if ru else 282
    y = page.rect.height - (36 if ru else 34)
    canvas.setFont("Arial-Bold",9)
    canvas.setFillColor(HexColor(TEAL))
    canvas.drawCentredString(x, y, word)
    half = canvas.stringWidth(word, "Arial-Bold", 9)/2
    canvas.setStrokeColor(HexColor(TEAL))
    canvas.setLineWidth(0.5)
    canvas.line(x-half, y-1.6, x+half, y-1.6)
    canvas.save()
    with fitz.open(stream=target.getvalue(), filetype="pdf") as layer:
        page.show_pdf_page(page.rect, layer, 0)
    rect, = page.search_for(word)
    page.insert_link({"kind":fitz.LINK_GOTO,"from":rect,"page":11,"to":fitz.Point(0,0)})


def render(markdown, ru):
    sections = markdown.strip().split("\n### ")
    title = sections.pop(0).strip().removeprefix("## ")
    assert len(sections) == 4
    margin = 46 if ru else 45
    target = BytesIO()
    pdf = Canvas(target, pagesize=A4 if ru else (595,842),initialFontName="Arial")
    def label(x,y,t,col=GREY,size=9,right=False):
        pdf.setFont("Arial-Bold",size)
        pdf.setFillColor(HexColor(col))
        (pdf.drawRightString if right else pdf.drawString)(x,y,t)
    pdf.setLineWidth(.65)
    pdf.setStrokeColor(HexColor(RULE))
    for height in ([794,43] if ru else [796,44]):
        pdf.line(margin,height,595-margin,height)
    if ru:
        label(margin,806,"ASCEND    /    ИССЛЕДОВАНИЕ KV-КЭША",TEAL)
        label(393,806,"12     ГЛОССАРИЙ")
        label(margin,26,"ТЕХНИЧЕСКОЕ ПРЕДЛОЖЕНИЕ     /     TURBOQUANT  /  VQ (E8)  +  KVarN  +  MFlashKV")
        label(514,26,"12  /  12",TEAL)
    else:
        label(margin,808,"ASCEND    /    KV CACHE",TEAL)
        label(550,808,"12    /    GLOSSARY",right=True)
        label(margin,26,"ENGINEERING PROPOSAL     /     VQ (E8)  +  KVarN  +  MFlashKV",size=8.8)
        label(550,26,"12   /   12",TEAL,right=True)
    label(margin,752,title,INK,23)
    gap = 22
    width = (595-2*margin-gap)/2

    def typeset(size):
        style=ParagraphStyle("entry",fontName="Arial",fontSize=size,leading=size*1.22,textColor=HexColor(INK))
        groups=[]
        for section in sections:
            heading,*items=section.strip().split("\n\n")
            paragraphs=[]
            for item in items:
                html = re.sub(r"\*\*(.*?)\*\*",r"<b>\1</b>",item)
                html = re.sub(r'\[(.*?)\]\((.*?)\)',r'<a href="\2" color="#265FA8"><u>\1</u></a>',html)
                paragraph=Paragraph(html,style)
                height=paragraph.wrap(width,800)[1]
                paragraphs.append((paragraph,height))
            groups.append((heading,paragraphs))
        return groups

    for size in (10.4,10.2,10,9.8,9.6,9.4,9.2,9):
        groups=typeset(size)
        counts=[len(items)+len(items2)-2 for (_,items),(_,items2) in (groups[:2],groups[2:])]
        heights=[sum(h for _,h in items+items2) for (_,items),(_,items2) in (groups[:2],groups[2:])]
        spaces=[(604-h)/n for h,n in zip(heights,counts)]
        if min(spaces)>=4:
            break
    assert min(spaces)>=4, "Glossary exceeds two columns"
    for column in range(2):
        x=margin+column*(width+gap)
        y=733
        for heading,items in groups[2*column:2*column+2]:
            label(x,y-12,heading,TEAL,12.5)
            pdf.line(x,y-18,x+width,y-18)
            y-=24
            for i,(para,height) in enumerate(items):
                if i:
                    y-=min(11,spaces[column])
                y-=height
                para.drawOn(pdf,x,y)
            y-=18
        assert y+18>=58
    pdf.save()
    return target.getvalue()
