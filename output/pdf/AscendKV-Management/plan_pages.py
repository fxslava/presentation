"""Typeset model sizing and delivery milestones from the two proposal pages."""
import re
from io import BytesIO

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

INK = "#162D43"
TEAL = "#00796E"
GREY = "#516577"
RULE = "#CCDCE6"


def text_block(text, size, leading, color=INK, face="Arial"):
    text = re.sub(r"\*\*(.*?)\*\*",r"<b>\1</b>",text)
    text = re.sub(r'\[(.*?)\]\((.*?)\)',r'<a href="\2" color="#265FA8"><u>\1</u></a>',text)
    return Paragraph(text,ParagraphStyle("plan", fontName=face,fontSize=size,
                                         leading=leading,textColor=HexColor(color)))


def panel(table, width, schedule, size):
    rows = []
    for line in table.splitlines():
        if line.startswith("|---"):
            continue
        row = []
        for j,cell in enumerate(line.strip("|").split("|")):
            ink = "#FFFFFF" if not rows else TEAL if schedule and j==0 else INK
            face = "Arial-Bold" if not rows or (schedule and j==0) else "Arial"
            row.append(text_block(cell.strip(),size,size*1.22,ink,face))
        rows.append(row)
    fractions = (.194,.374,.432) if schedule else (.389,.284,.327)
    result = Table(rows,[width*n for n in fractions])
    result.setStyle(TableStyle([
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("BACKGROUND",(0,0),(-1,0),INK),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),["#F0F6FA","#FFFFFF"]),
        ("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),6),
        ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
        ("LINEBELOW",(0,-1),(-1,-1),.6,HexColor(RULE)),
        ("LINEBELOW",(0,0),(-1,0),1.6,HexColor(TEAL))
    ]))
    return result


def render(pages,ru):
    target=BytesIO()
    canvas=Canvas(target,pagesize=A4 if ru else (595,842),initialFontName="Arial")
    margin=46 if ru else 45
    width=595-2*margin
    def label(x,y,t,col=GREY,size=9,right=False):
        canvas.setFont("Arial-Bold",size)
        canvas.setFillColor(HexColor(col))
        (canvas.drawRightString if right else canvas.drawString)(x,y,t)

    for number,src in enumerate(pages,9):
        schedule = number==10
        canvas.setLineWidth(.65)
        canvas.setStrokeColor(HexColor(RULE))
        for height in ([794,43] if ru else [796,44]):
            canvas.line(margin,height,595-margin,height)
        if ru:
            label(margin,806,"ASCEND    /    ИССЛЕДОВАНИЕ KV-КЭША",TEAL)
            label(393,806,"10     ПЛАН РАБОТ" if schedule else "09     ЦЕЛЕВЫЕ МОДЕЛИ")
            label(margin,26,"ТЕХНИЧЕСКОЕ ПРЕДЛОЖЕНИЕ     /     TURBOQUANT  /  VQ (E8)  +  KVarN  +  MFlashKV")
            label(514,26,f"{number}  /  12",TEAL)
        else:
            label(margin,808,"ASCEND    /    KV CACHE",TEAL)
            label(550,808,"10    /    DELIVERY PLAN" if schedule else "09    /    TARGET MODELS",right=True)
            label(margin,26,"ENGINEERING PROPOSAL     /     VQ (E8)  +  KVarN  +  MFlashKV",size=8.8)
            label(550,26,f"{number}   /   12",TEAL,right=True)
        title,*blocks=src.strip().split("\n\n")
        title=title.removeprefix("## ")
        label(margin,752,title,INK,min(23,width/stringWidth(title,"Arial-Bold",1)))
        for size in ((11.7,11.5,11.3,11.1,10.9,10.7,10.5,10.3,10.1,9.9) if ru else (12.35,12.15,11.95,11.7,11.5,11.3,11.1,10.9,10.7,10.5,10.3,10.1)):
            items=[]
            y=736
            for t in blocks:
                if t.startswith("### "):
                    y-=4
                    obj=text_block(t[4:],14.1,17,TEAL,"Arial-Bold")
                elif t.startswith("|"):
                    obj=panel(t,width,schedule,min(10.3,size-.55))
                elif t.startswith("*") and not t.startswith("**"):
                    obj=text_block(t[1:-1],10,12.6,GREY,"Arial-Italic")
                else:
                    obj=text_block(t,size,size*1.30)
                y-=obj.wrap(width,842)[1]
                items.append((obj,y))
                y-=8 if ru else 10
            if y>=52:
                break
        assert y>=52, (number,y)
        print("Plan page",number,"size",size,"margin",round(y))
        extra = min(5,max(0,(y-63)/(len(items)-1)))
        for j,(obj,y) in enumerate(items):
            obj.drawOn(canvas,margin,y-extra*j)
        canvas.showPage()
    canvas.save()
    return target.getvalue()
