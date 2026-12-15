from pathlib import Path
import os,re,sys
os.chdir(Path(__file__).resolve().parent)
import figures
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph,Table,TableStyle
from reportlab.lib.colors import HexColor

import xml.etree.ElementTree as ET
from figures import N,G,E,L,P,S
fonts=Path(os.environ.get('FONT_DIR','C:/Windows/Fonts'))
for tag,file in [('Arial','arial'),('Arial-Bold','arialbd'),('Arial-Italic','ariali'),('Arial-BoldItalic','arialbi')]:
 fm.registerFont(TTFont(tag,str(fonts/(file+'.ttf'))))
fm.registerFontFamily('Arial',normal='Arial',bold='Arial-Bold',italic='Arial-Italic',boldItalic='Arial-BoldItalic')
w,h=A4
m=46; width=w-2*m
lang=sys.argv[1]
ru=lang=='RU'
assert lang in ('EN','RU','NOTE','EN-reference','RESULTS')
note=lang=='NOTE'
stem='E8-verification' if note else f'Proposal-{lang}'
if lang == 'EN':
 from publish_en import publish
 publish()
 sys.exit()
if lang == 'RESULTS':
 from results import publish
 publish()
 sys.exit()
from io import BytesIO
target = f'{stem}.pdf' if note else BytesIO()
pdf=Canvas(target,pagesize=A4,initialFontName='Arial')
pdf.setTitle("E8 technical verification" if note else 'Сжатие KV-кэша для ИИ-агентов на Ascend при контексте 1 млн токенов' if ru else 'KV Cache Compression for 1M-Token Agent Workloads on Ascend')
pdf.setAuthor('Ascend KV engineering proposal')
def rule(y):
 pdf.setStrokeColor(HexColor(L));pdf.line(m,y,w-m,y)
def small(x,y,t,col=G):
 pdf.setFont('Arial-Bold',9);pdf.setFillColor(HexColor(col));pdf.drawString(x,y,t)
def par(s,size,lead,color=N,font='Arial',pre=0,post=9):
 global y
 s=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',s)
 s=re.sub(r'\[(.*?)\]\(#.*?\)',r'<font color="#265FA8"><u>\1</u></font>',s)
 s=re.sub(r'\[(.*?)\]\((.*?)\)',r'<a href="\2" color="#265FA8"><u>\1</u></a>',s)
 p=Paragraph(s,ParagraphStyle('p',fontName=font,fontSize=size,leading=lead,textColor=HexColor(color)))
 y-=p.wrap(width,h)[1]+pre
 p.drawOn(pdf,m,y);y-=post
for j,page in enumerate(Path(f'{stem}.md').read_text(encoding='utf8').split('\n---\n')[:8]):
 y=h-65
 small(m,h-36,'ASCEND    /    ИССЛЕДОВАНИЕ KV-КЭША' if ru else 'ASCEND    /    KV CACHE RESEARCH',E)
 small(w-202,h-36,'TECHNICAL VERIFICATION' if note else (['01     ЗАДАЧА И ЦЕЛИ','02     СИНТЕТИЧЕСКИЙ ТЕСТ','03     КАЧЕСТВО ОТВЕТОВ','04     РЕАЛИЗАЦИЯ','05     ДЕКОДИРОВАНИЕ','06     БЮДЖЕТ ПАМЯТИ','07     ЗАПИСЬ ПРИ PREFILL','08     КРИТЕРИИ ПРИЁМКИ'] if ru else ['01     SCOPE AND TARGETS','02     SYNTHETIC RETRIEVAL','03     TASK QUALITY','04     IMPLEMENTATION','05     SPARSE DECODE','06     MEMORY BUDGET','07     PREFILL WRITES','08     ACCEPTANCE TESTS'])[j])
 rule(h-48);rule(43);small(m,26,'ТЕХНИЧЕСКОЕ ПРЕДЛОЖЕНИЕ     /     TURBOQUANT  /  VQ (E8)  +  KVarN  +  MFlashKV' if ru else 'ENGINEERING PROPOSAL     /     TURBOQUANT  /  VQ (E8)  +  KVarN  +  MFlashKV');small(w-76,26,'1  /  1' if note else f'{j+1}  /  12',E)
 for t in page.strip().split('\n\n'):
  if j==0 and t.startswith(('[Глоссарий](', '[Glossary](')):
   continue  # Rendered in the page header by glossary.navigation.
  if note and t.startswith('## '):par(t[3:],13.4,16,E,'Arial-Bold',5,5)
  elif t.startswith('### '):par(t[4:],14.6,18,E,'Arial-Bold',9,7)
  elif t.startswith('#'):
   title=t.lstrip('# ');pdf.bookmarkPage(str(j));pdf.addOutlineEntry(title,str(j))
   par(title,(23 if ru else 26) if j==0 else min(23,width/fm.stringWidth(title,'Arial-Bold',1)),30,N,'Arial-Bold',0,13)
  elif t.startswith('!'):
   d=ET.parse(t.split('(')[1][:-1]).getroot()
   z=width/960;y-=6
   pdf.saveState();pdf.translate(m,y);pdf.scale(z,z)
   for e in d:
    a=e.attrib;v=lambda k:float(a[k])
    pdf.setFillColor(HexColor(a.get('fill',N)))
    if e.tag.endswith('rect'):pdf.rect(float(a.get('x',0)),-float(a.get('y',0))-v('height'),v('width'),v('height'),stroke=0,fill=1)
    elif e.tag.endswith('line'):
     pdf.setStrokeColor(HexColor(a['stroke']));pdf.setLineWidth(v('stroke-width'))
     pdf.setDash([] if a['stroke-dasharray']=='none' else list(map(float,a['stroke-dasharray'].split(','))))
     pdf.line(v('x1'),-v('y1'),v('x2'),-v('y2'))
    elif e.tag.endswith('text'):
     face='Arial-Bold' if a['font-weight']=='bold' else 'Arial'
     pdf.setFont(face,v('font-size'))
     tw=fm.stringWidth(e.text,face,v('font-size'))
     left=v('x')-tw*dict(start=0,middle=.5,end=1)[a['text-anchor']]
     if left < -1 or left+tw>961:print('OVER',e.text,left,tw)
     {'middle':pdf.drawCentredString,'start':pdf.drawString,'end':pdf.drawRightString}[a['text-anchor']](v('x'),-v('y'),e.text)
   pdf.restoreState();y-=float(d.attrib['height'])*z+9
  elif t.startswith(('*Sources', '*Figure','*Report','*Рисунок','*Отчёт')):par(t[1:-1],10.2,14.1,G,'Arial-Italic',1,11)
  elif t.startswith('|'):
   rows=[[s.strip() for s in r.strip('|').split('|')] for r in t.splitlines() if '---' not in r]
   table=Table(rows,[width-173,80,93],rowHeights=23)
   table.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'Arial'),('FONTNAME',(0,0),(-1,0),'Arial-Bold'),('ALIGN',(1,0),(-1,-1),'RIGHT'),('TEXTCOLOR',(0,0),(-1,-1),HexColor(N)),('BACKGROUND',(0,0),(-1,0),HexColor(P)),('LINEBELOW',(0,0),(-1,-1),.5,HexColor(L)),('VALIGN',(0,0),(-1,-1),'MIDDLE')]))
   y-=table.wrap(width,h)[1];table.drawOn(pdf,m,y);y-=6
  elif note:par(t,10.6,13.6,post=6)
  else:par(t,11.1 if ru else 11.7,15.4 if ru else 16.9)
 print(j+1,round(y))
 pdf.showPage()
pdf.save()
if not note:
 import pymupdf as fitz
 from results import add_appendix
 with fitz.open(stream=target.getvalue(),filetype='pdf') as body:
  add_appendix(body,lang)
if '--proof' in sys.argv:
 import pymupdf as fitz
 out=Path('../../../tmp/pdfs');out.mkdir(parents=True,exist_ok=True)
 doc=fitz.open(f'{stem}.pdf')
 for j,p in enumerate(doc):
  p.get_pixmap(matrix=fitz.Matrix(0.85,0.85)).save(out/f'{lang}{j}.png')
  assert not p.get_images()
