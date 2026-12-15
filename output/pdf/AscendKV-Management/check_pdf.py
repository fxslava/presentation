from pathlib import Path
import pymupdf as fitz, re,collections,xml.etree.ElementTree as ET
def nums(s,ru):
 s=s.replace('1 048 576','1048576')
 if ru:s=re.sub(r'(?<=\d) (?=\d{3}\b)','',s).replace(',','.')
 else:s=re.sub(r'(?<=\d),(?=\d{3}\b)','',s)
 return collections.Counter(re.findall(r'\d+(?:\.\d+)?',s))
def check(lang):
 pdf=fitz.open(f'Proposal-{lang}.pdf')
 assert len(pdf)==8 and len(pdf.get_toc())==8
 assert sum(len(p.get_links()) for p in pdf)==5
 assert all(pdf.extract_font(f[0])[3] for p in pdf for f in p.get_fonts())
 assert all('�' not in p.get_text() and not p.get_images() for p in pdf)
 if lang=='RU':assert all('ИССЛЕДОВАНИЕ' in p.get_text() for p in pdf)
 print(lang,'embedded fonts',set(f[3] for p in pdf for f in p.get_fonts()))
 return [nums(p.get_text(),lang=='RU') for p in pdf]
for i,(a,b) in enumerate(zip(check('EN'),check('RU'))):
 assert a==b,(i+1,a-b,b-a)
