from pathlib import Path
import pymupdf as fitz, re,collections,xml.etree.ElementTree as ET
def nums(s,ru):
 s=s.replace('1 048 576','1048576')
 if ru:s=re.sub(r'(?<=\d) (?=\d{3}\b)','',s).replace(',','.')
 else:s=re.sub(r'(?<=\d),(?=\d{3}\b)','',s)
 return collections.Counter(re.findall(r'\d+(?:\.\d+)?',s))
def source(lang):
 def svg(match):
  return ' '.join(ET.parse(match.group(1)).getroot().itertext())
 md=Path(f'Proposal-{lang}.md').read_text(encoding='utf8')
 md=re.sub(r'!\[.*?\]\((.*?)\)',svg,md)
 md=re.sub(r'\[(.*?)\]\(.*?\)',r'\1',md)
 return md.replace('*','').split('\n---\n')

def check(lang):
 pdf=fitz.open(f'Proposal-{lang}.pdf')
 pages=source(lang)
 assert len(pdf)==len(pages)==12
 glossary = Path(f'Proposal-{lang}.md').read_text(encoding='utf8').split('\n---\n')[-1]
 assert len(re.findall(r'^\*\*',glossary,re.M))==28
 assert len(re.findall(r'^### ',glossary,re.M))==4
 assert set(re.findall(r'\]\((https://[^)]+)\)',glossary))=={a['uri'] for a in pdf[11].get_links()}
 assert [a[2] for a in pdf.get_toc()]==list(range(1,13))
 assert pdf.get_toc()[-1][1]==pages[-1].strip().splitlines()[0].lstrip('# ')
 assert any(item.get('page')==11 for item in pdf[0].get_links())
 assert any(item.get('page')==10 for item in pdf[2].get_links())
 assert all(re.search(rf'{i} +/ +12',p.get_text('blocks')[1][4]) for i,p in enumerate(pdf,1))
 assert all("VQ (E8)  +  KVarN  +  MFlashKV" in p.get_text("blocks")[1][4] for p in pdf)
 if lang=='RU':
  assert all('ИССЛЕДОВАНИЕ' in p.get_text() for p in pdf)
 else:
  import hashlib
  assert hashlib.sha256(Path("Proposal-EN-refined.pdf").read_bytes()).hexdigest()=='76b7e76037400ecdfe8d5e73302cd3613a68698bd42a525e166a469c5308b970'
 # A single hyperlink can occupy two lines and create multiple annotations.
 raw_pages=Path(f'Proposal-{lang}.md').read_text(encoding="utf8").split("\n---\n")
 assert sum(len(re.findall(r'\]\((https://[^)]+)\)',src)) for src in raw_pages)==16
 for i,(page,src) in enumerate(zip(pdf,raw_pages),1):
  expected=set(re.findall(r'\]\((https://[^)]+)\)',src))
  actual={a['uri'] for a in page.get_links() if a.get('uri')}
  assert expected==actual,(lang,i,expected^actual)
 for i,p in enumerate(pdf):
  used={s['font'] for b in p.get_text('dict')['blocks'] for l in b['lines'] for s in l['spans']}
  embedded={f[3].split('+')[-1] for f in p.get_fonts() if pdf.extract_font(f[0])[3]}
  assert used<=embedded,(lang,i+1,used-embedded)
  assert '�' not in p.get_text() and not p.get_images()
  body=' '.join(b[4] for b in p.get_text('blocks')[2:])
  tokens=lambda t:collections.Counter(re.findall(r'\w+|[%°×≥≤]',t))
  assert tokens(body)==tokens(pages[i]),(lang,i+1)
 print(lang,'PDF and Markdown checked against each other, including figures.')

check('EN')
check('RU')
# The Russian edition follows the original bilingual reference.
for i,(en,ru) in enumerate(zip(source('EN-reference'),source('RU'))):
 a,b=nums(en,False),nums(ru,True)
 assert a==b,(i+1,a-b,b-a)
