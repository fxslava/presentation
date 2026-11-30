from pathlib import Path
from urllib.request import urlopen, Request
from concurrent.futures import ThreadPoolExecutor
from bs4 import BeautifulSoup
from pypdf import PdfReader
import json
import truststore
truststore.inject_into_ssl()

OUT=Path('review_build'); OUT.mkdir(exist_ok=True)
def fetch(item):
    name,url=item
    data=urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=90).read()
    if name.endswith('.pdf'):
        (OUT/name).write_bytes(data)
        text='\n'.join(p.extract_text() or '' for p in PdfReader(OUT/name).pages)
    else:
        text=BeautifulSoup(data,'html.parser').get_text(' ',strip=True)
    (OUT/(name+'.txt')).write_text(text,encoding='utf-8')
    return name,len(data)
if __name__=='__main__':
    urls=[('oscar.pdf','https://arxiv.org/pdf/2605.17757'),('kvarn','https://arxiv.org/html/2606.03458v1'),('deepseek','https://arxiv.org/html/2606.19348'),('turboquant','https://arxiv.org/html/2504.19874v1')]
    with ThreadPoolExecutor(4) as ex:
        print(list(ex.map(fetch,urls)))
