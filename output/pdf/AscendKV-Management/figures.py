from pathlib import Path
import math,json,html
D=json.loads(Path('data.json').read_text(encoding='utf8'))
B=D['budget']
N='#162D43'; G='#516577'; L='#CFDCE4'; S='#265FA8'; E='#00796E'; F='#AA510B'; V='#75538F'; W='#FFFFFF'
P='#EDF3FA'; T='#E3F4EF'; A='#FFF0DF'; H='#F2F5F7'
out=[]
def rect(x,y,w,h,c):out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def txt(x,y,s,size=21,c=N,b=0,a='start'):
 out.append(f'<text x="{x}" y="{y}" font-family="Arial" font-size="{size}" fill="{c}" font-weight="{("bold" if b else "normal")}" text-anchor="{a}">{html.escape(str(s))}</text>')
def line(x,y,u,v,c=L,w=2,d=''):
 out.append(f'<line x1="{x}" x2="{u}" y1="{y}" y2="{v}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{d or "none"}"/>')
def arrow(x,y,u,v,c=G):
 line(x,y,u,v,c,2.5)
 t=math.atan2(v-y,u-x)
 for q in [t+.55,t-.55]:line(u,v,u-10*math.cos(q),v-10*math.sin(q),c,3)
def center(x,y,s,z=21,c=N,b=0):txt(x,y,s,z,c,b,'middle')
def right(x,y,s,z=21,c=N,b=0):txt(x,y,s,z,c,b,'end')
def save(n,h):
 p=Path('figures/EN');p.mkdir(parents=True,exist_ok=True)
 (p/(n+'.svg')).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{h}" viewBox="0 0 960 {h}"><rect width="960" height="{h}" fill="#FFFFFF"/>\n'+'\n'.join(out)+'</svg>',encoding='utf8')
 out.clear()
def node(x,y,w,title,sub,col,bg):
 rect(x,y,w,83,bg);rect(x,y,w,4,col);center(x+w/2,y+35,title,23,col,1);center(x+w/2,y+64,sub,19)
def label(x,y,s,c=G):txt(x,y,s,18,c,1)
label(0,22,'PREFILL  /  TARGET DESIGN');right(957,22,'TurboQuant infrastructure · K2V2',19,E,1)
node(0,41,203,'TurboQuant','K and V rotation',S,P)
node(231,41,212,'KVarN','Variance scaling',V,'#F3EFF7')
node(471,41,219,'E8 VQ','2-bit keys and values',E,T)
node(718,41,242,'Paged KV cache','Codes + scales in HBM',E,T)
for x in [203,443,690]:arrow(x,83,x+25,83)
arrow(839,124,839,205,E)
label(0,182,'SPARSE DECODE');label(311,182,'PREDICTIVE PREFETCH',F)
node(0,208,256,'Sparse indexer','Current query → top-k',N,H)
node(310,208,313,'FlashKV predictor','History or early indexing',F,A)
node(677,208,283,'E8 dequantization','Predicted misses',F,A)
arrow(623,249,674,249,F);arrow(819,291,819,351,F)
node(677,354,283,'FlashKV page pool','FP16 page reuse',F,A)
node(310,354,313,'Final top-k validation','Completion of missing pages',N,H)
node(0,354,256,'Attention','Selected pages only',N,H)
line(128,291,128,321,N);line(128,321,467,321,N);arrow(467,321,467,351,N)
arrow(677,396,626,396,F);arrow(310,396,259,396,N)
save('01-system',446)
for x,s in [(0,'Codec'),(84,'Bits per coordinate'),(278,'GLM estimate, bits'),(532,'Recall@128'),(798,'Phase')]:label(x,24,s)
right(958,24,'Rank',18,G,1)
for i,(name,b,r,rank,rho,phase,lo,hi) in enumerate(D['retrieval']):
 y=66+i*44
 c=S if name.startswith('LM') else E if name=='E8' else V
 if i==1:rect(0,y-29,960,42,T)
 if i%3==0:line(0,y-31,960,y-31)
 txt(4,y,name,22,c,1);center(168,y,b)
 rect(278,y-16,110,14,H);rect(278,y-16,b*22,14,c);rect(278+b*22,y-16,(hi-b)*22,14,'#B6C7D2')
 line(278+lo*22,y-19,278+lo*22,y+1,N,2)
 txt(401,y,f'{lo:.2f}–{hi:.2f}',20)
 rect(533,y-16,149,14,H);rect(533,y-16,r*1.49,14,c)
 right(773,y,f'{r:.2f}%',20,c,1);right(855,y,f'{phase:.2f}°',20);right(957,y,f'{rank:,.1f}',20)
line(0,445,960,445)
txt(1,476,'Storage scale 0–5 bits per coordinate',19,G,1);txt(532,476,'Recall scale 0–100%',19,G,1)
txt(1,506,'Color shows payload. Gray extends to the upper estimate. The tick marks the lower estimate.',19,G)
save('02-retrieval',517)
for x,s,c in [(0,'LongBench v1',G),(498,'FP16',G),(610,'LM4',S),(714,'E8',E),(815,'E8 − FP16',N)]:label(x,25,s,c)
for k in range(50,71,5):
 x=177+14*k-700;line(x,49,x,246,L,1);center(x,269,k,18,G)
for i,(s,f,l,e) in enumerate(D['qa']):
 y=80+i*67
 txt(0,y+7,s,22,N,1)
 for j,(v,c) in enumerate([(f,G),(l,S),(e,E)]):
  yy=y+(j-1)*15;x=177+(v-50)*14
  line(177,yy,x,yy,c,3);rect(x-5,yy-5,10,10,c)
  right(553+j*104,y+7,f'{v:.2f}',22,c,1)
 right(916,y+7,f'−{f-e:.2f}',23,N,1)
center(316,295,'F1 score',19,G,1)
line(0,311,960,311)
label(0,348,'TWO-PASSAGE EXAMPLE');txt(0,383,'Unchanged rank, lower weight',19,N,1)
for j,gap in enumerate([2,1]):
 y=325+41*j;p=1/(1+math.exp(-gap))
 txt(355,y+23,f'Gap = {gap}',20);rect(459,y,385,30,L);rect(459,y,385*p,30,E);right(952,y+23,f'{100*p:.1f}%',22,E,1)
save('03-quality',407)
label(0,23,'INTERMEDIATE VALIDATION',S);label(501,23,'PREFERRED TARGET',E)
for j,(name,p,lo,hi,m) in enumerate(B['formats']):
 x=j*501;c=[S,E][j];bg=[P,T][j]
 rect(x,42,459,122,bg);rect(x,42,459,5,c)
 txt(x+18,80,name,28,c,1);txt(x+131,79,['LM4 keys + E8 values','E8 keys + E8 values'][j],21)
 txt(x+18,115,f'{lo:g}–{hi:g} bits with metadata',21)
 txt(x+18,145,f'{4-hi:g}–{4-lo:g} bits available',21,c,1)
 arrow(x+230,164,x+230,198,c)
node(0,201,459,'Effect of key precision','No offline calibration · K2V4 control',S,P)
node(501,201,459,'KVarN for keys and values','Online scaling · no offline calibration',E,T)
line(230,284,230,426,S);line(731,284,731,303,E);line(731,412,731,426,V)
line(731,302,480,302,E);arrow(480,302,480,424,E)
arrow(731,303,731,326,V)
node(501,329,459,'OSCAR for V if quality falls short','Offline calibration per checkpoint',V,'#F3EFF7')
txt(12,351,'Baselines',20,G);txt(12,380,'FP16 and LM4',20,G)
line(230,426,731,426,N);arrow(479,426,479,454,N)
rect(0,457,960,62,N);center(480,496,'QA and agent validation   →   Peak KV memory ≤ 25%   →   FlashKV throughput test',22,W,1)
save('04-recovery',522)
def block(x,y,w,s,c,fg=W,z=19):
 rect(x,y,w,37,c);center(x+w/2,y+25,s,z,fg,1)
label(0,23,'ILLUSTRATIVE NPU SCHEDULE');right(956,23,'Execution order only · no timing scale',19,G)
arrow(150,47,954,47)
for i,(title,wait,work) in enumerate([('Direct unpacking',303,'A, B, C, D'),('Temporal reuse',192,'C, D'),('Two-layer lookahead',111,'D')]):
 y=90+182*i
 txt(0,y,'0'+str(i+1)+'   '+title,23,N,1)
 right(957,y,['Empty page pool','A and B already resident','A and B resident · C predicted · D missed'][i],19,G)
 y+=18
 txt(0,y+26,'Model',19,G,1);txt(0,y+74,'Page decoding',18,G,1)
 block(150,y,223,'Layers n−2, n−1',H,N)
 block(376,y,123,'Top-k',S)
 block(502,y,wait,'Wait',A,F)
 block(505+wait,y,145,'Attention',N)
 if i==0:txt(157,y+74,'Pending selection',19,G)
 elif i==1:block(261,y+48,220,'A, B ready',A,F)
 else:
  block(150,y+48,108,'Forecast',F)
  block(261,y+48,124,'C ready',E)
  block(388,y+48,109,'X unused',H,G)
 block(502,y+48,wait,work,E)
 arrow(500,y+33,500,y+49,S);arrow(503+wait,y+50,503+wait,y+36,N)
 txt(151,y+114,['Reconstruction of A–D begins after final selection.','Reuse of A and B limits reconstruction to C and D.','The miss on D delays attention after final selection.'][i],19,G)
 line(0,y+135,960,y+135)
save('05-flashkv',619)
unit=B['tokens']*B['dim']*2/8/2**20
assert unit==32
cap=4*unit
label(0,22,'PER LAYER AND KV HEAD  /  1,048,576 TOKENS');right(960,22,'MiB',19,G,1)
for i,(name,p,meta) in enumerate([('FP16',16,0),('LM4',4,.5),('K4V2',3,.75),('K2V2',2,1)]):
 y=50+57*i
 c=[G,S,E,E][i]
 txt(0,y+24,name,22,c,1)
 rect(119,y,43*p,32,c);center(119+43*p/2,y+23,int(p*unit),20,W,1)
 if meta:
  rect(119+43*p,y,43*meta,32,'#AFC1CF')
  if p+meta<4:rect(119+43*(p+meta),y,43*(4-p-meta),32,'#F1B878')
  txt(354,y+24,f'{int(p*unit)} payload + {int(meta*unit)} metadata',20)
 right(958,y+24,['512 total','16 over limit','8 free','32 free'][i],21,[G,S,F,F][i],1)
line(291,40,291,264,N,2,'5,4')
txt(291,289,'128 MiB cap for 4×',20,N,1)
line(0,307,960,307)
label(0,342,'PAGE POOL CAPACITY');right(958,342,'Before padding, scratch and FP16 reserves',19,G)
for i,(name,p,lo,hi,m) in enumerate(B['formats']):
 y=368+66*i
 txt(0,y+21,name,22,E,1)
 a,b=[(4-x)*unit for x in (hi,lo)]
 rect(120,y,384,24,H);rect(120,y,a*8,24,F);rect(120+a*8,y,(b-a)*8,24,'#F1B878')
 txt(534,y+21,f'{a:g}–{b:g} MiB',21,F,1)
 n=2**20/(B['page']*B['dim']*2*m)
 right(958,y+21,f'{int(a*n)}–{int(b*n)} '+['V pages','KV pairs'][i],21,N,1)
for j in range(4):center(120+j*128,484,str(j*16),18,G)
r=B['protected_tokens_example']*B['dim']*4/1024
rect(0,504,960,51,H);center(480,537,f'Example FP16 reserve   /   4 sink + 128 recent tokens cost {r:g} KiB extra for K and V.',20,N,1)
save('06-memory',558)
f,l,e=[sum(a[i] for a in D['qa'])/3 for i in [1,2,3]]
assert [round(x,2) for x in [f,l,e,f-e]]==[63.77,64.03,61.04,2.73]
assert round(100*(3.96+3.35)/(3*(f-e)))==89
a,b=json.loads(Path('control.json').read_text())
assert [round(100*(b[k]/a[k]-1),2) for k in ('logit_mse','output_mse')]==[-24.86,25.32]


label(0,23,'FRESH LM4 PREFILL');right(958,23,'Illustration only · no timing scale',19,G)
arrow(150,44,951,44)
for j,title in enumerate(['A   Immediate write','B   Deferred write','C   Partial overlap']):
 y=89+126*j
 txt(0,y,title,22,N,1)
 right(955,y,['Same stream','Completion before first read','Compute and HBM contention'][j],19,G)
 y+=10
 txt(0,y+25,'Model',19,G,1);txt(0,y+69,'KV stream',19,G,1)
 block(150,y,100,'K/V',S)
 if not j:
  block(254,y,203,'Encoding + write',E);block(461,y,344,'Attention + downstream layers',P,N)
  txt(155,y+70,'Idle',19,G)
  x=810
 else:
  w=344 if j==1 else 400
  block(254,y,w,'Attention + downstream layers',P,N)
  x=603 if j==1 else 810
  if j==2:block(658,y,147,'Wait',A,F)
  arrow(251,y+32,251,y+49,S)
  block(254,y+45,249 if j==1 else 551,'Encoding + write',E)
  if j==1:line(503,y+64,x-3,y+64,E)
  arrow(x-3,y+64,x-3,y+33,E)
 block(x,y,141,'First read',N)
 if j<2:line(0,y+93,960,y+93)
save('07-prefill',440)

# Russian SVGs retain real text and use the same coordinates and data as English.
import re,xml.etree.ElementTree as ET
translations = dict(row.split('|') for row in Path('labels-ru.txt').read_text(encoding='utf8').splitlines() if row)
ET.register_namespace('','http://www.w3.org/2000/svg')
dest=Path('figures/RU');dest.mkdir(exist_ok=True)
for path in Path('figures/EN').glob('*.svg'):
 tree=ET.parse(path)
 for t in tree.getroot():
  if not t.tag.endswith('text'):continue
  s=t.text
  if s in translations:t.text=translations[s]
  elif re.search(r'\d\.\d',s):t.text=s.replace(',',' ').replace('.',',')
 tree.write(dest/path.name,encoding='utf-8')
