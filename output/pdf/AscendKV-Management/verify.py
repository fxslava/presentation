from pathlib import Path
import json,re,math
from statistics import mean
D=json.loads(Path('data.json').read_text(encoding='utf8'))
rows=Path('report-rows.txt').read_text(encoding='utf8').splitlines()
def nums(s):return [float(x) for x in re.findall(r'\d+\.?\d*',s.replace(',',''))]
def row(name):return next(l for l in rows if name in l).split('|')[1:-1]
r=[]
for line in rows:
 c=line.split('|')[1:-1]
 if 'Gosset' in line or 'Leech' in line or 'Scalar (Lloyd' in line:
  b=int(nums(c[0])[0])
  r.append([('LM'+str(b) if 'Scalar' in line else 'E8' if 'Gosset' in line else 'L24'),b,100*nums(c[5])[0],*[nums(x)[0] for x in c[6:9]],*nums(c[4])])
import csv
with open('retrieval-sweep.csv',newline='') as f:
 sweep=list(csv.DictReader(f))
assert len(r)==len(D['retrieval'])==9 and len(sweep)==36
for a,summary in zip(D['retrieval'],r):
 assert a==summary
 mode={'E8':'lloydmax_e8','L24':'lloydmax_e24'}.get(a[0],'lloydmax')
 runs=[x for x in sweep if x['mode']==mode and int(x['bit_width'])==a[1]]
 assert len(runs)==4
 x,=[v for v in runs if int(v['context_length'])==1048576]
 assert int(x['compressed_slots'])==262144 and int(x['total_needles'])==16
 assert int(x['needles_found'])/16==float(x['mean_needle_recall_at_128'])==a[2]/100
 for j,(k,precision) in enumerate(zip(['mean_needle_absolute_rank','mean_spearman_rho','counterfactual_rope_phase_error_deg'],[1,6,2]),3):
  assert round(mean(float(t[k]) for t in runs),precision)==summary[j],(mode,k)
for bits, hits in [(2,[7,11,12]),(3,[11,12,12]),(4,[12,12,12])]:
 group=[a for a in D['retrieval'] if a[1]==bits]
 assert [a[0] for a in group]==['LM'+str(bits),'E8','L24']
 assert [a[2]*16/100 for a in group]==hits
assert [(128-32*b)/128 for b in D['budget']['formats'][1][3:1:-1]]==[0.25,0.375]
for a in D['qa']:
 c=row(a[0].lower())
 assert [nums(x)[0] for x in c[3:7]]==[200]+a[1:]
for i in [1,2]:
 assert round(mean([a[i] for a in D['qa']]+nums(row('multifieldqa_en')[3+i])),2)==61.74
for name,p,lo,hi,m in D['budget']['formats']:
 k=r[6] if m==1 else r[1]
 assert [p,lo,hi]==[(k[i]+r[1][i])/2 for i in [1,6,7]]
tq,base=[nums(x)[0] for x in row('Qwen3.5-9B')[4:6]]
assert round(base/tq,2)==1.16
tq,base=[nums(x)[0] for x in row('640.00 MiB')[2:4]]
assert tq>base and round(tq/base,2)==1
tq,base=[nums(x)[0] for x in row('TTFT (Average')[1:3]]
assert round(tq/base,1)==47.1
assert [nums(x)[0] for x in row('TPOT (Average')[1:3]]==[24.4,24.3]
# One logical 16-bit copy per model, with the original history compression.
tokens=1048576
gib=2**30
main=(43*128+21*tokens//4+20*tokens//128)*512*2/gib
index=21*tokens//4*128*2/gib
glm=tokens*78*(512+64)*2/gib
sizes=[main,index,main+index,(main+index)/4,main/8+index,glm,main*0.75,glm*0.75]
assert [round(x,2) for x in sizes]==[5.41,1.31,6.72,1.68,1.99,87.75,4.06,65.81]
assert [8*64-w for w in [160,744,753]]==[352,-232,-241]
assert [8*128-w for w in [744,753]]==[280,271]
for lang in ['EN','RU']:
 pages=Path(f'Proposal-{lang}.md').read_text(encoding='utf8').split('\n---\n')
 sizing=pages[8].replace(',','.')
 for size in sizes:
  assert f'{size:.2f}' in sizing, (lang,size)
 assert all(str(n) in sizing for n in [352,232,241,280,271])
 assert ('1,024' if lang=='EN' else '1 024') in pages[8]
 assert all(term in pages[i] for i in [0,9] for term in ('VQ (E8)','KVarN','MFlashKV'))
 assert '8 × 64' in pages[8] and all('8 × 128' in pages[i] for i in [0,9])
 assert all(term in pages[i] for i in [0,8,9] for term in ('GLM-5.2','DeepSeek-V4-Flash'))
 assert all(term in pages[9] for term in ('2027','910B','950PR','DeepSeek-V4-Flash','KVarN','FlashKV','LM4','E8'))
print('Checked retrieval, multi-hop QA, English QA means, timing, budgets and deployment estimates.')
