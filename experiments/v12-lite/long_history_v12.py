"""Frozen additional diagnostic: 12 cases x 3 delays x 5 arms; 8 random draws.
No language-model calls in this file. Measure source recovery and latent persistence only.
"""
import json,time,statistics,hashlib
from pathlib import Path
import numpy as np
from lite_v12 import *
# reuse the pinned actual encoder without rerunning prepare
path=Path(__file__).parent
src=(path/'prepare_v12.py').read_text().split('rng=random.Random(20270101)')[0]
exec(compile(src,'encoder excerpt','exec'))
records=json.loads((path/'records.json').read_text());cases=json.loads((path/'cases.json').read_text());M=np.load(path/'embeddings.npy')
topics=['scheduling a backup','setting a window size','replacing a desk lamp','reviewing a weather chart','choosing a coffee filter','calculating a shipping fee','correcting a page layout','checking a clock','finding a cable','cleaning a keyboard','moving a file','adjusting a calendar']
questions=enc([c['query'] for c in cases]); obs=enc(topics); hist=enc([x for c in cases for x in c['history']]).reshape(12,3,-1)
rows=[]; zbytes=[]
for n in [0,4,16,64]:
 for c in cases:
  i=c['id'];q=questions[i];seq=[*hist[i]]
  rr=np.random.default_rng(22100+i)
  seq.extend(obs[j] for j in rr.integers(0,len(obs),size=n)); seq=np.array(seq)
  target=next(j for j,r in enumerate(records) if r['id']==c['target'])
  arms={'raw':raw_route(M,q),'recent_static':static_route(M,unit(.45*q+.55*np.mean(seq[-3:],axis=0))),'full_static_pool':static_route(M,unit(.45*q+.55*np.mean(seq,axis=0)))}
  for noise in [0,.06]:
   for seed in ([0] if noise==0 else range(8)):
    z=np.zeros(M.shape[1]);r=np.random.default_rng(220000+i*100+seed)
    for a in seq:z=state_step(z,a,r,noise=noise)
    arms[f'lite_noise_{noise}_{seed}']=lite_route(M,q,z)
  for arm,ids in arms.items():rows.append(dict(case=i,delay=n,arm=arm,found=target in ids,rank=ids.index(target)+1 if target in ids else None))
(path/'long-history-rows.json').write_text(json.dumps(rows,indent=2))
for n in [0,4,16,64]:
 print('delay',n)
 for arm in ['raw','recent_static','full_static_pool','lite_noise_0_0','lite_noise_0.06']:
  a=[r for r in rows if r['delay']==n and (r['arm']==arm or (arm=='lite_noise_0.06' and r['arm'].startswith(arm+'_')))]
  print(arm,sum(r['found'] for r in a),'/',len(a),'MRR',round(sum(1/r['rank'] if r['rank'] else 0 for r in a)/len(a),3))
print('latent size float32 bytes',M.shape[1]*4)
