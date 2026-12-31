import json,numpy as np
from pathlib import Path
R=Path(__file__).parent;A=np.concatenate([np.load(R/'memory_embeddings_v10.npy'),np.load(R/'feedback_embeddings_v7.npy')]);Q=np.load(R/'query_embeddings_v10.npy');groups=[g for g,items in json.load(open(R/'memory_corpus_v10.json'))['groups'].items() for _ in items]+['episodic']*12
qgroups=[x[0] for x in json.load(open(R/'query_corpus_v10.json'))]
out={}
for p in sorted((R/'batch-replay').glob('*.npz')):
 q=np.load(p);S=[]
 for j,s in enumerate(q['seed']):
  eff=np.clip(q['w'][j]/q['w'][j,q['enabled'][j]].mean(),.5,2.);pm=q['Pmem'][j];rr={}
  for name,mat,w in [('raw_unweighted',A,np.ones(len(A))),('learned_prototype_unweighted',pm,np.ones(len(A))),('raw_weighted',A,eff),('learned_prototype_weighted',pm,eff)]:
   score=(Q@mat.T)*w[None,:];score[:,~q['enabled'][j]]=-1e9;top=np.argsort(-score,axis=1)[:,:3];rr[name]=sum(any(groups[i]==g for i in row) for g,row in zip(qgroups,top))
  S.append({'seed':int(s),**rr})
 out[p.name]={'rows':S,'mean':{n:float(np.mean([v[n] for v in S])) for n in S[0] if n!='seed'}}
 print(p.name,out[p.name]['mean'])
(R/'v10-retrieval-control.json').write_text(json.dumps(out,indent=2))
