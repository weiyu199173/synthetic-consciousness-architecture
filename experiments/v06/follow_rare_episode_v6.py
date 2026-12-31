import numpy as np,json
from pathlib import Path
R=Path(__file__).parent;src=(R/'temporal_longtail_v6_projected.py').read_text().split('# Independent development seeds')[0];ns={'__file__':str(R/'temporal_longtail_v6_projected.py')};exec(src,ns)
seeds=[6012,6016,6035];x,f,z,r=ns['init'](seeds);p=z@ns['M'].T;n2=(z*z).sum(1,keepdims=True);ep=[[] for _ in seeds];start=[None]*len(seeds);peak=[0]*len(seeds);seen=[set() for _ in seeds];maxnorm=np.zeros(len(seeds));trace=[[] for _ in seeds];prev=[-1]*len(seeds);T=5000
for t in range(T+1):
 for j in range(len(seeds)):
  active=np.flatnonzero(x[j]>=.18);n=len(active);hit=n>0
  if hit and start[j] is None:start[j]=t;peak[j]=0;seen[j]=set()
  if hit:
   peak[j]=max(peak[j],n);seen[j].update(active.tolist());dom=int(x[j].argmax())
   if dom!=prev[j]:trace[j].append({'t':t,'node':dom,'text':ns['texts'][dom],'active':n});prev[j]=dom
  else:
   if start[j] is not None:ep[j].append({'first':start[j],'last':t-1,'duration':t-start[j],'peak':peak[j],'unique':len(seen[j]),'censored':False});start[j]=None
   prev[j]=-1
 x,f,p,n2,r=ns['step_proj'](x,f,p,n2,r,.05,.9)
for j in range(len(seeds)):
 if start[j] is not None:ep[j].append({'first':start[j],'last':T,'duration':T-start[j]+1,'peak':peak[j],'unique':len(seen[j]),'censored':True})
out=[{'seed':s,'qualifier':'selected exploratory development seeds, no new external input or disturbance','episodes':ep[j],'dominant_transitions':trace[j]} for j,s in enumerate(seeds)]
(R/'v6-extended-examples-5000.json').write_text(json.dumps(out,indent=2))
for d in out:print(d['seed'],d['episodes'])
