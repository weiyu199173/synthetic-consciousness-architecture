import numpy as np,time,statistics,json
from pathlib import Path
from lite_v12 import *
R=Path(__file__).parent; M=np.load(R/'embeddings.npy')
q=M[10]; z=np.load(R/'state-00.npy')
r={}
for n in [584,5840,58400]:
 # Repeat existing content solely for CPU scale stress, not retrieval quality.
 x=np.tile(M,(n//len(M),1));f={'raw':lambda:raw_route(x,q),'static':lambda:static_route(x,q),'lite':lambda:lite_route(x,q,z)}
 for fn in f.values():fn()
 for name,fn in f.items():
  ts=[]
  for j in range(60):
   a=time.perf_counter_ns();fn();ts.append((time.perf_counter_ns()-a)/1e6)
  r[f'{n}:{name}']=dict(median_ms=statistics.median(ts),p90_ms=sorted(ts)[53])
(R/'timing-scale.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
