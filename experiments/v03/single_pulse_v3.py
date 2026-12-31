# Isolate exactly one non-semantic pulse. Use same trained network and freeze
# its weights during this causal probe; no new sensory input or pulses.
import json,sqlite3,numpy as np
from pathlib import Path
R=Path(__file__).parent;D=json.loads((R/'memory_corpus.json').read_text())
texts=[t for v in D['groups'].values() for t in v];V=np.load(R/'memory_embeddings.npy')[:48];S=V@V.T;np.fill_diagonal(S,-np.inf);N=48;I=np.argsort(-S,axis=1)[:,:6]
W=(np.maximum(np.take_along_axis(S,I,axis=1),0)+.05);W=W/W.sum(axis=1,keepdims=True)*1.45
with sqlite3.connect(R/'semantic_memory_checkpoint.sqlite') as db:
 rows=db.execute('SELECT dst,slot,src,weight FROM association ORDER BY dst,slot').fetchall()
J=np.array([r[2] for r in rows]).reshape(N,6);L=np.array([r[3] for r in rows]).reshape(N,6);assert np.array_equal(I,J)
def run(node,weights,budget):
 x=np.zeros(N);x[node]=.8;f=np.zeros(N);m=f.copy();lt=f.copy();seen=set();last=-1;chain=[];ever=[];peak=0
 for t in range(121):
  active=np.flatnonzero(x>=.18)
  if len(active):
   ever.append(t);seen.update(active.tolist());peak=max(peak,len(active));k=int(x.argmax())
   if k!=last:chain.append({'tick':t,'node':k,'text':texts[k]});last=k
  else:last=-1
  inc=(weights*x[I]).sum(1)
  if budget:inc*=np.minimum(1,1.35/weights.sum(1))
  x=np.maximum(0,np.tanh(.34*x+.70*inc-.40*f-.10*x.mean()+(.10*m+.07*lt if budget else 0)))
  f=.94*f+.06*x
  if budget:m=.83*m+.17*x;lt=.997*lt+.003*x
 return {'initial_node':node,'active_ticks':len(ever),'last_active_tick':max(ever or [-1]),'nodes_reached':len(seen),'peak_nodes':peak,'transitions':len(chain)-1,'dominant_sequence':chain,'still_active_at_120':120 in ever}
out={}
for mode,w,b in [('initial_fixed',W,False),('learned_frozen',L,False),('learned_budget',L,True)]:
 rows=[run(i,w,b) for i in range(N)]
 out[mode]={'summary':{k:float(np.mean([r[k] for r in rows])) for k in ['active_ticks','last_active_tick','nodes_reached','peak_nodes','transitions','still_active_at_120']},'rows':rows}
(R/'single-pulse-v3-results.json').write_text(json.dumps(out,indent=2))
for mode,d in out.items():
 print(mode,d['summary'])
 if mode=='initial_fixed':
  best=max([r for r in d['rows'] if not r['still_active_at_120']],key=lambda r:r['transitions'])
  print('Longest switching extinguishing example:',best)
