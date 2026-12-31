"""Post-hoc scale control: same events/directions/cues and fixed graph, compare N=192,512 with original global damping and normalized inhibition."""
from pathlib import Path
import numpy as np,json
R=Path(__file__).parent;src=(R/'dynamic_memory_v10.py').read_text().split("results={'architecture'")[0];ns={'__file__':str(R/'dynamic_memory_v10.py')};exec(src,ns)
M0=ns['old'];F=ns['F'];B=ns['B'];seeds=ns['seeds'];T=ns['T'];tail=ns['tail'];D=384
def run(source,N,k):
 M=M0[:N];S=M@M.T;np.fill_diagonal(S,-np.inf);I=np.argsort(-S,axis=1)[:,:6];W=np.maximum(np.take_along_axis(S,I,axis=1),0)+.05;W=W/W.sum(1,keepdims=True)*1.45
 tau=np.exp(np.random.default_rng(68001).uniform(np.log(5),np.log(160),N)).astype(np.float32)
 ts=[ns['times'](s,source) for s in seeds];marks=[ns['marks'](s) for s in seeds];events=[[] for _ in range(T+tail)]
 for j,v in enumerate(ts):
  for i,t in enumerate(v):events[t].append((j,i))
 x=np.zeros((B,N),np.float32);f=x.copy();r=x.copy();z=np.zeros((B,D),np.float32);quiet=np.zeros(B,int);wide=quiet.copy();longest=quiet.copy();streak=quiet.copy();tailactive=quiet.copy();end=quiet.copy();ep=[[] for _ in seeds]
 for t in range(T+tail):
  for j,i in events[t]:
   v,ci=marks[j];e=F[ci[i]];x[j]=np.minimum(.95,x[j]+.7*np.maximum(e@M.T-.15,0));z[j]+=.8*(e+v[i]);z[j]/=max(1,np.linalg.norm(z[j]))
  damp=1/(1+k*x.sum(1,keepdims=True));sim=np.maximum(z@M.T-.08,0);drive=.42*sim;rec=.55*(x[:,I]*W[None,:,:]).sum(2);local=.6*r*np.sqrt(np.maximum(sim,0))
  a=np.maximum(0,np.tanh(.34*x+damp*(rec+drive+local)-.4*f-.10*x.mean(1,keepdims=True)));f=.94*f+.06*a;r=r+(a-r)/tau[None,:];ag=(a@M)/(a.sum(1,keepdims=True)+.25);z=.88*z+.20*ag;z/=np.maximum(1,np.linalg.norm(z,axis=1,keepdims=True));x=a
  n=(x>=.18).sum(1);hit=n>0
  if t<T:quiet+=~hit;wide+=n>=.4*N
  else:tailactive+=hit
  for j in np.flatnonzero((~hit)&(streak>0)):ep[j].append(int(streak[j]))
  streak=np.where(hit,streak+1,0);longest=np.maximum(longest,streak)
 for j in np.flatnonzero(streak>0):ep[j].append(int(streak[j]))
 return {'N':N,'k':k,'quiet_mean':float((quiet/T).mean()),'wide_mean':float((wide/T).mean()),'longest_max':int(longest.max()),'median_episode':float(np.median([a for e in ep for a in e])),'episodes_ge100':sum(a>=100 for e in ep for a in e),'tail_active_mean':float(tailactive.mean()),'rows':[{'seed':s,'quiet':float(quiet[j]/T),'longest':int(longest[j]),'episodes':ep[j]} for j,s in enumerate(seeds)]}
out={}
for source in ns['sources']:
 out[source]={}
 for label,N,k in [('192_original',192,.035),('512_original',512,.035),('512_scaled_inhibition',512,.035*192/512)]:
  v=run(source,N,k);out[source][label]=v;print(source,label,{k:v[k] for k in v if k!='rows'},flush=True)
 (R/'v10-scale-partial.json').write_text(json.dumps(out))
(R/'v10-scale-diagnostic.json').write_text(json.dumps(out,indent=2))
