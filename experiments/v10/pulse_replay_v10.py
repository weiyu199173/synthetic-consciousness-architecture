"""Post-hoc controlled test from all 36 saved learned memory states, four matched unseen random directions/state, no external input."""
import json,time
from pathlib import Path
import numpy as np
R=Path(__file__).parent
src=(R/'dynamic_memory_v10.py').read_text().split("results={'architecture'")[0];ns={'__file__':str(R/'dynamic_memory_v10.py')};exec(src,ns)
A=ns['A'];N,D=A.shape;CAND=ns['CAND'];prior=ns['prior'];tau=ns['tau'];K=6;T=600;KDIR=4
conditions=['learned_all','raw_all','prototype_only','salience_only','prototype_and_salience_prior_links']
def test(source,condition):
 q=np.load(R/'batch-replay'/f'v10-state-{source}-prototype.npz')
 seeds=q['seed'];seedB=len(seeds);B=seedB*KDIR;idx=np.repeat(np.arange(seedB),KDIR)
 v=[]
 for seed in seeds:
  for rep in range(KDIR):
   rg=np.random.default_rng(int(seed)+2000000+10000*rep)
   v.append(rg.standard_normal(D))
 z=np.array(v,np.float32);z*=.8/np.linalg.norm(z,axis=1,keepdims=True)
 x=np.zeros((B,N),np.float32);f=x.copy();r=x.copy();enabled=q['enabled'][idx]
 proto=condition in ('learned_all','prototype_only','prototype_and_salience_prior_links')
 sal=condition in ('learned_all','salience_only','prototype_and_salience_prior_links')
 links=condition=='learned_all'
 Ps=q['Pmem'][idx] if proto else None;w=q['w'][idx] if sal else np.ones_like(x);tr=q['edge_trace'][idx] if links else 0
 sc=np.where(enabled[:,CAND],prior[None,:,:]+tr,-1e9);i=np.argsort(-sc,axis=2)[:,:,:K];I=np.take_along_axis(np.broadcast_to(CAND,(B,N,24)),i,axis=2);W=np.maximum(np.take_along_axis(sc,i,axis=2),0);W=W/np.maximum(W.sum(2,keepdims=True),1e-9)*1.45;W*=enabled[:,:,None];ix=np.arange(B)[:,None,None]
 ne=enabled.sum(1,keepdims=True);eff=np.clip(w/(np.maximum(.05,(w*enabled).sum(1,keepdims=True)/ne)),.5,2.)
 streak=np.zeros(B,int);longest=streak.copy();total=streak.copy();peak=streak.copy();first=np.full(B,-1);last=first.copy();seen=np.zeros_like(x,bool);prev=first.copy();switch=streak.copy()
 for t in range(T):
  sim=np.maximum((np.einsum('bnd,bd->bn',Ps,z,optimize=True) if proto else z@A.T)-.08,0);damp=1/(1+.035*x.sum(1,keepdims=True));rec=.55*(x[ix,I]*W).sum(2)
  a=np.maximum(0,np.tanh(.34*x+damp*(rec+.42*sim*eff+.6*r*np.sqrt(np.maximum(sim,0)))-.4*f-.10*x.sum(1,keepdims=True)/ne))*enabled
  f=.94*f+.06*a;r=r+(a-r)/tau[None,:];ag=(np.einsum('bn,bnd->bd',a,Ps,optimize=True) if proto else a@A)/(a.sum(1,keepdims=True)+.25)
  z=.88*z+.20*ag;z/=np.maximum(1,np.linalg.norm(z,axis=1,keepdims=True));x=a
  act=x>=.18;n=act.sum(1);hit=n>0;seen|=act;total+=hit;first[hit&(first<0)]=t;last[hit]=t;streak=np.where(hit,streak+1,0);longest=np.maximum(longest,streak);peak=np.maximum(peak,n);dom=x.argmax(1);switch+=hit&(prev>=0)&(prev!=dom);prev=np.where(hit,dom,-1)
 rows=[{'seed':int(seeds[idx[j]]),'direction_id':j%KDIR,'active_ticks':int(total[j]),'longest':int(longest[j]),'first':int(first[j]),'last':int(last[j]),'active_at_end':bool(last[j]==T-1),'peak_nodes':int(peak[j]),'unique_nodes':int(seen[j].sum()),'dominant_switches':int(switch[j])} for j in range(B)]
 return {'summary':{'trial_count':B,'activation_count':int((total>0).sum()),'active_end_count':int((last==T-1).sum()),'longest_max':int(longest.max()),'median_active_ticks':float(np.median(total)),'max_peak_nodes':int(peak.max()),'median_dominant_switches':float(np.median(switch))},'rows':rows}
out={'conditions':conditions,'directions_per_state':KDIR,'ticks':T,'posthoc':True,'memory_frozen_during_test':True,'no_external_and_only_one_random_pulse':True,'results':{}}
for source in ns['sources']:
 out['results'][source]={}
 for condition in conditions:
  t=time.monotonic();v=test(source,condition);out['results'][source][condition]=v;print(source,condition,v['summary'],'elapsed',time.monotonic()-t,flush=True);(R/'v10-pulse-replay-partial.json').write_text(json.dumps(out))
(R/'v10-pulse-replay.json').write_text(json.dumps(out,indent=2))
