"""Diagnostic continuation of exact final-state checkpoints; no further input, compare plastic and frozen salience/association."""
from pathlib import Path
import numpy as np,json
R=Path(__file__).parent;src=(R/'dynamic_memory_v10.py').read_text().split("results={'architecture'")[0];ns={'__file__':str(R/'dynamic_memory_v10.py')};exec(src,ns)
N=ns['N'];CAND=ns['CAND'];prior=ns['prior'];tau=ns['tau'];texts=ns['texts'];T=5000
def run(p,plastic,k=.035):
 q=np.load(p);x=q['x'].copy();f=q['f'].copy();r=q['r'].copy();z=q['z'].copy();w=q['w'].copy();enabled=q['enabled'];tr=q['edge_trace'].copy();P=q['Pmem'];ne=enabled.sum();begin=np.flatnonzero(x>=.18);at_end=[];ntrace=[];seen=set(map(int,begin));allchanges=[];dom=int(x.argmax());switches=0;longest=0;streak=0;quiet=0;lastdelta=0.;wd0=w.copy()
 def graph():
  sc=np.where(enabled[CAND],prior+tr,-1e9);idx=np.argsort(-sc,axis=1)[:,:6];I=np.take_along_axis(CAND,idx,axis=1);W=np.maximum(np.take_along_axis(sc,idx,axis=1),0);W=W/np.maximum(W.sum(1,keepdims=True),1e-9)*1.45;W*=enabled[:,None];return I,W
 I,W=graph();initialI=I.copy()
 for t in range(T):
  if plastic and t%10==0:I,W=graph()
  eff=np.clip(w/((w*enabled).sum()/ne),.5,2.);damp=1/(1+k*x.sum());sim=np.maximum(P@z-.08,0);a=np.maximum(0,np.tanh(.34*x+damp*(.55*(x[I]*W).sum(1)+.42*sim*eff+.6*r*np.sqrt(np.maximum(sim,0)))-.4*f-.1*x.sum()/ne))*enabled
  f=.94*f+.06*a;r=r+(a-r)/tau;zz=.88*z+.2*(a@P)/(a.sum()+.25);zz/=max(1.,np.linalg.norm(zz))
  lastdelta=max(float(np.max(np.abs(a-x))),float(np.max(np.abs(zz-z))))
  x=a;z=zz
  if plastic:w=np.clip(w+.01*x*(2.3-w)-.0015*(w-.65),.35,2.3);tr=np.clip(.997*tr+.025*(x[:,None]*x[CAND]),0,.85)
  ids=np.flatnonzero(x>=.18);seen.update(map(int,ids));hit=bool(len(ids));quiet+=not hit;streak=streak+1 if hit else 0;longest=max(longest,streak);d=int(x.argmax());switches+=hit and d!=dom;dom=d
  if t%100==0 or t==T-1:ntrace.append({'t':t+1,'active_nodes':len(ids),'max_activation':float(x.max()),'max_state_delta':lastdelta,'dominant':d,'dominant_text':texts[d]})
 end=np.flatnonzero(x>=.18);return {'source_snapshot':p.name,'seed':int(q['seed']),'no_further_input':True,'plasticity_continues':plastic,'ticks':T,'begin_count':len(begin),'end_count':len(end),'quiet_ticks':quiet,'longest':longest,'active_end':bool(len(end)),'ever_nodes':len(seen),'dominant_switches':switches,'final_delta':lastdelta,'raw_begin_end_active_overlap':len(set(begin)&set(end)),'final_active_nodes':[{'id':int(i),'text':texts[i],'activation':float(x[i])} for i in end],'weight_change_mean_abs':float(np.abs(w-wd0).mean()),'changed_neighbor_fraction':float((I!=initialI).mean()),'trace':ntrace}
out=[]
for p in sorted(R.glob('v10-state-*-prototype.npz'))+sorted(R.glob('v10-state-*-episodic.npz')):
 for plastic in [True,False]:
  s=run(p,plastic);out.append(s);print(p.name,plastic,'begin/end',s['begin_count'],s['end_count'],'quiet',s['quiet_ticks'],'switch',s['dominant_switches'],'delta',s['final_delta'],flush=True)
(R/'v10-noinput-extension.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
