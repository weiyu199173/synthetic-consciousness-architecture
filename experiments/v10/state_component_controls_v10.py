"""Post-hoc component substitution on saved final snapshots; no conclusions from labels."""
from pathlib import Path
import numpy as np,json
R=Path(__file__).parent
src=(R/'dynamic_memory_v10.py').read_text().split("results={'architecture'")[0];ns={'__file__':str(R/'dynamic_memory_v10.py')};exec(src,ns)
A=ns['A'];N=ns['N'];D=ns['D'];CAND=ns['CAND'];prior=ns['prior'];tau=ns['tau'];T=1600
controls=['unchanged','restore_raw_prototypes','neutral_strength','restore_prior_associations','restore_all_memory_parts','clear_working_state','clear_working_state_then_one_pulse_learned','clear_working_state_then_one_pulse_raw']
def run(p,mode):
 q=np.load(p);x=q['x'].copy();f=q['f'].copy();r=q['r'].copy();z=q['z'].copy();w=q['w'].copy();enabled=q['enabled'];tr=q['edge_trace'].copy();P=q['Pmem'].copy();ne=enabled.sum()
 if mode in ('restore_raw_prototypes','restore_all_memory_parts','clear_working_state_then_one_pulse_raw'):P=A.copy()
 if mode in ('neutral_strength','restore_all_memory_parts','clear_working_state_then_one_pulse_raw'):w[:]=1.
 if mode in ('restore_prior_associations','restore_all_memory_parts','clear_working_state_then_one_pulse_raw'):tr[:]=0.
 if mode.startswith('clear_working_state'):x[:]=0.;f[:]=0.;r[:]=0.;z[:]=0.
 if 'then_one_pulse' in mode:
  v=np.random.default_rng(int(q['seed'])+1900000).standard_normal(D).astype(np.float32);z=.8*v/np.linalg.norm(v)
 # Freeze memory adaptation to isolate substitutions; no subsequent random or external input.
 sc=np.where(enabled[CAND],prior+tr,-1e9);i=np.argsort(-sc,axis=1)[:,:6];I=np.take_along_axis(CAND,i,axis=1);W=np.maximum(np.take_along_axis(sc,i,axis=1),0);W=W/np.maximum(W.sum(1,keepdims=True),1e-9)*1.45;W*=enabled[:,None]
 eff=np.clip(w/((w*enabled).sum()/ne),.5,2.);streak=0;longest=0;active=0;peak=0;first=None;last=None;prev=-1;sw=0;seen=set();trace=[]
 for t in range(T):
  damp=1/(1+.035*x.sum());sim=np.maximum(P@z-.08,0);a=np.maximum(0,np.tanh(.34*x+damp*(.55*(x[I]*W).sum(1)+.42*sim*eff+.6*r*np.sqrt(np.maximum(sim,0)))-.4*f-.1*x.sum()/ne))*enabled;f=.94*f+.06*a;r=r+(a-r)/tau
  zz=.88*z+.2*(a@P)/(a.sum()+.25);zz/=max(1.,np.linalg.norm(zz));delta=max(float(np.max(np.abs(a-x))),float(np.max(np.abs(zz-z))));x=a;z=zz;ids=np.flatnonzero(x>=.18);hit=bool(len(ids))
  if hit:
   active+=1;peak=max(peak,len(ids));first=t if first is None else first;last=t;streak+=1;longest=max(longest,streak);seen.update(map(int,ids));d=int(x.argmax());sw+=prev>=0 and d!=prev;prev=d
  else:streak=0;prev=-1
  if t in (0,1,5,10,25,50,100,200,400,800,T-1):trace.append({'tick':t+1,'n':len(ids),'max':float(x.max()),'delta':delta})
 return {'snapshot':p.name,'seed':int(q['seed']),'condition':mode,'ticks':T,'active_ticks':active,'first_active':first,'last_active':last,'longest':longest,'active_end':last==T-1,'peak':peak,'unique_nodes':len(seen),'dominant_switches':sw,'trace':trace}
out=[]
for p in sorted(R.glob('v10-state-*-prototype.npz')):
 for ctrl in controls:
  a=run(p,ctrl);out.append(a);print(p.name,ctrl,a['active_ticks'],a['longest'],a['active_end'],flush=True)
(R/'v10-state-component-controls.json').write_text(json.dumps(out,indent=2))
