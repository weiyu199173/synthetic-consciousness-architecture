import numpy as np,json,hashlib
from pathlib import Path
R=Path(__file__).parent;src=(R/'temporal_longtail_v6_projected.py').read_text().split('# Independent development seeds')[0];ns={'__file__':str(R/'temporal_longtail_v6_projected.py')};exec(src,ns)
M=ns['M'];N,D=M.shape;hash0=hashlib.sha256(M.tobytes()).hexdigest();obs=json.loads((R/'feedback_observations_v7.json').read_text());F=np.load(R/'feedback_embeddings_v7.npy');assert F.shape==(12,D)
# Three previously observed persistent local attractors; no intervening input while constructing checkpoint.
origin=[6012,6016,6035];x,f,z,r=ns['init'](origin)
for _ in range(800):x,f,z,r=ns['step'](x,f,z,r,.05,.9)
old_mask=x>=.18;assert np.all(old_mask.sum(1)==2),old_mask.sum(1)
np.savez(R/'v7-attractor-checkpoint.npz',x=x,f=f,z=z,r=r,origins=origin,old_mask=old_mask)
# 12 replicates per attractor, four random event times in 200-tick window.
# Same times/semantic selection/random orientation across all compared modes.
Nrep=12;B=len(origin)*Nrep;srcid=np.repeat(np.arange(len(origin)),Nrep);base=[a[srcid].copy() for a in [x,f,z,r]];old=old_mask[srcid]
events={}
for j in range(B):
 rng=np.random.default_rng(18001+j);t=sorted(rng.choice(np.arange(1,200),4,replace=False).tolist())
 for v in t:
  d=rng.standard_normal(D).astype(np.float32);d/=np.linalg.norm(d);events[(j,v)]=(int(rng.integers(0,len(F))),d)
def run(mode,amp=1.6,post=1800):
 x,f,z,r=[a.copy() for a in base];trace=[[] for _ in range(B)];last=np.argmax(x,1)
 def record(t,before):
  active=before>=.18;dom=before.argmax(1)
  for j in np.flatnonzero((active.sum(1)>0)&(dom!=last)):
   if len(trace[j])<60:trace[j].append({'tick':t,'active_nodes':int(active[j].sum()),'dominant_memory':ns['texts'][int(dom[j])]})
  last[:]=np.where(active.sum(1)>0,dom,-1)
 for t in range(200):
  if mode!='control':
   for j in range(B):
    if (j,t) not in events:continue
    i,noise=events[(j,t)]
    if mode in ('semantic_feedback','sensory_feedback'):v=F[i]
    elif mode=='random_meaning':v=noise
    else:
     v=F[i]+noise;v=v/max(np.linalg.norm(v),1e-9)
    z[j]+=amp*v;z[j]/=max(1,np.linalg.norm(z[j]))
    if mode in ('sensory_feedback','sensory_both'):
     x[j]=np.minimum(.95,x[j]+.7*np.maximum(M@F[i]-.15,0))
  x,f,z,r=ns['step'](x,f,z,r,.05,.9);record(t,x)
 p=z@M.T;n2=(z*z).sum(1,keepdims=True);quiet_run=np.zeros(B,int);no_old_run=np.zeros(B,int);last_old=np.full(B,-1);maxquiet=np.zeros(B,int);maxpeak=np.zeros(B,int);newseen=np.zeros_like(old);oldreturn=np.zeros(B,int);recent_old=np.zeros(B,int);recent_active=np.zeros(B,int)
 for t in range(post):
  x,f,p,n2,r=ns['step_proj'](x,f,p,n2,r,.05,.9);mask=x>=.18;n=mask.sum(1);old_action=(mask&old).any(1);quiet_run=np.where(n==0,quiet_run+1,0);maxquiet=np.maximum(maxquiet,quiet_run);no_old_run=np.where(~old_action,no_old_run+1,0);last_old[old_action]=t;maxpeak=np.maximum(maxpeak,n);newseen|=mask&~old;record(200+t,x)
  if t>=post-200:recent_old+=old_action;recent_active+=n>0
 return [{'origin_seed':int(origin[srcid[j]]),'replicate':j%Nrep,'mode':mode,'old_memory_ids':np.flatnonzero(old[j]).tolist(),'event_observations':[{'tick':i,'text':obs[events[(j,i)][0]]} for i in range(200) if (j,i) in events] if mode in ['semantic_feedback','both','sensory_feedback','sensory_both'] else [],'old_attractor_absent_last_200':bool(recent_old[j]==0),'all_memory_quiet_last_200':bool(recent_active[j]==0),'old_active_fraction_last_200':float(recent_old[j]/200),'active_fraction_last_200':float(recent_active[j]/200),'max_quiet_run_post_feedback':int(maxquiet[j]),'post_feedback_peak_nodes':int(maxpeak[j]),'new_memory_nodes_reached':int(newseen[j].sum()),'last_old_tick_post':int(last_old[j]),'dominant_changes':trace[j]} for j in range(B)]
res={}
for mode in ['semantic_feedback','random_meaning','sensory_feedback','sensory_both']:
 out=run(mode);sm={'n':len(out),'old_absent_last_200':sum(a['old_attractor_absent_last_200'] for a in out),'all_quiet_last_200':sum(a['all_memory_quiet_last_200'] for a in out),'mean_old_active_tail':float(np.mean([a['old_active_fraction_last_200'] for a in out])),'mean_new_memories_reached_post':float(np.mean([a['new_memory_nodes_reached'] for a in out])),'mean_peak_nodes_post':float(np.mean([a['post_feedback_peak_nodes'] for a in out]))};res[mode]={'summary':sm,'rows':out};print(mode,sm,flush=True);(R/'v7b-feedback-partial.json').write_text(json.dumps(res,indent=2))
assert hashlib.sha256(M.tobytes()).hexdigest()==hash0
(R/'v7b-feedback-results.json').write_text(json.dumps({'memory_unchanged':True,'selected_development_attractor_seeds':origin,'replicates_per_origin':Nrep,'intervention_window_ticks':200,'post_intervention_no_input_ticks':1800,'pulse_amplitude':1.6,'sensory_activation_formula':'x+=0.7*max(M@feedback-.15,0), capped .95; existing activation never reset','matched_event_schedule':True,'external_observation_embeddings_shape':list(F.shape),'results':res,'note':'external simulated text observations, not real sensor events; exploratory selected persistent attractors, not independent population estimate'},indent=2))
print('COMPLETE')
