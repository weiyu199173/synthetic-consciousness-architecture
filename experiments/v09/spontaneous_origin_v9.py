import json,hashlib,time
from pathlib import Path
import numpy as np
R=Path(__file__).parent
ns={'__file__':str(R/'temporal_longtail_v6_projected.py')}
exec((R/'temporal_longtail_v6_projected.py').read_text().split('# Independent development seeds')[0],ns)
M=ns['M'];G=ns['G'];N,D=M.shape;F=np.load(R/'feedback_embeddings_v7.npy').astype(np.float32);obs=json.loads((R/'feedback_observations_v7.json').read_text());texts=ns['texts']
assert M.shape==(192,384) and F.shape==(12,384)
HASH=hashlib.sha256(M.tobytes()).hexdigest()
P=.025;T=3000;B=32;seeds=list(range(32001,32001+B));names=['bernoulli_tick','poisson_continuous','thermal_first_passage','clustered_branching']
a=np.exp(-1/4);sig=np.sqrt(1-a*a)
def calibrate():
 # Independent fixed innovations and only source event rates (no cognition).
 thresholds=np.arange(1.85,3.01,.05);n=64;steps=8000
 rng=np.random.default_rng(31001);u=np.zeros((len(thresholds),n));count=np.zeros_like(u)
 for t in range(steps):
  u=a*u+sig*rng.standard_normal((1,n))
  hit=np.abs(u)>=thresholds[:,None]
  count+=hit;u[hit]=0
 rates=count.mean(1)/steps;idx=int(np.argmin(np.abs(rates-P)))
 return float(thresholds[idx]),[{'threshold':float(q),'rate':float(v)} for q,v in zip(thresholds,rates)]
threshold,dev=calibrate(); print('DEV threshold',threshold,'rate',min(dev,key=lambda x:abs(x['rate']-P)),flush=True)
def model_events(seed,name,horizon,need=None):
 rng=np.random.default_rng(seed+900000);times=[]
 if name=='poisson_continuous':
  t=0.
  while True:
   t+=rng.exponential(1/P)
   if need is None and t>=horizon:break
   times.append(t)
   if need is not None and len(times)>=need:break
 else:
  tick=0;u=0.;ex=0.;alpha=np.exp(-1/7);branch=.65;base=P*(1-branch)
  while (need is not None and len(times)<need) or (need is None and tick<horizon):
   if name=='bernoulli_tick': cnt=int(rng.random()<P)
   elif name=='thermal_first_passage':
    u=a*u+sig*rng.standard_normal();cnt=int(abs(u)>=threshold)
    if cnt:u=0.
   elif name=='clustered_branching':
    cnt=int(rng.poisson(base+ex));ex=alpha*ex+cnt*branch*(1-alpha)
   else:raise ValueError(name)
   if cnt:
    # Jitter within tick only for affine normalized scheduling; floor recovers tick.
    # Separate independent mark-jitter RNG, so it cannot alter source state.
    times.extend(tick+(np.arange(cnt)+.5)/cnt)
   tick+=1
   if tick>1000000:raise RuntimeError('event budget not reached')
 return np.asarray(times,np.float64)
def schedule(seed,name,matched=False):
 if matched:
  time=model_events(seed,name,None,76)[:76]
  return np.minimum(T-1,np.floor(time[:75]/time[75]*T).astype(int))
 return np.floor(model_events(seed,name,T)).astype(int)
def stats_source(times):
 d=np.diff(times);return {'events':len(times),'mean_interval_tick':float(d.mean()) if len(d) else None,'cv_intervals':float(d.std()/max(d.mean(),1e-9)) if len(d) else None,'nearby_gap_le5_fraction':float((d<=5).mean()) if len(d) else None,'same_tick_pairs':int((d==0).sum())}
# For a given seed/pulse ordinal, all sources/modes use identical direction and cue.
def make_marks(s, length):
 rng=np.random.default_rng(s+1700000);v=rng.standard_normal((length,D)).astype(np.float32);v/=np.linalg.norm(v,axis=1,keepdims=True)
 cue=rng.integers(0,len(F),size=length)
 return v,cue
def simulate(name,matched=False):
 ledgers=[schedule(s,name,matched) for s in seeds];max_events=max(max(map(len,ledgers)),1)
 # Generate marks independently per ordinal, using fixed length across all generators.
 # This ensures cue positions don't change as a function of event count.
 marks=[make_marks(s,512) for s in seeds];assert max_events<512
 events=[[] for _ in range(T)]
 for j,ts in enumerate(ledgers):
  for i,t in enumerate(ts):events[t].append((j,i))
 modes=['random_only','external_only','simultaneous'] if not matched else ['simultaneous']
 C=len(modes);nrow=C*B
 x=np.zeros((nrow,N),np.float32);f=x.copy();r=x.copy();z=np.zeros((nrow,D),np.float32)
 quiet=np.zeros(nrow,int);wide=quiet.copy();streak=quiet.copy();longest=quiet.copy();peak=quiet.copy();unique=np.zeros_like(x,bool);prev=np.full(nrow,-1);sw=np.zeros(nrow,int);cos=np.zeros(nrow,float);onsets=np.zeros(nrow,int);remote_onsets=np.zeros(nrow,int);last_event=np.full(B,-10000);episodes=[[] for _ in range(nrow)];traces=[[] for _ in range(nrow)];joint_only=np.zeros((B,N),bool);joint_time=np.zeros(B,int);joint_count=np.zeros(B,int);joint_events=np.zeros(B,int);event_has_joint=np.zeros(B,bool)
 lastcue=np.full(B,-1);cue_aff_sum=np.zeros(nrow,float);cue_aff_count=np.zeros(nrow,int)
 for t in range(T):
  for j,i in events[t]:
   if last_event[j]>=0 and not matched:joint_events[j]+=event_has_joint[j]
   event_has_joint[j]=False;last_event[j]=t;v,ci=marks[j];e=F[ci[i]];lastcue[j]=ci[i]
   sensory=.7*np.maximum(e@M.T-.15,0)
   for c,mode in enumerate(modes):
    h=c*B+j
    if mode!='random_only':x[h]=np.minimum(.95,x[h]+sensory);z[h]+=.8*e
    if mode!='external_only':z[h]+=.8*v[i]
    z[h]/=max(1,np.linalg.norm(z[h]))
  x,f,z,r=ns['step'](x,f,z,r,.035,.6)
  act=x>=.18;n=act.sum(1);hit=n>0;unique|=act;quiet+=~hit;wide+=n>76;peak=np.maximum(peak,n);onsets+=hit&(streak==0);remote_onsets+=(hit&(streak==0))&np.tile(t-last_event>30,C)
  for j in np.flatnonzero((~hit)&(streak>0)):episodes[j].append(int(streak[j]))
  dom=x.argmax(1);change=hit&(prev>=0)&(dom!=prev)
  sw+=change;cos[change]+=G[prev[change],dom[change]]
  for j in np.flatnonzero(hit&(dom!=prev)):
   if len(traces[j])<80:traces[j].append([int(t),int(dom[j]),int(n[j])])
  prev=np.where(hit,dom,-1);streak=np.where(hit,streak+1,0);longest=np.maximum(longest,streak)
  # Actual last-cue/active-node cosine, not a task correctness metric.
  ci=np.tile(lastcue,C);valid=hit&(ci>=0)
  cue_aff_sum[valid]+=np.einsum('ij,ij->i',F[ci[valid]],M[dom[valid]]);cue_aff_count+=valid
  if not matched:
   jo=act[2*B:]&~(act[:B]|act[B:2*B]);cn=jo.sum(1);joint_only|=jo;joint_time+=cn>0;joint_count+=cn;event_has_joint|=(cn>0)&(t-last_event<=30)
 for j in np.flatnonzero(streak>0):episodes[j].append(int(streak[j]))
 if not matched:joint_events+=event_has_joint
 result={'source':[dict(seed=s,ticks=ts.tolist(),**stats_source(ts)) for s,ts in zip(seeds,ledgers)],'modes':{}}
 for c,mode in enumerate(modes):
  rr=[]
  for j,s in enumerate(seeds):
   h=c*B+j;rr.append({'seed':s,'quiet_fraction':float(quiet[h]/T),'wide_fraction':float(wide[h]/T),'peak_nodes':int(peak[h]),'ever_nodes':int(unique[h].sum()),'longest_contiguous':int(longest[h]),'episodes':episodes[h],'active_at_end':bool(streak[h]),'onsets_after_30_ticks_without_event':int(remote_onsets[h]),'transition_count':int(sw[h]),'mean_transition_semantic_cosine':float(cos[h]/max(1,sw[h])),'mean_active_dominant_last_cue_cosine':float(cue_aff_sum[h]/max(1,cue_aff_count[h])),'dominant_trace_first80':traces[h]})
  ep=[e for row in rr for e in row['episodes']]
  summary={'quiet_mean':float(np.mean([v['quiet_fraction'] for v in rr])),'wide_mean':float(np.mean([v['wide_fraction'] for v in rr])),'peak_mean':float(np.mean([v['peak_nodes'] for v in rr])),'longest_max':int(max(v['longest_contiguous'] for v in rr)),'episode_count':len(ep),'episode_median':float(np.median(ep)) if ep else 0,'episodes_ge100':sum(e>=100 for e in ep),'episodes_ge200':sum(e>=200 for e in ep),'active_at_end':sum(v['active_at_end'] for v in rr),'onsets_after_30_without_event':sum(v['onsets_after_30_ticks_without_event'] for v in rr),'mean_transition_cosine':float(sum(v['transition_count']*v['mean_transition_semantic_cosine'] for v in rr)/max(1,sum(v['transition_count'] for v in rr))),'mean_last_cue_cosine':float(np.mean([v['mean_active_dominant_last_cue_cosine'] for v in rr]))}
  result['modes'][mode]={'summary':summary,'rows':rr}
 if not matched:
  result['paired_joint_only']={'rows':[{'seed':s,'unique_joint_only_nodes':int(joint_only[j].sum()),'joint_only_ticks':int(joint_time[j]),'joint_only_node_ticks':int(joint_count[j]),'events_with_joint_only_within30':int(joint_events[j])} for j,s in enumerate(seeds)],'summary':{'mean_joint_only_ticks':float(joint_time.mean()),'mean_joint_only_node_ticks':float(joint_count.mean()),'mean_distinct_joint_only_nodes':float(joint_only.sum(1).mean()),'events_with_joint_only_within30_total':int(joint_events.sum()),'total_events':int(sum(map(len,ledgers)))}}
 result['source_summary']={key:float(np.mean([v[key] for v in result['source'] if v[key] is not None])) for key in ('events','mean_interval_tick','cv_intervals','nearby_gap_le5_fraction','same_tick_pairs')}
 return result
out={'protocol':'V9 predeclared design','memory_hash':HASH,'N':N,'D':D,'T':T,'seed_count':B,'rate':P,'thermal_threshold':threshold,'thermal_development':dev,'source_names':names,'architecture':'unchanged V6 stable k=.035 gamma=.6','natural':{},'matched_budget':{},'caution':'Synthetic observation vectors, pseudo-random generators, not human biological time or subjective consciousness. Joint-only contrasts same-tick paired controls; no inference of new knowledge.'}
# Zero control: exact recurrence remains at zero with no stimuli.
x=np.zeros((1,N),np.float32);z=np.zeros((1,D),np.float32);f=x.copy();r=x.copy()
for t in range(100):x,f,z,r=ns['step'](x,f,z,r,.035,.6)
assert np.count_nonzero(x)==np.count_nonzero(z)==0
out['zero_control']=True
for mode in ('natural','matched_budget'):
 for name in names:
  start=time.monotonic();v=simulate(name,matched=(mode=='matched_budget'));out[mode][name]=v
  print(mode,name,'source',v['source_summary'],'modes',{m:q['summary'] for m,q in v['modes'].items()},'elapsed',time.monotonic()-start,flush=True)
  if 'paired_joint_only' in v:print('JOINT',name,v['paired_joint_only']['summary'],flush=True)
  (R/'v9-partial.json').write_text(json.dumps(out,ensure_ascii=False))
assert hashlib.sha256(M.tobytes()).hexdigest()==HASH
out['memory_unchanged']=True
(R/'v9-results.json').write_text(json.dumps(out,indent=2,ensure_ascii=False));print('COMPLETE',flush=True)
