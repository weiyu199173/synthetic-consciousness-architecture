import json,time,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).parent;old=np.load(R/'memory_embeddings_v10.npy').astype(np.float32);F=np.load(R/'feedback_embeddings_v7.npy').astype(np.float32);A=np.concatenate([old,F]);A.setflags(write=False);N,D=A.shape;N0=512;FNUM=len(F);assert (N,D)==(524,384)
corpus=json.loads((R/'memory_corpus_v10.json').read_text());groups=[g for g,t in corpus['groups'].items() for _ in t]+['episodic']*FNUM;texts=[v for g,t in corpus['groups'].items() for v in t]+json.loads((R/'feedback_observations_v7.json').read_text())
Q=np.load(R/'query_embeddings_v10.npy').astype(np.float32);qgroups=[x[0] for x in json.loads((R/'query_corpus_v10.json').read_text())]
H=hashlib.sha256(A.tobytes()).hexdigest();G=A@A.T;np.fill_diagonal(G,-np.inf);CAND=np.argsort(-G,axis=1)[:,:24];prior=np.maximum(np.take_along_axis(G,CAND,axis=1),0)+.05;G=A@A.T
tau=np.exp(np.random.default_rng(68001).uniform(np.log(5),np.log(160),N)).astype(np.float32)
T=2000;tail=400;B=12;seeds=list(range(42001,42001+B));K=6;P=.025
sources=['bernoulli_tick','thermal_first_passage','clustered_branching'];modes=['fixed','salience','association','prototype','episodic']
def times(seed,source):
 rng=np.random.default_rng(seed+900000);r=[];t=0;u=0.;ex=0.;alpha=np.exp(-1/7);a=np.exp(-1/4);sig=np.sqrt(1-a*a)
 while len(r)<51:
  if source=='bernoulli_tick':n=int(rng.random()<P)
  elif source=='thermal_first_passage':
   u=a*u+sig*rng.standard_normal();n=int(abs(u)>=2.)
   if n:u=0.
  else:
   n=int(rng.poisson(P*.35+ex));ex=alpha*ex+n*.65*(1-alpha)
  if n:r.extend(t+(np.arange(n)+.5)/n)
  t+=1
 return np.minimum(T-1,np.floor(np.array(r[:50])/r[50]*T).astype(int))
def marks(seed):
 rng=np.random.default_rng(seed+1700000);v=rng.standard_normal((512,D)).astype(np.float32);v/=np.linalg.norm(v,axis=1,keepdims=True);return v,rng.integers(0,FNUM,512)
base_idxs=np.argsort(-np.where(CAND<N0,prior,-1e9),axis=1)[:,:K];base_neighbors=np.take_along_axis(CAND,base_idxs,axis=1)
def simulate(source,mode):
 weight_on=mode!='fixed';link_on=mode in ('association','prototype','episodic');proto_on=mode in ('prototype','episodic');new_on=mode=='episodic'
 ts=[times(s,source) for s in seeds];ev=[[] for _ in range(T+tail)];mk=[marks(s) for s in seeds]
 for j,times0 in enumerate(ts):
  for i,t in enumerate(times0):ev[t].append((j,i))
 enabled=np.zeros((B,N),bool);enabled[:,:N0]=True;new_time=np.full((B,FNUM),-1,int);x=np.zeros((B,N),np.float32);f=x.copy();r=x.copy();z=np.zeros((B,D),np.float32);w=np.ones_like(x);tr=np.zeros((B,N,24),np.float32);Pmem=np.broadcast_to(A,(B,N,D)).copy() if proto_on else None
 ix=np.arange(B)[:,None,None];degree_prior=np.broadcast_to(prior,(B,N,24));count=np.zeros_like(x);quiet=np.zeros(B,int);wide=np.zeros(B,int);peak=np.zeros(B,int);streak=np.zeros(B,int);longest=np.zeros(B,int);tailactive=np.zeros(B,int);tailstreak=np.zeros(B,int);taillong=np.zeros(B,int);prev=np.full(B,-1);episodes=[[] for _ in seeds];paths=[[] for _ in seeds];unique=np.zeros_like(x,bool);edge_updates=np.zeros(B,int);lastI=None;changed_steps=np.zeros(B,float);graph_checks=0;prototype_updates=np.zeros(B,int)
 def graph():
  # Only already present memories can be selected as neighbours. Candidate pool
  # fixed to 24 semantic neighbours. Dynamic edge score reorders active top 6.
  valid=enabled[:,CAND];score=np.where(valid,degree_prior+(tr if link_on else 0),-1e9)
  pidx=np.argsort(-score,axis=2)[:,:,:K];I=np.take_along_axis(np.broadcast_to(CAND,(B,N,24)),pidx,axis=2)
  sc=np.maximum(np.take_along_axis(score,pidx,axis=2),0);W=sc/np.maximum(sc.sum(2,keepdims=True),1e-9)*1.45;W*=enabled[:,:,None]
  return I,W.astype(np.float32)
 I,W=graph()
 for t in range(T+tail):
  for j,i in ev[t]:
   vec,ci=mk[j];e=F[ci[i]];changes=False
   if new_on and not enabled[j,N0+ci[i]]:enabled[j,N0+ci[i]]=True;new_time[j,ci[i]]=t;changes=True
   pm=Pmem[j] if proto_on else A
   if proto_on:
    # Context is a retrievable prototype, not replacement of raw statement.
    affinity=pm@e;eligible=np.flatnonzero((x[j]>.10)&(affinity>.22)&enabled[j])
    if len(eligible):
     selected=eligible[np.argsort(-(x[j,eligible]*affinity[eligible]))[:8]]
     context=.72*e+.28*z[j];context/=max(1e-9,np.linalg.norm(context))
     rate=(.05*x[j,selected]/max(.18,float(x[j,selected].max())))[:,None]
     pm[selected]=(1-rate)*pm[selected]+rate*context
     pm[selected]/=np.maximum(1e-9,np.linalg.norm(pm[selected],axis=1,keepdims=True));prototype_updates[j]+=len(selected)
    # Gentle anchor to immutable raw record, guarding identity while permitting motion.
    pm[:]=(1-.0015)*pm+.0015*A;pm[:]/=np.maximum(1e-9,np.linalg.norm(pm,axis=1,keepdims=True))
   x[j]=np.minimum(.95,x[j]+.7*np.maximum(pm@e-.15,0)*enabled[j]);z[j]+=.8*(e+vec[i]);z[j]/=max(1,np.linalg.norm(z[j]))
   if changes:I,W=graph()
  if link_on and t%10==0:
   NI,NW=graph()
   if lastI is not None:edge_updates+=((NI!=lastI).any(2)&enabled).sum(1)
   changed_steps+=((~(NI[:,:,:6,None]==base_neighbors[None,:,None,:]).any(3))&enabled[:,:,None])[:,:N0].sum((1,2))/(N0*K);graph_checks+=1
   I,W=NI,NW;lastI=NI.copy()
  ne=enabled.sum(1,keepdims=True)
  eff=np.clip(w/(np.maximum(.05,(w*enabled).sum(1,keepdims=True)/ne)),.5,2.) if weight_on else np.ones_like(x)
  damp=1/(1+.035*x.sum(1,keepdims=True));sim=np.maximum((np.einsum('bnd,bd->bn',Pmem,z,optimize=True) if proto_on else z@A.T)-.08,0);drive=.42*sim*eff
  rec=.55*(x[ix,I]*W).sum(2);local=.6*r*np.sqrt(np.maximum(sim,0));act=np.maximum(0,np.tanh(.34*x+damp*(rec+drive+local)-.4*f-.10*x.sum(1,keepdims=True)/ne))*enabled
  f=.94*f+.06*act;r=r+(act-r)/tau[None,:]
  ag=(np.einsum('bn,bnd->bd',act,Pmem,optimize=True) if proto_on else act@A)/(act.sum(1,keepdims=True)+.25)
  z=.88*z+.20*ag;z/=np.maximum(1,np.linalg.norm(z,axis=1,keepdims=True));x=act
  if weight_on:w=np.clip(w+.01*x*(2.3-w)-.0015*(w-.65),.35,2.3)
  if link_on:tr=np.clip(.997*tr+.025*(x[:,:,None]*x[:,CAND]),0,.85)
  a=x>=.18;n=a.sum(1);hit=n>0;count+=a;unique|=a;peak=np.maximum(peak,n)
  if t<T:quiet+=~hit;wide+=n>=(.4*ne[:,0])
  else:tailactive+=hit;tailstreak=np.where(hit,tailstreak+1,0);taillong=np.maximum(taillong,tailstreak)
  for j in np.flatnonzero((~hit)&(streak>0)):episodes[j].append(int(streak[j]))
  dom=x.argmax(1)
  for j in np.flatnonzero(hit&(dom!=prev)):
   if len(paths[j])<60:paths[j].append([int(t),int(dom[j]),int(n[j])])
  prev=np.where(hit,dom,-1);streak=np.where(hit,streak+1,0);longest=np.maximum(longest,streak)
 for j in np.flatnonzero(streak>0):episodes[j].append(int(streak[j]))
 final_I,_=graph();rr=[]
 # Group retrieval: independent hand-authored query text, not supervised during dynamics.
 for j,s in enumerate(seeds):
  pm=Pmem[j] if proto_on else A
  sc=Q@pm.T
  if weight_on:sc*=np.clip(w[j]/w[j,enabled[j]].mean(),.5,2.)[None,:] # explicit strength-biased diagnostic
  sc[:,~enabled[j]]=-1e9;idx=np.argsort(-sc,axis=1)[:,:5]
  hits=[any(groups[i]==g for i in row[:3]) for row,g in zip(idx,qgroups)]
  rawhit=[any(groups[i]==g for i in row[:3]) for row,g in zip(np.argsort(-(Q@A[:N0].T),axis=1)[:,:3],qgroups)]
  newrec=[]
  for k in range(FNUM):
   query=F[k]@pm.T
   if weight_on:query*=np.clip(w[j]/w[j,enabled[j]].mean(),.5,2.)
   query[~enabled[j]]=-1e9
   ranks=np.argsort(-query)
   if enabled[j,N0+k]:newrec.append(int(np.where(ranks==N0+k)[0][0])+1)
  drift=1-np.sum(pm[:N0]*A[:N0],axis=1)
  changed=(~(final_I[j,:N0,:,None]==base_neighbors[:N0,None,:]).any(2)).sum()/(N0*K)
  freq=count[j,:N0];corr=float(np.corrcoef(w[j,:N0],freq)[0,1]) if (w[j,:N0].std()>1e-6 and freq.std()>0) else None
  rr.append({'seed':s,'memory_count':int(enabled[j].sum()),'input_events':50,'quiet_fraction':float(quiet[j]/T),'wide_fraction':float(wide[j]/T),'peak_nodes':int(peak[j]),'longest':int(longest[j]),'episodes':episodes[j],'tail_active_ticks':int(tailactive[j]),'tail_longest':int(taillong[j]),'active_at_end':bool(streak[j]),'weight_std':float(w[j,:N0].std()),'weight_range':[float(w[j,:N0].min()),float(w[j,:N0].max())],'weight_activity_corr':corr,'final_rewired_edge_fraction':float(changed),'graph_neighbor_change_checks':int(edge_updates[j]),'mean_rewired_fraction':float(changed_steps[j]/max(1,graph_checks)),'prototype_updates':int(prototype_updates[j]),'mean_prototype_cosine_drift':float(drift.mean()),'max_prototype_cosine_drift':float(drift.max()),'heldout_group_top3_count':int(sum(hits)),'fixed_raw_group_top3_count':int(sum(rawhit)),'new_records_added':int((new_time[j]>=0).sum()),'new_record_first_ticks':new_time[j].tolist(),'new_record_retrieval_ranks':newrec,'dominant_trace_first60':paths[j]})
 out={'source':source,'mode':mode,'rows':rr}
 ep=[e for row in rr for e in row['episodes']];out['summary']={'quiet_mean':float(np.mean([v['quiet_fraction'] for v in rr])),'wide_mean':float(np.mean([v['wide_fraction'] for v in rr])),'longest_max':max(v['longest'] for v in rr),'episodes_ge100':sum(i>=100 for i in ep),'median_episode':float(np.median(ep)) if ep else 0,'tail_mean_active':float(np.mean([v['tail_active_ticks'] for v in rr])),'tail_max_contiguous':max(v['tail_longest'] for v in rr),'active_at_end':sum(v['active_at_end'] for v in rr),'w_std_mean':float(np.mean([v['weight_std'] for v in rr])),'rewired_final_mean':float(np.mean([v['final_rewired_edge_fraction'] for v in rr])),'prototype_update_mean':float(np.mean([v['prototype_updates'] for v in rr])),'mean_prototype_drift':float(np.mean([v['mean_prototype_cosine_drift'] for v in rr])),'max_prototype_drift':max(v['max_prototype_cosine_drift'] for v in rr),'heldout_group_top3_avg':float(np.mean([v['heldout_group_top3_count'] for v in rr])),'raw_group_top3':rr[0]['fixed_raw_group_top3_count'],'mean_new_records':float(np.mean([v['new_records_added'] for v in rr])),'new_self_query_top3':sum(k<=3 for v in rr for k in v['new_record_retrieval_ranks']),'new_self_query_count':sum(len(v['new_record_retrieval_ranks']) for v in rr)}
 # Private reproducibility snapshot of seed 0 final state for each condition.
 snap={'seed':seeds[0],'x':x[0],'f':f[0],'r':r[0],'z':z[0],'w':w[0],'enabled':enabled[0],'edge_trace':tr[0],'Pmem':Pmem[0] if proto_on else A}
 np.savez_compressed(R/f'v10-state-{source}-{mode}.npz',**snap)
 return out
results={'architecture':'V6 recurrence with 512 memories and nested modifications; 12 episodic slots only enabled on actual feedback','source_hash':H,'base_memory_count':N0,'new_observation_slots':FNUM,'groups':len(corpus['groups']),'seeds':seeds,'T':T,'tail':tail,'query_count':len(Q),'results':{}}
for source in sources:
 results['results'][source]={}
 for mode in modes:
  start=time.monotonic();v=simulate(source,mode);results['results'][source][mode]=v
  print(source,mode,v['summary'],'elapsed',time.monotonic()-start,flush=True)
  (R/'v10-partial.json').write_text(json.dumps(results,ensure_ascii=False))
assert hashlib.sha256(A.tobytes()).hexdigest()==H
results['raw_archive_unchanged']=True
(R/'v10-results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False));print('COMPLETE',flush=True)
