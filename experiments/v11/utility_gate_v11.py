"""V11 pilot: candidate evidence retrieval, frozen labels, no subjective-state claim."""
from pathlib import Path
import json,time,hashlib
import numpy as np
R=Path(__file__).parent;cases=json.loads((R/'benchmark-frozen-v11.json').read_text());enc=np.load(R/'benchmark-embeddings-v11.npz');C=enc['context'];Q=enc['query'];J=enc['joint'];B,N,D=len(cases),512,384
M=np.load(R/'memory_embeddings_v10.npy').astype(np.float32);F=np.load(R/'feedback_embeddings_v7.npy').astype(np.float32);A=np.concatenate([M,F]);assert M.shape==(512,384) and C.shape==(52,384)
texts=[v for a in json.loads((R/'memory_corpus_v10.json').read_text())['groups'].values() for v in a];HASH=hashlib.sha256(M.tobytes()).hexdigest()
S=M@M.T;np.fill_diagonal(S,-np.inf);I=np.argsort(-S,axis=1)[:,:6];W=np.maximum(np.take_along_axis(S,I,axis=1),0)+.05;W=W/W.sum(1,keepdims=True)*1.45
Sfull=A@A.T;np.fill_diagonal(Sfull,-np.inf);cand=np.argsort(-Sfull,axis=1)[:,:24];pr=np.maximum(np.take_along_axis(Sfull,cand,axis=1),0)+.05
tau=np.exp(np.random.default_rng(68001).uniform(np.log(5),np.log(160),N)).astype(np.float32)
def standard(s):return (s-s.mean(1,keepdims=True))/np.maximum(s.std(1,keepdims=True),1e-8)
def rank(s,tie=None):
 if tie is not None:s=s+1e-7*standard(tie)
 return np.argsort(-s,axis=1,kind='stable')
def evaluate(ranks):
 rows=[]
 for c,rs in zip(cases,ranks):
  p=np.empty(N,int);p[rs]=np.arange(1,N+1)
  slot=[min(int(p[i]) for i in v) for v in c['required_slots']]
  rows.append({'id':c['id'],'type':c['type'],'slot_ranks':slot,'slot_coverage_at5':sum(a<=5 for a in slot)/len(slot),'slot_coverage_at10':sum(a<=10 for a in slot)/len(slot),'full_at5':all(a<=5 for a in slot),'full_at10':all(a<=10 for a in slot),'mean_slot_rr':float(np.mean([1/a for a in slot])),'top40':rs[:40].tolist()})
 return {'summary':summary(rows),'rows':rows}
def summary(rows):
 def sm(rr):
  return {'n':len(rr),'full_at5':float(np.mean([v['full_at5'] for v in rr])),'full_at10':float(np.mean([v['full_at10'] for v in rr])),'slot_coverage_at5':float(np.mean([v['slot_coverage_at5'] for v in rr])),'slot_coverage_at10':float(np.mean([v['slot_coverage_at10'] for v in rr])),'mean_slot_rr':float(np.mean([v['mean_slot_rr'] for v in rr]))}
 return {'all':sm(rows),'fact':sm([v for v in rows if v['type']=='fact']),'bridge':sm([v for v in rows if v['type']=='bridge'])}
def graph_diffusion(seed,steps=40):
 # PPR on a directed six-neighbour graph, stored weight normalized by outgoing sum.
 # Feedback propagation receives neighbours' states, as in the SCA recurrence.
 b=np.maximum(seed-.05,0);b/=np.maximum(b.sum(1,keepdims=True),1e-9)
 h=b.copy();w=W/1.45
 for t in range(steps):
  h=.15*b+.85*(h[:,I]*w).sum(2);h/=np.maximum(h.sum(1,keepdims=True),1e-9)
 return h
def state_profile(q,j):
 P=q['Pmem'][j,:N].astype(np.float32);ww=q['w'][j,:N];eff=np.clip(ww/ww.mean(),.5,2.)
 s=np.where(cand[:N]<N,pr[:N]+q['edge_trace'][j,:N],-1e9);idx=np.argsort(-s,axis=1)[:,:6];i=np.take_along_axis(cand[:N],idx,axis=1);w=np.maximum(np.take_along_axis(s,idx,axis=1),0);w=w/np.maximum(w.sum(1,keepdims=True),1e-9)*1.45
 warm=(q['x'][j,:N],q['f'][j,:N],q['r'][j,:N],q['z'][j])
 return P,eff,i,w.astype(np.float32),warm
def dynamic(P,eff,i,w,k=.035,warm=None,noise=None):
 x=np.zeros((B,N),np.float32);f=x.copy();r=x.copy();z=np.zeros((B,D),np.float32)
 if warm is not None:x[:]=warm[0];f[:]=warm[1];r[:]=warm[2];z[:]=warm[3]
 maxx=np.zeros_like(x);threshold_ticks=np.zeros(B,int);peak_nodes=np.zeros(B,int)
 for t in range(40):
  if t in (0,10):
   e=C if t==0 else Q;x=np.minimum(.95,x+.7*np.maximum(e@P.T-.15,0));z=z+.8*e
   if t==10 and noise is not None:z+=.8*noise
   z/=np.maximum(1,np.linalg.norm(z,axis=1,keepdims=True))
  damp=1/(1+k*x.sum(1,keepdims=True));sim=np.maximum(z@P.T-.08,0);rec=.55*(x[:,i]*w).sum(2);drive=.42*sim*eff;local=.6*r*np.sqrt(np.maximum(sim,0))
  a=np.maximum(0,np.tanh(.34*x+damp*(rec+drive+local)-.40*f-.10*x.mean(1,keepdims=True)));f=.94*f+.06*a;r=r+(a-r)/tau[None,:];ag=(a@P)/(a.sum(1,keepdims=True)+.25);z=.88*z+.20*ag;z/=np.maximum(1,np.linalg.norm(z,axis=1,keepdims=True));x=a
  if t>=10:
   maxx=np.maximum(maxx,x);nn=(x>=.18).sum(1);threshold_ticks+=nn>0;peak_nodes=np.maximum(peak_nodes,nn)
 return maxx,{'mean_active_ticks_after_query':float(threshold_ticks.mean()),'mean_peak':float(peak_nodes.mean())}
out={'benchmark_sha256':hashlib.sha256((R/'benchmark-frozen-v11.json').read_bytes()).hexdigest(),'immutable_memory_sha256':HASH,'case_count':B,'fact_cases':34,'bridge_cases':18,'primary':{},'learned':{},'random_diagnostic':{},'limits':'synthetic authored evidence relevance pilot; held-out queries not used in V10. No external semantic validator or LLM answer test; evidence recall only. Timing excludes encoding and shared graph setup and is cloud-load dependent.'}
def add(label,score,elapsed,extra=None):
 v=evaluate(rank(score,J@M.T));v['elapsed_sec']=elapsed
 if extra is not None:v['trace_summary']=extra
 out['primary'][label]=v;print(label,v['summary'],'sec',elapsed,flush=True)
t=time.perf_counter();q=Q@M.T;add('flat_query_only',q,time.perf_counter()-t)
t=time.perf_counter();joint=J@M.T;add('flat_joint',joint,time.perf_counter()-t)
t=time.perf_counter();mean=(C+Q);mean/=np.linalg.norm(mean,axis=1,keepdims=True);flatmean=mean@M.T;add('flat_mean',flatmean,time.perf_counter()-t)
t=time.perf_counter();g=graph_diffusion(flatmean);el=time.perf_counter()-t;add('static_graph',g,el);add('hybrid_flat_graph',.5*standard(joint)+.5*standard(g),el)
ones=np.ones(N,np.float32)
for label,k in [('fixed_sca_original',.035),('fixed_sca_scaled',.035*192/512)]:
 t=time.perf_counter();score,trace=dynamic(M,ones,I,W,k=k);el=time.perf_counter()-t;add(label,score,el,trace);add('hybrid_'+label,.5*standard(joint)+.5*standard(score),el,trace)
(R/'v11-partial.json').write_text(json.dumps(out,ensure_ascii=False))
# Each source's twelve predeclared V10 learned profiles; no test-based selection.
PARENT=R.parent/'sca-stage02-v10/batch-replay'
profiles=[];first=[]
for source in ('bernoulli_tick','thermal_first_passage','clustered_branching'):
 q=np.load(PARENT/f'v10-state-{source}-prototype.npz')
 for j,seed in enumerate(q['seed']):
  profile=state_profile(q,j);profiles.append((source,int(seed),profile))
  if j==0:first.append((source,int(seed),profile))
def eval_learned(label,s,elapsed,src,seed):
 v=evaluate(rank(s,joint));return {'source':src,'seed':seed,'elapsed_sec':elapsed,**v}
for source,seed,(P,eff,i,w,warm) in profiles:
 t=time.perf_counter();flat=J@P.T;raw=eval_learned('learned_flat_unweighted',flat,time.perf_counter()-t,source,seed)
 t=time.perf_counter();fw=flat*eff;weighted=eval_learned('learned_flat_weighted',fw,time.perf_counter()-t,source,seed)
 t=time.perf_counter();score,trace=dynamic(P,eff,i,w);el=time.perf_counter()-t
 ds=eval_learned('learned_sca_reset',score,el,source,seed);ds['trace_summary']=trace
 hy=eval_learned('learned_sca_hybrid',.5*standard(joint)+.5*standard(score),el,source,seed)
 for k,v in [('learned_flat_unweighted',raw),('learned_flat_weighted',weighted),('learned_sca_reset',ds),('learned_sca_hybrid',hy)]:out['learned'].setdefault(k,[]).append(v)
 if seed==first[0][1]:
  t=time.perf_counter();sc,tr=dynamic(P,eff,i,w,warm=warm);a=eval_learned('learned_sca_warm',sc,time.perf_counter()-t,source,seed);a['trace_summary']=tr;out['learned'].setdefault('learned_sca_warm',[]).append(a)
 if len(out['learned']['learned_sca_reset'])%6==0:
  print('profiles',len(out['learned']['learned_sca_reset']),source,seed,flush=True);(R/'v11-partial.json').write_text(json.dumps(out,ensure_ascii=False))
out['learned_summary']={}
for mode,vs in out['learned'].items():
 rows=[v for q in vs for v in q['rows']]
 out['learned_summary'][mode]={'profile_count':len(vs),'summary':summary(rows),'mean_seconds_per_profile':float(np.mean([v['elapsed_sec'] for v in vs]))}
 print(mode,out['learned_summary'][mode],flush=True)
# Secondary stress diagnostic: one extra random vector at query onset. Identical
# vector for case and direction across all 4 predeclared memory profiles.
fixed=('fixed_scaled',-1,(M,ones,I,W,None))
for source,seed,(P,eff,i,w,warm) in [fixed]+first:
 ranks=[];elapsed=[];k=.035*192/512 if seed==-1 else .035
 for j in range(8):
  rng=np.random.default_rng(51001+j);noise=rng.standard_normal((B,D)).astype(np.float32);noise/=np.linalg.norm(noise,axis=1,keepdims=True)
  t=time.perf_counter();s,_=dynamic(P,eff,i,w,k=k,noise=noise);elapsed.append(time.perf_counter()-t);ranks.append(rank(s,joint))
 perdir=[evaluate(a) for a in ranks];union=[]
 for idx,c in enumerate(cases):
  proposed=set(int(x) for a in ranks for x in a[idx,:5]);slots=c['required_slots'];bsize=len(proposed);base=set(rank(joint)[idx,:bsize].tolist())
  union.append({'id':idx,'type':c['type'],'unique_proposed_count':bsize,'all_slots_dynamic_union':all(any(j in proposed for j in slot) for slot in slots),'coverage_dynamic':sum(any(j in proposed for j in slot) for slot in slots)/len(slots),'all_slots_static_matched_budget':all(any(j in base for j in slot) for slot in slots),'coverage_static_matched_budget':sum(any(j in base for j in slot) for slot in slots)/len(slots),'proposed_ids':sorted(proposed)})
 u={'seed':seed,'per_direction':perdir,'all_direction_summary':summary([row for z in perdir for row in z['rows']]),'union_rows':union,'mean_union_size':float(np.mean([z['unique_proposed_count'] for z in union])),'mean_union_full':float(np.mean([z['all_slots_dynamic_union'] for z in union])),'mean_static_full_same_budget':float(np.mean([z['all_slots_static_matched_budget'] for z in union])),'elapsed_total_sec':sum(elapsed)}
 out['random_diagnostic'][source]=u;print('random',source,u['all_direction_summary'],'union',u['mean_union_size'],u['mean_union_full'],u['mean_static_full_same_budget'],flush=True)
 (R/'v11-partial.json').write_text(json.dumps(out,ensure_ascii=False))
assert hashlib.sha256(M.tobytes()).hexdigest()==HASH
out['immutable_memory_unchanged']=True;(R/'v11-results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print('COMPLETE',flush=True)
