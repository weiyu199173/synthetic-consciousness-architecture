from pathlib import Path
import json,numpy as np,time,hashlib
R=Path(__file__).parent;V10=R.parent/'sca-stage02-v10'
M=np.load(R/'memory_embeddings_v10.npy').astype(np.float32);F=np.load(R/'feedback_embeddings_v7.npy').astype(np.float32);A=np.concatenate([M,F]);N,D=A.shape;Q=np.load(R/'episodic-query-embeddings-v11.npy').astype(np.float32);B=len(Q)
obs=json.loads((R/'feedback_observations_v7.json').read_text());cases=json.loads((R/'episodic_queries_v11.json').read_text());assert (N,D)==(524,384) and B==12
for c in cases:assert c['expected_detail'].lower() in obs[c['id']].lower()
S=A@A.T;np.fill_diagonal(S,-np.inf);CAND=np.argsort(-S,axis=1)[:,:24];prior=np.maximum(np.take_along_axis(S,CAND,axis=1),0)+.05;tau=np.exp(np.random.default_rng(68001).uniform(np.log(5),np.log(160),N)).astype(np.float32)
def graph(p,enabled,tr=None):
 sc=np.where(enabled[CAND],prior+(tr if tr is not None else 0),-1e9);idx=np.argsort(-sc,axis=1)[:,:6];I=np.take_along_axis(CAND,idx,axis=1)
 W=np.maximum(np.take_along_axis(sc,idx,axis=1),0);W=W/np.maximum(W.sum(1,keepdims=True),1e-9)*1.45;W*=enabled[:,None];return I,W
def sca(P,eff,I,W,en,warm=None):
 x=np.zeros((B,N),np.float32);f=x.copy();r=x.copy();z=np.zeros((B,D),np.float32)
 if warm is not None:x[:]=warm[0];f[:]=warm[1];r[:]=warm[2];z[:]=warm[3]
 x=np.minimum(.95,x+.7*np.maximum(Q@P.T-.15,0)*en);z+=.8*Q;z/=np.maximum(1,np.linalg.norm(z,axis=1,keepdims=True));best=np.zeros_like(x);ne=en.sum()
 for t in range(40):
  damp=1/(1+.035*x.sum(1,keepdims=True));sim=np.maximum(z@P.T-.08,0);drive=.42*sim*eff;rec=.55*(x[:,I]*W).sum(2);local=.6*r*np.sqrt(np.maximum(sim,0))
  a=np.maximum(0,np.tanh(.34*x+damp*(rec+drive+local)-.40*f-.10*x.sum(1,keepdims=True)/ne))*en
  f=.94*f+.06*a;r=r+(a-r)/tau;ag=(a@P)/(a.sum(1,keepdims=True)+.25);z=.88*z+.20*ag;z/=np.maximum(1,np.linalg.norm(z,axis=1,keepdims=True));x=a;best=np.maximum(best,x)
 return best
def standard(x,en):
 a=x[:,en];return (x-a.mean(1,keepdims=True))/np.maximum(a.std(1,keepdims=True),1e-9)
def eval(score,en,source,seed,elapsed):
 ranks=np.argsort(-np.where(en,score,-1e9),axis=1);rows=[]
 for i,c in enumerate(cases):
  j=512+c['id'];rank=int(np.where(ranks[i]==j)[0][0])+1 if en[j] else None
  rows.append({'query_id':i,'source':source,'seed':seed,'observed_available':bool(en[j]),'rank':rank,'top1_id':int(ranks[i,0]),'top5_ids':ranks[i,:5].tolist(),'exact_raw_detail_recovered':bool(rank==1)})
 return {'rows':rows,'elapsed':elapsed}
out={'query_count':B,'profile_count':36,'methods':{},'caution':'synthetic acquired record retrieval, repeated paraphrases across paired histories, not independent real-user episodes'}
for path in sorted((R/'episodic-replay').glob('*.npz')):
 dat=np.load(path);source=path.name
 for j,s in enumerate(dat['seed']):
  seed=int(s);en=dat['enabled'][j];P=dat['Pmem'][j];w=dat['w'][j];eff=np.clip(w/(w[en].mean()),.5,2.);I0,W0=graph(A,en);I,W=graph(P,en,dat['edge_trace'][j])
  t=time.perf_counter();raw=Q@A.T;v=eval(raw,en,source,seed,time.perf_counter()-t);out['methods'].setdefault('raw_cosine',[]).append(v)
  t=time.perf_counter();p=Q@P.T;out['methods'].setdefault('prototype_cosine',[]).append(eval(p,en,source,seed,time.perf_counter()-t))
  t=time.perf_counter();pw=p*eff;out['methods'].setdefault('prototype_weighted',[]).append(eval(pw,en,source,seed,time.perf_counter()-t))
  t=time.perf_counter();d0=sca(A,np.ones(N,np.float32),I0,W0,en);out['methods'].setdefault('sca_fixed_raw',[]).append(eval(d0,en,source,seed,time.perf_counter()-t))
  t=time.perf_counter();d=sca(P,eff,I,W,en);out['methods'].setdefault('sca_learned_reset',[]).append(eval(d,en,source,seed,time.perf_counter()-t));out['methods'].setdefault('hybrid_raw_sca',[]).append(eval(.5*standard(raw,en)+.5*standard(d,en),en,source,seed,time.perf_counter()-t))
  t=time.perf_counter();warm=tuple(dat[k][j] for k in ('x','f','r','z'));dw=sca(P,eff,I,W,en,warm=warm);out['methods'].setdefault('sca_learned_warm',[]).append(eval(dw,en,source,seed,time.perf_counter()-t))
 print('completed',source,flush=True)
out['summary']={}
for name,l in out['methods'].items():
 rows=[q for item in l for q in item['rows']];rs=[v['rank'] for v in rows if v['observed_available']]
 out['summary'][name]={'available':len(rs),'total':len(rows),'top1':sum(v<=1 for v in rs),'top3':sum(v<=3 for v in rs),'top5':sum(v<=5 for v in rs),'top10':sum(v<=10 for v in rs),'MRR':float(np.mean([1/v for v in rs])),'mean_elapsed_per_profile_sec':float(np.mean([v['elapsed'] for v in l]))}
 print(name,out['summary'][name],flush=True)
(R/'v11-episodic-utility.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
