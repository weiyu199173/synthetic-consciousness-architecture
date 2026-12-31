import json,sqlite3,hashlib,numpy as np
from pathlib import Path
R=Path(__file__).parent
D=json.loads((R/'memory_corpus.json').read_text())
names=[g for g,ts in D['groups'].items() for _ in ts];texts=[t for ts in D['groups'].values() for t in ts];groups=np.repeat(np.arange(6),8)
V=np.load(R/'memory_embeddings.npy').astype(np.float64);N=48;T=1500;G=6;K=6
assert V.shape==(60,384) and len(texts)==N
S=V[:N]@V[:N].T;np.fill_diagonal(S,-np.inf)
# Only embedding similarity defines associations. Labels are used solely for evaluation.
I=np.argsort(-S,axis=1)[:,:K]
weights=np.take_along_axis(S,I,axis=1)
W0=(np.maximum(weights,0)+.05);W0=W0/W0.sum(axis=1,keepdims=True)*1.45
Q=V[N:]@V[:N].T
PAIRS=[(11,40),(0,32),(16,4),(25,30)]
def permuted(seed):
 p=np.random.default_rng(seed+9000).permutation(N); inv=np.argsort(p)
 return p[I[inv]],W0[inv].copy()
def probe(indices,w,stock,steps=30):
 x=np.array(stock,dtype=np.float64);f=np.zeros(N);out=[x.copy()]
 for _ in range(steps):
  x=np.maximum(0,np.tanh(.34*x+.70*(w*x[indices]).sum(axis=1)-.40*f-.10*x.mean()))
  f=.94*f+.06*x;out.append(x.copy())
 return np.array(out)
def rankf(scores,q):
 order=np.argsort(-scores);targets=set(q['target'])
 return min(i+1 for i,v in enumerate(order) if int(v) in targets)
def query_eval(idx,w):
 first=[];prop=[]
 for q,sim in zip(D['queries'],Q):
  first.append(rankf(sim,q))
  top=np.argsort(-sim)[:3];prior=np.zeros(N);prior[top]=.7*np.maximum(0,sim[top])/max(1e-9,sim[top].max())
  a=probe(idx,w,prior,12)
  # Fixed blend declared before evaluating, not fitted to queries.
  combined=.70*sim+.30*a[1:].max(axis=0)
  prop.append(rankf(combined,q))
 return {'ranks_static':first,'ranks_propagated':prop,'static_top3':float(np.mean(np.array(first)<=3)),'propagated_top3':float(np.mean(np.array(prop)<=3)),'static_mrr':float(np.mean(1/np.array(first))),'propagated_mrr':float(np.mean(1/np.array(prop)))}
def run(seed,mode):
 idx,base=(permuted(seed) if mode=='random_graph' else (I.copy(),W0.copy()));w=base.copy()
 rng=np.random.default_rng(seed);pulse_idx=rng.integers(0,N,T);pulse=rng.random(T)<.045;amp=.65+.25*rng.random(T)
 x=np.zeros(N);f=x.copy();m=x.copy();l=x.copy()
 idle=quiet=0;dur=0;episodes=[];prev=-1;trans=[];pulses=[];trace=[];window=set();last_pulse=-1;count=0;taskhit=0
 for t in range(T):
  ext=600<=t<900
  u=np.zeros(N)
  if pulse[t]:u[pulse_idx[t]]=amp[t]
  if ext:
   pair=PAIRS[min((t-600)//75,3)];u[list(pair)]+=.28;count+=1
  old=x
  incoming=(w*old[idx]).sum(axis=1)
  if mode=='reference':incoming*=np.minimum(1,1.35/w.sum(axis=1))
  bias=.10*m+.07*l if mode=='reference' else 0
  x=np.maximum(0,np.tanh(.34*old+.70*incoming+u-.40*f-.10*old.mean()+bias))
  f=.94*f+.06*x
  if mode=='reference':m=.83*m+.17*x;l=.997*l+.003*x
  if mode in ('plastic','reference','random_graph'):
   w=np.clip(w+.002*old[idx]*x[:,None]-.006*(w-base),.025,.55)
  if ext:taskhit+=int(min(x[list(pair)])>=.20)
  if t<100 or ext:
   if dur:episodes.append(dur);dur=0
   prev=-1;last_pulse=-1;continue
  idle+=1;active=np.flatnonzero(x>=.18)
  if not len(active):
   quiet+=1
   if dur:episodes.append(dur);dur=0
   prev=-1
  else:
   dur+=1;dom=int(x.argmax())
   if prev>=0 and dom!=prev:
    trans.append((prev,dom,float(S[prev,dom]),int(groups[prev]!=groups[dom])))
    if len(trace)<60:trace.append({'t':t,'from':texts[prev],'to':texts[dom],'similarity':float(S[prev,dom]),'domain_change':bool(groups[prev]!=groups[dom])})
   prev=dom
  if pulse[t]:last_pulse=t;window=set(active.tolist())
  if last_pulse>=0 and t-last_pulse<=8:
   window.update(active.tolist())
   if t-last_pulse==8:pulses.append(len(window)>1)
 if dur:episodes.append(dur)
 probe0=np.zeros(N);probe0[11]=.8
 z0=probe(idx,base,probe0,50);z1=probe(idx,w,probe0,50)
 stats={'seed':seed,'mode':mode,'quiet_fraction':quiet/idle,'episode_mean':float(np.mean(episodes or [0])),'episode_max':max(episodes or [0]),'transitions':len(trans),'transition_cosine':float(np.mean([a[2] for a in trans])) if trans else 0,'cross_domain_transitions':sum(a[3] for a in trans),'cross_domain_ratio':float(np.mean([a[3] for a in trans])) if trans else 0,'uninterrupted_pulse_window_spread':float(np.mean(pulses)) if pulses else 0,'mean_weight_change':float(np.abs(w-base).mean()),'same_probe_trajectory_delta':float(np.abs(z1-z0).mean()),'target_pair_keep':taskhit/count}
 return stats,trace,w,idx
def save_checkpoint(w,idx):
 db=R/'semantic_memory_checkpoint.sqlite'
 if db.exists():db.unlink()
 with sqlite3.connect(db) as c:
  c.execute('CREATE TABLE memory (id INTEGER PRIMARY KEY, text TEXT NOT NULL, source TEXT NOT NULL, embedding BLOB NOT NULL)')
  c.execute('CREATE TABLE association (dst INTEGER, slot INTEGER, src INTEGER, weight REAL, PRIMARY KEY(dst,slot))')
  c.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY,value TEXT)')
  c.executemany('INSERT INTO memory VALUES (?,?,?,?)',[(i,t,'synthetic experimental record',V[i].astype('<f4').tobytes()) for i,t in enumerate(texts)])
  c.executemany('INSERT INTO association VALUES (?,?,?,?)',[(i,j,int(idx[i,j]),float(w[i,j])) for i in range(N) for j in range(K)])
  c.execute('INSERT INTO metadata VALUES (?,?)',('scope','weights and text memory checkpoint; no claim to preserve intervening subjective state'))
 with sqlite3.connect(db) as c:
  recovered=c.execute('SELECT dst,slot,src,weight FROM association ORDER BY dst,slot').fetchall()
  rmem=c.execute('SELECT id,text,embedding FROM memory ORDER BY id').fetchall()
 iw=np.array([a[2] for a in recovered]).reshape(N,K);ww=np.array([a[3] for a in recovered]).reshape(N,K)
 assert np.array_equal(iw,idx) and np.array_equal(ww,w) and all(a[1]==texts[a[0]] and len(a[2])==1536 for a in rmem)
 p=np.zeros(N);p[11]=.8;err=float(np.max(np.abs(probe(idx,w,p)-probe(iw,ww,p))))
 return {'stored_records':len(rmem),'stored_connections':len(recovered),'exact_weight_roundtrip':True,'trajectory_error_after_restore':err,'database_sha256':hashlib.sha256(db.read_bytes()).hexdigest()}
rows={};examples={};last={}
for mode in ['fixed','plastic','reference','random_graph']:
 rs=[];tr=[]
 for seed in range(1011,1031):
  a,b,w,idx=run(seed,mode);rs.append(a);tr.append(b)
  if seed==1011:last[mode]=(w.copy(),idx.copy())
 rows[mode]=rs;examples[mode]=tr[0]
summary={m:{k:float(np.mean([r[k] for r in rs])) for k in rs[0] if k not in ('seed','mode')} for m,rs in rows.items()}
query={m:query_eval(idx,w) for m,(w,idx) in last.items()}
check=save_checkpoint(*last['plastic'])
edge_same=float(np.mean(groups[:,None]==groups[I]));edge_random=float(np.mean(groups[:,None]==groups[permuted(1011)[0]]))
res={'embedding_metadata':json.loads((R/'embedding_metadata.json').read_text()),'graph_semantic_same_group_edges':edge_same,'random_permutation_same_group_edges_seed1011':edge_random,'initial_graph_average_cosine':float(np.take_along_axis(S,I,axis=1).mean()),'summary':summary,'rows':rows,'query_retrieval_seed1011':query,'checkpoint_roundtrip':check,'example_sequences_seed1011':examples}
(R/'semantic-v3-results.json').write_text(json.dumps(res,indent=2,ensure_ascii=False))
print(json.dumps({k:v for k,v in res.items() if k not in ('rows','example_sequences_seed1011')},indent=2))
