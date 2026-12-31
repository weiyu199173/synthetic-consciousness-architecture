import numpy as np,json,hashlib,time
from pathlib import Path
R=Path(__file__).parent;data=json.loads((R/'memory_corpus_v5.json').read_text());texts=[t for s in data['groups'].values() for t in s];M=np.load(R/'memory_embeddings_v5.npy').astype(np.float32);N,D=M.shape
assert (N,D)==(192,384);M.setflags(write=False);sha=hashlib.sha256(M.tobytes()).hexdigest()
S=M@M.T;np.fill_diagonal(S,-np.inf);I=np.argsort(-S,axis=1)[:,:6];W=np.maximum(np.take_along_axis(S,I,axis=1),0)+.05;W=W/W.sum(axis=1,keepdims=True)*1.45
# Reuse V4 exactly except optional continuous activity-sensitive gain.
def step(x,f,z,k):
 damp=1/(1+k*x.sum(1,keepdims=True)) 
 drive=.42*np.maximum(z@M.T-.08,0)
 rec=.55*(x[:,I]*W[None,:,:]).sum(2)
 a=np.maximum(0,np.tanh(.34*x+damp*(rec+drive)-.40*f-.10*x.mean(1,keepdims=True)))
 h=.94*f+.06*a;aggregate=(a@M)/(a.sum(1,keepdims=True)+.25);q=.88*z+.20*aggregate
 q/=np.maximum(1,np.linalg.norm(q,axis=1,keepdims=True))
 return a,h,q
def init(seeds,amplitude=.8):
 z=np.array([np.random.default_rng(s).standard_normal(D) for s in seeds],dtype=np.float32);z*=amplitude/np.maximum(1e-9,np.linalg.norm(z,axis=1,keepdims=True));return np.zeros((len(seeds),N),np.float32),np.zeros((len(seeds),N),np.float32),z
def isolated(seeds,k,steps=200):
 x,f,z=init(seeds);seen=np.zeros_like(x,dtype=bool);ticks=np.zeros(len(seeds),int);last=np.full(len(seeds),-1);first=last.copy();peak=np.zeros(len(seeds),int);switches=np.zeros(len(seeds),int);prior=last.copy();records=[[] for _ in seeds]
 for t in range(steps+1):
  mask=x>=.18;n=mask.sum(1);active=n>0;seen|=mask;ticks+=active;peak=np.maximum(peak,n);last[active]=t;first[active&(first<0)]=t
  dom=np.argmax(x,axis=1);chg=active&(prior>=0)&(dom!=prior);switches+=chg
  for j in np.flatnonzero(active & (dom!=prior)):
   if len(records[j])<50:records[j].append({'tick':t,'memory_id':int(dom[j]),'text':texts[dom[j]],'active_nodes':int(n[j])})
  prior=np.where(active,dom,-1)
  x,f,z=step(x,f,z,k)
 reach=seen.sum(1);cls=np.where(reach==0,'silent',np.where(reach<=19,'local',np.where(reach<=76,'medium','wide')))
 rows=[{'seed':int(s),'category':str(cls[j]),'active_ticks':int(ticks[j]),'first_tick':int(first[j]),'last_tick':int(last[j]),'peak_simultaneous_nodes':int(peak[j]),'unique_nodes_reached':int(reach[j]),'dominant_switches':int(switches[j]),'active_at_200':bool(last[j]==steps),'sequence':records[j]} for j,s in enumerate(seeds)]
 hits=reach>0
 sm={'count':len(seeds),'silent':int((reach==0).sum()),'local':int(((reach>0)&(reach<=19)).sum()),'medium':int(((reach>19)&(reach<=76)).sum()),'wide':int((reach>76).sum()),'active_at_200':int((last==steps).sum()),'conditional_mean_reach':float(reach[hits].mean()) if hits.any() else 0,'conditional_median_duration':float(np.median(ticks[hits])) if hits.any() else 0,'conditional_p95_duration':float(np.percentile(ticks[hits],95)) if hits.any() else 0,'conditional_max_duration':int(ticks.max()),'conditional_mean_peak':float(peak[hits].mean()) if hits.any() else 0,'conditional_mean_switches':float(switches[hits].mean()) if hits.any() else 0}
 return {'summary':sm,'rows':rows}
# Local continuous gain strengths declared before seeing dev results.
dev_seeds=list(range(2001,2065));held=list(range(3001,3257))
dev={str(k):isolated(dev_seeds,k)['summary'] for k in [0,.015,.035,.07,.12]}
# Choose once on development set, prioritize reduction of broad propagation,
# permit silent outcomes; require at least one local chain with multiple nodes.
eligible=[k for k in [.015,.035,.07,.12] if dev[str(k)]['local']>0]
choice=min(eligible,key=lambda k:(dev[str(k)]['wide'],dev[str(k)]['active_at_200'],-dev[str(k)]['local'],k)) if eligible else .035
heldout={'baseline':isolated(held,0),'adaptive':isolated(held,choice)}
def ongoing(seeds,k,p=.025,T=3000):
 x=np.zeros((len(seeds),N),np.float32);f=x.copy();z=np.zeros((len(seeds),D),np.float32);rng=[np.random.default_rng(s) for s in seeds];pulse_count=np.zeros(len(seeds),int);quiet=np.zeros_like(pulse_count);wide=np.zeros_like(pulse_count);episodes=[[] for _ in seeds];duration=np.zeros_like(pulse_count);changes=np.zeros_like(pulse_count);prev=np.full(len(seeds),-1);maxnode=np.zeros_like(pulse_count)
 for t in range(T):
  for j,r in enumerate(rng):
   if r.random()<p:
    v=r.standard_normal(D).astype(np.float32);z[j]+=.8*v/np.linalg.norm(v);z[j]/=max(1,np.linalg.norm(z[j]));pulse_count[j]+=1
  x,f,z=step(x,f,z,k);n=(x>=.18).sum(1);act=n>0;quiet+=~act;wide+=n>76;maxnode=np.maximum(maxnode,n);dom=x.argmax(1);changes+=act&(prev>=0)&(dom!=prev);prev=np.where(act,dom,-1)
  for j in range(len(seeds)):
   if act[j]:duration[j]+=1
   elif duration[j]:episodes[j].append(int(duration[j]));duration[j]=0
 for j in range(len(seeds)):
  if duration[j]:episodes[j].append(int(duration[j]))
 rows=[{'seed':s,'internal_pulses':int(pulse_count[j]),'quiet_fraction':float(quiet[j]/T),'wide_fraction':float(wide[j]/T),'episode_count':len(episodes[j]),'episode_lengths':episodes[j],'peak_nodes':int(maxnode[j]),'dominant_changes':int(changes[j])} for j,s in enumerate(seeds)]
 return {'rows':rows,'summary':{a:float(np.mean([r[a] for r in rows])) for a in ['internal_pulses','quiet_fraction','wide_fraction','episode_count','peak_nodes','dominant_changes']}}
longseeds=list(range(4001,4017));long={'baseline':ongoing(longseeds,0),'adaptive':ongoing(longseeds,choice),'no_noise_control':ongoing(longseeds,choice,p=0)}
assert long['no_noise_control']['summary']['quiet_fraction']==1 and hashlib.sha256(M.tobytes()).hexdigest()==sha
res={'memory_count':N,'embedding_dimensions':D,'memory_hash':sha,'memory_unchanged':True,'no_external_input_all_trials':True,'measurement_threshold':.18,'development':dev,'chosen_gain_coefficient':choice,'holdout':heldout,'continuous_3000_ticks':long,'classification':'silent no node reached threshold, local 1–19 unique nodes, medium 20–76, wide 77+; not a causal claim about biological thought'}
(R/'spontaneous-v5-results.json').write_text(json.dumps(res,indent=2,ensure_ascii=False))
print(json.dumps({'development':dev,'chosen':choice,'holdout':{k:v['summary'] for k,v in heldout.items()},'long':{k:v['summary'] for k,v in long.items()}},indent=2))
