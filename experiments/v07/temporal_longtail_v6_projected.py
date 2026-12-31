import numpy as np,json,hashlib,time
from pathlib import Path
R=Path(__file__).parent;data=json.loads((R/'memory_corpus_v5.json').read_text());texts=[t for v in data['groups'].values() for t in v];M=np.load(R/'memory_embeddings_v5.npy').astype(np.float32);N,D=M.shape;M.setflags(write=False);sha=hashlib.sha256(M.tobytes()).hexdigest()
S=M@M.T;np.fill_diagonal(S,-np.inf);I=np.argsort(-S,axis=1)[:,:6];W=np.maximum(np.take_along_axis(S,I,axis=1),0)+.05;W=W/W.sum(1,keepdims=True)*1.45
# Structural heterogeneity is fixed ONCE, not sampled to prescribe an episode's duration.
# Each node has a continuous slow recovery/trace state alongside the original fast fatigue.
tau=np.exp(np.random.default_rng(68001).uniform(np.log(5),np.log(160),N)).astype(np.float32)
def step(x,f,z,r,k,gamma):
 damp=1/(1+k*x.sum(1,keepdims=True));sim=np.maximum(z@M.T-.08,0);drive=.42*sim;rec=.55*(x[:,I]*W[None,:,:]).sum(2)
 # Local persistence develops only via actual previous activity. No minimum duration,
 # no timers, no per-pulse long/short designation, no external rewards.
 local=gamma*r*np.sqrt(np.maximum(sim,0))
 a=np.maximum(0,np.tanh(.34*x+damp*(rec+drive+local)-.40*f-.10*x.mean(1,keepdims=True)))
 h=.94*f+.06*a;slow=r+(a-r)/tau[None,:]
 ag=(a@M)/(a.sum(1,keepdims=True)+.25);q=.88*z+.20*ag;q/=np.maximum(1,np.linalg.norm(q,axis=1,keepdims=True))
 return a,h,q,slow
def init(seeds):
 z=np.array([np.random.default_rng(s).standard_normal(D) for s in seeds],dtype=np.float32);z*=.8/np.linalg.norm(z,axis=1,keepdims=True);x=np.zeros((len(seeds),N),np.float32);return x,x.copy(),z,x.copy()
G=(M@M.T).astype(np.float32)
def step_proj(x,f,p,n2,r,k,gamma):
 damp=1/(1+k*x.sum(1,keepdims=True));sim=np.maximum(p-.08,0);drive=.42*sim;rec=.55*(x[:,I]*W[None,:,:]).sum(2);local=gamma*r*np.sqrt(np.maximum(sim,0))
 a=np.maximum(0,np.tanh(.34*x+damp*(rec+drive+local)-.40*f-.10*x.mean(1,keepdims=True)))
 h=.94*f+.06*a;slow=r+(a-r)/tau[None,:]
 den=a.sum(1,keepdims=True)+.25;ap=a@G/den
 # norm and projection of the unnormalized .88*z + .20*aggregate
 q2=.88**2*n2+.20**2*(a*ap).sum(1,keepdims=True)/den+2*.88*.20*(a*p).sum(1,keepdims=True)/den
 q2=np.maximum(q2,0);scale=np.maximum(1,np.sqrt(q2));q=(.88*p+.20*ap)/scale
 return a,h,q,q2/(scale**2),slow

def isolated(seeds,k,gamma,steps):
 x,f,z,r=init(seeds);p=z@M.T;n2=(z*z).sum(1,keepdims=True);B=len(seeds);seen=np.zeros_like(x,dtype=bool);active_ticks=np.zeros(B,int);first=np.full(B,-1);last=first.copy();peak=np.zeros(B,int);streak=np.zeros(B,int);longest=np.zeros(B,int);runs=np.zeros(B,int);prev=np.ones(B,int)*-1;switch=np.zeros(B,int);trace=[[] for _ in seeds]
 for t in range(steps+1):
  active=x>=.18;n=active.sum(1);hit=n>0;seen|=active;active_ticks+=hit;peak=np.maximum(peak,n);first[hit&(first<0)]=t;last[hit]=t
  runs+=hit&(streak==0);streak=np.where(hit,streak+1,0);longest=np.maximum(longest,streak)
  dom=x.argmax(1);chg=hit&(prev>=0)&(dom!=prev);switch+=chg
  for j in np.flatnonzero(hit&(dom!=prev)):
   if len(trace[j])<40:trace[j].append([int(t),int(dom[j]),int(n[j])])
  prev=np.where(hit,dom,-1)
  x,f,p,n2,r=step_proj(x,f,p,n2,r,k,gamma)
 reach=seen.sum(1)
 rows=[{'seed':int(s),'active_ticks':int(active_ticks[j]),'first_tick':int(first[j]),'last_tick':int(last[j]),'longest_contiguous_ticks':int(longest[j]),'episode_count':int(runs[j]),'peak_nodes':int(peak[j]),'nodes_reached':int(reach[j]),'switches':int(switch[j]),'active_at_end':bool(last[j]==steps),'trace':trace[j]} for j,s in enumerate(seeds)]
 hits=longest>0;small=reach<=76;tail=(longest>=100)&small
 sm={'count':B,'silent':int((~hits).sum()),'duration_1_9':int(((longest>=1)&(longest<=9)).sum()),'duration_10_49':int(((longest>=10)&(longest<=49)).sum()),'duration_50_99':int(((longest>=50)&(longest<=99)).sum()),'duration_100_299':int(((longest>=100)&(longest<=299)).sum()),'duration_300_plus':int((longest>=300).sum()),'localized_long_100_plus':int(tail.sum()),'wide_77_plus':int((reach>76).sum()),'active_at_end':int((last==steps).sum()),'median_duration_given_activity':float(np.median(longest[hits])) if hits.any() else 0,'p95_duration_given_activity':float(np.percentile(longest[hits],95)) if hits.any() else 0,'max_duration':int(longest.max()),'mean_peak_given_activity':float(peak[hits].mean()) if hits.any() else 0,'mean_switches_given_activity':float(switch[hits].mean()) if hits.any() else 0}
 return {'summary':sm,'rows':rows}
# Independent development seeds, finite preregistered candidate designs.
spec=[(.07,0),(.035,0),(.05,.35),(.05,.60),(.05,.90),(.07,.60),(.07,.90),(.035,.60)]
dev={}
for k,g in spec:
 key=f'{k}:{g}';dev[key]=isolated(list(range(6001,6065)),k,g,400)['summary'];print('DEV',key,dev[key],flush=True)
# Rank by wide/end penalties, then localized long chains, then preserve ordinary episodes.
# A design can fail to produce any tail; do not claim success. Exclude fixed baseline in choosing.
candidates=[(k,g) for k,g in spec if g>0]
def score(pair):
 v=dev[f'{pair[0]}:{pair[1]}'];return (v['wide_77_plus']+v['active_at_end'], -v['localized_long_100_plus'], -v['duration_50_99'], -v['duration_10_49'],pair[0],pair[1])
chosen=min(candidates,key=score);print('SELECTED',chosen,flush=True)
(R/'v6-development.json').write_text(json.dumps({'dev':dev,'chosen':chosen},indent=2))
test=list(range(7001,7513));holdout={}
for name,k,g in [('v5_strong_damping',.07,0),('v5_moderate_damping',.035,0),('v6_dynamic_local_trace',*chosen)]:
 v=isolated(test,k,g,800);holdout[name]=v;print('HOLDOUT',name,v['summary'],flush=True);(R/'v6-holdout-partial.json').write_text(json.dumps(holdout,indent=2,ensure_ascii=False))
# Long uninterrupted experiment with stochastic INTERNAL pulses only. Separate matched seeds.
def continuous(seeds,k,g,T=6000,p=.025):
 B=len(seeds);x=np.zeros((B,N),np.float32);f=x.copy();z=np.zeros((B,D),np.float32);r=x.copy();rng=[np.random.default_rng(s) for s in seeds];pulse=np.zeros(B,int);quiet=np.zeros(B,int);peak=np.zeros(B,int);streak=np.zeros(B,int);longest=np.zeros(B,int);wide=np.zeros(B,int);episodes=[[] for _ in seeds]
 for t in range(T):
  for j,u in enumerate(rng):
   if u.random()<p:
    q=u.standard_normal(D).astype(np.float32);z[j]+=.8*q/np.linalg.norm(q);z[j]/=max(1,np.linalg.norm(z[j]));pulse[j]+=1
  x,f,z,r=step(x,f,z,r,k,g)
  n=(x>=.18).sum(1);active=n>0;peak=np.maximum(peak,n);quiet+=~active;wide+=n>76
  for j in np.flatnonzero((~active)&(streak>0)):episodes[j].append(int(streak[j]))
  streak=np.where(active,streak+1,0);longest=np.maximum(longest,streak)
 for j in np.flatnonzero(streak>0):episodes[j].append(int(streak[j]))
 rows=[{'seed':s,'pulses':int(pulse[j]),'quiet_fraction':float(quiet[j]/T),'wide_fraction':float(wide[j]/T),'longest_contiguous_ticks':int(longest[j]),'peak_nodes':int(peak[j]),'episodes':episodes[j]} for j,s in enumerate(seeds)]
 lengths=[v for a in episodes for v in a]
 return {'rows':rows,'summary':{'runs':B,'pulses_mean':float(pulse.mean()),'quiet_fraction_mean':float((quiet/T).mean()),'wide_fraction_mean':float((wide/T).mean()),'max_episode':max(lengths or [0]),'episodes_total':len(lengths),'episodes_ge100':sum(i>=100 for i in lengths),'episodes_ge300':sum(i>=300 for i in lengths),'episode_median':float(np.median(lengths or [0])),'peak_nodes_mean':float(peak.mean())}}
long={}
for name,k,g,p in [('v5_strong_damping',.07,0,.025),('v6_dynamic_local_trace',*chosen,.025),('zero_perturbation_control',*chosen,0)]:
 v=continuous(list(range(8001,8013)),k,g,p=p);long[name]=v;print('CONTINUOUS',name,v['summary'],flush=True)
assert long['zero_perturbation_control']['summary']['quiet_fraction_mean']==1 and hashlib.sha256(M.tobytes()).hexdigest()==sha
res={'memory_count':N,'memory_dimension':D,'memory_sha':sha,'fixed_node_timescale_minmax':[float(tau.min()),float(tau.max())],'zero_external_input_all_trials':True,'development':dev,'chosen':chosen,'heldout_512_seeds_800_ticks':holdout,'continuous_12_seeds_6000_ticks':long,'caution':'ticks are computational steps, not biological seconds; distributions are not evidence for consciousness; duration is contiguous threshold crossing, breadth measured separately.'}
(R/'temporal-v6-results.json').write_text(json.dumps(res,indent=2,ensure_ascii=False));print('COMPLETE',flush=True)
