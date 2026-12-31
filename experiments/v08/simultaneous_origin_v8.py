"""V8 corrected: simultaneous nonsemantic random perturbation and external semantic feedback; fixed V6 architecture."""
import numpy as np,json,hashlib
from pathlib import Path
R=Path(__file__).parent;src=(R/'temporal_longtail_v6_projected.py').read_text().split('# Independent development seeds')[0];ns={'__file__':str(R/'temporal_longtail_v6_projected.py')};exec(src,ns)
M=ns['M'];N,D=M.shape;hash0=hashlib.sha256(M.tobytes()).hexdigest();F=np.load(R/'feedback_embeddings_v7.npy');obs=json.loads((R/'feedback_observations_v7.json').read_text());texts=ns['texts'];assert F.shape==(12,384)
# Fixed matched observations and random directions; not selected on outcomes.
seeds=list(range(21001,21257));B=len(seeds);rngs=[np.random.default_rng(s) for s in seeds];inds=np.array([int(r.integers(0,12)) for r in rngs]);noise=np.array([r.standard_normal(D) for r in rngs],dtype=np.float32);noise/=np.linalg.norm(noise,axis=1,keepdims=True);cue=F[inds]
def sensory(e):return .7*np.maximum(e@M.T-.15,0)
def inject(x,z,e):
 x=np.minimum(.95,x+sensory(e));z=z+.8*e;z/=np.maximum(1,np.linalg.norm(z,axis=1,keepdims=True));return x,z
def isolated(mode,k,g,T=400):
 x=np.zeros((B,N),np.float32);f=x.copy();r=x.copy();z=np.zeros((B,D),np.float32)
 if mode=='random_only' or mode=='sequential':z=.8*noise.copy()
 elif mode=='external_only':x,z=inject(x,z,cue)
 elif mode in ('simultaneous','simultaneous_energy_matched'):
  x=sensory(cue);z=.8*(cue+noise)
  if mode=='simultaneous_energy_matched':z*=.8/np.maximum(1e-8,np.linalg.norm(z,axis=1,keepdims=True))
  else:z/=np.maximum(1,np.linalg.norm(z,axis=1,keepdims=True))
 # Keep full z for shared initial 12-step window, to support the sequential timing control.
 seen=np.zeros_like(x,dtype=bool);peak=np.zeros(B,int);streak=np.zeros(B,int);longest=np.zeros(B,int);first=np.full(B,-1);last=first.copy();total=np.zeros(B,int);prior=first.copy();switch=np.zeros(B,int);trace=[[] for _ in seeds];tr=np.zeros((T+1,B,N),np.float16);zalign=np.zeros((T+1,B),np.float32)
 def record(t,x,zproj):
  active=x>=.18;n=active.sum(1);hit=n>0;seen[:]|=active;peak[:]=np.maximum(peak,n);streak[:]=np.where(hit,streak+1,0);longest[:]=np.maximum(longest,streak);first[hit&(first<0)]=t;last[hit]=t;total[:]+=hit;dom=x.argmax(1);switch[:]+=hit&(prior>=0)&(dom!=prior)
  for j in np.flatnonzero(hit&(dom!=prior)):
   if len(trace[j])<25:trace[j].append({'t':t,'node':int(dom[j]),'active_nodes':int(n[j]),'memory':texts[dom[j]]})
  prior[:]=np.where(hit,dom,-1);tr[t]=x;zalign[t]=zproj
 # Extend projection with external cue dot product for measured semantic alignment, exact without new inputs.
 for t in range(13):
  if t==12 and mode=='sequential':x,z=inject(x,z,cue)
  za=(z*cue).sum(1)/np.maximum(np.linalg.norm(z,axis=1),1e-9);record(t,x,za)
  if t<12:x,f,z,r=ns['step'](x,f,z,r,k,g)
 p=z@M.T;n2=(z*z).sum(1,keepdims=True);ce=(M@cue.T).T;cz=(z*cue).sum(1,keepdims=True)
 for t in range(13,T+1):
  # Update cue dot product with same linear aggregate and norm clamp.
  oldn=n2.copy();a,h,pp,q2,rr=ns['step_proj'](x,f,p,n2,r,k,g);den=a.sum(1,keepdims=True)+.25;agg=(a*ce).sum(1,keepdims=True)/den
  ap=a@ns['G']/den;rawnorm=.88**2*n2+.20**2*(a*ap).sum(1,keepdims=True)/den+2*.88*.20*(a*p).sum(1,keepdims=True)/den
  sc=np.maximum(1,np.sqrt(np.maximum(rawnorm,0)));cz=(.88*cz+.20*agg)/sc;x,f,p,n2,r=a,h,pp,q2,rr;record(t,x,(cz[:,0]/np.maximum(np.sqrt(n2[:,0]),1e-9)))
 rows=[{'seed':seeds[j],'observation_index':int(inds[j]),'observation':obs[inds[j]],'first_active':int(first[j]),'last_active':int(last[j]),'total_active_ticks':int(total[j]),'longest_contiguous_ticks':int(longest[j]),'peak_nodes':int(peak[j]),'unique_nodes':int(seen[j].sum()),'dominant_switches':int(switch[j]),'active_at_400':bool(last[j]==T),'mean_early_cue_alignment':float(zalign[:31,j].mean()),'trace':trace[j]} for j in range(B)]
 hit=longest>0;reach=seen.sum(1)
 summary={'count':B,'silent':int((~hit).sum()),'duration_1_9':int(((longest>=1)&(longest<=9)).sum()),'duration_10_49':int(((longest>=10)&(longest<=49)).sum()),'duration_50_99':int(((longest>=50)&(longest<=99)).sum()),'duration_100_plus':int((longest>=100).sum()),'wide_77_plus':int((reach>76).sum()),'active_at_400':int((last==T).sum()),'max_duration':int(longest.max()),'median_duration_given_activation':float(np.median(longest[hit])) if hit.any() else 0,'mean_peak_nodes':float(peak.mean()),'mean_early_cue_alignment':float(zalign[:31].mean())}
 return {'summary':summary,'rows':rows},seen,tr
def ongoing(mode,k,g,T=2000):
 seeds2=list(range(22001,22017));rr=[np.random.default_rng(s) for s in seeds2];b=len(rr);x=np.zeros((b,N),np.float32);f=x.copy();r=x.copy();z=np.zeros((b,D),np.float32);count=np.zeros(b,int);quiet=np.zeros(b,int);wide=np.zeros(b,int);streak=np.zeros(b,int);longest=np.zeros(b,int);runs=[[] for _ in range(b)]
 for t in range(T):
  for j,rng in enumerate(rr):
   yes=rng.random()<.025
   if not yes:continue
   i=int(rng.integers(0,12));v=rng.standard_normal(D).astype(np.float32);v/=np.linalg.norm(v);count[j]+=1
   if mode in ('external_only','simultaneous'):
    x[j]=np.minimum(.95,x[j]+sensory(F[i:i+1])[0]);z[j]+=.8*F[i]
   if mode in ('random_only','simultaneous'):z[j]+=.8*v
   z[j]/=max(1,np.linalg.norm(z[j]))
  x,f,z,r=ns['step'](x,f,z,r,k,g);n=(x>=.18).sum(1);hit=n>0;quiet+=~hit;wide+=n>76
  for j in np.flatnonzero((~hit)&(streak>0)):runs[j].append(int(streak[j]))
  streak=np.where(hit,streak+1,0);longest=np.maximum(longest,streak)
 for j in np.flatnonzero(streak>0):runs[j].append(int(streak[j]))
 return {'count':b,'ticks':T,'mean_events':float(count.mean()),'quiet_fraction':float((quiet/T).mean()),'wide_fraction':float((wide/T).mean()),'max_contiguous_duration':int(longest.max()),'episode_count':sum(map(len,runs)),'episode_100_plus':sum(v>=100 for a in runs for v in a),'rows':[{'seed':s,'event_count':int(count[j]),'quiet_fraction':float(quiet[j]/T),'episodes':runs[j],'longest':int(longest[j])} for j,s in enumerate(seeds2)]}
modes=['none','random_only','external_only','simultaneous','simultaneous_energy_matched','sequential'];allres={}
for label,k,g in [('stable_v6',.035,.6)]: # fixed already-tested architecture; no new edge interventions
 d={};masks={};trajectories={}
 for mode in modes:
  v,mask,tr=isolated(mode,k,g);d[mode]=v;masks[mode]=mask
  if mode in ('random_only','external_only','simultaneous','simultaneous_energy_matched'):trajectories[mode]=tr
  print(label,mode,v['summary'],flush=True)
  (R/'v8-simultaneous-partial.json').write_text(json.dumps(d,ensure_ascii=False))
 union=masks['random_only']|masks['external_only'];sy={}
 for both in ['simultaneous','simultaneous_energy_matched']:
  new=(masks[both]&~union).sum(1);sy[both]={'trials_with_memory_not_reached_in_either_alone':int((new>0).sum()),'mean_new_nodes_beyond_union':float(new.mean()),'mean_absolute_path_difference_vs_external_only':float(np.abs(trajectories[both].astype(np.float32)-trajectories['external_only'].astype(np.float32)).mean()),'note':'Nonlinear threshold-crossing differences, not generation of new facts.'}
 print('JOINT',sy,flush=True)
 allres[label]={'conditions':d,'joint_effect':sy}
long={}
for mode in ['random_only','external_only','simultaneous']:
 v=ongoing(mode,.035,.6);long[mode]=v;print('CONTINUOUS',mode,{k:v[k] for k in v if k!='rows'},flush=True)
assert hashlib.sha256(M.tobytes()).hexdigest()==hash0
(R/'v8-simultaneous-results.json').write_text(json.dumps({'memory_unchanged':True,'memory_count':N,'actual_external_vector_count':len(F),'matched_random_seeds':len(seeds),'architecture':'same V6 stable dynamics, no new gates','isolated':allres,'continuous_same_event_timing':long,'caution':'simulated external observation, no subjective state evidence; simultaneous_energy_matched controls total z amplitude, sensory channel same across external variants; sequential delayed 12 ticks'},indent=2,ensure_ascii=False));print('COMPLETE',flush=True)
