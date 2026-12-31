"""
V4: immutable memory representations (M) vs continuous mutable internal meaning vector z.
Synthetic proof. No language generation, no consciousness or factual claims.
"""
import json,hashlib,numpy as np
from pathlib import Path
R=Path(__file__).parent;D=json.loads((R/'memory_corpus.json').read_text());TEXT=[t for v in D['groups'].values() for t in v]
M=np.load(R/'memory_embeddings.npy')[:48].astype(np.float64);N,Dim=M.shape;M.setflags(write=False);Mhash=hashlib.sha256(M.tobytes()).hexdigest()
S=M@M.T;np.fill_diagonal(S,-np.inf);I=np.argsort(-S,axis=1)[:,:6];W=np.maximum(np.take_along_axis(S,I,axis=1),0)+.05;W=W/W.sum(axis=1,keepdims=True)*1.45
# V4 parameters fixed for first execution, not fitted to test triples.
def step(x,f,z,enable=True,gain=.42):
 drive=gain*np.maximum(M@z-.08,0) if enable else 0
 a=np.maximum(0,np.tanh(.34*x+.55*(W*x[I]).sum(axis=1)+drive-.40*f-.10*x.mean()))
 h=.94*f+.06*a
 # z is not a label or a memory id. Its amplitude can decay even with no stimulus.
 aggregate=(a@M)/(a.sum()+.25)
 q=.88*z+.20*aggregate if enable else np.zeros(Dim)
 norm=np.linalg.norm(q)
 if norm>1:q/=norm
 return a,h,q
def warmup(context):
 x=np.zeros(N);x[context]=.8;f=np.zeros(N);z=np.zeros(Dim)
 for _ in range(10):x,f,z=step(x,f,z)
 return z
# Same current memory, different prior context. All cases specified before running.
CASES=[(47,0,20),(11,40,8),(32,0,33),(4,16,37),(28,24,25),(14,10,25),(21,20,3),(44,42,47)]
def run(anchor,z,enable,steps=24):
 x=np.zeros(N);x[anchor]=.8;f=np.zeros(N);xtrace=[x.copy()];ztrace=[z.copy()]
 for _ in range(steps):x,f,z=step(x,f,z,enable)
 xtrace=np.array(xtrace);ztrace=np.array(ztrace)
 # Need actual complete trajectories, not just selected textual outputs.
 # previous loop's intermediate allocations recorded by rerunning identical initial conditions below.
 return x,f,z
def trace(anchor,z,enable,steps=24):
 x=np.zeros(N);x[anchor]=.8;f=np.zeros(N);xs=[x.copy()];zs=[z.copy()]
 for _ in range(steps):
  x,f,z=step(x,f,z,enable);xs.append(x.copy());zs.append(z.copy())
 return np.array(xs),np.array(zs),(x,f,z)
def describe(a):
 v=a[1:].max(0);return [{'id':int(i),'text':TEXT[i],'peak':float(v[i])} for i in np.argsort(-v)[:5]]
rows=[]
for k,(anchor,c1,c2) in enumerate(CASES):
 a=warmup(c1);b=warmup(c2)
 x1,z1,st=trace(anchor,a.copy(),True);x2,z2,_=trace(anchor,b.copy(),True)
 x0,_,_=trace(anchor,np.zeros(Dim),False);x00,_,_=trace(anchor,np.zeros(Dim),False)
 d=float(np.abs(x1-x2).mean());dz=float(np.linalg.norm(z1[-1]-z2[-1]));v1=x1[1:].max(0);v2=x2[1:].max(0)
 rows.append({'case':k,'anchor':TEXT[anchor],'prior_context_a':TEXT[c1],'prior_context_b':TEXT[c2],'fixed_baseline_delta':float(np.abs(x0-x00).mean()),'meaning_state_initial_l2_difference':float(np.linalg.norm(a-b)),'meaning_state_final_l2_difference':dz,'mean_activation_trajectory_delta':d,'top5_a':describe(x1),'top5_b':describe(x2),'top5_fixed':describe(x0),'context_specific_a':float(v1[c1]-v1[c2]),'context_specific_b':float(v2[c2]-v2[c1]),'top5_intersection':len(set(np.argsort(-v1)[:5])&set(np.argsort(-v2)[:5]))})
# Checkpoint real dynamic state and RNG-independent continuation. Restore exact trajectory.
a,c1,c2=CASES[0];_,_,(x,f,z)=trace(a,warmup(c1),True,12)
np.savez(R/'meaning-state-checkpoint-v4.npz',x=x,f=f,z=z,memory_sha=Mhash)
saved=np.load(R/'meaning-state-checkpoint-v4.npz');assert str(saved['memory_sha'])==Mhash
u=[x.copy(),f.copy(),z.copy()];v=[saved[k].copy() for k in ['x','f','z']]
for _ in range(30):u=list(step(*u));v=list(step(*v))
roundtrip=max(float(np.max(np.abs(q-w))) for q,w in zip(u,v));assert roundtrip==0
# Strictly nonsemantic perturbation: random direction in latent space with zero memory activation.
random_runs=[]
for seed in range(1011,1041):
 rng=np.random.default_rng(seed);z=rng.standard_normal(Dim);z=.8*z/np.linalg.norm(z);x=np.zeros(N);f=np.zeros(N)
 xs=[];zs=[];dominant=[];seen=set()
 for t in range(121):
  active=np.flatnonzero(x>=.18);xs.append(len(active));zs.append(float(np.linalg.norm(z)));seen.update(active.tolist())
  if len(active):
   j=int(x.argmax())
   if not dominant or dominant[-1]['id']!=j:dominant.append({'t':t,'id':j,'text':TEXT[j]})
  x,f,z=step(x,f,z)
 random_runs.append({'seed':seed,'ticks_above_threshold':sum(v>0 for v in xs),'peak_nodes':max(xs),'memory_nodes_reached':len(seen),'latent_norm_final':zs[-1],'dominant_sequence':dominant,'max_latent_norm':max(zs)})
assert hashlib.sha256(M.tobytes()).hexdigest()==Mhash
res={'model':'immutable-memory-vectors with mutable continuous z','memory_vector_sha':Mhash,'memory_unchanged':True,'memory_count':N,'meaning_dimension':Dim,'parameters':{'memory_graph_gain':.55,'meaning_to_memory_gain':.42,'meaning_retention':.88,'memory_to_meaning_gain':.20,'memory_activation_threshold_for_measurement':.18},'cases':rows,'checkpoint_exact_30_step_roundtrip_max_error':roundtrip,'random_latent_trials':random_runs,'summary':{'cases':len(rows),'average_trajectory_delta':float(np.mean([r['mean_activation_trajectory_delta'] for r in rows])),'average_final_z_delta':float(np.mean([r['meaning_state_final_l2_difference'] for r in rows])),'top5_mean_overlap':float(np.mean([r['top5_intersection'] for r in rows])),'context_a_preference_positive':sum(r['context_specific_a']>0 for r in rows),'context_b_preference_positive':sum(r['context_specific_b']>0 for r in rows),'random_latent_trials_with_any_memory_activity':sum(r['ticks_above_threshold']>0 for r in random_runs),'random_seed_count':len(random_runs)}}
(R/'mutable-meaning-v4-results.json').write_text(json.dumps(res,ensure_ascii=False,indent=2))
print(json.dumps(res['summary'],indent=2));print('FIRST CASE',json.dumps(rows[0],ensure_ascii=False,indent=2))
