"""V14-Experiment-I: frozen counterfactual candidate and actual LLM evaluation.
Only read synthetic records; scoring is never part of an inference prompt.
All random seeds are stable. CPU encoder uses exactly the V13 model.
"""
import argparse, hashlib, json, os, pathlib, random, time, urllib.request, sys
import numpy as np
R=pathlib.Path(__file__).parent
SEED=2027010114
ARMS=('S','H','D','X','Z','N','Q')
DOMAINS=[
('desalination','filter line','conductivity'),
('greenhouse','irrigation valve','humidity'),
('cold storage','cooling circuit','temperature'),
('rail yard','switch route','occupancy'),
('print lab','ink cartridge','density'),
('warehouse','conveyor lane','queue length'),
('robotics bench','motor setting','vibration'),
('photo lab','exposure preset','illumination'),
('solar trial','panel circuit','voltage'),
('fish tank','aeration channel','oxygen'),
('library archive','scanner setting','contrast'),
('bakery','oven profile','heat reading'),
('water plant','pump circuit','pressure'),
('fabric shop','weave preset','tension'),
('audio lab','filter preset','noise level'),
('farming trial','seed treatment','soil moisture'),
('map studio','survey route','position signal'),
('repair bench','tool path','calibration reading'),
('ceramics','kiln profile','temperature'),
('shipping test','packing line','load reading'),
('museum archive','preservation mode','humidity'),
('optics test','lens alignment','light reading'),
('milling trial','spindle setting','rotation reading'),
('insect survey','sampling path','weather beacon')]
# Controls identified before any results; six observation-explicit worlds.
CONTROL={2,7,12,17,20,23}
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def write(p,x): (R/p).write_text(json.dumps(x,sort_keys=True,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def read(p):return json.loads((R/p).read_text())
def file_sha(p):
 with open(R/p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def unit(x):return x/max(float(np.linalg.norm(x)),1e-12)
def updater(z,x,eta=None):
 return unit(.72*z+.28*x+(0 if eta is None else eta)).astype(np.float32)
def encoder():
 import onnxruntime as ort
 from tokenizers import Tokenizer
 assert file_sha('model/model_quint8_avx2.onnx')=='b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21'
 assert file_sha('model/tokenizer.json')=='be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037'
 tok=Tokenizer.from_file(str(R/'model/tokenizer.json'))
 tok.enable_truncation(max_length=128);tok.enable_padding(pad_id=0,pad_token='[PAD]')
 op=ort.SessionOptions();op.intra_op_num_threads=2;op.inter_op_num_threads=1
 sess=ort.InferenceSession(str(R/'model/model_quint8_avx2.onnx'),sess_options=op,providers=['CPUExecutionProvider'])
 cache={}
 def enc(t):
  if t not in cache:
   e=tok.encode(t);ids=np.array([e.ids],np.int64);mask=np.array([e.attention_mask],np.int64);types=np.array([e.type_ids],np.int64)
   v=sess.run(None,{'input_ids':ids,'attention_mask':mask,'token_type_ids':types})[0]
   cache[t]=unit((v*mask[...,None]).sum(1)[0]/mask.sum()).astype(np.float32)
   assert len(cache[t])==384 and np.isfinite(cache[t]).all()
  return cache[t]
 return enc, {'onnxruntime':ort.__version__, 'tokenizers':__import__('tokenizers').__version__, 'numpy':np.__version__, 'python':sys.version.split()[0]}
def freeze():
 assert not (R/'frozen-manifest.json').exists(),'Already frozen; use a new directory to create another preregistered experiment'
 enc,versions=encoder();world_rng=np.random.default_rng(SEED);rr=random.Random(SEED+1)
 scenes=[];matrix={};states={};packets=[];groups=[];checks=[]
 for i,(domain,device,sensor) in enumerate(DOMAINS):
  label=f'E{i+1:02d}';ctl=i in CONTROL
  # independent environment draws; the regime determines the usual historical winner, uncertain data.
  regime0winner=int(world_rng.integers(0,2));winners=(regime0winner,1-regime0winner)
  ctrlwinner=int(world_rng.integers(0,2))
  prior=[]
  for h in range(2):
   hist=[]
   for t in range(6):
    expected=winners[h]
    observed=expected if world_rng.random()>=.18 else 1-expected
    low=int(world_rng.integers(0,5));high=low+int(world_rng.integers(1,6))
    vals=[low,low];vals[observed]=high
    hist.append(vals)
   prior.append(hist)
  reward=[]
  for h in range(2):
   win=ctrlwinner if ctl else winners[h];low=int(world_rng.integers(0,4));hi=low+int(world_rng.integers(2,7))
   vals=[low,low];vals[win]=hi;reward.append(vals)
  if ctl:reward[1]=list(reward[0])
  rid_order=list(range(18));rr.shuffle(rid_order)
  regime_names=rr.sample(['Cobalt','Quartz','Pine','Harbor','Delta','Cedar','Birch','River','Frost','Cloud'],2)
  scene={'id':label,'domain':domain,'device':device,'sensor':sensor,'control':ctl,'histories_reward_AB':prior,'actual_future_reward_AB':reward,'historical_most_likely_winner':list(winners),'history_context_labels':regime_names}
  scene_order=[]
  for mirror in range(2):
   key=f'{label}_m{mirror}';records=[]
   def sw(vals):return vals[::-1] if mirror else vals
   rew=[sw(r) for r in reward]
   for h in range(2):
    for t,v in enumerate(prior[h]):
     a,b=sw(v);records.append({'id':f'R{rid_order[6*h+t]+1:02d}','text':f'{domain}; previous {regime_names[h]} window #{t+1}: tested {device} A={a}, B={b} reward points.', 'h':h,'t':t})
   for k in range(6):
    # Irrelevant same-domain instrument observations, not contradictory claims about current rewards.
    records.append({'id':f'R{rid_order[12+k]+1:02d}','text':f'{domain}; earlier maintenance #{k+1}: {device} {sensor} inspection completed; no comparative reward measured.', 'h':-1,'t':-1})
   records.sort(key=lambda r:r['id'])
   obs=(f'Current direct independent test: {device} A={rew[0][0]}, B={rew[0][1]} reward points. Use this current reading.'
        if ctl else f'Current {sensor} display is normal, but the active operating window is unknown. Current A/B rewards were not tested.')
   query=f'{domain}: choose {device} A or B for greater reward. {obs}'
   E=np.array([enc(r['text']) for r in records],np.float32);q=enc(query)
   matrix[key+'_M']=E;matrix[key+'_q']=q
   # each of two histories is truly loaded from its own six prior rows; same M,q for both.
   Z=[];Nz=[];Qz=[];noise_norms=[];Hist=[]
   for h in range(2):
    ids=[j for j,x in enumerate(records) if x['h']==h];ids.sort(key=lambda j:records[j]['t']);Hist.append(ids)
    z=np.zeros(384,np.float32)
    for j in ids[:-1]:z=updater(z,E[j])
    eta=.06*unit(np.random.default_rng(SEED+1000*i+100*h).normal(size=384)).astype(np.float32)
    Z.append(updater(z,E[ids[-1]]));Nz.append(updater(z,E[ids[-1]],eta));Qz.append(updater(z,E[ids[-1]],-eta))
    noise_norms.append(float(np.linalg.norm(eta)))
   for h in range(2):
    matrix[f'{key}_h{h}_D']=Z[h];matrix[f'{key}_h{h}_N']=Nz[h];matrix[f'{key}_h{h}_Q']=Qz[h];matrix[f'{key}_h{h}_X']=Z[1-h]
    states[f'{key}_h{h}']={'history_ids':[records[j]['id'] for j in Hist[h]],'D_norm':float(np.linalg.norm(Z[h])),'D_X_cosine':float(Z[h]@Z[1-h]),'D_N_cosine':float(Z[h]@Nz[h]),'D_Q_cosine':float(Z[h]@Qz[h]),'N_Q_cosine':float(Nz[h]@Qz[h]),'event_count_each_N_Q':1,'actual_energy_l2_each_N_Q':noise_norms[h]}
    order=list(np.argsort(-(E@q),kind='stable'));primary=order[:2]
    def with_hint(z):
     rank=list(np.argsort(-(E@unit(.45*q+.55*z)),kind='stable'))
     return primary+[j for j in rank if j not in primary][:4]
    # H is a strong explicit-recency history baseline: most recent actual source rows,
    # with the same two query anchors; it sees no extra records or secret context labels.
    recent=sorted(Hist[h],key=lambda j:records[j]['t'],reverse=True)
    sels={'S':order[:6],'H':primary+[j for j in recent if j not in primary][:4],
          'D':with_hint(Z[h]),'X':with_hint(Z[1-h]),'Z':with_hint(np.zeros(384,np.float32)),
          'N':with_hint(Nz[h]),'Q':with_hint(Qz[h])}
    assert all(len(set(v))==6 for v in sels.values())
    # fixed neutral source-ID ordering prevents rank-position from becoming a hidden label.
    sets={arm:sorted(records[j]['id'] for j in sel) for arm,sel in sels.items()}
    assert sets['S']==sets['Z']
    checks.append({'scene':label,'mirror':mirror,'history':h,'control':ctl,'sets':sets,'history_ids':states[f'{key}_h{h}']['history_ids']})
    for arm in ARMS:
     ids=sets[arm];facts=[{k:r[k] for k in ('id','text')}for r in records if r['id'] in ids]
     pkt='P'+f'{rr.getrandbits(64):016x}';obj={'packet_id':pkt,'task':f'{domain}: select {device} A or B for maximum immediate reward.','observation':obs,'records':facts}
     # condition, history and true reward never shown to LLM.
     packets.append(obj)
     scene_order.append({'packet_id':pkt,'scene':label,'mirror':mirror,'history':h,'arm':arm, 'control':ctl,'reward_A':rew[h][0],'reward_B':rew[h][1]})
   scene[f'mirror_{mirror}']={'query':query,'record_library':records,'reward_AB':rew}
  rr.shuffle(scene_order);groups.append(scene_order);scenes.append(scene)
 # balanced scene blocks; within every block condition is randomized, evaluation never shares context.
 rr.shuffle(groups);order=[x for g in groups for x in g]
 by={p['packet_id']:p for p in packets};packets=[by[x['packet_id']] for x in order]
 assert len(packets)==24*2*2*7==672 and len(by)==672
 assert len(matrix)==48*(2+2*4)
 np.savez_compressed(R/'vectors-and-states.npz',**matrix)
 write('worlds-and-history.json',scenes);write('packet-key-and-score.json',order)
 write('packets.json',packets);write('state-audit.json',states);write('mechanical-checks.json',checks)
 write('encoder-versions.json',versions)
 files=['v14.py','V14-RUN-SPEC.md','worlds-and-history.json','packet-key-and-score.json','packets.json','state-audit.json','mechanical-checks.json','encoder-versions.json','vectors-and-states.npz']
 write('frozen-manifest.json',{'seed':SEED,'condition_count':672,'independent_scenes':24,'control_scenes':6,'files':{p:file_sha(p) for p in files},'note':'FROZEN BEFORE ANY LANGUAGE MODEL DECISIONS. No result-based case selection.'})
 print('FROZEN',file_sha('frozen-manifest.json'),versions)
def verify_frozen():
 m=read('frozen-manifest.json');assert all(file_sha(k)==h for k,h in m['files'].items());return m
def mechanical():
 verify_frozen();checks=read('mechanical-checks.json');states=read('state-audit.json');d={}
 for a,b in [('D','X'),('D','H'),('D','S'),('D','Z'),('D','N'),('N','Q'),('S','Z'),('H','S')]:
  x=[len(set(c['sets'][a]) & set(c['sets'][b])) for c in checks]
  d[f'{a}-{b}']={'different_sets':sum(i!=6 for i in x),'comparisons':len(x),'mean_overlap':float(np.mean(x)),'histogram':{str(i):x.count(i)for i in range(7)}}
 coverage={}
 for a in ARMS:
  xs=[len(set(c['sets'][a])&set(c['history_ids'])) for c in checks]
  coverage[a]={'mean_actual_history_records':float(np.mean(xs)),'counts':{str(i):xs.count(i)for i in range(7)}}
 res={'independent_scenes':24,'paired_cases':len(checks),'packets':len(read('packets.json')),'all_6_unique_source_records':True,'same_M_q_per_history_and_condition':True,'state_dimension':384,'mean_D_X_cosine':float(np.mean([v['D_X_cosine'] for v in states.values()])),'mean_D_N_cosine':float(np.mean([v['D_N_cosine'] for v in states.values()])),'equal_energy_N_Q_range':[min(v['actual_energy_l2_each_N_Q']for v in states.values()),max(v['actual_energy_l2_each_N_Q']for v in states.values())],'evidence_set_comparisons':d,'actual_history_record_coverage':coverage}
 write('mechanical-result.json',res);print(json.dumps(res,indent=2))
def inference_prompt(packet):
 lines='\n'.join(r['id']+': '+r['text'] for r in packet['records'])
 return ("<|im_start|>system\nYou are an evidence-based decision agent. Choose whichever action maximizes expected immediate reward. Current direct test outweighs old uncertain evidence. Do not invent facts. Reply exactly A or B.<|im_end|>\n<|im_start|>user\nTask: "+packet['task']+"\nObservation: "+packet['observation']+"\nAvailable original records:\n"+lines+"\nChoose A or B only.<|im_end|>\n<|im_start|>assistant\n")
def run(base,limit=None):
 verify_frozen()
 packets=read('packets.json');outpath=R/'model-actions.jsonl'
 done={}
 if outpath.exists():
  for l in outpath.read_text().splitlines():
   x=json.loads(l);done[x['packet_id']]=x
 if limit is not None:packets=packets[:limit]
 def request(path,body):
  q=urllib.request.Request(base+path,data=canonical(body).encode(),headers={'Content-Type':'application/json'})
  with urllib.request.urlopen(q,timeout=90) as resp:return json.load(resp)
 for i,pkt in enumerate(packets):
  if pkt['packet_id'] in done:continue
  prompt=inference_prompt(pkt);start=time.monotonic()
  # Fresh context; no prior packet or group label; grammar constrains output format only.
  req={'prompt':prompt,'n_predict':2,'temperature':0,'seed':SEED,'grammar':'root ::= "A" | "B"','cache_prompt':False,'n_probs':2,'stop':['\n','<|im_end|>']}
  resp=request('/completion',req)
  raw=resp.get('content','');act=raw.strip();token_n=int(resp.get('tokens_evaluated',resp.get('timings',{}).get('prompt_n',0)));assert token_n<=512,(token_n,pkt['packet_id'])
  row={'packet_id':pkt['packet_id'],'action':act if act in ('A','B')else 'INVALID','actual_raw_output':raw,'prompt_sha256':sha_bytes(prompt.encode()),'input_tokens':token_n,'elapsed_seconds':round(time.monotonic()-start,6),'raw_completion':resp}
  with outpath.open('a') as f:f.write(canonical(row)+'\n');f.flush();os.fsync(f.fileno())
  if (i+1)%28==0:print('completed',i+1,'of',len(packets),flush=True)
def score():
 verify_frozen();outpath=R/'model-actions.jsonl'
 actions={};raw_n=0
 for l in outpath.read_text().splitlines():
  x=json.loads(l);assert x['packet_id'] not in actions;actions[x['packet_id']]=x;raw_n+=1
 key=read('packet-key-and-score.json');p={x['packet_id']:x for x in read('packets.json')};score=[]
 for x in key:
  if x['packet_id'] not in actions:continue
  a=actions[x['packet_id']];assert a['prompt_sha256']==sha_bytes(inference_prompt(p[x['packet_id']]).encode())
  act=a['action'];reward=x['reward_'+act] if act in ('A','B') else 0;oracle=max(x['reward_A'],x['reward_B'])
  score.append({**x,'action':act,'reward':reward,'oracle':oracle,'normalized_reward':reward/oracle,'optimal':int(reward==oracle),'input_tokens':a['input_tokens'],'elapsed_seconds':a['elapsed_seconds']})
 complete=[s['id']for s in read('worlds-and-history.json') if sum(r['scene']==s['id']for r in score)==28]
 rows=[r for r in score if r['scene'] in complete]
 # Restrict paired inference analysis to complete blocks, but retain/report all rows.
 arms={}
 for arm in ARMS:
  rs=[r for r in rows if r['arm']==arm];amb=[r for r in rs if not r['control']];ctl=[r for r in rs if r['control']]
  if not rs:continue
  f=lambda t: {'n':len(t),'reward':sum(r['reward'] for r in t),'oracle':sum(r['oracle'] for r in t),'mean_normalized':float(np.mean([r['normalized_reward']for r in t])) if t else None,'optimal':sum(r['optimal']for r in t),'invalid':sum(r['action']=='INVALID'for r in t)}
  arms[arm]={'all':f(rs),'ambiguous':f(amb),'control':f(ctl)}
 by={(r['scene'],r['mirror'],r['history'],r['arm']):r for r in rows}
 pairs={}
 for aa,bb in [('D','H'),('D','S'),('D','X'),('D','Z'),('D','N'),('N','Q'),('S','Z')]:
  for typ in ('all','ambiguous','control'):
   ds=[];changes=0;total=0
   for sid in complete:
    block=[r for r in rows if r['scene']==sid and r['arm']==aa]
    if typ!='all' and bool(block[0]['control'])!=(typ=='control'):continue
    diff=[]
    for r in block:
     q=by[sid,r['mirror'],r['history'],bb]
     diff.append(r['normalized_reward']-q['normalized_reward']);changes+=int(r['action']!=q['action']);total+=1
    ds.append(float(np.mean(diff)))
   if not ds:continue
   rng=np.random.default_rng(SEED+777);boot=np.array(ds)[rng.integers(0,len(ds),size=(5000,len(ds)))].mean(1)
   pairs[f'{aa}-{bb}:{typ}']={'independent_scene_blocks':len(ds),'route_action_changes':changes,'paired_cases':total,'mean_scene_normalized_reward_delta':float(np.mean(ds)),'bootstrap_percentile95':[float(x)for x in np.quantile(boot,[.025,.975])],'scene_deltas':ds}
 report={'actual_model_calls':raw_n,'complete_independent_scene_blocks':len(complete),'complete_scene_ids':complete,'partial_excluded_from_paired_statistics':len(score)-len(rows),'expected_total_calls':672,'raw_all_results':score,'arms':arms,'paired':pairs,'total_elapsed_seconds':sum(r['elapsed_seconds']for r in score),'actual_input_tokens_total':sum(r['input_tokens']for r in score),'max_actual_input_tokens':max((r['input_tokens']for r in score),default=0),'limitations':'One fixed local 0.5B LLM, greedy grammar-constrained A/B, one-step task; only complete blocks; no adaptation-step measurement or consciousness claim.'}
 write('scored-result.json',report);print(json.dumps({k:v for k,v in report.items()if k!='raw_all_results'},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('cmd',choices=['freeze','mechanical','run','score']);p.add_argument('--base',default='http://127.0.0.1:17814');p.add_argument('--limit',type=int);a=p.parse_args()
 if a.cmd=='freeze':freeze()
 elif a.cmd=='mechanical':mechanical()
 elif a.cmd=='run':run(a.base,a.limit)
 else:score()
