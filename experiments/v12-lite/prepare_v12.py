import json,uuid,hashlib, time,random
from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from lite_v12 import *
R=Path(__file__).parent; V=R.parent/'sca-stage03-v11'; MODEL=R.parent/'sca-stage02-v10/model'
assert hashlib.sha256((MODEL/'model_quint8_avx2.onnx').read_bytes()).hexdigest()=='b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21'
t=Tokenizer.from_file(str(MODEL/'tokenizer.json'));t.enable_truncation(max_length=128);t.enable_padding(pad_id=0,pad_token='[PAD]')
o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1
s=ort.InferenceSession(str(MODEL/'model_quint8_avx2.onnx'),sess_options=o,providers=['CPUExecutionProvider'])
def enc(texts):
 out=[]
 for i in range(0,len(texts),24):
  b=t.encode_batch(texts[i:i+24]);ids=np.array([e.ids for e in b],np.int64);mask=np.array([e.attention_mask for e in b],np.int64);types=np.array([e.type_ids for e in b],np.int64)
  v=s.run(None,{'input_ids':ids,'attention_mask':mask,'token_type_ids':types})[0];v=(v*mask[...,None]).sum(1)/mask.sum(1,keepdims=True);v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9);out.append(v)
 return np.concatenate(out).astype(np.float32)
rng=random.Random(20270101)
corpus=json.loads((V/'memory_corpus_v10.json').read_text())
records=[dict(id=f'G{i:03d}',text=v) for i,v in enumerate(x for g in corpus['groups'].values() for x in g)]
M0=np.load(V/'memory_embeddings_v10.npy'); assert len(records)==len(M0)==512
# New synthetic episodic records with arbitrary values deliberately unknowable from general knowledge.
projects=['Alba','Birch','Cinder','Dune','Elm','Frost','Grove','Harbor','Indigo','Juniper','Kestrel','Lumen']
topics=['camera calibration','tile samples','archive scanning','water pump','plant lighting','lens cleaning','audio mixing','door sensor','invoice sorting','motor timing','fabric testing','thermal probe']
fakes=['preset','batch','inspection','backup','revision']
cases=[]
for i,(p,topic) in enumerate(zip(projects,topics)):
 codes=rng.sample(range(100,999),6)
 values=[f'{rng.choice("QRTVWX")}{n}' for n in codes]
 for j,label in enumerate(['approved','rejected','old trial','spare','unconfirmed','draft']):
  ident=f'E{i:02d}{j}'
  records.append({'id':ident,'text':f'Project {p} / {topic}: {label} reference code {values[j]}. This is the {label} entry in the session ledger.'})
 hist=[f'We were working on project {p}, the {topic}.',f'The approved ledger entry is the one needed, not a draft or old trial.',f'We briefly discussed {topics[(i+3)%12]} in project {projects[(i+3)%12]}.']
 if i%3==0: q=f'What is the approved reference code for project {p}?'
 elif i%3==1: q='What is the approved code for the original project, before our brief detour?'
 else: q=f'For the original {topic} task, which code was approved?'
 cases.append(dict(id=i,history=hist,query=q,target=f'E{i:02d}0',answer=values[0]))
# Freeze all cases and evidence before execution.
(R/'cases.json').write_text(json.dumps(cases,indent=2))
(R/'records.json').write_text(json.dumps(records,indent=2))
M=np.vstack([M0,enc([r['text'] for r in records[512:]])]);np.save(R/'embeddings.npy',M)
packets=[]; key={}; times={a:[] for a in ['raw','static','lite']}
for c in cases:
 q=enc([c['query']])[0]; h=enc(c['history']); joint=enc([' '.join(c['history']+[c['query']])])[0]
 z=np.zeros(M.shape[1]); rr=np.random.default_rng(12000+c['id'])
 for v in h: z=state_step(z,v,rr)
 # Persist and load the real latent vector, verifying exactly.
 np.save(R/f"state-{c['id']:02}.npy",z);z2=np.load(R/f"state-{c['id']:02}.npy"); assert np.array_equal(z,z2)
 for method,func in [('raw',lambda:raw_route(M,q)),('static',lambda:static_route(M,joint)),('lite',lambda:lite_route(M,q,z2))]:
  start=time.perf_counter_ns(); ids=func(); times[method].append(time.perf_counter_ns()-start)
  # random arm and packet order hidden from the model input, no correct answer supplied.
  pid=f'P{rng.getrandbits(32):08x}';key[pid]={'case':c['id'],'condition':method,'answer':c['answer'],'target':c['target'],'retrieved':[records[i]['id'] for i in ids]}
  packets.append(dict(packet=pid,history=c['history'],question=c['query'],evidence=[records[i] for i in ids]))
rng.shuffle(packets)
(R/'model-packets.json').write_text(json.dumps(packets,indent=2))
(R/'scoring-key.json').write_text(json.dumps(key,indent=2))
(R/'retrieval-timings.json').write_text(json.dumps(times))
print('Frozen records:',len(records),'cases:',len(cases),'packets:',len(packets))
print('SHA packets:',hashlib.sha256((R/'model-packets.json').read_bytes()).hexdigest())
# Do not print answer key before inference.
