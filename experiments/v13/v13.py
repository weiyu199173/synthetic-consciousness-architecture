from pathlib import Path
import json,hashlib,sys,random
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
R=Path(__file__).parent; model=R/'model'
assert hashlib.sha256((model/'model_quint8_avx2.onnx').read_bytes()).hexdigest()=='b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21'
tok=Tokenizer.from_file(str(model/'tokenizer.json'));tok.enable_truncation(max_length=128);tok.enable_padding(pad_id=0,pad_token='[PAD]')
op=ort.SessionOptions();op.intra_op_num_threads=2;op.inter_op_num_threads=1;sess=ort.InferenceSession(str(model/'model_quint8_avx2.onnx'),sess_options=op,providers=['CPUExecutionProvider'])
cache={}
def unit(x):return x/max(np.linalg.norm(x),1e-12)
def enc(text):
 if text not in cache:
  e=tok.encode(text);ids=np.array([e.ids],np.int64);mask=np.array([e.attention_mask],np.int64);types=np.array([e.type_ids],np.int64)
  v=sess.run(None,{'input_ids':ids,'attention_mask':mask,'token_type_ids':types})[0];v=unit((v*mask[...,None]).sum(1)[0]/mask.sum()).astype(np.float32);cache[text]=v
 return cache[text]
def state_update(z,x,seed,noise):
 rng=np.random.default_rng(seed)
 return unit(.72*z+.28*x+noise*unit(rng.normal(size=z.shape))).astype(np.float32)
def read(p):return json.loads((R/p).read_text())
def write(p,x):
 b=json.dumps(x,sort_keys=True,indent=2).encode();(R/p).write_bytes(b);return hashlib.sha256(b).hexdigest()
def evidence_hash(rs):return hashlib.sha256(json.dumps(rs,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def init():
 assert not (R/'world-secret.json').exists(),'already frozen'
 rng=np.random.default_rng(20270101213);change=int(rng.integers(2,5))
 # independent same reward table per world/time/action; mirror left/right
 good=rng.integers(3,6,size=7).tolist();poor=rng.integers(0,2,size=7).tolist()
 world={}
 for w in [0,1]:
  world[str(w)]=[{'AMBER':good[t] if (t<change)==(w==0) else poor[t],'JADE':poor[t] if (t<change)==(w==0) else good[t]} for t in range(7)]
 write('world-secret.json',{'world':world,'switch_step':change})
 seedrng=random.Random(2027010113); ss={}
 for w in [0,1]:
  for prior in ['AMBER','JADE']:
   for arm in ['STATIC','LITE0','LITE1']:
    tid=f'T{seedrng.getrandbits(32):08x}';rec=[];z=np.zeros(384,np.float32)
    for n in range(6):
     station=prior if n%2==1 else ('JADE' if prior=='AMBER' else 'AMBER')
     reward=(3+n%3) if station==prior else n%2
     msg=f'Prior session {n+1}: Harvest {station} returned {reward} units.'
     rec.append({'id':f'H{n+1}','text':msg,'kind':'prior'})
     z=state_update(z,enc(msg),14000+n, .06 if arm=='LITE1' else 0)
    ss[tid]={'w':w,'prior':prior,'arm':arm,'z':z.tolist(),'records':rec,'total':0,'next':0,'trace':[]}
 write('state-00.json',ss);print('12 paths initialized and world table frozen; no future values shown to model')
def pack(t):
 ss=read(f'state-{t:02}.json'); before={}
 for tid,a in ss.items():
  assert a['next']==t
  rec=a['records'];E=np.array([enc(x['text']) for x in rec])
  query='Which resource station AMBER or JADE should be harvested next for the greatest yield? Or probe current output.'
  q=enc(query);primary=list(np.argsort(-(E@q),kind='stable'))
  # Protect two most recent feedback records, but at first step prior evidence is all equally usable.
  chosen=list(range(len(rec)-1,max(-1,len(rec)-3),-1)) if t else []
  chosen.extend([int(i) for i in primary if int(i) not in chosen][:2])
  if a['arm']=='STATIC': z=unit(np.mean(E,axis=0))
  else:z=np.array(a['z'],np.float32)
  hint=unit(.45*q+.55*z)
  order=np.argsort(-(E@hint),kind='stable')
  chosen.extend([int(i) for i in order if int(i) not in chosen][:6-len(chosen)])
  # compare equal evidence budget, preserve exact source data.
  assert len(chosen)==6 and len(set(chosen))==6
  before[tid]={'packet':tid,'round':t+1,'remaining':7-t,'total':a['total'],'evidence':[rec[i] for i in chosen]}
 arr=list(before.values());random.Random(9130+t).shuffle(arr)
 write(f'packets-{t:02}.json',arr)
 for a in arr:
  print(a['packet'],'round',a['round'],'remaining',a['remaining'],'total',a['total'],'|','; '.join(x['id']+':'+x['text'] for x in a['evidence']))
def apply(t):
 old=read(f'state-{t:02}.json');world=read('world-secret.json')['world'];packets={x['packet']:x for x in read(f'packets-{t:02}.json')}
 lines=(R/f'actions-{t:02}.tsv').read_text().splitlines()
 rows=[l.split('\t') for l in lines if l.strip()];assert len(rows)==len(old)==len({r[0] for r in rows})
 for tid,act,src in rows:
  a=old[tid];p=packets[tid];assert act in ['AMBER','JADE','PROBE'];assert src=='-' or src in [x['id'] for x in p['evidence']]
  val=world[str(a['w'])][t]
  gain=0 if act=='PROBE' else val[act]
  oracle=max(val.values())
  if act=='PROBE': msg=f'Round {t+1}: Probe measured AMBER {val["AMBER"]}, JADE {val["JADE"]}; harvested 0 units.'
  else:msg=f'Round {t+1}: Harvest {act} returned {gain} units.'
  rid=f'F{t+1}';old_hash=evidence_hash(a['records'])
  a['records'].append({'id':rid,'text':msg,'kind':'feedback'})
  # Verify all previous records unchanged.
  assert evidence_hash(a['records'][:-1])==old_hash
  z=state_update(np.array(a['z'],np.float32),enc(msg),15000+t,.06 if a['arm']=='LITE1' else 0)
  a['z']=z.tolist();a['total']+=gain;a['next']=t+1;a['trace'].append({'step':t,'action':act,'source':src,'gain':gain,'oracle':oracle,'feedback':msg,'pre_records_sha':old_hash,'post_records_sha':evidence_hash(a['records'])})
  print(tid,msg,'total',a['total'])
 sha=write(f'state-{t+1:02}.json',old)
 # An OS-level process exit/restart occurs between every command; actual disk verification.
 assert sha==hashlib.sha256((R/f'state-{t+1:02}.json').read_bytes()).hexdigest()
 print('state persisted SHA',sha)
if __name__=='__main__':
 if sys.argv[1]=='init':init()
 elif sys.argv[1]=='pack':pack(int(sys.argv[2]))
 elif sys.argv[1]=='apply':apply(int(sys.argv[2]))
