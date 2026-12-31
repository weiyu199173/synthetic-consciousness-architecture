from pathlib import Path
import numpy as np,json,hashlib,onnxruntime as ort
from tokenizers import Tokenizer
R=Path(__file__).parent
d=json.loads((R/'memory_corpus_v5.json').read_text());old=[s for a in d['groups'].values() for s in a]
new={};group=None
for line in (R/'expanded_pairs.txt').read_text().splitlines():
 if line.startswith('['):
  group=line[1:-1];new[group]=[]
 elif line.strip():
  pair=line.split(' | ');assert len(pair)==2;new[group].extend(pair)
assert len(new)==16 and all(len(v)==20 for v in new.values()),{k:len(v) for k,v in new.items()}
assert set(new).isdisjoint(d['groups'])
d['groups'].update(new);texts=[s for a in d['groups'].values() for s in a];assert len(texts)==512 and len(set(texts))==512
assert texts[:192]==old
model=R/'model/model_quint8_avx2.onnx';sha=hashlib.sha256(model.read_bytes()).hexdigest();assert sha=='b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21'
tok=Tokenizer.from_file(str(R/'model/tokenizer.json'));tok.enable_truncation(max_length=128);tok.enable_padding(pad_id=0,pad_token='[PAD]')
op=ort.SessionOptions();op.intra_op_num_threads=2;op.inter_op_num_threads=1
s=ort.InferenceSession(str(model),sess_options=op,providers=['CPUExecutionProvider']);vv=[]
for i in range(192,512,24):
 items=tok.encode_batch(texts[i:min(i+24,512)]);ids=np.array([e.ids for e in items],np.int64);mask=np.array([e.attention_mask for e in items],np.int64);types=np.array([e.type_ids for e in items],np.int64)
 feeds={'input_ids':ids,'attention_mask':mask,'token_type_ids':types};v=s.run(None,{a.name:feeds[a.name] for a in s.get_inputs()})[0];v=(v*mask[...,None]).sum(1)/np.maximum(mask.sum(1,keepdims=True),1);v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9);vv.append(v)
oldM=np.load(R/'memory_embeddings_v5.npy');newM=np.concatenate(vv).astype(np.float32);M=np.concatenate([oldM,newM]);assert M.shape==(512,384) and np.array_equal(M[:192],oldM)
np.save(R/'memory_embeddings_v10.npy',M);(R/'memory_corpus_v10.json').write_text(json.dumps(d,indent=2,ensure_ascii=False))
info={'old_memory_count':192,'new_memory_count':320,'total':512,'groups':len(d['groups']),'actual_model':'sentence-transformers/all-MiniLM-L6-v2','revision':'1110a243fdf4706b3f48f1d95db1a4f5529b4d41','model_sha256':sha,'source_memory_sha256':hashlib.sha256(oldM.tobytes()).hexdigest(),'new_memory_sha256':hashlib.sha256(M.tobytes()).hexdigest(),'original_192_bit_identical':True,'synthetic_corpus':True}
(R/'embedding_metadata_v10.json').write_text(json.dumps(info,indent=2));print(info)
