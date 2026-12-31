import json,hashlib,numpy as np,onnxruntime as ort
from pathlib import Path
from tokenizers import Tokenizer
R=Path(__file__).parent;cases=json.loads((R/'benchmark-frozen-v11.json').read_text())
M=R.parent/'sca-stage02-v10/model';assert hashlib.sha256((M/'model_quint8_avx2.onnx').read_bytes()).hexdigest()=='b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21'
tok=Tokenizer.from_file(str(M/'tokenizer.json'));tok.enable_truncation(max_length=128);tok.enable_padding(pad_id=0,pad_token='[PAD]')
op=ort.SessionOptions();op.intra_op_num_threads=2;op.inter_op_num_threads=1;s=ort.InferenceSession(str(M/'model_quint8_avx2.onnx'),sess_options=op,providers=['CPUExecutionProvider'])
def encode(texts):
 vec=[]
 for i in range(0,len(texts),24):
  items=tok.encode_batch(texts[i:i+24]);ids=np.array([e.ids for e in items],np.int64);mask=np.array([e.attention_mask for e in items],np.int64);types=np.array([e.type_ids for e in items],np.int64)
  feeds={'input_ids':ids,'attention_mask':mask,'token_type_ids':types};v=s.run(None,{x.name:feeds[x.name] for x in s.get_inputs()})[0];v=(v*mask[...,None]).sum(1)/np.maximum(mask.sum(1,keepdims=True),1);v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9);vec.append(v)
 return np.concatenate(vec).astype(np.float32)
context=encode([c['context'] for c in cases]);query=encode([c['query'] for c in cases]);joint=encode([c['context']+' '+c['query'] for c in cases]);np.savez_compressed(R/'benchmark-embeddings-v11.npz',context=context,query=query,joint=joint);print(context.shape)
