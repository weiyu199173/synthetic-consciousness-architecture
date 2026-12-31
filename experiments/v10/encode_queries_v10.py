import json,numpy as np,onnxruntime as ort
from pathlib import Path
from tokenizers import Tokenizer
R=Path(__file__).parent;data=json.loads((R/'query_corpus_v10.json').read_text());q=[r[1] for r in data]
tok=Tokenizer.from_file(str(R/'model/tokenizer.json'));tok.enable_truncation(max_length=128);tok.enable_padding(pad_id=0,pad_token='[PAD]')
op=ort.SessionOptions();op.intra_op_num_threads=2;op.inter_op_num_threads=1
s=ort.InferenceSession(str(R/'model/model_quint8_avx2.onnx'),sess_options=op,providers=['CPUExecutionProvider'])
items=tok.encode_batch(q);ids=np.array([e.ids for e in items],np.int64);mask=np.array([e.attention_mask for e in items],np.int64);types=np.array([e.type_ids for e in items],np.int64)
feeds={'input_ids':ids,'attention_mask':mask,'token_type_ids':types}
v=s.run(None,{i.name:feeds[i.name] for i in s.get_inputs()})[0];v=(v*mask[...,None]).sum(1)/np.maximum(mask.sum(1,keepdims=True),1);v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9);np.save(R/'query_embeddings_v10.npy',v.astype(np.float32));print(v.shape)
