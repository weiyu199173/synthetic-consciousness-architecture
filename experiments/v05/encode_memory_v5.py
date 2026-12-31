import json,hashlib,pathlib,numpy as np,onnxruntime as ort
from tokenizers import Tokenizer
R=pathlib.Path(__file__).parent;D=json.loads((R/'memory_corpus_v5.json').read_text());texts=[t for v in D['groups'].values() for t in v];assert len(texts)==192
tok=Tokenizer.from_file(str(R/'model/tokenizer.json'));tok.enable_truncation(max_length=128);tok.enable_padding(pad_id=0,pad_token='[PAD]')
op=ort.SessionOptions();op.intra_op_num_threads=2;op.inter_op_num_threads=1
s=ort.InferenceSession(str(R/'model/model_quint8_avx2.onnx'),sess_options=op,providers=['CPUExecutionProvider']);vec=[]
for start in range(0,len(texts),24):
 items=tok.encode_batch(texts[start:start+24]);ids=np.array([e.ids for e in items],dtype=np.int64);mask=np.array([e.attention_mask for e in items],dtype=np.int64);types=np.array([e.type_ids for e in items],dtype=np.int64)
 feeds={'input_ids':ids,'attention_mask':mask,'token_type_ids':types};out=s.run(None,{i.name:feeds[i.name] for i in s.get_inputs()})[0];out=(out*mask[...,None]).sum(axis=1)/np.maximum(mask.sum(axis=1,keepdims=True),1);out=out/np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-9);vec.append(out)
V=np.concatenate(vec).astype(np.float32);assert V.shape==(192,384) and np.allclose(np.linalg.norm(V,axis=1),1,atol=1e-5);np.save(R/'memory_embeddings_v5.npy',V)
info={'model':'sentence-transformers/all-MiniLM-L6-v2','revision':(R/'model-revision.txt').read_text().strip(),'model_sha256':hashlib.sha256((R/'model/model_quint8_avx2.onnx').read_bytes()).hexdigest(),'shape':list(V.shape),'embedding_sha256':hashlib.sha256(V.tobytes()).hexdigest(),'groups':len(D['groups']),'inference_local':True};(R/'embedding_metadata_v5.json').write_text(json.dumps(info,indent=2));print(info)
