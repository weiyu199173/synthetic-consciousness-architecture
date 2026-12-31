import json,hashlib,pathlib,numpy as np,onnxruntime as ort
from tokenizers import Tokenizer
R=pathlib.Path(__file__).parent;D=json.loads((R/'memory_corpus.json').read_text())
texts=[t for v in D['groups'].values() for t in v]+[q['text'] for q in D['queries']]
tok=Tokenizer.from_file(str(R/'model/tokenizer.json'))
tok.enable_truncation(max_length=128);tok.enable_padding(pad_id=0,pad_token='[PAD]')
items=tok.encode_batch(texts);ids=np.array([e.ids for e in items],dtype=np.int64);mask=np.array([e.attention_mask for e in items],dtype=np.int64);types=np.array([e.type_ids for e in items],dtype=np.int64)
op=ort.SessionOptions();op.intra_op_num_threads=2;op.inter_op_num_threads=1
s=ort.InferenceSession(str(R/'model/model_quint8_avx2.onnx'),sess_options=op,providers=['CPUExecutionProvider'])
feeds={'input_ids':ids,'attention_mask':mask,'token_type_ids':types};out=s.run(None,{i.name:feeds[i.name] for i in s.get_inputs()})[0]
assert out.ndim==3 and out.shape[-1]==384,out.shape
out=(out*mask[...,None]).sum(axis=1)/np.maximum(mask.sum(axis=1,keepdims=True),1)
out=out/np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-9)
assert out.shape==(60,384) and np.allclose(np.linalg.norm(out,axis=1),1,atol=1e-5)
np.save(R/'memory_embeddings.npy',out.astype(np.float32))
(R/'embedding_metadata.json').write_text(json.dumps({'model':'sentence-transformers/all-MiniLM-L6-v2','revision':(R/'model-revision.txt').read_text().strip(),'model_sha256':hashlib.sha256((R/'model/model_quint8_avx2.onnx').read_bytes()).hexdigest(),'actual_shape':list(out.shape),'provider':s.get_providers(),'memory_records':48,'held_out_queries':12,'output_normalized':True,'inference_local':True},indent=2))
print('Actual embeddings:',out.shape)
