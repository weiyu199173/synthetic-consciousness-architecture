"""Local CLI for the evidence archive. Optional learned-state proposal lane is experimental."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,onnxruntime as ort
from tokenizers import Tokenizer
from memory_kernel_v11 import MemoryArchive
a=argparse.ArgumentParser();a.add_argument('--archive',type=Path,required=True);a.add_argument('--model-dir',type=Path,required=True);a.add_argument('--snapshot',type=Path);a.add_argument('--snapshot-sha256');a.add_argument('--top-k',type=int,default=5);a.add_argument('query');args=a.parse_args()
p=args.model_dir/'model_quint8_avx2.onnx'
if hashlib.sha256(p.read_bytes()).hexdigest()!='b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21':raise ValueError('Encoder hash differs from the validated revision')
tok=Tokenizer.from_file(str(args.model_dir/'tokenizer.json'));tok.enable_truncation(max_length=128);tok.enable_padding(pad_id=0,pad_token='[PAD]')
e=tok.encode(args.query);ids=np.array([e.ids],np.int64);mask=np.array([e.attention_mask],np.int64);types=np.array([e.type_ids],np.int64)
opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1;s=ort.InferenceSession(str(p),sess_options=opt,providers=['CPUExecutionProvider']);feeds={'input_ids':ids,'attention_mask':mask,'token_type_ids':types};v=s.run(None,{i.name:feeds[i.name] for i in s.get_inputs()})[0];v=(v*mask[...,None]).sum(1)/np.maximum(mask.sum(1,keepdims=True),1);v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9);v=v[0].astype(np.float32)
if not args.archive.is_file():raise FileNotFoundError(args.archive)
with_open=MemoryArchive(args.archive);out={'raw_evidence':with_open.query(v,args.top_k)}
if args.snapshot:
 if not args.snapshot_sha256:raise ValueError('--snapshot-sha256 is required for state validation')
 q=with_open.load_state(args.snapshot,args.snapshot_sha256);out['experimental_association']=with_open.associative_candidates(v,q,args.top_k)
with_open.close();print(json.dumps(out,ensure_ascii=False,indent=2))
