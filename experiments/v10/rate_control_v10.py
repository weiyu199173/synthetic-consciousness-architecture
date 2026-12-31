"""Post-hoc same-code-path control; no change to main V10 runs."""
from pathlib import Path
import json,time
R=Path(__file__).parent
raw=(R/'dynamic_memory_v10.py').read_text().split("results={'architecture'")[0]
out={}
for rate in [0.,.005,.015,.05]:
 code=raw.replace('if len(eligible):',f'if len(eligible) and {rate}>0:').replace('rate=(.05*x[j,selected]',f'rate=({rate}*x[j,selected]').replace('pm[:]=(1-.0015)*pm+.0015*A;pm[:]/=np.maximum(1e-9,np.linalg.norm(pm,axis=1,keepdims=True))',f'if {rate}>0: pm[:]=(1-.0015)*pm+.0015*A;pm[:]/=np.maximum(1e-9,np.linalg.norm(pm,axis=1,keepdims=True))')
 ns={'__file__':str(R/'dynamic_memory_v10.py')};exec(code,ns)
 dest=R/'rate-control'/str(rate);dest.mkdir(parents=True,exist_ok=True);ns['R']=dest
 start=time.monotonic();v=ns['simulate']('bernoulli_tick','prototype');out[str(rate)]=v
 print(rate,v['summary'],'elapsed',time.monotonic()-start,flush=True)
 (R/'v10-rate-control-partial.json').write_text(json.dumps(out,ensure_ascii=False))
(R/'v10-rate-control.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
