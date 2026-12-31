from pathlib import Path
import json,time,numpy as np
R=Path(__file__).parent;V10=R.parent/'sca-stage02-v10'
src=(V10/'dynamic_memory_v10.py').read_text().split("results={'architecture'")[0];old="snap={'seed':seeds[0],'x':x[0],'f':f[0],'r':r[0],'z':z[0],'w':w[0],'enabled':enabled[0],'edge_trace':tr[0],'Pmem':Pmem[0] if proto_on else A}";new="snap={'seed':np.array(seeds),'x':x,'f':f,'r':r,'z':z,'w':w,'enabled':enabled,'edge_trace':tr,'Pmem':Pmem if proto_on else np.broadcast_to(A,(B,N,D))}"
assert old in src;src=src.replace(old,new);ns={'__file__':str(V10/'dynamic_memory_v10.py')};exec(src,ns)
res=json.loads((V10/'v10-results.json').read_text());dest=R/'episodic-replay';dest.mkdir(exist_ok=True);ns['R']=dest;checks=[]
for source in ns['sources']:
 t=time.monotonic();v=ns['simulate'](source,'episodic');orig=res['results'][source]['episodic'];eq=v==orig;checks.append({'source':source,'full_result_exact':eq,'seeds':len(v['rows'])});print(source,eq,time.monotonic()-t,flush=True);assert eq
(R/'episodic-replay-verification.json').write_text(json.dumps(checks,indent=2))
