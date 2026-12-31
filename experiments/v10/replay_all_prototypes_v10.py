"""Exact full-batch replay to recover all 36 learned final states, not selected examples."""
from pathlib import Path
import json,numpy as np,time
R=Path(__file__).parent
src=(R/'dynamic_memory_v10.py').read_text().split("results={'architecture'")[0]
old="snap={'seed':seeds[0],'x':x[0],'f':f[0],'r':r[0],'z':z[0],'w':w[0],'enabled':enabled[0],'edge_trace':tr[0],'Pmem':Pmem[0] if proto_on else A}"
new="snap={'seed':np.array(seeds),'x':x,'f':f,'r':r,'z':z,'w':w,'enabled':enabled,'edge_trace':tr,'Pmem':Pmem if proto_on else np.broadcast_to(A,(B,N,D))}"
assert old in src;src=src.replace(old,new);ns={'__file__':str(R/'dynamic_memory_v10.py')};exec(src,ns)
res=json.loads((R/'v10-results.json').read_text());dest=R/'batch-replay';dest.mkdir(exist_ok=True);ns['R']=dest;checks=[]
for source in ns['sources']:
 t=time.monotonic();v=ns['simulate'](source,'prototype');original=res['results'][source]['prototype'];equal=v==original
 # Floating-point platform differences may occur; discrete episode/tail counts still compared, exact equality preferred.
 eq_rows=all(a['episodes']==b['episodes'] and a['active_at_end']==b['active_at_end'] and a['longest']==b['longest'] for a,b in zip(v['rows'],original['rows']))
 checks.append({'source':source,'full_result_exact':equal,'all_episode_records_exact':eq_rows,'seeds_count':len(v['rows'])})
 print(source,checks[-1],'elapsed',time.monotonic()-t,flush=True);assert eq_rows
(R/'v10-batch-replay-verification.json').write_text(json.dumps(checks,indent=2))
