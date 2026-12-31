# Post-hoc equal-10-candidate union diagnostic; no selection based on reference labels.
import json,numpy as np
from pathlib import Path
R=Path(__file__).parent;r=json.load(open(R/'v11-results.json'));cases=json.load(open(R/'benchmark-frozen-v11.json'));p=r['primary']
def calc(a):
 rows=[]
 for c,ids in zip(cases,a):
  sl=c['required_slots'];z=set(ids);rows.append({'id':c['id'],'type':c['type'],'full':all(any(i in z for i in g) for g in sl),'coverage':sum(any(i in z for i in g) for g in sl)/len(sl),'ids':ids})
 return {'all':sum(x['full'] for x in rows),'fact':sum(x['full'] for x in rows if x['type']=='fact'),'bridge':sum(x['full'] for x in rows if x['type']=='bridge'),'coverage':float(np.mean([x['coverage'] for x in rows])),'rows':rows}
def union(a,b):
 out=[]
 for i,j in zip(p[a]['rows'],p[b]['rows']):
  ids=list(dict.fromkeys(i['top40'][:5]+j['top40'][:5]))
  for k in i['top40']:
   if len(ids)>=10:break
   if k not in ids:ids.append(k)
  out.append(ids[:10])
 return calc(out)
out={}
for a in ['flat_query_only','flat_joint','flat_mean','static_graph','hybrid_flat_graph','fixed_sca_original','hybrid_fixed_sca_original','fixed_sca_scaled','hybrid_fixed_sca_scaled']:out[a+'_top10']=calc([v['top40'][:10] for v in p[a]['rows']])
for a in ['flat_query_only','flat_mean','static_graph','fixed_sca_original','fixed_sca_scaled']:out['joint_plus_'+a]=union('flat_joint',a)
for name in ('joint_plus_fixed_sca_original','joint_plus_fixed_sca_scaled'):
 out[name]['gains_vs_flat_joint_top10']=[x['id'] for x,y in zip(out[name]['rows'],out['flat_joint_top10']['rows']) if x['full'] and not y['full']]
 out[name]['losses_vs_flat_joint_top10']=[x['id'] for x,y in zip(out[name]['rows'],out['flat_joint_top10']['rows']) if not x['full'] and y['full']]
(R/'v11-budget-union-diagnostic.json').write_text(json.dumps(out,indent=2))
