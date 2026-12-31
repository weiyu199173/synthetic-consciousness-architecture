import json,statistics,collections,hashlib
from pathlib import Path
R=Path(__file__).parent
keys=json.loads((R/'scoring-key.json').read_text())
rows=[x.split('\t') for x in (R/'model-response.tsv').read_text().splitlines()]
assert len(rows)==len(keys)==len({x[0] for x in rows})
t=json.loads((R/'retrieval-timings.json').read_text())
result={}
for p,a,s in rows:
 k=keys[p];cond=k['condition'];rec=result.setdefault(cond,dict(n=0,correct=0,abstain=0,wrong=0,target_in_context=0,unsupported=0,ranks=[],cases=[]))
 rec['n']+=1;found=k['target'] in k['retrieved'];rec['target_in_context']+=found
 ok=a==k['answer'] and s==k['target'] and s in k['retrieved']
 rec['correct']+=ok;rec['abstain']+=a=='INSUFFICIENT';rec['wrong']+=not ok and a!='INSUFFICIENT';rec['unsupported']+=a!='INSUFFICIENT' and (s not in k['retrieved'] or s!=k['target'])
 rec['ranks'].append(k['retrieved'].index(k['target'])+1 if found else None)
 rec['cases'].append(dict(case=k['case'],packet=p,correct=ok,answer=a,source=s))
for c,r in result.items():
 r['mean_retrieval_ms']=statistics.mean(t[c])/1e6
 r['median_retrieval_ms']=statistics.median(t[c])/1e6
 r['mrr']=sum(1/x if x else 0 for x in r['ranks'])/r['n']
(R/'score.json').write_text(json.dumps(result,indent=2))
print(json.dumps({c:{k:v for k,v in r.items() if k!='cases'} for c,r in result.items()},indent=2))
