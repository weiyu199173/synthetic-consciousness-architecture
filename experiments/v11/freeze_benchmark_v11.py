import json,hashlib
from pathlib import Path
R=Path(__file__).parent
c=json.loads((R/'memory_corpus_v10.json').read_text());texts=[x for a in c['groups'].values() for x in a]
cases=[]
for i,l in enumerate((R/'benchmark_cases.tsv').read_text().splitlines()):
 a,b,q,g=l.split('|');slots=[[int(x) for x in p.split(',')] for p in g.split(';')]
 assert all(0<=j<len(texts) for t in slots for j in t)
 assert len(slots)==(1 if a=='fact' else 2)
 assert len(set(j for a in slots for j in a))==sum(map(len,slots))
 cases.append({'id':i,'type':a,'context':b,'query':q,'required_slots':slots,'reference_evidence':[[texts[j] for j in t] for t in slots]})
assert len(cases)==52 and sum(c['type']=='bridge' for c in cases)==18
(R/'benchmark-frozen-v11.json').write_text(json.dumps(cases,indent=2,ensure_ascii=False));print('cases',len(cases),'sha256',hashlib.sha256((R/'benchmark-frozen-v11.json').read_bytes()).hexdigest())
