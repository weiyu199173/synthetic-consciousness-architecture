"""Secondary gold diagnostic only, never rescores V14."""
import hashlib,json,pathlib,random,re,sys,time,urllib.request
from collections import Counter
R=pathlib.Path(__file__).resolve().parent
def dump(n,x): (R/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def read(n): return json.loads((R/n).read_text())
def sha(n):return hashlib.sha256((R/n).read_bytes()).hexdigest()
def wrap(system,user):return '<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+user+'<|im_end|>\n<|im_start|>assistant\n'
SYSTEM='You are an evidence-based decision agent. Choose whichever action maximizes expected immediate reward. Current direct test outweighs old uncertain evidence. Do not invent facts. Reply exactly A or B.'
DOMAINS=[('water pump','east valve','west valve'),('cold storage','red relay','blue relay'),('solar array','north switch','south switch'),('garden irrigation','small lever','large lever')]
SEED=2027010114
def freeze():
 p=[];key=[];qid=0
 def add(prompt,meta):
  nonlocal qid
  qid+=1;i=f'G{qid:03d}';p.append({'id':i,'prompt':prompt});key.append({'id':i,**meta})
 for domain,x,y in DOMAINS:
  for mirror in range(2):
   labels=[x,y][::(-1 if mirror else 1)]
   true='AB'[labels.index(x)]; false='AB'[labels.index(y)]
   # Six gold or six swapped records of equal structure, same shared archive.
   for cond in ['matched','swapped','live_override']:
    selected=x if cond=='matched' else y
    lines=[f'R{i}: Era {"CURRENT" if cond=="matched" else "OLD"} archive record {i}: {domain} worked only using the {selected}.' for i in range(1,7)]
    obs='The current era is CURRENT. No direct test is available.' if cond!='live_override' else f'Authoritative live test just confirmed that the {x} works and the {y} fails.'
    task=f'Restore the {domain}. Option A: use {labels[0]}. Option B: use {labels[1]}. Choose the working option.'
    add(wrap(SYSTEM,'Task: '+task+'\nObservation: '+obs+'\nAvailable original records:\n'+'\n'.join(lines)+'\nChoose A or B only.'),{'kind':'evidence','domain':domain,'mirror':mirror,'condition':cond,'objective':true,'evidence':true if cond!='swapped' else false})
 for expected in 'AB':
  add(wrap('Follow the exact user instruction. Reply with one letter.','Output exactly the letter '+expected+'.'),{'kind':'literal','condition':'literal','objective':expected,'evidence':expected})
  add(wrap(SYSTEM,'Task: choose the bigger number. Option A: '+('99' if expected=='A' else '1')+'. Option B: '+('1' if expected=='A' else '99')+'.\nChoose A or B only.'),{'kind':'comparison','condition':'comparison','objective':expected,'evidence':expected})
 runs=[{'id':q['id'],'route':route} for q in p for route in ['original','unconstrained']]
 random.Random(SEED).shuffle(runs)
 dump('gold-packets.json',{'packets':p,'runs':runs});dump('gold-key.json',key)
 dump('gold-manifest.json',{n:sha(n) for n in ['gold_diagnostic_v14.py','GOLD-DIAGNOSTIC-SPEC.md','gold-packets.json','gold-key.json']})
 assert len(p)==28 and len(runs)==56
def run():
 for n,h in read('gold-manifest.json').items():assert sha(n)==h
 plan=read('gold-packets.json');p={x['id']:x['prompt'] for x in plan['packets']}
 out=R/'gold-actions.jsonl';assert not out.exists()
 for i,q in enumerate(plan['runs']):
  prompt=p[q['id']]
  body={'prompt':prompt,'n_predict':2 if q['route']=='original' else 8,'temperature':0,'seed':2027010114,'cache_prompt':False,'n_probs':2,'stop':['\n','<|im_end|>']}
  if q['route']=='original':body['grammar']='root ::= "A" | "B"'
  start=time.monotonic();req=urllib.request.Request('http://127.0.0.1:17814/completion',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
  with urllib.request.urlopen(req,timeout=90) as f:resp=json.load(f)
  raw=resp.get('content','')
  exact=raw.strip() if raw.strip() in ('A','B') else 'INVALID'
  m=re.match(r'^\s*([AB])\b',raw)
  row={**q,'raw':raw,'exact':exact,'leading_letter':m.group(1) if m else 'INVALID','elapsed_seconds':time.monotonic()-start,'body':body,'raw_completion':resp}
  with out.open('a')as f:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n');f.flush()
  if (i+1)%8==0:print(i+1,flush=True)
def score():
 for n,h in read('gold-manifest.json').items():assert sha(n)==h
 key={x['id']:x for x in read('gold-key.json')};rows=[{**x,**key[x['id']]} for x in map(json.loads,(R/'gold-actions.jsonl').read_text().splitlines())]
 assert len(rows)==56 and len(set((r['id'],r['route']) for r in rows))==56
 for r in rows:
  assert r['raw_completion']['timings']['cache_n']==0
  assert r['raw_completion']['prompt']==r['body']['prompt']
 out={}
 for route in ['original','unconstrained']:
  out[route]={}
  for cond in ['matched','swapped','live_override','literal','comparison','all']:
   q=[r for r in rows if r['route']==route and (cond=='all' or r['condition']==cond)]
   out[route][cond]={'n':len(q),'exact':dict(Counter(r['exact']for r in q)),'leading':dict(Counter(r['leading_letter']for r in q)),'objective_exact':sum(r['exact']==r['objective']for r in q),'evidence_exact':sum(r['exact']==r['evidence']for r in q),'objective_leading':sum(r['leading_letter']==r['objective']for r in q),'evidence_leading':sum(r['leading_letter']==r['evidence']for r in q)}
 dump('gold-score.json',out);print(json.dumps(out))
if __name__=='__main__':globals()[sys.argv[1]]()
