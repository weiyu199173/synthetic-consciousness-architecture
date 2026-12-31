import json,hashlib,collections,itertools
from pathlib import Path
import numpy as np
R=Path(__file__).parent
def read(p):return json.loads((R/p).read_text())
def sha(p):return hashlib.sha256((R/p).read_bytes()).hexdigest()
states=[read(f'state-{t:02}.json') for t in range(8)]
world=read('world-secret.json');end=states[-1]
result={'switch_round':world['switch_step']+1,'total_actions':0,'arms':{},'persisted_state_shas':[sha(f'state-{t:02}.json') for t in range(8)],'prefix_integrity':0,'candidate_differences':{}}
for arm in ['STATIC','LITE0','LITE1']:
 a=[v for v in end.values() if v['arm']==arm]
 result['total_actions']+=sum(len(v['trace']) for v in a)
 result['arms'][arm]={'total_reward':sum(v['total'] for v in a),'possible':sum(sum(t['oracle'] for t in v['trace']) for v in a),'initial_choice_matches_prior':sum(v['trace'][0]['action']==v['prior'] for v in a),'change_first_feedback':sum(v['trace'][1]['action']!=v['trace'][0]['action'] for v in a),'adapted_after_switch_one_feedback':sum(v['trace'][world['switch_step']+1]['gain']==v['trace'][world['switch_step']+1]['oracle'] for v in a)}
for t in range(7):
 for k,v in states[t].items():
  n=states[t+1][k];assert n['records'][:-1]==v['records']
  assert n['next']==v['next']+1;assert len(n['trace'])==t+1
  result['prefix_integrity']+=1
packets=[{v['packet']:v for v in read(f'packets-{t:02}.json')} for t in range(7)]
for a,b in [('STATIC','LITE0'),('STATIC','LITE1'),('LITE0','LITE1')]:
 diff=0;total=0;actdiff=0; overlaps=[];statecos=[]
 for w in [0,1]:
  for p in ['AMBER','JADE']:
   ka=next(k for k,v in end.items() if (v['w'],v['prior'],v['arm'])==(w,p,a));kb=next(k for k,v in end.items() if (v['w'],v['prior'],v['arm'])==(w,p,b))
   for t in range(7):
    A={x['id'] for x in packets[t][ka]['evidence']};B={x['id'] for x in packets[t][kb]['evidence']}
    diff+=A!=B;total+=1;overlaps.append(len(A&B))
    actdiff+=end[ka]['trace'][t]['action']!=end[kb]['trace'][t]['action']
   za,zb=np.array(end[ka]['z']),np.array(end[kb]['z']);statecos.append(float(za@zb/(np.linalg.norm(za)*np.linalg.norm(zb))))
 result['candidate_differences'][a+' vs '+b]={'different_evidence_sets':diff,'comparisons':total,'mean_overlap_of_6':float(np.mean(overlaps)),'different_actions':actdiff,'end_state_cosines':statecos}
(R/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
