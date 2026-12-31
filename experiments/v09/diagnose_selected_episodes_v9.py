"""Post-hoc diagnosis of the longest observed episode: distinguish repeated input from self-sustaining activity."""
from pathlib import Path
import numpy as np,json
R=Path(__file__).parent;res=json.loads((R/'v9-results.json').read_text())
src=(R/'spontaneous_origin_v9.py').read_text().split("out={'protocol'")[0]
src=src.replace("threshold,dev=calibrate(); print('DEV threshold',threshold,'rate',min(dev,key=lambda x:abs(x['rate']-P)),flush=True)",f"threshold={res['thermal_threshold']};dev=[]")
ns={'__file__':str(R/'spontaneous_origin_v9.py')};exec(src,ns)
M=ns['M'];F=ns['F'];texts=ns['texts'];T=res['T'];step=ns['ns']['step'];N,D=M.shape
def trace(name,mode,cohort="natural"):
 m=res[cohort][name]['modes'][mode];sel=max(m['rows'],key=lambda x:x['longest_contiguous']);seed=sel['seed'];events=next(x['ticks'] for x in res[cohort][name]['source'] if x['seed']==seed);v,ci=ns['make_marks'](seed,512);time={}
 for i,t in enumerate(events):time.setdefault(t,[]).append(i)
 x=np.zeros((1,N),np.float32);f=x.copy();r=x.copy();z=np.zeros((1,D),np.float32)
 spans=[];start=None;snap=None;cur=[];nodes=set();peak=0;last=-1
 def finish(end):
  nonlocal start,snap,cur,nodes,peak
  if start is None:return
  spans.append({'start':start,'end':end,'duration':end-start+1,'peak':peak,'unique_nodes':len(nodes),'sequence':cur,'snapshot':snap})
  start=None;snap=None;cur=[];nodes=set();peak=0
 for t in range(T):
  for i in time.get(t,[]):
   if mode=='simultaneous':
    e=F[ci[i]];x[0]=np.minimum(.95,x[0]+.7*np.maximum(e@M.T-.15,0));z[0]+=.8*e
   z[0]+=.8*v[i];z[0]/=max(1,np.linalg.norm(z[0]))
  x,f,z,r=step(x,f,z,r,.035,.6);idx=np.flatnonzero(x[0]>=.18)
  if len(idx):
   if start is None:start=t;snap=tuple(a.copy() for a in (x,f,z,r));last=-1
   peak=max(peak,len(idx));nodes.update(map(int,idx));d=int(x[0].argmax())
   if d!=last:cur.append({'t':t,'node':d,'text':texts[d],'active':len(idx)});last=d
  else:finish(t-1)
 finish(T-1)
 rec=max(spans,key=lambda a:a['duration']);sx,sf,sz,sr=rec.pop('snapshot');duration=1;peak0=rec['sequence'][0]['active'];new=set();last=-1
 for i in range(1,601):
  sx,sf,sz,sr=step(sx,sf,sz,sr,.035,.6);idx=np.flatnonzero(sx[0]>=.18)
  if not len(idx):break
  duration+=1;peak0=max(peak0,len(idx));new.update(map(int,idx))
 ev=[t for t in events if rec['start']<t<=rec['end']]
 rec.update({'cohort':cohort,'source':name,'mode':mode,'seed':seed,'original_duration':sel['longest_contiguous'],'recomputed_matches':rec['duration']==sel['longest_contiguous'],'events_after_onset_inside_episode':ev,'event_count_after_onset':len(ev),'counterfactual_no_new_input_consecutive_ticks':duration,'counterfactual_censored_601':duration==601,'counterfactual_peak_nodes':peak0})
 return rec
out=[]
for name in res['source_names']:
 for mode in ('random_only','simultaneous'):
  r=trace(name,mode);out.append(r);print(name,mode,r['duration'],r['event_count_after_onset'],r['counterfactual_no_new_input_consecutive_ticks'],r['recomputed_matches'],flush=True)
for name in res['source_names']:
 r=trace(name,'simultaneous','matched_budget');out.append(r);print('MATCHED',name,r['duration'],r['event_count_after_onset'],r['counterfactual_no_new_input_consecutive_ticks'],r['recomputed_matches'],flush=True)
(R/'v9-selected-episode-diagnostics.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
