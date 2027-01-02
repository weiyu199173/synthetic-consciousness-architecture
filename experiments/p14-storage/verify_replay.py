#!/usr/bin/env python3
"""Verify all overlapping native fields against prior raw teacher failures before new holdout."""
import csv,gzip,pathlib,sys
root=pathlib.Path(__file__).parent;data=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else root/'data';prior=root.parent/'p14-temporal/data/states-mode0.csv.gz'
seeds={120001,120011,120015,120027,120028};failed={(120001,23),(120011,23),(120015,21),(120027,15),(120027,16),(120028,10)}
def rows(path):
 with gzip.open(path,'rt') as f:
  for row in csv.DictReader(f):yield {k:int(v) for k,v in row.items()}
old={(r['seed'],r['event'],r['frag']):r for r in rows(prior) if r['corr']==0 and r['amp']==6 and r['k']==4 and r['seed'] in seeds}
assert len(old)==640;new={};n=0
for r in rows(data/'replay.csv.gz'):
 n+=1
 if r['encoding']==0 and r['maintenance']==0:
  k=r['seed'],r['event'],r['frag'];assert k in old and k not in new;new[k]=r
  fields=[x for x in old[k] if x not in ('mode','corr','amp','k')];assert len(fields)==40
  assert all(old[k][x]==r[x] for x in fields),(k,[(x,old[k][x],r[x]) for x in fields if old[k][x]!=r[x]])
assert n==3840 and len(new)==640 and set(new)==set(old)
seen=set()
with open(data/'replayed_failures.csv','w',newline='') as f:
 out=csv.writer(f);out.writerow(['seed','event','kind','unchanged_field','true_value','read_value','pos0','pos1'])
 for k,r in sorted(new.items()):
  if r['frag']!=3 or r['kind'] not in (2,3):continue
  h=1 if r['kind']==2 else 0
  if r[f'r{h}']!=r[f'true{h}']:
   seen.add(k[:2]);out.writerow([*k[:2],r['kind'],h,r[f'true{h}'],r[f'r{h}'],r['u'+str(h*2)],r['u'+str(h*2+1)]])
assert seen==failed,(seen,failed)
assert (data/'replay-weights.csv').read_bytes()==(root.parent/'p14-temporal/data/weights.csv').read_bytes()
print('Replay-only native run: all 640×40 overlapping fields exactly equal prior native traces, all six named failures reproduced; weights identical. All six storage variants retained (3840 rows). New holdout not yet required by this check.')
