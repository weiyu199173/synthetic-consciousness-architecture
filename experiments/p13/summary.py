"""Print primary counts, paired wins and late-window sensitivity to stdout."""
import csv
from pathlib import Path
from itertools import product
import sys

base = Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
def load(folder):
    with (base/folder/'scores.csv').open() as f:
        rows = {}
        for row in csv.DictReader(f):
            key = tuple(int(row[k]) for k in ('code','mode','q','delay','wait','seed'))+(row['view'],)
            assert key not in rows
            rows[key] = {k:int(row[k]) for k in ('both','a_ok','b_ok','reject','wrong','collision','unique_failure')}
            r = rows[key]
            assert r['both']+r['reject']+r['wrong']==25
        return rows

tables = {8:load('data'),7:load('noise7'),9:load('noise9')}
seeds = (11,23,47,71,97)
def count(code,mode,metric='both',amp=8,view='full',grid=16,delay=32,wait=16,seed=None):
    return sum(tables[amp][code,mode,grid,delay,wait,s,view][metric]
               for s in (seeds if seed is None else [seed]))

out = csv.writer(sys.stdout,lineterminator='\n')
out.writerow('code mode clean both a_ok b_ok reject wrong collision unique_failure local fine noise7 noise9 wins_vs_both long_candidate'.split())
for c,m in product(range(6),range(3)):
    def get(*args,**kw):
        return count(c,m,*args,**kw)
    wins = sum(get(seed=s)>=max(count(c,j,seed=s) for j in (0,1))+2 for s in seeds)
    clean = get(seed=0)
    assert clean == get(amp=7,seed=0) == get(amp=9,seed=0)
    out.writerow([c,m,clean,get(),*[get(k) for k in ('a_ok','b_ok','reject','wrong','collision','unique_failure')],
                  get(view='local'),get(grid=1),get(amp=7),get(amp=9),wins if m==2 else '',int(clean==25 and get()>=100)])
