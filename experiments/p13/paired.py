"""Pre-specified paired analysis, one resampling unit per noise path."""
import csv
from pathlib import Path
import sys
import numpy as np
from paths import paths

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
with (root/'holdout/scores.csv').open() as stream:
    rows = [r for r in csv.DictReader(stream) if r['wait']=='16' and r['seed']!='0']

def values(code,mode,view='full',field='both'):
    per_seed = {int(r['seed']):int(r[field]) for r in rows
                if r['view']==view and int(r['code'])==code and int(r['mode'])==mode}
    assert sorted(per_seed)==sorted(paths()[1:])
    return np.array([per_seed[s] for s in paths()[1:]])

diff = values(2,1)-values(2,2)
rng = np.random.Generator(np.random.PCG64(1301))
means = rng.choice(diff,(20000,32)).mean(axis=1)*4
print('uncoupled minus wave (pp)',diff.mean()*4,'95% percentile',np.percentile(means,[2.5,97.5]))
print('wins ties losses',sum(diff>0),sum(diff==0),sum(diff<0))
print('code mode n both a_ok b_ok reject wrong collision unique_failure local')
for c in range(6):
    for m in range(3):
        fields = 'both a_ok b_ok reject wrong collision unique_failure'.split()
        print(c,m,800,*[values(c,m,field=k).sum() for k in fields],values(c,m,'local').sum())
