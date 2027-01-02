"""Post hoc diagnostic, only the prespecified holdout pair. Recheck decisions in scalar arithmetic."""
from itertools import product
import csv
import gzip
import sys
from pathlib import Path
from math import dist
from statistics import median
from paths import paths

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
states = {}
with gzip.open(root/'holdout/states.csv.gz','rt') as f:
    next(f)
    for line in f:
        if line.startswith(('2,1,','2,2,')):
            c,m,q,d,s,a,b,t,*x = map(int,line.split(','))
            if t==48:
                states[m,s,a,b]=x

pairs=list(product(range(-2,3),repeat=2))
for m in (1,2):
    templates={p:states[m,0,*p] for p in pairs}
    separation=[min(dist(x,y) for k,y in templates.items() if k!=p) for p,x in templates.items()]
    drift=[]
    hits=0
    for seed in paths()[1:]:
        for p in pairs:
            x=states[m,seed,*p]
            drift.append(dist(x,templates[p]))
            hits+=all(dist(x,templates[p])<dist(x,y) for k,y in templates.items() if k!=p)
    print(m,'min spacing',min(separation),'median spacing',median(separation),'median drift',median(drift),'hits',hits)
