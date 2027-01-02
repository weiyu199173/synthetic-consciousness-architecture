"""Audit native traces by matrix recurrence, then score fixed-dictionary recovery."""
import csv
import gzip
from itertools import product
from pathlib import Path
import sys
import numpy as np

if not __debug__:
    raise RuntimeError("enable assertions")
out = Path(sys.argv[1])
holdout = sys.argv[2:] == ["holdout"]
amp = 8 if holdout or len(sys.argv)==2 else int(sys.argv[2])
assert amp in (7,8,9)
grids, delays = ((1,16),(0,2,8,32)) if amp == 8 and not holdout else ((16,), (32,))
pairs = np.array(list(product(range(-2, 3), repeat=2)))
seeds = [0, 11, 23, 47, 71, 97]
if holdout:
    from paths import paths
    seeds = paths()
u = np.eye(8)*256
p, q, c, h = np.array([[1,1,-1,-1],[1,-1,-1,1],[1,1,1,1],[1,-1,1,-1]]) @ u[:4]/2
codes = [(p,q),(u[0],u[0]),(c,h),(u[0],u[4]),(u[0],u[2]),(u[0],u[6])]
L = np.array([[2,-1,0,-1],[-1,2,-1,0],[0,-1,2,-1],[-1,0,-1,2]])
I = np.eye(4)
modes = [np.eye(8)*0.9375] + [
    np.block([[I-k*L, I*.75],[-k*L,I*.75]]) for k in (0,.25)
]
# Binary fractions are exact in this range. Noise depends only on seed, t and coordinate.
noise = np.zeros((len(seeds),49,8))
for j in range(1,len(seeds)):
    for i in range(49*8):
        seed = pow(48271,i+1,2147483647)*seeds[j] % 2147483647
        noise[j,i//8,i%8] = amp if seed*2 > 2147483647 else -amp

def verify(rows, key):
    code, mode, grid, delay = key
    n = delay+17
    assert (rows[:,:,:,:4] == key).all()
    assert (rows[:,:,:,4] == np.array(seeds)[:,None,None]).all()
    assert (rows[:,:,:,5:7] == pairs[:,None,:]).all()
    assert (rows[:,:,:,7] == np.arange(n)).all()
    x = np.zeros((len(seeds),25,8))
    for t in range(n):
        x = x @ modes[mode].T
        for i,when in enumerate([0,delay]):
            if t == when:
                x += pairs[:,i,None]*codes[code][i]
        x = np.sign(x)*np.floor(abs(x)/grid+.5)*grid + noise[:,t,None,:]
        assert np.array_equal(x,rows[:,:,t,8:]), (key,t)

def writer(stream,header):
    w = csv.writer(stream,lineterminator="\n")
    w.writerow(header.split())
    return w

def score(key, obs):
    # Axis order is seed, true pair, template, observed coordinates.
    d = np.square(obs[:,:,None,:] - obs[0]).sum(axis=-1)
    win = d.argmin(axis=-1)
    tie = (d == d.min(axis=-1,keepdims=True)).sum(axis=-1)>1
    hits = (pairs[win] == pairs) & ~tie[:,:,None]
    multiplicity = (obs[:,:,None,:] == obs[:,None,:,:]).all(axis=-1).sum(axis=-1)
    for j,seed in enumerate(seeds):
        ok = hits[j].all(axis=-1)
        coll = multiplicity[j]>1
        totals.writerow([*key,seed,25,ok.sum(),*hits[j].sum(axis=0),tie[j].sum(),
                         (~tie[j]&~ok).sum(),coll.sum(),(~coll&~ok).sum()])
        for i,(a,b) in enumerate(pairs):
            pred = ("","") if tie[j,i] else pairs[win[j,i]]
            details.writerow([*key,seed,a,b,*pred,multiplicity[j,i],d[j,i].min()])

with (out/'scores.csv').open('w') as f, (out/'decisions.csv.gz').open('wb') as g, \
     gzip.GzipFile(fileobj=g,mode='wb',mtime=0) as gz:
    from io import TextIOWrapper
    with TextIOWrapper(gz,encoding="ascii") as text:
        header = "code mode q delay wait view seed"
        totals = writer(f,header+" n both a_ok b_ok reject wrong collision unique_failure")
        details = writer(text,header+" a b pred_a pred_b candidates distance2")
        raw = np.loadtxt(out/'states.csv.gz', delimiter=',', skiprows=1, dtype=np.int64)
        assert raw.shape == (727650 if holdout else (594000 if amp == 8 else 132300),16)
        offset = 0
        for key in product(range(6),range(3),grids,delays):
            delay = key[3]
            size = (delay+17)*25*len(seeds)
            rows = raw[offset:offset+size].reshape(len(seeds),25,delay+17,16)
            verify(rows,key)
            offset += size
            for wait in (0,4,16):
                obs = rows[:,:,delay+wait,8:]
                score((*key,wait,"full"),obs)
                score((*key,wait,"local"),obs[:,:,[0,4]])
        assert offset == len(raw)
print("Verified",offset,"state updates and",offset*8,"coordinates")
