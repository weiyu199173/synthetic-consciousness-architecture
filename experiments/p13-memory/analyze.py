"""Independent reference recurrence and paired evaluation for PROTOCOL.md."""
import csv
import gzip
from io import TextIOWrapper
from itertools import product
from pathlib import Path
import sys

import numpy as np
from paths import paths

if not __debug__:
    raise RuntimeError('enable asserts')
out = Path(sys.argv[1])
if sys.argv[2:] not in ([],['write']):
    raise ValueError('optional argument must be write')
write_test = len(sys.argv)==3
seeds = np.array(paths(write_test), dtype=np.int64)
symbols = np.array(list(product(range(-2,3), repeat=2)))
decay = np.array([[1]*8,[15/16]*8,[63/64]*8,[15/16]*4+[63/64]*4])
basis = np.array([[128,128,0,0]*2,[0,0,128,-128]*2])
noise = np.zeros((113,len(seeds),8), dtype=np.int64)
for t,i in product(range(113),range(8)):
    value = (seeds[1:]*pow(48271,8*t+i+1,2147483647))%2147483647
    noise[t,1:,i] = np.where(2*value>2147483647,8,-8)

def read_and_verify(f, shared, mode, q, d):
    n = d+17
    raw = np.loadtxt(f, delimiter=',', dtype=np.int64, max_rows=65*25*n)
    r = raw.reshape(65,25,n,16)
    assert (r[:,:,:,:4] == [shared,mode,q,d]).all()
    assert (r[:,:,:,4] == seeds[:,None,None]).all()
    assert (r[:,:,:,5:7] == symbols[:,None,:]).all()
    assert (r[:,:,:,7] == np.arange(n)).all()
    x = np.zeros((65,25,8))
    # All inputs to floor are dyadic fractions exactly representable in binary64.
    for t in range(n):
        x *= decay[mode]
        if t == 0:
            x += np.outer(symbols[:,0],basis[0])
        if t == d:
            x += np.outer(symbols[:,1],basis[1-shared])
        x = np.sign(x)*np.floor(abs(x)/q+.5)*q + noise[t,:,None,:]
        assert np.array_equal(x,r[:,:,t,8:]), (shared,mode,q,d,t)
    return r[:,:,:,8:]

def table(stream,header):
    writer = csv.writer(stream,lineterminator='\n')
    writer.writerow(header.split())
    return writer

def evaluate(key, obs, decisions, by_path):
    distances = ((obs[:,:,None,:]-obs[0])**2).sum(axis=-1)
    minimum = distances.min(axis=-1)
    ties = (distances==minimum[:,:,None]).sum(axis=-1)>1
    answer = symbols[distances.argmin(axis=-1)]
    ok = (answer==symbols) & ~ties[:,:,None]
    both = ok.all(axis=-1)
    multiplicity = (obs[:,:,None,:]==obs[:,None,:,:]).all(axis=-1).sum(axis=-1)
    collision = multiplicity>1
    counts = np.stack([both,ok[:,:,0],ok[:,:,1],ties,~ties&~both,collision,~collision&~both],axis=-1).sum(axis=1)
    assert np.all(counts[:,0]+counts[:,3]+counts[:,4]==25)
    assert np.array_equal(both[0],~collision[0])
    if not write_test and key[0] and key[3]==0:
        assert counts[0,0]<=2
    for j,seed in enumerate(seeds):
        by_path.writerow([*key,seed,*counts[j]])
        for i,pair in enumerate(symbols):
            pred = ('','') if ties[j,i] else answer[j,i]
            decisions.writerow([*key,seed,*pair,*pred,minimum[j,i],multiplicity[j,i]])
    return counts

def verify_write(f, mode, amp, d):
    n = d+17
    raw = np.loadtxt(f,delimiter=',',dtype=np.int64,max_rows=33*25*n)
    r = raw.reshape(33,25,n,15)
    assert (r[:,:,:,:3]==[mode,amp,d]).all()
    assert (r[:,:,:,3]==seeds[:,None,None]).all()
    assert (r[:,:,:,4:6]==symbols[:,None,:]).all()
    assert (r[:,:,:,6]==np.arange(n)).all()
    x = np.zeros((33,25,8))
    for t in range(n):
        eps = noise[t,:,None,:]*(amp/8)
        if t in (0,d) or mode in (0,3) or (mode==2 and t%4==0):
            if t in (0,d):
                i = int(t==d)
                x += np.outer(symbols[:,i],basis[i])
            x = 16*(np.rint(x/16) if mode==3 else np.sign(x)*np.floor(abs(x)/16+.5))
            x += eps
        elif mode==4:
            x += eps
        assert np.array_equal(x,r[:,:,t,7:]), (mode,amp,d,t)
    return r[:,:,:,7:]

def process(raw, decisions, by_path, summary):
    if write_test:
        configs = product(range(5),(7,8,9),(32,96))
        header = 'mode,amp,delay'
        verify = verify_write
    else:
        configs = product(range(2),range(4),(1,16),(0,8,32,96))
        header = 'shared,mode,q,delay'
        verify = read_and_verify
    assert raw.readline().strip()==header+',seed,a,b,t,x0,x1,x2,x3,x4,x5,x6,x7'
    checked = 0
    scores = {}
    for config in configs:
        series = verify(raw,*config)
        checked += series.size//8
        for wait in [0,16]:
            key = (*config,wait)
            obs = series[:,:,config[-1]+wait,:]
            counts = evaluate(key,obs,decisions,by_path)
            drift = np.linalg.norm(obs[0,17]-basis[0])/256  # index 17 = (1,0)
            summary.writerow([*key,counts[0,0],drift,*counts[1:].sum(axis=0)])
            scores[key] = counts[1:,0]
    assert not raw.read() and checked==(2004750 if write_test else 5304000)
    print(checked, 'updates verified')
    return scores

prefix='mode amp delay wait' if write_test else 'shared mode q delay wait'
metrics='both a_ok b_ok reject wrong collision unique_failure'
with gzip.open(out/'states.csv.gz','rt') as raw, \
     (out/'scores.csv').open('w') as paths_file, (out/'summary.csv').open('w') as summary_file, \
     gzip.GzipFile(str(out/'decisions.csv.gz'),'wb',mtime=0) as gz, TextIOWrapper(gz,encoding='ascii') as text:
    scores = process(raw,table(text,prefix+' seed a b pred_a pred_b distance2 candidates'),
                     table(paths_file,prefix+' seed '+metrics),
                     table(summary_file,prefix+' clean drift '+metrics))

if write_test:
    sys.exit(0)
index = np.random.Generator(np.random.PCG64(1302)).integers(0,64,(20000,64))
with (out/'paired.csv').open('w') as stream:
    result = table(stream,'shared delta_pp low_pp high_pp passes')
    for shared in range(2):
        matrix = np.stack([scores[shared,m,16,32,16] for m in range(4)],axis=1)
        def difference(avg):
            return 4*(avg[...,3]-avg[...,:3].max(axis=-1))
        delta = difference(matrix.mean(axis=0))
        low,high = np.percentile(difference(matrix[index].mean(axis=1)),[2.5,97.5])
        result.writerow([shared,delta,low,high,int(delta>=5 and low>0)])
