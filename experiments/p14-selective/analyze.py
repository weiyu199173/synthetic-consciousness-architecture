#!/usr/bin/env python3
"""Independent scalar reference: independently regenerate every input, train and replay.
No model decisions from native trace are used as reference inputs."""
import csv, gzip, collections, pathlib, sys
P = pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path(__file__).parent/'data'
def trunc(z,q): return (-1 if z<0 else 1)*(abs(z)//q)
def nearest(z,q,even):
    if q==1:return z
    lo=trunc(z,q);r=z-lo*q
    if even and lo%2==0 and abs(r)==q//2:return lo*q
    return trunc(z+(-q//2 if z<0 else q//2),q)*q
class RNG:
    def __init__(self,seed):self.r=seed
    def next(self,n):self.r=self.r*48271%2147483647;return self.r%n
def labels(k):return [int(k in (1,2,4)),int(k in (1,3,4)),int(k==6)]
def event(r,t,split,prev):
    k0=r.next(100);shifted=split==2
    k=1 if t==0 else 0 if k0<(46 if shifted else 20) else 2+r.next(6)
    g=labels(k);n=8 if shifted else 6
    cues=[4 if g[0] else -4,4 if g[1] else -4,5 if g[0]+g[1] else -5,5 if k in (6,7) else -5]
    cues=[x+r.next(2*n+1)-n for x in cues]
    p=[r.next(5)-2 for _ in range(2)];nonce=prev if k==6 else prev-1 if k==7 else -999
    return [k,*cues,*p,nonce,int(k!=0),*[8 if r.next(2) else -8 for _ in range(4)],prev]
def feat(e,rev):return [1,*e[1:5],8 if e[7]==rev else -8]
def gate(w,f):return [int(sum(a*b for a,b in zip(w[h*6:h*6+6],f))>0) for h in range(3)]
def train():
    w=[0]*18
    for ep in range(8):
        for seed in range(10001,10033):
            r=RNG(seed);rev=0
            for t in range(24):
                e=event(r,t,0,rev);y=labels(e[0]);f=feat(e,rev);p=gate(w,f)
                for h in range(3):
                    for j in range(6):w[h*6+j]+=(y[h]-p[h])*f[j]
                if y[0]+y[1]:rev+=1
    return w
def read(a,b):return max(-2,min(2,nearest(trunc(a+b,2),128,True)//128))
def replay(w,key):
    m,q,even,split,seed=key;r=RNG(seed);s=[0]*9+[-999];truth=[0]*3
    for t in range(64 if split==2 else 32):
        e=event(r,t,split,truth[2]);y=labels(e[0]);p=y if m in (1,4) else [e[8],e[8],int(e[7]>=0)] if m==0 else gate(w,feat(e,s[8]))
        truth[2]+=int(bool(y[0]+y[1]));s[8]+=int(bool(p[0]+p[1]))
        if p[2]:s[9]=e[7]
        for h in range(2):
            j=h*4
            if y[h]:truth[h]=e[5+h]
            if p[h]:s[j:j+4]=[nearest(128*e[5+h],q,even)]*2+[0,0]
            elif m in (0,5):s[j:j+2]=[nearest(z,q,even) for z in s[j:j+2]]
            if m in (3,4):
                gap=s[j+1]-s[j];s[j+2]=trunc(3*s[j+2],4)+trunc(gap,8);s[j+3]=trunc(3*s[j+3],4)-trunc(gap,8)
                s[j]=nearest(s[j]+s[j+2],q,even);s[j+1]=nearest(s[j+1]+s[j+3],q,even)
            s[j]+=e[9+2*h];s[j+1]+=e[10+2*h]
        yield [*key,t,*e,*p,*truth,*s,read(s[0],s[1]),read(s[4],s[5])]

def score(rows):
    c=collections.Counter()
    for i,row in enumerate(rows):
        kind=row[6];y=labels(kind);p=row[20:23];g=row[23:26];actual=row[-2:];ok=actual==g[:2]
        def add(n,v):c[n+'_n']+=1;c[n]+=int(v)
        add('both',ok);add('rev',row[34]==g[2]);c['writes']+=p[0]+p[1];c['feedback_writes']+=p[2]
        for h in range(3):add(f'gate{h}',p[h]==y[h])
        if kind in (2,3,4):
            add('revision',ok)
            end=i+1
            while end<len(rows) and rows[end][6]==0:end+=1
            valid=[r[-2:]==r[23:25] for r in rows[i:end]]
            recovery=next((j for j in range(len(valid)) if all(valid[j:])),None)
            add('recovered',recovery is not None)
            if recovery is not None:c['delay_sum']+=recovery
        if kind in (2,3):add('preserved',actual[1 if kind==2 else 0]==g[1 if kind==2 else 0])
        if kind==5:add('irrelevant',ok)
        if kind==0:add('idle',ok)
        if kind==7:add('stale',bool(p[2]))
        if kind==6:add('fresh',bool(p[2]))
    return c
w=train();nw=[int(row[2]) for row in csv.reader(open(P/'weights.csv'))]
assert w==nw,(w,nw)
N=0;all_scores=collections.defaultdict(collections.Counter);path_scores=[]
with gzip.open(P/'states.csv.gz','rt') as f:
    native=csv.reader(f);header=next(native)
    for mode in range(6):
      for q in (1,16):
        for even in (0,1):
          for split,base in ((1,20000),(2,30000)):
            for seed in range(base+1,base+65):
                key=(mode,q,even,split,seed);rows=[]
                for expected in replay(w,key):
                    actual=list(map(int,next(native)))
                    assert actual==expected,(key,N,actual,expected)
                    rows.append(actual);N+=1
                c=score(rows);all_scores[key[:4]].update(c);path_scores.append((key,c))
    assert next(native,None) is None
assert N==147456,N
fields=sorted(set().union(*(set(c) for c in all_scores.values())))
for name,table,keynames in [('summary.csv',all_scores.items(),header[:4]),('scores.csv',path_scores,header[:5])]:
    with open(P/name,'w',newline='') as f:
        out=csv.writer(f);out.writerow([*keynames,*fields]);out.writerows([*k,*[c[x] for x in fields]] for k,c in table)
print(f'Independent train weights and all {N} rows × {len(header)} fields match exactly.')
for key,c in all_scores.items():
    if key[1:3]!=(16,1):continue
    print(key,' '.join(f'{k}={c[k]}/{c[k+"_n"]} ({c[k]/c[k+"_n"]:.2%})' for k in ('both','revision','preserved','stale','fresh','irrelevant','idle','rev','recovered')))
