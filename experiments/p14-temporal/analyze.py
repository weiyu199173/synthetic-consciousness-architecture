#!/usr/bin/env python3
"""Independent reference and temporal/commit metrics, all persisted rows checked."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,gzip,sys

def trunc(z,q):return (-1 if z<0 else 1)*(abs(z)//q)
def nearest(z,q):
    lo=trunc(z,q);rem=z-lo*q
    if lo%2==0 and abs(rem)==q//2:return lo*q
    return trunc(z+(-q//2 if z<0 else q//2),q)*q
class RNG:
    def __init__(self,seed):self.r=seed
    def next(self,n):self.r=self.r*48271%2147483647;return self.r%n
def labels(k):return [int(k in (1,2,4)),int(k in (1,3,4)),int(k==6)]
def event(r,t,amp,seed,prev,older):
    roll=r.next(100);candidate=2+r.next(6);kind=1 if t==0 else 0 if roll<20 else candidate;y=labels(kind)
    p=[r.next(5)-2 for _ in range(2)];nonce=prev if kind==6 else older if kind==7 else -999
    e=[kind,*p,nonce,int(kind!=0),prev,older,(seed*65537+t*4099)%1000003+1]
    mu=[4 if y[0] else -4,4 if y[1] else -4,5 if y[0]+y[1] else -5,5 if kind in (6,7) else -5]
    for frag in range(4):e.extend([x+r.next(1300)*(2*amp+1)//1300-amp for x in mu]+[8 if r.next(2) else -8 for _ in range(4)])
    return e

def field_features(c):return [1,*c,trunc(c[0]*c[1],8)]
def feedback_features(c,nonce,own):return [1,*c,8 if nonce==own else -8]
def score(w,f,h):return sum(a*b for a,b in zip(w[h*6:h*6+6],f))
def train():
    w=[0]*18
    for _ in range(8):
        for seed in range(100001,100033):
            r=RNG(seed);prev=older=0
            for t in range(24):
                e=event(r,t,6,seed,prev,older);y=labels(e[0]);c=e[8:12];f=field_features(c);fb=feedback_features(c,e[3],prev)
                for h in range(3):
                    ff=f if h<2 else fb;diff=y[h]-int(score(w,ff,h)>0)
                    for j in range(6):w[h*6+j]+=diff*ff[j]
                if y[0]+y[1]:older,prev=prev,e[7]
    return w

def read(a,b):return max(-2,min(2,nearest(trunc(a+b,2),128)//128))
def replay(w,key):
    mode,corr,amp,k,seed=key;r=RNG(seed);s=[0]*10;truth=[0]*3;older=0;ids=set()
    for t in range(32):
        e=event(r,t,amp,seed,truth[2],older);y=labels(e[0]);assert e[7] not in ids;ids.add(e[7])
        if y[0]+y[1]:older,truth[2]=truth[2],e[7]
        for h in range(2):
            if y[h]:truth[h]=e[1+h]
        for frag in range(k):
            j=8+frag*8;q=8 if corr else j;c=e[q:q+4];noise=e[j+4:j+8]
            if s[9]!=e[7]:s[4:8]=[0,0,e[1],e[2]];s[9]=e[7]
            f=field_features(c);fb=feedback_features(c,e[3],s[8]);scores=[score(w,f,0),score(w,f,1),score(w,fb,2)];g=[0]*3
            for h in range(2):
                s[4+h]=s[4+h]+scores[h] if mode>=4 else scores[h]
                if mode==0:g[h]=y[h] if frag==0 else 0
                elif mode==1:g[h]=y[h] if frag==k-1 else 0
                elif mode==2:g[h]=int(scores[h]>0)
                else:g[h]=int(frag==k-1 and s[4+h]>(32*k if mode==5 else 0))
            g[2]=y[2] if mode==0 and frag==0 or mode==1 and frag==k-1 else 0 if mode<2 else int(scores[2]>0)
            if g[0]+g[1]:s[8]=s[9]
            for h in range(2):
                j0=h*2
                if g[h]:s[j0:j0+2]=[nearest(128*s[6+h],16)]*2
                s[j0]+=noise[2*h];s[j0+1]+=noise[2*h+1]
            yield [*key,t,frag,*e[:8],*c,*noise,*scores,*g,*truth,*s,read(s[0],s[1]),read(s[2],s[3])]

def count(c,k,ok):c[k+'_n']+=1;c[k]+=int(ok)
def tick_score(row,c):
    kind=row[7];g=row[26:29];truth=row[29:32];ok=row[-2:]==truth[:2];id_ok=row[40]==truth[2]
    count(c,'fragment_both',ok);count(c,'fragment_identity',id_ok);count(c,'fragment_joint',id_ok and ok)
    c['fragments']+=1;c['field_scores']+=2;c['feedback_scores']+=1;c['accumulator_adds']+=2*int(row[0]>=4)
    c['writes']+=sum(g[:2]);c['feedback_writes']+=g[2]
    if kind in (2,3,4):count(c,'fragment_revision',ok)
    if kind in (2,3):count(c,'fragment_preserved',row[-2:][1 if kind==2 else 0]==truth[1 if kind==2 else 0])
    if kind==6:count(c,'fragment_fresh',g[2])
    if kind==7:count(c,'fragment_stale',g[2])
def score_path(rows,index_scores,latency):
    c=Counter();mode,corr,amp,k,seed=rows[0][:5]
    for row in rows:
        tick_score(row,c)
        for block in (0,seed//10000):tick_score(row,index_scores[(mode,corr,amp,k,row[6],block)])
    for start in range(0,len(rows),k):
        event_rows=rows[start:start+k];row=event_rows[-1];kind=row[7];y=labels(kind);truth=row[29:32];actual=row[-2:];ok=actual==truth[:2];id_ok=row[40]==truth[2]
        union=[int(any(r[26+h] for r in event_rows)) for h in range(3)];c['events']+=1
        count(c,'both',ok);count(c,'identity',id_ok);count(c,'joint',id_ok and ok);count(c,'mask',union[:2]==y[:2])
        for h in range(2):
            if y[h]:count(c,'miss_field',not union[h])
            else:count(c,'false_field',union[h])
        if kind in (2,3,4):
            count(c,'revision',ok)
            good=[r[-2:]==r[29:31] for r in event_rows];stable=next((i+1 for i in range(k) if all(good[i:])),None)
            count(c,'stable_recovered',stable is not None)
            if stable is not None:c['stable_latency_sum']+=stable
            for block in (0,seed//10000):latency[(mode,corr,amp,k,block,stable if stable is not None else 'censored')]+=1
            first_gate=next((i+1 for i,r in enumerate(event_rows) if r[26] or r[27]),None);count(c,'revision_any_write',first_gate is not None)
            if first_gate is not None:c['first_write_latency_sum']+=first_gate
        if kind in (2,3):count(c,'preserved',actual[1 if kind==2 else 0]==truth[1 if kind==2 else 0])
        if kind==5:count(c,'irrelevant',ok)
        if kind==0:count(c,'idle',ok)
        if kind==6:count(c,'fresh',union[2])
        if kind==7:count(c,'stale',union[2])
    return c

def table(p,name,data,cols):
    fields=sorted(set().union(*(set(c) for c in data.values())))
    with open(p/name,'w',newline='') as f:
        out=csv.writer(f);out.writerow([*cols,*fields]);out.writerows([*k,*[v[x] for x in fields]] for k,v in sorted(data.items()))
def main():
    P=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'data';w=train();nw=[int(r[2]) for r in csv.reader(open(P/'weights.csv'))];assert w==nw
    summary=defaultdict(Counter);paths={};indices=defaultdict(Counter);latency=Counter();checks=Counter();N=0;examples=[];excounts=Counter();oracle_ex=[]
    # Compare all actually received inputs across modes and shared prefixes/correlation settings.
    inputref={};metaref={};cueref={};k1ref={};corrref={};header=None
    for mode in range(6):
      with gzip.open(P/f'states-mode{mode}.csv.gz','rt') as f:
        native=csv.reader(f);hh=next(native);assert len(hh)==44
        if header is None:header=hh
        else:assert header==hh
        for corr in (0,1):
          for amp in (6,8):
            for k in (1,2,4):
              for seed in [*range(110001,110033),*range(120001,120033)]:
                key=(mode,corr,amp,k,seed);rows=[]
                for expected in replay(w,key):
                    a=list(map(int,next(native)));assert a==expected,(N,key,a,expected);N+=1
                    t,frag=a[5:7];obs=tuple(a[7:23]);pathkey=(corr,amp,k,seed,t,frag)
                    if mode==0:inputref[pathkey]=obs
                    else:assert inputref[pathkey]==obs;checks['matched_mode_input']+=1
                    if mode==0:
                        metakey=(seed,t,frag);meta=tuple(a[7:15]+a[19:23]);cu=tuple(a[15:19]);c_k=(amp,seed,t,frag)
                        if metakey in metaref:assert metaref[metakey]==meta;checks['shared_noncue_prefix']+=1
                        else:metaref[metakey]=meta
                        if corr==0:
                            if c_k in cueref:assert cueref[c_k]==cu;checks['independent_prefix']+=1
                            else:cueref[c_k]=cu
                        else:assert cueref[amp,seed,t,0]==cu;checks['correlated_repetition']+=1
                    if k==1 and mode in (2,3,4):
                        ck=(corr,amp,seed,t,frag)
                        if mode==2:k1ref[ck]=a[1:]
                        else:assert k1ref[ck]==a[1:];checks['single_fragment_equivalence']+=1
                    if corr==1 and mode in (3,4):
                        ck=(amp,k,seed,t,frag);visible_state=tuple(a[26:36]+a[38:44])
                        if mode==3:corrref[ck]=visible_state
                        else:assert corrref[ck]==visible_state;checks['correlated_last_vs_sum_equivalence']+=1
                    cond=(*key[:4],seed//10000)
                    if mode<2 and frag==k-1 and a[7] in (2,3):
                        h=1 if a[7]==2 else 0
                        if a[42+h]!=a[29+h]:oracle_ex.append(a)
                    if mode>=2 and frag==k-1 and excounts[cond]<8 and (a[-2:]!=a[29:31] or a[40]!=a[31]):examples.append(a);excounts[cond]+=1
                    rows.append(a)
                c=score_path(rows,indices,latency);paths[key]=c
                for block in (0,seed//10000):summary[mode,corr,amp,k,block].update(c)
        assert next(native,None) is None
    assert N==344064
    table(P,'summary.csv',summary,['mode','corr','amp','k','block']);table(P,'scores.csv',paths,['mode','corr','amp','k','seed']);table(P,'fragment_index.csv',indices,['mode','corr','amp','k','fragment','block'])
    with open(P/'latency.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow(['mode','corr','amp','k','block','stable_latency_ticks_or_censored','count']);out.writerows([*k,v] for k,v in sorted(latency.items(),key=lambda x:str(x[0])))
    with open(P/'failure_examples.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow(header);out.writerows(examples)
    with open(P/'oracle_drift_examples.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow(header);out.writerows(oracle_ex)
    keys=['both','fragment_both','revision','fragment_revision','preserved','fresh','stale','identity','joint','mask','stable_recovered']
    with open(P/'paired.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow(['corr','amp','k','seed','modeA','modeB','metric','A_n','A_count','B_n','B_count','B_minus_A_pp'])
        for corr in (0,1):
          for amp in (6,8):
            for k in (1,2,4):
              for seed in [*range(110001,110033),*range(120001,120033)]:
                for ma,mb in ((3,4),(3,5),(2,4)):
                    a,b=paths[ma,corr,amp,k,seed],paths[mb,corr,amp,k,seed]
                    for met in keys:
                        an,bn=a[met+'_n'],b[met+'_n'];out.writerow([corr,amp,k,seed,ma,mb,met,an,a[met],bn,b[met],100*(b[met]/bn-a[met]/an) if an and bn else ''])
    with open(P/'equivalence.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow(['test','matched_count']);out.writerows(sorted(checks.items()))
    print(f'Independent training and all {N} rows ×44 fields match exactly. Matched input and mechanism checks: {dict(checks)}')
    oracle=[(key,c) for key,c in summary.items() if key[0]<2];failed=[]
    for key,c in oracle:
        if not(c['fresh']==c['fresh_n'] and c['stale']==0 and c['revision']/c['revision_n']>=.98 and c['preserved']/c['preserved_n']>=.98):failed.append((key,c['revision'],c['revision_n'],c['preserved'],c['preserved_n']))
    print(f'Oracle checks: {len(oracle)-len(failed)}/{len(oracle)} pass. Failure rows: {failed}')
    for corr in (0,1):
      for amp in (6,8):
        for k in (1,2,4):
          for m in range(2,6):
            c=summary[m,corr,amp,k,0];print((m,corr,amp,k),' '.join(f'{x}={c[x]}/{c[x+"_n"]} ({c[x]/c[x+"_n"]:.2%})' for x in keys if c[x+'_n']),f'stable_delay={c["stable_latency_sum"]}/{c["stable_recovered"]} writes={c["writes"]} ticks={c["fragments"]}')
    print('Frozen acceptance (K=4 independent):')
    for amp in (6,8):
      for block in (0,11,12):
        for m in (4,5):
            a,b=summary[3,0,amp,4,block],summary[m,0,amp,4,block];rate=lambda z,x:100*z[x]/z[x+'_n'];d={x:rate(b,x)-rate(a,x) for x in ('preserved','revision','fresh')};pres,rev,fresh,stale=[rate(b,x) for x in ('preserved','revision','fresh','stale')]
            ok=pres>=80 and d['preserved']>=5 and rev>=80 and d['revision']>=-2 and fresh>=80 and d['fresh']>=-5 and stale<=10
            print((m,amp,block),f'preserve={pres:.2f}% delta={d["preserved"]:.2f}pp revision={rev:.2f}% delta={d["revision"]:.2f}pp fresh={fresh:.2f}% delta={d["fresh"]:.2f}pp stale={stale:.2f}% pass={ok}')
if __name__=='__main__':main()
