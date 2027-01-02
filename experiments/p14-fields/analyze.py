#!/usr/bin/env python3
"""Independent reference and exact known-distribution diagnostic for P1.4 third round."""
from collections import Counter, defaultdict
from pathlib import Path
import csv, gzip, sys

def trunc(v,q): return (-1 if v<0 else 1)*(abs(v)//q)
def nearest(z,q):
    lo=trunc(z,q);rem=z-lo*q
    if lo%2==0 and abs(rem)==q//2:return lo*q
    return trunc(z+(-q//2 if z<0 else q//2),q)*q
class RNG:
    def __init__(self,seed):self.r=seed
    def next(self,n):self.r=self.r*48271%2147483647;return self.r%n

def labels(k):return [int(k in (1,2,4)),int(k in (1,3,4)),int(k==6)]
def event(r,t,gap,amp,seed,rev,id_,older):
    roll=r.next(100);candidate=2+r.next(6);k=1 if t==0 else 0 if roll<gap else candidate
    y=labels(k);cues=[4 if y[0] else -4,4 if y[1] else -4,5 if y[0]+y[1] else -5,5 if k in (6,7) else -5]
    cues=[x+r.next(1300)*(2*amp+1)//1300-amp for x in cues];p=[r.next(5)-2 for _ in range(2)]
    nc=rev if k==6 else rev-1 if k==7 else -999;ni=id_ if k==6 else older if k==7 else -999
    return [k,*cues,*p,nc,ni,int(k!=0),*[8 if r.next(2) else -8 for _ in range(4)],rev,id_,(seed*65537+t*4099)%1000003+1,older]
def feedback_features(e,own):return [1,*e[1:5],8 if e[8]==own else -8]
def cue_features(e):return [1,*e[1:5],trunc(e[1]*e[2],8)]
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def independent(w,f):return [int(dot(w[h*6:h*6+6],f)>0) for h in range(2)]
def joint(w,f):
    a,b=dot(w[:5],f[:5]),dot(w[5:10],f[:5]);j=w[10]+w[11]*f[5]
    k=max(range(4),key=[0,a,b,a+b+j].__getitem__)
    return [k%2,k//2]
def fb_predict(w,f):return int(dot(w,f)>0)
def run_training(mode):
    w=[0]*(6 if mode==0 else 12)
    for _ in range(8):
        for seed in range(70001,70033):
            r=RNG(seed);rev=id_=older=0
            for t in range(24):
                e=event(r,t,20,6,seed,rev,id_,older);y=labels(e[0]);f=feedback_features(e,id_) if mode in (0,2) else cue_features(e)
                if mode==0:
                    diff=y[2]-fb_predict(w,f)
                    for j in range(6):w[j]+=diff*f[j]
                else:
                    p=joint(w,f) if mode==4 else independent(w,f);sz=5 if mode==4 else 6
                    for h in range(2):
                        for j in range(sz):w[h*sz+j]+=(y[h]-p[h])*f[j]
                    if mode==4:
                        d=y[0]*y[1]-p[0]*p[1];w[10]+=d;w[11]+=d*f[5]
                if y[0]+y[1]:rev+=1;older,id_=id_,e[16]
    return w

def distribution(amp):
    # Independent exact enumeration of all 1300 equally likely base draws.
    out=Counter(x*(2*amp+1)//1300-amp for x in range(1300));assert sum(out.values())==1300
    return out

def components(gap):
    regular=63*(100-gap)
    return [(0,(-4,-4,-5,-5),63*gap*6+regular),(0,(-4,-4,-5,5),2*regular),
            (1,(4,-4,5,-5),regular),(2,(-4,4,5,-5),regular),(3,(4,4,5,-5),regular+600)]

def posterior(c,gap,amp):
    d=distribution(amp);out=[0]*4
    for mask,mu,w in components(gap):
        for ci,mi in zip(c,mu):w*=d[ci-mi]
        out[mask]+=w
    return out
# Cache the observed cue tuples, without sharing the native Rattle formula.
from functools import lru_cache
original_distribution=distribution
distribution=lru_cache(maxsize=None)(original_distribution)
@lru_cache(maxsize=None)
def bayes(c,gap,amp):
    weights=posterior(c,gap,amp);k=max(range(4),key=weights.__getitem__)
    return [k%2,k//2]

def exact_bound(gap,amp):
    masses=defaultdict(lambda:[0]*4);d=distribution(amp)
    for mask,mu,weight in components(gap):
        for a,na in d.items():
            for b,nb in d.items():
                for c,nc in d.items():
                    for v,nv in d.items():masses[(mu[0]+a,mu[1]+b,mu[2]+c,mu[3]+v)][mask]+=weight*na*nb*nc*nv
    den=38400*1300**4;assert sum(sum(v) for v in masses.values())==den
    conf=Counter();correct=0;bit_correct=[0,0]
    for v in masses.values():
        p=max(range(4),key=v.__getitem__);correct+=v[p]
        for y,count in enumerate(v):conf[y,p]+=count
        for h in range(2):
            a=sum(v[k] for k in range(4) if k&(1<<h));bit_correct[h]+=max(a,sum(v)-a)
    return den,correct,bit_correct,conf,len(masses)

def read(a,b):return max(-2,min(2,nearest(trunc(a+b,2),128)//128))
def replay(weights,fw,key):
    mode,gap,amp,seed=key;r=RNG(seed);truth=[0]*4;older=0;s=[0]*9+[-999];ids=set()
    for t in range(64):
        e=event(r,t,gap,amp,seed,truth[2],truth[3],older);gold=labels(e[0]);nonce=e[8]
        assert e[16] not in ids;ids.add(e[16]);f=feedback_features(e,s[8]);cu=cue_features(e)
        if mode==0:field=[e[9],e[9]]
        elif mode==1:field=gold[:2]
        elif mode==2:field=independent(weights[2],f)
        elif mode==3:field=independent(weights[3],cu)
        elif mode==4:field=joint(weights[4],cu)
        else:field=bayes(tuple(e[1:5]),gap,amp)
        gates=field+[int(nonce>=0) if mode==0 else gold[2] if mode==1 else fb_predict(fw,f)]
        if gold[0]+gold[1]:truth[2]+=1;older,truth[3]=truth[3],e[16]
        if gates[0]+gates[1]:s[8]=e[16]
        if gates[2]:s[9]=nonce
        for h in range(2):
            j=h*4
            if gold[h]:truth[h]=e[5+h]
            if gates[h]:s[j:j+4]=[nearest(128*e[5+h],16)]*2+[0,0]
            s[j]+=e[10+2*h];s[j+1]+=e[11+2*h]
        yield [*key,t,*e,*gates,*truth,*s,read(s[0],s[1]),read(s[4],s[5])]

def mask(g):return g[0]+2*g[1]
def score(rows,conf,bitconf):
    c=Counter();mode,gap,amp,seed=rows[0][:4];last_id=0;previous_read=[0,0]
    def add(n,v):c[n+'_n']+=1;c[n]+=int(v)
    for row in rows:
        e=row[5:23];kind=e[0];y=labels(kind);p=row[23:26];truth=row[26:30];actual=row[-2:]
        ok=actual==truth[:2];id_ok=row[38]==truth[3]
        add('both',ok);add('identity',id_ok);add('joint',id_ok and ok);add('mask',mask(y)==mask(p));c['writes']+=sum(p[:2]);c['feedback_writes']+=p[2]
        for block in (0,seed//10000):
            conf[('heldout',mode,gap,amp,block,mask(y),mask(p))]+=1
            for h in range(3):bitconf[('heldout',mode,gap,amp,block,h,y[h],p[h])]+=1
        for h in range(2):
            if y[h]:add('miss_field',not p[h])
            else:add('false_field',p[h])
        if kind in (2,3,4):
            add('revision',ok)
            if mask(y)==mask(p):add('revision_given_correct_mask',ok)
        if kind in (2,3):
            h=1 if kind==2 else 0;preserved=actual[h]==truth[h];add('preserved',preserved)
            if not preserved:
                if p[h]:c['preserve_fail_unchanged_gate_open']+=1
                elif previous_read[h]!=truth[h]:c['preserve_fail_inherited']+=1
                else:c['preserve_fail_storage_drift']+=1
        previous_read=actual
        if kind==5:add('irrelevant',ok)
        if kind==0:add('idle',ok)
        if kind in (0,5,6,7):add('false_nonedit_write',bool(p[0]+p[1]))
        if kind==7:add('stale',p[2]);add('stale_prev_id_ok' if last_id==e[15] else 'stale_prev_id_bad',p[2])
        if kind==6:add('fresh',p[2]);add('fresh_prev_id_ok' if last_id==e[15] else 'fresh_prev_id_bad',p[2])
        last_id=row[38]
    return c

def write_table(p,name,table,keynames):
    fields=sorted(set().union(*(set(c) for c in table.values())))
    with open(p/name,'w',newline='') as f:
        out=csv.writer(f);out.writerow([*keynames,*fields]);out.writerows([*k,*[c[x] for x in fields]] for k,c in sorted(table.items()))

def main():
    P=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'data'
    weights={m:run_training(m) for m in (2,3,4)};fw=run_training(0)
    native_w=defaultdict(list);nfw=[]
    for row in csv.reader(open(P/'weights.csv')):(native_w[int(row[1])] if row[0]=='weight' else nfw).append(int(row[3]))
    assert dict(native_w)==weights and nfw==fw
    conf=Counter();bitconf=Counter();summary=defaultdict(Counter);paths={};failures=[];failcount=Counter();inputs={};noise_independence=mode_pairing=N=0
    with gzip.open(P/'states.csv.gz','rt') as f:
        native=csv.reader(f);header=next(native);assert len(header)==42
        for mode in range(6):
            for gap in (20,46):
                for amp in (6,8):
                    for seed in [*range(80001,80065),*range(90001,90065)]:
                        key=mode,gap,amp,seed;rows=[];prev_id=0
                        for expected in replay(weights,fw,key):
                            actual=list(map(int,next(native)));assert actual==expected,(key,N,actual,expected)
                            e=actual[5:23];t=actual[4];base=(gap,seed,t)
                            if mode==0 and amp==6:inputs[base]=e
                            else:
                                ref=inputs[base];assert [*e[:1],*e[5:]]==[*ref[:1],*ref[5:]]
                                if amp==8:noise_independence+=1
                                if mode>0:mode_pairing+=1
                            condition=(mode,gap,amp,seed//10000)
                            if mode>=2 and failcount[condition]<12 and (actual[-2:]!=actual[26:28] or actual[38]!=actual[29] or actual[23:26]!=labels(e[0])):
                                failures.append([*actual,prev_id]);failcount[condition]+=1
                            prev_id=actual[38];rows.append(actual);N+=1
                        c=score(rows,conf,bitconf);paths[key]=c
                        for block in (0,seed//10000):summary[mode,gap,amp,block].update(c)
        assert next(native,None) is None
    assert N==196608
    write_table(P,'summary.csv',summary,['mode','gap','amp','block']);write_table(P,'scores.csv',paths,['mode','gap','amp','seed'])
    with open(P/'preserve_failure.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow(['mode','gap','amp','block','partial','preserved','unchanged_gate_open','retained_prior_error','retained_prior_correct_but_drift','correct_mask_edits','correct_mask_and_revision_ok'])
        for k,c in sorted(summary.items()):
            bycause=[c[x] for x in ('preserve_fail_unchanged_gate_open','preserve_fail_inherited','preserve_fail_storage_drift')]
            assert sum(bycause)==c['preserved_n']-c['preserved']
            out.writerow([*k,c['preserved_n'],c['preserved'],*bycause,c['revision_given_correct_mask_n'],c['revision_given_correct_mask']])
    # Teacher replay on training only, after final learned parameters.
    for mode,w in weights.items():
        for seed in range(70001,70033):
            r=RNG(seed);rev=id_=older=0
            for t in range(24):
                e=event(r,t,20,6,seed,rev,id_,older);y=labels(e[0]);f=feedback_features(e,id_);cu=cue_features(e)
                fields=independent(w,f) if mode==2 else independent(w,cu) if mode==3 else joint(w,cu);p=fields+[fb_predict(fw,f)]
                conf['train_teacher',mode,20,6,7,mask(y),mask(p)]+=1
                for h in range(3):bitconf['train_teacher',mode,20,6,7,h,y[h],p[h]]+=1
                if y[0]+y[1]:rev+=1;older,id_=id_,e[16]
    for name,table,cols in [('mask_confusion.csv',conf,['condition','mode','gap','amp','block','gold_mask','pred_mask','count']),('field_confusion.csv',bitconf,['condition','mode','gap','amp','block','head','gold','pred','count'])]:
        with open(P/name,'w',newline='') as f:
            out=csv.writer(f);out.writerow(cols);out.writerows([*k,v] for k,v in sorted(table.items()))
    with open(P/'failure_examples.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow([*header,'previous_internal_identity']);out.writerows(failures)
    keys=['mask','fresh','stale','identity','joint','revision','preserved','miss_field','false_field']
    with open(P/'paired.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow(['gap','amp','seed','metric','independent_n','independent_count','joint_n','joint_count','joint_minus_independent_pp'])
        for gap in (20,46):
            for amp in (6,8):
                for seed in [*range(80001,80065),*range(90001,90065)]:
                    a,b=paths[3,gap,amp,seed],paths[4,gap,amp,seed]
                    for k in keys:
                        an,bn=a[k+'_n'],b[k+'_n'];out.writerow([gap,amp,seed,k,an,a[k],bn,b[k],100*(b[k]/bn-a[k]/an) if an and bn else ''])
    # Exact finite-distribution upper bound (instantaneous four-cue mask 0-1 risk only).
    with open(P/'known_distribution.csv','w',newline='') as f,open(P/'known_distribution_confusion.csv','w',newline='') as cf:
        out=csv.writer(f);co=csv.writer(cf);out.writerow(['gap','amp','support','denominator','best_exact_mask_mass','max_field0_bit_mass','max_field1_bit_mass','best_exact_mask_rate','empirical_bayes_mask','empirical_n'])
        co.writerow(['gap','amp','actual_mask','bayes_mask','mass'])
        for gap in (20,46):
            for amp in (6,8):
                den,correct,bits,bc,support=exact_bound(gap,amp);s=summary[5,gap,amp,0]
                out.writerow([gap,amp,support,den,correct,*bits,correct/den,s['mask'],s['mask_n']]);co.writerows([gap,amp,*k,v] for k,v in sorted(bc.items()))
    print(f'Independent weights & all {N} rows × 42 fields match. Noise-only noncue checks {noise_independence}; shared-mode checks {mode_pairing}.')
    for gap in (20,46):
      for amp in (6,8):
        for m in range(1,6):
            c=summary[m,gap,amp,0];print((m,gap,amp),' '.join(f'{k}={c[k]}/{c[k+"_n"]} ({c[k]/c[k+"_n"]:.2%})' for k in keys))
    oracle=[c for (m,g,a,b),c in summary.items() if m==1]
    assert all(c['fresh']==c['fresh_n'] and c['stale']==0 and c['revision']/c['revision_n']>=.98 and c['preserved']/c['preserved_n']>=.98 for c in oracle)
    print(f'All {len(oracle)} oracle factor/block rows pass.')
    for gap in (20,46):
      for amp in (6,8):
        for block in (0,8,9):
            a,b=summary[3,gap,amp,block],summary[4,gap,amp,block];d={k:100*(b[k]/b[k+'_n']-a[k]/a[k+'_n']) for k in ('preserved','revision','fresh')};rates={k:100*b[k]/b[k+'_n'] for k in ('fresh','stale','revision','preserved')};ok=d['preserved']>=5 and rates['preserved']>=80 and rates['revision']>=80 and d['revision']>=-2 and rates['fresh']>=80 and d['fresh']>=-5 and rates['stale']<=10
            print((gap,amp,block),f'preserve_B={rates["preserved"]:.2f}% delta={d["preserved"]:.2f}pp revision_B={rates["revision"]:.2f}% delta={d["revision"]:.2f}pp fresh_B={rates["fresh"]:.2f}% delta={d["fresh"]:.2f}pp stale_B={rates["stale"]:.2f}% pass={ok}')
if __name__=='__main__':main()
