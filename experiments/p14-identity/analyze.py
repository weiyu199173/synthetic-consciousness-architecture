#!/usr/bin/env python3
"""Independent scalar reference, paired analysis, and diagnosis for P1.4 follow-up."""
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
def features(e,variant,own):return [1,*e[1:5],8 if e[7+variant]==own else -8]
def classify(w,f):return [int(sum(a*b for a,b in zip(w[h*6:h*6+6],f))>0) for h in range(3)]
def train(variant):
    w=[0]*18
    for _ in range(8):
        for seed in range(40001,40033):
            r=RNG(seed);rev=id_=older=0
            for t in range(24):
                e=event(r,t,20,6,seed,rev,id_,older);y=labels(e[0]);f=features(e,variant,rev if variant==0 else id_);p=classify(w,f)
                for h in range(3):
                    for j in range(6):w[h*6+j]+=(y[h]-p[h])*f[j]
                if y[0]+y[1]:rev+=1;older,id_=id_,e[16]
    return w

def read(a,b):return max(-2,min(2,nearest(trunc(a+b,2),128)//128))
def replay(w,key):
    mode,gap,amp,seed=key;variant=mode%2;r=RNG(seed);truth=[0]*4;older=0;s=[0]*9+[-999];ids=set()
    for t in range(64):
        e=event(r,t,gap,amp,seed,truth[2],truth[3],older);gold=labels(e[0]);nonce=e[7+variant]
        assert e[16] not in ids;ids.add(e[16])
        gates=[e[9],e[9],int(nonce>=0)] if mode<2 else gold if mode<4 else classify(w,features(e,variant,s[8]))
        if gold[0]+gold[1]:truth[2]+=1;older,truth[3]=truth[3],e[16]
        if gates[0]+gates[1]:s[8]=s[8]+1 if variant==0 else e[16]
        if gates[2]:s[9]=nonce
        for h in range(2):
            j=h*4
            if gold[h]:truth[h]=e[5+h]
            if gates[h]:s[j:j+4]=[nearest(128*e[5+h],16)]*2+[0,0]
            s[j]+=e[10+2*h];s[j+1]+=e[11+2*h]
        yield [*key,t,*e,*gates,*truth,*s,read(s[0],s[1]),read(s[4],s[5])]

def score(rows,weights,conf):
    c=Counter();identity_before=0;bad_run=0;mode,gap,amp,seed=rows[0][:4];variant=mode%2
    def add(n,v):c[n+'_n']+=1;c[n]+=int(v)
    def rec(cond,y,p):
        for h in range(3):conf[(cond,mode,gap,amp,seed//10000,h,y[h],p[h])]+=1
    for row in rows:
        e=row[5:23];kind=e[0];y=labels(kind);p=row[23:26];truth=row[26:30];actual=row[-2:]
        ok=actual==truth[:2];prior_ok=identity_before==e[14+variant];id_ok=row[38]==truth[2+variant]
        add('both',ok);add('identity',id_ok);add('joint',id_ok and ok)
        c['writes']+=p[0]+p[1];c['feedback_writes']+=p[2]
        rec('closed',y,p)
        if mode>=4:rec('teacher_posthoc',y,classify(weights,features(e,variant,e[14+variant])))
        if kind in (2,3,4):
            add('revision',ok)
            if not prior_ok and p[:2]==y[:2]: add('recover_identity_on_correct_gate',id_ok)
        if kind in (2,3):add('preserved',actual[1 if kind==2 else 0]==truth[1 if kind==2 else 0])
        if kind==5:add('irrelevant',ok)
        if kind==0:add('idle',ok)
        if kind in (0,5,6,7):add('false_field_write',bool(p[0]+p[1]))
        if kind==7:add('stale',p[2]);add('stale_prev_id_ok' if prior_ok else 'stale_prev_id_bad',p[2])
        if kind==6:add('fresh',p[2]);add('fresh_prev_id_ok' if prior_ok else 'fresh_prev_id_bad',p[2])
        if not id_ok:bad_run+=1
        elif bad_run:
            c['bad_segments_recovered']+=1;c['bad_duration_recovered']+=bad_run;c['bad_duration_max']=max(c['bad_duration_max'],bad_run);bad_run=0
        identity_before=row[38]
    if bad_run:c['bad_segments_censored']+=1;c['bad_duration_censored']+=bad_run;c['bad_duration_max']=max(c['bad_duration_max'],bad_run)
    return c

def write_table(p,name,table,keynames):
    fields=sorted(set().union(*(set(c) for c in table.values())))
    with open(p/name,'w',newline='') as f:
        out=csv.writer(f);out.writerow([*keynames,*fields]);out.writerows([*k,*[c[x] for x in fields]] for k,c in sorted(table.items()))

def main():
    P=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'data'
    wa,wb=train(0),train(1);weights=[wa,wb];assert wa==wb
    native_w=[[],[]]
    for row in csv.reader(open(P/'weights.csv')):native_w[0 if row[1]=='A' else 1].append(int(row[3]))
    assert weights==native_w
    conf=Counter();summary=defaultdict(Counter);paths={};failures=[];failure_count=Counter();inputs={};field_pairs={};pair_checks=Counter();noise_independence=0;mode_pairing=0;N=0
    with gzip.open(P/'states.csv.gz','rt') as f:
        native=csv.reader(f);header=next(native);assert len(header)==42
        for mode in range(6):
            for gap in (20,46):
                for amp in (6,8):
                    for seed in [*range(50001,50065),*range(60001,60065)]:
                        key=mode,gap,amp,seed;rows=[];prev_internal=0
                        for expected in replay(weights[mode%2],key):
                            actual=list(map(int,next(native)));assert actual==expected,(key,N,actual,expected)
                            e=actual[5:23];t=actual[4];base=(gap,seed,t)
                            if mode==0 and amp==6:inputs[base]=e
                            else:
                                ref=inputs[base];assert [*e[:1],*e[5:]]==[*ref[:1],*ref[5:]]
                                if amp==8:noise_independence+=1
                                if mode>0:mode_pairing+=1
                            if mode>=4:
                                condition=(mode,gap,amp,seed//10000)
                                y=labels(e[0]);g=actual[23:26];gold_identity=actual[28+mode%2]
                                if mode==4:field_pairs[(gap,amp,seed,t)]=[*g[:2],*actual[30:38],*actual[-2:]]
                                else:
                                    pair_checks[(gap,amp,'field_pair_rows')]+=1
                                    pair_checks[(gap,amp,'field_pair_difference')]+=int(field_pairs[(gap,amp,seed,t)]!=[*g[:2],*actual[30:38],*actual[-2:]])
                                pair_checks[(gap,amp,mode,'feedback_equality_difference')]+=int(g[2]!=int(e[7+mode%2]==prev_internal))
                                if actual[-2:]!=actual[26:28] or actual[38]!=gold_identity or g!=y:
                                    if failure_count[condition]<16:
                                        failures.append([*actual,prev_internal]);failure_count[condition]+=1
                            prev_internal=actual[38];rows.append(actual);N+=1
                        c=score(rows,weights[mode%2],conf);paths[key]=c
                        for block in (0,seed//10000):
                            g=summary[(mode,gap,amp,block)];oldmax=g['bad_duration_max'];g.update(c);g['bad_duration_max']=max(oldmax,c['bad_duration_max'])
        assert next(native,None) is None
    assert N==196608
    write_table(P,'summary.csv',summary,['mode','gap','amp','block']);write_table(P,'scores.csv',paths,['mode','gap','amp','seed'])
    # Training teacher-replay confusion after final learned weights, not online train accuracy.
    for variant,w in enumerate(weights):
        for seed in range(40001,40033):
            r=RNG(seed);rev=id_=older=0
            for t in range(24):
                e=event(r,t,20,6,seed,rev,id_,older);y=labels(e[0]);p=classify(w,features(e,variant,rev if variant==0 else id_))
                for h in range(3):conf[('train_teacher',4+variant,20,6,4,h,y[h],p[h])]+=1
                if y[0]+y[1]:rev+=1;older,id_=id_,e[16]
    with open(P/'confusion.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow(['condition','mode','gap','amp','block','head','gold','pred','count']);out.writerows([*k,v] for k,v in sorted(conf.items()))
    with open(P/'failure_examples.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow([*header,'previous_internal_identity']);out.writerows(failures)
    keys=['fresh','stale','identity','joint','revision','preserved','recover_identity_on_correct_gate']
    with open(P/'paired.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow(['gap','amp','seed','metric','A_n','A_count','B_n','B_count','B_minus_A_pp'])
        for gap in (20,46):
            for amp in (6,8):
                for seed in [*range(50001,50065),*range(60001,60065)]:
                    a,b=paths[4,gap,amp,seed],paths[5,gap,amp,seed]
                    for k in keys:
                        an,bn=a[k+'_n'],b[k+'_n'];out.writerow([gap,amp,seed,k,an,a[k],bn,b[k],100*(b[k]/bn-a[k]/an) if an and bn else ''])
    with open(P/'pair_checks.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow(['gap','amp','mode','metric','count'])
        for k,v in sorted(pair_checks.items(),key=lambda kv:str(kv[0])):out.writerow([*k[:2],k[2] if len(k)==4 else 'A/B',k[-1],v])
    print(f'Both independently trained parameter vectors match, all {N} rows × 42 fields match exactly. Noise-only noncue checks {noise_independence}; shared-mode input checks {mode_pairing}.')
    print('Exact field-gate/state/readout differences and feedback-vs-visible-equality checks:',dict(pair_checks))
    print('Main pooled blocks, counts and rates:')
    for gap in (20,46):
        for amp in (6,8):
            for m in range(2,6):
                c=summary[m,gap,amp,0]
                print((m,gap,amp),' '.join(f'{k}={c[k]}/{c[k+"_n"]} ({c[k]/c[k+"_n"]:.2%})' if c[k+'_n'] else f'{k}=NA' for k in keys),f'writes={c["writes"]}')
    oracle=[c for (m,g,a,b),c in summary.items() if m in (2,3)]
    assert all(c['fresh']==c['fresh_n'] and c['stale']==0 and c['revision']/c['revision_n']>=.98 and c['preserved']/c['preserved_n']>=.98 for c in oracle)
    print(f'All {len(oracle)} oracle factor/block summary rows passed the positive-control threshold.')
    print('Acceptance for each factor and block (block 0 pooled):')
    for gap in (20,46):
        for amp in (6,8):
            for block in (0,5,6):
                a,b=summary[4,gap,amp,block],summary[5,gap,amp,block];d={k:100*(b[k]/b[k+'_n']-a[k]/a[k+'_n']) for k in ('fresh','revision','preserved')};stale=100*b['stale']/b['stale_n'];ok=d['fresh']>=20 and stale<=10 and d['revision']>=-2 and d['preserved']>=-2
                print((gap,amp,block),f'fresh_delta={d["fresh"]:.2f}pp stale_B={stale:.2f}% revision_delta={d["revision"]:.2f}pp preserve_delta={d["preserved"]:.2f}pp pass={ok}')
if __name__=='__main__':main()
