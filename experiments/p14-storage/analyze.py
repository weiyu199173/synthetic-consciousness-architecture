#!/usr/bin/env python3
"""Independent reference for isolated storage drift; frozen previous weights, all native rows checked."""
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
def read(a,b,enc):return max(-2,min(2,nearest(trunc(a+(b if enc==0 else -b),2),128)//128))
def replay(w,key):
    split,gate,enc,maint,nt,amp,seed=key;r=RNG(seed);s=[0]*10;truth=[0]*3;older=0;anchor=[0,0]
    for t in range(32):
        e=event(r,t,6,seed,truth[2],older);y=labels(e[0]);
        if y[0]+y[1]:older,truth[2]=truth[2],e[7]
        for h in range(2):
            if y[h]:truth[h]=e[1+h]
        for frag in range(4):
            j=8+frag*8;c=e[j:j+4]
            if s[9]!=e[7]:s[4:8]=[0,0,e[1],e[2]];s[9]=e[7]
            f=field_features(c);fb=feedback_features(c,e[3],s[8]);scores=[score(w,f,0),score(w,f,1),score(w,fb,2)];g=[0]*3;noise=[0]*4
            for h in range(2):
                s[4+h]=s[4+h]+scores[h] if gate else scores[h];g[h]=y[h] if gate==0 and frag==0 else (0 if gate==0 else int(frag==3 and s[4+h]>128))
                noise[2*h]=e[j+4+2*h]//8*amp;noise[2*h+1]=e[j+5+2*h]//8*amp if nt==0 else noise[2*h] if nt==1 else -noise[2*h]
            g[2]=y[2] if gate==0 and frag==0 else 0 if gate==0 else int(scores[2]>0)
            if g[0]+g[1]:s[8]=s[9]
            for h in range(2):
                pos=h*2
                if g[h]:
                    anchor[h]=s[6+h];v=nearest(128*s[6+h],16);s[pos:pos+2]=[v,v if enc==0 else -v]
                s[pos]+=noise[pos];s[pos+1]+=noise[pos+1]
            pre=[read(s[0],s[1],enc),read(s[2],s[3],enc)];maintain=int(maint>0 and (t*4+frag+1)%8==0)
            if maintain:
                if maint==1:s[:4]=[nearest(v,16) for v in s[:4]]
                else:
                    for h in range(2):s[2*h:2*h+2]=[128*pre[h],128*pre[h] if enc==0 else -128*pre[h]]
            yield [*key,t,frag,*e[:8],*c,*noise,*scores,*g,*truth,*anchor,*pre,maintain,*s,read(s[0],s[1],enc),read(s[2],s[3],enc)]

def count(c,k,ok):c[k+'_n']+=1;c[k]+=int(ok)
def score_path(rows):
    c=Counter();split,gate,enc,maint,nt,amp,seed=rows[0][:7];dur=[0,0]
    for r in rows:
        truth=r[31:34];anchor=r[34:36];pre=r[36:38];a=r[-2:];g=r[28:31];maintain=r[38]
        count(c,'storage_both',a==anchor);count(c,'true_both',a==truth[:2]);count(c,'anchor_truth',anchor==truth[:2]);count(c,'identity',r[47]==truth[2]);count(c,'joint',a==truth[:2] and r[47]==truth[2])
        c['fragments']+=1;c['target_fields']+=g[0]+g[1];c['target_slot_writes']+=2*(g[0]+g[1]);c['feedback_writes']+=g[2];c['maintenance_slot_writes']+=4*maintain;c['maintenance_events']+=maintain
        for h in range(2):
            count(c,'storage_field',a[h]==anchor[h]);pos=r[39+2*h:41+2*h];effective=trunc(pos[0]+(pos[1] if enc==0 else -pos[1]),2);c['analog_error_sum']+=abs(effective-128*anchor[h]);c['analog_error_n']+=1
            if a[h]!=anchor[h]:dur[h]+=1
            elif dur[h]:c['error_segments_recovered']+=1;c['error_duration_recovered']+=dur[h];c['error_duration_max']=max(c['error_duration_max'],dur[h]);dur[h]=0
            if maintain:
                count(c,'maintenance_pre_wrong',pre[h]!=anchor[h]);count(c,'maintenance_post_wrong',a[h]!=anchor[h]);c['maintenance_repairs']+=int(pre[h]!=anchor[h] and a[h]==anchor[h]);c['maintenance_new_errors']+=int(pre[h]==anchor[h] and a[h]!=anchor[h])
                if maint==2:count(c,'projection_mislock',pre[h]!=anchor[h])
    for z in dur:
        if z:c['error_segments_censored']+=1;c['error_duration_censored']+=z;c['error_duration_max']=max(c['error_duration_max'],z)
    for start in range(0,len(rows),4):
        a=rows[start:start+4];r=a[-1];kind=r[9];truth=r[31:34];anchor=r[34:36];actual=r[-2:];g=[int(any(q[28+h] for q in a)) for h in range(3)]
        count(c,'event_storage',actual==anchor);count(c,'event_true',actual==truth[:2]);count(c,'event_joint',actual==truth[:2] and r[47]==truth[2]);count(c,'event_identity',r[47]==truth[2]);c['events']+=1
        if kind in (2,3,4):count(c,'revision',actual==truth[:2])
        if kind in (2,3):count(c,'preserved',actual[1 if kind==2 else 0]==truth[1 if kind==2 else 0])
        if kind==0:count(c,'idle',actual==truth[:2])
        if kind==5:count(c,'irrelevant',actual==truth[:2])
        if kind==6:count(c,'fresh',g[2])
        if kind==7:count(c,'stale',g[2])
    return c

def table(p,name,data,cols):
    fields=sorted(set().union(*(set(c) for c in data.values())))
    with open(p/name,'w',newline='') as f:
        out=csv.writer(f);out.writerow([*cols,*fields]);out.writerows([*k,*[v[x] for x in fields]] for k,v in sorted(data.items()))
def main():
    root=Path(__file__).parent;P=Path(sys.argv[1]) if len(sys.argv)>1 else root/'data';w=[int(r[2]) for r in csv.reader(open(root.parent/'p14-temporal/data/weights.csv'))]
    for name in ('weights.csv','replay-weights.csv'):assert [int(r[2]) for r in csv.reader(open(P/name))]==w
    summary=defaultdict(Counter);paths={};replays={};checks=Counter();all_input={};fixed_gate={};fixed_noise={};N=0;examples=[];excounts=Counter();known=[]
    knownkeys={(120001,23),(120011,23),(120015,21),(120027,15),(120027,16),(120028,10)}
    with gzip.open(P/'replay.csv.gz','rt') as f:
        native=csv.reader(f);header=next(native);assert len(header)==51
        for enc in (0,1):
          for maint in (0,1,2):
            for seed in (120001,120011,120015,120027,120028):
                key=(0,0,enc,maint,0,8,seed);rows=[]
                for expected in replay(w,key):
                    a=list(map(int,next(native)));assert a==expected,(key,a,expected);rows.append(a);N+=1
                    if a[8]==3 and (seed,a[7]) in knownkeys:
                        h=1 if a[9]==2 else 0;known.append([enc,maint,seed,a[7],h,a[31+h],a[49+h],a[39+2*h],a[40+2*h],int(a[49+h]==a[31+h])])
                replays[enc,maint,seed]=score_path(rows)
        assert next(native,None) is None
    assert N==3840
    for enc in (0,1):
      for maint in (0,1,2):
        with gzip.open(P/f'states-E{enc}-M{maint}.csv.gz','rt') as f:
            native=csv.reader(f);assert next(native)==header
            keys=[(1,0,enc,maint,0,0,150001)]+[(2,gate,enc,maint,nt,amp,seed) for gate in (0,1) for nt in (0,1,2) for amp in (8,16) for seed in [*range(130001,130017),*range(140001,140017)]]
            for key in keys:
                split,gate,_,_,nt,amp,seed=key;rows=[]
                for expected in replay(w,key):
                    a=list(map(int,next(native)));assert a==expected,(N,key,a,expected);N+=1;rows.append(a);t,frag=a[7:9]
                    if split==1:assert a[-2:]==a[31:33]==a[34:36] and a[47]==a[33];checks['zero_oracle_rows']+=1;continue
                    obs=tuple(a[9:21]);ik=(seed,t,frag)
                    if ik in all_input:assert all_input[ik]==obs;checks['same_observable_event']+=1
                    else:all_input[ik]=obs
                    gkey=(gate,seed,t,frag);gv=tuple(a[25:36]+a[43:49])
                    if gkey in fixed_gate:assert fixed_gate[gkey]==gv;checks['same_gates_anchor_identity']+=1
                    else:fixed_gate[gkey]=gv
                    nkey=(gate,nt,amp,seed,t,frag);nv=tuple(a[21:25]);
                    if nkey in fixed_noise:assert fixed_noise[nkey]==nv;checks['same_physical_noise']+=1
                    else:fixed_noise[nkey]=nv
                    if nt==1:assert nv[0]==nv[1] and nv[2]==nv[3]
                    if nt==2:assert nv[0]==-nv[1] and nv[2]==-nv[3]
                    condition=(gate,enc,maint,nt,amp,seed//10000)
                    if excounts[condition]<6 and a[-2:]!=a[34:36]:examples.append(a);excounts[condition]+=1
                c=score_path(rows);paths[key]=c
                if split==1:
                    assert c['storage_both']==c['storage_both_n'] and c['event_true']==c['event_true_n'] and c['fresh']==c['fresh_n'] and c['stale']==0
                    continue
                for block in (0,seed//10000):
                    z=summary[gate,enc,maint,nt,amp,block];oldmax=z['error_duration_max'];z.update(c);z['error_duration_max']=max(oldmax,c['error_duration_max'])
            assert next(native,None) is None
    assert N==299520
    table(P,'summary.csv',summary,['gate','encoding','maintenance','noise_type','amp','block']);table(P,'scores.csv',paths,['split','gate','encoding','maintenance','noise_type','amp','seed']);table(P,'replay_summary.csv',replays,['encoding','maintenance','seed'])
    with open(P/'known_failure_outcomes.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow(['encoding','maintenance','seed','event','unchanged_field','true','read','pos0','pos1','correct']);out.writerows(known)
    with open(P/'failure_examples.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow(header);out.writerows(examples)
    with open(P/'checks.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow(['check','matched_count']);out.writerows(sorted(checks.items()))
    # Exact counts of target/maintenance writes; matched comparisons include every path.
    comparisons=[]
    for gate in (0,1):
      for nt in (0,1,2):
        for amp in (8,16):
          for seed in [*range(130001,130017),*range(140001,140017)]:
            for ea,ma,eb,mb in [(0,m,1,m) for m in (0,1,2)]+[(e,1,e,2) for e in (0,1)]:
                a=paths[2,gate,ea,ma,nt,amp,seed];b=paths[2,gate,eb,mb,nt,amp,seed]
                for metric in ('target_slot_writes','maintenance_slot_writes','feedback_writes','anchor_truth','identity'):
                    assert a[metric]==b[metric],(metric,ea,ma,eb,mb)
                for metric in ('storage_both','event_storage','revision','preserved','fresh','stale','true_both','event_true','event_joint'):
                    an,bn=a[metric+'_n'],b[metric+'_n'];comparisons.append([gate,nt,amp,seed,ea,ma,eb,mb,metric,an,a[metric],bn,b[metric],100*(b[metric]/bn-a[metric]/an) if an and bn else ''])
    with open(P/'paired.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow(['gate','noise_type','amp','seed','encoding_A','maintenance_A','encoding_B','maintenance_B','metric','A_n','A_count','B_n','B_count','B_minus_A_pp']);out.writerows(comparisons)
    print(f'Frozen weights verified. All {N}×51 native fields match independent reference ({3840} replay,768 zero sanity,294912 new holdout). Checks: {dict(checks)}.')
    print('All paired target slot writes, matched-maintenance slot writes, anchors, feedback writes and identity counts match.')
    rate=lambda c,k:100*c[k]/c[k+'_n']
    for gate in (0,1):
      for nt in (0,1,2):
        for amp in (8,16):
          for enc in (0,1):
            for maint in (0,1,2):
                c=summary[gate,enc,maint,nt,amp,0]
                print((gate,enc,maint,nt,amp),' '.join(f'{k}={c[k]}/{c[k+"_n"]} ({rate(c,k):.2f}%)' for k in ('storage_both','event_storage','revision','preserved','fresh','stale','event_true','event_joint')),f'target_slots={c["target_slot_writes"]} maint_slots={c["maintenance_slot_writes"]} projected_wrong={c["projection_mislock"]}/{c["projection_mislock_n"]}')
    print('Oracle matching maintenance acceptance (M2 candidate against M1):')
    for enc in (0,1):
      for nt in (0,1,2):
        for amp in (8,16):
          for block in (0,13,14):
            a,b=summary[0,enc,1,nt,amp,block],summary[0,enc,2,nt,amp,block]
            pos=b['fresh']==b['fresh_n'] and b['stale']==0 and rate(b,'revision')>=98 and rate(b,'preserved')>=98
            sa,sb=rate(a,'storage_both'),rate(b,'storage_both');delta_rev=rate(b,'revision')-rate(a,'revision');delta_pres=rate(b,'preserved')-rate(a,'preserved')
            relative=(100-sb)<=.5*(100-sa)+1e-12 if 100-sa>=2 else True
            ok=pos and sb>=99 and relative and delta_rev>=-2 and delta_pres>=-2
            print((enc,nt,amp,block),f'anchor_A={sa:.2f}% B={sb:.2f}% oracle={pos} rev_delta={delta_rev:.2f}pp preserve_delta={delta_pres:.2f}pp pass={ok}')
if __name__=='__main__':main()
