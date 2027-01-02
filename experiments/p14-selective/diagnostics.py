#!/usr/bin/env python3
"""Post-hoc diagnostics. Teacher-forced evaluation is not a model score."""
import csv,gzip,collections,pathlib,sys
# Reuse audited reference without invoking its CLI, thereby preserving exact definitions.
ns={'__file__':str(pathlib.Path(__file__).parent/'analyze.py')}
exec((pathlib.Path(__file__).parent/'analyze.py').read_text().split('w=train();nw=')[0],ns)
P=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path(__file__).parent/'data'
RNG,event,labels,feat,gate,train=[ns[k] for k in ('RNG','event','labels','feat','gate','train')]
w=train();conf=collections.Counter();fb=collections.Counter();fail=[];wave=collections.Counter();bas={};previous={}
def record(name,y,g):
    for h in range(3):conf[(name,h,y[h],g[h])]+=1
for seed in range(10001,10033):
    r=RNG(seed);rev=0
    for t in range(24):
        e=event(r,t,0,rev);y=labels(e[0]);record('train_teacher',y,gate(w,feat(e,rev)));rev+=bool(y[0]+y[1])
with gzip.open(P/'states.csv.gz','rt') as f:
    source=csv.DictReader(f);header=source.fieldnames
    for d in source:
        r={k:int(v) for k,v in d.items()};m,q,even,split,seed,t=[r[x] for x in ('mode','q','even','split','seed','t')]
        if (q,even)!=(16,1) or m not in (2,3):continue
        key=split,seed,t;track=split,seed
        state=[r[k] for k in ('u0','u1','v0','v1','u2','u3','v2','v3')];outputs=[r[k] for k in ('r0','r1')];g=[r[k] for k in ('g0','g1','g2')]
        if m==3:
            s0,o0,g0=bas[key];wave[(split,'rows')]+=1;wave[(split,'state_diff')]+=int(s0!=state);wave[(split,'output_diff')]+=int(o0!=outputs);wave[(split,'gate_diff')]+=int(g0!=g);continue
        bas[key]=(state,outputs,g)
        e=[r[k] for k in ('kind','c0','c1','source','fb','p0','p1','nonce','present','n0','n1','n2','n3','prev')]
        v=previous.get(track,0);previous[track]=r['rev'];y=labels(r['kind']);match=v==r['prev']
        record(f'heldout{split}_closed',y,g);record(f'heldout{split}_teacher_posthoc',y,gate(w,feat(e,r['prev'])))
        if r['kind'] in (6,7):fb[(split,r['kind'],int(match),'total')]+=1;fb[(split,r['kind'],int(match),'accepted')]+=g[2]
        if r['kind'] in (0,5,6,7):fb[(split,r['kind'],int(match),'false_field_write')]+=int(bool(g[0]+g[1]))
        if len(fail)<24 and (g!=y or outputs!=[r['true0'],r['true1']]):fail.append([r[k] for k in header]+[v])
with open(P/'gate_confusion.csv','w',newline='') as f:
    out=csv.writer(f);out.writerow(['condition','head','gold','predicted','count']);out.writerows([*k,v] for k,v in sorted(conf.items()))
with open(P/'feedback_revision.csv','w',newline='') as f:
    out=csv.writer(f);out.writerow(['split','kind','previous_revision_matches','metric','count']);out.writerows([*k,v] for k,v in sorted(fb.items()))
with open(P/'wave_difference.csv','w',newline='') as f:
    out=csv.writer(f);out.writerow(['split','metric','count']);out.writerows([*k,v] for k,v in sorted(wave.items()))
with open(P/'failure_examples.csv','w',newline='') as f:
    out=csv.writer(f);out.writerow([*header,'previous_internal_revision']);out.writerows(fail)
for cond in sorted(set(k[0] for k in conf)):
    print(cond)
    for h in range(3):print('head',h,'TN FP FN TP',*[conf[cond,h,a,b] for a,b in [(0,0),(0,1),(1,0),(1,1)]])
print('wave', sorted(wave.items()))
