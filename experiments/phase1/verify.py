"""Independent second-order displacement recurrence and finite codebook audit."""
import csv
from collections import Counter
from fractions import Fraction
from itertools import product
import sys

if not __debug__:
    raise RuntimeError("assertions must be enabled")

data = {}
with open(sys.argv[1], newline="") as stream:
    rows = csv.reader(stream)
    assert next(rows) == "k4,site,delay,a,b,t,u0,u1,u2,v0,v1,v2".split(",")
    for row in rows:
        values = tuple(map(int, row))
        key = values[:6]
        assert len(values) == 12 and key not in data, key
        data[key] = values[6:]

amps = list(product(range(-1, 2), repeat=2))
lap = ((1,-1,0), (-1,2,-1), (0,-1,1))
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow("k4 site delay t a b center_candidates full_candidates max_error".split())
checked = 0
for k, site, delay in product((0,1,5), (0,2), (0,2)):
    for a,b in amps:
        old = curr = [0]*3
        for t in range(8):
            key = k,site,delay,a,b,t
            assert key in data, ("missing", key)
            state = data[key]
            nxt = [
                (3*x-y)*Fraction(1,2) - Fraction(k,4)*sum(c*z for c,z in zip(line,curr))
                + a*(i == 0 and t == 0) + b*(i == site and t == delay)
                for i,(x,y,line) in enumerate(zip(curr,old,lap))
            ]
            expected = nxt + [x-y for x,y in zip(nxt,curr)]
            error = max(abs(x*65536-y) for x,y in zip(expected,state))
            assert error == 0, (key,error)
            parts = data[k,site,delay,a,0,t], data[k,site,delay,0,b,t]
            assert state == tuple(x+y for x,y in zip(*parts)), key
            checked += 1
            old,curr = curr,nxt
    for t in range(8):
        states = [data[k,site,delay,a,b,t] for a,b in amps]
        full = Counter(states)
        center = Counter(s[1] for s in states)
        for (a,b),s in zip(amps,states):
            writer.writerow([k,site,delay,t,a,b,center[s[1]],full[s],0])
assert checked == len(data) == 864
