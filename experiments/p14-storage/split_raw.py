#!/usr/bin/env python3
"""Losslessly partition native CSV by encoding/maintenance, without modifying rows."""
import gzip,sys,pathlib,contextlib
out=pathlib.Path(sys.argv[1]);header=sys.stdin.buffer.readline();assert header.startswith(b'split,')
with contextlib.ExitStack() as stack:
    files=[stack.enter_context(gzip.GzipFile(filename='',mode='wb',fileobj=stack.enter_context(open(out/f'states-E{e}-M{m}.csv.gz','wb')),mtime=0)) for e in range(2) for m in range(3)]
    for f in files:f.write(header)
    for line in sys.stdin.buffer:
        a=line.split(b',',4);files[int(a[2])*3+int(a[3])].write(line)
