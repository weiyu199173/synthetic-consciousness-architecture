#!/usr/bin/env python3
"""Stream original native rows into deterministic, lossless per-mode gzip volumes."""
import gzip,sys,pathlib,contextlib
out=pathlib.Path(sys.argv[1]);header=sys.stdin.buffer.readline();assert header.startswith(b'mode,')
with contextlib.ExitStack() as stack:
    files=[stack.enter_context(gzip.GzipFile(filename='',mode='wb',fileobj=stack.enter_context(open(out/f'states-mode{m}.csv.gz','wb')),mtime=0)) for m in range(6)]
    for f in files:f.write(header)
    for line in sys.stdin.buffer:files[int(line.split(b',',1)[0])].write(line)
