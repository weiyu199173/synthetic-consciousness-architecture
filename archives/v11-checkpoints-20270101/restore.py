import json,hashlib
from pathlib import Path
R=Path(__file__).parent;m=json.loads((R/'manifest.json').read_text());out=R/m['filename'];h=hashlib.sha256()
with out.open('wb') as f:
 for a in m['parts']:
  b=(R/a['name']).read_bytes()
  assert len(b)==a['bytes'] and hashlib.sha256(b).hexdigest()==a['sha256']
  f.write(b);h.update(b)
assert out.stat().st_size==m['size'] and h.hexdigest()==m['sha256']
print('Verified',out.name,out.stat().st_size,h.hexdigest())
