from pathlib import Path
import json
R=Path(__file__).parent
src=(R/'temporal_longtail_v6_projected.py').read_text().split('# Independent development seeds')[0];ns={'__file__':str(R/'temporal_longtail_v6_projected.py')};exec(src,ns)
v=ns['isolated'](list(range(6001,6065)),.05,.9,400)
(R/'v6-exploratory-long-tail-development.json').write_text(json.dumps(v,indent=2))
rows=[r for r in v['rows'] if r['longest_contiguous_ticks']>=100];print('examples',len(rows))
for r in sorted(rows,key=lambda x:(x['peak_nodes'],-x['longest_contiguous_ticks']))[:3]:
 print({k:v for k,v in r.items() if k!='trace'})
 for t,i,n in r['trace']:print(t,n,ns['texts'][i])
