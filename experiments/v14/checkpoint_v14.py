import pathlib,json,gzip,hashlib,sys
p=pathlib.Path('.');rows=p.joinpath('model-actions.jsonl').read_bytes().splitlines(keepends=True)
n=int(sys.argv[1]);assert n%28==0 and n<=len(rows) and n>0
d=b''.join(rows[:n]);a=[json.loads(x)for x in rows[:n]];keys={x['packet_id']:x for x in json.load(open('packet-key-and-score.json'))}
assert len({x['packet_id']for x in a})==n
assert all(x['raw_completion']['timings']['cache_n']==0 for x in a)
q=p/'checkpoints';q.mkdir(exist_ok=True);name=f'actions-{n:03d}.jsonl.gz';assert not (q/name).exists()
(q/name).write_bytes(gzip.compress(d,compresslevel=9,mtime=0))
meta={'completed_actual_decisions':n,'raw_prefix_sha256':hashlib.sha256(d).hexdigest(),'gzip_sha256':hashlib.sha256((q/name).read_bytes()).hexdigest(),'complete_scene_blocks':n//28,'complete_scene_ids':sorted({keys[x['packet_id']]['scene']for x in a}),'frozen_input_manifest':hashlib.sha256(p.joinpath('frozen-manifest.json').read_bytes()).hexdigest(),'all_prompt_cache_n_zero':True,'status':'Partial execution evidence checkpoint; no scoring or selection yet.'}
(q/f'checkpoint-{n:03d}.json').write_text(json.dumps(meta,indent=2)+'\n')
files=[f'checkpoints/{name}',f'checkpoints/checkpoint-{n:03d}.json']
if n==112:files.append('checkpoint_v14.py')
out=[]
for x in files:
 b=p.joinpath(x).read_bytes();out.append({'name':x,'size':len(b),'sha':hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest(),'sha256':hashlib.sha256(b).hexdigest()})
print(json.dumps(out));print(json.dumps(meta))
