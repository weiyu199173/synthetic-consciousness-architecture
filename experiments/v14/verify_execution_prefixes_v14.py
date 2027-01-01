import json,pathlib,gzip,hashlib,re
R=pathlib.Path(__file__).parent
raw=(R/'model-actions.jsonl').read_bytes();lines=raw.splitlines(keepends=True);assert len(lines)==672 and raw.endswith(b'\n')
rows=[json.loads(l)for l in lines];assert len({r['packet_id']for r in rows})==672
pids=[x['packet_id']for x in json.load(open(R/'packets.json'))];assert [r['packet_id']for r in rows]==pids
sha=lambda b:hashlib.sha256(b).hexdigest()
proof=[]
for p in sorted((R/'checkpoints').glob('actions-*.jsonl.gz')):
 n=int(p.name.split('-')[1].split('.')[0]);d=gzip.decompress(p.read_bytes());assert d==b''.join(lines[:n]);meta=json.load(open(R/'checkpoints'/f'checkpoint-{n:03d}.json'));assert meta['raw_prefix_sha256']==sha(d)
 proof.append({'name':p.name,'prefix_lines':n,'sha256':sha(d),'exact_original_prefix':True})
meta=json.load(open(R/'resume-proof.json'));n=meta['saved_completed_responses'];p=R/'checkpoints'/f'resume-prefix-{n:03d}.jsonl.gz';d=gzip.decompress(p.read_bytes());assert d==b''.join(lines[:n]) and meta['raw_saved_prefix_sha256']==sha(d)
proof.append({'name':p.name,'prefix_lines':n,'sha256':sha(d),'exact_original_prefix':True})
logs={}
for p in (R/'runtime-server-part1.log',R/'runtime-server-part2.log'):
 s=p.read_text();assert 'model loaded' in s and 'n_threads = 2' in s and 'single slot' in s
 logs[p.name]={'bytes':p.stat().st_size,'sha256':sha(p.read_bytes()),'verified_loaded_model':True,'verified_threads_2':True,'verified_single_slot':True,'server_release_markers':len(re.findall(r'stop processing:',s))}
out={'expected_and_actual_unique_completed_packets':672,'exact_frozen_packet_order':True,'raw_output_sha256':sha(raw),'checkpoints':proof,'actual_process_startup_logs':logs,'notes':'First process soft timeout exit 124; restart continued missing packet IDs. An in-flight attempt without saved response is not counted or scored.'}
(R/'execution-prefix-integrity.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
