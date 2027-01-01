import hashlib,json,numpy as np,v14
from pathlib import Path
R=Path(__file__).parent;states=np.load(R/'post-feedback-states.npz');rows=[json.loads(s)for s in (R/'objective-feedback-records.jsonl').read_text().splitlines()]
assert len(states.files)==len(rows)
for x in rows:
 z=states[x['packet_id']];assert z.shape==(384,) and np.isfinite(z).all()
 assert hashlib.sha256(z.astype(np.float32).tobytes()).hexdigest()==x['post_state_sha256']
assert abs(float(np.mean([np.linalg.norm(states[x['packet_id']]) for x in rows]))-1)<1e-5
v14.write('fresh-process-feedback-restore.json',{'fresh_process_reloaded_exact_vectors':len(rows),'post_state_file_sha256':v14.file_sha('post-feedback-states.npz'),'all_vector_hashes_exact':True})
print('fresh process restored',len(rows),'exact 384-dim vectors')
