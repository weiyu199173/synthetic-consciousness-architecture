from pathlib import Path
import numpy as np,json
from memory_kernel_v11 import MemoryArchive
R=Path(__file__).parent;V10=R.parent/'sca-stage02-v10'
M=np.load(R/'memory_embeddings_v10.npy');F=np.load(R/'feedback_embeddings_v7.npy');A=np.concatenate([M,F]);texts=[v for a in json.load(open(R/'memory_corpus_v10.json'))['groups'].values() for v in a]+json.load(open(R/'feedback_observations_v7.json'));Q=np.load(R/'episodic-query-embeddings-v11.npy');cases=json.load(open(R/'episodic_queries_v11.json'))
results=json.load(open(V10/'v10-results.json'));snapshots=sorted((R/'episodic-replay').glob('*.npz'));assert len(snapshots)==3
o=[]
for ix,p in enumerate(snapshots):
 q=np.load(p);j=0;seed=int(q['seed'][j]);source=p.name.removeprefix('v10-state-').removesuffix('-episodic.npz');row=next(v for v in results['results'][source]['episodic']['rows'] if v['seed']==seed);en=q['enabled'][j]
 db=R/f'kernel-demo-{source}.sqlite';st=R/f'kernel-demo-{source}.npz';db.unlink(missing_ok=True);a=MemoryArchive(db)
 for i in range(512):assert a.add(i,texts[i],A[i],kind='base_memory')
 for i in np.flatnonzero(en[512:])+512:assert a.add(int(i),texts[i],A[i],kind='observed_episode',observed_tick=row['new_record_first_ticks'][i-512])
 # A source record cannot be overwritten by a changed recollection.
 try:a.add(0,'different fabricated source text',A[0],kind='base_memory');raise RuntimeError('immutable record was overwritten')
 except ValueError:pass
 f=a.fingerprint();before=[a.query(v) for v in Q];state={k:q[k][j] for k in ('x','f','r','z','w','enabled','edge_trace','Pmem')};sha=a.save_state(st,**state);a.close()
 b=MemoryArchive(db);assert b.fingerprint()==f;recovered=b.load_state(st,sha);after=[b.query(v) for v in Q];assert before==after and all(np.array_equal(state[k],recovered[k]) for k in state)
 raw_hits=[];assoc_hits=[];rows=[]
 for i,v in enumerate(Q):
  if not en[512+i]:continue
  raw=b.query(v,k=1);assoc=b.associative_candidates(v,recovered,k=1);rh=raw[0]['id']==512+i;ah=assoc[0]['id']==512+i
  raw_hits.append(rh);assoc_hits.append(ah);rows.append({'query':cases[i]['question'],'true_id':512+i,'raw_recovered':rh,'associated_recovered':ah,'raw_evidence':raw[0]['text'],'raw_source_hash':raw[0]['source_hash'],'association_candidate':assoc[0]['text']})
 b.close();o.append({'source':source,'seed':seed,'archived_record_count':int(en.sum()),'immutable_update_rejected':True,'all_query_results_identical_after_reopen':True,'dynamic_state_arrays_identical_after_restore':True,'archive_fingerprint':f,'snapshot_sha256':sha,'available_questions':len(raw_hits),'raw_top1':sum(raw_hits),'experimental_association_top1':sum(assoc_hits),'queries':rows})
 print(source,'archive',en.sum(),'raw',sum(raw_hits),'association',sum(assoc_hits),'of',len(raw_hits),flush=True)
(R/'kernel-demo-verification.json').write_text(json.dumps(o,indent=2,ensure_ascii=False))
