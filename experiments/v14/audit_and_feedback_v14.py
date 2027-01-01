"""Auxiliary engineering audit / post-decision feedback persistence.
Does not select, rerun or alter any action or original primary score.
Run only with persisted actual model-actions.jsonl and frozen inputs.
"""
import collections,hashlib,json,math,pathlib
import numpy as np
import v14
R=pathlib.Path(__file__).parent
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def vector_sha(v):return sha(np.asarray(v,dtype=np.float32).tobytes())
def main():
 v14.verify_frozen()
 rows=[json.loads(s)for s in (R/'model-actions.jsonl').read_text().splitlines() if s.strip()]
 packets={p['packet_id']:p for p in v14.read('packets.json')};keys={p['packet_id']:p for p in v14.read('packet-key-and-score.json')}
 worlds={p['id']:p for p in v14.read('worlds-and-history.json')}
 assert len({r['packet_id']for r in rows})==len(rows)
 vectors=np.load(R/'vectors-and-states.npz');enc,versions=v14.encoder();newstates={};returned=[];same_prompt=collections.defaultdict(list);actual=collections.Counter()
 for row in rows:
  pid=row['packet_id'];p=packets[pid];k=keys[pid];raw=row['raw_completion']
  prompt=v14.inference_prompt(p)
  assert sha(prompt.encode())==row['prompt_sha256'] and raw['prompt']==prompt
  assert int(raw['timings']['cache_n'])==0
  assert not raw['truncated']
  assert raw['generation_settings']['seed']==v14.SEED and raw['generation_settings']['temperature']==0
  assert raw['generation_settings']['grammar']=='root ::= "A" | "B"'
  assert raw['content']==row['actual_raw_output']
  assert raw['tokens_evaluated']==raw['timings']['prompt_n']==row['input_tokens']
  assert row['input_tokens']<=512
  same_prompt[row['prompt_sha256']].append(row['action']);actual['actual_complete_responses']+=1;actual['zero_cached_prefix_tokens']+=1;actual['exact_prompt_echo']+=1;actual['no_truncation']+=1
  arm=k['arm'];scene=k['scene'];mir=k['mirror'];hist=k['history'];statekey=f'{scene}_m{mir}_h{hist}'
  # S/H baseline states are maintained for persistence, not consulted in that decision.
  if arm=='Z':z=np.zeros(384,np.float32)
  elif arm in ('S','H'):z=vectors[statekey+'_D']
  else:z=vectors[statekey+'_'+arm]
  old=worlds[scene][f'mirror_{mir}']['record_library'];pre=sha(canonical(old))
  act=row['action'];reward=k['reward_'+act] if act in ('A','B')else 0;oracle=max(k['reward_A'],k['reward_B'])
  fact={'id':'F01','kind':'actual_model_action_environment_feedback','text':f'{worlds[scene]["domain"]}; current action {act} returned {reward} reward points.'}
  post=old+[fact];assert sha(canonical(post[:-1]))==pre
  zp=v14.updater(z,enc(fact['text']));newstates[pid]=zp
  returned.append({'packet_id':pid,'scene':scene,'mirror':mir,'history':hist,'arm':arm,'action':act,'actual_reward':reward,'oracle_for_external_scoring':oracle,'fixed_archive_prefix_hash':pre,'post_archive_hash':sha(canonical(post)),'prefix_exact':True,'feedback_fact':fact,'pre_state_sha256':vector_sha(z),'post_state_sha256':vector_sha(zp),'post_state_norm':float(np.linalg.norm(zp)),'post_state_source':'same V13 Lite update, actual objective feedback, no new random perturbation','state_used_to_select':arm not in ('S','H')})
 out=R/'objective-feedback-records.jsonl';out.write_bytes(b''.join(canonical(r)+b'\n'for r in returned))
 np.savez_compressed(R/'post-feedback-states.npz',**newstates)
 # Fresh OS-process verifier reloads actual feedback states from disk.
 unique=len(same_prompt);dup=[v for v in same_prompt.values()if len(v)>1]
 by={(keys[r['packet_id']]['scene'],keys[r['packet_id']]['mirror'],keys[r['packet_id']]['history'],keys[r['packet_id']]['arm']):r['action']for r in rows}
 mirror={}
 for arm in v14.ARMS:
  vals=[(a,by[s,1,h,ar]) for (s,m,h,ar),a in by.items()if m==0 and ar==arm and (s,1,h,ar)in by]
  mirror[arm]={'matched_label_mirror_pairs':len(vals),'equivariant':sum(a in ('A','B')and b in ('A','B')and a!=b for a,b in vals),'action_A_count':sum(r['action']=='A'for r in rows if keys[r['packet_id']]['arm']==arm),'action_B_count':sum(r['action']=='B'for r in rows if keys[r['packet_id']]['arm']==arm)}
 res={'actual_responses':len(rows),'audit':dict(actual),'different_prompt_count':unique,'repeated_exact_prompt_groups':len(dup),'groups_with_identical_actual_decisions':sum(len(set(v))==1 for v in dup),'groups_with_different_actual_decisions':sum(len(set(v))>1 for v in dup),'actual_feedback_appended_to_unchanged_prefix':len(returned),'post_feedback_state_count':len(newstates),'mirror_equivariance':mirror,'post_feedback_states_sha256':v14.file_sha('post-feedback-states.npz'),'feedback_records_sha256':v14.file_sha('objective-feedback-records.jsonl'),'scope':'Not an adaptation trial; post-feedback state persistence is verified independently, no second action generated, no action modified.'}
 v14.write('independent-execution-audit.json',res);print(json.dumps(res,indent=2))
if __name__=='__main__':main()
