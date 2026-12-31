"""Experimental memory kernel: immutable evidence archive, explicit versioned dynamic state, two separate retrieval lanes.

No LLM/agent execution, no assertion of consciousness. Query vectors are supplied by a chosen encoder.
Raw retrieval is default; the experimental dynamic proposal is separately labelled, never overwrites evidence.
"""
from pathlib import Path
import sqlite3,json,hashlib
import numpy as np
def digest(data):return hashlib.sha256(data).hexdigest()
class MemoryArchive:
 def __init__(self,path,dimension=384):
  self.db=sqlite3.connect(path);self.dim=dimension
  self.db.execute("PRAGMA journal_mode=WAL");self.db.execute("CREATE TABLE IF NOT EXISTS records (id INTEGER PRIMARY KEY, text TEXT NOT NULL, observed_tick INTEGER, kind TEXT NOT NULL, vector BLOB NOT NULL, fingerprint TEXT NOT NULL)")
  self.db.commit()
 def close(self):self.db.close()
 def add(self,i,text,vector,kind='observation',observed_tick=None):
  v=np.asarray(vector,np.float32);assert v.shape==(self.dim,) and np.isfinite(v).all();b=v.tobytes();meta=json.dumps([i,text,observed_tick,kind],ensure_ascii=False,separators=(',',':')).encode();h=digest(meta+b)
  old=self.db.execute("SELECT fingerprint FROM records WHERE id=?",(i,)).fetchone()
  if old is not None:
   if old[0]!=h:raise ValueError('Existing immutable record conflicts; use a new record ID.')
   return False
  self.db.execute("INSERT INTO records VALUES (?,?,?,?,?,?)",(i,text,observed_tick,kind,b,h));self.db.commit();return True
 def records(self):
  rows=self.db.execute("SELECT id,text,observed_tick,kind,vector,fingerprint FROM records ORDER BY id").fetchall()
  out=[]
  for i,t,tick,k,b,h in rows:
   assert digest(json.dumps([i,t,tick,k],ensure_ascii=False,separators=(',',':')).encode()+b)==h
   out.append({'id':i,'text':t,'observed_tick':tick,'kind':k,'vector':np.frombuffer(b,np.float32).copy(),'hash':h})
  return out
 def fingerprint(self):return digest(''.join(x['hash'] for x in self.records()).encode())
 def query(self,vector,k=5):
  rows=self.records();v=np.asarray(vector,np.float32);assert v.shape==(self.dim,)
  mat=np.array([r['vector'] for r in rows],np.float32);scores=(mat@v)/np.maximum(1e-9,np.linalg.norm(mat,axis=1)*np.linalg.norm(v));idx=np.argsort(-scores,kind='stable')[:k]
  return [dict(id=rows[i]['id'],text=rows[i]['text'],source_hash=rows[i]['hash'],score=float(scores[i]),lane='raw_evidence') for i in idx]
 def save_state(self,path,**state):
  # State may include inactive slots; the archive must correspond exactly to enabled indices.
  en=np.asarray(state['enabled'],bool);ids=np.flatnonzero(en);assert ids.tolist()==[r['id'] for r in self.records()]
  np.savez_compressed(path,archive_fingerprint=np.array(self.fingerprint()),**state)
  return digest(Path(path).read_bytes())
 def load_state(self,path,sha256):
  b=Path(path).read_bytes()
  if digest(b)!=sha256:raise ValueError('State checksum failed')
  with np.load(path,allow_pickle=False) as q:
   if str(q['archive_fingerprint'])!=self.fingerprint():raise ValueError('Snapshot is bound to a different evidence archive')
   out={k:q[k].copy() for k in q.files if k!='archive_fingerprint'}
  assert np.flatnonzero(out['enabled']).tolist()==[r['id'] for r in self.records()]
  return out
 def associative_candidates(self,vector,state,k=5):
  # Candidate lane is the learned prototype / salience diagnostic, not certified answers.
  rows={r['id']:r for r in self.records()};en=state['enabled'];P=state['Pmem'];w=state['w'];eff=np.clip(w/w[en].mean(),.5,2.)
  v=np.asarray(vector,np.float32);s=(P@v)*eff;s[~en]=-np.inf;idx=np.argsort(-s,kind='stable')[:min(k,len(rows))]
  return [dict(id=int(i),text=rows[int(i)]['text'],source_hash=rows[int(i)]['hash'],score=float(s[i]),lane='experimental_association') for i in idx]
