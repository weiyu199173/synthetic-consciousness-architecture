from pathlib import Path
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).parent;r=json.load(open(R/'v11-results.json'));p=r['primary'];ls=r['learned_summary'];u=json.load(open(R/'v11-budget-union-diagnostic.json'))
rows=[]
for mode,v in p.items():
 for ty,s in v['summary'].items():rows.append({'mode':mode,'type':ty,'profile_count':1,'n':s['n'],'full_at5':s['full_at5'],'full_at10':s['full_at10'],'coverage_at5':s['slot_coverage_at5'],'coverage_at10':s['slot_coverage_at10'],'MRR':s['mean_slot_rr'],'elapsed_sec_per_profile':v['elapsed_sec']})
for mode,v in ls.items():
 for ty,s in v['summary'].items():rows.append({'mode':mode,'type':ty,'profile_count':v['profile_count'],'n':s['n'],'full_at5':s['full_at5'],'full_at10':s['full_at10'],'coverage_at5':s['slot_coverage_at5'],'coverage_at10':s['slot_coverage_at10'],'MRR':s['mean_slot_rr'],'elapsed_sec_per_profile':v['mean_seconds_per_profile']})
with open(R/'v11-summary.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
keys=['flat_query_only','flat_joint','flat_mean','static_graph','fixed_sca_original','hybrid_fixed_sca_original','fixed_sca_scaled','learned_sca_reset','learned_sca_hybrid']
labels=['Query only','Joint flat','Mean flat','Static graph','Fixed SCA','Fixed+flat','Scaled SCA','Learned SCA','Learned+flat']
summ=[(p[k]['summary'] if k in p else ls[k]['summary']) for k in keys]
fig,ax=plt.subplots(figsize=(13,5.5),layout='constrained');x=np.arange(len(keys));ax.bar(x-.19,[v['fact']['full_at10']*100 for v in summ],.38,label='Contextual fact evidence',color='#507CA8');ax.bar(x+.19,[v['bridge']['full_at10']*100 for v in summ],.38,label='Both bridge evidence slots',color='#D19B4E');ax.set_ylim(0,110);ax.set_ylabel('Complete evidence @10 (%)');ax.set_xticks(x,labels,rotation=20);ax.legend();ax.set_title('V11 | Held-out evidence-retrieval pilot');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);fig.savefig(R/'v11-utility-observations.png',dpi=150)
if (R/'v11-episodic-utility.json').exists():
 d=json.load(open(R/'v11-episodic-utility.json'))['summary'];keys=list(d);labs=['Raw cosine','Prototype cosine','Prototype+weight','SCA fixed','Learned SCA reset','Raw+SCA','Learned SCA warm'];x=np.arange(len(keys))
 fig,ax=plt.subplots(figsize=(12,4.5),layout='constrained');ax.bar(x-.18,[100*d[k]['top1']/d[k]['available'] for k in keys],.36,label='Top-1',color='#507CA8');ax.bar(x+.18,[100*d[k]['top5']/d[k]['available'] for k in keys],.36,label='Top-5',color='#64A99B');ax.set_xticks(x,labs,rotation=20);ax.set_ylim(0,110);ax.set_ylabel('Correct recorded observation (%)');ax.set_title('Episodic paraphrase recall | same available evidence');ax.legend();ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);fig.savefig(R/'v11-episodic-observations.png',dpi=150)
