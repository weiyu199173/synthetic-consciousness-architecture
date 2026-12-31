import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).parent;d=json.loads((R/'v9-results.json').read_text());diag=json.loads((R/'v9-selected-episode-diagnostics.json').read_text())
names=d['source_names'];labels=['Bernoulli','Poisson','Thermal threshold','Clustered']
cols=['#507CA8','#64A99B','#DAA149','#C76560']
rows=[]
for cohort in ('natural','matched_budget'):
 for name in names:
  q=d[cohort][name]
  for mode,m in q['modes'].items():rows.append(dict(cohort=cohort,source=name,mode=mode,**q['source_summary'],**m['summary']))
with (R/'v9-summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
b=d['matched_budget'];q=[b[n]['modes']['simultaneous']['summary'] for n in names];s=[b[n]['source_summary'] for n in names]
base=np.array([r['quiet_fraction'] for r in b[names[0]]['modes']['simultaneous']['rows']])
cluster=np.array([r['quiet_fraction'] for r in b[names[-1]]['modes']['simultaneous']['rows']]);dif=cluster-base
rng=np.random.default_rng(39001);dist=dif[rng.integers(0,len(dif),size=(10000,len(dif)))].mean(1)
ci=np.quantile(dist,[.025,.975]);stats={'matched_budget_cluster_minus_bernoulli_quiet_mean_pp':float(dif.mean()*100),'paired_bootstrap_95_interval_pp':(ci*100).tolist(),'seed_count':len(dif),'bootstrap_resamples':10000,'posthoc':True}
(R/'v9-paired-diagnostic.json').write_text(json.dumps(stats,indent=2))
print(stats)
fig,axs=plt.subplots(2,2,figsize=(13,8),layout='constrained');fig.suptitle('V9 | Same budget: 75 spontaneous events + synchronous external inputs',fontsize=16,weight='bold')
metrics=[([z['nearby_gap_le5_fraction']*100 for z in s],'Event intervals ≤ 5 ticks (%)'),([z['quiet_mean']*100 for z in q],'Quiet time (%)'),([z['episode_median'] for z in q],'Median active episode (ticks)'),([z['longest_max'] for z in q],'Longest observed episode (ticks)')]
for ax,(v,title) in zip(axs.flat,metrics):
 bars=ax.bar(labels,v,color=cols,width=.66);ax.set_title(title);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.bar_label(bars,labels=[f'{x:.1f}' for x in v],padding=3);ax.set_ylim(0,max(v)*1.17);ax.tick_params(axis='x',labelrotation=9)
fig.savefig(R/'v9-matched-budget.png',dpi=160)
fig,ax=plt.subplots(figsize=(13,5),layout='constrained');ax.set_title('Selected longest episodes: original versus no subsequent input after onset')
natural=[x for x in diag if x['cohort']=='natural' and x['mode']=='simultaneous'];matched=[x for x in diag if x['cohort']=='matched_budget']
x=np.arange(8);v=natural+matched;ax.bar(x-.2,[r['duration'] for r in v],.4,label='Observed duration',color='#587EA8');ax.bar(x+.2,[r['counterfactual_no_new_input_consecutive_ticks'] for r in v],.4,label='After removing all subsequent input',color='#D3984D');ax.set_xticks(x,[f'{z}\n{"natural" if i<4 else "matched"}' for i,z in enumerate(labels*2)],rotation=10);ax.legend();ax.set_ylabel('Contiguous active ticks');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
for i,r in enumerate(v):ax.text(i-.2,r['duration']+3,f'{r["event_count_after_onset"]} later events',rotation=40,ha='center',fontsize=8)
fig.savefig(R/'v9-input-removal.png',dpi=160)
