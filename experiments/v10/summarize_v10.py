from pathlib import Path
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).parent;d=json.loads((R/'v10-results.json').read_text());rate=json.loads((R/'v10-rate-control.json').read_text());scale=json.loads((R/'v10-scale-diagnostic.json').read_text());ctrl=json.loads((R/'v10-state-component-controls.json').read_text())
sources=list(d['results']);slabels=['Bernoulli','Thermal','Clustered'];modes=list(d['results'][sources[0]]);ml=['Fixed','Salience','Association','Prototype','Episodic'];cols=['#507CA8','#6BAA9A','#D19B4E']
rows=[]
for s,a in d['results'].items():
 for m,v in a.items():rows.append(dict(source=s,mode=m,**v['summary']))
with (R/'v10-summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
fig,axs=plt.subplots(2,2,figsize=(13,8),layout='constrained')
fig.suptitle('V10 | 512 semantic memories, separate dynamic mechanisms',fontsize=16,weight='bold')
x=np.arange(5);width=.25
for i,s in enumerate(sources):
 ss=[d['results'][s][m]['summary'] for m in modes]
 for ax,key,factor,title in [(axs[0,0],'quiet_mean',100,'Quiet time during stimulus window (%)'),(axs[0,1],'active_at_end',1,'Still active after 400 no-input ticks (of 12)'),(axs[1,0],'longest_max',1,'Longest contiguous active period (ticks)'),(axs[1,1],'heldout_group_top3_avg',1,'Independent query group top-3 (out of 24)')]:
  ax.bar(x+(i-1)*width,[a[key]*factor for a in ss],width,label=slabels[i],color=cols[i]);ax.set_xticks(x,ml,rotation=15);ax.set_title(title);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
axs[0,0].legend(loc='lower left',ncol=3,fontsize=8);axs[0,1].set_ylim(0,13);axs[1,1].set_ylim(0,27)
fig.savefig(R/'v10-primary-observations.png',dpi=150)
fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
keys=['192_original','512_original','512_scaled_inhibition'];x=np.arange(3)
for i,s in enumerate(sources):
 axs[0].bar(x+(i-1)*.25,[scale[s][k]['quiet_mean']*100 for k in keys],.25,color=cols[i],label=slabels[i])
axs[0].set_xticks(x,['192 original','512 original','512 scaled inhibition'],rotation=12);axs[0].set_title('Size diagnostic: quiet fraction (%)');axs[0].legend(fontsize=8)
rkeys=list(rate);axs[1].bar(rkeys,[rate[k]['summary']['active_at_end'] for k in rkeys],color='#C56560')
axs[1].set_ylim(0,13);axs[1].set_title('Prototype update-rate control');axs[1].set_xlabel('Update coefficient');axs[1].set_ylabel('Active after 400 no-input ticks (of 12)')
for a in axs:a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
fig.savefig(R/'v10-scale-rate.png',dpi=150)
if (R/'v10-pulse-replay.json').exists():
 p=json.loads((R/'v10-pulse-replay.json').read_text());cond=p['conditions'];labels=['Learned all','Raw all','Prototype only','Salience only','Prototype + salience']
 fig,axs=plt.subplots(1,2,figsize=(13,5),layout='constrained');x=np.arange(5)
 for i,s in enumerate(sources):
  rows=[p['results'][s][k]['summary'] for k in cond]
  for ax,key,title in [(axs[0],'activation_count','Any threshold crossing (of 48)'),(axs[1],'active_end_count','Still active after 600 ticks (of 48)')]:
   ax.bar(x+(i-1)*.25,[r[key] for r in rows],.25,label=slabels[i],color=cols[i]);ax.set_xticks(x,labels,rotation=17);ax.set_title(title);ax.set_ylim(0,52);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
 axs[0].legend(fontsize=9);fig.suptitle('One nonsemantic impulse, 36 learned states × 4 independent directions')
 fig.savefig(R/'v10-single-pulse.png',dpi=150)
