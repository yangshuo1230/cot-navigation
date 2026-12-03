"""Two final figures and report from verified frozen PATH statistics."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
DATA={s:json.loads((HERE/f'{s}.json').read_text()) for s in ('simple','hard')}

fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained',sharey=True)
for ax,(setting,d) in zip(axes,DATA.items()):
    rows=d['behavior']['by_hops'];h=[r['hops'] for r in rows]
    for key,label,color,marker in [('answer_accuracy','Final answer correct','#2675b9','o'),
                                   ('legal_goal_rate','Whole path legal + ends at goal','#d87929','s'),
                                   ('random_goal_probability','Uniform-successor random walk','#888888','.')]:
        values=np.array([r[key] for r in rows])*100
        ax.plot(h,values,marker=marker,color=color,lw=1.8,ms=5,label=label)
    ax.set_title(('Simple' if setting=='simple' else 'Hard')+f" fixed DAG / N100, M{d['manifest']['n_edges']}")
    ax.set_xticks(h,[f"{r['hops']}\nn={r['n']}" for r in rows],fontsize=8)
    ax.set_xlabel('Shortest directed query distance (hops) / test query count')
    ax.set_ylim(0,106);ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='center right',fontsize=8)
axes[0].set_ylabel('Success rate (%)')
fig.suptitle('__COT_PRIVATE_TEXT_00000__',fontsize=12)
fig.savefig(HERE/'path_accuracy_by_hops.png',dpi=200);fig.savefig(HERE/'path_accuracy_by_hops.pdf');plt.close(fig)

ticks=['E']+[f'{i}{kind}' for i in range(1,7) for kind in ('A','F')]
fig,axes=plt.subplots(2,2,figsize=(12,7.2),layout='constrained',sharex=True,sharey=True)
for col,(setting,d) in enumerate(DATA.items()):
    p=d['probabilities']['mixed_all'];first=d['probabilities']['mixed_first_step']
    top,bottom=axes[:,col]
    for key,label,color in [('successor_full_vocab','All true successors','#2675b9'),('useful_full_vocab','Goal-reaching successors','#d87929')]:
        top.plot(range(13),np.array(p[key])*100,'o-',ms=4,lw=1.8,color=color,label=label)
    top.set_title(('Simple' if setting=='simple' else 'Hard')+f" / {p['decisions']} mixed decisions, {p['queries']} queries",fontsize=11)
    top.set_ylabel('Full-vocabulary probability mass (%)')
    top.legend(loc='lower right',fontsize=8)
    bottom.plot(range(13),np.array(p['useful_given_successor'])*100,'o-',ms=4,lw=1.8,color='#d87929',label='P(useful | true successor): all prefixes')
    bottom.plot(range(13),np.array(first['useful_given_successor'])*100,'s--',ms=3.5,lw=1.4,color='#31915c',label=f"First step only (n={first['queries']})")
    bottom.axhline(100*p['uniform_useful'],color='#888888',ls=':',lw=1.5,label='Uniform-successor baseline: all prefixes')
    bottom.axhline(100*first['uniform_useful'],color='#31915c',ls=':',lw=1,alpha=.65,label='Uniform baseline: first step')
    bottom.set_ylabel('Useful probability within successors (%)')
    bottom.set_xlabel('A: after attention residual; F: after FFN residual')
    bottom.legend(loc='lower right',fontsize=7)
for ax in axes.flat:
    ax.set_xticks(range(13),ticks,fontsize=8);ax.set_ylim(-3,106)
    ax.grid(axis='y',alpha=.18);ax.spines[['top','right']].set_visible(False)
    for boundary in np.arange(2.5,12.5,2):ax.axvline(boundary,color='gray',ls=':',lw=.6,alpha=.4)
fig.suptitle('__COT_PRIVATE_TEXT_00001__',fontsize=12)
fig.savefig(HERE/'path_useful_probability_layers.png',dpi=200);fig.savefig(HERE/'path_useful_probability_layers.pdf');plt.close(fig)

lines=['__COT_PRIVATE_TEXT_00002__','',
    '__COT_PRIVATE_TEXT_00003__','',
    '__COT_PRIVATE_TEXT_00004__',
    '__COT_PRIVATE_TEXT_00005__',
    '__COT_PRIVATE_TEXT_00006__',
    '__COT_PRIVATE_TEXT_00007__',
    '__COT_PRIVATE_TEXT_00008__',
    '__COT_PRIVATE_TEXT_00009__',
    '__COT_PRIVATE_TEXT_00010__','',
    '__COT_PRIVATE_TEXT_00011__','',
    '__COT_PRIVATE_TEXT_00012__','|---|---:|---:|---:|---:|---:|']
for setting,d in DATA.items():
    for r in d['behavior']['by_hops']:
        lines.append('__COT_PRIVATE_TEXT_00013__')
    n=d['behavior']['negative'];pos=d['behavior']['positive']
    lines.append('__COT_PRIVATE_TEXT_00014__')
lines+=['','__COT_PRIVATE_TEXT_00015__','',
    '__COT_PRIVATE_TEXT_00016__','',
    '__COT_PRIVATE_TEXT_00017__','|---|---|---:|---:|---:|']
for setting,d in DATA.items():
    p=d['probabilities']['mixed_all']
    for i,name in enumerate(d['layers']):
        lines.append(f"|{setting}|{name}|"+'|'.join(f'{100*p[key][i]:.1f}%' for key in ('successor_full_vocab','useful_full_vocab','useful_given_successor'))+'|')
lines+=['','__COT_PRIVATE_TEXT_00018__','',
    '__COT_PRIVATE_TEXT_00019__', '',
    '__COT_PRIVATE_TEXT_00020__','',
    '__COT_PRIVATE_TEXT_00021__','']
for setting,d in DATA.items():lines.append('__COT_PRIVATE_TEXT_00022__')
lines+=['','__COT_PRIVATE_TEXT_00023__','']
(HERE/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
print(HERE/'REPORT.md')
