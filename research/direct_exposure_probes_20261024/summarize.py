"""Summarize paired graph/init results and produce one exposure comparison figure."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
ARMS=('R0','R2','R3');TASKS=('ancestors','successors','descendants')
COLORS={'R0':'#2878b5','R2':'#da8b28','R3':'#31915c'}
TITLES=dict(ancestors='all ancestors',successors='direct successors',descendants='reachable descendants')
data={}
for graph in range(3):
    for seed in range(2):
        for arm in ARMS:
            data[graph,seed,arm]=json.loads((HERE/f'g{graph}_s{seed}_{arm}.json').read_text())

def one_model(result,role,task,panel='base_final',metric='auc',random=False):
    entries=result['roles'][role][task]
    curves=[]
    for entry in entries:
        values=entry['panels'][panel]
        if random:
            curves.extend([[values['random'][str(rs)][l][metric] for l in range(7)] for rs in (201,303,407)])
        else:curves.append([values['actual'][l][metric] for l in range(7)])
    return np.nanmean(np.array(curves,dtype=float),axis=0)

def graphs(arm,role,task,panel='base_final',metric='auc',random=False):
    return np.array([np.mean([one_model(data[g,s,arm],role,task,panel,metric,random) for s in range(2)],axis=0) for g in range(3)])

fig,axes=plt.subplots(2,3,figsize=(12.5,6.6),layout='constrained',sharex=True,sharey=True)
for row,role in enumerate(('source','target')):
    for col,task in enumerate(TASKS):
        ax=axes[row,col]
        random=[]
        for arm in ARMS:
            values=graphs(arm,role,task);mean=values.mean(0);sd=values.std(0)
            ax.plot(range(7),mean,'o-',ms=4,color=COLORS[arm],label=arm)
            ax.fill_between(range(7),mean-sd,mean+sd,color=COLORS[arm],alpha=.13)
            random.append(graphs(arm,role,task,random=True))
        ax.plot(range(7),np.mean(random,axis=(0,1)),':',color='gray',label='Random node identity')
        ax.axhline(.5,ls='--',lw=.8,color='black',alpha=.45)
        ax.set_title(role+' state / '+TITLES[task],fontsize=11)
        ax.set_xticks(range(7),['E']+[f'L{i}' for i in range(1,7)]);ax.set_ylim(.35,1.025)
        ax.grid(alpha=.16);ax.spines[['top','right']].set_visible(False)
        if col==0:ax.set_ylabel('Held-out-node AUROC')
        if row==1:ax.set_xlabel('Residual after transformer block')
axes[0,0].legend(fontsize=8,loc='lower right')
fig.suptitle('__COT_PRIVATE_TEXT_00000__',fontsize=12)
fig.savefig(HERE/'direct_exposure.png',dpi=200)
fig.savefig(HERE/'direct_exposure.pdf');plt.close(fig)

summary={'arms':{},'models':[]}
for arm in ARMS:
    entry={}
    for role in ('source','target'):
        entry[role]={}
        for task in ('predecessors','successors','ancestors','descendants'):
            entry[role][task]={}
            for panel in ('base_final','core_final'):
                real=graphs(arm,role,task,panel);random=graphs(arm,role,task,panel,random=True)
                entry[role][task][panel]=dict(actual_mean=real.mean(0).tolist(),actual_graph_sd=real.std(0).tolist(),
                    random_mean=random.mean(0).tolist(),graph_means=real.tolist())
    ba=np.array([[data[g,s,arm]['manifest']['official_final']['balanced_accuracy'] for s in range(2)] for g in range(3)])
    entry['official_core_BA']=dict(mean=float(ba.mean()),graph_sd=float(ba.mean(1).std()),per_graph=ba.mean(1).tolist())
    summary['arms'][arm]=entry
for key,result in data.items():
    m=result['manifest'];assert m['CPU_GPU_max_logit_error']<1e-3
    summary['models'].append(dict(graph=key[0],init=key[1],arm=key[2],job=m['job'],
        checkpoint_sha256=m['checkpoint_sha256'],official_core_BA=m['official_final']['balanced_accuracy'],
        FP32_agreement=m['FP32_vs_official_prediction_agreement']))
(HERE/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))

lines=['__COT_PRIVATE_TEXT_00001__','',
    '__COT_PRIVATE_TEXT_00002__','',
    '__COT_PRIVATE_TEXT_00003__','',
    '__COT_PRIVATE_TEXT_00004__',
    '__COT_PRIVATE_TEXT_00005__',
    '__COT_PRIVATE_TEXT_00006__',
    '__COT_PRIVATE_TEXT_00007__',
    '__COT_PRIVATE_TEXT_00008__',
    '__COT_PRIVATE_TEXT_00009__',
    '__COT_PRIVATE_TEXT_00010__',
    '__COT_PRIVATE_TEXT_00011__',
    '__COT_PRIVATE_TEXT_00012__',
    '__COT_PRIVATE_TEXT_00013__','',
    '__COT_PRIVATE_TEXT_00014__','',
    '__COT_PRIVATE_TEXT_00015__',
    '|---|---|---:|---:|---:|---|']
for role,task in [('target','ancestors'),('source','successors'),('source','descendants')]:
    for arm in ARMS:
        q=summary['arms'][arm][role][task]['base_final'];a=q['actual_mean'];sd=q['actual_graph_sd'];r=q['random_mean']
        lines.append('__COT_PRIVATE_TEXT_00016__'+' / '.join(f'{r[i]:.3f}' for i in (0,1,6))+'|')
lines+=['','__COT_PRIVATE_TEXT_00017__','',
    '__COT_PRIVATE_TEXT_00018__','',
    '__COT_PRIVATE_TEXT_00019__','|---|---:|---|---|']
for arm in ARMS:
    entry=summary['arms'][arm];ba=entry['official_core_BA']
    curves=[entry[r][t]['core_final']['actual_mean'] for r,t in [('target','ancestors'),('source','descendants')]]
    lines.append('__COT_PRIVATE_TEXT_00020__'+'|'.join(' / '.join(f'{v[i]:.3f}' for i in (0,1,6)) for v in curves)+'|')
lines+=['','__COT_PRIVATE_TEXT_00021__','',
    '__COT_PRIVATE_TEXT_00022__','']
for panel in ('base_final','core_final'):
    for role in ('source','target'):
        records=[v['panels'][panel]['actual'][0] for d in data.values() for v in d['roles'][role]['ancestors']]
        lines.append('__COT_PRIVATE_TEXT_00023__')
lines+=['','__COT_PRIVATE_TEXT_00024__','',
    '__COT_PRIVATE_TEXT_00025__','|---|---|---:|---:|']
for role,task in [('target','ancestors'),('source','successors'),('source','descendants')]:
    for arm in ARMS:
        f=graphs(arm,role,task,metric='f1')[:,1].mean();e=graphs(arm,role,task,metric='exact_set')[:,1].mean()
        lines.append(f'|{role}/{task}|{arm}|{f:.3f}|{e:.3f}|')
agreements=[r['manifest']['FP32_vs_official_prediction_agreement'] for r in data.values()]
lines+=['','__COT_PRIVATE_TEXT_00026__','',
    '__COT_PRIVATE_TEXT_00027__','',
    '__COT_PRIVATE_TEXT_00028__',
    '__COT_PRIVATE_TEXT_00029__','',
    '__COT_PRIVATE_TEXT_00030__','']
(HERE/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps({arm:summary['arms'][arm]['official_core_BA'] for arm in ARMS},indent=2))
