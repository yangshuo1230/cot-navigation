"""One key figure and report for relation-direction comparisons."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path.cwd()/'__COT_PRIVATE_TEXT_00000__'
TASKS=('predecessors','successors','ancestors','descendants')
NAMES=dict(predecessors='__COT_PRIVATE_TEXT_00001__',successors='__COT_PRIVATE_TEXT_00002__',ancestors='__COT_PRIVATE_TEXT_00003__',descendants='__COT_PRIVATE_TEXT_00004__')
def pct(x):return f'{100*x:.1f}%'
def stats(values):return '__COT_PRIVATE_TEXT_00005__'

def main():
    results={s:json.loads((OUT/f'{s}.json').read_text()) for s in ('simple','hard')}
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    lines=['__COT_PRIVATE_TEXT_00006__','',
        '__COT_PRIVATE_TEXT_00007__',
        '', '__COT_PRIVATE_TEXT_00008__','',
        '__COT_PRIVATE_TEXT_00009__',
        '', '__COT_PRIVATE_TEXT_00010__','|---|---:|---:|---:|---:|']
    for s,r in results.items():
        a=r['roles']['target']['successors']['original_head'];lines.append('__COT_PRIVATE_TEXT_00011__')
    lines+=['','__COT_PRIVATE_TEXT_00012__','',
        '__COT_PRIVATE_TEXT_00013__','|---|---:|---:|']
    for s,r in results.items():
        a=r['roles']['source']['successors']['original_head'];lines.append(f"| {s} | {pct(a[1]['all_other_nodes']['recall_at_true_k'])} | {pct(a[6]['all_other_nodes']['recall_at_true_k'])} |")
    lines+=['','__COT_PRIVATE_TEXT_00014__',
        '', '__COT_PRIVATE_TEXT_00015__','',
        '__COT_PRIVATE_TEXT_00016__',
        '', '__COT_PRIVATE_TEXT_00017__',
        '', '__COT_PRIVATE_TEXT_00018__','|---|---|---|---|---|---|']
    for s,r in results.items():
        for role in ('source','target'):
            for task in TASKS:
                items=r['roles'][role][task]['heldout']
                actual=[q['actual'][1]['direction_valid_candidates']['fixed_candidate_across_targets']['auc'] for q in items]
                control=[q['random'][str(seed)][1]['direction_valid_candidates']['fixed_candidate_across_targets']['auc'] for q in items for seed in (201,303,407)]
                counts=[q['actual'][1]['direction_valid_candidates']['fixed_candidate_across_targets']['n_candidates'] for q in items]
                lines.append('__COT_PRIVATE_TEXT_00019__')
                for q in items:
                    freq=q['frequency']['direction_valid_candidates']['fixed_candidate_across_targets']['auc']
                    assert freq is None or abs(freq-.5)<1e-9
    lines+=['','__COT_PRIVATE_TEXT_00020__',
        '', '__COT_PRIVATE_TEXT_00021__','',
        '__COT_PRIVATE_TEXT_00022__',
        '', '__COT_PRIVATE_TEXT_00023__',
        '', '__COT_PRIVATE_TEXT_00024__',
        '', '__COT_PRIVATE_TEXT_00025__','',
        '__COT_PRIVATE_TEXT_00026__',
        '', '__COT_PRIVATE_TEXT_00027__',
        '', '__COT_PRIVATE_TEXT_00028__']
    for col,(s,r) in enumerate(results.items()):
        ax=axes[0,col]
        for role,color in (('source','tab:blue'),('target','tab:orange')):
            scores=r['roles'][role]['successors']['original_head']
            ax.plot(range(7),[v['all_other_nodes']['recall_at_true_k'] for v in scores],'o-',color=color,label=role+' recall@degree')
            ax.plot(range(7),[v['full_vocab_relation_mass'] for v in scores],'--',color=color,label=role+' full-vocab mass')
        ax.set(title=s+': original output head / direct successors',xticks=range(7),xticklabels=r['layers'],ylim=(-.03,1.04),ylabel='Recall / probability mass')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
        ax=axes[1,col];actual=[];rand=[];err=[];rerr=[]
        for task in TASKS:
            items=r['roles']['target'][task]['heldout']
            a=[q['actual'][1]['direction_valid_candidates']['fixed_candidate_across_targets']['auc'] for q in items]
            z=[q['random'][str(seed)][1]['direction_valid_candidates']['fixed_candidate_across_targets']['auc'] for q in items for seed in (201,303,407)]
            actual.append(np.mean(a));err.append(np.std(a));rand.append(np.mean(z));rerr.append(np.std(z))
        xx=np.arange(4);ax.bar(xx-.18,actual,.36,yerr=err,label='Actual target L1',color='tab:orange')
        ax.bar(xx+.18,rand,.36,yerr=rerr,label='Random node identities',color='grey')
        ax.axhline(.5,ls=':',color='black');ax.set(title=s+': held-out focal-node probes',xticks=xx,xticklabels=['predecessors','successors','ancestors','descendants'],ylim=(0,1.08),ylabel='AUROC across held-out focal nodes')
        ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
    fig.savefig(OUT/'relation_orientation.png',dpi=180);plt.close(fig)
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines))

if __name__=='__main__':main()
