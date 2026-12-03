"""Compact final report and two key figures for successor causal tests."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path.cwd()/'__COT_PRIVATE_TEXT_00000__'
SEEDS=(201,303,407)
def pct(x):return 'NA' if x is None else f'{100*x:.1f}%'
def mean_sd(v):return '__COT_PRIVATE_TEXT_00001__'
def probe_rows(r,role,method,rank,split='test'):
    return [v['result'] for v in r['roles'][role]['curves'] if v['split']==split and v['method']==method and v['rank']==rank]
def native_rows(r,role,method):return [v for v in r['roles'][role]['curves'] if v['method']==method]
def pmean(rows,group='all_four_correct'):return np.mean([v[group]['counterfactual_accuracy'] for v in rows])

def main():
    probe={s:json.loads((OUT/f'{s}.json').read_text()) for s in ('simple','hard')}
    native={s:json.loads((OUT/f'{s}_native.json').read_text()) for s in probe}
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    methods=[('no_op','none'),('probe_rank64','probe64'),('native_successor_union','native succ.'),
        ('random_sphere_equal_norm','random'),('unrelated_output_nodes_equal_norm','other nodes'),('full_swap','full swap')]
    aligned='different_nonempty_new_successors'
    for col,s in enumerate(probe):
        for row,role in enumerate(('target','source')):
            ax=axes[row,col];acc=[];recall=[];ae=[];re=[]
            for method,_ in methods:
                rows=native_rows(native[s],role,method)
                aa=[v[aligned]['counterfactual_accuracy'] for v in rows]
                rr=[v[aligned]['native_head_new_successors']['recall_at_true_k'] for v in rows]
                acc.append(np.mean(aa));ae.append(np.std(aa));recall.append(np.mean(rr));re.append(np.std(rr))
            xx=np.arange(len(methods));ax.bar(xx-.18,recall,.36,yerr=re,label='Original head: new-successor recall',color='tab:blue')
            ax.bar(xx+.18,acc,.36,yerr=ae,label='Counterfactual answer success',color='tab:orange')
            n=native_rows(native[s],role,'no_op')[0][aligned]['n']
            ax.set(title=f'{s}: {role} L1, changed/nonempty successors, n={n}',xticks=xx,xticklabels=[label for _,label in methods],ylim=(0,1.08),ylabel='Recall / answer rate')
            ax.grid(axis='y',alpha=.2);ax.tick_params(axis='x',labelsize=9);ax.legend(fontsize=7)
    fig.savefig(OUT/'native_successor_effects.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained');ranks=probe['simple']['ranks']
    for col,s in enumerate(probe):
        for row,role in enumerate(('target','source')):
            ax=axes[row,col]
            for method,label,color in [('successor','Successor probe directions','tab:blue'),('successor_complement','Complement','tab:orange'),('random_equal_norm','Equal-norm random','grey')]:
                vals=[];errors=[]
                for rank in ranks:
                    scores=[v['all_four_correct']['counterfactual_accuracy'] for v in probe_rows(probe[s],role,method,rank)]
                    vals.append(np.mean(scores));errors.append(np.std(scores))
                ax.errorbar(range(len(ranks)),vals,yerr=errors,marker='o',color=color,label=label)
            ax.set(title=f'{s}: {role} L1 diagnostic-probe subspaces',xticks=range(len(ranks)),xticklabels=ranks,ylim=(-.04,1.05),xlabel='Rank',ylabel='Counterfactual answer success')
            ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(OUT/'probe_rank_profile.png',dpi=180);plt.close(fig)
    lines=['__COT_PRIVATE_TEXT_00002__','',
        '__COT_PRIVATE_TEXT_00003__',
        '', '__COT_PRIVATE_TEXT_00004__','',
        '__COT_PRIVATE_TEXT_00005__',
        '', '__COT_PRIVATE_TEXT_00006__',
        '', '__COT_PRIVATE_TEXT_00007__','|---|---:|---:|']
    for s,r in probe.items():lines.append(f"| {s} | {pct(pmean(probe_rows(r,'target','full_swap',0)))} | {pct(pmean(probe_rows(r,'source','full_swap',0)))} |")
    lines+=['',
        '__COT_PRIVATE_TEXT_00008__',
        '', '__COT_PRIVATE_TEXT_00009__','',
        '__COT_PRIVATE_TEXT_00010__',
        '', '__COT_PRIVATE_TEXT_00011__',
        '', '__COT_PRIVATE_TEXT_00012__','',
        '__COT_PRIVATE_TEXT_00013__','|---|---|---:|---:|---:|']
    for s,r in probe.items():
        for role in ('target','source'):
            p=probe_rows(r,role,'successor',64)[0]['all_four_correct'];h=native_rows(native[s],role,'probe_rank64')[0]['all_four_correct']['native_head_new_successors']
            lines.append('__COT_PRIVATE_TEXT_00014__')
    lines+=['',
        '__COT_PRIVATE_TEXT_00015__',
        '', '__COT_PRIVATE_TEXT_00016__','',
        '__COT_PRIVATE_TEXT_00017__',
        '', '__COT_PRIVATE_TEXT_00018__',
        '', '__COT_PRIVATE_TEXT_00019__','',
        '__COT_PRIVATE_TEXT_00020__','|---|---|---:|---|---|']
    for s,r in native.items():
        for role in ('target','source'):
            actual=native_rows(r,role,'native_successor_union')[0]['all_four_correct']['counterfactual_accuracy']
            rand=[z['all_four_correct']['counterfactual_accuracy'] for z in native_rows(r,role,'random_sphere_equal_norm')]
            other=[z['all_four_correct']['counterfactual_accuracy'] for z in native_rows(r,role,'unrelated_output_nodes_equal_norm')]
            lines.append(f"| {s} | {role} | {pct(actual)} | {mean_sd(rand)} | {mean_sd(other)} |")
    lines+=['','__COT_PRIVATE_TEXT_00021__','',
        '__COT_PRIVATE_TEXT_00022__','|---|---|---:|---|---:|---:|']
    for s,r in native.items():
        for role in ('target','source'):
            orig=native_rows(r,role,'no_op')[0][aligned];edit=native_rows(r,role,'native_successor_union')[0][aligned];full=native_rows(r,role,'full_swap')[0][aligned]
            lines.append('__COT_PRIVATE_TEXT_00023__')
    lines+=['',
        '__COT_PRIVATE_TEXT_00024__',
        '', '__COT_PRIVATE_TEXT_00025__','',
        '__COT_PRIVATE_TEXT_00026__','|---|---|---:|---:|']
    for s,r in native.items():
        for role in ('target','source'):
            z=native_rows(r,role,'native_successor_union')[0]['all_four_correct']
            lines.append(f"| {s} | {role} | {pct(z['original_identity_retained'])} | {pct(z['donor_identity_adopted'])} |")
    lines+=['',
        '__COT_PRIVATE_TEXT_00027__',
        '', '__COT_PRIVATE_TEXT_00028__','',
        '__COT_PRIVATE_TEXT_00029__','']
    for s,r in probe.items():
        e=next(z for z in r['examples'] if z.get('type')=='identical_successor_sets_different_reach')
        lines.append('__COT_PRIVATE_TEXT_00030__')
    lines+=['','__COT_PRIVATE_TEXT_00031__','']
    for s,r in native.items():
        for role in ('target','source'):
            z=native_rows(r,role,'native_successor_union')[0]['strong_native_head_change']
            lines.append('__COT_PRIVATE_TEXT_00032__')
            ex=r['roles'][role]['examples']
            neg=next((e for e in ex if e['edited_answer']==e['original_label']),None)
            if neg:
                lines.append('__COT_PRIVATE_TEXT_00033__')
    lines+=['',
        '__COT_PRIVATE_TEXT_00034__',
        '', '__COT_PRIVATE_TEXT_00035__',
        '', '__COT_PRIVATE_TEXT_00036__']
    for s,r in native.items():
        for role,z in r['roles'].items():assert z['norm_and_moment_checks_passed']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines))

if __name__=='__main__':main()
