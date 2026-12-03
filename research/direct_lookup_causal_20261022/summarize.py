"""Two key figures and a self-contained, qualified experiment report."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path.cwd()/'research/direct_lookup_causal_20261022'

def pct(x):return 'NA' if x is None else f'{100*x:.1f}%'
def ms(values):return '__COT_PRIVATE_TEXT_00000__'
def percent_ms(values):return '__COT_PRIVATE_TEXT_00001__'
def get(r,method,l,rank=None,group='all_four_correct',split='test'):
    rows=r['causal']['curves'] if 'causal' in r else r['curves']
    z=next(z for z in rows if z['split']==split and z['method']==method and z['layer']==l and (rank is None or z.get('rank')==rank))
    return z['result'][group]['counterfactual_accuracy']
def follow_stat(f,method,l,group='all_four_correct'):
    return next(z['result'][group] for z in f['curves'] if z['split']=='test' and z['method']==method and z['layer']==l)
def ancestor(r,role,l):
    return [v['features']['target_and_separator'][role*7+l]['earlier_topological_nodes']['fixed_candidate_across_targets']['auc'] for v in r['readouts']['ancestor_target_heldout']]

def main():
    results={s:json.loads((HERE/f'{s}.json').read_text()) for s in ('simple','hard')}
    follow={s:json.loads((HERE/f'{s}_followup.json').read_text()) for s in results}
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ax,(s,r) in zip(axes,results.items()):
        f=follow[s]
        for method,label,color in [('same_source_other_target_residual','b: same source, new target','tab:blue'),('same_target_other_source','c: new source, same target','tab:orange'),('full_target','d: new source AND target','tab:green')]:
            data=f if method.startswith('same_source') else r
            ax.plot(range(7),[get(data,method,l) for l in range(7)],'o-',color=color,label=label)
        ax.set(title=s,xticks=range(7),xticklabels=['E']+[f'L{i}' for i in range(1,7)],ylim=(-.04,1.05),ylabel='Counterfactual answer success',xlabel='Replaced target residual after layer')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(HERE/'causal_target_states.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained');ranks=[1,2,4,8,16,32,64]
    for col,(s,r) in enumerate(results.items()):
        for method,label,color in [('ancestor_subspace','Ancestor readout directions','tab:blue'),('ancestor_complement','Remaining directions','tab:orange'),('random_equal_norm','Equal-norm random directions','tab:green')]:
            axes[0,col].plot(range(len(ranks)),[get(r,method,1,k) for k in ranks],'o-',label=label,color=color)
            values=[next(z for z in r['causal']['curves'] if z['split']=='test' and z['method']==method and z['layer']==1 and z['rank']==k)['result']['ancestor_reader_desired_score_shift'] for k in ranks]
            axes[1,col].plot(range(len(ranks)),values,'o-',label=label,color=color)
        axes[0,col].set(title=s+': target L1 intervention',ylabel='Counterfactual answer success',ylim=(-.04,1.05))
        axes[1,col].set(ylabel='Desired ancestor score shift (NOT probability)',xlabel='Subspace rank')
        for row in (0,1):
            axes[row,col].set(xticks=range(len(ranks)),xticklabels=ranks);axes[row,col].grid(alpha=.2)
        axes[0,col].legend(fontsize=8)
    fig.savefig(HERE/'ancestor_subspace.png',dpi=180);plt.close(fig)
    lines=['__COT_PRIVATE_TEXT_00002__','',
        '__COT_PRIVATE_TEXT_00003__',
        '', '__COT_PRIVATE_TEXT_00004__','',
        '__COT_PRIVATE_TEXT_00005__',
        '', '__COT_PRIVATE_TEXT_00006__','|---|---:|---:|---:|']
    for s,r in results.items():lines.append('__COT_PRIVATE_TEXT_00007__')
    lines+=['','__COT_PRIVATE_TEXT_00008__','',
        '__COT_PRIVATE_TEXT_00009__',
        '', '__COT_PRIVATE_TEXT_00010__','|---|---|---|---|---|---|---|']
    for s,r in results.items():
        rnd=[v['features']['random_target_identity'][0]['earlier_topological_nodes']['fixed_candidate_across_targets']['auc'] for v in r['readouts']['ancestor_target_heldout']]
        vals=[ms(ancestor(r,0,l)) for l in (0,1,4)]+[ms(ancestor(r,1,l)) for l in (1,4)]+[ms(rnd)]
        lines.append('| '+s+' | '+' | '.join(vals)+' |')
    lines+=['','__COT_PRIVATE_TEXT_00011__','',
        '__COT_PRIVATE_TEXT_00012__','|---|---:|---:|---:|']
    for s,r in results.items():
        v=r['readouts']['successor_source_heldout'];lines.append('| '+s+' | '+' | '.join(pct(np.mean([z['layers'][l]['recall_at_true_k'] for z in v])) for l in (0,1,6))+' |')
    lines+=['','__COT_PRIVATE_TEXT_00013__',
        '', '__COT_PRIVATE_TEXT_00014__','',
        '__COT_PRIVATE_TEXT_00015__',
        '', '__COT_PRIVATE_TEXT_00016__',
        '', '__COT_PRIVATE_TEXT_00017__','|---|---:|---:|---:|---:|---:|']
    for s,r in results.items():
        p=r['causal']['panels']['test'];curve=next(z for z in r['causal']['curves'] if z['split']=='test' and z['method']=='full_target' and z['layer']==0)['result']
        lines.append('__COT_PRIVATE_TEXT_00018__')
    lines+=['','__COT_PRIVATE_TEXT_00019__',
        '', '__COT_PRIVATE_TEXT_00020__','',
        '__COT_PRIVATE_TEXT_00021__',
        '', '__COT_PRIVATE_TEXT_00022__','|---|---|---|---:|---:|']
    for method,label,goal,joint in [('same_source_other_target_residual','__COT_PRIVATE_TEXT_00023__','__COT_PRIVATE_TEXT_00024__','__COT_PRIVATE_TEXT_00025__'),('same_target_other_source','__COT_PRIVATE_TEXT_00026__','__COT_PRIVATE_TEXT_00027__','__COT_PRIVATE_TEXT_00028__'),('full_target','__COT_PRIVATE_TEXT_00029__','__COT_PRIVATE_TEXT_00030__','__COT_PRIVATE_TEXT_00031__')]:
        values=[get(follow[s] if method.startswith('same_source') else results[s],method,1) for s in results]
        lines.append('| '+label+' | '+goal+' | '+joint+' | '+' | '.join(pct(v) for v in values)+' |')
    lines+=['',
        '__COT_PRIVATE_TEXT_00032__',
        '', '__COT_PRIVATE_TEXT_00033__','',
        '__COT_PRIVATE_TEXT_00034__','|---|---|---|---|---|']
    for s,f in follow.items():
        vals=[]
        for role,l in [('target',1),('target',4),('separator',2),('separator',6)]:
            z=next(z for z in f['joint_answer_probes']['residual'] if z['role']==role and z['layer']==l)
            vals.append(pct(z['test']['balanced_accuracy'])+' / '+pct(z['square_all_four_accuracy_native_correct']))
        lines.append('| '+s+' | '+' | '.join(vals)+' |')
    lines+=['','__COT_PRIVATE_TEXT_00035__',
        '', '__COT_PRIVATE_TEXT_00036__','',
        '__COT_PRIVATE_TEXT_00037__','']
    for s,f in follow.items():
        attention=f['attention']['receivers'];target=np.array(attention['target']['raw_mass']);bar=np.array(attention['answer_separator']['raw_mass'])
        lines.append('__COT_PRIVATE_TEXT_00038__')
        for l in ([2] if s=='simple' else [2,5]):
            vals=[get(f,method,l) for method in ('same_source_other_target_edge','same_target_other_source_edge','other_source_other_target_edge')]
            lines.append('__COT_PRIVATE_TEXT_00039__')
    lines+=['','__COT_PRIVATE_TEXT_00040__','',
        '__COT_PRIVATE_TEXT_00041__',
        '', '__COT_PRIVATE_TEXT_00042__','',
        '__COT_PRIVATE_TEXT_00043__','|---|---:|---:|---:|---:|']
    for s,r in results.items():
        vals=[]
        for method in ('ancestor_subspace','ancestor_complement'):
            z=next(z for z in r['causal']['curves'] if z['split']=='test' and z['layer']==1 and z['rank']==32 and z['method']==method)['result']
            vals.extend([pct(z['all_four_correct']['counterfactual_accuracy']),f"{z['ancestor_reader_desired_score_shift']:+.3f}"])
        lines.append('| '+s+' | '+' | '.join(vals)+' |')
    lines+=['','__COT_PRIVATE_TEXT_00044__',
        '', '__COT_PRIVATE_TEXT_00045__','',
        '__COT_PRIVATE_TEXT_00046__','|---|---|---:|---|---|---:|']
    for s,r in results.items():
        sel=r['causal']['validation_selected'];z=next(z for z in sel['comparisons'] if z['method']=='ancestor_subspace')['result'];f=follow[s]
        rand=[z['result']['all_four_correct']['counterfactual_accuracy'] for z in f['replicated_norm_matched_controls'] if z['method']=='random']
        shuffle=[z['result']['all_four_correct']['counterfactual_accuracy'] for z in f['replicated_norm_matched_controls'] if z['method']=='shuffled_ancestors']
        lines.append('__COT_PRIVATE_TEXT_00047__')
    lines+=['','__COT_PRIVATE_TEXT_00048__',
        '', '__COT_PRIVATE_TEXT_00049__','',
        '__COT_PRIVATE_TEXT_00050__','|---|---|---:|---:|']
    for s,f in follow.items():
        z=f['exact_ancestor_readout_nullspace'];lines.append('__COT_PRIVATE_TEXT_00051__')
    lines+=['','__COT_PRIVATE_TEXT_00052__',
        '', '__COT_PRIVATE_TEXT_00053__','',
        '__COT_PRIVATE_TEXT_00054__',
        '__COT_PRIVATE_TEXT_00055__',
        '__COT_PRIVATE_TEXT_00056__',
        '__COT_PRIVATE_TEXT_00057__',
        '__COT_PRIVATE_TEXT_00058__',
        '__COT_PRIVATE_TEXT_00059__',
        '', '__COT_PRIVATE_TEXT_00060__',
        '', '__COT_PRIVATE_TEXT_00061__','',
        '__COT_PRIVATE_TEXT_00062__',
        '', '__COT_PRIVATE_TEXT_00063__']
    examples=HERE/'counterexamples.json'
    if examples.exists():
        saved=json.loads(examples.read_text());lines+=['','__COT_PRIVATE_TEXT_00064__','']
        for s,items in saved.items():
            if not items:continue
            e=items[0]
            lines.append('__COT_PRIVATE_TEXT_00065__')
        lines.append('__COT_PRIVATE_TEXT_00066__')
    for s,r in results.items():
        assert all(v<1e-4 for v in r['causal']['checks'].values())
        for z in r['causal']['curves']:
            if z['method']=='ancestor_subspace':
                other=next(o for o in r['causal']['curves'] if o['split']==z['split'] and o['layer']==z['layer'] and o['rank']==z['rank'] and o['method']=='random_equal_norm')
                assert np.isclose(z['result']['mean_edit_norm'],other['result']['mean_edit_norm'],rtol=1e-6,atol=1e-6)
        assert follow[s]['attention']['observer_margin_error']<1e-4
        assert follow[s]['exact_ancestor_readout_nullspace']['max_all_ancestor_score_change']<1e-4
        lines.append(f"\n{s} checkpoint SHA256: {r['manifest']['checkpoint_sha256']}")
    (HERE/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines))

if __name__=='__main__':main()
