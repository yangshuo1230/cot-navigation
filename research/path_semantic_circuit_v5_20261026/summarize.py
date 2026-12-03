"""Aggregate initialization means; repeated probe/control seeds are not samples."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ds = [json.loads((HERE / f'seed{s}.json').read_text()) for s in range(4)]
coarse = json.loads((HERE.parent / 'path_causal_circuit_v5_20261026/summary.json').read_text())

def aggregate(values):
    x = np.asarray(values, float)
    return dict(mean=x.mean(0).tolist(), min=x.min(0).tolist(), max=x.max(0).tolist(),
                by_initialization=x.tolist())

summary = {'pairs_per_seed': [d['pairs'] for d in ds],
           'unique_queries_per_seed': [d['unique_queries'] for d in ds],
           'checkpoints': [d['checkpoint_sha256'] for d in ds],
           'maximum_untie_logit_error': max(d['untied_baseline_max_logit_error'] for d in ds)}
for side in ('goal', 'head'):
    summary[side] = {}
    for kind in ('effects', 'controls'):
        summary[side][kind] = {}
        for key, entry in ds[0][side][kind].items():
            summary[side][kind][key] = {metric: aggregate([d[side][kind][key][metric] for d in ds])
                                       for metric in entry if metric != 'evaluations'}

def mean(side, key, metric='donor_useful', kind='effects'):
    return summary[side][kind][key][metric]['mean']

def pct(side, key, metric='donor_useful', kind='effects'):
    return f'{100*mean(side, key, metric, kind):.2f}%'

(HERE / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
lines = ['__COT_PRIVATE_TEXT_00000__', '',
    '__COT_PRIVATE_TEXT_00001__', '',
    '__COT_PRIVATE_TEXT_00002__', '',
    '__COT_PRIVATE_TEXT_00003__', '',
    '__COT_PRIVATE_TEXT_00004__', '',
    '__COT_PRIVATE_TEXT_00005__', '',
    '__COT_PRIVATE_TEXT_00006__', '',
    '__COT_PRIVATE_TEXT_00007__', '',
    '__COT_PRIVATE_TEXT_00008__', '',
    '__COT_PRIVATE_TEXT_00009__', '',
    '__COT_PRIVATE_TEXT_00010__', '',
    '__COT_PRIVATE_TEXT_00011__', '',
    '__COT_PRIVATE_TEXT_00012__',
    '|---|---:|---:|---:|---:|---:|']
for stage, label in [(0, 'Embedding'), (1, '__COT_PRIVATE_TEXT_00013__'), (2, '__COT_PRIVATE_TEXT_00014__')]:
    prefix = f'stage{stage}/'
    lines.append(f"|{label}|{pct('goal', prefix+'ancestor/r16/semantic')}|"
                 f"{pct('goal', prefix+'ancestor/r16/random_orth_normmatched')}|"
                 f"{pct('goal', prefix+'ancestor/r16/random_inspace_normmatched')}|"
                 f"{pct('goal', prefix+'descendant/r16/semantic')}|"
                 f"{pct('goal', f'stage{stage}_full_swap', kind='controls')}|")
key = 'stage2/ancestor/r16/semantic'
v = summary['goal']['effects'][key]['donor_useful']
lines += ['', '__COT_PRIVATE_TEXT_00015__', '',
    '__COT_PRIVATE_TEXT_00016__', '',
    '__COT_PRIVATE_TEXT_00017__', '',
    '__COT_PRIVATE_TEXT_00018__', '',
    '__COT_PRIVATE_TEXT_00019__', '',
    '__COT_PRIVATE_TEXT_00020__', '',
    '__COT_PRIVATE_TEXT_00021__', '|---|---:|---:|']
for relation, label in [('ancestor', '__COT_PRIVATE_TEXT_00022__'), ('descendant', '__COT_PRIVATE_TEXT_00023__'), ('successor', '__COT_PRIVATE_TEXT_00024__')]:
    lines.append(f"|{label}|{pct('head', relation+'/r16/semantic')}|{pct('head', relation+'/r16/random_orth_normmatched')}|")
lines += ['', '__COT_PRIVATE_TEXT_00025__', '',
    '__COT_PRIVATE_TEXT_00026__', '',
    '__COT_PRIVATE_TEXT_00027__', '',
    '__COT_PRIVATE_TEXT_00028__', '',
    '__COT_PRIVATE_TEXT_00029__', '',
    '__COT_PRIVATE_TEXT_00030__', '',
    '__COT_PRIVATE_TEXT_00031__', '',
    '__COT_PRIVATE_TEXT_00032__', '',
    '__COT_PRIVATE_TEXT_00033__']
(HERE / 'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), layout='constrained')
for relation, label, color in [('ancestor', 'Ancestor directions', '#26936b'),
                               ('descendant', 'Descendant directions', '#3973a9'),
                               ('successor', 'Direct-successor directions', '#dc8134')]:
    values = [summary['goal']['effects'][f'stage{s}/{relation}/r16/semantic']['donor_useful'] for s in range(3)]
    y = np.array([x['mean'] for x in values])*100
    low = np.array([x['min'] for x in values])*100
    high = np.array([x['max'] for x in values])*100
    axes[0].plot(range(3), y, '-o', label=label, color=color)
    axes[0].fill_between(range(3), low, high, color=color, alpha=.12)
axes[0].plot(range(3), [100*mean('goal', f'stage{s}/ancestor/r16/random_orth_normmatched') for s in range(3)],
             '--o', color='#888888', label='Norm-matched random (ancestor)')
axes[0].set_xticks(range(3), ['Embedding', 'L1 attention', 'L1 FFN'])
axes[0].set(title='Target-position subspace swaps (rank 16)', ylabel='Donor-useful next choice (%)', ylim=(0, 40))

conditions = [('ancestor/r16/semantic', 'Ancestor\nrank 16'),
              ('ancestor_unique/r16/semantic', 'Ancestor after\nremoving Desc-16'),
              ('descendant_unique/r16/semantic', 'Descendant after\nremoving Anc-16'),
              ('ancestor/r16/random_inspace_normmatched', 'Random within\nancestor space'),
              ('ancestor/r16/random_orth_normmatched', 'Random outside\nancestor space')]
for i, (key, label) in enumerate(conditions):
    vals = np.array([d['goal']['effects']['stage2/'+key]['donor_useful'] for d in ds])*100
    axes[1].bar(i, vals.mean(), color=['#26936b', '#71aa8d', '#3973a9', '#a5a9b0', '#c0c3c9'][i])
    axes[1].scatter(i+np.linspace(-.12,.12,4), vals, s=14, color='#333333', zorder=3)
axes[1].set_xticks(range(len(conditions)), [label for _, label in conditions], rotation=25, ha='right', fontsize=8)
axes[1].set(title='Target L1 FFN: specificity controls', ylabel='Donor-useful next choice (%)', ylim=(0, 40))

for role, label, color in [('target', 'Whole target state', '#dc8134'), ('current', 'Whole current state', '#26936b')]:
    v = coarse['patches'][role]
    axes[2].plot(v['stages'], np.asarray(v['donor_useful']['mean'])*100, '-o', ms=3, color=color, label=label)
axes[2].set_xticks(range(13), ['E']+[f'L{i}{s}' for i in range(1,7) for s in ('A','F')], rotation=50, fontsize=8)
axes[2].set(title='Whole-state route localization (earlier run)', ylabel='Donor-useful next choice (%)', ylim=(0,105))
for ax in axes:
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)
    if ax is not axes[1]:
        ax.legend(fontsize=7.5)
fig.suptitle('Fixed80 PATH, four 50k initializations: causal target dependence and partial semantic mediation', fontsize=12)
fig.savefig(HERE / 'key_results.png', dpi=180)
fig.savefig(HERE / 'key_results.pdf')
print('Wrote summary, report and one key figure; target L1F ancestor16:', summary['goal']['effects']['stage2/ancestor/r16/semantic']['donor_useful'])
