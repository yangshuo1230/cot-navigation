"""Produce only two key figures and one evidence-linked report."""
from pathlib import Path
import json
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
def read(name): return json.loads((HERE/f'{name}.json').read_text())
def pct(value): return f'{100*value:.1f}%'
def pp(value): return f'{100*value:.1f}'
def avg(values): return float(np.mean(values))

main = {(g, p): read(f'{g}_{p}') for g in ('simple', 'hard') for p in ('direct', 'path')}
follow = {(g, p): read(f'{g}_{p}_followup') for g in ('simple', 'hard') for p in ('direct', 'path')}
edits = {g: read(f'{g}_path_weight_edit') for g in ('simple', 'hard')}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), layout='constrained')
for row, g in enumerate(('simple', 'hard')):
    functional = main[g, 'path']['functional']
    measures = [functional['baseline'], functional['ablations']['ffn_0_last'],
                functional['first_ffn_roles']['target'], functional['ablations']['attention_1_all']]
    x = np.arange(4)
    axes[row, 0].bar(x-.18, [100*v['node_top1_edge'] for v in measures], .36, label='Top node is a true successor')
    axes[row, 0].bar(x+.18, [100*v['within_successor'] for v in measures], .36, label='Useful choice within true successors')
    axes[row, 0].axhline(100*functional['baseline']['within_successor_random'], color='gray', ls=':', label='Uniform-neighbor useful-choice baseline')
    axes[row, 0].set(xticks=x, xticklabels=['Native', 'FFN1 off\nat current', 'FFN1 off\nat goal', 'Attention2 off\nat all positions'],
                     ylim=(0, 105), ylabel='Query-balanced rate (%)', title=f'{g.title()} PATH: functional interventions')
    records = edits[g]['interventions']; x = np.arange(len(records))
    axes[row, 1].bar(x-.18, [100*r['edited']['final_new_top1'] for r in records], .36, label='Rank-one FFN association edit')
    axes[row, 1].bar(x+.18, [100*avg([c['recipient']['final_new_top1'] for c in r['controls'].values()]) for r in records], .36, label='Same-key, equal-norm random value (3 seeds)')
    axes[row, 1].set(xticks=x, xticklabels=[r['source_node'].strip('<>')+'\n'+str(r['baseline']['n'])+' decisions' for r in records],
                     ylim=(0, 105), ylabel='Output belongs to donated successor set (%)', title=f'{g.title()} PATH: embeddings/head unchanged')
    if row == 0:
        axes[row, 0].legend(fontsize=8, loc='lower right'); axes[row, 1].legend(fontsize=8, loc='lower right')
fig.savefig(HERE/'functions_and_edits.png', dpi=170); plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
for row, g in enumerate(('simple', 'hard')):
    for col, p in enumerate(('path', 'direct')):
        d = follow[g, p]; ax = axes[row, col]
        x = np.array([8, 16, 32, 64, 128]); y = np.array([d['size_scan'][str(k)]['interaction']['own_minus_other_drop'] for k in x])*100
        ci = np.array([d['size_scan'][str(k)]['interaction']['ci95'] for k in x])*100
        ax.plot(x, y, 'o-', label='Spectral regions, query-heldout')
        ax.fill_between(x, ci[:, 0], ci[:, 1], alpha=.15)
        z = d['panels']['node_heldout']['interaction']; ax.errorbar([32], [100*z['own_minus_other_drop']],
            yerr=[[100*(z['own_minus_other_drop']-z['ci95'][0])], [100*(z['ci95'][1]-z['own_minus_other_drop'])]], fmt='s', label='Discovery-node heldout')
        random = [100*v['interaction']['own_minus_other_drop'] for v in d['random_partitions'].values()]
        ax.scatter([32]*3, random, marker='x', color='gray', label='Random node partitions (3 seeds)')
        if 'large_controls' in d:
            z = d['large_controls']['node_heldout']['interaction']; ax.errorbar([128], [100*z['own_minus_other_drop']],
                yerr=[[100*(z['own_minus_other_drop']-z['ci95'][0])], [100*(z['ci95'][1]-z['own_minus_other_drop'])]], fmt='s', color='tab:orange')
            random = [100*v['interaction']['own_minus_other_drop'] for k, v in d['large_controls'].items() if k.startswith('random')]
            ax.scatter([128]*3, random, marker='x', color='gray')
        ax.axhline(0, color='black', lw=.7); ax.set(xlabel='Neurons removed per layer (of 512)', ylabel='Own-region excess drop (percentage points)',
            title=f'{g.title()} {p.upper()}', xticks=x)
        if row == 0 and col == 0: ax.legend(fontsize=8)
fig.savefig(HERE/'regional_controls.png', dpi=170); plt.close(fig)

lines = [
'__COT_PRIVATE_TEXT_00000__', '',
'__COT_PRIVATE_TEXT_00001__', '',
'__COT_PRIVATE_TEXT_00002__', '',
'__COT_PRIVATE_TEXT_00003__', '',
'__COT_PRIVATE_TEXT_00004__', '',
'__COT_PRIVATE_TEXT_00005__', '',
'__COT_PRIVATE_TEXT_00006__', '',
'__COT_PRIVATE_TEXT_00007__', '',
'__COT_PRIVATE_TEXT_00008__',
'|---|---|---:|---:|']
for g in ('simple', 'hard'):
    d = main[g, 'path']['functional']
    for name, value in [('__COT_PRIVATE_TEXT_00009__', d['baseline']), ('__COT_PRIVATE_TEXT_00010__', d['ablations']['ffn_0_last']),
                        ('__COT_PRIVATE_TEXT_00011__', d['first_ffn_roles']['target']), ('__COT_PRIVATE_TEXT_00012__', d['ablations']['attention_1_all'])]:
        lines.append(f'| {g} | {name} | {pct(value["node_top1_edge"])} | {pct(value["within_successor"])} |')
for g in ('simple', 'hard'):
    d = main[g, 'path']['functional']
    lines.append('__COT_PRIVATE_TEXT_00013__')
lines += ['',
'__COT_PRIVATE_TEXT_00014__', '',
'__COT_PRIVATE_TEXT_00015__', '',
'__COT_PRIVATE_TEXT_00016__', '',
'__COT_PRIVATE_TEXT_00017__',
'|---|---|---:|---:|---:|']
for g in ('simple', 'hard'):
    d = main[g, 'direct']['functional']
    for name, value in [('__COT_PRIVATE_TEXT_00018__', d['baseline']), ('__COT_PRIVATE_TEXT_00019__', d['first_ffn_roles']['nodes']),
                        ('__COT_PRIVATE_TEXT_00020__', d['first_ffn_roles']['separator']), ('__COT_PRIVATE_TEXT_00021__', d['ablations']['ffn_all_all'])]:
        lines.append(f'| {g} | {name} | {pct(value["exact"])} | {pct(value["constrained_answer_balanced"])} | {pct(value["answer_valid"])} |')
lines += ['', '__COT_PRIVATE_TEXT_00022__', '',
'__COT_PRIVATE_TEXT_00023__', '',
'__COT_PRIVATE_TEXT_00024__', '',
'__COT_PRIVATE_TEXT_00025__', '',
'__COT_PRIVATE_TEXT_00026__', '',
'__COT_PRIVATE_TEXT_00027__',
'|---|---:|---:|---:|']
for g in ('simple', 'hard'):
    for p in ('direct', 'path'):
        d = follow[g, p]; a = d['size_scan']['32']['interaction']; b = d['panels']['node_heldout']['interaction']
        rand = [v['interaction']['own_minus_other_drop'] for v in d['random_partitions'].values()]
        lines.append('__COT_PRIVATE_TEXT_00028__')
lines += ['',
'__COT_PRIVATE_TEXT_00029__', '',
'__COT_PRIVATE_TEXT_00030__', '',
'__COT_PRIVATE_TEXT_00031__', '',
'__COT_PRIVATE_TEXT_00032__', '',
'__COT_PRIVATE_TEXT_00033__', '',
'__COT_PRIVATE_TEXT_00034__', '',
'__COT_PRIVATE_TEXT_00035__', '',
'```text', '__COT_PRIVATE_TEXT_00036__', '```', '',
'__COT_PRIVATE_TEXT_00037__', '',
'__COT_PRIVATE_TEXT_00038__',
'|---|---|---:|---:|---:|---:|']
for g in ('simple', 'hard'):
    for r in edits[g]['interventions']:
        control = avg([c['recipient']['final_new_top1'] for c in r['controls'].values()])
        lines.append('__COT_PRIVATE_TEXT_00039__')
lines += ['',
'__COT_PRIVATE_TEXT_00040__', '',
'__COT_PRIVATE_TEXT_00041__', '',
'__COT_PRIVATE_TEXT_00042__', '',
'__COT_PRIVATE_TEXT_00043__', '',
'__COT_PRIVATE_TEXT_00044__', '',
'__COT_PRIVATE_TEXT_00045__', '',
'__COT_PRIVATE_TEXT_00046__', '',
'__COT_PRIVATE_TEXT_00047__',
'|---|---:|---:|---:|']
for g in ('simple', 'hard'):
    for p in ('direct', 'path'):
        a = main[g, p]['pointwise']['ffn_only']
        lines.append(f'| {g}/{p} | {pct(a[0]["recall"])} | {pct(a[1]["recall"])} | {pct(a[6]["recall"])} |')
lines += ['',
'__COT_PRIVATE_TEXT_00048__', '',
'__COT_PRIVATE_TEXT_00049__', '',
'__COT_PRIVATE_TEXT_00050__', '',
'__COT_PRIVATE_TEXT_00051__', '',
'__COT_PRIVATE_TEXT_00052__', '',
'__COT_PRIVATE_TEXT_00053__', '',
'```bash', '.venv/bin/python research/fixed_graph_storage_20261022/study.py --device cuda:1', '__COT_PRIVATE_TEXT_00054__', '__COT_PRIVATE_TEXT_00055__', '__COT_PRIVATE_TEXT_00056__', '.venv/bin/python research/fixed_graph_storage_20261022/report.py', '```', '',
'__COT_PRIVATE_TEXT_00057__', '',
'__COT_PRIVATE_TEXT_00058__', '']

# Add measured spillover and a complete example, rather than relying on intent.
insert = lines.index('__COT_PRIVATE_TEXT_00059__')
spill = []
for g in ('simple', 'hard'):
    records = edits[g]['interventions']
    drops = [r['other_baseline']['useful']-r['other_edited']['useful'] for r in records]
    unexposed = [r['unexposed_baseline']['useful']-r['unexposed_edited']['useful'] for r in records]
    spill.append('__COT_PRIVATE_TEXT_00060__')
lines[insert:insert] = [' '.join(spill), '']
r = edits['simple']['interventions'][0]; ex = r['examples'][0]
lines += ['__COT_PRIVATE_TEXT_00061__', '',
    '__COT_PRIVATE_TEXT_00062__', '']
text = re.sub(r'<(V\d+)>', r'`\1`', '\n'.join(lines))
(HERE/'REPORT.md').write_text(text, encoding='utf-8')
print('Wrote REPORT.md and two figures')
