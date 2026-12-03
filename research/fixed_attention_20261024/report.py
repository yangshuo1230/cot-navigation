"""One figure and a report for the fixed-attention control."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = {g: json.loads((HERE/f'{g}.json').read_text()) for g in ('simple', 'hard')}
CONDITIONS = ['dynamic', 'train_mean_fixed', 'self_only', 'uniform_visible', 'mean_fixed_affine_norm', 'attention_off']
LABELS = ['Dynamic', 'Train-mean\nfixed', 'Self only', 'Uniform', 'Fixed +\naffine norm', 'Attention off']

def vals(g, key, relation='descendants'):
    return [r['fresh_decoder'][key]['auc'] for r in DATA[g]['relations'][relation]]
def avg(g, key, relation='descendants'): return float(np.mean(vals(g, key, relation)))

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained')
for row, g in enumerate(('simple', 'hard')):
    x = np.arange(len(CONDITIONS))
    for j, (stage, name) in enumerate([('after_attention', 'Before FFN'), ('post_ffn', 'After FFN')]):
        v = [vals(g, c+'/'+stage) for c in CONDITIONS]
        axes[row, 0].bar(x+(j-.5)*.36, np.mean(v, 1), .36, yerr=np.std(v, 1), capsize=2, label=name)
    axes[row, 0].axhline(avg(g, 'embedding'), ls=':', color='gray', label='Fresh probe of raw embedding')
    axes[row, 0].set(xticks=x, xticklabels=LABELS, ylim=(.45, 1.03), ylabel='Heldout-node descendant AUROC', title=g.title()+': source-node readouts')
    axes[row, 1].bar(x, [DATA[g]['functional']['results'][c]['constrained_ba'] for c in CONDITIONS], color='tab:green')
    axes[row, 1].set(xticks=x, xticklabels=LABELS, ylim=(.45, 1.03), ylabel='YES/NO balanced accuracy', title=g.title()+': source attention1 intervention only')
    if row == 0: axes[row, 0].legend(fontsize=8)
fig.savefig(HERE/'fixed_attention.png', dpi=170); plt.close(fig)

lines = ['__COT_PRIVATE_TEXT_00000__', '',
'__COT_PRIVATE_TEXT_00001__', '',
'__COT_PRIVATE_TEXT_00002__', '',
'__COT_PRIVATE_TEXT_00003__', '',
'__COT_PRIVATE_TEXT_00004__', '',
'__COT_PRIVATE_TEXT_00005__', '',
'__COT_PRIVATE_TEXT_00006__', '',
'__COT_PRIVATE_TEXT_00007__', '',
'__COT_PRIVATE_TEXT_00008__', '|---|---:|---:|---:|---:|']
for g in ('simple', 'hard'):
    w = DATA[g]['native_weights']
    prefix = f'{100*w["mean"][0]:.4f}%' if g == 'simple' else '__COT_PRIVATE_TEXT_00009__'
    query = w['mean'][-2]; self_ = w['mean'][-1]
    lines.append('__COT_PRIVATE_TEXT_00010__')
lines += ['',
'__COT_PRIVATE_TEXT_00011__', '',
'__COT_PRIVATE_TEXT_00012__', '',
'__COT_PRIVATE_TEXT_00013__', '',
'__COT_PRIVATE_TEXT_00014__', '|---|---:|---:|---:|---:|']
pretty = {'dynamic':'__COT_PRIVATE_TEXT_00015__', 'train_mean_fixed':'__COT_PRIVATE_TEXT_00016__', 'self_only':'__COT_PRIVATE_TEXT_00017__', 'uniform_visible':'__COT_PRIVATE_TEXT_00018__', 'attention_off':'__COT_PRIVATE_TEXT_00019__',
          'mean_fixed_affine_norm':'__COT_PRIVATE_TEXT_00020__', 'self_only_affine_norm':'__COT_PRIVATE_TEXT_00021__'}
for c in CONDITIONS+['self_only_affine_norm']:
    lines.append('| '+pretty[c]+' | '+' | '.join(f'{avg(g, c+"/"+stage):.3f}' for g in ('simple','hard') for stage in ('after_attention','post_ffn'))+' |')
lines += ['',
'__COT_PRIVATE_TEXT_00022__', '',
'__COT_PRIVATE_TEXT_00023__', '',
'__COT_PRIVATE_TEXT_00024__', '',
'__COT_PRIVATE_TEXT_00025__', '|---|---:|---:|---:|---:|']
for c in CONDITIONS+['self_only_affine_norm']:
    f = {g: DATA[g]['functional']['results'][c] for g in ('simple','hard')}
    lines.append('| '+pretty[c]+' | '+' | '.join(f'{f[g]["constrained_ba"]:.3f}' for g in ('simple','hard'))+' | '+' | '.join(f'{100*f[g]["prediction_disagreement"]:.2f}%' for g in ('simple','hard'))+' |')
lines += ['',
'__COT_PRIVATE_TEXT_00026__', '',
'__COT_PRIVATE_TEXT_00027__', '',
'__COT_PRIVATE_TEXT_00028__', '',
'__COT_PRIVATE_TEXT_00029__', '',
'__COT_PRIVATE_TEXT_00030__', '',
'__COT_PRIVATE_TEXT_00031__', '',
'__COT_PRIVATE_TEXT_00032__']
for g in ('simple','hard'):
    values = [r['transported_raw_embedding_probe']['auc'] for r in DATA[g]['relations']['descendants']]
    errors = [r['transport_max_score_error'] for r in DATA[g]['relations']['descendants']]
    lines.append('__COT_PRIVATE_TEXT_00033__')
lines += ['',
'__COT_PRIVATE_TEXT_00034__', '',
'__COT_PRIVATE_TEXT_00035__', '',
'__COT_PRIVATE_TEXT_00036__',
'__COT_PRIVATE_TEXT_00037__',
'__COT_PRIVATE_TEXT_00038__',
'__COT_PRIVATE_TEXT_00039__', '',
'__COT_PRIVATE_TEXT_00040__', '',
'__COT_PRIVATE_TEXT_00041__', '']
(HERE/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
print('Wrote REPORT.md and fixed_attention.png')
