"""Render the one key figure and report from final saved measurements."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = {g: json.loads((HERE/f'{g}.json').read_text()) for g in ('simple', 'hard')}

def values(g, role, relation, name, fixed=False):
    field = 'native_post_ffn_decoder_fixed' if fixed else 'fresh_decoder'
    return [r[field][name]['auc'] for r in DATA[g]['roles'][role][relation]]

def mean(g, role, relation, name, fixed=False): return float(np.mean(values(g, role, relation, name, fixed)))
def stat(g, role, relation, name):
    v = values(g, role, relation, name)
    return '__COT_PRIVATE_TEXT_00000__'

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout='constrained')
states = ['embedding', 'after_attention', 'ffn_input_norm2', 'ffn_delta', 'post_ffn']
labels = ['Embedding', 'After\nattention', 'FFN input\n(LayerNorm)', 'FFN delta\nonly', 'After FFN']
for j, g in enumerate(('simple', 'hard')):
    x = np.arange(len(states))+(j-.5)*.35
    v = [values(g, 'source', 'descendants', k) for k in states]
    axes[0, 0].bar(x, np.mean(v, 1), .35, yerr=np.std(v, 1), capsize=3, label=g.title())
axes[0, 0].set(xticks=np.arange(len(states)), xticklabels=labels, ylim=(.45, 1.03), ylabel='Heldout-node AUROC', title='Source: reachable descendants through L1')
axes[0, 0].legend()
for j, g in enumerate(('simple', 'hard')):
    keys = ['post_ffn', 'after_attention', 'no_attention_post_ffn']
    vals = [values(g, 'source', 'descendants', k) for k in keys]
    rand = [v for seed in (201, 303, 407) for v in values(g, 'source', 'descendants', f'random_ffn_post_{seed}')]
    y = [np.mean(v) for v in vals]+[np.mean(rand)]
    err = [np.std(v) for v in vals]+[np.std(rand)]
    axes[0, 1].bar(np.arange(4)+(j-.5)*.35, y, .35, yerr=err, capsize=3, label=g.title())
axes[0, 1].set(xticks=np.arange(4), xticklabels=['Native L1', 'FFN1 off', 'Attention1 off\nFFN kept', 'Random FFN1\n(norm matched)'], ylim=(.45, 1.03), ylabel='Fresh heldout-node probe AUROC', title='Source: ablations and randomized FFN control')
for j, g in enumerate(('simple', 'hard')):
    fun = DATA[g]['functional']
    y = [fun['source']['native']['constrained_ba'], fun['source']['ffn_off_at_this_position']['constrained_ba'],
         fun['source']['attention_off_at_this_position']['constrained_ba'], fun['target']['ffn_off_at_this_position']['constrained_ba'],
         fun['target']['attention_off_at_this_position']['constrained_ba']]
    axes[1, 0].bar(np.arange(5)+(j-.5)*.35, y, .35, label=g.title())
axes[1, 0].set(xticks=np.arange(5), xticklabels=['Native', 'Source\nFFN1 off', 'Source\nattention1 off', 'Goal\nFFN1 off', 'Goal\nattention1 off'], ylim=(.45, 1.03), ylabel='YES/NO balanced accuracy', title='Functional effects: one position, L1 only')
for j, (role, relation, metric) in enumerate([('target', 'ancestors', 'Ancestor probe AUROC'), ('target', 'ancestors', 'Answer balanced accuracy')]):
    if j == 0:
        y = [mean('simple', role, relation, 'post_ffn'), mean('simple', role, relation, 'after_attention')]
    else:
        y = [DATA['simple']['functional']['target']['native']['constrained_ba'], DATA['simple']['functional']['target']['ffn_off_at_this_position']['constrained_ba']]
    axes[1, 1].bar(np.arange(2)+(j-.5)*.35, y, .35, label=metric)
axes[1, 1].set(xticks=[0, 1], xticklabels=['Native', 'Goal FFN1 off'], ylim=(.45, 1.03), ylabel='Metric value (different metrics)', title='Simple graph: decodability and behavior dissociate')
axes[1, 1].legend(fontsize=9)
fig.savefig(HERE/'l1_ablation.png', dpi=170); plt.close(fig)

lines = ['__COT_PRIVATE_TEXT_00001__', '',
'__COT_PRIVATE_TEXT_00002__', '',
'__COT_PRIVATE_TEXT_00003__', '',
'__COT_PRIVATE_TEXT_00004__', '',
'__COT_PRIVATE_TEXT_00005__', '',
'__COT_PRIVATE_TEXT_00006__', '',
'__COT_PRIVATE_TEXT_00007__', '',
'__COT_PRIVATE_TEXT_00008__', '|---|---:|---:|']
for key, label in [('embedding', '__COT_PRIVATE_TEXT_00009__'), ('norm1_embedding', '__COT_PRIVATE_TEXT_00010__'),
                   ('attention_delta', '__COT_PRIVATE_TEXT_00011__'), ('after_attention', '__COT_PRIVATE_TEXT_00012__'),
                   ('ffn_input_norm2', '__COT_PRIVATE_TEXT_00013__'), ('ffn_delta', '__COT_PRIVATE_TEXT_00014__'),
                   ('post_ffn', '__COT_PRIVATE_TEXT_00015__'), ('no_attention_ffn_delta', '__COT_PRIVATE_TEXT_00016__'),
                   ('no_attention_post_ffn', '__COT_PRIVATE_TEXT_00017__')]:
    lines.append(f'| {label} | {stat("simple", "source", "descendants", key)} | {stat("hard", "source", "descendants", key)} |')
lines += ['',
'__COT_PRIVATE_TEXT_00018__', '',
'__COT_PRIVATE_TEXT_00019__', '',
'__COT_PRIVATE_TEXT_00020__', '',
'__COT_PRIVATE_TEXT_00021__', '|---|---:|---:|']
for suffix, label in [('delta', '__COT_PRIVATE_TEXT_00022__'), ('post', '__COT_PRIVATE_TEXT_00023__')]:
    vals = {g: [mean(g, 'source', 'descendants', f'random_ffn_{suffix}_{seed}') for seed in (201, 303, 407)] for g in ('simple', 'hard')}
    lines.append('| '+label+' | '+' | '.join('__COT_PRIVATE_TEXT_00024__' for g in ('simple', 'hard'))+' |')
lines += ['',
'__COT_PRIVATE_TEXT_00025__', '',
'__COT_PRIVATE_TEXT_00026__', '',
'__COT_PRIVATE_TEXT_00027__', '',
'__COT_PRIVATE_TEXT_00028__', '|---|---:|---:|---:|---:|---:|']
for g in ('simple', 'hard'):
    for role, relation in [('target', 'ancestors'), ('source', 'successors')]:
        lines.append(f'| {g}/{role}/{relation} | '+' | '.join(f'{mean(g, role, relation, key):.3f}' for key in ['embedding', 'after_attention', 'ffn_input_norm2', 'ffn_delta', 'post_ffn'])+' |')
lines += ['', '__COT_PRIVATE_TEXT_00029__', '',
'__COT_PRIVATE_TEXT_00030__', '',
'__COT_PRIVATE_TEXT_00031__', '|---|---:|---:|']
for role, condition, label in [('source','native','__COT_PRIVATE_TEXT_00032__'), ('source','ffn_off_at_this_position','__COT_PRIVATE_TEXT_00033__'),
                              ('source','attention_off_at_this_position','__COT_PRIVATE_TEXT_00034__'),
                              ('target','ffn_off_at_this_position','__COT_PRIVATE_TEXT_00035__'), ('target','attention_off_at_this_position','__COT_PRIVATE_TEXT_00036__')]:
    lines.append('| '+label+' | '+' | '.join(f'{DATA[g]["functional"][role][condition]["constrained_ba"]:.3f}' for g in ('simple','hard'))+' |')
lines += ['',
'__COT_PRIVATE_TEXT_00037__', '',
'__COT_PRIVATE_TEXT_00038__', '',
'__COT_PRIVATE_TEXT_00039__', '',
'__COT_PRIVATE_TEXT_00040__', '',
'__COT_PRIVATE_TEXT_00041__', '',
'__COT_PRIVATE_TEXT_00042__', '',
'__COT_PRIVATE_TEXT_00043__', '',
'__COT_PRIVATE_TEXT_00044__', '']
(HERE/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
print('Wrote REPORT.md and l1_ablation.png')
