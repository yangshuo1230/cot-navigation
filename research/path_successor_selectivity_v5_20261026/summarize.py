"""One reusable summary and one key figure for v5 successor-selection analysis."""
import json
from pathlib import Path
import statistics as st

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
runs = [json.loads((HERE / f'seed{s}.json').read_text()) for s in range(4)]
names = runs[0]['stage_names']
assert len({d['checkpoint_sha256'] for d in runs}) == 4
assert all(d['observation_hook_logit_error'] == 0 for d in runs)
assert all(v['all_answer_and_goal_counts_match'] for d in runs for v in d['native_replay'].values())
folds = (17, 23, 31)
randoms = (101, 202, 303)


def aggregate(values):
    arr = np.asarray(values, dtype=float)
    return {'mean': arr.mean(0).tolist(), 'min': arr.min(0).tolist(), 'max': arr.max(0).tolist()}


def probe_curve(scheme, task, metric, feature='residual', nonlocal_only=False):
    key = 'nonlocal_stages' if nonlocal_only else 'stages'
    values = []
    for d in runs:
        schemes = [scheme] if scheme == 'query_only' else [f'{scheme}_{f}' for f in folds]
        per_fold = []
        for s in schemes:
            fs = [feature] if not feature.startswith('random_') else [f'{feature}_{r}' for r in randoms]
            per_fold.extend([[layer[metric] for layer in d['probes'][s]['features'][f][task][key]] for f in fs])
        values.append(np.asarray(per_fold).mean(0))
    return aggregate(values)


summary = {'stages': names, 'model_seeds': [0, 1, 2, 3], 'probe_node_split_seeds': list(folds),
           'random_identity_seeds': list(randoms), 'native_behavior': {}, 'lens_nonlocal_mixed': {}, 'probes': {}}
for group in runs[0]['behavior']:
    summary['native_behavior'][group] = aggregate([d['behavior'][group]['native_argmax_useful'] for d in runs])
for metric in ('successor_full_vocab_mass', 'successor_node_conditional_mass', 'useful_given_successor_mass',
               'useful_choice_given_successors', 'uniform_useful_baseline'):
    summary['lens_nonlocal_mixed'][metric] = aggregate([
        [s[metric] for s in d['lenses']['nonlocal_mixed_test']['stages']] for d in runs])
for scheme in ('query_only', 'current_heldout', 'target_heldout'):
    summary['probes'][scheme] = {
        'successor_recall': probe_curve(scheme, 'successor', 'recall_at_true_k'),
        'useful_nonlocal_auc': probe_curve(scheme, 'useful', 'auc', nonlocal_only=True),
        'useful_nonlocal_top1': probe_curve(scheme, 'useful', 'top1_useful', nonlocal_only=True),
        'useful_nonlocal_score_margin': probe_curve(scheme, 'useful', 'positive_minus_negative_score', nonlocal_only=True),
        'random_current_successor_recall': probe_curve(scheme, 'successor', 'recall_at_true_k', 'random_current'),
        'random_target_useful_nonlocal_auc': probe_curve(scheme, 'useful', 'auc', 'random_target', True),
        'target_embedding_useful_nonlocal_auc': probe_curve(scheme, 'useful', 'auc', 'target_embedding', True)}
(HERE / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

lines = ['__COT_PRIVATE_TEXT_00000__', '',
    '__COT_PRIVATE_TEXT_00001__', '',
    '__COT_PRIVATE_TEXT_00002__', '',
    '__COT_PRIVATE_TEXT_00003__',
    '__COT_PRIVATE_TEXT_00004__',
    '__COT_PRIVATE_TEXT_00005__',
    '__COT_PRIVATE_TEXT_00006__', '',
    '__COT_PRIVATE_TEXT_00007__', '', '__COT_PRIVATE_TEXT_00008__', '|---|---:|']
behavior_names = {'all_mixed': '__COT_PRIVATE_TEXT_00009__', 'first_mixed': '__COT_PRIVATE_TEXT_00010__',
                  'nonlocal_mixed': '__COT_PRIVATE_TEXT_00011__',
                  'first_nonlocal_mixed': '__COT_PRIVATE_TEXT_00012__',
                  'short_test': '__COT_PRIVATE_TEXT_00013__', 'long_AA_test': '__COT_PRIVATE_TEXT_00014__', 'long_TA_test': '__COT_PRIVATE_TEXT_00015__',
                  'long_AT_test': '__COT_PRIVATE_TEXT_00016__', 'long_TT_test': '__COT_PRIVATE_TEXT_00017__'}
for name, v in summary['native_behavior'].items():
    lines.append(f"|{behavior_names[name]}|{100*v['mean']:.2f}%|")
baseline = summary['lens_nonlocal_mixed']['uniform_useful_baseline']['mean'][0]
lines += ['', '__COT_PRIVATE_TEXT_00018__', '',
          '__COT_PRIVATE_TEXT_00019__', '',
          '__COT_PRIVATE_TEXT_00020__', '',
          '__COT_PRIVATE_TEXT_00021__', '|---|---:|---:|---:|']
for i, name in enumerate(names):
    lines.append('|' + name + '|' + '|'.join(f"{100*summary['lens_nonlocal_mixed'][m]['mean'][i]:.2f}%" for m in
        ('successor_full_vocab_mass', 'useful_given_successor_mass', 'useful_choice_given_successors')) + '|')
lines += ['', '__COT_PRIVATE_TEXT_00022__', '',
          '__COT_PRIVATE_TEXT_00023__', '',
          '__COT_PRIVATE_TEXT_00024__', '',
          '__COT_PRIVATE_TEXT_00025__', '',
          '__COT_PRIVATE_TEXT_00026__', '|---|---:|---:|---:|---:|---:|---:|']
probe_rows = [('__COT_PRIVATE_TEXT_00027__', 'query_only', 'successor_recall'),
              ('__COT_PRIVATE_TEXT_00028__', 'current_heldout', 'successor_recall'),
              ('__COT_PRIVATE_TEXT_00029__', 'query_only', 'useful_nonlocal_auc'),
              ('__COT_PRIVATE_TEXT_00030__', 'target_heldout', 'useful_nonlocal_auc')]
for label, scheme, metric in probe_rows:
    curve = summary['probes'][scheme][metric]['mean']
    lines.append('|' + label + '|' + '|'.join(f'{curve[i]:.3f}' for i in (0, 2, 4, 6, 8, 10, 12)) + '|')
qrand = summary['probes']['query_only']['random_current_successor_recall']['mean'][0]
qtarget = summary['probes']['query_only']['random_target_useful_nonlocal_auc']['mean'][0]
nrand = summary['probes']['current_heldout']['random_current_successor_recall']['mean'][0]
trand = summary['probes']['target_heldout']['random_target_useful_nonlocal_auc']['mean'][0]
temb = summary['probes']['target_heldout']['target_embedding_useful_nonlocal_auc']['mean'][0]
margin = summary['probes']['target_heldout']['useful_nonlocal_score_margin']['mean'][-1]
lines += ['', '__COT_PRIVATE_TEXT_00031__',
          '__COT_PRIVATE_TEXT_00032__', '',
          '__COT_PRIVATE_TEXT_00033__', '',
          '__COT_PRIVATE_TEXT_00034__', '',
          '__COT_PRIVATE_TEXT_00035__', '']
world = json.loads((HERE.parent / 'fixed_navigation_v5_20261026/data/n80_g0.json').read_text())
def node(i):
    return f"V{world['node_names'][i]}"
for p in runs[0]['matched_targets_nonlocal']['examples'][:2]:
    lines.append('__COT_PRIVATE_TEXT_00036__'
                 '__COT_PRIVATE_TEXT_00037__'
                 '__COT_PRIVATE_TEXT_00038__')
lines += ['', '__COT_PRIVATE_TEXT_00039__', '',
          '__COT_PRIVATE_TEXT_00040__', '',
          '__COT_PRIVATE_TEXT_00041__', '',
          '__COT_PRIVATE_TEXT_00042__']
(HERE / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

fig, axes = plt.subplots(1, 3, figsize=(17, 4.7), layout='constrained')
x = np.arange(13)
def draw(ax, data, label, color, percent=False):
    scale = 100 if percent else 1
    y = np.asarray(data['mean']) * scale
    if len(y) == 1:
        ax.axhline(y[0], color=color, ls='--', lw=1.6, label=label)
    else:
        ax.plot(x, y, color=color, marker='o', ms=3.3, lw=1.8, label=label)
        ax.fill_between(x, np.asarray(data['min'])*scale, np.asarray(data['max'])*scale, alpha=.10, color=color)
draw(axes[0], summary['lens_nonlocal_mixed']['successor_full_vocab_mass'], 'Full-vocab successor mass', '#3973a9', True)
draw(axes[0], summary['lens_nonlocal_mixed']['useful_given_successor_mass'], 'Useful mass / successor mass', '#31936b', True)
axes[0].axhline(100*baseline, color='#7b8794', ls='--', label='Uniform legal successor')
axes[0].set(title='Original head: legality and useful preference', ylim=(0, 103), ylabel='Probability (%)')
draw(axes[1], summary['probes']['query_only']['successor_recall'], 'QUERY holdout', '#3973a9', True)
draw(axes[1], summary['probes']['current_heldout']['successor_recall'], '+ Current-node holdout', '#c98233', True)
draw(axes[1], summary['probes']['current_heldout']['random_current_successor_recall'], 'Random current ID; node held out', '#7b8794', True)
axes[1].set(title='Linear probe: successor-set recall', ylim=(0, 103), ylabel='Top-|neighbors| recall (%)')
draw(axes[2], summary['probes']['query_only']['useful_nonlocal_auc'], 'QUERY holdout', '#3973a9')
draw(axes[2], summary['probes']['target_heldout']['useful_nonlocal_auc'], '+ Target-node holdout', '#31936b')
draw(axes[2], summary['probes']['query_only']['random_target_useful_nonlocal_auc'], 'Random target ID; QUERY holdout', '#9e6aaf')
draw(axes[2], summary['probes']['target_heldout']['random_target_useful_nonlocal_auc'], 'Random target ID; node held out', '#7b8794')
axes[2].axhline(.5, color='#cccccc', ls=':', lw=1)
axes[2].set(title='Linear probe: useful vs useless successors', ylim=(.4, 1.02), ylabel='Within-successor AUROC')
for ax in axes:
    ax.set_xticks(x, names, rotation=45, ha='right', fontsize=8)
    ax.set_xlabel('E = embedding; A = after attention; F = after FFN')
    ax.grid(axis='y', alpha=.16)
    ax.legend(loc='lower right', fontsize=7.5)
fig.suptitle('Fixed80 PATH, step50k: 4 initializations; useful selection excludes final one-hop-to-goal steps', fontsize=12)
fig.savefig(HERE / 'key_results.png', dpi=180)
fig.savefig(HERE / 'key_results.pdf')
print(json.dumps(summary, indent=2))
