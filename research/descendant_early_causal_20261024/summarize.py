"""One final figure and report for source-descendant causal edits."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
DATA={s:json.loads((HERE/f'{s}.json').read_text()) for s in ('simple','hard')}
RANKS=DATA['simple']['ranks']

def values(entry,method,rank=0):
    return [r['metrics'] for r in entry['curves'] if r['method']==method and r['rank']==rank]

def mean(entry,method,rank,metric):return float(np.mean([r[metric] for r in values(entry,method,rank)]))
def primary(setting,stage):return DATA[setting]['stages'][stage][0]

fig,axes=plt.subplots(2,4,figsize=(15.5,7.1),layout='constrained',sharex=True,sharey=True)
for row,setting in enumerate(('simple','hard')):
    for col,(stage,erase) in enumerate([('embedding',False),('L1_attention',False),('embedding',True),('L1_attention',True)]):
        ax=axes[row,col];entry=primary(setting,stage)
        methods=[('descendant_erase','Descendant','#2675b9'),('random_erase','Equal-norm random','#777777'),('shuffled_erase','Shuffled-label','#9467bd')] if erase else [
            ('descendant_swap','Descendant','#2675b9'),('complement_swap','Complement','#d87929'),('random_swap','Equal-norm random','#777777'),('shuffled_swap','Shuffled-label','#9467bd')]
        metric='edited_original_accuracy' if erase else 'counterfactual_success'
        for method,label,color in methods:
            curves=[[m[metric]*100 for m in values(entry,method,r)] for r in RANKS]
            avg=np.array([np.mean(v) for v in curves]);sd=np.array([np.std(v) for v in curves])
            ax.plot(range(len(RANKS)),avg,'o-',ms=3.5,lw=1.7,color=color,label=label)
            if len(curves[0])>1:ax.fill_between(range(len(RANKS)),avg-sd,avg+sd,color=color,alpha=.12)
        reference=100 if erase else mean(entry,'full_swap',0,'counterfactual_success')*100
        ax.axhline(reference,color='#31915c',ls='--',lw=1,label='No-op' if erase else 'Full source swap')
        stage_title='Embedding' if stage=='embedding' else 'L1 after attention'
        ax.set_title(f'{setting.capitalize()} / {stage_title}\n'+('Descendant erasure' if erase else 'Donor subspace swap'),fontsize=10)
        ax.set_xticks(range(len(RANKS)),RANKS);ax.set_ylim(-4,106);ax.grid(alpha=.15)
        ax.spines[['top','right']].set_visible(False)
        if row==1:ax.set_xlabel('Subspace rank')
        if col==0:ax.set_ylabel('Counterfactual answer success (%)')
        if col==2:ax.set_ylabel('Original answer retained (%)')
        if row==0 and col in (0,2):ax.legend(fontsize=7,loc='center left')
fig.suptitle('__COT_PRIVATE_TEXT_00000__',fontsize=12)
fig.savefig(HERE/'descendant_early_causal.png',dpi=190);fig.savefig(HERE/'descendant_early_causal.pdf');plt.close(fig)

lines=['__COT_PRIVATE_TEXT_00001__','',
    '__COT_PRIVATE_TEXT_00002__','',
    '__COT_PRIVATE_TEXT_00003__','',
    '__COT_PRIVATE_TEXT_00004__','',
    '__COT_PRIVATE_TEXT_00005__',
    '__COT_PRIVATE_TEXT_00006__',
    '__COT_PRIVATE_TEXT_00007__',
    '__COT_PRIVATE_TEXT_00008__',
    '__COT_PRIVATE_TEXT_00009__',
    '__COT_PRIVATE_TEXT_00010__',
    '__COT_PRIVATE_TEXT_00011__',
    '__COT_PRIVATE_TEXT_00012__','',
    '__COT_PRIVATE_TEXT_00013__','',
    '__COT_PRIVATE_TEXT_00014__','|---|---:|---:|---:|---:|---:|---:|']
for setting in DATA:
    for stage in ('embedding','L1_attention'):
        entry=primary(setting,stage)
        for rank in (32,64):
            scores=[mean(entry,method,r,'counterfactual_success') for method,r in [('descendant_swap',rank),('complement_swap',rank),('random_swap',rank),('shuffled_swap',rank),('full_swap',0)]]
            lines.append(f'|{setting}/{stage}|{rank}|'+'|'.join(f'{v*100:.1f}%' for v in scores)+'|')
lines+=['','__COT_PRIVATE_TEXT_00015__','',
    '__COT_PRIVATE_TEXT_00016__','',
    '__COT_PRIVATE_TEXT_00017__','|---|---:|---:|---:|---:|']
for setting in DATA:
    for stage in ('embedding','L1_attention'):
        entry=primary(setting,stage)
        for rank in (32,64):
            scores=[mean(entry,method,rank,'edited_original_accuracy') for method in ('descendant_erase','random_erase','shuffled_erase')]
            lines.append(f'|{setting}/{stage}|{rank}|'+'|'.join(f'{v*100:.1f}%' for v in scores)+'|')
lines+=['','__COT_PRIVATE_TEXT_00018__','',
    '__COT_PRIVATE_TEXT_00019__','|---|---:|---:|---:|---:|']
for setting in DATA:
    for stage in ('embedding','L1_attention'):
        metrics=values(primary(setting,stage),'descendant_swap',32)[0]
        keys=('independent_descendant_donor_F1','__COT_PRIVATE_TEXT_00020__','source_identity_retained','counterfactual_success')
        lines.append(f'|{setting}/{stage}|'+'|'.join(f'{metrics[k]*100:.1f}%' for k in keys)+'|')
lines+=['','__COT_PRIVATE_TEXT_00021__','',
    '__COT_PRIVATE_TEXT_00022__','',
    '__COT_PRIVATE_TEXT_00023__','|---|---:|---|---|---|---:|']
for setting in DATA:
    for stage in ('embedding','L1_attention'):
        for rank in (32,64):
            m=values(primary(setting,stage),'descendant_erase',rank)[0]
            lines.append('__COT_PRIVATE_TEXT_00024__')
lines+=['','__COT_PRIVATE_TEXT_00025__','',
    '__COT_PRIVATE_TEXT_00026__','',
    '__COT_PRIVATE_TEXT_00027__','|---|---:|---:|---:|---:|---:|---:|---:|']
for setting,d in DATA.items():
    for stage,entries in d['stages'].items():
        for entry in entries[1:]:
            if not entry['n']:
                lines.append('__COT_PRIVATE_TEXT_00028__');continue
            scores=[mean(entry,method,32,'counterfactual_success') for method in ('descendant_swap','random_swap','shuffled_swap')]
            overlap=np.mean(entry['control_subspace_overlap']['32']['shuffled'])
            lines.append(f"|{setting}/{stage}|{entry['node_seed']}|{entry['n']}|"+'|'.join(f'{v*100:.1f}%' for v in scores)+f"|{entry['effective_rank_1e5']}|{overlap:.3f}|")
lines+=['','__COT_PRIVATE_TEXT_00029__','',
    '__COT_PRIVATE_TEXT_00030__','']
for setting,d in DATA.items():
    for example in d['examples']:
        if example['stage']!='L1_attention':continue
        lines.append('__COT_PRIVATE_TEXT_00031__')
lines+=['','__COT_PRIVATE_TEXT_00032__','']
for setting,d in DATA.items():
    checks=d['checks'];assert checks['embedding_and_tied_head_unchanged']
    assert checks['observer_margin_error']==0
    assert checks['embedding']['full_swap_vs_natural_donor_margin_error']<1e-4
    for stage in ('embedding','L1_attention'):
        assert checks[stage]['noop_margin_error']<1e-4 and checks[stage]['patched_residual_error']<1e-4
    donor_fraction=values(primary(setting,'embedding'),'no_op',0)[0]['donor_query_test_fraction']
    lines.append('__COT_PRIVATE_TEXT_00033__')
lines+=['','__COT_PRIVATE_TEXT_00034__', '',
    '__COT_PRIVATE_TEXT_00035__','']
(HERE/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
print(HERE/'REPORT.md')
