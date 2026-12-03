"""One key figure plus an evidence-calibrated report."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
DATA={g:json.loads((HERE/f'{g}.json').read_text()) for g in ('simple','hard')}
SCOPE='shared_strict_queries'
METHODS=['native','ffn_off','ridge_full','ridge_core','unitwise_full','unitwise_core','constant_norm_native']
LABELS=['Native','FFN off','Dense affine\nLN removed','Dense affine\nLN kept','Unitwise affine\nLN constant','Unitwise affine\nLN kept','Original GELU\nLN constant']
PRETTY={'native':'__COT_PRIVATE_TEXT_00000__','ffn_off':'__COT_PRIVATE_TEXT_00001__','ridge_full':'__COT_PRIVATE_TEXT_00002__','ridge_core':'__COT_PRIVATE_TEXT_00003__',
        'unitwise_full':'__COT_PRIVATE_TEXT_00004__','unitwise_core':'__COT_PRIVATE_TEXT_00005__',
        'constant_norm_native':'__COT_PRIVATE_TEXT_00006__','taylor_full':'__COT_PRIVATE_TEXT_00007__', 'taylor_core':'__COT_PRIVATE_TEXT_00008__'}

def records(g,scope=SCOPE):return DATA[g]['scopes'][scope]
def ba(g,role,method):return [r['roles'][role]['functional'][method]['constrained_ba'] for r in records(g)]
def readout(g,role,relation,method,fixed=False):
    key={'native':'native_post','ffn_off':'after_attention'}.get(method,method+'_post')
    field='native_decoder_fixed' if fixed else 'fresh'
    return [r['roles'][role]['relations'][relation][field][key]['auc'] for r in records(g)]
def avg(v):return float(np.mean(v))
def fmt(v):return f'{np.mean(v):.3f}'

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,2,figsize=(15,9),layout='constrained');x=np.arange(len(METHODS))
for j,(fixed,name) in enumerate([(False,'Fresh decoder'),(True,'Fixed native decoder')]):
    v=[readout('hard','source','descendants',m,fixed) for m in METHODS]
    ax[0,0].bar(x+(j-.5)*.36,np.mean(v,1),.36,yerr=np.std(v,1),capsize=2,label=name)
ax[0,0].set(xticks=x,xticklabels=LABELS,ylim=(.7,1.01),ylabel='Heldout-node AUROC',title='Hard source: reachable-descendant readout');ax[0,0].legend()
for j,role in enumerate(('source','target')):
    v=[ba('hard',role,m) for m in METHODS]
    ax[0,1].bar(x+(j-.5)*.36,np.mean(v,1),.36,yerr=np.std(v,1),capsize=2,label=role.title())
ax[0,1].set(xticks=x,xticklabels=LABELS,ylim=(.5,1.03),ylabel='YES/NO balanced accuracy',title='Hard: replace one heldout endpoint at L1');ax[0,1].legend()
for j,g in enumerate(('simple','hard')):
    v=[[r['joint_both_heldout'][m]['constrained_ba'] for r in records(g)] for m in METHODS]
    ax[1,0].bar(x+(j-.5)*.36,np.mean(v,1),.36,yerr=np.std(v,1),capsize=2,label=g.title())
ax[1,0].set(xticks=x,xticklabels=LABELS,ylim=(.3,1.05),ylabel='YES/NO balanced accuracy',title='Replace BOTH heldout endpoints (small test panels)');ax[1,0].legend()
for j,g in enumerate(('simple','hard')):
    v=[]
    for m in METHODS:
        key={'native':'native_post','ffn_off':'after_attention'}.get(m,m+'_post')
        v.append([r['roles']['source']['original_head']['successors'][key]['recall_at_true_k'] for r in records(g)])
    ax[1,1].bar(x+(j-.5)*.36,np.mean(v,1),.36,yerr=np.std(v,1),capsize=2,label=g.title())
ax[1,1].set(xticks=x,xticklabels=LABELS,ylim=(0,1.05),ylabel='Original-head successor recall@k',title='Source: successor retrieval (no fitted probe)');ax[1,1].legend()
fig.savefig(HERE/'ffn_role.png',dpi=170);plt.close(fig)

lines=['__COT_PRIVATE_TEXT_00009__','',
'__COT_PRIVATE_TEXT_00010__','',
'__COT_PRIVATE_TEXT_00011__','',
'__COT_PRIVATE_TEXT_00012__','',
'__COT_PRIVATE_TEXT_00013__','',
'__COT_PRIVATE_TEXT_00014__','',
'__COT_PRIVATE_TEXT_00015__',
'__COT_PRIVATE_TEXT_00016__','',
'__COT_PRIVATE_TEXT_00017__','',
'__COT_PRIVATE_TEXT_00018__','',
'__COT_PRIVATE_TEXT_00019__','',
'__COT_PRIVATE_TEXT_00020__','',
'__COT_PRIVATE_TEXT_00021__','|---|---|---|',
'__COT_PRIVATE_TEXT_00022__',
'__COT_PRIVATE_TEXT_00023__',
'__COT_PRIVATE_TEXT_00024__',
'__COT_PRIVATE_TEXT_00025__',
'__COT_PRIVATE_TEXT_00026__',
'__COT_PRIVATE_TEXT_00027__','',
'__COT_PRIVATE_TEXT_00028__','',
'__COT_PRIVATE_TEXT_00029__','',
'__COT_PRIVATE_TEXT_00030__','',
'__COT_PRIVATE_TEXT_00031__','|---|---:|---:|---:|---:|']
for m in METHODS:
    lines.append('| '+PRETTY[m]+' | '+' | '.join(fmt(ba(g,role,m)) for g in ('simple','hard') for role in ('source','target'))+' |')
lines+=['','__COT_PRIVATE_TEXT_00032__','',
'__COT_PRIVATE_TEXT_00033__','',
'__COT_PRIVATE_TEXT_00034__','',
'__COT_PRIVATE_TEXT_00035__','|---|---:|---:|']
for m in METHODS:
    lines.append('| '+PRETTY[m]+' | '+' | '.join(fmt([r['joint_both_heldout'][m]['constrained_ba'] for r in records(g)]) for g in ('simple','hard'))+' |')
lines+=['','__COT_PRIVATE_TEXT_00036__','',
'__COT_PRIVATE_TEXT_00037__','',
'__COT_PRIVATE_TEXT_00038__','',
'__COT_PRIVATE_TEXT_00039__','|---|---:|---:|']
for m in METHODS:
    lines.append('| '+PRETTY[m]+' | '+fmt(readout('hard','source','descendants',m))+' | '+fmt(readout('hard','source','descendants',m,True))+' |')
lines+=['','__COT_PRIVATE_TEXT_00040__','',
'__COT_PRIVATE_TEXT_00041__','',
'__COT_PRIVATE_TEXT_00042__','',
'__COT_PRIVATE_TEXT_00043__','',
'__COT_PRIVATE_TEXT_00044__','',
'__COT_PRIVATE_TEXT_00045__','|---|---:|---:|---:|---:|---:|']
for g in ('simple','hard'):
    for role,rel in [('target','ancestors'),('source','successors'),('source','descendants')]:
        lines.append(f'| {g}/{role}/{rel} | '+' | '.join(fmt(readout(g,role,rel,m)) for m in ('native','ridge_full','ridge_core','unitwise_full','unitwise_core'))+' |')
lines+=['','__COT_PRIVATE_TEXT_00046__','',
'__COT_PRIVATE_TEXT_00047__','',
'__COT_PRIVATE_TEXT_00048__','',
'__COT_PRIVATE_TEXT_00049__','|---|---:|---:|---:|---:|']
for m in ('ridge_full','ridge_core','unitwise_full','unitwise_core','constant_norm_native','taylor_full','taylor_core'):
    lines.append('| '+PRETTY[m]+' | '+' | '.join(fmt([r['roles'][role]['heldout_delta_reconstruction'][m]['r2'] for r in records(g)]) for g in ('simple','hard') for role in ('source','target'))+' |')
lines+=['','__COT_PRIVATE_TEXT_00050__','',
'__COT_PRIVATE_TEXT_00051__','',
'__COT_PRIVATE_TEXT_00052__','',
'__COT_PRIVATE_TEXT_00053__','',
'__COT_PRIVATE_TEXT_00054__','|---|---:|---:|']
for m in METHODS:
    key={'native':'native_post','ffn_off':'after_attention'}.get(m,m+'_post')
    lines.append('| '+PRETTY[m]+' | '+' | '.join(fmt([r['roles']['source']['original_head']['successors'][key]['recall_at_true_k'] for r in records(g)]) for g in ('simple','hard'))+' |')
lines+=['','__COT_PRIVATE_TEXT_00055__','',
'__COT_PRIVATE_TEXT_00056__','',
'__COT_PRIVATE_TEXT_00057__',
'__COT_PRIVATE_TEXT_00058__',
'__COT_PRIVATE_TEXT_00059__',
'__COT_PRIVATE_TEXT_00060__','',
'__COT_PRIVATE_TEXT_00061__','',
'__COT_PRIVATE_TEXT_00062__','']
(HERE/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
print('Wrote REPORT.md and ffn_role.png')
