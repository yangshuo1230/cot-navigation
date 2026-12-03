"""Matched continuation/interpolation analysis; no checkpoint selection on test."""
from pathlib import Path
from collections import defaultdict,Counter
import json
import statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).parent
E=json.loads((ROOT/'evidence.json').read_text(encoding='utf-8-sig'))
assert E['complete']
RUNS=E['runs']
MODES=('parent','short','long','endpoints')
LABEL={'parent':'__COT_PRIVATE_TEXT_00000__','short':'__COT_PRIVATE_TEXT_00001__','long':'__COT_PRIVATE_TEXT_00002__','endpoints':'__COT_PRIVATE_TEXT_00003__'}
CASES=['id','id_disconnected_pad32','train_length220','extrap_length292','wide32_branch2',
       'wide32_densityhalf','deep16_sameprompt','deep24','deep32','deep48','large64']
CN={'id':'__COT_PRIVATE_TEXT_00004__','id_disconnected_pad32':'__COT_PRIVATE_TEXT_00005__','train_length220':'__COT_PRIVATE_TEXT_00006__',
    'extrap_length292':'__COT_PRIVATE_TEXT_00007__','wide32_branch2':'__COT_PRIVATE_TEXT_00008__','wide32_densityhalf':'__COT_PRIVATE_TEXT_00009__',
    'deep16_sameprompt':'__COT_PRIVATE_TEXT_00010__','deep24':'__COT_PRIVATE_TEXT_00011__','deep32':'__COT_PRIVATE_TEXT_00012__',
    'deep48':'__COT_PRIVATE_TEXT_00013__','large64':'__COT_PRIVATE_TEXT_00014__'}


def stats(rows):
    n=len(rows)
    old=[r for r in rows if r['hop']<=3]
    new=[r for r in rows if r['hop']>3]
    partial=lambda a:{k:sum(bool(r[k]) for r in a)/len(a) for k in ('correct','execution_valid','trace_valid')}
    return {'n':n,**{k:sum(bool(r[k]) for r in rows)/n for k in
        ('correct','trace_valid','execution_valid','format_fail','limit')},
        'errors':dict(Counter(r['trace_error'] for r in rows if r['trace_error'])),
        'first_error_record0':sum(not r['trace_valid'] and r['valid_records']==0 for r in rows),
        'by_hop':{str(h):{'n':len(a),'accuracy':sum(r['correct'] for r in a)/len(a),
                         'execution_valid':sum(r['execution_valid'] for r in a)/len(a),
                         'trace_valid':sum(r['trace_valid'] for r in a)/len(a)}
                  for h in sorted(set(r['hop'] for r in rows)) for a in [[r for r in rows if r['hop']==h]]},
        'old_hops':partial(old),'new_hops':partial(new) if new else {}}


S={}
for key,run in RUNS.items():
    assert len(run['predictions'])==1760,(key,len(run['predictions']))
    assert len({(r['case'],r['index']) for r in run['predictions']})==1760
    groups=defaultdict(list)
    for row in run['predictions']:groups[row['case']].append(row)
    assert set(groups)==set(CASES)
    S[key]={c:stats(rows) for c,rows in groups.items()}
for p in ('bfs_state','dfs_state'):
    v=[E['continuation_verification'][p+'/'+m] for m in ('short','long','endpoints')]
    assert {x['step'] for x in v}=={5000}
    assert {x['queries_seen'] for x in v}=={320000}
    assert len({x['query_sampler_sha256'] for x in v})==1
    assert len({x['edge_rng_sha256'] for x in v})==1
    assert len({RUNS[p+'/'+m]['experiment']['parent_sha256'] for m in ('short','long','endpoints')})==1
    # Every arm's example identity/hop/label/prompt matches; do not compare
    # the original192-case audit directly to the current96-case subset.
    anchors={(r['case'],r['index']):(r['hop'],r['label'],r['prompt_len']) for r in RUNS[p+'/parent']['predictions']}
    for mode in ('short','long','endpoints'):
        now={(r['case'],r['index']):(r['hop'],r['label'],r['prompt_len']) for r in RUNS[p+'/'+mode]['predictions']}
        assert now==anchors
(ROOT/'summary.json').write_text(json.dumps(S,indent=2),encoding='utf-8')
(ROOT/'completion.json').write_text(json.dumps({'continuations':6,'additional_updates_each':5000,
    'frozen_controls':2,'eval_outputs':14080,'all_queries_and_edge_rng_matched':True,
    'heldout_interpolation_prompt_length':148},indent=2))


def pct(x):return f'{100*x:.2f}%'


def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])+'\n'


interp=table(['__COT_PRIVATE_TEXT_00015__','__COT_PRIVATE_TEXT_00016__','n','__COT_PRIVATE_TEXT_00017__','__COT_PRIVATE_TEXT_00018__','__COT_PRIVATE_TEXT_00019__'],
    [[p,LABEL[m],S[p+'/'+m]['id_disconnected_pad32']['n']]+[pct(S[p+'/'+m]['id_disconnected_pad32'][k])
      for k in ('correct','execution_valid','trace_valid')] for p in ('bfs_state','dfs_state') for m in MODES])
alltables=[]
for p in ('bfs_state','dfs_state'):
    alltables += ['## '+p+'__COT_PRIVATE_TEXT_00020__',
        table(['__COT_PRIVATE_TEXT_00021__']+[LABEL[m] for m in MODES],
            [[CN[c]]+[' / '.join(pct(S[p+'/'+m][c][k]) for k in ('correct','execution_valid','trace_valid'))
                      for m in MODES] for c in CASES])]
(ROOT/'ALL_CONDITIONS.md').write_text('\n'.join(alltables),encoding='utf-8')
hoplines=[]
for p in ('bfs_state','dfs_state'):
    for c in ('deep16_sameprompt','deep32','deep48'):
        hoplines += ['## '+p+' / '+CN[c]+'\n',table(['hop']+[LABEL[m] for m in MODES],
            [[h]+[' / '.join(pct(S[p+'/'+m][c]['by_hop'][h][k]) for k in ('accuracy','execution_valid')) for m in MODES]
             for h in S[p+'/parent'][c]['by_hop']])]
(ROOT/'BY_HOP.md').write_text('__COT_PRIVATE_TEXT_00022__'+'\n'.join(hoplines),encoding='utf-8')
urls=[(key,r['wandb_status']['url']) for key,r in RUNS.items() if r.get('wandb_status',{}).get('url')]
report='__COT_PRIVATE_TEXT_00023__'
(ROOT/'REPORT.md').write_text(report,encoding='utf-8')

plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10})
fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
lengths=[76,148,220,292];cases=['id','id_disconnected_pad32','train_length220','extrap_length292']
styles={'parent':('#999999',':'),'short':('#cd8832','-'),'long':('#4979ad','-'),'endpoints':('#329578','-')}
for i,p in enumerate(('bfs_state','dfs_state')):
    for j,(metric,title) in enumerate([('correct','__COT_PRIVATE_TEXT_00024__'),('execution_valid','__COT_PRIVATE_TEXT_00025__')]):
        ax=axes[i,j]
        for mode in MODES:
            color,ls=styles[mode]
            ax.plot(lengths,[100*S[p+'/'+mode][c][metric] for c in cases],marker='o',label=LABEL[mode],color=color,ls=ls)
        ax.set_xticks(lengths);ax.set_ylim(0,105);ax.axvspan(76,220,color='#329578',alpha=.05)
        ax.set_title(p+'__COT_PRIVATE_TEXT_00026__'+title);ax.set_xlabel('__COT_PRIVATE_TEXT_00027__');ax.set_ylabel('%');ax.legend(fontsize=9)
fig.savefig(ROOT/'interpolation.png',dpi=160);plt.close(fig)
print(interp)
print('ALL CONDITIONS')
print('\n'.join(alltables))
