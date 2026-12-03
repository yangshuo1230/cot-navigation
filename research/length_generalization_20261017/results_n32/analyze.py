"""Summarize frozen-model trajectory audits and extrapolation results."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import math
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).parent
META=json.loads((ROOT/'metadata.json').read_text())
ROWS=[json.loads(x) for x in (ROOT/'predictions.jsonl').read_text().splitlines()]
assert len(ROWS)==len({(r['model'],r['case'],r['index']) for r in ROWS})
sys.path.insert(0,str(ROOT.parent/'retrain_v3'/'src'))
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.protocols.dfs import dfs_search
from cot_navigation.protocols.bfs import bfs_search,first_expansion_order
from cot_navigation.protocols.render import render_steps
from trace_audit import validate_execution,self_test
tok=Tokenizer()
postprocess_checks=self_test(tok,dfs_search,bfs_search,render_steps,first_expansion_order)
INPUTS={(c,r['index']):r for c,rs in META['inputs'].items() for r in rs}
for r in ROWS:
    if r['protocol'] in ('dfs_state','bfs_state'):
        original=INPUTS[r['case'],r['index']]
        adj={v:[] for v in original['nodes']}
        for u,v in original['edges']:adj[original['nodes'][u]].append(original['nodes'][v])
        r['execution_valid']=validate_execution(r['trace_tokens'],r['pred'],adj,r['source'],r['target'],tok,r['protocol']=='bfs_state')
        assert not r['trace_valid'] or r['execution_valid']
        assert not r['execution_valid'] or r['correct']
    else:r['execution_valid']=r['trace_valid']
(ROOT/'postprocess_validation.json').write_text(json.dumps({'exhaustive_checks':postprocess_checks}))
GROUPS=defaultdict(list)
for row in ROWS:GROUPS[row['model'],row['case']].append(row)
for (model,case),rows in GROUPS.items():
    assert len(rows)==META['records'][case],(model,case,len(rows))
assert len(GROUPS)==89 and len(ROWS)==28736
(ROOT/'completion.json').write_text(json.dumps({'outputs':len(ROWS),'model_condition_groups':len(GROUPS),
    'all_expected_counts_verified':True,'duplicates':0},indent=2))
CASES=[x[0] for x in META['shapes']]
LABELS={'id':'__COT_PRIVATE_TEXT_00000__','id_disconnected_pad32':'__COT_PRIVATE_TEXT_00001__',
        'wide32_branch2':'__COT_PRIVATE_TEXT_00002__','wide32_densityhalf':'__COT_PRIVATE_TEXT_00003__',
        'deep16_sameprompt':'__COT_PRIVATE_TEXT_00004__','deep24':'__COT_PRIVATE_TEXT_00005__','deep32':'__COT_PRIVATE_TEXT_00006__',
        'deep48':'__COT_PRIVATE_TEXT_00007__','large64':'__COT_PRIVATE_TEXT_00008__','fixed0':'__COT_PRIVATE_TEXT_00009__'}
MODELS=['path','path_negative','dfs_state','bfs_state','dfs_nodes','bfs_nodes']


def rate(rows,key):return sum(bool(r[key]) for r in rows)/len(rows) if rows else None


def stats(rows):
    return {'n':len(rows),'answer_accuracy':rate(rows,'correct'),'trajectory_valid':rate(rows,'trace_valid'),
            'execution_valid':rate(rows,'execution_valid'),
            'answer_and_trace_valid':sum(r['correct'] and r['trace_valid'] for r in rows)/len(rows),
            'exact_reference':rate(rows,'exact_reference'),'format_fail':rate(rows,'format_fail'),
            'generation_limit':rate(rows,'limit'),
            'gold_over_context':sum(not r['reference_fits_context'] for r in rows),
            'mean_generated_tokens':float(np.mean([r['generated_trace_len'] for r in rows])),
            'mean_reference_tokens':float(np.mean([r['reference_trace_len'] for r in rows])),
            'yes_recall':rate([r for r in rows if r['label']==1],'correct'),
            'no_recall':rate([r for r in rows if r['label']==0],'correct'),
            'errors':dict(Counter(r['trace_error'] for r in rows if r['trace_error'])),
            'by_hop':{str(h):{'n':len(a),'answer_accuracy':rate(a,'correct'),
                             'trajectory_valid':rate(a,'trace_valid')}
                      for h in sorted(set(r['hop'] for r in rows))
                      for a in [[r for r in rows if r['hop']==h]]},
            'within_training_hops':{'n':len(a:=[r for r in rows if r['hop']<=3]),
                                    'answer_accuracy':rate(a,'correct'),'trajectory_valid':rate(a,'trace_valid')},
            'new_hops':{'n':len(a:=[r for r in rows if r['hop']>3]),
                        'answer_accuracy':rate(a,'correct'),'trajectory_valid':rate(a,'trace_valid')}}


SUMMARY={model:{case:stats(rows) for (m,case),rows in GROUPS.items() if m==model}
         for model in sorted(set(m for m,c in GROUPS))}
(ROOT/'summary.json').write_text(json.dumps(SUMMARY,indent=2),encoding='utf-8')
paired={}
for model in SUMMARY:
    if not model.startswith('context/'):continue
    first={r['index']:r for r in GROUPS[model,'id']}
    padding={r['index']:r for r in GROUPS[model,'id_disconnected_pad32']}
    assert first.keys()==padding.keys()
    for index,a in first.items():
        b=padding[index]
        assert all(a[k]==b[k] for k in ('source','target','label','hop','reference_trace_len'))
    paired[model]={'n':len(first),'answer_lost':sum(a['correct'] and not padding[i]['correct'] for i,a in first.items()),
                   'answer_gained':sum(not a['correct'] and padding[i]['correct'] for i,a in first.items()),
                   'reference_lengths_unchanged':True}
(ROOT/'paired_padding_control.json').write_text(json.dumps(paired,indent=2))


def pct(value):return '__COT_PRIVATE_TEXT_00010__' if value is None else f'{value*100:.2f}%'


def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])+'\n'


context=table(['__COT_PRIVATE_TEXT_00011__','n']+MODELS,
    [[LABELS[c],META['records'][c]]+[pct(SUMMARY['context/'+m][c]['answer_accuracy']) for m in MODELS] for c in CASES])
trajectory=table(['__COT_PRIVATE_TEXT_00012__','__COT_PRIVATE_TEXT_00013__','__COT_PRIVATE_TEXT_00014__','__COT_PRIVATE_TEXT_00015__','__COT_PRIVATE_TEXT_00016__','__COT_PRIVATE_TEXT_00017__','__COT_PRIVATE_TEXT_00018__'],
    [[m,192]+[pct(SUMMARY['context/'+m]['id'][k]) for k in
             ('answer_accuracy','trajectory_valid','execution_valid','answer_and_trace_valid','exact_reference')] for m in MODELS])
fixed=table(['__COT_PRIVATE_TEXT_00019__','n','__COT_PRIVATE_TEXT_00020__','__COT_PRIVATE_TEXT_00021__','__COT_PRIVATE_TEXT_00022__','__COT_PRIVATE_TEXT_00023__','__COT_PRIVATE_TEXT_00024__'],
    [[m.split('/')[1],SUMMARY[m]['fixed0']['n']]+[pct(SUMMARY[m]['fixed0'][k]) for k in
             ('answer_accuracy','trajectory_valid','execution_valid','answer_and_trace_valid','exact_reference')]
     for m in SUMMARY if m.startswith('fixed/') and m!='fixed/direct'])
bfs=table(['__COT_PRIVATE_TEXT_00025__','__COT_PRIVATE_TEXT_00026__','__COT_PRIVATE_TEXT_00027__','__COT_PRIVATE_TEXT_00028__','__COT_PRIVATE_TEXT_00029__','__COT_PRIVATE_TEXT_00030__','__COT_PRIVATE_TEXT_00031__','__COT_PRIVATE_TEXT_00032__','__COT_PRIVATE_TEXT_00033__'],
    [[LABELS[c]]+[pct(SUMMARY['context/bfs_state'][c][k]) for k in ('answer_accuracy','trajectory_valid','execution_valid')]+
     [pct(SUMMARY['context/bfs_state'][c][region]['answer_accuracy']) for region in ('within_training_hops','new_hops')]+
     [pct(SUMMARY['context/bfs_state'][c][k]) for k in ('format_fail','generation_limit')]+
     [SUMMARY['context/bfs_state'][c]['gold_over_context']] for c in CASES])
hop_lines=[]
for c in CASES:
    hop_lines += ['## '+LABELS[c]+'\n',table(['hop','n','__COT_PRIVATE_TEXT_00034__','__COT_PRIVATE_TEXT_00035__','__COT_PRIVATE_TEXT_00036__','__COT_PRIVATE_TEXT_00037__','__COT_PRIVATE_TEXT_00038__'],
        [[h,v['n'],pct(v['answer_accuracy']),pct(v['trajectory_valid']),
          pct(SUMMARY['context/dfs_state'][c]['by_hop'][h]['answer_accuracy']),
          pct(SUMMARY['context/dfs_state'][c]['by_hop'][h]['trajectory_valid']),
          pct(SUMMARY['context/path_negative'][c]['by_hop'][h]['answer_accuracy'])]
         for h,v in SUMMARY['context/bfs_state'][c]['by_hop'].items()])]
(ROOT/'BY_HOP.md').write_text('\n'.join(hop_lines),encoding='utf-8')

bins=[(0,32),(33,64),(65,128),(129,256),(257,512),(513,1024),(1025,4096),(4097,100000)]
lengthlines=['__COT_PRIVATE_TEXT_00039__',
    '__COT_PRIVATE_TEXT_00040__']
for m in MODELS:
    lengthlines += ['## '+m+'\n',table(['__COT_PRIVATE_TEXT_00041__','n','__COT_PRIVATE_TEXT_00042__','__COT_PRIVATE_TEXT_00043__','__COT_PRIVATE_TEXT_00044__'],
        [[f'{lo}..{hi}',len(a),pct(rate(a,'correct')),pct(rate(a,'trace_valid')),pct(rate(a,'limit'))]
         for lo,hi in bins for a in [[r for r in ROWS if r['model']=='context/'+m and lo<=r['reference_trace_len']<=hi]] if a])]
(ROOT/'BY_TRACE_LENGTH.md').write_text('\n'.join(lengthlines),encoding='utf-8')

# Detailed reproducible failure cases, with the expected state at the first
# invalid record reconstructed from the model's OWN preceding legal actions.
names=['<PAD>','<EOS>','<EDGE>','<QUERY>','|',';','<YES>','<NO>','<PUSH>','<POP>','<FOUND>','<EXHAUST>','<WALK>','<DOT>']+[f'<V{i}>' for i in range(256)]
decode=lambda ids:' '.join(names[i] for i in ids)
examples=[]
for model,case,kind in [('context/bfs_state','id','correct_but_invalid'),
                        ('context/bfs_state','id_disconnected_pad32','correct_but_invalid'),
                        ('context/bfs_state','wide32_branch2','correct_but_invalid'),
                        ('context/bfs_state','deep48','correct_but_invalid'),
                        ('context/dfs_state','id_disconnected_pad32','invalid'),
                        ('context/path_negative','deep48','invalid')]:
    selected=next((r for r in GROUPS[model,case] if not r['trace_valid'] and (kind!='correct_but_invalid' or r['correct'])),None)
    if selected is None:continue
    source=next(x for x in META['inputs'][case] if x['index']==selected['index'])
    prompt=[t for u,v in source['edges'] for t in (2,source['nodes'][u],source['nodes'][v])]+[3,selected['source'],selected['target'],4]
    snippet={'model':model,'case':case,'record':selected,'input':source,'prompt_text':decode(prompt)}
    if selected['protocol'].endswith('_state'):
        records=[];start=0
        for end,t in enumerate(selected['trace_tokens']):
            if t==5:records.append(selected['trace_tokens'][start:end]);start=end+1
        n=selected.get('valid_records',0) or 0
        frontier,vis=[selected['source']],[selected['source']]
        fifo=selected['protocol']=='bfs_state'
        for rec in records[:n]:
            action=rec[rec.index(4,rec.index(4,rec.index(4)+1)+1)+1:]
            if action[0]==8:frontier.append(action[1]);vis.append(action[1])
            elif action[0]==9:frontier.pop(0 if fifo else -1)
        adj={v:[] for v in source['nodes']}
        for u,v in source['edges']:adj[source['nodes'][u]].append(source['nodes'][v])
        cur=frontier[0] if fifo else frontier[-1]
        snippet['first_bad_record_index']=n
        snippet['first_bad_record_text']=decode(records[n]) if n<len(records) else '<no complete record>'
        snippet['expected_before_record']={'frontier':decode(frontier),'visited':decode(vis),
                                          'candidate_set':decode(sorted(set(adj[cur])-set(vis)))}
    examples.append(snippet)
(ROOT/'FAILURE_EXAMPLES.json').write_text(json.dumps(examples,indent=2),encoding='utf-8')
exampletext=['__COT_PRIVATE_TEXT_00045__','__COT_PRIVATE_TEXT_00046__']
for e in examples:
    r=e['record'];exampletext += ['## '+e['model']+' / '+e['case']+'\n',
        '__COT_PRIVATE_TEXT_00047__',
        '__COT_PRIVATE_TEXT_00048__'+e['prompt_text']+'\n```\n']
    if 'first_bad_record_text' in e:
        exampletext += ['__COT_PRIVATE_TEXT_00049__',
            '__COT_PRIVATE_TEXT_00050__'+e['first_bad_record_text']+'\n```\n',
            '__COT_PRIVATE_TEXT_00051__'+json.dumps(e['expected_before_record'],ensure_ascii=False,indent=2)+'\n```\n']
    else:exampletext += ['__COT_PRIVATE_TEXT_00052__'+decode(r['trace_tokens'])+'\n```\n']
(ROOT/'FAILURE_EXAMPLES.md').write_text('\n'.join(exampletext),encoding='utf-8')

report='__COT_PRIVATE_TEXT_00053__'
(ROOT/'REPORT.md').write_text(report,encoding='utf-8')

plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10})
fig,axes=plt.subplots(1,3,figsize=(19,6),layout='constrained')
matrix=np.array([[SUMMARY['context/'+m][c]['answer_accuracy']*100 for m in MODELS] for c in CASES])
im=axes[0].imshow(matrix,vmin=0,vmax=100,cmap='YlGnBu',aspect='auto')
axes[0].set_xticks(range(6),['Path','__COT_PRIVATE_TEXT_00054__','__COT_PRIVATE_TEXT_00055__','__COT_PRIVATE_TEXT_00056__','__COT_PRIVATE_TEXT_00057__','__COT_PRIVATE_TEXT_00058__'],rotation=40,ha='right')
axes[0].set_yticks(range(len(CASES)),[LABELS[c] for c in CASES]);axes[0].set_title('__COT_PRIVATE_TEXT_00059__')
for i in range(len(CASES)):
    for j in range(6):axes[0].text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',color='white' if matrix[i,j]>65 else 'black',fontsize=8)
for ax,case in zip(axes[1:],['deep16_sameprompt','deep48']):
    for model,metric,label,color,ls in [('bfs_state','answer_accuracy','__COT_PRIVATE_TEXT_00060__','#347eac','-'),
                                        ('bfs_state','trajectory_valid','__COT_PRIVATE_TEXT_00061__','#347eac','--'),
                                        ('dfs_state','answer_accuracy','__COT_PRIVATE_TEXT_00062__','#cd8730','-'),
                                        ('dfs_state','trajectory_valid','__COT_PRIVATE_TEXT_00063__','#cd8730','--')]:
        d=SUMMARY['context/'+model][case]['by_hop'];h=list(map(int,d))
        ax.plot(h,[d[str(x)][metric]*100 for x in h],marker='o',label=label,color=color,ls=ls)
    ax.axvline(3.5,color='gray',ls=':');ax.set_ylim(0,105);ax.set_xticks(h);ax.set_xlabel('__COT_PRIVATE_TEXT_00064__')
    ax.set_title(LABELS[case]+'__COT_PRIVATE_TEXT_00065__');ax.legend(fontsize=9)
fig.savefig(ROOT/'length_generalization.png',dpi=160);plt.close(fig)
print(context)
print(trajectory)
print(fixed)
print(bfs)
