"""Summaries separate complete state validity from sampled action execution."""
from pathlib import Path
import csv,json,gzip
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sys
sys.path.insert(0,str(Path.cwd()/'src'))
from cot_navigation.config import load_config
from cot_navigation.data.dataset import ParametricWorld
from cot_navigation.protocols.tokenizer import Tokenizer

OUT=Path.cwd()/'research/fixed100_legality_20261022'
PROTOCOLS=('path','dfs_nodes','bfs_nodes','dfs_state','bfs_state')
results={}
table=[]
for setting in ('simple','hard'):
    for protocol in PROTOCOLS:
        r=json.loads((OUT/f'{setting}_{protocol}.json').read_text());results[f'{setting}_{protocol}']=r
        full=r['summaries']['full_test_semantic']
        cfg=load_config([Path(r['run'])/'resolved_config.yaml']);tok=Tokenizer.from_config(cfg)
        world=ParametricWorld(Path(cfg.data.root)/'main-seed0');nodes=world.node_vocab_ids(tok)
        adjacency={nodes[u]:set(nodes[v] for v in vs) for u,vs in enumerate(world.adj())}
        detail_counts=Counter()
        order_counts=Counter()
        with gzip.open(OUT/f'{setting}_{protocol}_full_test_semantic.jsonl.gz','rt') as f:
            records=[json.loads(x) for x in f]
        def printed_valid(rec):
            a=rec['audit'];error=a['first_error']
            if a.get('prefix_valid_records',0)<1:return False
            if 'local_path_prefix_legal' in a:return bool(a['local_path_prefix_legal'])
            return error is None or error['kind'] in ('legal_prefix_stopped','missing_terminal','terminal_answer_mismatch')
        full['all']['printed_steps_semantic_valid']=sum(printed_valid(rec) for rec in records)
        full['all']['printed_steps_semantic_valid_rate']=full['all']['printed_steps_semantic_valid']/len(records)
        for rec in records:
            for key,value in rec['audit'].get('protocol_errors',{}).items():
                if value:order_counts[key+'_queries']+=1
            error=rec['audit']['first_error']
            if error and error['kind']=='candidate_mismatch':
                detail=error.get('detail',{})
                detail_counts['at_goal' if detail.get('current')==nodes[rec['target']] else 'before_goal']+=1
                if detail.get('missing'):detail_counts['missing_candidates']+=1
                if detail.get('extra'):detail_counts['extra_candidates']+=1
                extra=set(detail.get('extra',[]));current=detail.get('current')
                if extra-set(adjacency.get(current,())):detail_counts['extra_nonedge_candidates']+=1
                if extra&set(detail.get('visited',[])):detail_counts['extra_visited_candidates']+=1
                action=detail.get('shown_action',[])
                if len(action)==2 and action[0]==tok.id('<PUSH>'):
                    if action[1] not in adjacency.get(current,set()):detail_counts['nonedge_push_at_first_candidate_error']+=1
                    if action[1] in detail.get('visited',[]):detail_counts['revisited_push_at_first_candidate_error']+=1
        r['candidate_first_error_details']=dict(detail_counts)
        r['__COT_PRIVATE_TEXT_00000__']=dict(order_counts)
        row=dict(setting=setting,protocol=protocol,checkpoint_step=r['checkpoint_step'],
            **{k:full['all'][k] for k in ('n','semantic_valid','protocol_valid','semantic_valid_rate','protocol_valid_rate','early_censored','interrupted')},
            positive_n=full['positive']['n'],positive_valid=full['positive']['protocol_valid'],
            negative_n=full['negative']['n'],negative_valid=full['negative']['protocol_valid'])
        row['printed_steps_valid']=full['all']['printed_steps_semantic_valid']
        row['printed_steps_valid_rate']=full['all']['printed_steps_semantic_valid_rate']
        table.append(row)
with (OUT/'legality_summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
write=lambda path,obj:path.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
write(OUT/'summary.json',results)

fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
for ax,setting in zip(axes,('simple','hard')):
    x=np.arange(5)
    semantic=[100*results[f'{setting}_{p}']['summaries']['full_test_semantic']['all']['printed_steps_semantic_valid_rate'] for p in PROTOCOLS]
    strict=[100*results[f'{setting}_{p}']['summaries']['full_test_semantic']['all']['protocol_valid_rate'] for p in PROTOCOLS]
    ax.bar(x-.17,semantic,.34,label='All printed steps valid',color='#4c83b8')
    bars=ax.bar(x+.17,strict,.34,label='Complete protocol + answer',color='#d98c36')
    for rect,value in zip(bars,strict):ax.text(rect.get_x()+rect.get_width()/2,value+1,f'{value:.1f}',ha='center',fontsize=9)
    ax.set(title=f'{setting.title()} fixed DAG, N100',ylabel='Queries (%)',
        xticks=x,xticklabels=[p.replace('_','\n') for p in PROTOCOLS],ylim=(0,110))
    ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
fig.savefig(OUT/'complete_legality.png',dpi=180);plt.close(fig)

paragraphs=['__COT_PRIVATE_TEXT_00001__','',
    '__COT_PRIVATE_TEXT_00002__',
    '__COT_PRIVATE_TEXT_00003__',
    '__COT_PRIVATE_TEXT_00004__',
    '__COT_PRIVATE_TEXT_00005__','',
    '__COT_PRIVATE_TEXT_00006__','',
    '__COT_PRIVATE_TEXT_00007__',
    '|---|---|---:|---:|---:|---:|---:|---:|']
for r in table:
    paragraphs.append('__COT_PRIVATE_TEXT_00008__')
paragraphs+=['','__COT_PRIVATE_TEXT_00009__','',
    '__COT_PRIVATE_TEXT_00010__',
    '__COT_PRIVATE_TEXT_00011__',
    '__COT_PRIVATE_TEXT_00012__',
    '__COT_PRIVATE_TEXT_00013__',
    '__COT_PRIVATE_TEXT_00014__',
    '__COT_PRIVATE_TEXT_00015__','',
    '__COT_PRIVATE_TEXT_00016__','',
    '__COT_PRIVATE_TEXT_00017__','',
    '__COT_PRIVATE_TEXT_00018__','',
    '__COT_PRIVATE_TEXT_00019__',
    '__COT_PRIVATE_TEXT_00020__',
    '__COT_PRIVATE_TEXT_00021__',
    '__COT_PRIVATE_TEXT_00022__','',
    '__COT_PRIVATE_TEXT_00023__',
    '__COT_PRIVATE_TEXT_00024__','',
    '__COT_PRIVATE_TEXT_00025__','']
for setting in ('simple','hard'):
    for p in ('dfs_state','bfs_state'):
        r=results[f'{setting}_{p}'];errors=r['summaries']['full_test_semantic']['all']['first_errors']
        paragraphs.append(f"* {setting} {p}: "+', '.join(f'{k}={v}' for k,v in sorted(errors.items(),key=lambda z:-z[1])))
        paragraphs.append('__COT_PRIVATE_TEXT_00026__'+json.dumps(r['candidate_first_error_details'],ensure_ascii=False))
        paragraphs.append('__COT_PRIVATE_TEXT_00027__'+json.dumps(r['__COT_PRIVATE_TEXT_00028__'],ensure_ascii=False))
paragraphs+=['','__COT_PRIVATE_TEXT_00029__','',
    '__COT_PRIVATE_TEXT_00030__',
    '__COT_PRIVATE_TEXT_00031__','',
    '__COT_PRIVATE_TEXT_00032__',
    '|---|---|---:|---:|---:|']
for setting in ('simple','hard'):
    for p in ('dfs_state','bfs_state'):
        s=results[f'{setting}_{p}']['summaries']['action_panel'];n=s['all']['n']
        paragraphs.append(f"| {setting} | {p} | {n} | {s['full_state_on_same_panel']['protocol_valid']}/{n} | {s['all']['protocol_valid']}/{n} |")
paragraphs+=['','__COT_PRIVATE_TEXT_00033__','']
for setting in ('simple','hard'):
    for p in ('dfs_state','bfs_state'):
        r=results[f'{setting}_{p}'];examples=[e for e in r['examples'] if e['mode']=='full_test_semantic']
        if not examples:continue
        e=examples[0]
        paragraphs += ['__COT_PRIVATE_TEXT_00034__','',
            '__COT_PRIVATE_TEXT_00035__'+json.dumps(e['first_error'],ensure_ascii=False)+'`','',
            '```text','__COT_PRIVATE_TEXT_00036__'+e['previous_record'],'__COT_PRIVATE_TEXT_00037__'+e['bad_record'],'```','']
if (OUT/'nonedge_push_example.json').exists():
    ex=json.loads((OUT/'nonedge_push_example.json').read_text())
    paragraphs+=['__COT_PRIVATE_TEXT_00038__','',
        '__COT_PRIVATE_TEXT_00039__','',
        '```text','__COT_PRIVATE_TEXT_00040__',
        '__COT_PRIVATE_TEXT_00041__'+', '.join(ex['actual_successors']),
        '__COT_PRIVATE_TEXT_00042__'+(', '.join(ex['expected_unvisited']) or '__COT_PRIVATE_TEXT_00043__'),
        '__COT_PRIVATE_TEXT_00044__'+', '.join(ex['shown_candidates']),
        '__COT_PRIVATE_TEXT_00045__'+ex['push'],'```','',
        '__COT_PRIVATE_TEXT_00046__','']
paragraphs+=['__COT_PRIVATE_TEXT_00047__','',
    '__COT_PRIVATE_TEXT_00048__',
    '__COT_PRIVATE_TEXT_00049__',
    '__COT_PRIVATE_TEXT_00050__',
    '__COT_PRIVATE_TEXT_00051__',
    '__COT_PRIVATE_TEXT_00052__',
    '__COT_PRIVATE_TEXT_00053__',
    '__COT_PRIVATE_TEXT_00054__',
    '__COT_PRIVATE_TEXT_00055__',
    '__COT_PRIVATE_TEXT_00056__']
(OUT/'REPORT.md').write_text('\n'.join(paragraphs)+'\n')
print('Report, CSV, summary and key figure saved.')
