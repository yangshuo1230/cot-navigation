"""Build one report and one key figure from compact, reproducible audit data."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

HERE = Path(__file__).resolve().parent
doc = json.loads((HERE/'results.json').read_text())
assert doc['version']==2 and len(doc['seeds'])==4
control = json.loads((HERE/'reference_control.json').read_text())
histories = json.loads((HERE/'history_diversity.json').read_text())
official = json.loads((HERE.parent/'navigation_results_check_20261027/summary.json').read_text())['simple']
world = json.loads((HERE.parent/'fixed_navigation_v5_20261026/data/n80_g0.json').read_text())
panels = ['short_test','long_AA_test','long_TA_test','long_AT_test','long_TT_test']
labels = ['__COT_PRIVATE_TEXT_00000__','__COT_PRIVATE_TEXT_00001__','__COT_PRIVATE_TEXT_00002__','__COT_PRIVATE_TEXT_00003__','__COT_PRIVATE_TEXT_00004__']
seeds = doc['seeds']
first = [dict(seed=s['seed'],**f) for s in seeds for f in s['first_failures']]
candidate = [f for f in first if f['kind']=='candidate_error']
flags = Counter(k for f in candidate for k,v in f['flags'].items() if v)
actions = Counter(f['expected_action']+'->'+f['shown_action'] for f in first if f['kind']=='illegal_action')
phase = {}
for p in ['root','fresh_pushed','revisit']:
    phase[p] = {k:sum(x['candidate_phase'][p][k] for s in seeds for x in s['panels'].values()) for k in ['n','bad']}
    phase[p]['nonempty'] = {k:sum(x['candidate_phase_nonempty'][p][k] for s in seeds for x in s['panels'].values()) for k in ['n','bad']}
by_panel = {}
for panel in panels:
    fs = [f for f in first if f['panel']==panel]
    cs = [f for f in fs if f['kind']=='candidate_error']
    by_panel[panel] = dict(first_errors=dict(Counter(f['kind'] for f in fs)),
                          candidate_flags=dict(Counter(k for f in cs for k,v in f['flags'].items() if v)),
                          candidate_at_goal=sum(f['at_goal'] for f in cs),
                          illegal_action_pairs=dict(Counter(f['expected_action']+'->'+f['shown_action'] for f in fs if f['kind']=='illegal_action')))
reach = []
for source in range(world['n_nodes']):
    seen = {source}
    todo = [source]
    for u in todo:
        for v in world['adj'][u]:
            if v not in seen:
                seen.add(v)
                todo.append(v)
    reach.append(seen)
missing_useful = sum(any(f['target'] in reach[v] for v in set(f['expected'])-set(f['shown'])) for f in candidate)
patterns = {k:sum(bool(f[k]) for f in candidate) for k in ['at_goal','stale_previous_list','full_unfiltered_adjacency','missing_target','missing_all_eligible']}
patterns['empty_instead_nonempty']=sum(bool(f['expected']) and not f['shown'] for f in candidate)
patterns['empty_instead_nonempty_not_at_goal']=sum(bool(f['expected']) and not f['shown'] and not f['at_goal'] for f in candidate)
patterns['partial_omission_without_extra_or_duplicate']=sum(f['flags']['missing'] and bool(f['shown']) and not any(v for k,v in f['flags'].items() if k!='missing') for f in candidate)
summary = dict(n_generated=4*sum(official['dfs_state']['panels'][p]['n'] for p in panels),
               first_error_counts=dict(Counter(f['kind'] for f in first)),candidate_n=len(candidate),
               candidate_flags=dict(flags),candidate_patterns=patterns,
               missing_goal_reachable_successor=missing_useful,
               candidate_answer_correct=sum(f['answer_correct'] for f in candidate),
               candidate_phase=phase,action_errors=dict(actions),by_panel=by_panel,
               training=seeds[0]['train'],training_uniform_control=control,training_histories=histories,
               greedy_diversity=[{k:v for k,v in s['greedy_root_diversity'].items() if k!='per_source'} for s in seeds],
               greedy_negative_diversity=[s['greedy_negative_root_diversity'] for s in seeds],
               original_count_differences=[dict(seed=s['seed'],panels={p:x['original_count_differences'] for p,x in s['panels'].items() if x['original_count_differences']}) for s in seeds])
(HERE/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')


def pct(x):
    return f'{100*x:.2f}%'


def node(v):
    return f'V{world["node_names"][v]}' if v>=0 else f'token_id={-v-1}'


def names(values):
    return '['+', '.join(map(node,values))+']'


lines = ['__COT_PRIVATE_TEXT_00005__', '',
    '__COT_PRIVATE_TEXT_00006__', '',
    '__COT_PRIVATE_TEXT_00007__', '',
    '__COT_PRIVATE_TEXT_00008__', '',
    '__COT_PRIVATE_TEXT_00009__',
    '|---|---:|---:|---:|---:|---:|---:|']
for p,label in zip(panels,labels):
    s = official['dfs_state']['panels'][p]
    vals = [official[k]['panels'][p]['ba']['mean'] for k in ['direct','dfs_state','dfs_nodes']]
    vals += [s[k]['mean'] for k in ['trace_valid_rate','positive_trace_valid_rate','negative_trace_valid_rate']]
    lines.append('|'+label+'|'+'|'.join(map(pct,vals))+'|')
lines += ['', '__COT_PRIVATE_TEXT_00010__', '',
    '__COT_PRIVATE_TEXT_00011__',
    '__COT_PRIVATE_TEXT_00012__',
    '__COT_PRIVATE_TEXT_00013__', '',
    '__COT_PRIVATE_TEXT_00014__', '',
    '__COT_PRIVATE_TEXT_00015__', '',
    '__COT_PRIVATE_TEXT_00016__',
    '|---|---:|---:|---:|---:|']
for s in seeds:
    d=s['greedy_root_diversity']
    lines.append('__COT_PRIVATE_TEXT_00017__')
lines += ['', '__COT_PRIVATE_TEXT_00018__', '',
    '__COT_PRIVATE_TEXT_00019__',
    '|---|---:|---:|---:|']
for p,label in zip(panels,labels):
    n = official['dfs_state']['panels'][p]['n']
    model_body=np.mean([s['panels'][p]['matches'].get('body_exact',0)/n for s in seeds])
    model_order=np.mean([s['panels'][p]['matches'].get('push_order_exact',0)/n for s in seeds])
    ref=control['panels'][p]
    lines.append(f"|{label}|{pct(model_body)}|{pct(ref['body_exact']/ref['n'])}|{pct(model_order)}|")
lines += ['', '__COT_PRIVATE_TEXT_00020__', '',
    '__COT_PRIVATE_TEXT_00021__', '',
    '__COT_PRIVATE_TEXT_00022__', '',
    '__COT_PRIVATE_TEXT_00023__',
    '|---|---:|---:|']
flag_names={'missing':'__COT_PRIVATE_TEXT_00024__','extra_non_neighbor':'__COT_PRIVATE_TEXT_00025__','extra_visited_neighbor':'__COT_PRIVATE_TEXT_00026__','duplicate':'__COT_PRIVATE_TEXT_00027__','outside_graph':'__COT_PRIVATE_TEXT_00028__','unclosed':'__COT_PRIVATE_TEXT_00029__'}
for k,label in flag_names.items():
    lines.append(f'|{label}|{flags[k]}|{pct(flags[k]/len(candidate))}|')
lines += ['',
    '__COT_PRIVATE_TEXT_00030__',
    '__COT_PRIVATE_TEXT_00031__',
    '__COT_PRIVATE_TEXT_00032__',
    '__COT_PRIVATE_TEXT_00033__',
    '__COT_PRIVATE_TEXT_00034__', '',
    '__COT_PRIVATE_TEXT_00035__',
    '|---|---:|---:|']
for p,label in [('root','__COT_PRIVATE_TEXT_00036__'),('fresh_pushed','__COT_PRIVATE_TEXT_00037__'),('revisit','__COT_PRIVATE_TEXT_00038__')]:
    z=phase[p]; nz=z['nonempty']
    lines.append(f"|{label}|{z['bad']}/{z['n']} = {pct(z['bad']/z['n'])}|{nz['bad']}/{nz['n']} = {pct(nz['bad']/nz['n'])}|")
lines += ['', '__COT_PRIVATE_TEXT_00039__', '',
    '__COT_PRIVATE_TEXT_00040__', '',
    '__COT_PRIVATE_TEXT_00041__', '|---|---:|---:|']
for k,v in Counter(summary['first_error_counts']).most_common():
    lines.append(f'|{k}|{v}|')
lines += ['', '__COT_PRIVATE_TEXT_00042__'+json.dumps(dict(actions),ensure_ascii=False)+'__COT_PRIVATE_TEXT_00043__', '',
    '__COT_PRIVATE_TEXT_00044__', '',
    '__COT_PRIVATE_TEXT_00045__', '']
for key in ['missing','extra_visited_neighbor','extra_non_neighbor','duplicate']:
    eligible=[f for f in candidate if f['flags'].get(key) and not f['at_goal']]
    if not eligible:
        continue
    # Prefer a single, small, unambiguous error over an enormous state dump.
    f=min(eligible,key=lambda f:(sum(f['flags'].values())>1,len(f['visited']),f['record']))
    lines += ['__COT_PRIVATE_TEXT_00046__', '',
        '__COT_PRIVATE_TEXT_00047__',
        '__COT_PRIVATE_TEXT_00048__',
        '__COT_PRIVATE_TEXT_00049__', '']
lines += ['__COT_PRIVATE_TEXT_00050__', '',
    '__COT_PRIVATE_TEXT_00051__',
    '__COT_PRIVATE_TEXT_00052__',
    '__COT_PRIVATE_TEXT_00053__',
    '__COT_PRIVATE_TEXT_00054__']
(HERE/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

font_path=Path('__COT_PRIVATE_TEXT_00055__')
if font_path.exists():
    plt.rcParams['font.family']=FontProperties(fname=str(font_path)).get_name()
plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(2,2,figsize=(13,9),layout='constrained')
x=np.arange(5)
for k,style in [('direct',dict(marker='o')),('dfs_state',dict(marker='s')),('dfs_nodes',dict(marker='^'))]:
    ax[0,0].plot(x,[100*official[k]['panels'][p]['ba']['mean'] for p in panels],label=k,**style)
ax[0,0].plot(x,[100*official['dfs_state']['panels'][p]['trace_valid_rate']['mean'] for p in panels],':s',label='__COT_PRIVATE_TEXT_00056__')
ax[0,0].set(xticks=x,xticklabels=labels,ylim=(40,102),ylabel='%',title='__COT_PRIVATE_TEXT_00057__')
ax[0,0].legend(fontsize=8)
shown=['missing','extra_non_neighbor','extra_visited_neighbor','duplicate']
ax[0,1].barh([flag_names[k] for k in shown],[100*flags[k]/len(candidate) for k in shown],color=['#df8c45','#9467bd','#4d9f91','#6686bf'])
ax[0,1].invert_yaxis()
ax[0,1].set(xlabel='__COT_PRIVATE_TEXT_00058__',title='__COT_PRIVATE_TEXT_00059__')
for i,k in enumerate(shown):
    ax[0,1].text(100*flags[k]/len(candidate)+1,i,str(flags[k]),va='center')
err=Counter(summary['first_error_counts'])
error_labels={'candidate_error':'__COT_PRIVATE_TEXT_00060__','illegal_action':'__COT_PRIVATE_TEXT_00061__','visited_mismatch':'__COT_PRIVATE_TEXT_00062__','stack_mismatch':'__COT_PRIVATE_TEXT_00063__','bad_action':'__COT_PRIVATE_TEXT_00064__','push_not_first_candidate':'__COT_PRIVATE_TEXT_00065__','missing_terminal':'__COT_PRIVATE_TEXT_00066__','missing_record_end':'__COT_PRIVATE_TEXT_00067__'}
items=err.most_common(6)
ax[1,0].barh([error_labels.get(k,k) for k,v in items],[v for k,v in items],color='#638fa8')
ax[1,0].invert_yaxis()
ax[1,0].set(xlabel='__COT_PRIVATE_TEXT_00068__',title='__COT_PRIVATE_TEXT_00069__')
xs=np.arange(4)
ax[1,1].bar(xs,[100*s['greedy_root_diversity']['fraction_sources_multiple_first'] for s in seeds],label='__COT_PRIVATE_TEXT_00070__',color='#4d9f91')
ax[1,1].set(xticks=xs,xticklabels=['seed'+str(s['seed']) for s in seeds],ylim=(0,105),ylabel='__COT_PRIVATE_TEXT_00071__',title='__COT_PRIVATE_TEXT_00072__')
ax[1,1].text(.03,.04,'__COT_PRIVATE_TEXT_00073__',transform=ax[1,1].transAxes,fontsize=9)
fig.suptitle('__COT_PRIVATE_TEXT_00074__',fontsize=15)
fig.savefig(HERE/'audit.png',dpi=170)
fig.savefig(HERE/'audit.pdf')
print(json.dumps({k:v for k,v in summary.items() if k not in ['by_panel','training_uniform_control','training_histories','original_count_differences']},ensure_ascii=False,indent=2))
