"""Summarize original splits, endpoint roles and the later probe split."""
import json,gzip
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parent
doc=json.loads((ROOT/'results.json').read_text())
rows=[]
for s in doc['seeds']:
    with gzip.open(ROOT/f"seed{s['seed']}_queries.jsonl.gz",'rt',encoding='utf-8') as f:rows.extend(json.loads(line) for line in f)
worldpath=ROOT/'world.json'
if not worldpath.exists():worldpath=ROOT.parent/'fixed_navigation_v5_20261026/data/n80_g0.json'
world=json.loads(worldpath.read_text())

GOAL={'continued_after_goal','wrong_answer_after_goal','missing_answer_after_goal'}
EARLY={'premature_yes','premature_no','premature_eos','missing_answer_before_completion'}
CAT=['valid','non_edge_jump','skipped_live_frontier','revisited_node','goal_stop','early_stop','other']
NAMES=['__COT_PRIVATE_TEXT_00000__','__COT_PRIVATE_TEXT_00001__','__COT_PRIVATE_TEXT_00002__','__COT_PRIVATE_TEXT_00003__','__COT_PRIVATE_TEXT_00004__','__COT_PRIVATE_TEXT_00005__','__COT_PRIVATE_TEXT_00006__']
COLORS=['#4f9b79','#3e7fb0','#5bb5b0','#e5ab42','#d75f59','#9876ac','#aab0b6']

def category(error):
    return 'goal_stop' if error in GOAL else 'early_stop' if error in EARLY else error if error in CAT else 'other'


def aggregate(rr):
    if not rr:return {'n':0}
    errors=Counter(r['error'] for r in rr);groups=Counter(category(r['error']) for r in rr)
    opp=Counter()
    for r in rr:opp.update(r['opportunities'])
    yes=[r for r in rr if r['label']];no=[r for r in rr if not r['label']]
    gr=opp['goal_reached'];ex=opp['search_exhausted']
    goal_rows=[r for r in rr if r['error']=='continued_after_goal']
    return dict(n=len(rr),n_unique_queries=len({r['query'] for r in rr}),errors=dict(errors),groups=dict(groups),
                protocol_valid_rate=sum(r['protocol_valid'] for r in rr)/len(rr),
                semantic_valid_rate=sum(r['semantic_valid'] for r in rr)/len(rr),
                answer_accuracy=sum(r['answer_correct'] for r in rr)/len(rr),
                answer_BA=.5*(np.mean([r['answer_correct'] for r in yes])+np.mean([r['answer_correct'] for r in no])) if yes and no else None,
                positive_valid_rate=np.mean([r['protocol_valid'] for r in yes]) if yes else None,
                negative_valid_rate=np.mean([r['protocol_valid'] for r in no]) if no else None,
                answer_correct_but_protocol_invalid=sum(r['answer_correct'] and not r['protocol_valid'] for r in rr),
                opportunities=dict(opp),goal_fail_n=gr-opp['goal_stopped_correctly'],
                goal_fail_rate=(gr-opp['goal_stopped_correctly'])/gr if gr else None,
                exhaust_fail_n=ex-opp['exhaust_stopped_correctly'],
                exhaust_fail_rate=(ex-opp['exhaust_stopped_correctly'])/ex if ex else None,
                goal_continuations_following_DFS=sum(r['detail'].get('follows_DFS_if_goal_ignored',False) for r in goal_rows),
                goal_continuations_n=len(goal_rows),
                goal_continuations_answer_correct=sum(r['answer_correct'] for r in goal_rows),
                repeat_subtypes=dict(Counter(r['detail'].get('repeat_subtype') for r in rr if r['error']=='revisited_node')),
                revisited_true_neighbor_count=sum(r['error']=='revisited_node' and r['detail'].get('edge_from_decision_top',False) for r in rr),
                jump_subtypes=dict(Counter(r['detail'].get('jump_subtype') for r in rr if r['error']=='non_edge_jump')),
                non_edge_jumps_directly_to_target=sum(r['error']=='non_edge_jump' and r['detail'].get('actual_is_target',False) for r in rr),
                skipped_frontier_directly_to_target=sum(r['error']=='skipped_live_frontier' and r['detail'].get('actual_is_target',False) for r in rr),
                truncated_n=sum(r['truncated'] for r in rr))


panels=list(doc['seeds'][0]['panels'])
summary={'original_panels':{},'endpoint_roles':{},'probe_split':{},'main_split':{}}
for panel in panels:summary['original_panels'][panel]=aggregate([r for r in rows if r['panel']==panel])
for role in ['short','AA','VA','AV','VV','TA','AT','TT']:summary['endpoint_roles'][role]=aggregate([r for r in rows if r['role']==role])
for split in ['train','val','test']:
    summary['probe_split'][split]=aggregate([r for r in rows if r['probe_split']==split])
    summary['main_split'][split]=aggregate([r for r in rows if r['main_split']==split])
summary['overall']=aggregate(rows)
(ROOT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')

font=Path('__COT_PRIVATE_TEXT_00007__')
if font.exists():
    font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42})
chosen=['short_train','long_train','short_test','long_AA_test','long_TA_test','long_AT_test','long_TT_test']
labels=['__COT_PRIVATE_TEXT_00008__','__COT_PRIVATE_TEXT_00009__','__COT_PRIVATE_TEXT_00010__','__COT_PRIVATE_TEXT_00011__','__COT_PRIVATE_TEXT_00012__','__COT_PRIVATE_TEXT_00013__','__COT_PRIVATE_TEXT_00014__']
fig,axes=plt.subplots(1,2,figsize=(14,7.3),gridspec_kw={'width_ratios':[1.65,1]},sharey=True)
fig.subplots_adjust(left=.19,right=.97,top=.76,bottom=.27,wspace=.14)
yy=np.arange(len(chosen));left=np.zeros(len(chosen))
for cat,label,color in zip(CAT,NAMES,COLORS):
    values=np.array([100*summary['original_panels'][p]['groups'].get(cat,0)/summary['original_panels'][p]['n'] for p in chosen])
    axes[0].barh(yy,values,left=left,color=color,label=label,height=.68)
    if cat=='valid':
        for y,v in zip(yy,values):axes[0].text(v/2,y,f'{v:.1f}%',va='center',ha='center',color='white',fontsize=10,weight='bold')
    left+=values
axes[0].set_yticks(yy,[f"{l}  n={summary['original_panels'][p]['n_unique_queries']}" for p,l in zip(chosen,labels)])
axes[0].invert_yaxis();axes[0].set_xlim(0,100);axes[0].set_xticks([0,25,50,75,100])
axes[0].set_xlabel('__COT_PRIVATE_TEXT_00015__')
axes[0].set_title('__COT_PRIVATE_TEXT_00016__',pad=14,fontsize=13)
for shift,key,color,label in [(-.17,'goal','#d75f59','__COT_PRIVATE_TEXT_00017__'),(.17,'exhaust','#3e7fb0','__COT_PRIVATE_TEXT_00018__')]:
    rates=[]
    for p in chosen:
        per_seed=[]
        for seed in range(len(doc['seeds'])):
            a=aggregate([r for r in rows if r['panel']==p and r['seed']==seed])
            if a[key+'_fail_rate'] is not None:per_seed.append(a[key+'_fail_rate'])
        rates.append(100*np.mean(per_seed) if per_seed else np.nan)
    axes[1].barh(yy+shift,rates,height=.29,color=color,label=label)
    for y,rate in zip(yy+shift,rates):
        if not np.isnan(rate):axes[1].text(rate+.35,y,f'{rate:.1f}%',va='center',fontsize=9)
axes[1].set_xlim(0,max(30,max(rates,default=0)+4));axes[1].set_xlabel('__COT_PRIVATE_TEXT_00019__')
axes[1].set_title('__COT_PRIVATE_TEXT_00020__',pad=14,fontsize=13)
for ax in axes:
    ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='x',alpha=.13)
handles,legend=axes[0].get_legend_handles_labels()
fig.legend(handles,legend,loc='upper center',bbox_to_anchor=(.56,.855),ncol=7,frameon=False,fontsize=9)
axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.15),frameon=False,fontsize=8)
fig.text(.045,.95,'__COT_PRIVATE_TEXT_00021__',fontsize=20,weight='bold',color='#17324d')
fig.text(.045,.895,'__COT_PRIVATE_TEXT_00022__',fontsize=11,color='#536575')
fig.text(.045,.13,'__COT_PRIVATE_TEXT_00023__'
         '__COT_PRIVATE_TEXT_00024__',fontsize=10,color='#536575',linespacing=1.8)
fig.text(.045,.035,'__COT_PRIVATE_TEXT_00025__'
         '__COT_PRIVATE_TEXT_00026__',fontsize=9,color='#697783',linespacing=1.8)
for ext in ['png','pdf']:fig.savefig(ROOT/f'first_error_by_split.{ext}',dpi=200,facecolor='white')
plt.close(fig)

def pct(v):return 'NA' if v is None else '__COT_PRIVATE_TEXT_00027__'
lines=['__COT_PRIVATE_TEXT_00028__','',
       '__COT_PRIVATE_TEXT_00029__', 
       '__COT_PRIVATE_TEXT_00030__',
       '__COT_PRIVATE_TEXT_00031__',
       '__COT_PRIVATE_TEXT_00032__','',
       '__COT_PRIVATE_TEXT_00033__','',
       '__COT_PRIVATE_TEXT_00034__',
       '__COT_PRIVATE_TEXT_00035__',
       '__COT_PRIVATE_TEXT_00036__']
for panel in ['long_AT_test','long_TT_test']:
    a=summary['original_panels'][panel];bad=a['n']-a['errors'].get('valid',0)
    search=sum(a['errors'].get(k,0) for k in ['non_edge_jump','skipped_live_frontier','revisited_node'])
    lines.append('__COT_PRIVATE_TEXT_00037__')
lines+=['__COT_PRIVATE_TEXT_00038__','',
       '__COT_PRIVATE_TEXT_00039__','',
       '__COT_PRIVATE_TEXT_00040__',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for p in panels:
    a=summary['original_panels'][p]
    lines.append(f"|{p}|{a['n_unique_queries']}|{pct(a['protocol_valid_rate'])}|{pct(a['answer_BA'])}|"+'|'.join(pct(a['groups'].get(k,0)/a['n']) for k in CAT[1:])+'|')
lines+=['','__COT_PRIVATE_TEXT_00041__','',
        '__COT_PRIVATE_TEXT_00042__',
        '', '__COT_PRIVATE_TEXT_00043__',
        '|---|---|---|---|']
for p in panels:
    a=summary['original_panels'][p];o=a['opportunities']
    lines.append('__COT_PRIVATE_TEXT_00044__')
lines+=['','__COT_PRIVATE_TEXT_00045__','',
        '__COT_PRIVATE_TEXT_00046__',
        '__COT_PRIVATE_TEXT_00047__',
        '__COT_PRIVATE_TEXT_00048__',
        '__COT_PRIVATE_TEXT_00049__','',
        '__COT_PRIVATE_TEXT_00050__',
        '|---|---|---:|---:|---|---|']
for p in ['short_test','long_AA_test','long_TA_test','long_AT_test','long_TT_test']:
    a=summary['original_panels'][p];e=a['errors']
    lines.append('__COT_PRIVATE_TEXT_00051__')
lines+=['','__COT_PRIVATE_TEXT_00052__','',
        '__COT_PRIVATE_TEXT_00053__',
        '', '__COT_PRIVATE_TEXT_00054__','|---|---|---:|---:|---:|---|']
for p in ['short_test','long_AA_test','long_TA_test','long_AT_test','long_TT_test']:
    for label in [1,0]:
        for gap in sorted({r['gap'] for r in rows if r['panel']==p}):
            rr=[r for r in rows if r['panel']==p and r['label']==label and r['gap']==gap]
            if not rr:continue
            a=aggregate(rr);c=Counter(r['error'] for r in rr if r['error']!='valid');most=c.most_common(1)
            lines.append('__COT_PRIVATE_TEXT_00055__')
lines+=['','__COT_PRIVATE_TEXT_00056__','',
        '__COT_PRIVATE_TEXT_00057__','|---|---|---:|---:|---:|']
for group in ['main_split','probe_split']:
    for split,a in summary[group].items():lines.append(f"|{group}|{split}|{a['n_unique_queries']}|{pct(a['protocol_valid_rate'])}|{pct(a['answer_BA'])}|")
lines+=['','__COT_PRIVATE_TEXT_00058__','',
        '__COT_PRIVATE_TEXT_00059__',
        '|---|---:|---:|---:|---|']
for p in ['short_test','long_AA_test','long_TA_test','long_AT_test','long_TT_test']:
    a=summary['original_panels'][p];rr=[r for r in rows if r['panel']==p and not r['protocol_valid']]
    quant=np.quantile([r['visited_fraction'] for r in rr],[.25,.5,.75]).tolist() if rr else []
    lines.append('__COT_PRIVATE_TEXT_00060__')
lines+=['','__COT_PRIVATE_TEXT_00061__','']
examples=json.loads((ROOT/'examples.json').read_text())
for p,error in [('long_AT_test','continued_after_goal'),('long_TT_test','non_edge_jump'),('long_AT_test','skipped_live_frontier'),('long_TT_test','revisited_node')]:
    e=examples.get(f'{p}/{error}')
    if not e:continue
    lines += ['__COT_PRIVATE_TEXT_00062__','',
              '__COT_PRIVATE_TEXT_00063__','',
              '__COT_PRIVATE_TEXT_00064__'+' '.join(e['stack'])+'`','',
              '__COT_PRIVATE_TEXT_00065__'+' '.join(e['decision_stack'])+'`','',
              '__COT_PRIVATE_TEXT_00066__'+' '.join(e['candidates'])+'`','',
              '__COT_PRIVATE_TEXT_00067__'+' '.join(e['generated_tail'])+'`','','__COT_PRIVATE_TEXT_00068__','']
lines+=['__COT_PRIVATE_TEXT_00069__','',
        '__COT_PRIVATE_TEXT_00070__',
        '__COT_PRIVATE_TEXT_00071__',
        '__COT_PRIVATE_TEXT_00072__',
        '__COT_PRIVATE_TEXT_00073__',
        '__COT_PRIVATE_TEXT_00074__',
        '__COT_PRIVATE_TEXT_00075__']
(ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Summarized',len(rows),'queries;',len(doc['seeds']),'seeds')
