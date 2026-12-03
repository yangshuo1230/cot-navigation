"""One result figure and report for the repeated v6 state probes."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

root=Path(__file__).resolve().parent
d=json.loads((root/'results.json').read_text())
models=list(d['models'].values())
panels=['short_test','long_AA_test','long_TA_test','long_AT_test','long_TT_test']
labels=['__COT_PRIVATE_TEXT_00000__','__COT_PRIVATE_TEXT_00001__','__COT_PRIVATE_TEXT_00002__','__COT_PRIVATE_TEXT_00003__','__COT_PRIVATE_TEXT_00004__']
tasks=['succ','visited','frontier','filter']
columns=['__COT_PRIVATE_TEXT_00005__','__COT_PRIVATE_TEXT_00006__','__COT_PRIVATE_TEXT_00007__','__COT_PRIVATE_TEXT_00008__']

def mean(values):
    v=[x for x in values if x is not None]
    return float(np.mean(v)) if v else None

def metric(task,source,panel,key='pairwise_auc',head=5):
    return mean([m['tasks'][task][source][panel]['scores'][head].get(key) for m in models])

summary={}
for p in panels:
    s={source:{t:{key:metric(t,source,p,key) for key in ['pairwise_auc','topk_exact','f1','threshold_exact_set_accuracy']}
               for t in ['succ','visited','frontier','allowed','filter']} for source in ['reference','free']}
    s['reference_filter']={}
    for name,head in [('L6',5),('before_L6',6),('current_embedding',7),('history_bag',8)]:
        s['reference_filter'][name]=metric('filter','reference',p,head=head)
    s['reference_filter']['full_probe_neighbor_auc']=mean([m['tasks']['allowed']['reference'][p]['neighbor_only'][5].get('pairwise_auc') for m in models])
    s['reference_controls']={t:{label:metric(t,'reference',p,head=head) for label,head in [('L1',0),('L6',5),('embedding',7),('history',8)]} for t in ['visited','frontier','filter']}
    for k in ['matched','matched_exact_stack']:
        s[k]={}
        s[k]['support']=[{key:m['tasks']['filter']['reference'][p][k].get(key) for key in ['n_pairs','n_queries','n_current_nodes']} for m in models]
        for name,head in [('L6',5),('current_embedding',7),('history_bag',8)]:
            s[k][name]=mean([m['tasks']['filter']['reference'][p][k].get('directional_accuracy',[None]*9)[head] for m in models])
    s['shuffled_filter']=mean([m['shuffled_filter'][p][5].get('pairwise_auc') for m in models])
    s['free_by_completion']={}
    for completed in ['True','False']:
        s['free_by_completion'][completed]={}
        for t in ['succ','visited','frontier','filter']:
            entries=[m['tasks'][t]['free_by_completion'][p].get(completed) for m in models]
            s['free_by_completion'][completed][t]={
                'pairwise_auc':mean([e['scores'][5].get('pairwise_auc') for e in entries if e]),
                'L1_pairwise_auc':mean([e['scores'][0].get('pairwise_auc') for e in entries if e]),
                'topk_exact':mean([e['scores'][5].get('topk_exact') for e in entries if e]),
                'L1_topk_exact':mean([e['scores'][0].get('topk_exact') for e in entries if e]),
                'queries_by_seed':[e['queries'] if e else 0 for e in entries]}
    summary[p]=s
(root/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

font=Path('__COT_PRIVATE_TEXT_00009__')
if font.exists():
    font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'font.size':11,'axes.unicode_minus':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,3,figsize=(17.5,6.8),gridspec_kw={'width_ratios':[4,4,4]})
fig.subplots_adjust(left=.08,right=.95,top=.75,bottom=.29,wspace=.32)
for ax,source,title in zip(axs[:2],['reference','free'],['__COT_PRIVATE_TEXT_00010__','__COT_PRIVATE_TEXT_00011__']):
    values=np.array([[metric(t,source,p) for t in tasks] for p in panels],float)*100
    im=ax.imshow(values,vmin=0,vmax=100,cmap='Blues',aspect='auto')
    ax.set_xticks(range(4),columns,fontsize=10);ax.set_yticks(range(5),labels)
    ax.set_title(title,pad=16,fontsize=13);ax.tick_params(length=0,pad=10)
    for i in range(5):
        for j in range(4):
            val=values[i,j];ax.text(j,i,'NA' if np.isnan(val) else f'{val:.1f}%',ha='center',va='center',fontsize=13,
                                  weight='bold',color='white' if val>70 else '#17324d')
    ax.set_xticks(np.arange(-.5,4,1),minor=True);ax.set_yticks(np.arange(-.5,5,1),minor=True)
    ax.grid(which='minor',color='white',lw=1.5);ax.tick_params(which='minor',length=0)
    for spine in ax.spines.values():spine.set_visible(False)
control=summary['long_TT_test']['reference_controls']
vals=np.array([[control[t][key] for key in ['L1','L6','embedding','history']] for t in ['visited','frontier','filter']],float)*100
ax=axs[2];ax.imshow(vals,vmin=0,vmax=100,cmap='Blues',aspect='auto')
ax.set_title('__COT_PRIVATE_TEXT_00012__',pad=16,fontsize=12)
ax.set_xticks(range(4),['L1','L6','__COT_PRIVATE_TEXT_00013__','__COT_PRIVATE_TEXT_00014__'],fontsize=9)
ax.set_yticks(range(3),['visited','__COT_PRIVATE_TEXT_00015__','__COT_PRIVATE_TEXT_00016__'],fontsize=10);ax.tick_params(length=0,pad=8)
for i in range(3):
    for j in range(4):ax.text(j,i,f'{vals[i,j]:.1f}%',ha='center',va='center',fontsize=12,weight='bold',color='white' if vals[i,j]>70 else '#17324d')
ax.set_xticks(np.arange(-.5,4,1),minor=True);ax.set_yticks(np.arange(-.5,3,1),minor=True)
ax.grid(which='minor',color='white',lw=1.5);ax.tick_params(which='minor',length=0)
for spine in ax.spines.values():spine.set_visible(False)
cax=fig.add_axes([.965,.29,.008,.46]);fig.colorbar(im,cax=cax,ticks=[0,50,100])
fig.text(.045,.95,'__COT_PRIVATE_TEXT_00017__',fontsize=19,weight='bold',color='#17324d')
fig.text(.045,.88,'__COT_PRIVATE_TEXT_00018__',fontsize=11,color='#536575')
fig.text(.045,.17,'__COT_PRIVATE_TEXT_00019__'
         '__COT_PRIVATE_TEXT_00020__',fontsize=10,color='#536575',linespacing=1.8)
fig.text(.045,.045,'__COT_PRIVATE_TEXT_00021__'
         '__COT_PRIVATE_TEXT_00022__',fontsize=10,color='#697783',linespacing=1.8)
for ext in ['png','pdf']:fig.savefig(root/f'v6_state_probes.{ext}',dpi=200,facecolor='white')
plt.close(fig)

def pct(x):return 'NA' if x is None else '__COT_PRIVATE_TEXT_00023__'
lines=['__COT_PRIVATE_TEXT_00024__','',
       '__COT_PRIVATE_TEXT_00025__',
       '__COT_PRIVATE_TEXT_00026__',
       '__COT_PRIVATE_TEXT_00027__',
       '__COT_PRIVATE_TEXT_00028__', 
       '__COT_PRIVATE_TEXT_00029__',
       '__COT_PRIVATE_TEXT_00030__','',
       '__COT_PRIVATE_TEXT_00031__','',
       '__COT_PRIVATE_TEXT_00032__',
       '|---|---|---:|---:|---:|---:|---:|']
for p,label in zip(panels,labels):
    for source in ['reference','free']:
        lines.append('|'+label+'|'+source+'|'+'|'.join(pct(summary[p][source][t]['pairwise_auc']) for t in ['succ','visited','frontier','allowed','filter'])+'|')
lines+=['','__COT_PRIVATE_TEXT_00033__','',
        '__COT_PRIVATE_TEXT_00034__','|---|---|---:|---:|---:|']
for p,label in zip(panels,labels):
    for source in ['reference','free']:
        lines.append('|'+label+'|'+source+'|'+'|'.join(pct(summary[p][source][t]['topk_exact']) for t in ['visited','frontier','filter'])+'|')
lines+=['','__COT_PRIVATE_TEXT_00035__','',
        '__COT_PRIVATE_TEXT_00036__','|---|---|---:|---:|---:|---:|']
for p,label in zip(panels,labels):
    for t in ['visited','frontier','filter']:
        c=summary[p]['reference_controls'][t]
        lines.append('|'+label+'|'+t+'|'+'|'.join(pct(c[k]) for k in ['L1','L6','embedding','history'])+'|')
lines+=['','__COT_PRIVATE_TEXT_00037__','',
        '__COT_PRIVATE_TEXT_00038__','|---|---:|---:|---:|---:|---:|---:|']
for t in ['visited','frontier','filter']:
    for key in ['pairwise_auc','topk_exact']:
        lines.append('|'+t+'/'+key+'|'+'|'.join(pct(metric(t,'reference','long_TT_test',key,head=i)) for i in range(6))+'|')
lines+=['','__COT_PRIVATE_TEXT_00039__','',
        '__COT_PRIVATE_TEXT_00040__',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
for p,label in zip(panels,labels):
    s=summary[p];f=s['reference_filter']
    lines.append('|'+label+'|'+'|'.join(pct(v) for v in [f['full_probe_neighbor_auc'],f['L6'],f['current_embedding'],f['history_bag'],s['shuffled_filter'],s['matched']['L6'],s['matched_exact_stack']['L6']])+'|')
lines+=['','__COT_PRIVATE_TEXT_00041__','',
        '__COT_PRIVATE_TEXT_00042__',
        '|---|---|---|---:|---:|---:|---:|---:|']
for p,label in zip(panels,labels):
    for completed in ['True','False']:
        s=summary[p]['free_by_completion'][completed]
        lines.append(f"|{label}|{completed}|{s['visited']['queries_by_seed']}|"+'|'.join(pct(v) for v in [s['visited']['L1_pairwise_auc'],s['visited']['pairwise_auc'],s['frontier']['pairwise_auc'],s['filter']['pairwise_auc'],s['visited']['topk_exact']])+'|')
lines+=['','__COT_PRIVATE_TEXT_00043__','',
        '__COT_PRIVATE_TEXT_00044__',
        '__COT_PRIVATE_TEXT_00045__',
        '__COT_PRIVATE_TEXT_00046__',
        '__COT_PRIVATE_TEXT_00047__',
        '__COT_PRIVATE_TEXT_00048__',
        '__COT_PRIVATE_TEXT_00049__',
        '__COT_PRIVATE_TEXT_00050__',
        '__COT_PRIVATE_TEXT_00051__']
lines+=['','__COT_PRIVATE_TEXT_00052__','',
        '__COT_PRIVATE_TEXT_00053__',
        '', '__COT_PRIVATE_TEXT_00054__','|---|---|---|']
for p,label in zip(panels,labels):
    rr=[m['tasks']['filter']['reference'][p]['scores'][5]['nontrivial_rows'] for m in models]
    ff=[m['tasks']['filter']['free'][p]['scores'][5]['nontrivial_rows'] for m in models]
    lines.append(f'|{label}|{rr}|{ff}|')
(root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Summarized',len(models),'models')
