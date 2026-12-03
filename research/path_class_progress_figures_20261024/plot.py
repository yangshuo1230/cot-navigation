'__COT_PRIVATE_TEXT_00000__'
from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
BEFORE={s:json.loads((ROOT/f'path_before_trace_20261024/{s}.json').read_text()) for s in ('simple','hard')}
OLD={s:json.loads((ROOT/f'fixed100_layer_probes_20261022/{s}_path.json').read_text()) for s in ('simple','hard')}
BLUE='#2675b9';ORANGE='#d87929';GREEN='#31915c';GRAY='#888888'
LINEAR=[('prompt_separator','Prompt\nseparator'),('prompt_target','Prompt\ntarget'),('prompt_joint','Prompt\njoint'),
        ('endpoint_embeddings','Input\nembedding'),('endpoint_onehot','Input\none-hot'),('copied_source_separator','Source\ncopied'),('final','Final\nmodel')]
MLP=[('prompt_separator','Prompt\nseparator'),('prompt_joint','Prompt\njoint'),('endpoint_embeddings','Input\nembedding'),('random','Random\nendpoints')]

fig,axes=plt.subplots(3,2,figsize=(13,11.4),layout='constrained',gridspec_kw={'height_ratios':[1,1,.95]})
class_rows=[]
for col,(setting,d) in enumerate(BEFORE.items()):
    title='Simple' if setting=='simple' else 'Hard';sample=d['features']['prompt_separator']['metrics'][-1]
    counts=(sample['n_positive'],sample['n']-sample['n_positive'])
    ax=axes[0,col];x=np.arange(len(LINEAR))
    for delta,key,label,color in [(-.18,'yes_recall','Reachable / positive',BLUE),(.18,'no_recall','Unreachable / negative',ORANGE)]:
        values=[]
        for name,display in LINEAR:
            m=d['native_final_answer'] if name=='final' else d['features'][name]['metrics'][-1]
            values.append(m[key]*100)
            class_rows.append(dict(graph=setting,experiment='linear_query_holdout',feature=name,**{key:m[key]}))
        bars=ax.bar(x+delta,values,.35,color=color,label=label)
        ax.bar_label(bars,fmt='%.1f',fontsize=7,padding=2)
    ax.set_title(f'{title} N100 / linear query holdout\nn+={counts[0]}, n-={counts[1]}',fontsize=11)
    ax.set_xticks(x,[display for name,display in LINEAR],fontsize=8);ax.legend(fontsize=8,loc='lower left')
    ax=axes[1,col];x=np.arange(len(MLP))
    for delta,key,label,color in [(-.18,'yes_recall','Reachable / positive',BLUE),(.18,'no_recall','Unreachable / negative',ORANGE)]:
        means=[];sd=[]
        for name,display in MLP:
            rows=[v for k,items in d['nonlinear_readouts'].items() if k.startswith('random_endpoints') for v in items] if name=='random' else d['nonlinear_readouts'][name]
            a=np.array([v['test'][key]*100 for v in rows]);means.append(a.mean());sd.append(a.std())
        bars=ax.bar(x+delta,means,.35,color=color,yerr=sd,capsize=3,label=label)
        ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=7)
    ax.set_title(f'{title} / small MLP, query holdout only\nMean; error bars = initialization / random-vector SD',fontsize=10)
    ax.set_xticks(x,[display for name,display in MLP],fontsize=9)
    for row in (0,1):
        a=axes[row,col];a.set_ylim(0,113);a.set_yticks(range(0,101,20));a.set_ylabel('Class accuracy (%)')
        a.grid(axis='y',alpha=.15);a.set_axisbelow(True);a.spines[['top','right']].set_visible(False)
    # Separate node-heldout sensitivity panel, with class-specific support.
    ax=axes[2,col];entries=[e for e in d['node_heldout'] if 'skipped' not in e]
    matrix=[];labels=[]
    for entry in entries:
        a=[]
        for name in ('prompt_separator','prompt_joint','copied_source_separator'):
            m=entry['features'][name]['metrics'][-1];a.extend([m['yes_recall']*100,m['no_recall']*100])
        matrix.append(a);n=entry['counts'][-1];pos=entry['positive_counts'][-1]
        labels.append(f"seed {entry['seed']}\nn+={pos}, n-={n-pos}")
    matrix=np.array(matrix);im=ax.imshow(matrix,vmin=0,vmax=100,cmap='Blues',aspect='auto')
    for r in range(len(entries)):
        for c in range(6):ax.text(c,r,f'{matrix[r,c]:.1f}',ha='center',va='center',fontsize=10,color='white' if matrix[r,c]>=60 else 'black')
    ax.set_xticks(range(6),['Sep +','Sep -','Joint +','Joint -','Copy +','Copy -'],fontsize=9)
    ax.set_yticks(range(len(labels)),labels,fontsize=9)
    ax.set_title(f'{title} / linear query + BOTH-endpoint node holdout',fontsize=10)
    for spine in ax.spines.values():spine.set_visible(False)
fig.suptitle('__COT_PRIVATE_TEXT_00001__',fontsize=13)
fig.savefig(HERE/'path_class_accuracy.png',dpi=190);fig.savefig(HERE/'path_class_accuracy.pdf');plt.close(fig)

FIXED=['prompt','k1','k2','k4','k8'];RELATIVE=['prompt','p25','p50','p75','end']
fig,axes=plt.subplots(2,2,figsize=(12.5,8.1),layout='constrained',sharey=True)
progress=[]
for col,(setting,d) in enumerate(OLD.items()):
    answers=d['answers']['linear_readout'];title='Simple' if setting=='simple' else 'Hard'
    for row,phases in enumerate((FIXED,RELATIVE)):
        ax=axes[row,col];values=[answers[phase]['residual']['layers'][-1]['all'] for phase in phases]
        controls=[answers[phase]['position_goal_control']['layers'][-1]['all'] for phase in phases]
        for key,label,color,style in [('yes_recall','Positive accuracy',BLUE,'-'),('no_recall','Negative accuracy',ORANGE,'-'),('balanced_accuracy','Balanced accuracy',GREEN,'--')]:
            ys=[100*m[key] for m in values];ax.plot(range(5),ys,'o',ls=style,color=color,lw=1.8,ms=4,label=label)
        ax.plot(range(5),[100*m['balanced_accuracy'] for m in controls],':',color=GRAY,lw=1.6,label='Position / goal-visible control BA')
        if row==0:
            labels=[]
            for phase,m in zip(phases,values):
                k='0' if phase=='prompt' else phase[1:]
                labels.append(f"{k}\n+{m['n_positive']}/-{m['n']-m['n_positive']}")
            ax.set_xticks(range(5),labels,fontsize=9)
            ax.set_xlabel('Generated trace tokens k / positive and negative sample counts')
            ax.set_title(title+' / fixed token counts (changing query cohorts)',fontsize=11)
        else:
            ax.set_xticks(range(5),['Prompt','__COT_PRIVATE_TEXT_00002__','__COT_PRIVATE_TEXT_00003__','__COT_PRIVATE_TEXT_00004__','End'])
            ax.set_xlabel('Retrospective fraction of final generated trace length')
            m=values[0]
            assert all((v['n'],v['n_positive'])==(m['n'],m['n_positive']) for v in values)
            ax.set_title(f"{title} / relative progress (same queries, n+={m['n_positive']}, n-={m['n']-m['n_positive']})",fontsize=10)
        for phase,m,control in zip(phases,values,controls):
            progress.append(dict(graph=setting,panel='fixed' if row==0 else 'relative',phase=phase,**m,control_BA=control['balanced_accuracy']))
        ax.set_ylim(40,104);ax.set_ylabel('Test accuracy / BA (%)');ax.grid(alpha=.16)
        ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8,loc='lower right')
fig.suptitle('__COT_PRIVATE_TEXT_00005__',fontsize=12)
fig.savefig(HERE/'path_accuracy_cot_progress.png',dpi=190);fig.savefig(HERE/'path_accuracy_cot_progress.pdf');plt.close(fig)

with (HERE/'progress.csv').open('w',newline='',encoding='utf-8') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(progress[0]));writer.writeheader();writer.writerows(progress)
lines=['__COT_PRIVATE_TEXT_00006__','',
    '__COT_PRIVATE_TEXT_00007__','',
    '__COT_PRIVATE_TEXT_00008__','',
    '__COT_PRIVATE_TEXT_00009__',
    '__COT_PRIVATE_TEXT_00010__',
    '__COT_PRIVATE_TEXT_00011__',
    '__COT_PRIVATE_TEXT_00012__','',
    '__COT_PRIVATE_TEXT_00013__','',
    '__COT_PRIVATE_TEXT_00014__',
    '__COT_PRIVATE_TEXT_00015__',
    '__COT_PRIVATE_TEXT_00016__',
    '__COT_PRIVATE_TEXT_00017__',
    '__COT_PRIVATE_TEXT_00018__',
    '__COT_PRIVATE_TEXT_00019__','',
    '__COT_PRIVATE_TEXT_00020__','',
    '__COT_PRIVATE_TEXT_00021__','|---|---|---:|---:|---:|---:|---:|---:|']
for setting in OLD:
    for phase in FIXED+RELATIVE[1:]:
        r=OLD[setting]['answers']['linear_readout'][phase];m=r['residual']['layers'][-1]['all'];c=r['position_goal_control']['layers'][-1]['all']
        lines.append('__COT_PRIVATE_TEXT_00022__')
lines+=['','__COT_PRIVATE_TEXT_00023__','']
(HERE/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
print(HERE/'REPORT.md')
