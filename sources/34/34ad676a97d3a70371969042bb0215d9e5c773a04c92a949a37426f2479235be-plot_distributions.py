"""Scientific figures and complete count/share exports of the frozen census."""
from pathlib import Path
from collections import Counter
import json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch
R=Path(__file__).resolve().parent
A=json.loads((R/'aggregates.json').read_text(encoding='utf-8'))
D=json.loads((R/'summary.json').read_text(encoding='utf-8'))
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'svg.fonttype':'none','font.size':10})
groups=[('early','候选提前结束','#c06642'),('leak','已访问后继泄漏','#bd9239'),('unrelated','图外／非后继','#9e66ad'),('duplicate','候选重复','#d9809d'),('stack','stack字段','#348aab'),('visited','visited字段','#7c9949'),('other','动作／参数／其他','#7b8798')]
for mode in ['composition','incidence']:
    fig,axes=plt.subplots(1,3,figsize=(19,9),sharey=True)
    for ax,n in zip(axes,[16,24,100]):
        rr=[a for a in A if a['nodes']==n]
        assert len(rr)==12
        for i,a in enumerate(rr):
            denominator=a['errors'] if mode=='composition' else a['n'];left=0
            for key,label,color in groups:
                width=100*a[key]/denominator if denominator else 0
                ax.barh(i,width,left=left,color=color,height=.72)
                if width>=10:ax.text(left+width/2,i,f'{width:.0f}%',ha='center',va='center',fontsize=9,color='white',fontweight='bold')
                left+=width
            ax.text(102,i,f"{a['errors']}/1024",va='center',fontsize=9,color='#32485c')
        for y in [2.5,5.5,8.5]:ax.axhline(y,color='#d9e2e9',lw=.8)
        ax.set_xlim(0,125);ax.set_xticks([0,25,50,75,100]);ax.set_xticklabels(['0%','25%','50%','75%','100%'])
        ax.set_yticks(range(12));ax.set_yticklabels([f"{a['depth']}层 · {a['step']//1000}k" for a in rr]);ax.tick_params(axis='y',labelleft=True,length=0)
        ax.invert_yaxis();ax.set_title(f'N{n} / M{2*n}',fontsize=16,pad=22,fontweight='bold');ax.text(102,-.85,'首错数',fontsize=9,color='#607080')
        ax.grid(axis='x',color='#e9eef2',lw=.6);ax.set_axisbelow(True)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.set_xlabel('占该组全部首错' if mode=='composition' else '占该组全部query')
    title='不同层数、训练步数与图规模：首错类型分布' if mode=='composition' else '各类首错的发生率：以全部query为分母'
    fig.suptitle(title,fontsize=19,fontweight='bold',y=.98)
    fig.text(.5,.925,'同规模固定test512（正负各256）· 两个seed合并，每组1024个模型×query · 全部统一FP32 greedy · 只统计CoT首错',ha='center',fontsize=10,color='#526879')
    fig.legend(handles=[Patch(facecolor=c,label=l) for k,l,c in groups],loc='lower center',ncol=7,bbox_to_anchor=(.5,.055),frameon=False,fontsize=10)
    fig.text(.5,.025,'200k：N24/N100尚未训练；400k：N100尚未训练。早期未进入候选字段即出错，不等于候选停止判断正确。非最终答案评测。',ha='center',fontsize=10,color='#526879')
    fig.subplots_adjust(top=.855,bottom=.17,left=.075,right=.975,wspace=.36)
    for ext in ['png','svg']:fig.savefig(R/f'first_error_{mode}.{ext}',dpi=180,facecolor='white')
    plt.close(fig)

# Full types, including the low-count "other" components, for aggregate and seed tables.
fine=['candidate_early_stop','candidate_visited_leak','candidate_unrelated','candidate_duplicate','candidate_other','stack','visited','action','argument','semicolon']
def types(categories):
    out=Counter()
    for k,v in categories.items():
        key=k if k.startswith('candidate_') else k.split('_',1)[0]
        assert key in fine,(key,k)
        out[key]+=v
    return out
export=[]
for a in A:
    t=types(a['categories']);assert sum(t.values())==a['errors']
    for key in fine:export.append(dict(nodes=a['nodes'],depth=a['depth'],seed='combined',step=a['step'],label='all',type=key,count=t[key],first_errors=a['errors'],queries=a['n'],share_of_first_errors=t[key]/a['errors'] if a['errors'] else None,incidence_per_query=t[key]/a['n']))
for c in D['cohorts']:
    for s in c['slices']:
        t=types(s['categories']);assert sum(t.values())==s['first_errors']
        for key in fine:export.append(dict(nodes=c['nodes'],depth=c['depth'],seed=c['seed'],step=c['step'],label=s['label'],type=key,count=t[key],first_errors=s['first_errors'],queries=s['n'],share_of_first_errors=t[key]/s['first_errors'] if s['first_errors'] else None,incidence_per_query=t[key]/s['n']))
with (R/'first_error_distributions.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(export[0]));writer.writeheader();writer.writerows(export)
(R/'first_error_distributions.json').write_text(json.dumps(export,ensure_ascii=False),encoding='utf-8')
lines=['# 首错类型分布：各层数、步数及图规模','',
'各表数字为首错次数（占该组全部首错的百分比）。两个seed合并，每组1024模型×query；相同query跨seed相关。字段错误不是最终答案错误。完整逐seed/正负类别数据见first_error_distributions.csv。']
for n in [16,24,100]:
    lines+=['',f'## N{n}','','|层数|步数|全部首错|候选提前结束|已访问后继|图外/非后继|候选重复|stack|visited|动作/参数/其他|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in [a for a in A if a['nodes']==n]:
        cells=[f"{a[k]}（{100*a[k]/a['errors']:.1f}%）" for k,l,c in groups]
        lines.append(f"|{a['depth']}|{a['step']//1000}k|{a['errors']}|"+'|'.join(cells)+'|')
(R/'DISTRIBUTIONS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(dict(groups=36,seed_label_groups=216,export_rows=len(export),all_counts_verified=True)))
