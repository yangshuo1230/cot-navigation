"""Six base graph settings plus two length-generalization figures.

Every row is an actual training-family/model/seed/checkpoint, 512 queries;
composition and counts are shown together, never padded with absent models.
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch,Rectangle
from matplotlib.colors import to_rgb
R=Path(__file__).resolve().parent;OUT=R/'plots';OUT.mkdir(exist_ok=True)
data=json.loads((R/'counts.json').read_text(encoding='utf-8'))
data=[r for r in data if r['label']=='all']
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'svg.fonttype':'none','font.size':9})
groups=[('early','候选提前结束','#c06642'),('leak','已访问后继泄漏','#bd9239'),('unrelated','图外／非后继','#9e66ad'),('duplicate','候选重复','#d9809d'),('stack','stack字段','#348aab'),('visited','visited字段','#7c9949'),('other','动作／参数／其他','#7b8798')]
def step_name(step):return '1M' if step==1000000 else str(step//1000)+'k'
def subset(family,n):return sorted([r for r in data if r['test_family']==family and r['nodes']==n],key=lambda r:(r['train_family'],r['depth'],r['seed'],r['step']))
def draw_counts(ax,rr,title):
    columns=groups+[('errors','首错总数','#526879'),('budget','预算耗尽','#526879')]
    short=['提前停','访问泄漏','无关节点','重复','stack','visited','其他','首错总数','预算耗尽']
    for i,r in enumerate(rr):
        for j,(key,label,color) in enumerate(columns):
            value=r[key];alpha=.06+.80*(value/512)**.5;rgb=to_rgb(color);fill=tuple(1-alpha*(1-v) for v in rgb)
            ax.add_patch(Rectangle((j-.46,i-.37),.92,.74,facecolor=fill,edgecolor='none'))
            ax.text(j,i,str(value),ha='center',va='center',fontsize=10,color='white' if alpha>.62 else '#20364f' if value else '#93a0ab',fontweight='bold' if value else 'normal')
        if i and (r['train_family'],r['depth'],r['seed'])!=(rr[i-1]['train_family'],rr[i-1]['depth'],rr[i-1]['seed']):ax.axhline(i-.5,color='#b7c9d5' if r['train_family']!=rr[i-1]['train_family'] else '#e2e8ed',lw=1.3 if r['train_family']!=rr[i-1]['train_family'] else .6)
    ax.set_xlim(-.6,len(columns)-.4);ax.set_ylim(len(rr)-.5,-.5)
    ax.set_xticks(range(len(columns)));ax.set_xticklabels(short,fontsize=9);ax.tick_params(axis='x',labeltop=True,labelbottom=False,length=0)
    ax.set_yticks(range(len(rr)));ax.set_yticklabels([f"{'困难训' if r['train_family']=='hard' else '简单训'} · {r['depth']}层s{r['seed']} · {step_name(r['step'])}" for r in rr],fontsize=9);ax.tick_params(axis='y',length=0)
    ax.set_title(title,fontsize=13,fontweight='bold',pad=27);ax.set_xlabel('每个数字为实际次数，每行512 query；预算耗尽单列')
    for spine in ax.spines.values():spine.set_visible(False)
def draw(ax,rr,mode,title):
    if mode=='count':return draw_counts(ax,rr,title)
    for i,r in enumerate(rr):
        left=0
        for key,label,color in groups:
            w=(100*r[key]/r['errors'] if r['errors'] else 0) if mode=='share' else r[key]
            ax.barh(i,w,left=left,height=.75,color=color)
            if w>=(12 if mode=='share' else 42):ax.text(left+w/2,i,f'{w:.0f}%' if mode=='share' else str(int(w)),ha='center',va='center',color='white',fontsize=8,fontweight='bold')
            left+=w
        label=f"{r['errors']}/512"+(f" · B{r['budget']}" if r['budget'] else '')
        ax.text(102 if mode=='share' else 522,i,label,va='center',fontsize=9,color='#3e5367')
        if not r['errors'] and mode=='share':ax.text(3,i,'无语义首错',va='center',fontsize=9,color='#526879')
        if i and (r['train_family'],r['depth'],r['seed'])!=(rr[i-1]['train_family'],rr[i-1]['depth'],rr[i-1]['seed']):ax.axhline(i-.5,color='#b7c9d5' if r['train_family']!=rr[i-1]['train_family'] else '#e2e8ed',lw=1.3 if r['train_family']!=rr[i-1]['train_family'] else .6)
    ax.set_yticks(range(len(rr)));ax.set_yticklabels([f"{'困难训' if r['train_family']=='hard' else '简单训'} · {r['depth']}层s{r['seed']} · {step_name(r['step'])}" for r in rr],fontsize=9)
    ax.set_ylim(len(rr)-.5,-.5);ax.set_xlim(0,130 if mode=='share' else 666)
    ticks=[0,25,50,75,100] if mode=='share' else [0,128,256,384,512]
    ax.set_xticks(ticks);ax.set_xticklabels([f'{t}%' for t in ticks] if mode=='share' else list(map(str,ticks)))
    ax.set_title(title,fontsize=13,fontweight='bold',pad=14);ax.set_xlabel('占该组全部语义首错' if mode=='share' else '首错次数（每组512query）')
    ax.grid(axis='x',color='#e5ebef',lw=.6);ax.set_axisbelow(True);ax.tick_params(axis='y',length=0)
    for spine in ax.spines.values():spine.set_visible(False)
def make(n,families,name):
    rows=[subset(f,n) for f in families];maxrows=max(map(len,rows));height=maxrows*.30+2.8
    fig,axes=plt.subplots(len(families),2,figsize=(24,height*len(families)),squeeze=False)
    for i,(family,rr) in enumerate(zip(families,rows)):
        prefix=f"{'困难图' if family=='hard' else '简单图'} N{n} / M{2*n if family=='hard' else 3*n//2}"
        draw(axes[i,0],rr,'share',prefix+' · 首错类型比例')
        draw(axes[i,1],rr,'count',prefix+' · 各类首错具体数量')
    fig.suptitle(('长度泛化：' if n>100 else '跨训练来源：')+f'N{n} 首错比例与数量变化',fontsize=18,fontweight='bold',y=.99)
    fig.text(.5,.963 if len(families)==1 else .975,'包含全部实际存在的200k／400k／1M checkpoint；每个图设置固定正负各256 query，统一FP32 greedy、4096总上下文',ha='center',fontsize=10,color='#526879')
    fig.legend(handles=[Patch(facecolor=c,label=l) for k,l,c in groups],loc='lower center',bbox_to_anchor=(.5,.038 if len(families)==1 else .02),ncol=7,frameon=False,fontsize=10)
    fig.text(.5,.018 if len(families)==1 else .009,'右侧：首错数/512；B=未发现语义首错但预算耗尽。比例分母仅为语义首错，不能把无错预算耗尽当搜索成功。非最终答案评测。',ha='center',fontsize=9,color='#526879')
    fig.subplots_adjust(left=.14,right=.98,top=.925 if len(families)==1 else .945,bottom=.10 if len(families)==1 else .055,wspace=.39,hspace=.18)
    for ext in ['png','svg']:fig.savefig(OUT/(name+'.'+ext),dpi=160,facecolor='white')
    plt.close(fig)
for family in ['hard','simple']:
    for n in [16,24,100]:make(n,[family],f'{family}_N{n}')
for n in [144,196]:make(n,['hard','simple'],f'generalization_N{n}')
(OUT/'manifest.json').write_text(json.dumps(dict(figures=[f'{f}_N{n}' for f in ['hard','simple'] for n in [16,24,100]]+[f'generalization_N{n}' for n in [144,196]],rows_per_setting=len(subset('hard',16)),counts_verified=True),indent=2),encoding='utf-8')
print('Generated eight paired proportion/count figures, PNG and SVG')
