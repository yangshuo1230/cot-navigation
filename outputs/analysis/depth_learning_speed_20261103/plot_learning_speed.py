"""Plot existing fixed-scale validation only; no new model evaluation."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator,ScalarFormatter

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'learning_speed_20261103.json').read_text())
DEPTHS=[3,6,9,12]
COLORS=['#3377AA','#DD8531','#32966D','#AB5D9D']
PROTOCOLS=['dfs_nodes','dfs_state']
NAMES={'dfs_nodes':'DFS Node','dfs_state':'DFS State'}
available={f.name for f in font_manager.fontManager.ttflist}
font=next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','SimHei']if f in available),'DejaVu Sans')
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':11,
    'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'path','savefig.facecolor':'white'})
out=HERE/'figures';out.mkdir(exist_ok=True)

for scale,name,title in [(12,'learning_speed_fixed_n12','__COT_PRIVATE_TEXT_00000__'),
                         (100,'learning_speed_n100_stage','__COT_PRIVATE_TEXT_00001__')]:
    fig,axes=plt.subplots(2,2,figsize=(13.6,9.2),sharex=True,sharey=True)
    fig.subplots_adjust(left=.08,right=.98,bottom=.19,top=.81,hspace=.22,wspace=.16)
    fig.suptitle(title,x=.08,ha='left',y=.97,fontsize=20,fontweight='bold')
    subtitle='__COT_PRIVATE_TEXT_00002__'
    fig.text(.08,.9,subtitle,fontsize=10,color='#526273')
    for i,proto in enumerate(PROTOCOLS):
        for j,(key,label) in enumerate([('accuracy','__COT_PRIVATE_TEXT_00003__'),('legality','__COT_PRIVATE_TEXT_00004__')]):
            ax=axes[i,j]
            for depth,color in zip(DEPTHS,COLORS):
                models=sorted([m for m in data['models']if m['protocol']==proto and m['depth']==depth],key=lambda m:m['seed'])
                points=[m['fixed_n12']if scale==12 else [x for x in m['points']if x['n']==100]for m in models]
                assert [x['step']for x in points[0]]==[x['step']for x in points[1]]
                steps=np.array([x['step']for x in points[0]])
                x=steps/1000 if scale==12 else (steps-800000)/1000
                y=np.array([[p[key]*100 for p in pp]for pp in points])
                ax.fill_between(x,y.min(0),y.max(0),color=color,alpha=.12,lw=0)
                for v in y:ax.plot(x,v,color=color,lw=.85,alpha=.35)
                ax.plot(x,y.mean(0),'-o',color=color,lw=2,ms=4,label='__COT_PRIVATE_TEXT_00005__')
            ax.set_title('__COT_PRIVATE_TEXT_00006__',fontsize=12,pad=11)
            ax.set_ylim(-2,103);ax.set_yticks(range(0,101,20));ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
            ax.axhline(90,color='#8795A0',lw=.8,ls='--')
            if scale==12:
                ax.set_xscale('log');ax.set_xlim(18,1100)
                ax.xaxis.set_major_locator(FixedLocator([20,40,60,100,200,400,1000]));ax.xaxis.set_major_formatter(ScalarFormatter())
                ax.axvline(100,color='#7D8993',lw=.8,ls=':');ax.axvspan(100,1100,color='#CCD6DD',alpha=.13,zorder=0)
            else:ax.set_xlim(15,205);ax.set_xticks([20,60,100,140,180,200])
            if j==0:ax.set_ylabel('__COT_PRIVATE_TEXT_00007__')
            if i==1:ax.set_xlabel('__COT_PRIVATE_TEXT_00008__'if scale==12 else '__COT_PRIVATE_TEXT_00009__')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.53,.085),ncol=4,frameon=False)
    note=('__COT_PRIVATE_TEXT_00010__'
          if scale==12 else '__COT_PRIVATE_TEXT_00011__')
    fig.text(.08,.035,note,fontsize=9,color='#526273')
    fig.text(.08,.005,'__COT_PRIVATE_TEXT_00012__',fontsize=9,color='#526273')
    for ext in ['png','svg','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=210,bbox_inches='tight')
    plt.close(fig)

lines=['__COT_PRIVATE_TEXT_00013__','',
    '__COT_PRIVATE_TEXT_00014__',
    '__COT_PRIVATE_TEXT_00015__',
    '__COT_PRIVATE_TEXT_00016__','',
    '__COT_PRIVATE_TEXT_00017__',
    '|---|---:|---:|---:|---:|---:|---:|']
csvrows=[]
for m in data['models']:
    pp=m['fixed_n12'];first={k:next((p['step']for p in pp if p[k]>=.9),None)for k in ['accuracy','legality']}
    lines.append(f"| {NAMES[m['protocol']]} | {m['depth']} | {m['seed']} | "+' | '.join(str(first[k])if first[k]is not None else '__COT_PRIVATE_TEXT_00018__'for k in ['accuracy','legality'])+'__COT_PRIVATE_TEXT_00019__')
    for n,points in [(12,pp),(100,[x for x in m['points']if x['n']==100])]:
        for p in points:csvrows.append([m['protocol'],m['depth'],m['seed'],n,p['step'],p['accuracy'],p['legality']])
(HERE/'LEARNING_SPEED_20261103.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
with (HERE/'learning_speed_20261103.csv').open('w',newline='')as f:
    writer=csv.writer(f);writer.writerow(['protocol','depth','seed','validation_n','step','answer_accuracy','positive_cot_validity']);writer.writerows(csvrows)
print('Saved 2 figures in PNG/SVG/PDF, CSV and threshold report')
