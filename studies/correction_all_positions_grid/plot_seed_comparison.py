"""Plot audited final tests by seed and fixed seed subsets; no model inference.

Input is the results.json produced by check_results.py. Keep the complete-seed
analysis primary; dropping one seed is an explicitly labelled sensitivity check.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

TASKS=['n32','n64','main','deep','hard']
LABELS=['简单\nN32','简单\nN64','简单\nN100','窄深\nN100','复杂\nN100']
RATES=[0,30,60]
COLORS=['#487AAB','#DF8C38','#459B76']
METRICS={'accuracy':'回答准确率','legal':'CoT 合法率'}
COUNTS=['tp','tn','fp','fn','invalid_positive','invalid_negative','positive_support','negative_support']


def ratio(a,b):
    return a/b if b else None


def aggregate(rows):
    """Pool classification counts; retain equal-seed descriptions separately."""
    c={k:sum(r[k] for r in rows) for k in COUNTS}
    tp,tn,fp,fn=[c[k] for k in ['tp','tn','fp','fn']]
    n=c['positive_support']+c['negative_support']
    recall=ratio(tp,tp+fn);specificity=ratio(tn,tn+fp)
    c.update(n=n,precision=ratio(tp,tp+fp),recall=recall,f1=ratio(2*tp,2*tp+fp+fn),
        specificity=specificity,balanced_accuracy=(recall+specificity)/2 if recall is not None and specificity is not None else None,
        accuracy=(tp+tn)/n,coverage=(tp+tn+fp+fn)/n,
        positive_recall=tp/c['positive_support'],negative_accuracy=tn/c['negative_support'])
    for metric in METRICS:
        values=np.array([r[metric] for r in rows])
        c[metric+'_mean']=float(values.mean())
        c[metric+'_min']=float(values.min());c[metric+'_max']=float(values.max())
        c[metric+'_sd']=float(values.std(ddof=1)) if len(values)>1 else None
    assert abs(c['accuracy']-c['accuracy_mean'])<1e-12
    return c


def setup_font():
    font=Path(os.environ.get('COT_PLOT_FONT','C:/Windows/Fonts/msyh.ttc'))
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'svg.fonttype':'none','font.size':11})


def style(ax,title):
    ax.set_title(title,fontsize=13,fontweight='bold')
    ax.set_xticks(np.arange(5),LABELS)
    ax.set_ylim(0,1.10)
    ax.set_yticks(np.arange(0,1.01,.2));ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)


def save(fig,out,name,title,note):
    fig.suptitle(title,fontsize=18,fontweight='bold',y=.98)
    handles,labels=fig.axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.075),ncol=3,frameon=False)
    fig.text(.5,.023,note,ha='center',fontsize=10,color='#4B5563')
    for ext in ['png','svg']:fig.savefig(out/f'{name}.{ext}',dpi=180)
    plt.close(fig)


def draw(records,out):
    lookup={(r['depth'],r['rate'],r['seed'],r['task']):r for r in records}
    for metric,title in METRICS.items():
        fig,axes=plt.subplots(2,4,figsize=(23,10),sharey=True)
        fig.subplots_adjust(top=.88,bottom=.20,hspace=.32,wspace=.15)
        for row,depth in enumerate([6,9]):
            for seed in range(4):
                ax=axes[row,seed]
                for i,rate in enumerate(RATES):
                    values=[lookup[depth,rate,seed,t][metric] for t in TASKS]
                    ax.bar(np.arange(5)+(i-1)*.25,values,.23,color=COLORS[i],
                           label=f'{rate}%'+('（matched clean）' if rate==0 else ''))
                style(ax,f'{depth} 层 · seed{seed}'+('（敏感性分析排除项）' if seed==2 else ''))
                if seed==2:ax.set_facecolor('#FFF4EE')
                if seed==0:ax.set_ylabel(title)
        save(fig,out,f'01_per_seed_{metric}',f'各初始化种子对照｜{title}',
             '同层、同 seed 比较 0% / 30% / 60%；各模型训练 400k 步，采用最终 checkpoint。\n每任务 512 条（可达 / 不可达各 256）；回答无效计错；CoT 合法率为正负合并。')
        for tag,seeds,label in [('four_seeds',[0,1,2,3],'全部 4 个种子：seed0 / 1 / 2 / 3'),
                                ('three_seeds',[0,1,3],'排除 seed2：seed0 / 1 / 3（敏感性分析）')]:
            fig,axes=plt.subplots(1,2,figsize=(15,7),sharey=True)
            fig.subplots_adjust(top=.85,bottom=.25,wspace=.15)
            for ax,depth in zip(axes,[6,9]):
                for i,rate in enumerate(RATES):
                    values=np.array([[lookup[depth,rate,s,t][metric] for t in TASKS] for s in seeds])
                    center=np.arange(5)+(i-1)*.25;mean=values.mean(0)
                    ax.bar(center,mean,.23,color=COLORS[i],alpha=.85,
                        label=f'{rate}%'+('（matched clean）' if rate==0 else ''))
                    ax.vlines(center,values.min(0),values.max(0),color='#333333',lw=1)
                    for j,seed in enumerate(seeds):
                        ax.scatter(center+(j-(len(seeds)-1)/2)*.035,values[j],s=19,
                                   marker=['o','s','^','D'][seed],color='#243647',zorder=3)
                    for x,y in zip(center,mean):ax.text(x,y+.012,f'{100*y:.1f}',ha='center',va='bottom',fontsize=8,rotation=90)
                style(ax,f'{depth} 层')
            axes[0].set_ylabel(title)
            save(fig,out,f'{"02" if len(seeds)==4 else "03"}_{tag}_{metric}',f'{label}｜{title}',
                '柱：种子均值；点：各 seed；竖线：种子最小—最大值（不是置信区间）。\n各任务独立统计，包含正负样本；三种子图对所有层数及错误比例统一排除 seed2。')


def draw_confusion(records,out):
    """Four-quadrant answer plots, with invalid answers outside the matrix.

    Rows are actual YES/NO; columns are predicted YES/NO. Percentages use
    full true-class support, including invalid answers in the denominator.
    """
    index={(r['depth'],r['rate'],r['seed'],r['task']):r for r in records}
    subsets=[(f'seed{s}',[s],f'单种子 seed{s}') for s in range(4)]
    subsets += [('four_seeds',[0,1,2,3],'全部 4 种子：seed0 / 1 / 2 / 3'),
                ('three_seeds',[0,1,3],'排除 seed2：seed0 / 1 / 3（敏感性分析）')]
    columns=[(depth,rate) for depth in [6,9] for rate in RATES]
    for tag,seeds,title in subsets:
        fig,axes=plt.subplots(5,6,figsize=(19,14))
        fig.subplots_adjust(left=.10,right=.98,top=.88,bottom=.12,hspace=.60,wspace=.32)
        for row,task in enumerate(TASKS):
            for col,(depth,rate) in enumerate(columns):
                ax=axes[row,col];m=aggregate([index[depth,rate,s,task] for s in seeds])
                keys=[['tp','fn'],['fp','tn']]
                rgba=np.zeros((2,2,4))
                for y in range(2):
                    support=m['positive_support' if y==0 else 'negative_support']
                    for x in range(2):
                        key=keys[y][x];fraction=m[key]/support
                        cmap=plt.get_cmap('Greens' if x==y else 'Reds')
                        rgba[y,x]=cmap(.04+.84*fraction)
                        ax.text(x,y,f'{key.upper()}  {m[key]}\n{fraction:.1%}',ha='center',va='center',
                            color='white' if fraction>.65 else '#17212B',fontsize=9)
                ax.imshow(rgba,aspect='auto',zorder=-1)
                ax.set_xticks([0,1],['预测可达','预测不可达'],fontsize=8)
                ax.set_yticks([0,1],['真实可达','真实不可达'] if col==0 else ['',''],fontsize=8)
                ax.tick_params(length=0)
                ax.set_xticks([-.5,.5,1.5],minor=True);ax.set_yticks([-.5,.5,1.5],minor=True)
                ax.grid(which='minor',color='white',lw=2);ax.tick_params(which='minor',length=0)
                for spine in ax.spines.values():spine.set_visible(False)
                if row==0:ax.set_title(f'{depth} 层 · {rate}%'+('\nmatched clean' if rate==0 else '\n纠错训练'),fontsize=12,pad=10)
                if col==0:ax.set_ylabel(LABELS[row],fontsize=12,labelpad=15)
                invalid=m['invalid_positive']+m['invalid_negative']
                ax.set_xlabel(f"无效回答 正/负：{m['invalid_positive']}/{m['invalid_negative']}",
                    fontsize=8,color='#B23A35' if invalid else '#64748B',labelpad=4)
        fig.suptitle('回答结果四象限（TP / TN / FP / FN）\n'+title,fontsize=18,fontweight='bold',y=.97)
        fig.text(.5,.045,
            f'每格显示计数和对应真实类别的全支持比例；每种图：可达 {256*len(seeds)}、不可达 {256*len(seeds)}（查询 × 种子）。\n'
            '绿色：正确回答 TP / TN；红色：错误回答 FP / FN；颜色越深占比越高。无效回答在矩阵外单列，比例分母仍包含无效回答。\n'
            '全部模型训练 400k 步，使用最终 checkpoint；三种子图对所有组统一排除 seed2，完整四种子结果保留。',
            ha='center',fontsize=10,color='#475569')
        for ext in ['png','svg']:fig.savefig(out/f'04_confusion_{tag}.{ext}',dpi=180)
        plt.close(fig)


def draw_classification_metrics(records,out):
    """Derive companion metrics from the same quadrant counts, never fit data."""
    index={(r['depth'],r['rate'],r['seed'],r['task']):r for r in records}
    main=[('precision','Precision（精确率）'),('recall','Recall（有效正类召回率）'),
          ('f1','F1'),('specificity','特异度（有效负类）'),('balanced_accuracy','平衡准确率（有效回答）')]
    coverage=[('coverage','回答覆盖率'),('positive_recall','正类全支持召回率'),
              ('negative_accuracy','负类全支持正确率'),('accuracy','全样本回答准确率')]
    subsets=[(f'seed{s}',[s],f'单种子 seed{s}') for s in range(4)]
    subsets += [('four_seeds',[0,1,2,3],'全部 4 种子：seed0 / 1 / 2 / 3'),
                ('three_seeds',[0,1,3],'排除 seed2：seed0 / 1 / 3（敏感性分析）')]
    for family,metrics in [('05_classification_metrics',main),('06_answer_coverage',coverage)]:
        for tag,seeds,title in subsets:
            # Per-seed coverage is shown by the range in the pooled figures;
            # exact individual values remain in the audited per-seed table.
            if family.startswith('06') and len(seeds)==1:continue
            fig,axes=plt.subplots(2,len(metrics),figsize=(5*len(metrics),10),sharey=True)
            fig.subplots_adjust(left=.045,right=.99,top=.86,bottom=.22,hspace=.32,wspace=.16)
            for row,depth in enumerate([6,9]):
                for col,(metric,metric_title) in enumerate(metrics):
                    ax=axes[row,col]
                    for i,rate in enumerate(RATES):
                        pooled=[aggregate([index[depth,rate,s,t] for s in seeds]) for t in TASKS]
                        yy=np.array([np.nan if r[metric] is None else r[metric] for r in pooled])
                        x=np.arange(5)
                        ax.plot(x,yy,color=COLORS[i],marker=['o','s','^'][i],lw=2,ms=5,
                            label=f'{rate}%'+('（matched clean）' if rate==0 else ''))
                        if len(seeds)>1:
                            values=np.array([[index[depth,rate,s,t][metric] for t in TASKS] for s in seeds],dtype=float)
                            ax.fill_between(x,np.nanmin(values,axis=0),np.nanmax(values,axis=0),color=COLORS[i],alpha=.10)
                        for j,y in enumerate(yy):
                            if np.isnan(y):ax.text(j,.025,'N/A',color=COLORS[i],ha='center',fontsize=8)
                    style(ax,f'{depth} 层 · {metric_title}')
                    ax.set_ylim(0,1.04)
                    if col==0:ax.set_ylabel('指标值（%）')
            note=('实线：先合并保留种子的 TP/TN/FP/FN，再计算指标；阴影：逐 seed 最小—最大范围（不是置信区间）。'
                  if len(seeds)>1 else '每项指标由该 seed 的 TP/TN/FP/FN 计算；未定义指标标为 N/A。')
            note+='\n每任务每模型 512 条（可达 / 不可达各 256）；所有组使用相同查询和 400k 最终 checkpoint。'
            note+=('\n主指标中的 Recall / 特异度 / 平衡准确率只使用有效二分类回答；无效回答影响见配套覆盖率及全支持指标图。'
                   if family.startswith('05') else '\n覆盖率＝有效回答 / 全部查询；正负全支持指标及全样本准确率均将对应无效回答计为失败。')
            save(fig,out,f'{family}_{tag}',title+'｜'+('四象限配套分类指标' if family.startswith('05') else '回答覆盖率与全支持指标'),note)
    lines=['# 四象限配套指标图','',
        '同一批6/9层、0/30/60%、seed0–3模型，400k最终checkpoint。没有新推理或训练。',
        '每任务每模型正负各256条；先合并指定种子的计数，再计算图中指标。阴影为逐seed极值范围，不是置信区间。',
        '三种子对所有模型统一排除seed2，作为敏感性分析，不替代四种子结果。','',
        '|指标|定义|','|---|---|',
        '|Precision|TP/(TP+FP)|','|Recall|TP/(TP+FN)，有效正类分母|',
        '|F1|2TP/(2TP+FP+FN)|','|特异度|TN/(TN+FP)，有效负类分母|',
        '|平衡准确率|(Recall+特异度)/2，要求两项均有定义|',
        '|回答覆盖率|(TP+TN+FP+FN)/全部查询|',
        '|正类全支持召回率|TP/(TP+FN+无效正类)|',
        '|负类全支持正确率|TN/(TN+FP+无效负类)|',
        '|全样本回答准确率|(TP+TN)/全部查询，无效回答计错|','',
        '分母为0时保留N/A。主分类指标不能替代覆盖率及全支持指标。TP/TN/FP/FN与无效计数见四象限图及SEED_COMPARISON.md。','',
        '|范围|分类指标图|覆盖率及全支持图|','|---|---|---|']
    for tag,seeds,title in subsets:
        extra=f'[查看](06_answer_coverage_{tag}.png)' if len(seeds)>1 else '见逐seed数据表及汇总范围'
        lines.append(f'|{title}|[查看](05_classification_metrics_{tag}.png)|{extra}|')
    (out/'CLASSIFICATION_METRICS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def report(records,out):
    subsets={'four_seeds':[0,1,2,3],'three_seeds':[0,1,3]}
    grouped=[];paired=[]
    index={(r['depth'],r['rate'],r['seed'],r['task']):r for r in records}
    for subset,seeds in subsets.items():
        for depth in [6,9]:
            for rate in RATES:
                for task in TASKS:
                    rows=[index[depth,rate,s,task] for s in seeds]
                    grouped.append(dict(subset=subset,seeds=seeds,depth=depth,rate=rate,task=task,**aggregate(rows)))
                    if rate:
                        item=dict(subset=subset,depth=depth,rate=rate,task=task,seeds=seeds)
                        for metric in METRICS:
                            delta=[index[depth,rate,s,task][metric]-index[depth,0,s,task][metric] for s in seeds]
                            item[metric+'_delta']=float(np.mean(delta))
                            item[metric+'_improved']=sum(d>1e-12 for d in delta)
                            item[metric+'_tied']=sum(abs(d)<=1e-12 for d in delta)
                            item[metric+'_seed_deltas']=dict(zip(map(str,seeds),delta))
                        paired.append(item)
    (out/'aggregate.json').write_text(json.dumps(dict(groups=grouped,paired=paired),ensure_ascii=False,indent=2),encoding='utf-8')
    fields=['subset','depth','rate','task','n',*COUNTS,'precision','recall','f1','specificity','balanced_accuracy','accuracy','coverage','positive_recall','negative_accuracy','legal_mean','accuracy_sd','legal_sd']
    with (out/'aggregate_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(grouped)
    with (out/'per_seed_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),extrasaction='raise');w.writeheader();w.writerows(records)
    pct=lambda x:'N/A' if x is None else f'{100*x:.2f}%'
    lines=['# 跨层数、错误比例与初始化种子：最终结果对照','',
        '批次：dfs_paired_matched400k_s0123_20261104。6/9 层 × 0/30/60% × seed0/1/2/3；全部 400k 步最终 checkpoint。',
        '每模型每任务 512 条查询，可达/不可达各 256；同任务查询 ID、标签、顺序相同。没有新生成或重新训练。',
        '四种子为完整结果；三种子统一排除 seed2，只是用户指定的敏感性分析，不替代完整结果。跨 seed 重复的是同一组测试图，不把它们视为更多独立测试图。',
        '图中柱为种子等权均值，点为逐种子数值，竖线是极值范围而非置信区间。CoT 合法率来自原评估 semantic.trace_valid_rate，正负合并。',
        '混淆矩阵为保留种子的计数之和，分类指标由总计数计算；支持数为查询×种子。无效回答按类别单列，不进入常规混淆矩阵，在全样本准确率中计错。常规 Recall 的分母为有效正类，正类全支持 Recall 包含无效正类。',
        '完整逐 seed 指标在原 REPORT.md 和 per_seed_metrics.csv；本报告为固定 seed 子集的汇总。','']
    for subset,seeds in subsets.items():
        lines += [f'## {len(seeds)} 种子：{seeds}','',
            '|层数|错误比例|任务|TP/TN/FP/FN|正/负支持|无效正/负|P|R|F1|特异度|平衡准确率|全样本准确率|覆盖率|正类全支持Recall|负类全支持正确率|CoT合法率|',
            '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for r in grouped:
            if r['subset']!=subset:continue
            lines.append(f"|{r['depth']}|{r['rate']}%|{r['task']}|"+'/'.join(str(r[k]) for k in ['tp','tn','fp','fn'])+
                f"|{r['positive_support']}/{r['negative_support']}|{r['invalid_positive']}/{r['invalid_negative']}|"+
                '|'.join(pct(r[k]) for k in ['precision','recall','f1','specificity','balanced_accuracy','accuracy','coverage','positive_recall','negative_accuracy','legal_mean'])+'|')
        lines+=['','### 相对同层、同 seed 的 matched-clean 对照','',
            '|层数|错误比例|任务|准确率变化(pp)|提高种子数|合法率变化(pp)|提高种子数|',
            '|---|---|---|---|---|---|---|']
        for r in paired:
            if r['subset']==subset:lines.append(f"|{r['depth']}|{r['rate']}%|{r['task']}|{100*r['accuracy_delta']:+.2f}|{r['accuracy_improved']}/{len(seeds)}|{100*r['legal_delta']:+.2f}|{r['legal_improved']}/{len(seeds)}|")
    (out/'SEED_COMPARISON.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    selection=p.add_mutually_exclusive_group()
    selection.add_argument('--confusion-only',action='store_true',help='Only render the TP/TN/FP/FN quadrant figures')
    selection.add_argument('--metrics-only',action='store_true',help='Only render companion classification and coverage metrics')
    args=p.parse_args();data=json.loads(args.input.read_text());assert not data['missing']
    records=data['results'];assert len(records)==120
    expected={(d,r,s,t) for d in [6,9] for r in RATES for s in range(4) for t in TASKS}
    keys=[(r['depth'],r['rate'],r['seed'],r['task']) for r in records]
    assert len(keys)==len(set(keys)) and set(keys)==expected
    for r in records:
        assert r['positive_support']==r['negative_support']==256
        assert sum(r[k] for k in ['tp','tn','fp','fn','invalid_positive','invalid_negative'])==512
        assert abs(r['accuracy']-(r['tp']+r['tn'])/512)<1e-12
        assert abs(r['legal']*512-round(r['legal']*512))<1e-8
    args.out.mkdir(parents=True,exist_ok=True);setup_font()
    if not args.confusion_only and not args.metrics_only:
        report(records,args.out);draw(records,args.out)
    if not args.metrics_only:draw_confusion(records,args.out)
    if not args.confusion_only:draw_classification_metrics(records,args.out)
    print('Verified 120 model-task records; rendered the selected classification-result figures.')


if __name__=='__main__':main()
