"""Compare existing training/validation histories across matched cohorts; no inference."""
import argparse
import json
from pathlib import Path


def classification(overall):
    """Recover exact confusion counts only when aggregate logs report no invalid answers."""
    a=overall;n=a['n'];pos=a['n_yes'];neg=a['n_no']
    tp=round(a['yes_recall']*pos);tn=round(a['no_recall']*neg)
    if a['n_format_fail']:
        return dict(tp=tp,tn=tn,positive_support=pos,negative_support=neg,
                    invalid_total=a['n_format_fail'],invalid_class_split='not saved in validation summary')
    fp=neg-tn;fn=pos-tp
    div=lambda x,y:x/y if y else None
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,positive_support=pos,negative_support=neg,
        invalid_positive=0,invalid_negative=0,coverage=1.,precision=div(tp,tp+fp),
        recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),specificity=div(tn,tn+fp),
        balanced_accuracy=(a['yes_recall']+a['no_recall'])/2)


def collect(roots,out):
    result=[]
    for root in roots:
        plan=json.loads((root/'launch_plan.json').read_text())
        for name,spec in sorted(plan.items()):
            c=spec['config'];history=[];training=[];tokens=0
            path=root/name/'metrics.jsonl'
            if path.exists():
                for line in path.read_text().splitlines():
                    try:r=json.loads(line)
                    except json.JSONDecodeError:continue  # may be reading an active writer
                    if 'tokens_seen' in r:
                        tokens=r['tokens_seen'];training.append({k:r.get(k) for k in
                            ['step','scale_stage','tokens_seen','trace_loss','answer_loss','update_time','mistake_batch_fraction']})
                    if 'free/overall/answer_accuracy' in r:
                        overall={k.removeprefix('free/overall/'):v for k,v in r.items() if k.startswith('free/overall/')}
                        stage=min(sum(r['step']>=x for x in c['train']['scale_stage_ends']),3)
                        history.append(dict(step=r['step'],tokens=tokens,stage=stage+1,nodes=[16,36,64,100][stage],
                            accuracy=overall['answer_accuracy'],positive=overall['yes_recall'],negative=overall['no_recall'],
                            legal=r['free/semantic/trace_valid_rate'],classification=classification(overall)))
            result.append(dict(cohort=root.name,name=name,depth=c['model']['layers'],rate=round(c['protocol']['mistake_rate']*100),
                seed=c['train']['model_seed'],ends=c['train']['scale_stage_ends'],history=history,training=training))
    out.mkdir(parents=True,exist_ok=True)
    (out/'history.json').write_text(json.dumps(result,separators=(',',':')))
    print('COLLECTED',len(result),'planned runs;',sum(bool(r['history']) for r in result),'with validation')


def plot(out,seeds=(0,1,3)):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import numpy as np
    fonts={f.name for f in font_manager.fontManager.ttflist}
    if 'Microsoft YaHei' in fonts:plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    runs=[r for r in json.loads((out/'history.json').read_text()) if r['seed'] in seeds]
    out=out/('s'+''.join(map(str,seeds))+'_range')
    out.mkdir(exist_ok=True)
    (out/'plot_settings.json').write_text(json.dumps(dict(seeds=list(seeds),line='arithmetic mean',
        shade='minimum to maximum across seeds; not confidence interval',validation_smoothing=False),indent=2))
    depths=sorted({r['depth'] for r in runs if r['history']})
    metrics=[('accuracy','全样本准确率'),('positive','可达样本召回率'),('negative','不可达样本准确率')]
    for filename,selected in [('accuracy_history',[metrics[0]]),('answer_history',metrics),('legality_history',[('legal','CoT 合法率')])]:
        fig,axes=plt.subplots(len(selected),len(depths),figsize=(14,3.8*len(selected)+1.2),squeeze=False,sharex=True,sharey=True)
        for col,depth in enumerate(depths):
            for row,(metric,title) in enumerate(selected):
                ax=axes[row,col]
                for a,b,n in zip([0,100,200,300],[100,200,300,400],[16,36,64,100]):
                    if row==0:ax.text((a+b)/2,102,f'N{n}',ha='center',fontsize=9,color='#526273')
                for rate,color in zip([0,30,60],['#487AAB','#E19D39','#BD5364']):
                    group=[r for r in runs if r['depth']==depth and r['rate']==rate and r['history']]
                    if not group:continue
                    steps=sorted(set.intersection(*[{h['step'] for h in r['history']} for r in group]))
                    values=[]
                    for r in group:
                        h={x['step']:x for x in r['history']}
                        y=[h[s][metric]*100 for s in steps];values.append(y)
                    ax.fill_between(np.array(steps)/1000,np.min(values,axis=0),np.max(values,axis=0),
                                    color=color,alpha=.18,linewidth=0)
                    ax.plot(np.array(steps)/1000,np.mean(values,axis=0),color=color,marker='o',ms=3,lw=2,label=f'{rate}%')
                ax.set_ylim(0,110);ax.set_yticks([0,25,50,75,100]);ax.set_xlim(0,400);ax.grid(alpha=.15)
                for x in [100,200,300]:ax.axvline(x,color='#697888',ls=':',lw=.8)
                ax.set_title(f'{depth}层 · {title}')
                if col==0:ax.set_ylabel('%')
                if row==len(selected)-1:ax.set_xlabel('训练步数（千步）')
        axes[0,-1].legend(title='实际插错比例',loc='lower right')
        fig.suptitle('matched_clean 课程训练｜'+('CoT 合法率' if selected[0][0]=='legal' else '答案分类表现'),fontsize=18,y=.985)
        fig.text(.5,.015,f'实线：seed {", ".join(map(str,seeds))} 的均值；同色阴影：种子间最小值至最大值（非置信区间），无平滑。每次验证64条，正负各32条。\n验证随课程切换 N16→N36→N64→N100；边界点100k/200k/300k已切换到下一规模，跨阶段不代表同分布变化。',ha='center',fontsize=10)
        fig.tight_layout(rect=[0,.07 if len(selected)>1 else .16,1,.95])
        for ext in ['png','svg']:fig.savefig(out/f'{filename}.{ext}',dpi=160)
        plt.close(fig)
    # Loss includes all layers with logged updates, even before first validation.
    loss_depths=sorted({r['depth'] for r in runs if r['training']})
    fig,axes=plt.subplots(1,len(loss_depths),figsize=(5*len(loss_depths),4.7),squeeze=False)
    for ax,depth in zip(axes[0],loss_depths):
        for rate,color in zip([0,30,60],['#487AAB','#E19D39','#BD5364']):
            group=[r for r in runs if r['depth']==depth and r['rate']==rate and r['training']]
            if not group:continue
            steps=sorted(set.intersection(*[{t['step'] for t in r['training']} for r in group]))
            edges=list(range(0,len(steps),20))
            x=[np.mean(steps[i:i+20])/1000 for i in edges]
            curves=[]
            for r in group:
                train={t['step']:t['trace_loss'] for t in r['training']}
                curves.append([np.mean([train[s] for s in steps[i:i+20]]) for i in edges])
            ax.fill_between(x,np.min(curves,axis=0),np.max(curves,axis=0),color=color,alpha=.18,linewidth=0)
            ax.plot(x,np.mean(curves,axis=0),color=color,label=f'{rate}%')
        ax.set_title(f'{depth}层');ax.set_xlabel('千步');ax.set_ylabel('teacher-forced trace CE');ax.set_yscale('log');ax.grid(alpha=.15)
    axes[0,-1].legend();fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(out/f'trace_loss.{ext}',dpi=150)
    plt.close(fig)
    lines=['# Matched curriculum histories','',
        f'Validation: 64 cases (32 reachable /32 unreachable), every20k updates. Retained seeds {list(seeds)}; mean line with min-max shading, not confidence intervals. Stage-end comparisons use80k/180k/280k/380k to avoid testing the next scale at the boundary. Final tests are separate.', '',
        '|Depth|Rate|Step|Graph N|Accuracy|Positive recall|Negative accuracy|CoT legal|',
        '|---|---|---|---|---|---|---|---|']
    for depth in depths:
        for rate in [0,30,60]:
            group=[r for r in runs if r['depth']==depth and r['rate']==rate and r['history']]
            for step in [80000,180000,280000,380000,400000]:
                hs=[h for r in group for h in r['history'] if h['step']==step]
                if not hs:continue
                vals=[np.mean([h[k] for h in hs])*100 for k in ['accuracy','positive','negative','legal']]
                lines.append(f'|{depth}|{rate}%|{step}|{hs[0]["nodes"]}|'+ '|'.join(f'{v:.2f}%' for v in vals)+'|')
    lines+=['','Every validation point/seed carries support and confusion metrics in history.json where no invalid answers were reported. If an invalid answer exists, the aggregate validation summary does not preserve its true-class split; this is explicitly marked, not guessed. No new inference was run.']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--roots',type=Path,nargs='+');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,3],help='Seeds included in means and min-max shading')
    a=p.parse_args()
    if a.roots:collect(a.roots,a.out)
    else:plot(a.out,a.seeds)
