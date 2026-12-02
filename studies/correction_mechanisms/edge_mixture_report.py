"""Summarize natural message mixtures and paired local causal interventions."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'studies/correction_all_positions_grid'))
from plot_seed_comparison import setup_font,plt,PercentFormatter
from cot_navigation.experiments.artifacts import sha_file

TASKS=['main','deep','hard','n32','n64']
TITLES=['普通N100','窄深N100','困难N100','简单N32','简单N64']
COLORS={0:'#487AAB',30:'#DF8C38',60:'#459B76'}


def read(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def rate(rows,fn):
    if not rows:return dict(n=0,queries=0,success=0,rate=None,query_macro=None)
    values=[float(fn(r)) for r in rows];by=defaultdict(list)
    for r,v in zip(rows,values):by[r['seed'],r['query']].append(v)
    return dict(n=len(rows),queries=len(by),success=float(sum(values)),rate=float(np.mean(values)),
        query_macro=float(np.mean([np.mean(v) for v in by.values()])))


def mean(rows,key):
    values=[r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else None


def constrained(r):
    d=r.get('direction_constraints',{})
    return d and d.get('applied_true_score_error',float('inf'))<1e-3 and d.get('applied_relative_norm_error',float('inf'))<1e-3


def metrics(rows):
    own=[r for r in rows if r['own_source']]
    native=[r for r in own if r['native_match'] and r['applicable']]
    errors=[r for r in native if r['kind']=='error' and not r['baseline_legal'] and r['error_kind'] in ['nonedge','out_of_graph']]
    normal=[r for r in native if r['kind']=='normal' and r['baseline_legal']]
    identity=[r for r in errors if r.get('probe',{}).get('ce',{}).get('single_all_correct')]
    false=[r for r in identity if r['probe']['ce']['mixture_nonoutgoing']]
    result=dict(contexts=len(rows),seeds=sorted({r['seed'] for r in rows}),native_own=len(own),
        native_matched=sum(r['native_match'] for r in own),native_error_n=len(errors),native_control_n=len(normal),
        route_mass_error=mean(errors,'route_mass'),entropy_error=mean(errors,'entropy'),
        message_cosine_error=mean(errors,'message_cosine_mean'),effective_rank_error=mean(errors,'message_effective_rank'),
        ce_single_all=rate(errors,lambda r:r['probe']['ce']['single_all_correct']),
        model_single_all=rate(errors,lambda r:r.get('model_single_all_identity_correct',False)),
        strict_witness=rate(errors,lambda r:r.get('model_single_all_identity_correct',False) and r['conditions']['hard_norm']['legal']),
        ridge_false_mix=rate(errors,lambda r:r['probe']['ridge']['mixture_nonoutgoing']),
        false_mix_given_single_correct=rate(identity,lambda r:r['probe']['ce']['mixture_nonoutgoing']),
        exact_model_given_false_mix=rate(false,lambda r:r['probe']['ce']['mixture_matches_model']),
        normal_false_mix=rate(normal,lambda r:r['probe']['ce']['mixture_nonoutgoing']),rescue={},harm={})
    for condition in ['uniform','power8','hard','power8_norm','hard_norm','weight_permutation','power8_all_edges']:
        subset=[r for r in errors if condition in r['conditions']]
        result['rescue'][condition]=rate(subset,lambda r:r['conditions'][condition]['legal'])
        for phase in ['node','stop']:
            subset=[r for r in normal if r['phase']==phase and condition in r['conditions']]
            result['harm'][condition+'_'+phase]=rate(subset,lambda r:not r['conditions'][condition]['legal'])
    result['rescue']['random_hard_norm']=rate(errors,lambda r:np.mean([v['legal'] for k,v in r['conditions'].items() if k.startswith('random_hard_norm_')]))
    suppress=[r for r in errors if r.get('direction_mode')=='suppress' and constrained(r)]
    inject=[r for r in normal if r.get('direction_mode')=='inject' and constrained(r)]
    result['direction']=dict(
        suppress_legal=rate(suppress,lambda r:r['conditions']['direction_suppress']['legal']),
        suppress_target_removed=rate(suppress,lambda r:r['conditions']['direction_suppress']['pred']!=r['direction_target']),
        suppress_random_legal=rate(suppress,lambda r:np.mean([v['legal'] for k,v in r['conditions'].items() if k.startswith('direction_random_')])),
        inject_target=rate(inject,lambda r:r['conditions']['direction_inject']['pred']==r['direction_target']),
        inject_random_target=rate(inject,lambda r:np.mean([v['pred']==r['direction_target'] for k,v in r['conditions'].items() if k.startswith('direction_random_')])))
    return result


def paired(rows):
    by=defaultdict(dict)
    for r in rows:by[r['depth'],r['seed'],r['task'],r['prefix_sha256']][r['rate']]=r
    groups=defaultdict(list)
    for (depth,seed,task,_),models in by.items():
        b=models.get(0)
        if not b or not b['own_source'] or b['kind']!='error' or not b['native_match'] or not b['applicable'] or b['baseline_legal']:continue
        for treatment in [30,60]:
            c=models.get(treatment)
            if c:groups[depth,treatment,task].append((b,c))
    result=[]
    for (depth,treatment,task),pairs in groups.items():
        result.append(dict(depth=depth,rate=treatment,task=task,n=len(pairs),seeds=sorted({b['seed'] for b,c in pairs}),
            correction_legal=sum(c['baseline_legal'] for b,c in pairs),
            baseline_hard_norm_legal=sum(b['conditions']['hard_norm']['legal'] for b,c in pairs),
            correction_hard_norm_legal=sum(c['conditions'].get('hard_norm',c['conditions']['sham'])['legal'] for b,c in pairs),
            prevented=sum(c['baseline_legal'] for b,c in pairs),
            baseline_rescue_on_prevented=sum(c['baseline_legal'] and b['conditions']['hard_norm']['legal'] for b,c in pairs),
            baseline_route_mean=float(np.mean([b['route_mass'] for b,c in pairs])),
            correction_route_mean=float(np.mean([c['route_mass'] for b,c in pairs])),
            baseline_entropy_mean=mean([b for b,c in pairs],'entropy'),correction_entropy_mean=mean([c for b,c in pairs],'entropy'),
            baseline_probe_false=sum(b['probe']['ce']['mixture_nonoutgoing'] for b,c in pairs),
            correction_probe_false=sum(c.get('probe',{}).get('ce',{}).get('mixture_nonoutgoing',False) for b,c in pairs)))
    return result


def route_sensitivity(out):
    path=out/'route_carrier_check/results.json.gz'
    if not path.exists():return dict(complete=False,groups=[],paired=[])
    d=read(path);by=defaultdict(list);pairs=defaultdict(dict)
    for r in d['rows']:
        by[r['depth'],r['rate'],r['task']].append(r)
        pairs[r['depth'],r['seed'],r['task'],r['prefix_sha256']][r['rate']]=r
    groups=[]
    for (depth,rate_,task),rr in by.items():
        error=[r for r in rr if r['own_source'] and r['native_match'] and r['applicable'] and r['kind']=='error' and not r['baseline_legal']]
        normal=[r for r in rr if r['own_source'] and r['native_match'] and r['applicable'] and r['kind']=='normal' and r['baseline_legal']]
        groups.append(dict(depth=depth,rate=rate_,task=task,seeds=sorted({r['seed'] for r in rr}),
            rescue=rate(error,lambda r:r['conditions']['hard_norm']['legal']),
            random_rescue=rate(error,lambda r:np.mean([v['legal'] for k,v in r['conditions'].items() if k.startswith('random_')])),
            node_harm=rate([r for r in normal if r['phase']=='node'],lambda r:not r['conditions']['hard_norm']['legal']),
            stop_harm=rate([r for r in normal if r['phase']=='stop'],lambda r:not r['conditions']['hard_norm']['legal'])))
    pair_by=defaultdict(list)
    for (depth,seed,task,_),mm in pairs.items():
        b=mm.get(0)
        if b and b['own_source'] and b['native_match'] and b['kind']=='error' and b['applicable'] and not b['baseline_legal']:
            for treatment in [30,60]:
                c=mm.get(treatment)
                if c:pair_by[depth,treatment,task].append((b,c))
    paired=[]
    for (depth,treatment,task),pp in pair_by.items():
        paired.append(dict(depth=depth,rate=treatment,task=task,n=len(pp),correction_legal=sum(c['baseline_legal'] for b,c in pp),
            baseline_concentrated=sum(b['conditions']['hard_norm']['legal'] for b,c in pp),
            correction_concentrated=sum(c['conditions'].get('hard_norm',dict(legal=c['baseline_legal']))['legal'] for b,c in pp)))
    return dict(complete=d['complete'],groups=groups,paired=paired)


def finish(fig,out,name,title,note):
    fig.suptitle(title,fontsize=17,fontweight='bold',y=.98)
    h,l=fig.axes[0].get_legend_handles_labels()
    if h:fig.legend(h,l,loc='lower center',bbox_to_anchor=(.5,.075),ncol=4,frameon=False)
    fig.text(.5,.025,note,ha='center',fontsize=9,color='#475569')
    for ext in ['png','svg']:fig.savefig(out/f'{name}.{ext}',dpi=170)
    plt.close(fig)


def plot(groups,paired_rows,out,complete):
    setup_font();lookup={(g['depth'],g['rate'],g['task']):g for g in groups}
    prefix='' if complete else '[部分结果] '
    for metric,title,name in [('false_mix_given_single_correct','单边均读对时，混合读出非后继的比例','01_mixture_false'),
                              ('hard_norm','保持贡献范数后集中到最大权重边：首错挽回比例','02_concentration_rescue')]:
        fig,axes=plt.subplots(1,2,figsize=(14,6),squeeze=False);fig.subplots_adjust(top=.83,bottom=.25,wspace=.2)
        for ax,depth in zip(axes[0],[6,9]):
            for rate_ in [0,30,60]:
                vv=[]
                for t in TASKS:
                    g=lookup.get((depth,rate_,t));v=(g[metric]['rate'] if metric!='hard_norm' else g['rescue'][metric]['rate']) if g else None
                    vv.append(np.nan if v is None else v)
                ax.plot(range(5),vv,marker='o',color=COLORS[rate_],label=f'{rate_}%')
            ax.set_title(f'{depth}层');ax.set_xticks(range(5),TITLES,rotation=15);ax.set_ylim(0,1.04)
            ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.15)
        finish(fig,out,name,prefix+title,
            '仅自然首错、原始token复现且至少两条出边有可测贡献的位置；错误类型按图外节点/非出边富集，不能当总体错误率。\n无定义的组留空；样本数、独立query×seed支持、正常候选与停止位置的破坏率，以及随机对照见报告。')
    lookup={(g['depth'],g['rate'],g['task']):g for g in paired_rows}
    fig,axes=plt.subplots(2,2,figsize=(14,10));fig.subplots_adjust(top=.87,bottom=.20,hspace=.35,wspace=.20)
    for row,depth in enumerate([6,9]):
        for col,rate_ in enumerate([30,60]):
            ax=axes[row,col]
            for key,label,color in [('correction_legal','纠错模型原始','#DF8C38'),('baseline_hard_norm_legal','baseline 集中后','#487AAB'),('correction_hard_norm_legal','纠错模型集中后','#459B76')]:
                vv=[]
                for task in TASKS:
                    g=lookup.get((depth,rate_,task));vv.append(g[key]/g['n'] if g and g['n'] else np.nan)
                ax.plot(range(5),vv,marker='o',color=color,label=label)
            ax.set_title(f'{depth}层 · {rate_}% 对照');ax.set_xticks(range(5),TITLES,rotation=15)
            ax.set_ylim(0,1.04);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.15)
    finish(fig,out,'03_paired_prefix',prefix+'相同 baseline 首错前缀：纠错模型与干预对照',
        '每个位置给同层同seed的模型完全相同的合法前缀；baseline 原始输出在这些位置均错误。\n比例是下一候选token合法率，不是自由生成导航准确率；保范数集中操作仍可能改变多个语义特征。')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output
    plan_hash=sha_file(out/'plan.json');rows=[];cases=[];sources={}
    for path in sorted((out/'results').glob('*.json.gz')):
        data=read(path)
        if not data['complete']:continue
        assert data['identity']['plan']==plan_hash
        m=data['identity']['model'];cases.append((m['id'],data['identity']['task']));sources[path.name]=sha_file(path)
        for r in data['rows']:rows.append(dict(r,depth=m['layers'],rate=round(m['error_rate']*100),seed=m['seed'],task=data['identity']['task'],receiver_id=m['id']))
    status=json.loads((out/'status.json').read_text());complete=status['phase']=='complete' and len(cases)==120
    groups=[];by_model=defaultdict(list);by_group=defaultdict(list)
    for r in rows:by_model[r['receiver_id'],r['task']].append(r);by_group[r['depth'],r['rate'],r['task']].append(r)
    for (depth,rate_,task),rr in by_group.items():
        g=dict(depth=depth,rate=rate_,task=task,**metrics(rr),by_label={str(label):metrics([r for r in rr if r['label']==label]) for label in [0,1]},
            by_error_type={kind:metrics([r for r in rr if r['error_type']==kind]) for kind in ['candidate_nonedge','candidate_out_of_graph']})
        groups.append(g)
    pairs=paired(rows)
    audit=dict(complete_cases=len(cases),contexts=len(rows),shams=sum(r['sham_error']<.01 for r in rows),
        max_sham_error=max([r['sham_error'] for r in rows] or [0]),
        full_hooks=sum('full_hook_error' in r for r in rows),max_full_hook_error=max([r['full_hook_error'] for r in rows if 'full_hook_error' in r] or [0]),
        max_reconstruction_error=max([r['reconstruction_error'] for r in rows] or [0]),
        native_own=sum(r['own_source'] for r in rows),native_own_matched=sum(r['own_source'] and r['native_match'] for r in rows),
        checked_directions=sum(bool(constrained(r)) for r in rows),sources=sources)
    route_check=route_sensitivity(out)
    data=dict(complete=complete,groups=groups,paired=pairs,audit=audit,route_check=route_check,
        per_model=[dict(model=k[0],task=k[1],metrics=metrics(v)) for k,v in by_model.items()])
    (out/'summary.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    lines=['# 多边消息混合：baseline 与纠错模型','',f"状态：{'完整' if complete else '部分'}，{len(cases)}/120 模型×任务。",'',
        '复用24个400k冻结模型和已缓存自然轨迹，不重新导航生成。候选图外/非出边首错按标签和类型富集，另选正常续写/停止对照；不把富集样本的比例当作全局错误率。',
        '每模型用64条train图训练边身份线性读出，32条val图定位载体层/偏移并选步；未使用test选层。先按验证集出边attention总量排序，选择CE验证准确率至少95%的最高路由载体；均不达标时显式回退为CE准确率×路由量最大者。Ridge只作敏感性对照。测试是独立图上的自然前缀。',
        '每个head的消息为 W_O V；所有模型均单头。路由包括当前节点的全部出边，不借助visited/剩余候选预先过滤。保范数集中与保attention总量是不同约束。',
        '主要自然首错分析排除FP32前向不能复现原BF16 token的位置，保留排除率。共享前缀比较则是受控条件预测，不冒充其他模型自己的自然轨迹。',
        '方向干预固定QK、组外贡献和历史，保持真实出边CE分数及贡献范数；随机对照匹配同样约束和编辑幅度。约束保持不等于保持全部语义。只干预当前行并重算后续层。',
        '所有指标均是局部下一token或消息身份，不评估YES/NO最终回答。每位置的3次随机重复先平均，不能当3个独立样本。',
        '模型分别校准carrier层和位置，跨模型的所选层attention总量不能直接当同层路由优势。低路由/最后层的阴性干预也不能排除其他层或CoT中介的作用。正常位置数量较少，尤其停止位置的破坏率不宜作精确估计。',
        '多边相加发生于相同residual空间是架构事实；单凭attention分散或向量余弦不足以证明错误。探针假节点、真实模型单边拆分和干预都需联合判断；正常位置定向注入失败时不声称已证明该方向充分致错。','',
        '## 校验','',json.dumps({k:v for k,v in audit.items() if k!='sources'},ensure_ascii=False),'',
        '## 自然首错中的消息混合与因果挽回','',
        '|层数|比例|任务|seed|自然首错n|单边探针均对|单边均对后混合非后继|假混合与模型错token相同|保范数hard挽回|等幅随机挽回|正常节点破坏|正常停止破坏|',
        '|---|---|---|---|---|---|---|---|---|---|---|---|']
    def fmt(v):return 'N/A' if not v or v['rate'] is None else f"{v['success']:.1f}/{v['n']}={v['rate']:.1%}"
    for g in sorted(groups,key=lambda g:(g['depth'],g['rate'],TASKS.index(g['task']))):
        lines.append(f"|{g['depth']}|{g['rate']}%|{g['task']}|{g['seeds']}|{g['native_error_n']}|"+
            '|'.join(fmt(v) for v in [g['ce_single_all'],g['false_mix_given_single_correct'],g['exact_model_given_false_mix'],g['rescue']['hard_norm'],g['rescue']['random_hard_norm'],g['harm']['hard_norm_node'],g['harm']['hard_norm_stop']])+'|')
    lines+=['','## 载体校准与独立单边验证','',
        '|模型|层(1起)|目标节点偏移|val路由总量|CE验证准确率|候选数|','|---|---|---|---|---|---|']
    for path in sorted((out/'calibration').glob('*.json')):
        cal=json.loads(path.read_text());c=cal['chosen']
        lines.append(f"|{cal['model']}|{c['layer']+1}|{c['offset']}|{c['outgoing_mass']:.5f}|{cal['ce_fit']['validation_accuracy']:.3%}|{len(cal.get('ce_candidates',[]))}|")
    lines+=['','|层数|比例|任务|错误n|真实模型每条单边均输出该边目标|前项且保范数集中挽回|Ridge混合非后继|','|---|---|---|---|---|---|---|']
    for g in sorted(groups,key=lambda g:(g['depth'],g['rate'],TASKS.index(g['task']))):
        lines.append(f"|{g['depth']}|{g['rate']}%|{g['task']}|{g['native_error_n']}|"+'|'.join(fmt(g[k]) for k in ['model_single_all','strict_witness','ridge_false_mix'])+'|')
    lines+=['','## 相同 baseline 首错前缀的配对比较','',
        '|层数|比例|任务|seed|n|纠错原始合法|baseline集中后合法|纠错集中后合法|纠错原本能避免的错误中baseline被集中救回|baseline/纠错 路由质量|baseline/纠错 熵|',
        '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in pairs:
        lines.append(f"|{r['depth']}|{r['rate']}%|{r['task']}|{r['seeds']}|{r['n']}|{r['correction_legal']}|{r['baseline_hard_norm_legal']}|{r['correction_hard_norm_legal']}|{r['baseline_rescue_on_prevented']}/{r['prevented']}|{r['baseline_route_mean']:.3f}/{r['correction_route_mean']:.3f}|{r['baseline_entropy_mean']}/{r['correction_entropy_mean']}|")
    lines+=['','## 方向干预','',
        '|层数|比例|任务|抑制后合法|随机抑制后合法|原错token消失|正常位置注入指定错误token|随机注入指定token|',
        '|---|---|---|---|---|---|---|---|']
    for g in groups:
        dd=g['direction'];lines.append(f"|{g['depth']}|{g['rate']}%|{g['task']}|"+'|'.join(fmt(dd[k]) for k in ['suppress_legal','suppress_random_legal','suppress_target_removed','inject_target','inject_random_target'])+'|')
    lines+=['','## 不要求身份探针可解码：最大验证路由载体的敏感性检查','',
        f"完成：{route_check['complete']}。该分析不以test或挽回率选层，用验证集出边attention总量最大的位置做相同集中干预。",'',
        '|层数|比例|任务|保范数集中挽回|等幅随机|正常节点破坏|正常停止破坏|','|---|---|---|---|---|---|---|']
    for g in sorted(route_check['groups'],key=lambda g:(g['depth'],g['rate'],TASKS.index(g['task']))):
        lines.append(f"|{g['depth']}|{g['rate']}%|{g['task']}|"+'|'.join(fmt(g[k]) for k in ['rescue','random_rescue','node_harm','stop_harm'])+'|')
    lines+=['','|层数|比例|任务|baseline错误n|纠错原始合法|baseline集中后|纠错集中后|','|---|---|---|---|---|---|---|']
    for g in route_check['paired']:
        lines.append(f"|{g['depth']}|{g['rate']}%|{g['task']}|{g['n']}|{g['correction_legal']}|{g['baseline_concentrated']}|{g['correction_concentrated']}|")
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    examples=[]
    for r in rows:
        if r['own_source'] and r['native_match'] and not r['baseline_legal'] and r['applicable']:
            p=r['probe']['ce']
            if p['single_all_correct'] and p['mixture_nonoutgoing'] and p['mixture_matches_model'] and r['conditions']['hard_norm']['legal']:
                if sum(x['receiver_id']==r['receiver_id'] and x['task']==r['task'] for x in examples)<2:examples.append(r)
    (out/'examples.json').write_text(json.dumps(examples,ensure_ascii=False),encoding='utf-8')
    figures=out/'figures';figures.mkdir(exist_ok=True);plot(groups,pairs,figures,complete)
    print('REPORTED EDGE MIXTURE',len(cases),'cases',len(rows),'receivers',flush=True)


if __name__=='__main__':main()
