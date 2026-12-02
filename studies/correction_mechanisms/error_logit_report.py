"""Compact CPU-only summaries and Chinese plots of frozen error-logit results."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/analysis/error_logit_margin/legacy6_s0123_main_all_20261104'


def read(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def stats(rows):
    if not rows:return dict(n=0)
    rank=np.asarray([r['best_legal_rank'] for r in rows])
    gap=np.asarray([-r['margin_legal_minus_top'] for r in rows])
    return dict(n=len(rows),queries=len({r['query'] for r in rows}),
        seeds=sorted({r['seed'] for r in rows}),
        rank_le2=float(np.mean(rank<=2)),rank_le5=float(np.mean(rank<=5)),rank_le10=float(np.mean(rank<=10)),
        rank_median=float(np.median(rank)),gap_le1=float(np.mean(gap<=1)),gap_le2=float(np.mean(gap<=2)),
        gap_median=float(np.median(gap)),legal_mass_mean=float(np.mean([r['legal_mass'] for r in rows])),
        best_legal_p_mean=float(np.mean([r['best_legal_p'] for r in rows])),
        best_legal_p_ge10=float(np.mean([r['best_legal_p']>=.1 for r in rows])),
        best_legal_p_ge25=float(np.mean([r['best_legal_p']>=.25 for r in rows])),
        natural_p_mean=float(np.mean([r['natural_p'] for r in rows])),
        argmax_legal=float(np.mean([r['argmax_legal'] for r in rows])),
        natural_argmax_agreement=float(np.mean([r['argmax']==r['natural_token'] for r in rows])))


TYPE_NAMES={
    'candidate_out_of_graph':'候选出现图外节点',
    'candidate_nonedge':'候选出现无直接出边的图内节点',
    'candidate_omission':'候选遗漏（提前结束字段）',
    'candidate_visited':'候选包含已访问节点',
    'candidate_duplicate':'候选重复节点',
    'candidate_format':'候选字段格式错误',
    'visited_omission':'visited 遗漏节点',
    'visited_out_of_graph':'visited 出现图外节点',
    'action_wrong_operator':'动作操作符错误',
    'action_push_out_of_graph':'PUSH 参数为图外节点',
}


def type_breakdown(rows, paired):
    """Same first-error population as the primary report; no inference/refitting."""
    own=[r for r in rows if r['own'] and r['offset']==0]
    kinds=sorted({r['error_kind'] for r in own},
        key=lambda k:-sum(r['error_kind']==k for r in own))
    out=dict(own=[],paired=[],donor_balanced=[])
    lines=['# 首错具体类型：合法下一 token 分数', '',
        '普通 N100，普通/30%纠错各4种子；每模型正负查询各256条。只分类首错，不是轨迹中的全部错误。',
        '沿用主实验同一套首错位置、合法下一token集合与分数；本次只做CPU重分组，不重新生成。',
        '各类型的两模型自身首错样本不同，分数差不能单独作为训练因果效应。小样本类型仅描述，不推断稳定差异。',
        'gap为最大logit减去最强合法token的logit；概率为全词表softmax概率；合法token排除MISTAKE/STOP。']
    for label in ['all',1,0]:
        lines += ['', '## '+{'all':'正负合并',1:'可达正样本',0:'不可达负样本'}[label], '',
            '|首错类型|模型|数量|占本组首错|正/负数量|前2比例|前5比例|gap≤1|gap中位数|最强合法概率均值|合法总概率均值|重算一致率|',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for kind in kinds:
            for group in ['l6_p0','l6_p30']:
                total=[r for r in own if r['receiver_group']==group and (label=='all' or r['label']==label)]
                rs=[r for r in total if r['error_kind']==kind]
                s=stats(rs);support=dict(positive=sum(r['label']==1 for r in rs),negative=sum(r['label']==0 for r in rs))
                item=dict(label=label,kind=kind,name=TYPE_NAMES.get(kind,kind),group=group,
                    fraction=s['n']/len(total) if total else None,support=support,**s,
                    consistent=stats([r for r in rs if r['argmax']==r['natural_token']]),
                    per_seed=[dict(seed=seed,**stats([r for r in rs if r['seed']==seed])) for seed in range(4)])
                out['own'].append(item)
                cells=[item['name'],'普通' if group=='l6_p0' else '纠错',str(s['n']),
                    f"{item['fraction']:.2%}" if total else 'N/A',f"{support['positive']}/{support['negative']}"]
                cells += [f'{s[k]:.2%}' if s['n'] else 'N/A' for k in ['rank_le2','rank_le5','gap_le1']]
                cells += [f"{s['gap_median']:.3f}" if s['n'] else 'N/A']
                cells += [f'{s[k]:.2%}' if s['n'] else 'N/A' for k in ['best_legal_p_mean','legal_mass_mean','natural_argmax_agreement']]
                lines.append('|'+'|'.join(cells)+'|')
        lines+=['','同类型配对（两receiver读同前缀，排除donor自身重算argmax不一致）：','',
            '|类型|前缀来源|配对数|普通合法总概率|纠错合法总概率|纠错−普通|普通合法argmax率|纠错合法argmax率|',
            '|---|---|---:|---:|---:|---:|---:|---:|']
        for kind in kinds:
            donors={}
            for donor in ['l6_p0','l6_p30']:
                pp=[v for v in paired.values() if len(v)==2 and v['l6_p0']['donor_group']==donor and
                    v['l6_p0']['error_kind']==kind and (label=='all' or v['l6_p0']['label']==label)]
                pp=[v for v in pp if v[donor]['argmax']==v[donor]['natural_token']]
                if not pp:continue
                b=stats([v['l6_p0'] for v in pp]);c=stats([v['l6_p30'] for v in pp])
                ss=[]
                for seed in range(4):
                    sp=[v for v in pp if v['l6_p0']['seed']==seed]
                    if sp:ss.append(dict(seed=seed,n=len(sp),
                        legal_mass_delta=float(np.mean([v['l6_p30']['legal_mass']-v['l6_p0']['legal_mass'] for v in sp]))))
                item=dict(label=label,kind=kind,donor=donor,n=len(pp),baseline=b,correction=c,
                    legal_mass_delta=c['legal_mass_mean']-b['legal_mass_mean'],per_seed=ss)
                out['paired'].append(item);donors[donor]=item
                cells=[TYPE_NAMES.get(kind,kind),'普通' if donor=='l6_p0' else '纠错',str(len(pp)),
                    f"{b['legal_mass_mean']:.2%}",f"{c['legal_mass_mean']:.2%}",f"{item['legal_mass_delta']:+.2%}",
                    f"{b['argmax_legal']:.2%}",f"{c['argmax_legal']:.2%}"]
                lines.append('|'+'|'.join(cells)+'|')
            if len(donors)==2:
                ss=[]
                for seed in range(4):
                    a=[r for d in donors.values() for r in d['per_seed'] if r['seed']==seed]
                    if len(a)==2:ss.append(dict(seed=seed,legal_mass_delta=float(np.mean([r['legal_mass_delta'] for r in a]))))
                if ss:out['donor_balanced'].append(dict(label=label,kind=kind,per_seed=ss,
                    legal_mass_delta=float(np.mean([r['legal_mass_delta'] for r in ss])),supporting_seeds=len(ss)))
        lines+=['','每seed内两类donor等权，再对有共同支持的seed等权（合法总概率，纠错−普通）：','',
                '|类型|共同支持种子数|平均差|各种子差|','|---|---:|---:|---|']
        for r in out['donor_balanced']:
            if r['label']!=label:continue
            lines.append('|'+TYPE_NAMES.get(r['kind'],r['kind'])+'|'+str(r['supporting_seeds'])+
                '|'+f"{r['legal_mass_delta']:+.2%}"+'|'+', '.join(
                    f"s{x['seed']} {x['legal_mass_delta']:+.2%}" for x in r['per_seed'])+'|')
        lines+=['','敏感性分析：仅保留自身重算argmax一致的位置：','',
            '|类型|模型|n|前2比例|前5比例|gap≤1|最强合法概率均值|合法总概率均值|',
            '|---|---|---:|---:|---:|---:|---:|---:|']
        for r in out['own']:
            if r['label']!=label or not r['consistent']['n']:continue
            s=r['consistent']
            lines.append('|'+TYPE_NAMES.get(r['kind'],r['kind'])+'|'+('普通' if r['group']=='l6_p0' else '纠错')+
                '|'+str(s['n'])+'|'+'|'.join(f'{s[k]:.2%}' for k in ['rank_le2','rank_le5','gap_le1','best_legal_p_mean','legal_mass_mean'])+'|')
    (OUT/'TYPE_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--plot',action='store_true');p.add_argument('--plot-only',action='store_true');a=p.parse_args()
    if a.plot_only:
        summary=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
        assert summary['complete'],'Only render complete comparisons'
        plot(summary);return
    rows=[];models=[];sources={};audits=[]
    import hashlib
    for path in sorted((OUT/'results').glob('*.json.gz')):
        d=read(path)
        if not d['complete']:continue
        own=read(OUT/'prefixes'/(d['model']['id']+'.json.gz'))
        assert own['identity']['checkpoint']['sha256']==d['checkpoint']['sha256']
        assert d['checkpoint']['step']==200000
        for donor,digest in d['sources'].items():
            assert hashlib.sha256((OUT/'prefixes'/(donor+'.json.gz')).read_bytes()).hexdigest()==digest
        models.append(d['model']);rows.extend(d['rows']);sources[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        audits.append(dict(model=d['model']['id'],checkpoint=d['checkpoint'],excluded=d['excluded']))
    summary=dict(complete=len(models)==8,models=models,sources=sources,audits=audits,own=[],paired=[],final_answers=[])
    # All/positive/negative; all errors and candidate errors use explicit denominators.
    for label in ['all',0,1]:
        for field in ['all','candidate','frontier','visited','action','format']:
            for group in ['l6_p0','l6_p30']:
                selected=[r for r in rows if r['own'] and r['receiver_group']==group and
                    (label=='all' or r['label']==label) and (field=='all' or r['error_field']==field)]
                for offset in [-16,-4,-1,0]:
                    rs=[r for r in selected if r['offset']==offset]
                    summary['own'].append(dict(label=label,field=field,group=group,offset=offset,
                        **stats(rs),argmax_consistent=stats([r for r in rs if r['argmax']==r['natural_token']]),
                        per_seed=[dict(seed=s,**stats([r for r in rs if r['seed']==s])) for s in range(4)]))
    paired=defaultdict(dict)
    for r in rows:
        if r['offset']==0:
            key=(r['seed'],r['donor'],r['query'],r['position'],r['prefix_hash'])
            paired[key][r['receiver_group']]=r
    for label in ['all',0,1]:
        for donor in ['all','l6_p0','l6_p30']:
            for field in ['all','candidate']:
                all_pairs=[v for v in paired.values() if len(v)==2 and
                    (label=='all' or v['l6_p0']['label']==label) and
                    (donor=='all' or v['l6_p0']['donor_group']==donor) and
                    (field=='all' or v['l6_p0']['error_field']==field)]
                # The source model must reproduce its own erroneous argmax
                # under the same full-prefix scoring kernel used by receivers.
                pairs=[v for v in all_pairs if (lambda r:r['argmax']==r['natural_token'])(
                    v[v['l6_p0']['donor_group']])]
                if not pairs:continue
                result=dict(label=label,donor=donor,field=field,n=len(pairs),
                    n_unfiltered=len(all_pairs),excluded_donor_argmax_mismatch=len(all_pairs)-len(pairs),
                    baseline=stats([v['l6_p0'] for v in pairs]),correction=stats([v['l6_p30'] for v in pairs]))
                def diffs(pp):
                    return dict(n=len(pp),
                        legal_mass_delta=float(np.mean([v['l6_p30']['legal_mass']-v['l6_p0']['legal_mass'] for v in pp])),
                        legal_argmax_delta=float(np.mean([int(v['l6_p30']['argmax_legal'])-int(v['l6_p0']['argmax_legal']) for v in pp])),
                        top_gap_delta=float(np.mean([-v['l6_p30']['margin_legal_minus_top']+v['l6_p0']['margin_legal_minus_top'] for v in pp])))
                result.update(diffs(pairs));result['unfiltered']=diffs(all_pairs)
                result['per_seed']=[dict(seed=s,**diffs([v for v in pairs if v['l6_p0']['seed']==s]))
                    for s in range(4) if any(v['l6_p0']['seed']==s for v in pairs)]
                summary['paired'].append(result)
    summary['donor_balanced']=[]
    for label in ['all',0,1]:
        for field in ['all','candidate']:
            byseed=defaultdict(list)
            for r in summary['paired']:
                if r['label']==label and r['field']==field and r['donor']!='all':
                    for item in r['per_seed']:byseed[item['seed']].append(item)
            ss=[dict(seed=s,legal_mass_delta=float(np.mean([x['legal_mass_delta'] for x in rr])),
                legal_argmax_delta=float(np.mean([x['legal_argmax_delta'] for x in rr])))
                for s,rr in sorted(byseed.items()) if len(rr)==2]
            if ss:summary['donor_balanced'].append(dict(label=label,field=field,per_seed=ss,
                legal_mass_delta=float(np.mean([r['legal_mass_delta'] for r in ss])),
                legal_argmax_delta=float(np.mean([r['legal_argmax_delta'] for r in ss]))))
    summary['by_error_type']=type_breakdown(rows,paired)
    # Existing full-answer evaluations are a separate population from truncated
    # analysis prefixes; no answer is inferred from a stopped first-error prefix.
    from answer_summary import metrics
    for model in models:
        path=ROOT/model['run']/'eval/predictions_test_last.jsonl'
        if not path.exists():continue
        original=[json.loads(s) for s in path.read_text().splitlines()]
        for label in ['all',0,1]:
            rr=[r for r in original if label=='all' or r['label']==label]
            c=dict(n=len(rr),tp=0,tn=0,fp=0,fn=0,invalid_positive=0,invalid_negative=0,
                   positive_support=sum(r['label']==1 for r in rr),negative_support=sum(r['label']==0 for r in rr))
            for r in rr:
                if r['pred'] is None:c['invalid_positive' if r['label'] else 'invalid_negative']+=1
                else:c[{(1,1):'tp',(0,0):'tn',(0,1):'fp',(1,0):'fn'}[r['label'],r['pred']]]+=1
            summary['final_answers'].append(dict(model=model['id'],group=model['group'],seed=model['seed'],label=label,counts=c,metrics=metrics(c)))
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    fmt=lambda x:'N/A' if x is None else f'{x:.2%}'
    lines=['# 自然首错位置的合法 token logit：四种子普通/纠错模型', '',
        f'完成模型：{len(models)}/8。普通 N100、官方512条查询/模型（正负各256）。',
        '只研究首错预测位置，输入前缀尚未犯错；共享 DFS replay 判合法，接受非规范但合法的集合排列。',
        '正确候选排除 MISTAKE、STOP 和提前回答等逃逸选项；报告最强合法token和全部合法token概率。',
        '自有首错样本随模型变化，不能据其单独归因。配对实验让同seed两个receiver读取同一个donor前缀。',
        'logit原值不可跨模型直接比较，主要看与最大logit的差、词表排名和softmax概率。',
        '统计单位是查询—模型首错；四种子及两种donor不是独立查询。按seed保留差异，不用token数充当独立样本量。',
        '全前缀BF16重算可能与缓存贪心存在数值差异，额外报告原生成token仍为重算argmax的比例。',
        '配对主比较排除donor自身重算argmax不一致位置，避免把数值差异当作训练收益；未筛选结果保留于JSON。',
        '负轨迹仅生成至首错所在记录结束，不提供新最终答案；最终回答混淆矩阵复用各checkpoint原有完整测试评估并单独保存。']
    for label in ['all',1,0]:
        lines+=['','## '+{'all':'正负合并',1:'可达正样本',0:'不可达负样本'}[label],
            '', '|组|范围|首错数|合法排名≤2|≤5|gap≤1|合法总概率均值|最强合法概率均值|最强合法概率≥10%|重算argmax一致率|',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in summary['own']:
            if r['label']!=label or r['offset']!=0 or r['field'] not in ['all','candidate'] or not r['n']:continue
            lines.append('|'+r['group']+'|'+r['field']+'|'+str(r['n'])+'|'+'|'.join(fmt(r[k]) for k in
                ['rank_le2','rank_le5','gap_le1','legal_mass_mean','best_legal_p_mean','best_legal_p_ge10','natural_argmax_agreement'])+'|')
        lines+=['','仅保留自身重算 argmax 一致的首错位置（敏感性分析）：','',
                '|组|范围|首错数|合法排名≤2|≤5|gap≤1|合法总概率均值|最强合法概率均值|',
                '|---|---|---:|---:|---:|---:|---:|---:|']
        for r in summary['own']:
            if r['label']!=label or r['offset']!=0 or r['field'] not in ['all','candidate'] or not r['n']:continue
            s=r['argmax_consistent']
            if not s['n']:continue
            lines.append('|'+r['group']+'|'+r['field']+'|'+str(s['n'])+'|'+'|'.join(fmt(s[k]) for k in
                ['rank_le2','rank_le5','gap_le1','legal_mass_mean','best_legal_p_mean'])+'|')
        lines+=['','|donor|范围|配对位置|纠错−普通：合法总概率|纠错−普通：合法argmax率|各seed合法总概率差|',
                '|---|---|---:|---:|---:|---|']
        for r in summary['paired']:
            if r['label']!=label:continue
            lines.append(f"|{r['donor']}|{r['field']}|{r['n']}|{r['legal_mass_delta']:+.2%}|{r['legal_argmax_delta']:+.2%}|"+
                ', '.join(f"s{x['seed']} {x['legal_mass_delta']:+.2%}" for x in r['per_seed'])+'|')
        for r in summary['donor_balanced']:
            if r['label']==label and r['field']=='all':
                lines+=['',f"两类donor在每seed内各占一半，再对seed等权平均：合法总概率差 {r['legal_mass_delta']:+.2%}，合法argmax率差 {r['legal_argmax_delta']:+.2%}。",
                    '各seed合法总概率差：'+', '.join(f"s{x['seed']} {x['legal_mass_delta']:+.2%}" for x in r['per_seed'])+'。']
    lines+=['','## 原有完整测试的最终回答（与提前停止的前缀分析分开）',
            '', '|组|正/负样本|TP|TN|FP|FN|无效|Precision|Recall|F1|Specificity|Balanced accuracy|Accuracy|',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for group in ['l6_p0','l6_p30']:
        rr=[r for r in summary['final_answers'] if r['group']==group and r['label']=='all']
        if not rr:continue
        c={k:sum(r['counts'][k] for r in rr) for k in rr[0]['counts']};m=metrics(c)
        cells=[group,f"{c['positive_support']}/{c['negative_support']}"]
        cells += [str(c[k]) for k in ['tp','tn','fp','fn']]
        cells += [str(c['invalid_positive']+c['invalid_negative'])]
        cells += [fmt(m[k]) for k in ['precision','recall','f1','specificity','balanced_accuracy','accuracy']]
        lines.append('|'+'|'.join(cells)+'|')
    lines+=['','[按首错具体类型的完整分类报告](TYPE_REPORT.md)。',
            '逐模型/错误类型/偏移结果与原始top10见压缩结果；各seed/类别最终回答指标见summary.json的final_answers。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Compact examples preserve both near-tie and decisive wrong predictions.
    interesting=[]
    own=[r for r in rows if r['own'] and r['offset']==0]
    for group in ['l6_p0','l6_p30']:
        rs=[r for r in own if r['receiver_group']==group]
        interesting += sorted(rs,key=lambda r:-r['margin_legal_minus_top'])[:4]
        interesting += sorted(rs,key=lambda r:r['margin_legal_minus_top'])[:4]
    (OUT/'examples.json').write_text(json.dumps(interesting,ensure_ascii=False,indent=2),encoding='utf-8')
    if a.plot:plot(summary)
    print('REPORT',len(models),'/8',len(rows),'scored positions')


def plot(summary):
    from report import plt,save
    from matplotlib.ticker import PercentFormatter
    figures=OUT/'figures';figures.mkdir(exist_ok=True)
    colors=['#277DA1','#E76F51']
    specs=[('rank_le2','最强合法 token 排名前2'),('gap_le1','合法 token 与首位 logit 差≤1'),
           ('best_legal_p_ge10','最强合法 token 概率≥10%'),('legal_mass_mean','全部合法 token 总概率均值')]
    fig,aa=plt.subplots(2,4,figsize=(19,9));fig.subplots_adjust(top=.88,bottom=.22,wspace=.3,hspace=.4)
    for row,label in enumerate([1,0]):
        for col,(metric,title) in enumerate(specs):
            ax=aa[row,col]
            for j,g in enumerate(['l6_p0','l6_p30']):
                yy=[]
                for field in ['all','candidate']:
                    r=next(r for r in summary['own'] if r['label']==label and r['group']==g and r['field']==field and r['offset']==0)
                    yy.append(r.get(metric,np.nan))
                ax.bar(np.arange(2)+(j-.5)*.3,yy,width=.29,color=colors[j],label='普通模型 0%' if j==0 else '纠错模型 30%')
                for x,y in zip(np.arange(2)+(j-.5)*.3,yy):
                    if np.isfinite(y):ax.text(x,y,f'{y:.1%}',ha='center',va='bottom',fontsize=9)
            ax.set_title(('可达 / ' if label else '不可达 / ')+title,fontsize=11)
            ax.set_xticks(range(2),['全部首错','候选字段首错']);ax.set_ylim(0,1.13)
            ax.yaxis.set_major_formatter(PercentFormatter(1));ax.spines[['top','right']].set_visible(False)
    save(fig,figures,'01_own_first_error','即将首错时，合法 token 是否仍有较高分数？',
        '普通 N100；每组4种子；只输入首错前缀；两模型的自身首错样本不同，不能单凭此图归因。\n正确集合排除 MISTAKE/STOP；排名、logit差和绝对概率分别评价；支持量及逐种子结果见报告。')
    fig,aa=plt.subplots(2,2,figsize=(13,9));fig.subplots_adjust(top=.88,bottom=.22,wspace=.3,hspace=.4)
    for row,label in enumerate([1,0]):
        for col,(metric,title) in enumerate([('legal_mass_mean','合法 token 总概率'),('argmax_legal','argmax 已变为合法 token')]):
            ax=aa[row,col]
            for j,g in enumerate(['baseline','correction']):
                rr=[next(r for r in summary['paired'] if r['label']==label and r['donor']==donor and r['field']=='all') for donor in ['l6_p0','l6_p30']]
                yy=[r[g][metric] for r in rr]
                ax.bar(np.arange(2)+(j-.5)*.3,yy,width=.29,color=colors[j],label='普通 receiver' if j==0 else '纠错 receiver')
                for x,y in zip(np.arange(2)+(j-.5)*.3,yy):ax.text(x,y,f'{y:.1%}',ha='center',va='bottom',fontsize=9)
            ax.set_title(('可达 / ' if label else '不可达 / ')+title)
            ax.set_xticks(range(2),['普通模型首错前缀','纠错模型首错前缀']);ax.set_ylim(0,1.13)
            ax.yaxis.set_major_formatter(PercentFormatter(1));ax.spines[['top','right']].set_visible(False)
    save(fig,figures,'02_shared_prefix','相同首错前缀：普通与纠错模型的配对读出',
        '同seed两个receiver读取完全相同的donor首错前缀；排除donor自身重算argmax不一致位置。\n每组4种子；两种donor分别展示；不编辑、不生成后续，不代表最终修复成功。')


if __name__=='__main__':main()
