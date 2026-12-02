"""CPU-only distribution report; consume frozen histograms, never run models."""
import gzip
import json
from pathlib import Path
import numpy as np
from report import plt, PercentFormatter

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/analysis/error_logit_margin/legacy6_probability_distribution_20261104'
METRICS=['p_correct_sum','p_correct_max','p_wrong_max','p_wrong_sum','logit_margin','p_generated']
COLORS=['#277DA1','#E76F51']
NAMES=['普通模型','纠错训练']


def load(p):
    with gzip.open(p,'rt',encoding='utf-8') as f:return json.load(f)


def merge(items):
    if not items:return None
    n=sum(x['n'] for x in items);q=sum(x['queries'] for x in items)
    result=dict(n=n,queries=q,metrics={})
    for name in METRICS:
        mm=[x['metrics'][name] for x in items]
        edges=np.linspace(-24,24,961) if name=='logit_margin' else np.linspace(0,1,1001)
        h=np.sum([x['hist'] for x in mm],axis=0)
        mh=np.sum([x['query_hist'] for x in mm],axis=0)
        def quantiles(counts):
            cdf=np.cumsum(counts)/sum(counts)
            return {str(v):float((edges[min(np.searchsorted(cdf,v),len(h)-1)]+edges[min(np.searchsorted(cdf,v),len(h)-1)+1])/2) for v in [.05,.25,.5,.75,.95]}
        result['metrics'][name]=dict(mean=sum(x['sum'] for x in mm)/n,
            query_mean=sum(x['query_mean_sum'] for x in mm)/q,
            quantiles=quantiles(h),query_quantiles=quantiles(mh),
            hist=h.tolist(),query_hist=mh.tolist(),
            below=sum(x['below'] for x in mm),above=sum(x['above'] for x in mm))
    return result


def finish(fig,name,title,note):
    fig.suptitle(title,fontsize=16,fontweight='bold',y=.99)
    fig.text(.5,.025,note,ha='center',fontsize=10,color='#444444')
    h,l=fig.axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc='lower center',bbox_to_anchor=(.5,.065),ncol=4,frameon=False)
    for suffix in ['png','svg']:fig.savefig(OUT/'figures'/f'{name}.{suffix}',dpi=180)
    plt.close(fig)


def main():
    files=sorted((OUT/'results').glob('*.json.gz'));assert len(files)==8
    data=[load(p) for p in files];assert all(d['complete'] for d in data)
    groups={}
    for rate in [0,30]:
        runs=[d for d in data if round(d['identity']['model']['error_rate']*100)==rate]
        assert len(runs)==4
        aggregate={}
        for labels in [('0',[0]),('1',[1]),('all',[0,1])]:
            for condition in ['all','correct','error']:
                for scope in ['all','field:frontier','field:visited','field:candidate','field:action','role:node','role:boundary','role:operator']:
                    parts=[d['aggregate'][f'{lab}|{condition}|{scope}'] for d in runs for lab in labels[1] if f'{lab}|{condition}|{scope}' in d['aggregate']]
                    if parts:aggregate[f'{labels[0]}|{condition}|{scope}']=merge(parts)
        groups[str(rate)]=aggregate
    audit=[]
    for d in data:
        aa=d['audits'];n=sum(x['n'] for x in aa);matches=sum(x['matches'] for x in aa)
        assert n==matches
        audit.append(dict(id=d['identity']['model']['id'],positions=n,matches=matches,
            anchor_n=sum(x['anchor_n'] for x in aa),anchor_max_abs=max(x['anchor_max_abs'] for x in aa),excluded=d['excluded']))
    summary=dict(complete=True,groups=groups,audit=audit,
        notes='Both query labels. Clean-prefix positions plus first error only. No post-error suffix. Histograms: probability width .001; margin width .05. Query weighting is conditional on each displayed subset. Four seed-query copies count as four observations, not independent graphs.')
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False),encoding='utf-8')
    (OUT/'figures').mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,3,figsize=(15,9));fig.subplots_adjust(top=.88,bottom=.19,hspace=.37,wspace=.25)
    for ri,condition in enumerate(['correct','error']):
        for ci,(metric,title) in enumerate([('p_correct_max','最高合法 token 概率'),('p_wrong_max','最高非法 token 概率'),('p_correct_sum','合法 token 总概率')]):
            ax=axes[ri,ci]
            for ai,rate in enumerate([0,30]):
                item=groups[str(rate)][f'all|{condition}|all'];mm=item['metrics'][metric]
                for hist,denom,style,label in [('query_hist',item['queries'],'-',NAMES[ai]+' 查询等权'),('hist',item['n'],'--',NAMES[ai]+' token 等权')]:
                    ax.plot(np.linspace(.001,1,1000),np.cumsum(mm[hist])/denom,style,color=COLORS[ai],label=label,lw=1.8 if style=='-' else 1.1)
            ax.set_title(('合法生成位置' if ri==0 else '首错位置')+'：'+title)
            ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='softmax 概率',ylabel='累计样本比例')
            ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.18)
    counts=[groups[str(r)]['all|correct|all']['n'] for r in [0,30]]
    errors=[groups[str(r)]['all|error|all']['n'] for r in [0,30]]
    finish(fig,'01_probability_ecdf','自然生成：合法与非法 token 的概率分布',f'普通 / 纠错：合法位置 {counts[0]:,} / {counts[1]:,}；首错位置 {errors[0]:,} / {errors[1]:,}。\n实线按查询等权，虚线按 token 等权；仅统计合法前缀及首错，包含可达与不可达查询。')
    fig,axes=plt.subplots(2,2,figsize=(12,9));fig.subplots_adjust(top=.88,bottom=.19,hspace=.38)
    for ri,lab in enumerate(['1','0']):
        for ai,rate in enumerate([0,30]):
            ax=axes[ri,ai];item=groups[str(rate)][f'{lab}|error|field:candidate']
            for metric,color,label in [('p_correct_max','#459B76','最高合法 token'),('p_wrong_max','#B44B56','最高非法 token')]:
                h=np.array(item['metrics'][metric]['hist']).reshape(20,50).sum(axis=1)/item['n']
                ax.stairs(h,np.linspace(0,1,21),color=color,label=label,lw=2,fill=True,alpha=.35)
            ax.set_title(f'{NAMES[ai]} / '+('可达' if lab=='1' else '不可达')+f" / 候选字段首错 n={item['n']}")
            ax.set(xlim=(0,1),xlabel='softmax 概率',ylabel='该概率区间样本比例')
            ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.18)
    finish(fig,'02_candidate_error_distribution','候选字段首错：正确选择是否仍具有较高概率','每个查询至多一个首错；每格为 4 个初始化种子汇总。绿色与红色分别单独归一化。\n“正确”指符合 DFS 状态约束的下一 token，不等同于最终 YES/NO 回答正确。')
    lines=['# 生成过程的 token 概率分布','',summary['notes'],'',
        'softmax 后统计：合法 token 总概率、最高合法 token 概率、最高非法 token 概率；合法集合保留 visited/candidate 字段的多种合法顺序。MISTAKE/STOP 不计入合法 DFS 导航选择，干净取消记录本身单列排除。',
        '', '后续错误历史下的正确下一 token 缺乏统一定义，因此不混入本次分布。量化结果包括合法前缀与首错位置，不代表整条错误轨迹的所有位置。',
        '', '概率分位数由宽度 0.001 的直方图估算；均值直接累计，非分箱估计。查询等权是在所显示的标签/字段/正确性子集内分别归一化。','',
        '## 首错位置的分位数','',
        '|模型|概率指标|均值|P05|P25|中位数|P75|P95|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for ai,rate in enumerate([0,30]):
        for metric in ['p_correct_max','p_wrong_max','p_correct_sum']:
            mm=groups[str(rate)]['all|error|all']['metrics'][metric]
            vals=[mm['mean']]+[mm['quantiles'][str(q)] for q in [.05,.25,.5,.75,.95]]
            lines.append(f'|{NAMES[ai]}|{metric}|'+ '|'.join(f'{v:.2%}' for v in vals)+'|')
    lines+=['','## 首错位置的概率区间占比','',
        '|模型|指标|0–5%|5–10%|10–20%|20–30%|30–50%|50–100%|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for ai,rate in enumerate([0,30]):
        item=groups[str(rate)]['all|error|all']
        for metric in ['p_correct_max','p_wrong_max']:
            h=item['metrics'][metric]['hist'];bins=[0,50,100,200,300,500,1000]
            lines.append(f'|{NAMES[ai]}|{metric}|'+ '|'.join(f'{sum(h[a:b])/item["n"]:.2%}' for a,b in zip(bins,bins[1:]))+'|')
    lines+=['','## 各字段汇总（以下均为 token 等权）','',
        '|子集|模型|token 数|查询数|最高合法均值|最高合法中位数|最高非法均值|最高非法中位数|合法总质量均值|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for lab in ['all','1','0']:
        for condition in ['correct','error']:
            for scope in ['all','field:candidate','field:frontier','field:visited','field:action','role:node']:
                for ai,rate in enumerate([0,30]):
                    item=groups[str(rate)].get(f'{lab}|{condition}|{scope}')
                    if not item:continue
                    mm=item['metrics'];v=[mm['p_correct_max']['mean'],mm['p_correct_max']['quantiles']['0.5'],mm['p_wrong_max']['mean'],mm['p_wrong_max']['quantiles']['0.5'],mm['p_correct_sum']['mean']]
                    lines.append(f"|{lab}/{condition}/{scope}|{NAMES[ai]}|{item['n']}|{item['queries']}|"+'|'.join(f'{x:.2%}' for x in v)+'|')
    lines+=['','## 缓存重放校验','', '|模型|位置数|argmax 一致|旧 anchor 数|最大概率偏差|','|---|---:|---:|---:|---:|']
    for a in audit:lines.append(f"|{a['id']}|{a['positions']}|{a['matches']}|{a['anchor_n']}|{a['anchor_max_abs']:.2g}|")
    # Preserve per-seed descriptive results to avoid pooling hiding instability.
    seed_summary=[]
    for d in data:
        seed_summary.append(dict(id=d['identity']['model']['id'],stats={k:{'n':v['n'],'queries':v['queries'],'metrics':{m:{'mean':x['sum']/v['n'],'query_mean':x['query_mean_sum']/v['queries']} for m,x in v['metrics'].items()}} for k,v in d['aggregate'].items()}))
    (OUT/'per_seed.json').write_text(json.dumps(seed_summary,ensure_ascii=False),encoding='utf-8')
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
