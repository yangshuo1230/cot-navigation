"""CPU report for natural v3 event audits; may render explicitly partial results."""
import argparse
from collections import Counter
import csv
import gzip
import json
import os
from pathlib import Path
from cot_navigation.tools.artifacts import artifact_path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

def setup_font(base):
    archived = base / 'plot_font.ttc'
    font = Path(os.environ['COT_PLOT_FONT']) if 'COT_PLOT_FONT' in os.environ else (
        archived if archived.is_file() else Path('C:/Windows/Fonts/msyh.ttc'))
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'svg.fonttype':'none','font.size':11})

TASKS=['n32','n64','main','deep','hard']
TITLES=['简单 N32','简单 N64','简单 N100','窄深 N100','复杂 N100']
SCOPES=['first','after_repaired_history','after_unresolved_history','all']
SCOPE_NAMES=dict(first='首错／首次错误前历史',after_repaired_history='此前错误全部已修复',after_unresolved_history='此前仍有未解决错误',all='全部可核验记录')
COLORS={0:'#487AAB',30:'#DF8C38',60:'#459B76'}


def div(a,b):return a/b if b else None


def position_summary(hist):
    values=sorted((int(k),int(v)) for k,v in hist.items());n=sum(v for _,v in values)
    if not n:return 'N/A'
    def quantile(q):
        running=0
        for value,count in values:
            running+=count
            if running>=q*n:return value
    mean=sum(k*v for k,v in values)/n
    return f'均值{mean:.1f}，中位数{quantile(.5)}，P25–P75={quantile(.25)}–{quantile(.75)}'


def stats(group):
    c=Counter();scopes={s:Counter() for s in SCOPES};types={s:Counter() for s in SCOPES};first=Counter()
    positions={k:Counter() for k in ['token','record','search_step','relative_trace']}
    answer=Counter()
    for x in group:
        c.update(x['counts']);first.update(x['first_types'])
        for s in SCOPES:scopes[s].update(x['scopes'][s]);types[s].update(x['types'][s])
        for k in positions:positions[k].update(x['first_position'][k])
        answer.update({k:x['answer'][k] for k in ['tp','tn','fp','fn','invalid_positive','invalid_negative','positive_support','negative_support']})
    for s,v in scopes.items():
        v=dict(v)
        for key,num,den in [('mark_precision','true_marks','marks'),('detection_recall','true_marks','error_records'),
                            ('immediate_repair_rate','immediate_repairs','true_marks'),('retry_repair_rate','retry_repaired_marks','true_marks'),
                            ('immediate_observed_rate','immediate_repairs','immediate_observed'),('retry_observed_rate','retry_repaired_marks','retry_observed')]:
            v[key]=div(v.get(num,0),v.get(den,0))
        scopes[s]=v
    c=dict(c)
    c['first_detection_rate']=div(c.get('first_detected',0),c.get('first_error_queries',0))
    c['first_marked_repair_rate']=div(c.get('first_repaired',0),c.get('first_detected',0))
    tp,tn,fp,fn=[answer[k] for k in ['tp','tn','fp','fn']]
    recall=div(tp,tp+fn);specificity=div(tn,tn+fp)
    answer=dict(answer,precision=div(tp,tp+fp),recall=recall,f1=div(2*tp,2*tp+fp+fn),specificity=specificity,
        balanced_accuracy=(recall+specificity)/2 if recall is not None and specificity is not None else None,
        accuracy=div(tp+tn,c['n']),coverage=div(tp+tn+fp+fn,c['n']))
    return dict(counts=c,scopes=scopes,types={s:dict(x) for s,x in types.items()},first_types=dict(first),
        first_position={k:dict(v) for k,v in positions.items()},answer=answer)


def finish(fig,out,name,title,note):
    fig.suptitle(title,fontsize=17,fontweight='bold',y=.98)
    h,l=fig.axes[0].get_legend_handles_labels()
    if h:fig.legend(h,l,loc='lower center',bbox_to_anchor=(.5,.07),ncol=4,frameon=False)
    fig.text(.5,.025,note,ha='center',fontsize=9,color='#475569')
    for ext in ['png','svg']:fig.savefig(out/f'{name}.{ext}',dpi=170)
    plt.close(fig)


def charts(lookup,out,subset,partial=False):
    title='全部4种子' if subset=='four_seeds' else '排除seed2后的3种子（敏感性分析）'
    if partial:title='[部分条件未完成] '+title
    fig,axes=plt.subplots(2,5,figsize=(22,9));fig.subplots_adjust(top=.87,bottom=.20,hspace=.32,wspace=.25)
    for row,depth in enumerate([6,9]):
        for col,(task,task_title) in enumerate(zip(TASKS,TITLES)):
            ax=axes[row,col]
            for rate in [0,30,60]:
                d=lookup.get((subset,depth,rate,task,'all'))
                if not d:continue
                hist=d['first_position']['token'];items=sorted((int(k),v) for k,v in hist.items())
                if items:
                    x,y=zip(*items);ax.step(x,[sum(y[:i+1])/sum(y) for i in range(len(y))],where='post',color=COLORS[rate],label=f'{rate}%')
            ax.set_title(f'{depth}层 · {task_title}');ax.set_xscale('log');ax.set_xlim(1,8192)
            ax.set_ylim(0,1.03);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.15)
            ax.set_xlabel('首错CoT token位置（对数坐标）')
            if col==0:ax.set_ylabel('首错位置累计比例')
    finish(fig,out,f'01_first_position_{subset}',title+'｜首错位置',
        '每条轨迹至多一个首错；曲线分母为该组出现首错的查询，不包含无首错查询。\n打印记录号、实际搜索步号、无首错及中断数量分别保留在数据表。不同组首错查询并不完全相同。')
    families=['candidate_omission','candidate_other','visited','frontier','action','format']
    names=['候选遗漏','候选其他错误','visited错误','栈错误','动作错误','格式及其他']
    colors=['#DF8C38','#E5B95C','#487AAB','#936CB0','#C65C60','#8A939F']
    fig,axes=plt.subplots(2,5,figsize=(22,9),sharey=True);fig.subplots_adjust(top=.87,bottom=.20,hspace=.32,wspace=.20)
    for row,depth in enumerate([6,9]):
        for col,(task,task_title) in enumerate(zip(TASKS,TITLES)):
            ax=axes[row,col]
            for j,rate in enumerate([0,30,60]):
                d=lookup.get((subset,depth,rate,task,'all'))
                if not d:continue
                types=d['first_types'];n=sum(types.values());counts=Counter()
                for kind,count in types.items():
                    family='candidate_omission' if kind=='candidate_omission' else 'candidate_other' if kind.startswith('candidate_') else 'visited' if kind.startswith('visited_') else 'frontier' if kind.startswith('frontier_') else 'action' if kind.startswith('action_') else 'format'
                    counts[family]+=count
                bottom=0
                for family,name,color in zip(families,names,colors):
                    v=counts[family]/n if n else 0
                    ax.bar(j,v,bottom=bottom,color=color,label=name if j==0 else None);bottom+=v
                ax.text(j,1.025,f'n={n}',ha='center',fontsize=8)
            ax.set_title(f'{depth}层 · {task_title}');ax.set_xticks([0,1,2],['0%','30%','60%']);ax.set_ylim(0,1.12)
            ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.15)
    finish(fig,out,f'02_first_types_{subset}',title+'｜首错原因分布',
        '每条首错轨迹按最早出错token归入一种主类型；详细类型和全部错误记录的多标签计数见表。\n无首错不混入错误类型分母；n为首错轨迹数。')
    for scope in ['first','after_repaired_history','all']:
        fig,axes=plt.subplots(2,3,figsize=(16,9),sharey=True);fig.subplots_adjust(top=.87,bottom=.20,hspace=.32,wspace=.18)
        for row,depth in enumerate([6,9]):
            for col,(metric,metric_title) in enumerate([('mark_precision','标记准确率：标对／可核验标记'),('detection_recall','检出率：标对／错误记录'),('retry_repair_rate','重试修复率：修复标记／全部标对')]):
                ax=axes[row,col]
                for rate in [0,30,60]:
                    vv=[]
                    for task in TASKS:
                        d=lookup.get((subset,depth,rate,task,'all'));v=d['scopes'][scope].get(metric) if d else None
                        vv.append(float('nan') if v is None else v)
                    ax.plot(range(5),vv,marker='o',color=COLORS[rate],label=f'{rate}%')
                ax.set_title(f'{depth}层 · {metric_title}',fontsize=11);ax.set_xticks(range(5),TITLES,rotation=15)
                ax.set_ylim(0,1.03);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.15)
        finish(fig,out,f'03_marker_{scope}_{subset}',title+'｜'+SCOPE_NAMES[scope],
            '未定义概率留空，不置零。首错、此前已修复、全部记录的分母分别计算；不可核验标记不当作误报。\n重试修复允许连续多个取消记录由同一成功重试解决；独立修复块数、立即修复与删失数另见表。')
    fig,axes=plt.subplots(2,3,figsize=(16,9));fig.subplots_adjust(top=.87,bottom=.20,hspace=.32,wspace=.23)
    for row,depth in enumerate([6,9]):
        for col,(metric,metric_title) in enumerate([('per_query','每查询 MISTAKE 次数'),('per_token','每千 CoT token 的 MISTAKE 次数'),('query_fraction','出现 MISTAKE 的查询比例')]):
            ax=axes[row,col]
            for rate in [0,30,60]:
                vv=[]
                for task in TASKS:
                    d=lookup.get((subset,depth,rate,task,'all'));c=d['counts'] if d else {}
                    value=div(c.get('raw_marks',0),c.get('n',0)) if metric=='per_query' else div(1000*c.get('raw_marks',0),c.get('trace_tokens',0)) if metric=='per_token' else div(c.get('queries_with_marks',0),c.get('n',0))
                    vv.append(float('nan') if value is None else value)
                ax.plot(range(5),vv,marker='o',color=COLORS[rate],label=f'{rate}%')
            ax.set_title(f'{depth}层 · {metric_title}',fontsize=11);ax.set_xticks(range(5),TITLES,rotation=15);ax.grid(alpha=.15)
            ax.set_ylim(bottom=0)
            if metric=='query_fraction':ax.yaxis.set_major_formatter(PercentFormatter(1))
    finish(fig,out,f'04_marker_frequency_{subset}',title+'｜MISTAKE 原始出现频率',
        '统计全部原始 MISTAKE token，包括非法动作后和其他不可核验位置；不能等同于可核验动作标记数。\n频率分别按查询数和全部 CoT token 数归一化；原始次数、标对、漏标、修复与删失数量见表。')


def report(base):
    summary=json.loads((base/'summary.json').read_text());rows=summary['results']
    groups=[];lookup={}
    for subset,seeds in [('four_seeds',[0,1,2,3]),('three_seeds',[0,1,3])]:
        for depth in [6,9]:
            for rate in [0,30,60]:
                for task in TASKS:
                    selected=[r for r in rows if r['model']['layers']==depth and round(100*r['model']['error_rate'])==rate and r['model']['seed'] in seeds and r['task']==task]
                    if sorted(r['model']['seed'] for r in selected)!=seeds:continue
                    for label in ['all','reachable','unreachable']:
                        d=stats([r['summaries'][label] for r in selected])
                        groups.append(dict(subset=subset,depth=depth,rate=rate,task=task,label=label,**d))
                        lookup[subset,depth,rate,task,label]=d
    (base/'aggregate.json').write_text(json.dumps(dict(complete=summary['complete'],groups=groups),ensure_ascii=False),encoding='utf-8')
    pct=lambda v:'N/A' if v is None else f'{v:.2%}'
    lines=['# 自然轨迹：首错、错误类型与MISTAKE修复','',
        f"状态：{'完整' if summary['complete'] else '部分结果'}；已完成模型×任务 {len(rows)}/120。",
        '这是重新采集的自然轨迹，独立于原终测；查询相同，但batch和数值差异可能改变生成。协议见PROTOCOL_V3.md。',
        '完整四种子为主，排除seed2为敏感性分析。正负样本分别统计；概率的计数分母完整保留。',
        '全部错误指非法动作删失之前的可核验错误记录，不声称覆盖不可评分后缀。',
        '标记准确率=标对/可核验标记；检出率=标对/错误记录；重试修复率=成功重试修复的标记/全部标对。',
        '一条成功重试可同时修复多个连续取消标记，另报独立成功修复块。无后续记录作为删失单列。','']
    table_rows=[];answer_rows=[];type_rows=[];position_rows=[]
    for g in groups:
        ident={k:g[k] for k in ['subset','depth','rate','task','label']};c=g['counts']
        answer_rows.append(dict(ident,**g['answer']))
        for scope,v in g['scopes'].items():
            table_rows.append(dict(ident,scope=scope,**c,**v))
            for kind,count in g['types'][scope].items():type_rows.append(dict(ident,scope=scope,kind=kind,error_records=count))
        for kind,count in g['first_types'].items():type_rows.append(dict(ident,scope='first_token',kind=kind,error_records=count))
        for axis,hist in g['first_position'].items():
            for value,count in hist.items():position_rows.append(dict(ident,axis=axis,value=value,count=count))
        if g['label']!='all':continue
        lines += [f"## {g['subset']} · {g['depth']}层 · {g['rate']}% · {g['task']}",
            f"查询{c['n']}；首错{c.get('first_error_queries',0)}，首错未标出{c.get('first_unmarked',0)}；原始MISTAKE {c.get('raw_marks',0)}，不可核验{c.get('unverifiable_marks',0)}；成功修复块{c.get('repair_blocks',0)}，整条CoT修复{c.get('whole_repaired',0)}（其中答案也正确{c.get('whole_repaired_answer_correct',0)}）。",
            f"按全部可观测首错轨迹计算的检出率{pct(c.get('first_detection_rate'))}；已标出首错的重试修复率{pct(c.get('first_marked_repair_rate'))}。未闭合但已经出错的记录包含在首错轨迹分母内，与完整记录的检出率分别保留。",
            f"无首错查询{c['n']-c.get('first_error_queries',0)}，其中完整合法{c.get('literal_valid',0)}；首错token位置：{position_summary(g['first_position']['token'])}；首错打印记录：{position_summary(g['first_position']['record'])}；首错实际搜索步：{position_summary(g['first_position']['search_step'])}。",
            '首错类型计数：'+json.dumps(g['first_types'],ensure_ascii=False)+'。',
            f"MISTAKE每查询{div(c.get('raw_marks',0),c['n']):.3f}次；每千CoT token {1000*div(c.get('raw_marks',0),max(1,c.get('trace_tokens',0))):.3f}次；出现过标记的查询比例{pct(div(c.get('queries_with_marks',0),c['n']))}。",'',
            '|历史范围|错误记录|标记|标对|误标|漏标|立即修复|重试修复标记|重试删失|标记准确率|检出率|立即修复率|重试修复率|观察到重试时修复率|',
            '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for scope,v in g['scopes'].items():
            lines.append('|'+SCOPE_NAMES[scope]+'|'+'|'.join(str(v.get(k,0)) for k in ['error_records','marks','true_marks','false_marks','unmarked_errors','immediate_repairs','retry_repaired_marks','retry_censored'])+'|'+'|'.join(pct(v.get(k)) for k in ['mark_precision','detection_recall','immediate_repair_rate','retry_repair_rate','retry_observed_rate'])+'|')
    # Class-level and seed-level supports are retained in machine-readable files;
    # give the human-readable answer table the same conventional denominators.
    lines+=['','## 最终导航答案（与 MISTAKE 检测分开）','',
        '|种子范围|层数|比例|图任务|TP/TN/FP/FN|正/负支持|无效正/负|P|R|F1|特异度|平衡准确率|全样本准确率|覆盖率|',
        '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for g in groups:
        if g['label']!='all':continue
        a=g['answer']
        lines.append(f"|{g['subset']}|{g['depth']}|{g['rate']}%|{g['task']}|"+'/'.join(str(a[k]) for k in ['tp','tn','fp','fn'])+
            f"|{a['positive_support']}/{a['negative_support']}|{a['invalid_positive']}/{a['invalid_negative']}|"+
            '|'.join(pct(a.get(k)) for k in ['precision','recall','f1','specificity','balanced_accuracy','accuracy','coverage'])+'|')
    for name,data in [('event_metrics',table_rows),('answer_metrics',answer_rows),('error_types',type_rows),('first_positions',position_rows)]:
        if not data:continue
        fields=list(dict.fromkeys(k for r in data for k in r))
        with (base/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
    # Keep compact original per-seed summaries, without duplicating raw traces.
    (base/'per_seed.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
    seed_metrics=[]
    for row in rows:
        m=row['model']
        for label in ['all','reachable','unreachable']:
            value=stats([row['summaries'][label]])
            for scope,v in value['scopes'].items():
                seed_metrics.append(dict(model=m['id'],depth=m['layers'],rate=round(m['error_rate']*100),seed=m['seed'],task=row['task'],label=label,scope=scope,**value['counts'],**v))
    if seed_metrics:
        fields=list(dict.fromkeys(k for r in seed_metrics for k in r))
        with (base/'per_seed_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(seed_metrics)
    comparison=[]
    for row in rows:
        m=row['model'];task=row['task'];tag='last' if task=='main' else 'last-'+task
        with (artifact_path(m['run'])/'eval'/f'predictions_test_{tag}.jsonl').open() as f:old={x['query_id']:x for x in map(json.loads,f)}
        with gzip.open(base/'results'/f"{m['id']}__{task}.json.gz",'rt') as f:current=json.load(f)['rows']
        assert len(current)==512 and all(x['label']==old[x['query_id']]['label'] for x in current)
        disagreement=sum((x['pred'],x['format_fail'])!=(old[x['query_id']]['pred'],old[x['query_id']]['format_fail']) for x in current)
        comparison.append(dict(model=m['id'],task=task,n=512,answer_disagreements=disagreement,
            old_correct=sum(bool(x['correct']) for x in old.values()),new_correct=sum(bool(x['correct']) for x in current)))
    if comparison:
        with (base/'original_answer_comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(comparison[0]));w.writeheader();w.writerows(comparison)
        lines+=['','## 与原终测的逐查询回答对照','',
            '补采batch可能不同。逐模型与任务的原始回答差异在original_answer_comparison.csv，不将重新生成的轨迹误称为原终测轨迹。']
    (base/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    figs=base/'figures';figs.mkdir(exist_ok=True);setup_font(base)
    for subset in ['four_seeds','three_seeds']:
        if any(k[0]==subset for k in lookup):charts(lookup,figs,subset,partial=not summary['complete'])
    print('REPORTED',len(rows),'completed model/task cases',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    report(artifact_path(p.parse_args().output))
