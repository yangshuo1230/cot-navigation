"""CPU-only descriptive links between exact onset logits and full outcomes."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from error_logit_report import read,TYPE_NAMES
from answer_summary import metrics
TYPE_NAMES=dict(TYPE_NAMES,visited_duplicate='visited 重复节点')

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/analysis/error_logit_margin/legacy6_full_exact_b128_20261104'
ARMS=['l6_p0','l6_p30']


def onset(row):return next((s for s in row['sites'] if s['offset']==0),None)


def mean(rows,key):return float(np.mean([r[key] for r in rows])) if rows else None


def describe(rows):
    c=dict(n=len(rows),tp=0,tn=0,fp=0,fn=0,invalid_positive=0,invalid_negative=0,
        positive_support=sum(r['label']==1 for r in rows),negative_support=sum(r['label']==0 for r in rows))
    for r in rows:
        if r['pred'] is None:c['invalid_positive' if r['label'] else 'invalid_negative']+=1
        else:c[{(1,1):'tp',(0,0):'tn',(0,1):'fp',(1,0):'fn'}[r['label'],r['pred']]]+=1
    errors=[r for r in rows if r['first']];clean=[r for r in rows if not r['first']]
    sites=[onset(r) for r in errors if onset(r)]
    invalid_correct=[r for r in rows if r['correct'] and not r['trace_valid']]
    breakdown=dict(execution_complete=0,stop_incomplete=0,illegal_action=0,other=0)
    for r in invalid_correct:
        category='execution_complete' if r['execution_complete'] else 'stop_incomplete' if r['interrupted'] else 'illegal_action' if r['stopped_on_illegal_action'] else 'other'
        breakdown[category]+=1
    return dict(counts=c,metrics=metrics(c),n=len(rows),correct=mean(rows,'correct'),
        cot_valid=mean(rows,'trace_valid'),literal_valid=mean(rows,'literal_valid'),
        error_queries=len(errors),no_error_queries=len(clean),
        error_rate=len(errors)/len(rows) if rows else None,
        valid_after_error=mean(errors,'trace_valid'),correct_after_error=mean(errors,'correct'),
        valid_no_error=mean(clean,'trace_valid'),correct_no_error=mean(clean,'correct'),
        interrupted=sum(r['interrupted'] for r in rows),
        stop_no_error=sum(r['interrupted'] for r in clean),
        stop_with_error=sum(r['interrupted'] for r in errors),
        error_with_mistake=sum(r['raw_mistakes']>0 for r in errors),
        error_with_repair=sum(r['repairs']>0 for r in errors),
        repair_rate=sum(r['repairs']>0 for r in errors)/len(errors) if errors else None,
        repaired_valid=sum(r['trace_valid'] for r in errors),
        correct_invalid=sum(r['correct'] and not r['trace_valid'] for r in rows),
        correct_invalid_breakdown=breakdown,
        correct_valid=sum(r['correct'] and r['trace_valid'] for r in rows),
        valid_wrong=sum(r['trace_valid'] and not r['correct'] for r in rows),
        trace_length_mean=float(np.mean([len(r['trace']) for r in rows])) if rows else None,
        trace_length_median=float(np.median([len(r['trace']) for r in rows])) if rows else None,
        raw_mistakes=sum(r['raw_mistakes'] for r in rows),
        true_marks=sum(r['true_marks'] for r in rows),
        false_marks=sum(r['false_marks'] for r in rows),
        unclassified_marks=sum(r['raw_mistakes']-r['true_marks']-r['false_marks'] for r in rows),
        repair_events=sum(r['repairs'] for r in rows),
        wrong_stop=sum(not r['correct'] and r['interrupted'] for r in rows),
        wrong_emitted_found=sum(not r['correct'] and not r['interrupted'] and r.get('emitted_found',False) for r in rows),
        wrong_emitted_exhaust=sum(not r['correct'] and not r['interrupted'] and r.get('emitted_exhaust',False) and not r.get('emitted_found',False) for r in rows),
        onset_support=len(sites),onset_legal_mass=float(np.mean([s['legal_mass'] for s in sites])) if sites else None,
        onset_best_legal_p=float(np.mean([s['best_legal_p'] for s in sites])) if sites else None,
        onset_top2=float(np.mean([s['best_legal_rank']<=2 for s in sites])) if sites else None,
        onset_top5=float(np.mean([s['best_legal_rank']<=5 for s in sites])) if sites else None)


def transitions(pairs):
    if not pairs:return dict(n=0)
    return dict(n=len(pairs),
        answer_gain=sum(not b['correct'] and c['correct'] for b,c in pairs),
        answer_loss=sum(b['correct'] and not c['correct'] for b,c in pairs),
        cot_gain=sum(not b['trace_valid'] and c['trace_valid'] for b,c in pairs),
        cot_loss=sum(b['trace_valid'] and not c['trace_valid'] for b,c in pairs),
        answer_net=sum(int(c['correct'])-int(b['correct']) for b,c in pairs),
        cot_net=sum(int(c['trace_valid'])-int(b['trace_valid']) for b,c in pairs))


def ci(pairs,key,seed=912):
    """Crossed seed/query bootstrap; the same query across seeds is clustered."""
    if not pairs:return None
    qs=sorted({b['query'] for b,c in pairs});ss=sorted({b['seed'] for b,c in pairs})
    qi={q:i for i,q in enumerate(qs)};si={s:i for i,s in enumerate(ss)}
    n=np.zeros((len(ss),len(qs)));y=n.copy()
    for b,c in pairs:
        n[si[b['seed']],qi[b['query']]]=1
        y[si[b['seed']],qi[b['query']]]=int(c[key])-int(b[key])
    rng=np.random.default_rng(seed)
    sw=rng.multinomial(len(ss),np.ones(len(ss))/len(ss),size=1000)
    qw=rng.multinomial(len(qs),np.ones(len(qs))/len(qs),size=1000)
    den=np.einsum('bi,ij,bj->b',sw,n,qw)
    valid=den>0
    val=np.einsum('bi,ij,bj->b',sw,y,qw)[valid]/den[valid]
    if not len(val):return None
    return np.quantile(val,[.025,.975]).tolist()


def decomposition(b,c,key):
    # Symmetric Kitagawa decomposition by whether ANY first error occurred.
    p0=np.array([b['no_error_queries']/b['n'],b['error_queries']/b['n']])
    p1=np.array([c['no_error_queries']/c['n'],c['error_queries']/c['n']])
    suffix='correct' if key=='correct' else 'valid'
    r0=np.array([b[suffix+'_no_error'],b[suffix+'_after_error']])
    r1=np.array([c[suffix+'_no_error'],c[suffix+'_after_error']])
    comp=float(np.sum((p1-p0)*(r1+r0)/2))
    conditional=float(np.sum((r1-r0)*(p1+p0)/2))
    total=c['correct' if key=='correct' else 'cot_valid']-b['correct' if key=='correct' else 'cot_valid']
    assert abs(comp+conditional-total)<1e-10
    return dict(total=total,error_prevalence_component=comp,conditional_component=conditional,
                note='Descriptive arithmetic decomposition, not a causal mediation effect')


def examples(rows,tok):
    """Explicitly selected illustrations, not a representative statistical sample."""
    by={(r['group'],r['seed'],r['query']):r for r in rows}
    pairs=[(r,by[ARMS[1],r['seed'],r['query']]) for r in rows if r['group']==ARMS[0] and
        (ARMS[1],r['seed'],r['query']) in by]
    chosen=[]
    def compact(r):
        st=onset(r);pos=st['position'] if st else max(0,len(r['trace'])-1)
        return dict(model=r['model'],query=r['query'],label=r['label'],pred=r['pred'],correct=r['correct'],
            cot_valid=r['trace_valid'],first=r['first'],onset=st,interrupted=r['interrupted'],
            raw_mistakes=r['raw_mistakes'],repairs=r['repairs'],trace_tokens=len(r['trace']),
            token_window_start=max(0,pos-10),token_window=tok.decode(r['trace'][max(0,pos-10):pos+15]))
    candidates={
        '原模型正确候选较强、纠错模型避免首错并答对':[(b,c) for b,c in pairs if onset(b) and
            onset(b)['best_legal_rank']<=2 and onset(b)['best_legal_p']>=.1 and not b['correct'] and
            c['first'] is None and c['trace_valid'] and c['correct']],
        '相同首错前缀、合法概率更高却回答退步':[(b,c) for b,c in pairs if onset(b) and onset(c) and
            b['trace'][:onset(b)['position']]==c['trace'][:onset(c)['position']] and
            onset(c)['legal_mass']>onset(b)['legal_mass'] and b['correct'] and not c['correct']],
        '局部修复成功但整条仍不合法':[(b,c) for b,c in pairs if c['repairs']>0 and not c['trace_valid'] and not c['correct']],
        '真正修复后整条合法':[(b,c) for b,c in pairs if c['first'] and c['trace_valid']],
        '负样本STOP中断后错误回答YES':[(b,c) for b,c in pairs if not c['label'] and c['interrupted'] and not c['correct'] and b['correct']],
        '负样本CoT合法性改善但原本已经答对':[(b,c) for b,c in pairs if not b['label'] and
            not b['trace_valid'] and c['trace_valid'] and b['correct'] and c['correct']],
    }
    for name,pp in candidates.items():
        if not pp:continue
        b,c=sorted(pp,key=lambda bc:(bc[0]['seed'],bc[0]['query']))[0]
        chosen.append(dict(selection=name,selection_support=len(pp),baseline=compact(b),correction=compact(c),
            note='First qualifying seed/query chosen deterministically; illustrative, not independent evidence'))
    (OUT/'examples.json').write_text(json.dumps(chosen,ensure_ascii=False,indent=2),encoding='utf-8')
    return chosen


def main():
    p=argparse.ArgumentParser();p.add_argument('--plot-only',action='store_true');a=p.parse_args()
    if a.plot_only:
        s=json.loads((OUT/'summary.json').read_text(encoding='utf-8'));assert s['complete'];plot(s);return
    rows=[];models=[];sources={};fingerprints=set();query_sets=[];tokens_ref=None
    for path in sorted((OUT/'results').glob('*.json.gz')):
        d=read(path)
        if not d['complete']:continue
        m=d['identity']['model'];models.append(m);sources[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        from cot_navigation.config import load_config
        from cot_navigation.protocols.tokenizer import Tokenizer
        from cot_navigation.analysis.common import records
        tok=Tokenizer.from_config(load_config([ROOT/m['run']/'resolved_config.yaml']))
        fingerprints.add(d['identity']['fingerprint']);query_sets.append(set(d['identity']['queries']))
        if tokens_ref is None:tokens_ref=tok.itos
        else:assert tokens_ref==tok.itos
        assert len(d['rows'])==512 and d['identity']['checkpoint']['step']==200000
        for r in d['rows']:
            assert all(x['exact_argmax_match'] for x in r['sites'])
            actions=[rec['action'] for rec in records(r['trace'],0,tok)]
            rows.append(dict(r,group=m['group'],seed=m['seed'],model=m['id'],
                emitted_found=any(a==[tok.id('<FOUND>')] for a in actions),
                emitted_exhaust=any(a==[tok.id('<EXHAUST>')] for a in actions)))
    assert len(fingerprints)<=1 and all(qs==query_sets[0] for qs in query_sets)
    result=dict(complete=len(models)==8,models=models,sources=sources,groups=[],seed_groups=[],
        paired=[],joint_transitions=[],donor_avoidance=[],decompositions=[],probability_bins=[],best_token_probability_bins=[],matched_strata=[],both_error_pairs=[],types=[],error_outcomes=[])
    result['report_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if rows:result['examples']=examples(rows,tok)
    for label in ['all',1,0]:
        groups={}
        for arm in ARMS:
            rr=[r for r in rows if r['group']==arm and (label=='all' or r['label']==label)]
            if not rr:continue
            groups[arm]=describe(rr);result['groups'].append(dict(label=label,group=arm,**groups[arm]))
            for seed in range(4):
                sub=[r for r in rr if r['seed']==seed]
                if sub:result['seed_groups'].append(dict(label=label,group=arm,seed=seed,**describe(sub)))
            for lo,hi in [(0,.1),(.1,.25),(.25,.5),(.5,1.000001)]:
                pp=[r for r in rr if onset(r) and lo<=onset(r)['legal_mass']<hi]
                result['probability_bins'].append(dict(label=label,group=arm,lo=lo,hi=hi,**describe(pp)))
                qq=[r for r in rr if onset(r) and lo<=onset(r)['best_legal_p']<hi]
                result['best_token_probability_bins'].append(dict(label=label,group=arm,lo=lo,hi=hi,**describe(qq)))
            kinds=sorted({r['first']['kind'] for r in rr if r['first']})
            for kind in kinds:
                pp=[r for r in rr if r['first'] and r['first']['kind']==kind]
                result['types'].append(dict(label=label,group=arm,kind=kind,**describe(pp)))
            for cat in ['no_error','error_valid','error_invalid_correct','error_invalid_wrong']:
                pp=[r for r in rr if (not r['first'] if cat=='no_error' else
                    r['first'] and (r['trace_valid'] if cat=='error_valid' else
                    not r['trace_valid'] and r['correct']==(cat=='error_invalid_correct')))]
                result['error_outcomes'].append(dict(label=label,group=arm,category=cat,**describe(pp)))
        for r in result['probability_bins']:
            if r['label']==label and r['n']:
                assert r['onset_support']==r['n']
        bmap={(r['seed'],r['query']):r for r in rows if r['group']==ARMS[0] and (label=='all' or r['label']==label)}
        cmap={(r['seed'],r['query']):r for r in rows if r['group']==ARMS[1] and (label=='all' or r['label']==label)}
        pairs=[(bmap[k],cmap[k]) for k in sorted(bmap.keys()&cmap.keys())]
        if pairs:
            for donor in ARMS:
                dp=[(b,c) if donor==ARMS[0] else (c,b) for b,c in pairs]
                for avoided in [True,False]:
                    pp=[(d,o) for d,o in dp if onset(d) and (o['first'] is None)==avoided]
                    if not pp:continue
                    result['donor_avoidance'].append(dict(label=label,donor=donor,other_no_error=avoided,n=len(pp),
                        donor_legal_mass=float(np.mean([onset(d)['legal_mass'] for d,o in pp])),
                        donor_best_legal_p=float(np.mean([onset(d)['best_legal_p'] for d,o in pp])),
                        donor_error_position_median=float(np.median([onset(d)['position'] for d,o in pp])),
                        other_correct=float(np.mean([o['correct'] for d,o in pp])),
                        other_valid=float(np.mean([o['trace_valid'] for d,o in pp]))))
            for da in [-1,0,1]:
                for dv in [-1,0,1]:
                    pp=[(b,c) for b,c in pairs if int(c['correct'])-int(b['correct'])==da and
                        int(c['trace_valid'])-int(b['trace_valid'])==dv]
                    result['joint_transitions'].append(dict(label=label,answer_delta=da,cot_delta=dv,n=len(pp),
                        baseline_correct=sum(b['correct'] for b,c in pp)))
            for category in ['all','both_no_error','prevented_error','introduced_error','both_error']:
                pp=[(b,c) for b,c in pairs if category=='all' or
                    (bool(b['first']),bool(c['first']))==dict(both_no_error=(False,False),
                        prevented_error=(True,False),introduced_error=(False,True),both_error=(True,True))[category]]
                result['paired'].append(dict(label=label,category=category,**transitions(pp),
                    answer_ci95=ci(pp,'correct'),cot_ci95=ci(pp,'trace_valid')))
            for subset in ['both_error','same_kind','same_kind_near_position','same_legal_set_near_position','same_prefix']:
                pp=[(b,c) for b,c in pairs if onset(b) and onset(c)]
                if subset in ['same_kind','same_kind_near_position','same_legal_set_near_position']:
                    pp=[(b,c) for b,c in pp if b['first']['kind']==c['first']['kind']]
                if subset in ['same_kind_near_position','same_legal_set_near_position']:
                    pp=[(b,c) for b,c in pp if abs(onset(b)['position']-onset(c)['position'])<=128]
                if subset=='same_legal_set_near_position':
                    pp=[(b,c) for b,c in pp if set(onset(b)['legal_tokens'])==set(onset(c)['legal_tokens'])]
                if subset=='same_prefix':
                    pp=[(b,c) for b,c in pp if b['trace'][:onset(b)['position']]==c['trace'][:onset(c)['position']]]
                for score_key in ['legal_mass','best_legal_p']:
                    for sign in ['increased','decreased_or_equal']:
                        ss=[(b,c) for b,c in pp if (onset(c)[score_key]>onset(b)[score_key])==(sign=='increased')]
                        result['both_error_pairs'].append(dict(label=label,subset=subset,score=score_key,sign=sign,**transitions(ss)))
        if len(groups)==2:
            for outcome in ['correct','trace_valid']:
                result['decompositions'].append(dict(label=label,outcome=outcome,**decomposition(groups[ARMS[0]],groups[ARMS[1]],outcome)))
    # Within arm/seed/label/error kind/position-bin comparisons reduce simple
    # mixture effects. Small strata are omitted rather than producing a score.
    for scheme in ['base','legal_set_size']:
        buckets=defaultdict(list)
        for r in rows:
            st=onset(r)
            if st:
                posbin=0 if st['position']<128 else 1 if st['position']<512 else 2
                key=(r['group'],r['seed'],r['label'],r['first']['kind'],posbin)
                if scheme=='legal_set_size':key+= (min(st['legal_count'],3),)
                buckets[key].append(r)
        for key,rr in buckets.items():
            if len(rr)<12:continue
            for score_key in ['legal_mass','best_legal_p']:
                med=float(np.median([onset(r)[score_key] for r in rr]))
                high=[r for r in rr if onset(r)[score_key]>med];low=[r for r in rr if onset(r)[score_key]<=med]
                if min(len(high),len(low))<4:continue
                result['matched_strata'].append(dict(scheme=scheme,score=score_key,
                    group=key[0],seed=key[1],label=key[2],kind=key[3],position_bin=key[4],
                    legal_count_bin=key[5] if len(key)>5 else None,
                    high_n=len(high),low_n=len(low),threshold=med,weight=min(len(high),len(low)),
                    correct_delta=mean(high,'correct')-mean(low,'correct'),valid_delta=mean(high,'trace_valid')-mean(low,'trace_valid')))
    (OUT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    report(result)
    print('FULL REPORT',len(models),'/8',len(rows),'full trajectories, exact onset logits')


def report(s):
    f=lambda v:'N/A' if v is None else f'{v:.2%}'
    lines=['# 同次完整生成：首错分数与最终回答、CoT合法性的对应关系','',
        f"完成模型 {len(s['models'])}/8；普通N100，6层200k，普通/30%纠错各4初始化种子；每模型正负各256条。",
        '首错logit直接取生成当步，未重新前向计算；所有已评分位置的argmax必须与实际生成token完全一致。',
        '统一batch128、固定cache行，不提前停止，完整生成后用共享DFS replay评分；不编辑token，不训练模型。',
        '以下同时覆盖可达/不可达；不存在用提前停止轨迹推断完整CoT合法率的问题。',
        'STOP中断包含模型主动输出STOP和预算触发STOP；原始结果未保留forced_stop细分，不能把所有中断归因于上下文预算。',
        '合法token总概率是在所有合法下一token上的softmax概率之和，不是单个正确token的原始logit。',
        'logit比较仍为错误条件下的观察统计：两模型自身首错位置可能不同，不能直接证明因果使用或中介机制。']
    if s['complete']:
        gg={r['group']:r for r in s['groups'] if r['label']=='all'}
        b,c=gg[ARMS[0]],gg[ARMS[1]]
        both=next(r for r in s['paired'] if r['label']=='all' and r['category']=='both_error')
        total=next(r for r in s['paired'] if r['label']=='all' and r['category']=='all')
        lines+=['',f"本轮核心观察：回答正确率 {f(b['correct'])}→{f(c['correct'])}，完整CoT合法率 {f(b['cot_valid'])}→{f(c['cot_valid'])}；发生首错的轨迹 {b['error_queries']}→{c['error_queries']}。",
            f"自身首错的合法总概率均值仅 {f(b['onset_legal_mass'])}→{f(c['onset_legal_mass'])}；两模型均发生首错的{both['n']}对查询中，回答净改善 {both['answer_net']:+d}，CoT合法净改善 {both['cot_net']:+d}。总体净收益主要对应避免首错。",
            f"配对差交叉重采样95%区间：回答 [{f(total['answer_ci95'][0])}, {f(total['answer_ci95'][1])}]；CoT合法率 [{f(total['cot_ci95'][0])}, {f(total['cot_ci95'][1])}]。仅4个seed，不据均值宣称稳定显著。"]
    for label in ['all',1,0]:
        lines+=['','## '+{'all':'正负合并',1:'可达正样本',0:'不可达负样本'}[label],'',
            '|组|n|TP|TN|FP|FN|Precision|Recall|F1|Specificity|Balanced accuracy|Accuracy|无效|CoT合法率|首错轨迹数|错后整条合法数|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in s['groups']:
            if r['label']!=label:continue
            c=r['counts'];m=r['metrics']
            cells=[r['group'],str(r['n'])]+[str(c[k]) for k in ['tp','tn','fp','fn']]
            cells += [f(m[k]) for k in ['precision','recall','f1','specificity','balanced_accuracy','accuracy']]
            cells += [str(c['invalid_positive']+c['invalid_negative']),f(r['cot_valid']),str(r['error_queries']),str(r['repaired_valid'])]
            lines.append('|'+'|'.join(cells)+'|')
        lines+=['','CoT不合法但回答正确的来源（互斥分类；不能把非法动作后答对直接叫猜对）：','',
                '|组|总数|真实图动作执行完整但字段等不合法|STOP中断且未完整执行|非法动作且未完整执行|其他|无首错但STOP中断|',
                '|---|---:|---:|---:|---:|---:|---:|']
        for r in s['groups']:
            if r['label']!=label:continue
            d=r['correct_invalid_breakdown']
            lines.append('|'+r['group']+'|'+str(r['correct_invalid'])+'|'+'|'.join(str(d[k]) for k in ['execution_complete','stop_incomplete','illegal_action','other'])+'|'+str(r['stop_no_error'])+'|')
        lines+=['','长度、预算和错误回答的终止方式（出现FOUND/EXHAUST只指打印动作，不表示真实图上执行合法）：','',
            '|组|平均CoT token数|中位数|STOP中断数|错误回答且STOP中断|错误回答未中断且打印FOUND|错误回答未中断只打印EXHAUST|',
            '|---|---:|---:|---:|---:|---:|---:|']
        for r in s['groups']:
            if r['label']!=label:continue
            cells=[r['group'],f"{r['trace_length_mean']:.1f}",f"{r['trace_length_median']:.1f}"]
            cells += [str(r[k]) for k in ['interrupted','wrong_stop','wrong_emitted_found','wrong_emitted_exhaust']]
            lines.append('|'+'|'.join(cells)+'|')
        lines+=['','MISTAKE与修复（标对/误标仅限严格可评分记录；非法动作后等未分类部分不能当误报）：','',
            '|组|原始标记数|可核验标对|可核验误标|未分类|局部修复事件|发生修复轨迹|错后整条合法轨迹|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in s['groups']:
            if r['label']==label:
                lines.append('|'+r['group']+'|'+'|'.join(str(r[k]) for k in ['raw_mistakes','true_marks','false_marks','unclassified_marks','repair_events','error_with_repair','repaired_valid'])+'|')
        lines+=['','逐种子变化，纠错−普通（百分点）；概率列条件为各自实际发生首错，不是相同前缀：','',
            '|seed|回答AccuracyΔ|CoT合法率Δ|首错率Δ|首错合法总概率Δ|首错后合法率Δ|',
            '|---|---:|---:|---:|---:|---:|']
        for seed in range(4):
            rr={r['group']:r for r in s['seed_groups'] if r['label']==label and r['seed']==seed}
            if len(rr)<2:continue
            b,c=rr[ARMS[0]],rr[ARMS[1]]
            cells=[str(seed)]+[f"{100*(c[k]-b[k]):+.2f}" for k in ['correct','cot_valid','error_rate','onset_legal_mass','valid_after_error']]
            lines.append('|'+'|'.join(cells)+'|')
        lines+=['','逐查询配对净变化（同seed/同query）；净数=改善数−退步数：','',
            '|首错变化类别|查询—seed数|回答改善/退步|回答净数|CoT改善/退步|CoT净数|',
            '|---|---:|---:|---:|---:|---:|']
        for r in s['paired']:
            if r['label']!=label:continue
            if not r['n']:lines.append('|'+r['category']+'|0|N/A|N/A|N/A|N/A|');continue
            lines.append(f"|{r['category']}|{r['n']}|{r['answer_gain']}/{r['answer_loss']}|{r['answer_net']:+d}|{r['cot_gain']}/{r['cot_loss']}|{r['cot_net']:+d}|")
        lines+=['','完整CoT合法性与回答正确性的联合转变：','',
                '|CoT合法性变化|回答变化|数量|其中普通模型原本已答对|','|---|---|---:|---:|']
        for r in s['joint_transitions']:
            if r['label']==label and r['n']:
                names={-1:'退步',0:'不变',1:'改善'}
                lines.append(f"|{names[r['cot_delta']]}|{names[r['answer_delta']]}|{r['n']}|{r['baseline_correct']}|")
        lines+=['','对首错发生率与错后表现的对称算术分解（百分点，非因果中介）：','',
            '|目标|总变化|首错发生率构成项|各条件下表现项|','|---|---:|---:|---:|']
        for r in s['decompositions']:
            if r['label']==label:lines.append('|'+r['outcome']+'|'+'|'.join(f"{100*r[k]:+.2f}" for k in ['total','error_prevalence_component','conditional_component'])+'|')
        lines+=['','首错位置合法概率与最终结果（n小于20仅描述；不同bin的错误类型与长度可能不同）：','',
            '|组|合法总概率区间|n|回答正确率|CoT合法率|出现修复的轨迹数|',
            '|---|---|---:|---:|---:|---:|']
        for r in s['probability_bins']:
            if r['label']==label:
                lines.append(f"|{r['group']}|{r['lo']:.0%}–{min(1,r['hi']):.0%}|{r['n']}|{f(r['correct'])}|{f(r['cot_valid'])}|{r['error_with_repair']}|")
        lines+=['','最强单个合法token概率（与集合总概率区分）：','',
            '|组|最强合法token概率区间|n|回答正确率|CoT合法率|','|---|---|---:|---:|---:|']
        for r in s['best_token_probability_bins']:
            if r['label']==label:
                lines.append(f"|{r['group']}|{r['lo']:.0%}–{min(1,r['hi']):.0%}|{r['n']}|{f(r['correct'])}|{f(r['cot_valid'])}|")
        lines+=['','同模型组/seed/正负/错误类型/位置区间内，高于分层中位概率与低概率的比较：','',
                '|组|额外控制合法集合大小|概率指标|分层数|覆盖数|高概率组回答正确率差|高概率组CoT合法率差|',
                '|---|---|---|---:|---:|---:|---:|']
        for arm in ARMS:
            for scheme in ['base','legal_set_size']:
                for score_key in ['legal_mass','best_legal_p']:
                    rr=[r for r in s['matched_strata'] if r['group']==arm and r['scheme']==scheme and r['score']==score_key and (label=='all' or r['label']==label)]
                    den=sum(r['weight'] for r in rr)
                    if den:
                        a=sum(r['weight']*r['correct_delta'] for r in rr)/den
                        v=sum(r['weight']*r['valid_delta'] for r in rr)/den
                        coverage=sum(r['high_n']+r['low_n'] for r in rr)
                        lines.append(f"|{arm}|{'是' if scheme=='legal_set_size' else '否'}|{'集合总概率' if score_key=='legal_mass' else '最强单token概率'}|{len(rr)}|{coverage}|{a:+.2%}|{v:+.2%}|")
        lines+=['分层比较为描述性关联；各方案支持样本不同，仍可能受未控制图难度混杂。']
        lines+=['','两模型都发生首错时，分数变化与结果变化：','',
            '|子集|分数指标|分数变化|n|回答净改善|CoT净改善|','|---|---|---|---:|---:|---:|']
        for r in s['both_error_pairs']:
            if r['label']==label and r['n']:
                lines.append(f"|{r['subset']}|{r['score']}|{r['sign']}|{r['n']}|{r['answer_net']:+d}|{r['cot_net']:+d}|")
        lines+=['','原模型首错时的正确候选强度，是否对应另一模型完全避免首错：','',
            '|首错来源模型|另一模型无首错|n|来源模型合法总概率|来源模型最强合法概率|来源首错位置中位数|另一模型回答正确率|另一模型完整CoT合法率|',
            '|---|---|---:|---:|---:|---:|---:|---:|']
        for r in s['donor_avoidance']:
            if r['label']==label:
                lines.append(f"|{r['donor']}|{'是' if r['other_no_error'] else '否'}|{r['n']}|{f(r['donor_legal_mass'])}|{f(r['donor_best_legal_p'])}|{r['donor_error_position_median']:.1f}|{f(r['other_correct'])}|{f(r['other_valid'])}|")
        lines+=['这比较来源模型的同一评分口径，不要求两模型走相同前缀；位置与难度仍可能混杂，不能当作纠错训练特有的因果效应。']
        lines+=['','按首错类型的最终结果：','',
            '|类型|组|n|首错合法总概率均值|回答正确率|最终CoT合法率|发生修复数|',
            '|---|---|---:|---:|---:|---:|---:|']
        for r in s['types']:
            if r['label']==label:
                lines.append(f"|{TYPE_NAMES.get(r['kind'],r['kind'])}|{r['group']}|{r['n']}|{f(r['onset_legal_mass'])}|{f(r['correct'])}|{f(r['cot_valid'])}|{r['error_with_repair']}|")
    lines+=['','## 统计与解释边界','',
        '样本单位是query×seed；同一图/查询跨模型与种子重复，不能当作独立轨迹。JSON保留按query和seed交叉重采样的配对差95%区间。只有4个模型种子，不能据一个相关系数断言机制。',
        '提前没有首错不等于完整CoT合法：仍可能STOP中断或未执行完成。错后合法是完整重放判定，不等同输出过MISTAKE或局部修复。',
        '部分数据集会将相同图的多个查询相关联；当前交叉重采样以query身份聚类，不能替代更广泛图分布上的泛化证据。',
        '完整生成配置与旧的batch32、动态压缩cache评估不同。不能把数值路径引起的轨迹变化视为模型训练变化；本轮模型间比较统一使用同一配置。']
    lines+=['','[具体反例与修复案例（明确事后选择，仅作说明）](examples.json)。',
        '[首错概率与最终结果图](figures/01_onset_probability_outcomes.png)；[逐查询净收益分解图](figures/02_query_paired_decomposition.png)。',
        '当前分析在“自身已经发生首错”的位置评分，无法覆盖所有被避免的错误位置。不能据此排除纠错训练通过在更早位置提高合法token分数来避免首错；验证该机制仍需相同合法前缀上的额外读出或干预。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def plot(s):
    from report import plt,save
    from matplotlib.ticker import PercentFormatter
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    colors=['#277DA1','#E76F51']
    fig,aa=plt.subplots(2,3,figsize=(17,9));fig.subplots_adjust(top=.88,bottom=.22,hspace=.4,wspace=.3)
    for i,label in enumerate([1,0]):
        for j,(metric,title) in enumerate([('correct','最终回答正确率'),('cot_valid','完整 CoT 合法率'),('repair_rate','至少一次局部修复的比例')]):
            ax=aa[i,j]
            counts=[];supported=[]
            for k,arm in enumerate(ARMS):
                rr=[r for r in s['probability_bins'] if r['label']==label and r['group']==arm]
                ys=[r[metric] if r['n']>=20 else np.nan for r in rr]
                counts.append([r['n'] for r in rr]);supported.extend(y for y in ys if y is not None and np.isfinite(y))
                ax.plot(range(4),ys,marker='o',color=colors[k],label='普通 0%' if k==0 else '纠错 30%')
            ax.set_title(('可达 / ' if label else '不可达 / ')+title)
            ticklabels=[f'{interval}\nn={counts[0][idx]}/{counts[1][idx]}' for idx,interval in enumerate(['0–10%','10–25%','25–50%','50–100%'])]
            ax.set_xticks(range(4),ticklabels,fontsize=9);ax.set_xlabel('首错位置：合法 token 总概率')
            vals=[r[metric] for r in s['probability_bins'] if r['n']>=20 and r[metric] is not None]
            upper=1.05 if metric=='correct' else max(.04 if metric=='cot_valid' else .15,max(vals,default=0)*1.25)
            ax.set_ylim(0,upper);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.spines[['top','right']].set_visible(False)
    save(fig,dest,'01_onset_probability_outcomes','首错概率与最终结果：同次完整自然生成',
        '6层200k，4初始化种子，普通N100；n=普通/纠错；每bin少于20个query×seed时留空；各列纵轴尺度不同。\n这是错误条件下的描述性关联；不同bin的类型/位置/难度可能不同。合法概率来自实际解码当步，不重算。')
    fig,aa=plt.subplots(1,3,figsize=(17,6));fig.subplots_adjust(top=.83,bottom=.3,wspace=.3)
    cats=['both_no_error','prevented_error','introduced_error','both_error']
    for col,label in enumerate(['all',1,0]):
        ax=aa[col]
        for k,(metric,title) in enumerate([('answer_net','回答净改善数'),('cot_net','CoT合法净改善数')]):
            yy=[next(r for r in s['paired'] if r['label']==label and r['category']==c).get(metric,0) for c in cats]
            ax.bar(np.arange(4)+(k-.5)*.35,yy,width=.34,label=title,color=colors[k])
            for x,y in zip(np.arange(4)+(k-.5)*.35,yy):ax.text(x,y,f'{y:+d}',ha='center',va='bottom' if y>=0 else 'top',fontsize=9)
        ax.set_title({'all':'正负合并',1:'可达正样本',0:'不可达负样本'}[label])
        ax.set_xticks(range(4),['两者均无首错','纠错模型\n避免首错','纠错模型\n新增首错','两者均首错'])
        ax.axhline(0,color='#555',lw=.7);ax.set_ylabel('改善数 − 退步数');ax.spines[['top','right']].set_visible(False)
    save(fig,dest,'02_query_paired_decomposition','逐查询分解：收益来自避免首错，还是出错后的表现？',
        '同seed、同query配对；每个查询—seed属于且仅属于一类，四类净数之和等于总净变化。\n分类由两模型自然结果事后确定，是准确的算术分解，不是干预或因果归因。')


if __name__=='__main__':main()
