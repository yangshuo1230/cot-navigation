"""Full-population natural candidate hazard, before any semantic first error.

No inference or trajectory resampling. A record contributes a success only when
its candidate field closes; observable errors in partial records still count.
Token hazards include partial correct prefixes, with censoring reported apart.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

if __package__:
    from .edge_mixture_study import ROOT, SOURCE, read, ContextStore, Tokenizer, load_config, sha_file, atomic_json
else:
    from edge_mixture_study import ROOT, SOURCE, read, ContextStore, Tokenizer, load_config, sha_file, atomic_json


def record_bin(number):
    return next(i for i, hi in enumerate([1, 2, 4, 8, 16, 32, 10**9]) if number <= hi)


def exposures(row, store, tok, before_first=True):
    """Yield candidate token and record opportunities under true legal history.

    Stop permanently at the first error, even if later cancelled by MISTAKE.
    Thus later error cascades and correction retries cannot inflate exposure.
    """
    q = row['query_id']; nodes = store.node_vocab_ids(q, tok)
    graph = {nodes[i]: set(nodes[j] for j in children) for i, children in enumerate(store.adj(q))}
    stack = [nodes[int(store.arrays['s_topo'][q])]]; visited = set(stack)
    trace = row['trace']; first = row['audit']['first']
    limit = first['token'] - 1 if first and before_first else len(trace)
    bar = tok.id('|'); records = [dict(r, complete=True) for r in row['audit']['events']]
    tail = records[-1]['end'] if records else 0
    if tail < len(trace) and row['audit']['trailing_partial']:
        records.append(dict(start=tail, end=len(trace), complete=False, cancel=False, action_legal=False))
    for number, rec in enumerate(records, 1):
        start, end = rec['start'], rec['end']
        if start > limit or not stack:
            break
        body_end = end - 1 if rec['complete'] else end
        bars = [i for i in range(start, body_end) if trace[i] == bar]
        if len(bars) >= 2 and bars[1] < limit:
            lo = bars[1] + 1
            # A partial field has no closing bar; its last observed token counts.
            hi = bars[2] if len(bars) >= 3 else body_end - 1
            eligible = graph[stack[-1]] - visited; written = set()
            meta = dict(query=q, label=row['label'], record=number, degree=len(graph[stack[-1]]),
                        eligible=len(eligible), depth=len(stack), visited=len(visited))
            observed_error = False
            for pos in range(lo, min(hi, limit, len(trace)-1) + 1):
                remaining = eligible - written; allowed = remaining or {bar}
                wrong = trace[pos] not in allowed
                if wrong and before_first:
                    assert first and pos == limit and first['kind'].startswith('candidate_'), (q, pos, first)
                actual=trace[pos]
                error_type = None if not wrong else ('candidate_omission' if actual==bar else
                    'candidate_format' if not tok.node_lo<=actual<tok.node_lo+tok.n_node_tokens else
                    'candidate_duplicate' if actual in written else 'candidate_out_of_graph' if actual not in graph else
                    'candidate_visited' if actual in visited else 'candidate_nonedge')
                yield dict(meta, unit='token', token=pos, remaining=len(remaining), slot=pos-lo,
                           phase='node' if remaining else 'stop', error=int(wrong),
                           error_type=error_type)
                written.add(trace[pos]); observed_error |= wrong
            closed = len(bars) >= 3 and bars[2] <= limit
            if observed_error or closed:
                yield dict(meta, unit='record', error=int(observed_error),
                           error_type='candidate_error' if observed_error else None)
            elif lo <= limit:
                yield dict(meta, unit='censored_record', error=0, error_type=None)
        if limit < end or not rec['complete']:
            break
        if rec['cancel']:
            continue
        if not rec['action_legal'] or len(bars) != 3:
            break
        action = trace[bars[2]+1:end-1]
        if action[0] == tok.id('<PUSH>'):
            stack.append(action[1]); visited.add(action[1])
        elif action[0] == tok.id('<POP>'):
            stack.pop()
        else:
            break


def fraction(errors, total):
    return dict(errors=int(errors), n=int(total), rate=errors/total if total else None)


def metrics(rows):
    tp = tn = fp = fn = ip = inn = 0
    for r in rows:
        y, p = r['label'], r['pred']
        if p not in (0, 1):
            ip += y == 1; inn += y == 0
        elif y == 1:
            tp += p == 1; fn += p == 0
        else:
            tn += p == 0; fp += p == 1
    def div(a,b): return a/b if b else None
    recall, specificity = div(tp,tp+fn), div(tn,tn+fp)
    return dict(TP=tp,TN=tn,FP=fp,FN=fn,positive=tp+fn+ip,negative=tn+fp+inn,
                invalid_positive=ip,invalid_negative=inn,precision=div(tp,tp+fp),recall=recall,
                f1=div(2*tp,2*tp+fp+fn),specificity=specificity,
                balanced_accuracy=(recall+specificity)/2 if recall is not None and specificity is not None else None,
                accuracy=div(tp+tn,len(rows)),coverage=div(tp+tn+fp+fn,len(rows)),
                all_positive_recall=div(tp,tp+fn+ip))


def key(e):
    # Include remaining degree and position so longer legal runs are not the only
    # reason for an aggregate improvement. This is descriptive standardization.
    return (e['label'],e['degree'],e['eligible'],e.get('remaining',-1),
            record_bin(e['record']), e.get('phase','record'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True)
    parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args();out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    if args.report_only:
        data=json.loads((out/'summary.json').read_text());assert data['complete']
        report(out,data['groups'],data['comparisons']);return
    plan=json.loads((SOURCE/'plan.json').read_text());groups=[];sources={};all_first={};strata={}
    for m in plan['models']:
        tok=Tokenizer.from_config(load_config([Path(m['run'])/'resolved_config.yaml']))
        for task,t in plan['tasks'].items():
            path=SOURCE/'results'/f"{m['id']}__{task}.json.gz";data=read(path);assert data['complete']
            sources[path.name]=sha_file(path);store=ContextStore(ROOT/t['root']);assert store.fingerprint==t['fingerprint']
            counts=defaultdict(lambda:[0,0]);st=defaultdict(lambda:[0,0]);first_slots={}
            history_counts=defaultdict(lambda:[0,0]);history_types=Counter()
            candidate_errors=Counter();first_types=Counter();all_multi=Counter();labels=Counter()
            for row in data['rows']:
                q=row['query_id'];labels[row['label']]+=1;first=row['audit']['first']
                if first:first_types[first['kind']]+=1
                for e in exposures(row,store,tok):
                    unit=e['unit'];degree=e['degree'];err=e['error']
                    bins=['all','multi_out' if degree>=2 else 'single_out' if degree==1 else 'zero_out',f'degree_{degree}']
                    if e['eligible']>=2:bins.append('multi_eligible')
                    if unit=='token' and e['remaining']>=2:bins.append('multi_remaining')
                    if unit=='token':bins.append('phase_'+e['phase'])
                    for label in ['all',str(e['label'])]:
                        for b in bins:
                            c=counts[unit,label,b];c[0]+=err;c[1]+=1
                    if unit=='token':
                        if degree>=2:
                            c=st[key(e)];c[0]+=err;c[1]+=1
                        if e['record']==1 and e['slot']==0:
                            first_slots[q]=dict(error=err,degree=degree,eligible=e['eligible'],label=e['label'],phase=e['phase'])
                        if err:candidate_errors[e['error_type']]+=1;all_multi[e['error_type']]+=int(degree>=2)
                for e in exposures(row,store,tok,before_first=False):
                    bins=['all','multi_out' if e['degree']>=2 else 'single_out' if e['degree']==1 else 'zero_out']
                    if e['eligible']>=2:bins.append('multi_eligible')
                    if e['unit']=='token' and e['remaining']>=2:bins.append('multi_remaining')
                    for label in ['all',str(e['label'])]:
                        for b in bins:
                            c=history_counts[e['unit'],label,b];c[0]+=e['error'];c[1]+=1
                    if e['unit']=='token' and e['error']:history_types[e['error_type']]+=1
            ident=(m['layers'],m['error_rate'],m['seed'],task)
            all_first[ident]=first_slots;strata[ident]=st
            group=dict(model=m['id'],layers=m['layers'],rate=m['error_rate'],seed=m['seed'],task=task,
                       queries=len(data['rows']),labels=dict(labels),checkpoint_sha256=m['checkpoint_sha256'],
                       counts=[dict(unit=k[0],label=k[1],bin=k[2],**fraction(*v)) for k,v in counts.items()],
                       first_types=dict(first_types),candidate_first_types=dict(candidate_errors),
                       multi_candidate_first_types=dict(all_multi),answer=metrics(data['rows']),
                       trace_valid=sum(r['audit']['trace_valid'] for r in data['rows']),
                       literal_valid=sum(r['audit']['literal_valid'] for r in data['rows']),
                       all_scorable_counts=[dict(unit=k[0],label=k[1],bin=k[2],**fraction(*v)) for k,v in history_counts.items()],
                       all_scorable_error_types=dict(history_types),
                       answers_by_label={str(y):metrics([r for r in data['rows'] if r['label']==y]) for y in [0,1]})
            assert sum(candidate_errors.values()) == sum(v[0] for k,v in counts.items() if k==('token','all','all'))
            groups.append(group)
            print(f"DONE {m['id']} {task}",flush=True)
    comparisons=[]
    for g in groups:
        if g['rate']==0:continue
        ident=(g['layers'],g['rate'],g['seed'],g['task']);base=(g['layers'],0,g['seed'],g['task'])
        a,b=all_first[base],all_first[ident]
        common=[q for q in a.keys()&b.keys() if a[q]['degree']>=2 and a[q]['phase']=='node' and b[q]['phase']=='node']
        for q in common:assert all(a[q][k]==b[q][k] for k in ['degree','eligible','label'])
        sa,sb=strata[base],strata[ident];overlap=sa.keys()&sb.keys();weight=sum(sa[k][1]+sb[k][1] for k in overlap)
        def standardized(s):
            return sum((sa[k][1]+sb[k][1])*s[k][0]/s[k][1] for k in overlap)/weight if weight else None
        comparisons.append(dict(layers=g['layers'],rate=g['rate'],seed=g['seed'],task=g['task'],
            first_slot=dict(n=len(common),base_errors=sum(a[q]['error'] for q in common),correction_errors=sum(b[q]['error'] for q in common),
                base_only=sum(a[q]['error'] and not b[q]['error'] for q in common),
                correction_only=sum(b[q]['error'] and not a[q]['error'] for q in common),
                base_coverage=sum(v['degree']>=2 and v['phase']=='node' for v in a.values()),
                correction_coverage=sum(v['degree']>=2 and v['phase']=='node' for v in b.values())),
            standardization=dict(base=standardized(sa),correction=standardized(sb),strata=len(overlap),
                base_support=sum(sa[k][1] for k in overlap),correction_support=sum(sb[k][1] for k in overlap),
                base_all=sum(v[1] for v in sa.values()),correction_all=sum(v[1] for v in sb.values()))))
    atomic_json(out/'summary.json',dict(complete=True,source=str(SOURCE),source_plan_sha256=sha_file(SOURCE/'plan.json'),
        script_sha256=sha_file(Path(__file__)),sources=sources,groups=groups,comparisons=comparisons,
        definition='Natural token/closed-field first-error hazards, stop at any first error; not incidence conditional on already erroneous history.',
        standardization='Within-seed common support label x outdegree x initialeligible x remaining x recordbin x phase, pooled-exposure weights.'))
    report(out,groups,comparisons)


def report(out,groups,comparisons):
    def pct(x):return 'N/A' if x is None else f'{100*x:.2f}%'
    def total(gs,unit,b,field='counts'):
        cs=[c for g in gs for c in g[field] if c['unit']==unit and c['label']=='all' and c['bin']==b]
        return fraction(sum(c['errors'] for c in cs),sum(c['n'] for c in cs))
    lines=['# 自然多边候选错误风险：baseline / 纠错模型','',
        '使用同批400k checkpoint、6/9层、0/30/60%纠错训练、四种子、五种图；每模型每图512条查询，正负各256。不重新生成、不挑错误样本。',
        '逐token分母为首错前及首错处实际候选生成机会；任意字段首错后立即停止。多出边=当前真实节点outdegree≥2，不等于尚可输出的合法候选≥2；分别统计。闭合候选字段/已可观察错误计入记录分母，合法未完成字段删失。',
        '第一条记录首个候选token配对使用双方都抵达该位置且多出边的相同query，此前未执行搜索动作，输入前缀完全相同。标准化控制标签/出度/初始候选数/剩余候选数/记录位置段/节点或结束阶段，共同支持之外不外推。它们仍不是因果对照。','',
        '|层|图|纠错率|多出边token错误/机会|错误率|多合法待选token错误率|单出边token错误率|多出边记录错误率|候选首错query|全部首错query|','|---|---|---|---|---|---|---|---|---|---|']
    tasks=['main','deep','hard','n32','n64']
    for depth in [6,9]:
        for task in tasks:
            for rate in [0,.3,.6]:
                gs=[g for g in groups if g['layers']==depth and g['task']==task and g['rate']==rate]
                if not gs:continue
                a=total(gs,'token','multi_out');b=total(gs,'token','multi_remaining');c=total(gs,'token','single_out');d=total(gs,'record','multi_out')
                lines.append(f"|{depth}|{task}|{rate:.0%}|{a['errors']}/{a['n']}|{pct(a['rate'])}|{pct(b['rate'])}|{pct(c['rate'])}|{pct(d['rate'])}|{sum(sum(g['candidate_first_types'].values()) for g in gs)}|{sum(sum(g['first_types'].values()) for g in gs)}|")
    if all('all_scorable_counts' in g for g in groups):
        lines+=['','## 全部可判定自然位置（含首错之后）','',
            '真实状态按此前合法动作重放，MISTAKE取消记录不推进状态；遇到第一个非法动作后停止，不用错误的打印栈作为真状态。此项包括局部错误重复和级联，不能替代首错前风险。','',
            '|层|图|纠错率|多出边错误/机会|token错误率|多合法待选错误率|候选记录错误率|CoT合法条数/2048|','|---|---|---|---|---|---|---|---|']
        for depth in [6,9]:
            for task in tasks:
                for rate in [0,.3,.6]:
                    gs=[g for g in groups if g['layers']==depth and g['task']==task and g['rate']==rate]
                    if not gs:continue
                    a=total(gs,'token','multi_out','all_scorable_counts');b=total(gs,'token','multi_remaining','all_scorable_counts');c=total(gs,'record','multi_out','all_scorable_counts')
                    lines.append(f"|{depth}|{task}|{rate:.0%}|{a['errors']}/{a['n']}|{pct(a['rate'])}|{pct(b['rate'])}|{pct(c['rate'])}|{sum(g['trace_valid'] for g in gs)}/2048|")
    lines+=['','## 同状态首次候选与共同支持标准化（每种子）','','|层|图|纠错率|seed|首次配对n|base错|纠错错|仅base错|仅纠错错|标准化base|标准化纠错|支持base/纠错|','|---|---|---|---|---|---|---|---|---|---|---|---|']
    for c in comparisons:
        f,s=c['first_slot'],c['standardization']
        lines.append(f"|{c['layers']}|{c['task']}|{c['rate']:.0%}|{c['seed']}|{f['n']}|{f['base_errors']}|{f['correction_errors']}|{f['base_only']}|{f['correction_only']}|{pct(s['base'])}|{pct(s['correction'])}|{s['base_support']}/{s['correction_support']}|")
    lines+=['','## 最终回答分类指标（四种子合并）','',
        '每行正负各1024，共2048；invalid按正/负顺序。标准Recall只在有效答案计算；严格Recall=TP/全部正类。下列不是候选token指标。','',
        '|层|图|纠错率|TP|TN|FP|FN|invalid正/负|Precision|Recall|F1|特异度|平衡准确率|全样本准确率|覆盖率|严格Recall|','|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for depth in [6,9]:
        for task in tasks:
            for rate in [0,.3,.6]:
                gs=[g for g in groups if g['layers']==depth and g['task']==task and g['rate']==rate]
                if not gs:continue
                pooled=[]
                for g in gs:
                    m=g['answer']
                    for y,p,k in [(1,1,'TP'),(0,0,'TN'),(0,1,'FP'),(1,0,'FN'),(1,None,'invalid_positive'),(0,None,'invalid_negative')]:
                        pooled.extend([dict(label=y,pred=p)]*m[k])
                m=metrics(pooled)
                vals=[str(m[k]) for k in ['TP','TN','FP','FN']]+[f"{m['invalid_positive']}/{m['invalid_negative']}"]+[pct(m[k]) for k in ['precision','recall','f1','specificity','balanced_accuracy','accuracy','coverage','all_positive_recall']]
                lines.append(f"|{depth}|{task}|{rate:.0%}|"+'|'.join(vals)+'|')
    lines+=['','## 完整逐种子/标签计数','', 'summary.json保留每模型每图每标签：出度逐值、零/单/多出边、初始多合法候选、剩余多合法候选、节点/结束阶段、候选记录删失、首错类型与数量。最终回答的TP/TN/FP/FN、Precision/Recall/F1/Specificity/Balanced accuracy/Accuracy/覆盖率及无效答案均保留，和候选错误率分开。',
        '', '限制：较好的模型会走到更长、更深的搜索位置；逐token原始错误率不是每查询失败概率。首错后错误持续性没有纳入本项。多边现象不等于attention混合机制，需结合逐模型定位和干预；本统计不能单独解释全部导航优势。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
