"""Distinguish natural search-state exposure from identical-prefix reliability.

All statistics reuse the complete frozen mixed-label trajectories. No new model
inference. State matching is descriptive; only exact token-prefix matches hold
all model inputs fixed. Per-state repeats retain the first opportunity.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

if __package__:
    from .edge_candidate_risk import exposures
    from .edge_mixture_study import ROOT,SOURCE,read,ContextStore,Tokenizer,load_config,sha_file,atomic_json
else:
    from edge_candidate_risk import exposures
    from edge_mixture_study import ROOT,SOURCE,read,ContextStore,Tokenizer,load_config,sha_file,atomic_json


def sites(row,store,tok):
    records=row['audit']['events'];trace=row['trace'];bar=tok.id('|')
    states={};positions={}
    for e in exposures(row,store,tok):
        if e['unit']!='token' or e['degree']<2:continue
        start=records[e['record']-1]['start'] if e['record']<=len(records) else (records[-1]['end'] if records else 0)
        bars=[p for p in range(start,e['token']) if trace[p]==bar]
        assert len(bars)==2
        # Both preceding fields are semantically correct because we stop at the
        # first error. Visited and already-written order do not change legality.
        state=(tuple(trace[start:bars[0]]),tuple(sorted(trace[bars[0]+1:bars[1]])),
               tuple(sorted(trace[bars[1]+1:e['token']])))
        value=dict(token=e['token'],error=e['error'],type=e['error_type'],phase=e['phase'],label=e['label'])
        states.setdefault(state,value);positions[e['token']]=value
    return states,positions


def counter_pair(counter,a,b):
    counter['n']+=1;counter['base_errors']+=a['error'];counter['correction_errors']+=b['error']
    counter['base_only']+=a['error'] and not b['error'];counter['correction_only']+=b['error'] and not a['error']


def compare(base,correction,store,tok):
    br={r['query_id']:r for r in base};cr={r['query_id']:r for r in correction}
    assert br.keys()==cr.keys()
    common_prefix=Counter();same_state=Counter();different_prefix_state=Counter();initial=Counter();by_label={0:Counter(),1:Counter()}
    divergence=Counter();types_base=Counter();types_correction=Counter()
    for q,a in br.items():
        b=cr[q];assert a['label']==b['label']
        aa,pa=sites(a,store,tok);bb,pb=sites(b,store,tok)
        at,bt=a['trace'],b['trace'];lcp=0
        while lcp<min(len(at),len(bt)) and at[lcp]==bt[lcp]:lcp+=1
        for pos in pa.keys()&pb.keys():
            if pos>lcp:continue
            x,y=pa[pos],pb[pos];counter_pair(common_prefix,x,y);counter_pair(by_label[a['label']],x,y)
            if x['error']:types_base[x['type']]+=1
            if y['error']:types_correction[y['type']]+=1
            if pos==lcp:
                if x['error'] or y['error']:divergence['candidate_error_at_first_token_divergence']+=1
                elif x['phase']==y['phase']=='node':divergence['both_legal_different_candidate_at_first_token_divergence']+=1
        for state in aa.keys()&bb.keys():
            x,y=aa[state],bb[state];counter_pair(same_state,x,y)
            exact=at[:x['token']]==bt[:y['token']]
            if not exact:counter_pair(different_prefix_state,x,y)
            # Exactly one stack/visited node and no emitted candidates: the
            # initial query state, before any navigation or candidate ordering.
            if len(state[0])==len(state[1])==1 and not state[2] and x['phase']==y['phase']=='node':
                assert exact
                counter_pair(initial,x,y)
    return dict(common_prefix=dict(common_prefix),same_state=dict(same_state),
                same_state_different_prefix=dict(different_prefix_state),initial=dict(initial),
                common_prefix_by_label={str(k):dict(v) for k,v in by_label.items()},
                divergence=dict(divergence),common_prefix_base_error_types=dict(types_base),
                common_prefix_correction_error_types=dict(types_correction))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args()
    out=ROOT/a.output;plan=json.loads((SOURCE/'plan.json').read_text());groups=[];sources={}
    for bm in plan['models']:
        if bm['error_rate']!=0:continue
        tok=Tokenizer.from_config(load_config([Path(bm['run'])/'resolved_config.yaml']))
        corrections=[m for m in plan['models'] if m['layers']==bm['layers'] and m['seed']==bm['seed'] and m['error_rate']!=0]
        for task,t in plan['tasks'].items():
            store=ContextStore(ROOT/t['root']);assert store.fingerprint==t['fingerprint']
            bp=SOURCE/'results'/f"{bm['id']}__{task}.json.gz";bd=read(bp);assert bd['complete'];sources[bp.name]=sha_file(bp)
            for cm in corrections:
                cp=SOURCE/'results'/f"{cm['id']}__{task}.json.gz";cd=read(cp);assert cd['complete'];sources[cp.name]=sha_file(cp)
                result=compare(bd['rows'],cd['rows'],store,tok)
                groups.append(dict(layers=bm['layers'],seed=bm['seed'],rate=cm['error_rate'],task=task,**result))
                print('DONE',bm['id'],cm['error_rate'],task,flush=True)
    atomic_json(out/'summary.json',dict(complete=True,source_plan_sha256=sha_file(SOURCE/'plan.json'),
                code_sha256=sha_file(Path(__file__)),sources=sources,groups=groups,
                scope='First-error hazard; real outdegree>=2; candidate nodes and closing bars. No new generation.'))
    lines=['# 搜索顺序与相同输入下的候选可靠性','',
        '同一query、同一模型初始化seed配对；正负样本全部保留，任意首错之后不继续计入。',
        '共同前缀：自然生成token前缀完全相同，比较下一token是否合法。初始位置：第一条记录第一个候选，此前没有任何搜索动作；断言两模型输入前缀完全相同。',
        '同状态：真实stack、visited集合、已输出候选集合均相同，每状态每query只留首次机会；不同前缀的同状态比较仍受上下文差异影响。共同自然前缀在两模型分叉后不再有支持，属于选择后的局部比较，不能外推到整条轨迹。','',
        '|层|图|纠错率|共同前缀n|base错误|纠错错误|初始n|初始base错|初始纠错错|同状态n|base错|纠错错|不同前缀同状态n|base错|纠错错|','|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for d in [6,9]:
        for task in ['main','deep','hard','n32','n64']:
            for rate in [.3,.6]:
                gs=[g for g in groups if (g['layers'],g['task'],g['rate'])==(d,task,rate)]
                values=[]
                for field in ['common_prefix','initial','same_state','same_state_different_prefix']:
                    values.extend(str(sum(g[field].get(k,0) for g in gs)) for k in ['n','base_errors','correction_errors'])
                lines.append(f'|{d}|{task}|{rate:.0%}|'+ '|'.join(values)+'|')
    lines+=['','结论边界：相同输入下错误率降低，可以排除此前搜索顺序变化作为该部分差异的原因；但不能区分attention路由、消息表征、visited过滤和下游判读，不能单独证明抗attention混杂增强。完整逐seed、正负分组、首个分歧类型保留在summary.json。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
