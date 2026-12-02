"""Summarize the matched full-test FP32 census without final-answer metrics."""
from pathlib import Path
from collections import Counter
import json,gzip
R=Path(__file__).resolve().parent
D=json.loads((R/'summary.json').read_text(encoding='utf-8'));C=D['cohorts']
assert len(C)==72 and len({(c['model'],c['step'],c['nodes']) for c in C})==72
cats=['candidate_early_stop','candidate_visited_leak','candidate_unrelated','candidate_duplicate']
def aggregate(cc,label='all'):
    k=Counter();stage=Counter();phase=Counter();remaining=Counter();out=dict(n=0,errors=0,clean_complete=0,clean_incomplete=0,early_opportunities=0)
    for c in cc:
        s=next(s for s in c['slices'] if s['label']==label)
        out['n']+=s['n'];out['errors']+=s['first_errors'];out['clean_complete']+=s['complete_clean'];out['clean_incomplete']+=s['incomplete_clean'];k.update(s['categories']);stage.update(s['stage']);remaining.update(s['candidate_remaining'])
        for r in c['risks']:
            if r['label']!=label:continue
            if r['axis']=='remaining' and r['key']!='0':out['early_opportunities']+=r['n']
            if r['axis']=='phase':phase[r['key']]+=r['errors']
    for a,key in zip(['early','leak','unrelated','duplicate'],cats):out[a]=k[key]
    out.update(stack=stage['stack'],visited=stage['visited'],other=out['errors']-sum(k[x] for x in cats)-stage['stack']-stage['visited'],candidate_errors=stage['candidates'],categories=dict(k),stage=dict(stage),phase=dict(phase),remaining=dict(remaining))
    assert sum(out[x] for x in ['early','leak','unrelated','duplicate','stack','visited','other'])==out['errors']
    assert out['n']==out['errors']+out['clean_complete']+out['clean_incomplete']
    return out
def choose(n,d,s):return [c for c in C if c['nodes']==n and c['depth']==d and c['step']==s]
pct=lambda n,d:f'{100*n/d:.2f}%' if d else 'N/A'
rows=[]
for n in [16,24,100]:
    for depth in [3,6,9,12]:
        for step in [200000,400000,1000000]:
            cc=choose(n,depth,step);assert len(cc)==2
            assert len({c['population_sha256'] for c in cc})==1
            a=aggregate(cc);rows.append(dict(nodes=n,depth=depth,step=step,**a))
for n in [16,24,100]:assert len({c['population_sha256'] for c in C if c['nodes']==n})==1
checks=[];detail=[]
for c in C:
    path=R/f"{c['model']}_{c['step']}_N{c['nodes']}.json.gz"
    if path.exists():
        raw=json.load(gzip.open(path,'rt',encoding='utf-8'));rr=raw['rows'];assert len(rr)==512 and Counter(r['label'] for r in rr)=={0:256,1:256}
        assert sum(bool(r['first_error']) for r in rr)==c['slices'][0]['first_errors']
        for r in rr:
            e=r['first_error']
            if e:
                assert e['actual'] not in e['expected'] and e['p']==len(r['prompt'])+len(r['trace'])-1
                if e['stage']=='candidates':assert e['remaining']==e['initial_candidates']-e['printed_candidates']
            assert bool(e)+int(r['complete'])+int(r['budget'])==1
        reached=sum(r['complete'] or r['budget'] or r['first_error']['record']>0 or r['first_error']['stage'] in ['candidates','action','argument','semicolon'] for r in rr)
        checks.append(dict(model=c['model'],step=c['step'],nodes=c['nodes'],queries=512,candidate_field_reached=reached,initial_stack_errors=sum(bool(r['first_error']) and r['first_error']['phase']=='stack_init_ROOT' for r in rr)))
        detail.append(dict(model=c['model'],step=c['step'],nodes=c['nodes'],rows=[{k:v for k,v in r.items() if k not in ['prompt','trace']} for r in rr]))
    assert all(not f['argmax_mismatches'] for f in c['full_prefix_checks'])
(R/'aggregates.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# 同一N16/N24/N100 test512：200k、400k、1M首错类型','',
'72组全部统一FP32重新生成：3/6/9/12层×seed0/1×200k/400k/1M×N16/N24/N100。每规模完整512条test（正负各256），相同规模的query及prompt在所有checkpoint/model之间完全相同。三个规模使用不同图，不跨规模冒充同状态。',
'','所有生成都使用无约束greedy argmax、FP32参数及KV cache、TF32关闭、4096总长度；在首个非法采样token后或完整FOUND/EXHAUST记录后停止。不注入正确token、不强制STOP、不进行候选约束，不评价最终YES/NO。此前原生BF16缓存结果不混入本报告。',
'','首错比例和局部风险不同：类型占比的分母是首错总数；每query首错率的分母是全部query；候选提前结束局部率的分母是首错前仍有合法候选的预测机会。自然前缀、删失和可达状态仍会随模型变化，局部率不是同隐藏状态的因果效应。',
'','200k已训练到N16、400k到N32、1M到N100。因此N24在200k以及N100在200k/400k属于当时未见的更大规模。相同N100比较有效，但反映了更多训练与新规模课程的共同作用，不能把二者分离。',
'','## 按规模和层数比较','',
'下表合并两个seed，每行分母1024模型×query；不是1024条独立query。候选泄漏仅指已访问的真实后继；无关节点为图外或非后继；stack/visited列是其自身字段错误，与候选过滤错误不同。']
for n in [16,24,100]:
    lines += ['',f'### N{n}','',
    '|层数|步数|首错 /1024|候选提前结束|候选泄漏|无关节点|候选重复|stack|visited|其他|提前结束局部率|',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['nodes']!=n:continue
        lines.append(f"|{r['depth']}|{r['step']//1000}k|{r['errors']} ({pct(r['errors'],r['n'])})|"+'|'.join(str(r[k]) for k in ['early','leak','unrelated','duplicate','stack','visited','other'])+'|'+f"{r['early']}/{r['early_opportunities']} ({pct(r['early'],r['early_opportunities'])})|")
lines += ['','## 各seed与正负标签完整计数','',
'每个模型/all行分母512，正类、负类各256。',
'','|模型|规模|步数|标签|首错 / query|提前结束|泄漏|无关|重复|stack|visited|其他|无错但预算耗尽|',
'|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for c in C:
    for y in ['all','0','1']:
        a=aggregate([c],y)
        lines.append(f"|{c['model']}|{c['nodes']}|{c['step']//1000}k|{y}|{a['errors']}/{a['n']}|"+'|'.join(str(a[k]) for k in ['early','leak','unrelated','duplicate','stack','visited','other','clean_incomplete'])+'|')
lines += ['','## 候选字段的可见性','',
'早期checkpoint在大图上可能尚未进入候选字段就出错。其“候选提前结束首错少”不能解释为候选停止判断更准确。coverage.json列出各组进入候选字段的query数和第一条stack初始化错误数；summary.json另保留各phase和剩余候选数的首错与机会数。',
'','## 验证','',
'checkpoint真实step和SHA256绑定保存；每规模标签均经图可达性验证；在线停止检查与离线逐token重放逐query一致；完整合法记录经独立whole-record validator验证；每组固定正负两个query及最长前缀（去重后2–3个）做完整前向逐token argmax核对，全部匹配。72组均保留对应验证记录。',
'','初始checkpoint的N100失败与1M候选失败是不同阶段的瓶颈；要判断attention混合是否是原因，需要按错误阶段另做probe/干预，本轮不据错误类型直接推定错因。']
(R/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
(R/'coverage.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
with gzip.open(R/'per_query.json.gz','wt',encoding='utf-8') as f:json.dump(detail,f,ensure_ascii=False)
(R/'validation.json').write_text(json.dumps(dict(passed=True,cohorts=72,trajectories=36864,complete_raw_cohorts_checked=len(checks),same_population_per_scale=True,fp32_rerun_all_steps=True,all_full_forward_argmax_match=True,full_forward_queries=sum(len(c['full_prefix_checks']) for c in C)),indent=2),encoding='utf-8')
if (R/'COMPLETE.json').exists():
    complete=json.loads((R/'COMPLETE.json').read_text(encoding='utf-8'))
    complete.pop('full_forward_checks_per_cohort',None)
    complete['full_forward_checks']=sum(len(c['full_prefix_checks']) for c in C)
    complete['minimum_full_forward_checks_per_cohort']=min(len(c['full_prefix_checks']) for c in C)
    (R/'COMPLETE.json').write_text(json.dumps(complete,indent=2),encoding='utf-8')
print(json.dumps(rows,ensure_ascii=False))
