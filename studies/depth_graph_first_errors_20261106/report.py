"""Validate completed cross-graph cohorts and export full first-error tables."""
from pathlib import Path
from collections import Counter
import json,gzip,csv,hashlib
R=Path(__file__).resolve().parent
plan=json.loads((R/'plan.json').read_text(encoding='utf-8'))
D=json.loads((R/'summary.json').read_text(encoding='utf-8'));C=D['cohorts']
assert len(C)==len(plan['models'])*len(plan['worlds'])
conditions={(m['train_family'],m['model'],m['step']) for m in plan['models']}
assert len(conditions)==len(plan['models'])
worlds={(w['test_family'],w['nodes']):w for w in plan['worlds']}
assert {(c['train_family'],c['model'],c['step'],c['test_family'],c['nodes']) for c in C}=={(*m,f,n) for m in conditions for f,n in worlds}
binding_check=json.loads((R/'bindings_validation.json').read_text(encoding='utf-8'))
assert binding_check['passed']
bindings={(m['train_family'],m['model'],m['step']):m for m in binding_check['models']}
coarse=['early','leak','unrelated','duplicate','stack','visited','other']
fine=['candidate_early_stop','candidate_visited_leak','candidate_unrelated','candidate_duplicate','candidate_other','stack','visited','action','argument','semicolon']
exports=[];cohort_rows=[];checks=[];signatures={};compact=[];budget_diagnostics=[];detailed_types=[]
for c in C:
    world=worlds[(c['test_family'],c['nodes'])];assert c['population_sha256']==world['population_sha256']
    assert c['checkpoint_sha256']==bindings[(c['train_family'],c['model'],c['step'])]['sha256']
    assert c['precision']=='FP32' and all(not f['argmax_mismatches'] for f in c['full_prefix_checks'])
    raw=json.load(gzip.open(c['result_source'],'rt',encoding='utf-8'));rr=raw['rows'];assert len(rr)==512 and Counter(r['label'] for r in rr)=={0:256,1:256}
    assert hashlib.sha256(json.dumps([(r['index'],r['label'],r['prompt']) for r in rr]).encode()).hexdigest()==world['population_sha256']
    sig=sorted((r['index'],r['label']) for r in rr);key=(c['test_family'],c['nodes'])
    if key in signatures:assert sig==signatures[key]
    else:signatures[key]=sig
    assert sum(bool(r['first_error']) for r in rr)==c['slices'][0]['first_errors']
    for r in rr:
        e=r['first_error'];assert int(bool(e))+int(r['complete'])+int(r['budget'])==1
        if e:assert e['actual'] not in e['expected'] and e['p']==len(r['prompt'])+len(r.get('trace',r.get('trace_tokens',[])))-1
    for y in ['all','0','1']:
        errors=[r['first_error'] for r in rr if r['first_error'] and (y=='all' or str(r['label'])==y)]
        kinds=Counter((e['stage'],e['phase'],e['kind'],str(e['remaining']) if e['remaining']<5 else '5+') for e in errors)
        for (stage,phase,kind,remaining),count in kinds.items():
            detailed_types.append(dict(train_family=c['train_family'],test_family=c['test_family'],model=c['model'],depth=c['depth'],seed=c['seed'],step=c['step'],nodes=c['nodes'],label=y,stage=stage,phase=phase,kind=kind,remaining=remaining,count=count))
    if c['nodes']>100:
        for fits in [True,False]:
            for y in ['all','0','1']:
                subset=[r for r in rr if r['reference_fits']==fits and (y=='all' or str(r['label'])==y)]
                budget_diagnostics.append(dict(train_family=c['train_family'],test_family=c['test_family'],model=c['model'],step=c['step'],nodes=c['nodes'],label=y,reference_fits=fits,n=len(subset),first_errors=sum(bool(r['first_error']) for r in subset),clean_complete=sum(r['complete'] for r in subset),clean_budget=sum(r['budget'] for r in subset)))
    for s in c['slices']:
        types=Counter()
        for k,v in s['categories'].items():
            k=k if k.startswith('candidate_') else k.split('_',1)[0];assert k in fine,k;types[k]+=v
        assert sum(types.values())==s['first_errors']
        counts=dict(early=types['candidate_early_stop'],leak=types['candidate_visited_leak'],unrelated=types['candidate_unrelated'],duplicate=types['candidate_duplicate'],stack=types['stack'],visited=types['visited'],other=types['candidate_other']+types['action']+types['argument']+types['semicolon'])
        base={k:c[k] for k in ['train_family','test_family','model','depth','seed','step','nodes']}
        cohort_rows.append(dict(**base,label=s['label'],queries=s['n'],errors=s['first_errors'],budget=s['incomplete_clean'],clean=s['complete_clean'],**counts))
        for k in fine:exports.append(dict(**base,label=s['label'],type=k,count=types[k],queries=s['n'],first_errors=s['first_errors'],budget=s['incomplete_clean'],share_of_first_errors=types[k]/s['first_errors'] if s['first_errors'] else None,incidence_per_query=types[k]/s['n']))
    checks.append(dict(train_family=c['train_family'],model=c['model'],step=c['step'],test_family=c['test_family'],nodes=c['nodes'],source_reused=c['source_reused'],full_forward_queries=len(c['full_prefix_checks'])))
    compact.append({**{k:c[k] for k in ['train_family','test_family','model','depth','seed','step','nodes','checkpoint','checkpoint_sha256','population_sha256','precision','slices']},'risks':[r for r in c['risks'] if r['axis'] in ['phase','stage','remaining']]})
for name,rows in [('distributions',exports),('counts',cohort_rows),('budget_diagnostics',budget_diagnostics),('detailed_types',detailed_types)]:
    with (R/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
changes=[]
series={}
for row in cohort_rows:
    key=(row['train_family'],row['model'],row['test_family'],row['nodes'],row['label'])
    series.setdefault(key,[]).append(row)
for (train,model,test,n,y),rr in series.items():
    rr.sort(key=lambda r:r['step'])
    for before,after in zip(rr,rr[1:]):
        assert before['queries']==after['queries']
        changes.append(dict(train_family=train,model=model,test_family=test,nodes=n,label=y,before=before['step'],after=after['step'],queries=before['queries'],**{k+'_delta':after[k]-before[k] for k in ['errors',*coarse,'budget','clean']}))
        assert changes[-1]['errors_delta']+changes[-1]['budget_delta']+changes[-1]['clean_delta']==0
with (R/'count_changes.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(changes[0]));writer.writeheader();writer.writerows(changes)
(R/'counts.json').write_text(json.dumps(cohort_rows,ensure_ascii=False),encoding='utf-8')
(R/'viewer_data.json').write_text(json.dumps(dict(cohorts=compact,worlds=plan['worlds'],scope=D['scope']),ensure_ascii=False,separators=(',',':')),encoding='utf-8')
lines=['# 所有现有DFS-state模型：跨训练来源、评测图族及长度泛化的首错','',
f"共{len(plan['models'])}个实际checkpoint、{len(plan['worlds'])}个图设置、{len(C)}组、{len(C)*512}条模型×checkpoint×query轨迹。不存在的checkpoint直接跳过，图表仅呈现实际完成的模型。",'',
'训练来源包含hard与simple；3/6/9/12层、seed0/1、200k/400k/1M，仅使用实际存在的checkpoint。每个checkpoint都评测hard/simple × N16/N24/N100/N144/N196。每个图设置固定512条query（正负各256），所有模型使用相同query和原始prompt。跨图设置不假定图或query语义配对。', '',
'hard图为multiscale_dag_v1，M=2N；simple图为layered，M=1.5N。因此图族与边数共同变化，不能将差异只归因于某一个拓扑因素。N144为12×12，N196为14×14，使用原图生成器与全新固定seed；均超过训练最大N100。', '',
'全部FP32参数与KV，TF32关闭，无约束greedy，4096总上下文。采样到第一个CoT语义错误后停止；合法FOUND/EXHAUST完成后停止。无正确token注入、无强制STOP；首错后连锁错误不重复统计。本研究不评测最终YES/NO。', '',
'比例图以该组全部首错为分母，数量图以实际首错次数为横轴；每一行对应一个模型/seed/checkpoint，分母均为512。distributions.csv同时提供占全部query的发生率。候选首错四类：提前结束、已访问真实后继泄漏、无关节点、重复；另列stack、visited及动作/参数/其他错误。', '',
'无首错但耗尽上下文的样本单列budget，不能当作合法完成，也不能混成某类语义首错。长度外推图尤其需要同时查看budget和实际first_errors；固定4096预算并不消除不同N的搜索预算约束。plan.json保存参考预算诊断计数：prompt + canonical DFS trace + 3个保留token ≤4096。参考长度依赖搜索顺序，此诊断不用于过滤主样本；分组结果另见budget_diagnostics.csv。', '',
'## 完整计数','',
'表中各类型数字为首错次数；每行512query。只列all，正负类别与完整细类保存在CSV及网页筛选器。','',
'|训练图|模型|步数|评测图|N|首错|候选提前结束|访问泄漏|无关节点|重复|stack|visited|其他|无错但预算耗尽|',
'|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in sorted([r for r in cohort_rows if r['label']=='all'],key=lambda r:(r['test_family'],r['nodes'],r['train_family'],r['depth'],r['seed'],r['step'])):
    lines.append(f"|{r['train_family']}|{r['model']}|{r['step']//1000}k|{r['test_family']}|{r['nodes']}|"+'|'.join(str(r[k]) for k in ['errors',*coarse,'budget'])+'|')
lines+=['','## 验证','',
'checkpoint真实step及SHA256逐个绑定；每个图设置的512query与prompt哈希跨模型一致；在线停止检查与离线逐token重放一致；完整合法记录用独立whole-record validator验证；每组固定正负query与最长前缀（去重后2–3条）使用完整前向逐token核对cache argmax。已验证的hard训练→hard评测N16/N24/N100结果按checkpoint与population哈希复用，其余重新生成。', '',
'训练进度同时包含课程内容变化；早期模型在大图上可能在stack初始化等步骤先失败，不能将候选提前结束少解释为停止判断准确。错误类型和attention因果归因是两回事。']
(R/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
validation=dict(passed=True,checkpoints=len(plan['models']),graph_settings=len(worlds),cohorts=len(C),trajectories=len(C)*512,query_labels_and_populations_match=True,all_sources_verified=True,all_fp32=True,all_full_forward_argmax_match=True,reused=sum(c['source_reused'] for c in C),full_forward_queries=sum(len(c['full_prefix_checks']) for c in C),checks=checks)
(R/'validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in validation.items() if k!='checks'}))
