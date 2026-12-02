"""Report positions and candidate multiplicity without inferring attention causes."""
from pathlib import Path
import json,gzip
from collections import Counter
R=Path(__file__).resolve().parent
d=json.loads((R/'summary.json').read_text(encoding='utf-8'))
rows=json.load(gzip.open(R/'per_query.json.gz','rt',encoding='utf-8'))
pct=lambda n,k:f'{n/k:.1%}' if k else 'N/A'
models=d['models'];assert len(models)==8
lines=['# 层数 sweep：自然首错的字段与候选数量复查','',
'同一批 hard DAG N100/M200、DFS-state、3/6/9/12层各seed0/1，最终1M步checkpoint。每模型使用原有完整test512（正负各256），共4096条模型×query轨迹。只回放保存的自然生成，不重新采样、不做新前向、不使用参考前缀或废弃纠错模型。',
'','每条轨迹只统计第一个CoT语义错误；字段中候选允许任意剩余合法顺序。最终YES/NO错误不并入本报告，因此以下不是最终答案分类指标。未发现CoT错误但尚未正常终止的轨迹单列，不能当完整合法。',
'','“初始候选数”是本记录进入候选字段时的未访问后继数；“剩余候选数”还要扣掉本字段已经输出的节点。初始多候选不等于出错时仍有多个合法选择。',
'','|模型|CoT首错|候选字段 / 全部首错|初始≥2 / 候选首错|出错时剩余≥2|剩余1|剩余0（应结束）|',
'|---|---:|---:|---:|---:|---:|---:|']
for m in models:
 s=m['slices'][0];c=s['stage'].get('candidates',0)
 lines.append(f"|{m['model']['name']}|{s['first_errors']}/512|{c}/{s['first_errors']} ({pct(c,s['first_errors'])})|{s['candidate_initial_ge2']}/{c} ({pct(s['candidate_initial_ge2'],c)})|{s['candidate_remaining_ge2']}|{s['candidate_remaining_eq1']}|{s['candidate_remaining_eq0']}|")
errors=[r['first_error'] for r in rows if r['first_error']];cand=[e for e in errors if e['stage']=='candidates']
counts=dict(first_errors=len(errors),candidate_errors=len(cand),candidate_initial_ge2=sum(e['initial_candidates']>=2 for e in cand),candidate_remaining_ge2=sum(e['remaining']>=2 for e in cand),candidate_remaining_eq1=sum(e['remaining']==1 for e in cand),candidate_remaining_eq0=sum(e['remaining']==0 for e in cand),stage=dict(Counter(e['stage'] for e in errors)),kind=dict(Counter(e['kind'] for e in cand)))
assert sum([counts['candidate_remaining_ge2'],counts['candidate_remaining_eq1'],counts['candidate_remaining_eq0']])==len(cand)
lines += ['',f"合并候选字段占 {len(cand)}/{len(errors)}（{pct(len(cand),len(errors))}）；候选首错中初始多候选占 {counts['candidate_initial_ge2']}/{len(cand)}（{pct(counts['candidate_initial_ge2'],len(cand))}），真正仍剩≥2候选占 {counts['candidate_remaining_ge2']}/{len(cand)}（{pct(counts['candidate_remaining_ge2'],len(cand))}）。合并按模型×query计数；相同query跨模型、同模型内多个位置均非独立样本，不据此给出独立样本显著性。",'',
'## 错误类型','',
'|模型|图外/非后继（含应停时）|已访问后继泄漏（含应停时）|提前输出分隔符|重复（含应停时）|其他候选错误|其他字段首错|',
'|---|---:|---:|---:|---:|---:|---|']
for m in models:
 s=m['slices'][0];k=s['candidate_kind'];bad=sum(k.get(x,0) for x in ['outside_graph','non_successor','overrun_outside_graph','overrun_non_successor']);leak=k.get('visited_leak',0)+k.get('overrun_visited_leak',0);dup=k.get('duplicate',0)+k.get('overrun_duplicate',0);early=k.get('early_stop',0);other=sum(k.values())-bad-leak-dup-early
 lines.append(f"|{m['model']['name']}|{bad}|{leak}|{early}|{dup}|{other}|"+'，'.join(f'{k}:{v}' for k,v in s['stage'].items() if k!='candidates')+'|')
lines += ['','## 首token与续写','',
'|模型|候选首token（含应为空）|已有输出后的续写（含应结束）|',
'|---|---:|---:|']
for m in models:
 s=m['slices'][0];lines.append(f"|{m['model']['name']}|{s['candidate_first']}|{s['candidate_continuation']}|")
lines += ['','## 正负标签分开','',
'|模型|标签|首错|候选字段首错|其中初始≥2|其中剩余≥2|无CoT首错但未正常终止|',
'|---|---|---:|---:|---:|---:|---:|']
for m in models:
 for s in m['slices'][1:]:lines.append(f"|{m['model']['name']}|{s['label']}|{s['first_errors']}|{s['stage'].get('candidates',0)}|{s['candidate_initial_ge2']}|{s['candidate_remaining_ge2']}|{s['incomplete_without_cot_error']}|")
lines += ['','## 首错前局部风险分母','',
'下表为在尚未发生首错的自然前缀中，各候选预测位置的错误数/机会数；包含首错接收位置。首错后删失，所以不同模型到达状态不同，不可当作严格同状态因果比较。数值是token级机会，不是独立query数。',
'','|模型|剩余0|剩余1|剩余2|剩余≥3|',
'|---|---:|---:|---:|---:|']
for m in models:
 risk=[r for r in m['risks'] if r['axis']=='candidate_remaining' and r['label']=='all'];cells=[]
 for rem in ['0','1','2','3+']:
  rr=[r for r in risk if (r['key']==rem if rem!='3+' else r['key'] not in ['0','1','2'])];n=sum(r['n'] for r in rr);bad=sum(r['errors'] for r in rr);cells.append(f'{bad}/{n} ({pct(bad,n)})')
 lines.append('|'+m['model']['name']+'|'+'|'.join(cells)+'|')
lines += ['','## 判断边界','',
'首错仍高度集中在候选字段，初始多候选记录占多数；但不能收窄为“多个剩余后继混合后误读为无关token”。单候选和候选结束位置合计占很大一部分，且提前结束、已访问后继泄漏是重要类型。候选字段集中度本身不证明attention混合是因果主因。',
'','本批是原主测试分布N100/M200，不是额外的长度外推实验。没有把不同位置或更长轨迹当成超训练长度证据。',
'','checkpoint绑定和原预测文件SHA256与此前全量审计核对一致；已用原whole-record validator独立检查完整合法轨迹没有逐token首错。完整逐query结果与正负切片见per_query.json.gz、summary.json和validation.json。']
(R/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
(R/'aggregate.json').write_text(json.dumps(counts,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(counts,ensure_ascii=False))
