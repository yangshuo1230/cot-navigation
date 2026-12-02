"""Conditional comparisons: change one declared factor, hold remaining keys."""
from pathlib import Path
from collections import Counter,defaultdict
import json,csv
R=Path(__file__).resolve().parent
A=[r for r in json.loads((R/'counts.json').read_text(encoding='utf-8')) if r['label']=='all']
curves={};paired=[]
specs=[('graph_size',['train_family','depth','seed','step','test_family'],'nodes'),('graph_family',['train_family','depth','seed','step','nodes'],'test_family'),('depth',['train_family','seed','step','test_family','nodes'],'depth'),('training',['train_family','depth','seed','test_family','nodes'],'step')]
metrics=['errors','early','leak','unrelated','duplicate','stack','visited','other','budget','clean']
for axis,fixed,var in specs:
    buckets=defaultdict(list)
    for r in A:buckets[tuple(r[k] for k in fixed)].append(r)
    blocks=[]
    for key,rr in sorted(buckets.items()):
        if len(rr)<2:continue
        if axis=='depth' and {r['depth'] for r in rr}!={3,6,9,12}:continue
        rr.sort(key=lambda r:r[var])
        assert all(r['queries']==512 for r in rr)
        blocks.append(dict(fixed=dict(zip(fixed,key)),variable=var,points=[dict(value=r[var],queries=r['queries'],**{k:r[k] for k in metrics}) for r in rr]))
        for before,after in zip(rr,rr[1:]):
            row=dict(axis=axis,**dict(zip(fixed,key)),before=before[var],after=after[var],before_errors=before['errors'],after_errors=after['errors'],result='fewer' if after['errors']<before['errors'] else 'more' if after['errors']>before['errors'] else 'equal',**{k+'_delta':after[k]-before[k] for k in metrics})
            assert row['errors_delta']+row['budget_delta']+row['clean_delta']==0
            paired.append(row)
    curves[axis]=blocks
assert {k:len(v) for k,v in curves.items()}==dict(graph_size=70,graph_family=175,depth=80,training=130)
summaries={}
for axis in curves:
    zz=[r for r in paired if r['axis']==axis];summaries[axis]=dict(blocks=len(curves[axis]),adjacent_comparisons=len(zz),outcomes=dict(Counter(r['result'] for r in zz)))
for lo,hi in [(3,6),(6,9),(9,12)]:
    summaries[f'depth_{lo}_{hi}']=dict(Counter(r['result'] for r in paired if r['axis']=='depth' and r['before']==lo and r['after']==hi))
for lo,hi in [(200000,400000),(400000,1000000)]:
    summaries[f'training_{lo}_{hi}']=dict(Counter(r['result'] for r in paired if r['axis']=='training' and r['before']==lo and r['after']==hi))
summaries['scale_nondecreasing_blocks']=sum(all(b['errors']>=a['errors'] for a,b in zip(block['points'],block['points'][1:])) for block in curves['graph_size'])
(R/'controlled_comparisons.json').write_text(json.dumps(dict(method='Each block fixes training family and seed; graph size and graph family split into separate factors; step/depth comparisons fix evaluation family and node count; all points512 queries',curves=curves,summary=summaries),ensure_ascii=False,indent=2),encoding='utf-8')
columns=list(dict.fromkeys(k for r in paired for k in r))
with (R/'controlled_changes.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(paired)
def get(depth=9,step=1000000,test='hard',n=100):
    return next(r for r in A if (r['train_family'],r['seed'],r['depth'],r['step'],r['test_family'],r['nodes'])==('hard',0,depth,step,test,n))
lines=['# 固定变量后的三组对照','',
'所有表固定困难图训练、seed0，每个点512条query。图规模变化固定checkpoint；深度变化固定步数和评测图；训练变化固定层数和评测图。全量条件分组另保存，不把不同seed、训练图族或不同评测规模混成一条曲线。', '',
'## 一、固定9层、1M，改变评测图','',
'先固定困难图族，仅改变节点数：','','|N|总首错|候选提前结束|已访问后继|无关节点|stack+visited|预算耗尽|','|---|---:|---:|---:|---:|---:|---:|']
for n in [16,24,100,144,196]:
    r=get(n=n);lines.append(f"|{n}|{r['errors']}|{r['early']}|{r['leak']}|{r['unrelated']}|{r['stack']+r['visited']}|{r['budget']}|")
lines+=['','N100→N196，总首错184→266，提前结束81→134，已访问后继68→68，无关节点18→24。该固定模型的规模退化主要仍体现在候选字段；并非所有错误类型都随N单调增长。', '',
'再固定N100，仅改变评测图族：困难图184次首错，简单图94次；提前结束81→52，泄漏68→29，无关节点18→6。图族对照同时改变了边密度（2N vs1.5N），这是两种图设置的联合差异。', '',
'## 二、固定1M、N100困难图，仅改变层数','',
'|层数|总首错|候选提前结束|泄漏|无关节点|stack+visited|','|---|---:|---:|---:|---:|---:|']
for depth in [3,6,9,12]:
    r=get(depth=depth);lines.append(f"|{depth}|{r['errors']}|{r['early']}|{r['leak']}|{r['unrelated']}|{r['stack']+r['visited']}|")
lines+=['','6→9层，总首错194→184，无关节点42→18，但泄漏55→68；改善不是每种行为都同时改善。9→12层总首错184→228，主要伴随无关节点18→90，泄漏反而68→40。不能把总排名直接翻译为所有字段能力的排名。', '',
'## 三、固定9层、N100困难图，仅改变训练步数','',
'|步数|总首错|提前结束|泄漏|无关节点|候选重复|stack+visited|','|---|---:|---:|---:|---:|---:|---:|']
for step in [200000,400000,1000000]:
    r=get(step=step);lines.append(f"|{step}|{r['errors']}|{r['early']}|{r['leak']}|{r['unrelated']}|{r['duplicate']}|{r['stack']+r['visited']}|")
D=json.loads((R/'viewer_data.json').read_text(encoding='utf-8'))['cohorts']
lines+=['','|步数|提前结束 / 首错前合法候选预测机会|局部率|','|---|---:|---:|']
for step in [200000,400000,1000000]:
    c=next(c for c in D if (c['train_family'],c['seed'],c['depth'],c['step'],c['test_family'],c['nodes'])==('hard',0,9,step,'hard',100))
    opportunities=sum(r['n'] for r in c['risks'] if r['axis']=='remaining' and r['key']!='0' and r['label']=='all');early=get(step=step)['early']
    lines.append(f'|{step}|{early}/{opportunities}|{100*early/opportunities:.2f}%|')
lines+=['','总首错下降，但提前结束绝对数上升；同时，模型能到达的合法候选预测机会从895增至14738，局部率下降。阶段上由200k的无关节点为主，经过400k的重复候选高发，转为1M的停止/过滤问题更突出。自然前缀和删失仍变化，局部率不是同隐藏状态的因果效应。', '',
'## 全量固定条件结果','',
'- 固定checkpoint与评测图族，70条N变化曲线中65条总首错非递减；5条有局部例外。',
'- 固定checkpoint与N，175组图族对照中，简单图首错更少128组、更多2组、相等45组。',
'- 80组完整深度对照：3→6层减少55组、增加3组、相等22组；6→9层减少54组、增加17组、相等9组；9→12层增加61组、减少7组、相等12组。',
'- 固定模型与评测图，200k→400k共130组，首错减少96、增加1、相等33；400k→1M共90组，减少85、增加5。5个回退均在N16/N24。', '',
'这些是条件分组计数，不是独立样本显著性检验；相同query跨模型/步数相关。不同图设置是不同图与query总体，并非只在同一张图上改一个属性。训练步数仍与课程内容共同变化；200k/400k对N100尚属规模外推。', '',
'结果与之前两个seed合并的总体表不同之处，反映分层必要性，不应将某个seed的错误类型变化推广到另一个seed。']
(R/'CONTROLLED_ANALYSIS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(summaries))
