"""Descriptive seed/type alignment; no new generation and no causal inference.

Final answers cover both labels. Historical complete CoT legality is available
only for positive queries; early-stopped negative prefixes cannot replace it.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/analysis/error_logit_margin/legacy6_s0123_main_all_20261104'


def main():
    sp=OUT/'summary.json'
    bp=ROOT/'outputs/analysis/correction_behavior/legacy6_s0123_supplement_20261102/native_supplement/summary.json'
    s=json.loads(sp.read_text(encoding='utf-8'));b=json.loads(bp.read_text(encoding='utf-8'))
    assert s['complete'] and b['complete']
    b=b['tasks']['main'];seed_rows=[]
    for seed in range(4):
        answer={r['group']:r for r in s['final_answers'] if r['seed']==seed and r['label']=='all'}
        logit={label:next(r for r in s['donor_balanced'] if r['label']==label and r['field']=='all')
               for label in ['all',0,1]}
        delta={label:next(r['legal_mass_delta'] for r in v['per_seed'] if r['seed']==seed) for label,v in logit.items()}
        clean=b['l6_p0']['per_seed'][str(seed)];correction=b['l6_p30']['per_seed'][str(seed)]
        assert clean['n']==correction['n']==256
        seed_rows.append(dict(seed=seed,logit_delta_all=delta['all'],logit_delta_positive=delta[1],
            logit_delta_negative=delta[0],
            answer_accuracy_delta=answer['l6_p30']['metrics']['accuracy']-answer['l6_p0']['metrics']['accuracy'],
            answer_recall_delta=answer['l6_p30']['metrics']['recall']-answer['l6_p0']['metrics']['recall'],
            answer_specificity_delta=answer['l6_p30']['metrics']['specificity']-answer['l6_p0']['metrics']['specificity'],
            positive_cot_valid_delta=correction['valid']/256-clean['valid']/256,
            native_positive_answer_delta=correction['correct']/256-clean['correct']/256,
            positive_cot_counts=dict(baseline=clean['valid'],correction=correction['valid'],n_each=256),
            note='Checkpoint/seed-level comparison across frozen evaluations, not identical rollout-level mediation'))
    types=[]
    for kind in ['candidate_out_of_graph','candidate_nonedge','candidate_omission','candidate_visited']:
        own={r['group']:r for r in s['by_error_type']['own'] if r['label']=='all' and r['kind']==kind}
        bal=next(r for r in s['by_error_type']['donor_balanced'] if r['label']=='all' and r['kind']==kind)
        types.append(dict(kind=kind,name=own['l6_p0']['name'],baseline_errors=own['l6_p0']['n'],
            correction_errors=own['l6_p30']['n'],error_count_delta=own['l6_p30']['n']-own['l6_p0']['n'],
            logit_delta=bal['legal_mass_delta'],per_seed=bal['per_seed']))
    result=dict(complete=True,seed_rows=seed_rows,types=types,
        sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [sp,bp]},
        limitation='Negative/mixed complete CoT legality unavailable. Prefixes stop after first error; cannot infer eventual repair/legality. '
                   'Only four seeds; distinct frozen generation sources may differ numerically; descriptive alignment, not mediation.')
    # Exploratory only: four observations cannot establish a reliable mechanism.
    result['exploratory_correlations']={}
    for outcome,logit in [('answer_accuracy_delta','logit_delta_all'),('positive_cot_valid_delta','logit_delta_positive')]:
        result['exploratory_correlations'][outcome]=dict(n=4,pearson=float(np.corrcoef(
            [r[logit] for r in seed_rows],[r[outcome] for r in seed_rows])[0,1]),exploratory_only=True)
    (OUT/'outcome_alignment.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    f=lambda v:f'{v*100:+.2f}'
    lines=['# 合法 token 分数与导航表现的对应关系', '',
        '同一批6层200k普通/30%纠错模型，4个配对种子，普通N100。所有变化均为纠错−普通，单位为百分点。',
        'logit指标采用同前缀配对的合法token总概率：每seed内两类donor等权，再对seed等权；不是不同模型原始logit直接相减。',
        '最终回答使用已有正负各256条/模型的完整官方评估。完整CoT合法率仅有历史正样本256条/模型，负样本/混合完整合法率缺失。',
        '这不是完全相同生成轨迹上的中介分析；各冻结评估的batch/数值路径可能不同。不能由此证明logit变化导致最终收益。', '',
        '|seed|合法概率Δ 正负合并|回答AccuracyΔ 正负合并|正类RecallΔ|负类SpecificityΔ|合法概率Δ 仅正样本|CoT合法率Δ 仅正样本|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in seed_rows:
        lines.append('|'+str(r['seed'])+'|'+'|'.join(f(r[k]) for k in ['logit_delta_all','answer_accuracy_delta',
            'answer_recall_delta','answer_specificity_delta','logit_delta_positive','positive_cot_valid_delta'])+'|')
    lines+=['','seed1构成反例：合法概率上升，最终回答表现与正样本CoT合法率下降。',
        'seed3构成另一反例：合法概率下降，但正类Recall和正样本CoT合法率提高；混合回答Accuracy不变。',
        '因此只能说部分对应，不能视为逐seed一致，也不能解释为充分或必要条件。', '',
        '|首错类型|合法概率平均Δ|首错数量 普通→纠错|数量Δ|', '|---|---:|---:|---:|']
    for r in types:lines.append(f"|{r['name']}|{f(r['logit_delta'])}|{r['baseline_errors']}→{r['correction_errors']}|{r['error_count_delta']:+d}|")
    lines+=['','遗漏类型在两个指标上同向改善，但已访问节点类型概率提高、首错数量反而增加，不能统一归因。',
        '首错数量按类型互斥划分，不是全部错误或该类型的风险条件发生率；其他类型先出错也会改变它的出现数量。', '',
        '## 最终回答完整分类指标', '',
        '|模型|TP|TN|FP|FN|Precision|Recall|F1|Specificity|Balanced accuracy|Accuracy|无效回答|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    from answer_summary import metrics
    for group in ['l6_p0','l6_p30']:
        rr=[r for r in s['final_answers'] if r['group']==group and r['label']=='all']
        counts={k:sum(r['counts'][k] for r in rr) for k in rr[0]['counts']};m=metrics(counts)
        cells=[group]+[str(counts[k]) for k in ['tp','tn','fp','fn']]
        cells += [f'{m[k]:.2%}' for k in ['precision','recall','f1','specificity','balanced_accuracy','accuracy']]
        cells += [str(counts['invalid_positive']+counts['invalid_negative'])]
        lines.append('|'+'|'.join(cells)+'|')
    lines+=['','仅4个seed，相关系数只保留作探索性诊断于JSON，不据此宣称统计显著或因果关系。']
    (OUT/'OUTCOME_ALIGNMENT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('ALIGNED four seeds; negative/mixed CoT legality explicitly unavailable')


if __name__=='__main__':main()
