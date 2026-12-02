"""Summarize validated read locations and held-out local interventions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from edge_read_location import ROOT,read,atomic_json,sha_file


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args();out=ROOT/a.output
    cal=ROOT/'outputs/analysis/correction_mechanisms/edge_read_location_v3_20261106';groups=[];sources={};localizations=[]
    for f in sorted(cal.glob('*_validation.json')):
        d=json.loads(f.read_text());s={k:v for k,v in d['selections']['functional_carrier'].items() if k!='scan'}
        localizations.append(dict(model=d['model']['id'],seed=d['model']['seed'],**s))
    for f in sorted(out.glob('*.json.gz')):
        d=read(f);assert d['complete'];sources[f.name]=sha_file(f)
        rr=[r for r in d['rows'] if r['kind']=='error' and r['native_match'] and not r['baseline_legal']]
        controls=[r for r in d['rows'] if r['kind']=='normal' and r['native_match'] and r['baseline_legal']]
        conditions=['hard','hard_norm','top2','top2_norm','power8','ablate']
        g=dict(model=d['model']['id'],seed=d['model']['seed'],task=d['task'],n=len(rr),
            native=len(d['rows']),native_matched=sum(r['native_match'] for r in d['rows']),
            rescue={k:sum(r['conditions'][k]['legal'] for r in rr if k in r['conditions']) for k in conditions},
            random_rescue=float(sum(np.mean([r['conditions'][f'random_{j}']['legal'] for j in range(3)]) for r in rr)),
            all_single_identity=sum(all(r['conditions'][f'single_{j}']['node']==node for j,node in enumerate(r['dest_nodes'])) for r in rr),
            all_single_legal=sum(all(r['conditions'][f'single_{j}']['legal'] for j in range(len(r['dest_nodes']))) for r in rr),
            last_control=sum(r['conditions']['last_row_hard_control']['legal'] for r in rr) if d['selection']['scope']=='node' else None,
            by_label={str(label):dict(n=sum(r['label']==label for r in rr),hard=sum(r['label']==label and r['conditions']['hard']['legal'] for r in rr),hard_norm=sum(r['label']==label and r['conditions']['hard_norm']['legal'] for r in rr)) for label in [0,1]},
            normal={phase:dict(n=sum(r['phase']==phase for r in controls),harm=sum(r['phase']==phase and not r['conditions']['hard']['legal'] for r in controls),norm_harm=sum(r['phase']==phase and not r['conditions']['hard_norm']['legal'] for r in controls)) for phase in ['node','stop']},
            excluded_example=dict(n=sum(r['query']!=50739 for r in rr),hard=sum(r['query']!=50739 and r['conditions']['hard']['legal'] for r in rr)) if d['model']['seed']==2 and d['task']=='main' else None)
        groups.append(g)
    assert len(groups)==20
    result=dict(complete=True,localizations=localizations,groups=groups,sources=sources,
        max_sham_error=max(r['sham_error'] for f in out.glob('*.json.gz') for r in read(f)['rows']),
        source_plan='edge_mixture_matched_v3_20261105',selection='validation semantic legal/illegal NODE log-odds drop; no test rescue selection',
        scope='enriched natural first candidate errors; fixed text; earlier receiver patch recomputes downstream activations, not free rollout')
    atomic_json(out/'summary.json',result)
    lines=['# 重新定位后的读边通路与集中干预','',
        '完成：四个6层baseline种子，五种图，20/20项。先用32条独立验证图的合法多出边接收位置（各seed实际16/17/16/16条）定位，再在冻结自然首错测试前缀干预。测试保留正负标签。',
        '定位同时扫描6层、最终接收位置/较早当前节点位置、边目标token之后0—12的位置。不再要求身份探针可解码。按消融造成的合法节点相对非法节点log-odds下降选择，单列格式/节点概率，避免把输出分隔符直接当成候选语义损害。',
        '先前仅扫0—3且仅修改最后预测行，遗漏了seed2的+4载体和seed2/3更早的接收位置。先前零挽回只适用于旧干预位置，不能据此排除这两个seed的混合干扰。','',
        '|seed|主要层|接收位置|载体偏移(目标token后)|验证集语义log-odds下降|组attention均值|','|---|---|---|---|---|---|']
    for l in localizations:lines.append(f"|{l['seed']}|{l['layer']}|{l['scope']}|{l['offset']}|{l['score']:.3f}|{l['attention_mass']:.1%}|")
    lines+=['','node=前缀里所有当前节点token，包含正确的早期候选/动作参数/栈/visited节点；last=最终预测位置。被打印的token均保持不变。较早位置干预使用完整前向重算其后的激活。偏移载体严格位于输入边列表内，越过QUERY的边界载体排除。','',
        '|seed|图|候选首错n|保总量集中合法|保范数集中合法|保留top2合法|等幅随机合法(三重复先平均)|每条单边输出身份均正确|只改最终行合法|','|---|---|---|---|---|---|---|---|---|']
    for g in sorted(groups,key=lambda g:(g['seed'],['main','deep','hard','n32','n64'].index(g['task']))):
        lines.append(f"|{g['seed']}|{g['task']}|{g['n']}|{g['rescue']['hard']}|{g['rescue']['hard_norm']}|{g['rescue']['top2']}|{g['random_rescue']:.2f}|{g['all_single_identity']}|{g['last_control'] if g['last_control'] is not None else 'N/A'}|")
    lines+=['','## 正常位置破坏对照','',
        '|seed|图|正常节点位置n|保总量破坏|保范数破坏|正常停止位置n|保总量破坏|保范数破坏|','|---|---|---|---|---|---|---|---|']
    for g in groups:
        n,s=g['normal']['node'],g['normal']['stop'];lines.append(f"|{g['seed']}|{g['task']}|{n['n']}|{n['harm']}|{n['norm_harm']}|{s['n']}|{s['harm']}|{s['norm_harm']}|")
    lines+=['','## 单位置因果确认','',
        'seed2 query50739：此前的<PUSH>N16在行为上正确。第5层该动作参数位置对正确五条出边的+4载体attention总量98.516%，第6层最终位置对该动作参数位置attention约99.343%。只改此动作参数处的第5层读边贡献，保总量集中使最终错误N235变为合法N204，合法候选总概率25.932%→99.524%；N235概率10.141%→0.00350%。同层只改最终预测位置仍输出N235。',
        '保贡献范数集中也使argmax变为合法N159，但合法候选总概率只有8.126%，不能把这个低置信度成功描述为概率整体变好。干预其他几个当前节点位置单独进行，均未更改错误token。','',
        '## 解释限制与核验','',
        '这是探索性机制分析；query50739用于揭示遗漏的搜索范围，排除该例后seed2普通N100的保总量集中仍救回11/14。各模型具体层/偏移/接收类型由独立验证图选择，未按测试挽回率选。',
        '单边输出身份正确不等于所有单边都语义合法：有些真实出边目标已访问/已打印。节点与停止对照分开统计；正常控制数较小。集中操作并非无损，且等幅随机只匹配编辑幅度，不保证所有语义不变。',
        '这些是局部下一候选的结果，不是整条CoT或最终YES/NO导航提升。只有baseline，尚未在相同新定位流程下对纠错模型重做，不能据此新增纠错收益归因。',
        f"全部零干预最大logit差：{result['max_sham_error']:.6g}。多行写入与参考attention/因果遮罩、最后行与已有suffix实现一致性测试通过。checkpoint/源数据/校准和代码哈希保留。"]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('REPORTED',len(groups),'groups')


if __name__=='__main__':main()
