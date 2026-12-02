"""CPU degree/attention audit on full frozen first candidate-error population.

Do not infer degree enrichment from the intervention study, which selected degree>=2.
Controls below are one legal candidate-node position per query (reservoir sampling),
not all-token exposure and not an adjusted hazard estimate.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
from edge_mixture_study import ROOT,SOURCE,KINDS,read,candidate_sites,ContextStore,load_config,Tokenizer,sha_file,atomic_json


def group(rows):
    n=len(rows)
    return dict(n=n,multi_out=sum(r['out_degree']>=2 for r in rows),multi_in=sum(r['in_degree']>=2 for r in rows),
        degree_counts=dict(sorted(Counter(r['out_degree'] for r in rows).items())),
        remaining_counts=dict(sorted(Counter(r['remaining'] for r in rows).items())),
        in_degree_counts=dict(sorted(Counter(r['in_degree'] for r in rows).items())))


def main():
    a=argparse.ArgumentParser();a.add_argument('--output',required=True);args=a.parse_args();out=ROOT/args.output
    plan=json.loads((SOURCE/'plan.json').read_text());rows=[];summary=[];attention=[];sources={}
    mechanism=ROOT/'outputs/analysis/correction_mechanisms/edge_mixture_matched_v3_20261105'
    for m in plan['models']:
        if m['layers']!=6 or m['error_rate']!=0:continue
        tok=Tokenizer.from_config(load_config([Path(m['run'])/'resolved_config.yaml']))
        for task,t in plan['tasks'].items():
            store=ContextStore(ROOT/t['root']);path=SOURCE/'results'/f"{m['id']}__{task}.json.gz";sources[path.name]=sha_file(path)
            data=read(path);assert data['complete'];rr=[];rng=np.random.default_rng(20261106)
            for row in data['rows']:
                error,controls=candidate_sites(row,store,tok,rng)
                for site in ([error] if error else [])+[s for s in controls if s['phase']=='node']:
                    nodes=store.node_vocab_ids(site['query'],tok);indeg=np.bincount(store.arrays['edge_dst'][site['query']],minlength=len(nodes))
                    item=dict(model=m['id'],seed=m['seed'],task=task,query=site['query'],label=site['label'],kind=site['kind'],
                        error_type=site['error_type'],token=site['token'],current=site['current'],out_degree=site['degree'],
                        in_degree=int(indeg[list(nodes).index(site['current'])]),remaining=site['remaining'])
                    rr.append(item)
            error=[s for s in rr if s['kind']=='error'];normal=[s for s in rr if s['kind']=='normal']
            summary.append(dict(model=m['id'],seed=m['seed'],task=task,queries=len(data['rows']),
                first_error_types=dict(Counter(r['audit']['first']['kind'] for r in data['rows'] if r['audit']['first'])),
                candidate_errors=group(error),normal_query_reservoir=group(normal),
                by_label={str(label):dict(error=group([s for s in error if s['label']==label]),control=group([s for s in normal if s['label']==label])) for label in [0,1]}))
            rows.extend(rr)
            selected=read(mechanism/'results'/path.name)['rows']
            ar=[r for r in selected if r['own_source'] and r['native_match'] and r['kind']=='error' and not r['baseline_legal'] and r['applicable']]
            attention.append(dict(model=m['id'],seed=m['seed'],task=task,n=len(ar),layer=(ar[0]['layer']+1 if ar else None),offset=(ar[0]['offset'] if ar else None),
                mean_current_outgoing_mass=float(np.mean([r['route_mass'] for r in ar])) if ar else None,
                mean_effective_edges=float(np.mean([r['effective_edges'] for r in ar])) if ar else None,
                mean_top_edge_weight=float(np.mean([r['top_edge_weight'] for r in ar])) if ar else None,
                weak_max_edge=sum(r['top_edge_weight']<.8 for r in ar),rescue=sum(r['conditions']['hard_norm']['legal'] for r in ar),
                mean_all_edge_mass=float(np.mean([r['all_edge_mass'] for r in ar])) if ar else None))
    out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/'summary.json',dict(complete=True,source_plan_sha256=sha_file(SOURCE/'plan.json'),sources=sources,
        summary=summary,attention_enriched_subset=attention,rows=rows,
        control='one uniformly reservoir-selected legal candidate-node position per query with legal history; not token exposure/hazard',
        layer_scope='6-layer baseline, four seeds; no 7-layer checkpoints in frozen source cohort'))
    lines=['# 6层baseline：完整自然首错的图度数检查','',
        '多出边=当前真实搜索节点out-degree>=2；多入边汇合=in-degree>=2。首错只统计候选非出边/图外节点，不用预筛选的干预样本估计分布。正负标签均保留。',
        '对照是每条query在首错前的合法候选节点位置中均匀reservoir选一个，不能解释为逐token条件错误率。','',
        '|seed|图|候选首错n|多出边错误|多入边错误|正常对照n|正常多出边|正常多入边|','|---|---|---|---|---|---|---|---|']
    for s in sorted(summary,key=lambda s:(s['seed'],['main','deep','hard','n32','n64'].index(s['task']))):
        e,c=s['candidate_errors'],s['normal_query_reservoir'];lines.append(f"|{s['seed']}|{s['task']}|{e['n']}|{e['multi_out']}|{e['multi_in']}|{c['n']}|{c['multi_out']}|{c['multi_in']}|")
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(dict(summary=summary,attention=attention),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
