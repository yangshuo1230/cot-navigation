"""Four independent grammatical-boundary state probes; reuse frozen v2 traces.

Run: python -m cot_navigation.analysis.reachability.dfs_probe.separator_run
No navigation training or fresh trajectory generation is performed.
"""
from __future__ import annotations
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
os.environ.setdefault('WANDB_MODE','disabled')
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from cot_navigation.analysis.reachability.common import AnalysisModel, write_json
from cot_navigation.analysis.reachability.dfs_probe.extract import prepare, extract_table, save_table, load_table
from cot_navigation.analysis.reachability.dfs_probe.metrics import jsonable
from cot_navigation.analysis.reachability.dfs_probe.run import ROOT, identify, audit_splits, _type_info
from cot_navigation.analysis.reachability.dfs_probe.sample import prompt_row
from cot_navigation.analysis.reachability.dfs_probe.train import (
    iter_specs, fit_tasks, transfer_tasks, comparisons, record_key, score_rows,
)
from cot_navigation.analysis.reachability.dfs_probe.provenance import source_hashes
from cot_navigation.data.reachability.dataset import ContextStore

CODE='dfs_separator_state_v1'
SITES=('bar1','bar2','bar3','semicolon')
SITE_LABELS=('栈后 |','visited 后 |','候选后 |','记录结束 ;')
SOURCE=ROOT/'studies/incontext_dfs_probe_20261104_v2'
DEFAULT=ROOT/'studies/incontext_dfs_separator_probes_20261105'


def read(path):return json.loads(path.read_text())


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def paired_boundaries(table,tasks,pred_dir):
    """Score all four independently fitted probes on identical query-records.

    Primary populations retain every defined label. This extra comparison
    prevents action-censoring/label-availability differences masquerading as
    differences between boundaries.
    """
    specs=list(iter_specs(SITES));out={}
    for source in ('true','printed'):
        targets=('stack','top','visited','succ','unsucc','prev_op','prev_arg')
        if source=='printed':targets+=('candidates',)
        for target in targets:
            entries=[]
            for site in SITES:
                name=f'{source}/{site}/{target}';spec=next(s for s in specs if s['name']==name)
                if tasks[name]['status']!='ok':break
                with np.load(pred_dir/(name.replace('/','__')+'.npz')) as p:
                    idx=p['idx'];pred=p['pred']
                keys=record_key(table['query'][idx],table['record'][idx])
                assert len(keys)==len(np.unique(keys))
                entries.append((site,spec,idx,pred,keys))
            if len(entries)!=4:
                out[f'{source}/{target}']={'status':'missing'};continue
            common=set(entries[0][-1].tolist())
            for e in entries[1:]:common.intersection_update(e[-1].tolist())
            scores={}
            for site,spec,idx,pred,keys in entries:
                take=np.isin(keys,list(common));rr=idx[take]
                scores[site]=[score_rows(spec,table,rr,pred[take,l],256,detail=False) for l in range(7)]
            out[f'{source}/{target}']={'status':'ok','records':len(common),'sites':scores}
    return out


def report(out):
    config=read(out/'config.json');results={}
    for s in config['settings']:
        p=out/'metrics'/(s['name']+'.json')
        if p.exists():results[s['name']]=read(p)
    rows=[]
    for setting,d in results.items():
        for name,t in d['tasks'].items():
            if t['status']!='ok':continue
            for l,layer in enumerate(t['layers']):
                m=layer['primary_0.5'];metric='accuracy' if t['kind']=='class' else 'f1'
                row={'setting':setting,'task':name,'layer':layer['layer'],'metric':metric,
                    'score':m.get(metric),'threshold':.5 if t['kind']=='set' else None,
                    'validation_threshold':layer['calibrated_threshold'],
                    'calibrated_score':(layer.get('primary_calibrated') or {}).get(metric)}
                for key in ['n','n_rows','n_queries','tp','tn','fp','fn','precision','recall','f1','specificity','balanced_accuracy','exact_set_accuracy','macro_query_f1','macro_query_accuracy','empty_rows','nonempty_rows','nonempty_f1']:
                    row[key]=m.get(key)
                for control in ['shuffle','token_position']:
                    cc=t.get(control,{}).get('layers',[])
                    row[control]=(cc[l if control=='shuffle' else 0]['primary_0.5'].get(metric) if cc else None)
                rows.append(row)
    if rows:
        with (out/'primary_layers.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# 四个分隔符的独立线性状态探针','',
        f'已完成 {len(results)}/{len(config["settings"])} 个图设置；模型、自然轨迹和图级划分复用 v2。',
        '四个位置分别为：栈后 |、visited 后 |、候选后 |、记录结束 ;。同一位置跨记录共享权重；位置之间、层之间不共享权重。',
        '同一查询随机选择至多8条结构完整记录，四个边界成组抽样，包含空字段和语义错误记录。非法动作后的真实状态删失；主表使用所有定义标签，paired_boundary_records 额外限定四位置相同的查询-记录。',
        '标签保持动作前状态，; 处不改成动作后状态。打印目标是完整记录的实际字段，可能在较早边界尚未出现。printed_unsucc 从打印栈/visited和图推导，实际打印候选集合另见 printed/*/candidates。',
        '主阈值0.5；验证阈值补充报告，不在测试上重选。embedding、打乱训练标签及token/位置对照全部保留。外测只迁移冻结N100探针。',
        '', '## N100 第六层（完整逐层结果见 primary_layers.csv）','',
        '|状态来源/目标|指标|栈后|visited后|候选后|记录末尾|','|---|---|---:|---:|---:|---:|']
    if 'n100' in results:
        tasks=results['n100']['tasks']
        for source in ['true','printed']:
            targets=['stack','top','visited','succ','unsucc','prev_op','prev_arg']+(['candidates'] if source=='printed' else [])
            for target in targets:
                tt=[tasks[f'{source}/{site}/{target}'] for site in SITES];metric='accuracy' if tt[0].get('kind')=='class' else 'f1'
                vals=[t['layers'][6]['primary_0.5'].get(metric) if t['status']=='ok' else None for t in tt]
                lines.append(f'|{source}/{target}|{metric}|'+ '|'.join('N/A' if v is None else f'{v:.2%}' for v in vals)+'|')
    lines+=['','这些是状态探针指标，不是导航最终回答准确率；本实验不重新评估或生成导航答案。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(out/'status.json',{'code':CODE,'complete':len(results)==len(config['settings']),'completed':list(results),'expected':[s['name'] for s in config['settings']]})


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DEFAULT)
    p.add_argument('--names',nargs='*');p.add_argument('--report',action='store_true');args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.report:report(out);return
    os.chdir(ROOT);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.18)
    torch.backends.cuda.matmul.allow_tf32=True;torch.set_float32_matmul_precision('high')
    base=read(SOURCE/'config.json');cfg={**base,'code':CODE,'output':str(out.relative_to(ROOT) if out.is_relative_to(ROOT) else out),
        'source':str(SOURCE.relative_to(ROOT)),'sites':dict(zip(SITES,SITE_LABELS)),
        'sample':{'cap_records':8,'seed':base['seed'],'matched_four_boundaries':True}}
    # N100 first supplies the common reference and later frozen OOD probes.
    order=['n100','n16','n24','n32','n36','n64','deep','wide','larger']
    cfg['settings']=sorted(base['settings'],key=lambda s:order.index(s['name']))
    cfg['sources_sha256']=source_hashes()
    if (out/'config.json').exists():assert read(out/'config.json')==cfg,'configuration/code changed; do not mix cached results'
    else:write_json(out/'config.json',cfg)
    am=AnalysisModel({'run':base['run'],'checkpoint_name':base['checkpoint_name'],'checkpoint_step':200000},ROOT,device='cuda:0')
    identity=identify(am,base);identity.update(code=CODE,source=str(SOURCE),site_definitions=cfg['sites'])
    assert identity['sha256']==read(SOURCE/'identity.json')['sha256']
    write_json(out/'identity.json',identity);write_json(out/'splits.json',audit_splits(am,base['settings']))
    specs=list(iter_specs(SITES));assert len(specs)==60
    for setting in cfg['settings']:
        name=setting['name']
        if args.names and name not in args.names:continue
        print('=== SEPARATOR',name,'===',flush=True)
        dest=out/'metrics'/f'{name}.json'
        if dest.exists():assert read(dest)['code']==CODE;continue
        source_path=SOURCE/'trajectories'/f'{name}.jsonl';meta=read(source_path.with_suffix('.meta.json'))
        assert meta['complete'] and meta['checkpoint_sha256']==am.checkpoint['sha256']
        chosen=read(SOURCE/'selected'/f'{name}.json');assert chosen['indices']==meta['indices']
        rows=[json.loads(line) for line in source_path.read_text().splitlines() if line]
        assert {(r['split'],r['index']) for r in rows}=={(s,q) for s,ids in chosen['indices'].items() for q in ids}
        feature_dir=out/'features'/name
        signature={'code':CODE,'source_sha256':sha(source_path),'checkpoint':am.checkpoint['sha256'],'cap_records':8,'seed':base['seed']}
        ready=(feature_dir/'x.npy').exists() and (feature_dir/'signature.json').exists() and read(feature_dir/'signature.json')==signature
        if not ready:
            store=ContextStore(ROOT/setting['root'])
            for r in rows:assert r['tokens'][:r['prompt_len']]==prompt_row(store,am.tok,r['index'],r['split'])['prompt']
            prepared,audit,cases=prepare(store,am.tok,rows,seed=base['seed'],cap_field=8,cap_shared=0,position_mode='separators')
            write_json(out/'audit'/f'{name}.json',{'signature':signature,'counts':audit,'cases':jsonable(cases)})
            x,table=extract_table(am.model,prepared,am.tok.pad,256,base['generation']['extract_batch'])
            assert x is not None
            save_table(feature_dir,x,table,compressed=True);write_json(feature_dir/'signature.json',signature)
            del prepared,store;gc.collect()
        else:x,table=load_table(feature_dir)
        counts={SITES[i]:int((table['separator_site']==i).sum()) for i in range(4)}
        assert len(set(counts.values()))==1
        write_json(out/'selected'/f'{name}.json',chosen)
        probe=base['probe'];pred_dir=out/'preds'/name
        kwargs=dict(n_nodes=256,vocab=len(am.tok),type_info=_type_info(am.tok),specs=specs)
        if setting['role']=='ordinary':
            tasks=fit_tasks(table,x,**kwargs,seed=base['seed'],steps=probe['steps'],batch_size=probe['batch_size'],
                history_every=probe['history_every'],grid=[i/20 for i in range(1,20)],task_dir=out/'tasks'/name,
                weight_dir=out/'weights'/name,pred_dir=pred_dir)
            compare=comparisons(table,tasks,pred_dir,256,site_names=SITES)
            paired=paired_boundaries(table,tasks,pred_dir)
        else:
            tasks=transfer_tasks(table,x,**kwargs,source_nodes=256,source_tasks=read(out/'metrics/n100.json')['tasks'],source_weights=out/'weights/n100')
            compare={};paired={}
        payload={'code':CODE,'setting':setting,'identity':identity,'signature':signature,'tasks':tasks,
            'counts_by_site':counts,'probe':probe,'true_printed_comparisons':compare,'paired_boundary_records':paired,
            'split_labels':chosen['labels'],'node_outputs':256,'transfer':setting['role']=='external'}
        write_json(dest,jsonable(payload));report(out)
        del x,table;gc.collect();torch.cuda.empty_cache()
        (feature_dir/'x.npy').unlink()
        for path in pred_dir.glob('*.npz'):path.unlink()
        print('SEPARATOR COMPLETE',name,flush=True)
    report(out)


if __name__=='__main__':main()
