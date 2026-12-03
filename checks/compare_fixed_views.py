"""Verify complete fixed-world query views with the same held-out checkpoint and graph."""
import argparse
import importlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

import yaml
from compare_training import digest


def worker(mode, cfg_path, scratch):
    from cot_navigation.config import load_config
    old=mode=='legacy'
    package='cot_navigation.training' if old else 'cot_navigation.sft'
    trainer_cls=importlib.import_module(package+'.trainer').Trainer
    cfg=load_config([cfg_path])
    parent=scratch/'trained/checkpoints/latest.pt'
    if old:
        gen=importlib.import_module('cot_navigation.data.generate')
        gen.generate_parametric(cfg.data)
        model=trainer_cls(cfg)
        try:model.fit()
        finally:model.tracker.finish()
    cfg.output_dir=str(scratch/mode)
    model=trainer_cls(cfg,evaluation_checkpoint=str(parent))
    result={}
    try:
        for split,view in [('test','full'),('test','balanced'),('test','multi_hop'),('train','one_hop')]:
            ids=model.world.indices(split,view)
            distances=model.world.queries['distance'][ids]
            assert len(ids) and len(set(ids))==len(ids)
            if view=='one_hop':assert (distances==1).all()
            if view=='multi_hop':assert (distances>=2).all()
            r=model.evaluate_split(split,query_view=view,checkpoint_tag=view)
            assert r['unique_queries']==len(ids)
            for k in ('generation_wall_time','diagnostics_wall_time'):r.pop(k)
            pred=Path(cfg.output_dir)/'eval'/f'predictions_{split}_{view}.jsonl'
            rows=[json.loads(line) for line in pred.read_text().splitlines()]
            assert sorted(x['query_id'] for x in rows)==sorted(ids)
            result[split+'/'+view]=dict(n=len(ids),positive=r['overall']['positive_support'],
                                        negative=r['overall']['negative_support'],report=digest(r),rows=digest(rows))
        assert len(model.world.indices('test','one_hop'))==0
    finally:model.tracker.finish()
    (scratch/(mode+'.json')).write_text(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('legacy',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--worker',choices=('legacy','candidate'));a=p.parse_args()
    old=a.legacy.resolve()
    if a.worker:
        worker(a.worker,a.out/'cfg/train.yaml',a.out)
    else:
        with tempfile.TemporaryDirectory() as temp:
            work=Path(temp);new=Path(__file__).resolve().parents[1]
            cfg=runpy.run_path(str(old/'tests/test_train.py'))['_write_cfg'](work/'cfg',work/'trained',2,work/'data')
            conf=yaml.safe_load(cfg.read_text())
            conf['data'].update(knowledge='parametric_graph',n_nodes=32,n_edges=48,shapes={'balanced':dict(layers=8,width=4)},
                                graph_shape='balanced',graph_seed=0,n_walks=64,min_edge_coverage=2,include_one_hop_queries=True)
            conf['train'].update(stage='B',task_only=True,walk_loss_mode='none')
            conf['evaluation'].update(test_samples=10000,save_trace_tokens=True,max_new_tokens=4)
            cfg.write_text(yaml.safe_dump(conf))
            for m,root in [('legacy',old),('candidate',new)]:
                subprocess.run([sys.executable,__file__,str(old),temp,'--worker',m],cwd=work,check=True,
                               env=dict(os.environ,PYTHONPATH=str(root/'src'),CUDA_VISIBLE_DEVICES=''))
            results=[json.loads((work/(m+'.json')).read_text()) for m in ('legacy','candidate')]
            assert results[0]==results[1]
            a.out.write_text(json.dumps(results[0],indent=2)+'\n')
