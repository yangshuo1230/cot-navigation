"""Compare train-only corruption plans, corrected rows and both supervision masks."""
import argparse
import dataclasses
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from compare_training import digest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('legacy',type=Path);p.add_argument('result',type=Path);p.add_argument('--worker',choices=['legacy','candidate'])
    a=p.parse_args();old=a.legacy.resolve();new=Path(__file__).resolve().parents[1]
    if not a.worker:
        with tempfile.TemporaryDirectory() as tmp:
            reports=[]
            for mode,root in [('legacy',old),('candidate',new)]:
                out=Path(tmp)/mode
                out.mkdir()
                target=out/'rows.json'
                subprocess.run([sys.executable,__file__,str(old),str(target),'--worker',mode],cwd=out,check=True,
                               env=dict(os.environ,PYTHONPATH=str(root/'src'),CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))
                reports.append(json.loads(target.read_text()))
            assert reports[0]==reports[1]
            a.result.write_text(json.dumps(reports[1],indent=2)+'\n')
        return
    from cot_navigation.config import load_config
    from cot_navigation.protocols.tokenizer import Tokenizer
    prefix='cot_navigation.data'+('.reachability' if a.worker=='candidate' else '')
    def part(name):return importlib.import_module(prefix+'.'+name)
    variants=part('scale_prepared');errors=part('mistakes')
    cfg=load_config([old/'configs/experiments/smoke_context.yaml'])
    cfg.data.root=str(Path.cwd()/'data');cfg.data.workers=1
    cfg.data.splits.train,cfg.data.splits.val,cfg.data.splits.test=24,12,12
    cfg.model.max_seq_len=512
    cfg.protocol.trajectory_variants=2;cfg.protocol.cot_margin=8;cfg.protocol.enable_mistake=True
    cfg.protocol.mistake_cache_root=str(Path.cwd()/'catalog')
    tok=Tokenizer.from_config(cfg)
    part('generate').generate_context(cfg.data)
    store=part('dataset').ContextStore(cfg.data.root)
    report={}
    for name in ('dfs_state','bfs_state'):
        cfg.protocol.name=name
        variants.prepare_variants(store,cfg,tok,name)
        rows=variants.ScalePreparedRows(store,cfg,tok)
        path=errors.prepare_catalog(store,rows,cfg,tok)
        catalog=errors.CorrectionCatalog(store,rows,cfg,tok)
        rendered=[]
        for i in store.indices('train'):
            for v in range(rows.variants(i)):
                clean=rows.row(int(i),v)
                for f in range(2):
                    plan=catalog.plan(i,v,f)
                    masked,all_tokens=[errors.apply_plan(clean,plan,tok,cfg,mask_errors=flag) for flag in [True,False]]
                    assert masked.tokens==all_tokens.tokens and masked.trace_indices!=all_tokens.trace_indices
                    rendered.append([dataclasses.asdict(masked),all_tokens.trace_indices])
        held=0
        for split in ('val','test'):
            for i in store.indices(split):
                for v in range(rows.variants(i)):
                    for f in range(2):
                        try:catalog.plan(i,v,f)
                        except ValueError:held+=1
                        else:raise AssertionError('held-out row available for training')
        receipt=json.loads(path.with_suffix('.json').read_text())
        report[name]=dict(train_plans=len(rendered),held_out_refusals=held,
                          plans=digest(catalog.plans),rows=digest(rendered),edit_counts=receipt['edit_counts'],identity=receipt['identity'])
    a.result.write_text(json.dumps(report))
if __name__=='__main__':
    main()
