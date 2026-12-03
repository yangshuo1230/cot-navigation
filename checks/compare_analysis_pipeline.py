"""Verify selection separately, then compare three real analysis stages on a nominated checkpoint."""
import argparse
from collections import Counter
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from compare_training import digest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('legacy',type=Path);p.add_argument('result',type=Path)
    p.add_argument('--worker',choices=('old','new'))
    a=p.parse_args()
    legacy=a.legacy.resolve()
    new=Path(__file__).resolve().parents[1]
    if not a.worker:
        with tempfile.TemporaryDirectory() as tmp:
            results=[]
            for mode,root in [('old',legacy),('new',new)]:
                target=Path(tmp)/(mode+'.json')
                env=dict(os.environ,PYTHONPATH=str(root/'src'),CUDA_VISIBLE_DEVICES='',WANDB_MODE='disabled',PYTHONDONTWRITEBYTECODE='1')
                subprocess.run([sys.executable,__file__,str(legacy),str(target),'--worker',mode],env=env,cwd=tmp,check=True)
                results.append(json.loads(target.read_text()))
            assert results[0]==results[1], [k for k in results[0] if results[0][k]!=results[1][k]]
            a.result.write_text(json.dumps(dict(equal=True,**results[1]),indent=2)+'\n')
        return
    prefix='cot_navigation.analysis'+('.reachability' if a.worker=='new' else '')
    def mod(name): return importlib.import_module(prefix+'.'+name)
    common=mod('common')
    tokseed=common.SEED
    torch.set_num_threads(4);torch.manual_seed(tokseed);np.random.seed(tokseed)
    selection=mod('selection').select(json.loads((legacy/'studies/mechanistic/inventory.json').read_text()))
    name='n64_dfs_nodes_300k'
    entry=dict(id=name,kind='context_graph',protocol='dfs_nodes',run='outputs/dfs_n64_short300k_20261122/hard/dfs_nodes/L6/s0/large',
               checkpoint_name='milestone_00300000.pt',checkpoint_step=300000)
    if a.worker=='old':
        am=common.AnalysisModel(entry,legacy,device='cpu')
        tr,va,te=[am.examples(split,n) for split,n in [('train',24),('val',24),('test',24)]]
        seq,rows=mod('patching').free_rollouts(am,te,max_new=24)
        science=dict(checkpoint=am.checkpoint,rollout=dict(n=len(te),accuracy=float(np.mean([r['correct'] for r in rows])),
                     limits=sum(r['limit'] for r in rows),mean_generated_tokens=float(np.mean([r['tokens'] for r in rows])),by_query=rows),
                     attention=dict(reference=mod('attention').collect_attention(am,tr[:4],te[:4]),
                                    generated=mod('attention').collect_attention(am,tr[:4],te[:4],generated_prefixes=seq)),
                     probes=mod('probes').run_probes(am,tr,va,te,seq,steps=4),
                     patching=mod('patching').run_patching(am,te,seq,max_cases=4,max_new=24,original_predictions={r['query']:r['pred'] for r in rows}))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            (output/'selection.json').write_text(json.dumps(dict(models=[entry])))
            argv=[sys.executable,str(new/'nav.py'),'analysis','--root',str(legacy),'--output',tmp,'--resume','--device','cpu',
                  '--train-queries','24','--val-queries','24','--test-queries','24','--attention-queries','4','--probe-steps','4',
                  '--patch-cases','4','--max-new-tokens','24']
            subprocess.run(argv,check=True)
            model_file=output/'models'/(name+'.json')
            first=json.loads(model_file.read_text())
            resumed=subprocess.run(argv,check=True,capture_output=True,text=True)
            assert 'SKIP '+name in resumed.stdout and first==json.loads(model_file.read_text())
            altered=dict(first,checkpoint={**first['checkpoint'],'sha256':'0'*64})
            model_file.write_text(json.dumps(altered))
            rejected=subprocess.run(argv,capture_output=True,text=True)
            assert rejected.returncode and 'Checkpoint changed' in rejected.stderr
            science={k:first[k] for k in ('checkpoint','rollout','attention','probes','patching')}
    ids=science['probes']['query_ids']
    assert all(not (set(ids[x]) & set(ids[y])) for x,y in [('train','val'),('val','test'),('train','test')])
    support=Counter(r['label'] for r in science['rollout']['by_query'])
    assert len(support)==2 and science['patching']['n_cases']>0 and 'answer' in science['probes']['targets']
    result=dict(archive_inventory_selection=digest(selection),selected_models=len(selection['models']),
                query_ids=ids,test_class_counts=dict(support),checkpoint=science['checkpoint'],
                stage_hashes={k:digest(v) for k,v in science.items()},probe_targets=list(science['probes']['targets']),
                patch_cases=science['patching']['n_cases'])
    a.result.write_text(json.dumps(result))

if __name__=='__main__':
    main()
