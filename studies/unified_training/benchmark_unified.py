"""Real update throughput gate, same batch/data/seed/objective for each execution path."""
import gc
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True)
    p.add_argument('--case',type=int,choices=range(4));a=p.parse_args()
    import torch
    from cot_navigation.config import load_config
    from cot_navigation.training.trainer import Trainer
    torch.set_num_threads(2)
    out=ROOT/'outputs/dfs_clean_capacity400k_20261110'
    manifest=json.loads((out/'manifest.json').read_text())
    results=[]
    for case_index,(protocol,depth,stage) in enumerate([('dfs_state',6,1),('dfs_state',6,4),('dfs_state',12,4),('dfs_nodes',6,4)]):
        if a.case is not None and a.case != case_index:continue
        job=next(j for j in manifest['jobs'] if j['name']==f'hard/{protocol}/L{depth}/s0')
        case=dict(protocol=protocol,layers=depth,stage=stage,variants=[])
        for variant in ('baseline','fused','baseline_repeat'):
            torch._dynamo.reset();torch.cuda.empty_cache()
            cfg=load_config([job['config']]);cfg.train.persist_outputs=False;cfg.tracking.mode='disabled'
            cfg.train.compile_model_loss=variant=='fused';cfg.runtime.probe_kernels=False
            cfg.output_dir=str(out/'.benchmark_no_artifacts')
            assert not Path(cfg.output_dir).exists()
            print('START',protocol,depth,stage,variant,flush=True)
            t=None
            try:
                t=Trainer(cfg)
                if variant=='fused':
                    tokens=torch.randint(0,len(t.tok),(4,256),device=t.device)
                    am=torch.zeros_like(tokens,dtype=torch.bool);am[:,250]=True
                    tm=torch.zeros_like(am);tm[:,32:250]=True
                    wm=torch.zeros_like(am)
                    with torch.autocast('cuda',dtype=torch.bfloat16):logits=t.raw(tokens)
                    reference=t.loss_fn(logits,tokens,am,tm,wm,4,0,1.,1.)['total_loss']
                    ref_grad=torch.autograd.grad(reference,tuple(t.raw.parameters()))
                    candidate=t.model_loss_fn(tokens,am,tm,wm,4,0,1.,1.)['total_loss']
                    candidate_grad=torch.autograd.grad(candidate,tuple(t.raw.parameters()))
                    torch.testing.assert_close(candidate,reference,rtol=.003,atol=.003)
                    for x,y in zip(candidate_grad,ref_grad):
                        # BF16 fusion can change rounding; bound global relative gradient error.
                        assert (x-y).float().norm()/y.float().norm().clamp_min(1e-8)<.03
                    del candidate,reference,ref_grad,candidate_grad,logits
                t.completed=(stage-1)*100000;t.schedule.updates=t.completed
                for i in range(30):t._update(collect_metrics=False);t.completed+=1
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                start_tokens=t.tokens_seen;blocks=[]
                for block in range(5):
                    torch.cuda.synchronize();start=time.perf_counter()
                    for i in range(20):t._update(collect_metrics=False);t.completed+=1
                    torch.cuda.synchronize();blocks.append((time.perf_counter()-start)/20)
                item=dict(variant=variant,step_seconds=statistics.median(blocks),blocks=blocks,
                    tokens=t.tokens_seen-start_tokens,peak_gib=torch.cuda.max_memory_allocated()/2**30)
                print('RESULT',item,flush=True)
            except Exception as exc:
                item=dict(variant=variant,error=repr(exc));print('ERROR',item,flush=True)
            finally:
                if t is not None:t.tracker.finish()
                del t;gc.collect();torch.cuda.empty_cache()
            case['variants'].append(item)
        results.append(case)
        a.report.write_text(json.dumps(dict(phase='benchmarking',cases=results),indent=2))
    baseline_ok=all('error' not in v for c in results for v in c['variants'] if v['variant']!='fused')
    enable=baseline_ok and all(
        all('error' not in v for v in c['variants'])
        and len({v['tokens'] for v in c['variants']})==1
        and c['variants'][1]['step_seconds']<.95*min(c['variants'][0]['step_seconds'],c['variants'][2]['step_seconds'])
        for c in results)
    a.report.write_text(json.dumps(dict(phase='complete',baseline_ok=baseline_ok,enable_fused=enable,cases=results,
        rule='Require loss/gradient parity and >5% throughput gain in all four cases against both baseline timings; otherwise retain baseline.'),indent=2))

if __name__=='__main__':main()
