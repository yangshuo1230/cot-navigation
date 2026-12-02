"""Ephemeral real-trainer timing: no run records, checkpoints, W&B or evaluation.

All variants replay the same data and initial weights. Only execution grouping
and compile policy vary; the logical batch, examples and length-weighted loss
are unchanged. Reports contain timings and compact profiler summaries only.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'studies/correction_reproduction')]
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TORCHINDUCTOR_COMPILE_THREADS']:
    os.environ.setdefault(k,'2')
os.environ['WANDB_MODE']='disabled'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--layers',type=int,default=6)
    p.add_argument('--stage',type=int,default=4);p.add_argument('--steps',type=int,default=100)
    p.add_argument('--warmup',type=int,default=20);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--variants',nargs='+',default=['baseline','large_micro','padding45','large_padding45'])
    p.add_argument('--profile',action='store_true')
    a=p.parse_args();os.chdir(ROOT)
    import torch
    from cot_navigation.config import load_config
    from cot_navigation.training.checkpoint import restore_rng
    from worker import install
    install('correction')
    from cot_navigation.training.trainer import Trainer,combine_losses
    torch.set_num_threads(2)
    cfg=load_config([a.config]);cfg.model.layers=a.layers
    cfg.train.persist_outputs=False;cfg.tracking.mode='disabled';cfg.runtime.probe_kernels=False
    cfg.output_dir=str(ROOT/'outputs/.ephemeral_benchmark_must_not_exist')
    assert not Path(cfg.output_dir).exists()
    t0=time.perf_counter();t=Trainer(cfg)
    t.completed=0 if a.stage==1 else cfg.train.scale_stage_ends[a.stage-2]
    t.schedule.updates=t.completed
    state=copy.deepcopy(t._payload());setup=time.perf_counter()-t0
    result=dict(layers=a.layers,stage=a.stage,steps=a.steps,warmup=a.warmup,
        torch=torch.__version__,gpu=torch.cuda.get_device_name(),setup_seconds=setup,
        no_training_artifacts=True,variants=[])
    def save():
        a.report.parent.mkdir(parents=True,exist_ok=True)
        a.report.write_text(json.dumps(result,indent=2))
    print('SETUP_READY',round(setup,2),flush=True);save()
    base_tokens=None
    sdp_defaults={name:getattr(torch.backends.cuda,name+'_sdp_enabled')() for name in ['flash','math','mem_efficient','cudnn']}
    for variant in a.variants:
        torch._dynamo.reset()
        for name,enabled in sdp_defaults.items():getattr(torch.backends.cuda,'enable_'+name+'_sdp')(enabled)
        if variant=='cudnn':
            for name in sdp_defaults:getattr(torch.backends.cuda,'enable_'+name+'_sdp')(name=='cudnn')
        if variant=='native_norm' or 'native_norm' in a.variants:
            from native_norm_experiment import use_native
            use_native(t.raw,variant=='native_norm')
        cfg.train.max_tokens_per_microbatch=131072 if variant in ['large_micro','large_padding45'] else 65536
        cfg.train.max_padding_fraction=.45 if variant in ['padding45','large_padding45'] else .3
        cfg.model.compile_mode='reduce-overhead' if variant=='reduce_overhead' else 'default'
        t.raw.load_state_dict(state['model']);t.opt.load_state_dict(copy.deepcopy(state['optimizer']))
        t.schedule.load_state_dict(state['schedule']);t.query_sampler.load_state_dict(copy.deepcopy(state['query_sampler']))
        for name,rng in t.augmentation_rngs.items():rng.bit_generator.state=copy.deepcopy(state['augmentation_rngs'][name])
        restore_rng(state['rng']);t.completed=state['step'];t._paired_exposures=t.completed*cfg.train.effective_query_batch_size
        t.queries_seen=t.walks_seen=t.tokens_seen=0
        t.model=torch.compile(t.raw,mode=cfg.model.compile_mode,dynamic=True)
        t.loss_fn=torch.compile(combine_losses,dynamic=True,fullgraph=True)
        if hasattr(t,'_length_weight_loss_installed'):del t._length_weight_loss_installed
        def update(collect=False):
            if variant=='reduce_overhead':torch.compiler.cudagraph_mark_step_begin()
            metrics=t._update(collect_metrics=collect);t.completed+=1;t._touch_rng()
            return metrics
        print('VARIANT_START',variant,flush=True)
        warm_start=time.perf_counter()
        try:
            for _ in range(a.warmup):update()
            torch.cuda.synchronize();warm=time.perf_counter()-warm_start
            torch.cuda.reset_peak_memory_stats();start_tokens=t.tokens_seen
            samples=[];diagnostics=[]
            for block in range(5):
                torch.cuda.synchronize();begin=time.perf_counter()
                for i in range(a.steps//5):
                    m=update(collect=(block*(a.steps//5)+i+1)%100==0)
                    if 'microbatches' in m:diagnostics.append({k:m[k] for k in ['microbatches','padding_fraction','data_time']})
                torch.cuda.synchronize();samples.append((time.perf_counter()-begin)/(a.steps//5))
            import statistics
            tokens=t.tokens_seen-start_tokens
            if base_tokens is None:base_tokens=tokens
            assert tokens==base_tokens,'execution grouping changed token exposure'
            item=dict(name=variant,mean_step_s=statistics.mean(samples),median_block_step_s=statistics.median(samples),block_step_s=samples,
                warmup_compile_seconds=warm,peak_memory_gb=torch.cuda.max_memory_allocated()/2**30,
                tokens=tokens,tokens_per_s=tokens/(sum(samples)*(a.steps//5)),diagnostics=diagnostics)
            if variant=='baseline' and a.profile:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                    for _ in range(3):update()
                    torch.cuda.synchronize()
                events=prof.key_averages()
                item['cuda_profile']=[dict(name=e.key,self_us=e.self_device_time_total,calls=e.count)
                    for e in sorted(events,key=lambda x:x.self_device_time_total,reverse=True)[:18]]
                item['cpu_profile']=[dict(name=e.key,self_us=e.self_cpu_time_total,calls=e.count)
                    for e in sorted(events,key=lambda x:x.self_cpu_time_total,reverse=True)[:15]]
            print('RESULT',json.dumps(item),flush=True)
        except Exception as exc:
            item=dict(name=variant,error=repr(exc));print('VARIANT_FAILED',item,flush=True)
        result['variants'].append(item);save()
    assert not Path(cfg.output_dir).exists()
    t.tracker.finish()


if __name__=='__main__':main()
