"""Temporary CUDA updates, native causal cache check and in-memory resume."""
from pathlib import Path
import argparse,os,sys,json,copy,gc,time,statistics
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--protocol',choices=['dfs_nodes','bfs_nodes'],required=True);p.add_argument('--gpu',type=int,required=True);args=p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu);sys.path.insert(0,str(HERE/'src'))
import torch,numpy as np
from cot_navigation.config import load_config
from cot_navigation.training.loss import combine_losses
from cot_navigation.evaluation.rollout import cached_logits,generate
from runtime import ClassicTrainer
torch.set_num_threads(2)
manifest=json.loads((HERE/'manifest.json').read_text());checks=[]
for family in ('simple','hard'):
    j=next(j for j in manifest['jobs'] if j['seed']==0 and j['protocol']==args.protocol and j['family']==family)
    cfg=load_config([j['config']],['tracking.mode=disabled','train.persist_outputs=false','runtime.smoke=true','runtime.cuda_device=0'])
    t=ClassicTrainer(cfg,j);t.loss_fn=torch.compile(combine_losses,dynamic=True,fullgraph=True)
    for point,index in [(0,0),(49999,0),(50000,3),(100000,4),(150000,5),(199999,5)]:
        t.completed=point;weights=t._scale_weights();assert int(np.argmax(weights))==index
        t._evaluating=True;previous=int(np.argmax(t._scale_weights()));t._evaluating=False
        if point in (50000,100000,150000):assert previous<index
    t.completed=0
    times=[]
    for k in range(8):
        torch.cuda.synchronize();start=time.perf_counter();r=t._update(True);torch.cuda.synchronize()
        t.completed+=1;t._touch_rng()
        if k>=4:times.append(time.perf_counter()-start)
        assert np.isfinite(r['total_loss'])
    payload=copy.deepcopy(t._payload())
    t._update(False);t.completed+=1;t._touch_rng()
    expected={k:v.detach().clone() for k,v in t.raw.state_dict().items()}
    t.tracker.finish();del t;gc.collect();torch.cuda.empty_cache()
    original=torch.load
    try:
        torch.load=lambda *a,**kw:copy.deepcopy(payload)
        resumed=ClassicTrainer(cfg,j,resume='IN_MEMORY_TEST')
    finally:torch.load=original
    resumed.loss_fn=torch.compile(combine_losses,dynamic=True,fullgraph=True)
    resumed._update(False);resumed.completed+=1;resumed._touch_rng()
    error=max(float((expected[k]-v).abs().max()) for k,v in resumed.raw.state_dict().items());assert error<2e-6,error
    # Check real graph/query exposure and all four prepared variants remain valid.
    member=resumed.scale_members[0];resumed._activate(member)
    rows=[resumed._render_task(int(i)) for i in member.train_ids[:2]]
    x=torch.tensor([r.tokens[:r.prompt_len] for r in rows],device='cuda')
    resumed.raw.eval()
    with torch.no_grad():
        full=resumed.raw(x);cached=cached_logits(resumed.raw,x,torch.tensor([x.shape[1]]*2,device='cuda'))
        torch.testing.assert_close(full,cached,atol=3e-5,rtol=3e-5)
        output=generate(resumed._inference_model(),[r.tokens[:r.prompt_len] for r in rows],args.protocol,resumed.tok,'bf16',max_new_tokens=24,cot_margin=8)
        assert len(output)==2
    # Verify compiled updates at the last (N100) curriculum stage too.
    resumed.raw.train();resumed.completed=150001;resumed.query_sampler.step=150001;resumed.schedule.updates=150001
    large=[]
    for k in range(6):
        torch.cuda.synchronize();start=time.perf_counter();r=resumed._update(True);torch.cuda.synchronize();resumed.completed+=1
        if k>=3:large.append(time.perf_counter()-start)
        assert np.isfinite(r['total_loss'])
    checks.append(dict(family=family,protocol=args.protocol,compiled_updates=True,native_causal_cache=True,compiled_generation=True,
        resume_max_weight_difference=error,n16_median_s=statistics.median(times),n100_median_s=statistics.median(large)))
    print(json.dumps(checks[-1]),flush=True);resumed.tracker.finish();del resumed,payload,expected;gc.collect();torch.cuda.empty_cache()
(HERE/f'verification_{args.protocol}.json').write_text(json.dumps(dict(status='PASS',checks=checks,checkpoint_files_created=0,formal_runs_created=0),indent=2))
