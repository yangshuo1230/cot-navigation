"""Fresh DFS depth/rate grid on the all-position v2 pool; shared trainer/scheduler."""
import argparse,copy,importlib.util,json,os,sys
from pathlib import Path
P=Path(__file__).resolve().parent;ROOT=P.parents[1];BASE=P.parent/'correction_reproduction'
sys.path[:0]=[str(ROOT/'src'),str(BASE)]
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TORCHINDUCTOR_COMPILE_THREADS']:os.environ.setdefault(k,'2')
import yaml
from cot_navigation.config import load_config
from cot_navigation.experiments import scheduler
from cot_navigation.data.shards import file_sha256
from suite import Job
from trace_weight import build_policy
SOURCE=ROOT/'outputs/correction_reproduction_v1/launches/dfs_correction_repro_20261028/dfs_state/correction/s0/resolved_config.yaml'
POOL='data/natural_correction/all_positions_v2_20261102'
BUDGET=ROOT/'outputs/correction_all_positions_v2/token_matched_plan_20261102.json'


def training_schedule(percent,uniform_steps=None,stages=4):
    if uniform_steps is None:
        return json.loads(BUDGET.read_text())['schedule'][str(percent)]
    if uniform_steps<stages or uniform_steps%stages:
        raise ValueError('--uniform-steps must be positive and divisible by --curriculum-stages')
    return dict(max_steps=uniform_steps,stage_ends=[uniform_steps*i//stages for i in range(1,stages+1)])


def sources():
    paths=[Path(__file__),P/'paired_audit.py',SOURCE,BUDGET,BASE/'suite.py',BASE/'worker.py',BASE/'trace_weight.py',BASE/'trace_weight_policy.json',P.parent/'accuracy_source/run.py']
    paths+=sorted((ROOT/'src/cot_navigation').rglob('*.py'))
    return {str(p.relative_to(ROOT)):file_sha256(p) for p in paths}


def build(args):
    paired=args.pool_policy=='paired_matched'
    directory='correction_paired_natural' if paired else 'correction_all_positions_v2'
    template=yaml.safe_load(SOURCE.read_text());out=ROOT/'outputs'/directory/'launches'/args.run_name
    if (out/'STOPPED_BY_USER.json').exists():
        raise ValueError('This equal-step cohort was stopped by user; do not resume. Prepare a new token-matched run.')
    generated=ROOT/'configs/generated'/directory/args.run_name;generated.mkdir(parents=True,exist_ok=True)
    jobs=[]
    # The ordinary grid stays byte-compatible; the optional ablation only changes
    # event count / supervision, using the same public data path and scheduler.
    arms=([(0,'p0',0,False),(30,'p30_single_full',1,False),
           (30,'p30_all_full',0,False),(30,'p30_all_masked',0,True)]
          if args.supervision_ablation else [(p,f'p{p}',0,False) for p in [60,30,0]])
    if args.implicit_revisit:arms=[(0,'p0',0,False),(30,'p30_implicit',0,False)]
    for depth in args.layers:
        for percent,label,cap,masked in arms:
            for seed in args.model_seeds:
                cfg=copy.deepcopy(template);name=f'dfs_state/l{depth}_{label}/s{seed}'
                cfg['output_dir']=str(out/name);cfg['model']['layers']=depth
                cfg['protocol'].update(mistake_cache_root=POOL,mistake_rate=percent/100,mistake_seed=0)
                if paired:
                    cfg['model']['max_seq_len']=8192
                    cfg['protocol'].update(mistake_source='natural_paired',
                        mistake_cache_root='data/natural_correction/paired_natural_full_20261104',
                        paired_clean_max_seq_len=4096,paired_matched_sampling=True,paired_pool_fraction=.6)
                if args.supervision_ablation:
                    cfg['protocol'].update(paired_max_events=cap,mistake_mask_errors=masked)
                if args.implicit_revisit:
                    cfg['protocol'].update(paired_error_style='implicit_revisit',paired_max_events=0,
                        mistake_mask_errors=False,mistake_cache_root='data/natural_correction/implicit_revisit_20261107')
                schedule=training_schedule(percent,args.uniform_steps,args.curriculum_stages)
                cfg['train'].update(model_seed=seed,exposure_seed=0,max_steps=schedule['max_steps'],scale_stage_ends=schedule['stage_ends'])
                if args.curriculum_stages!=4:
                    width=len(cfg['train']['scale_roots'])
                    cfg['train']['scale_stage_weights']=cfg['train']['scale_stage_weights'][:width*args.curriculum_stages]
                notes=(f'Fresh initialization; all-position v2 error pool. Initialization seeds{args.model_seeds}; exposure/error RNG fixed0. '
                       f'Uniform {args.uniform_steps} updates, four equal curriculum stages; same length loss. p0 uses clean rows, identical vocabulary.'
                       if args.uniform_steps is not None else
                       f'Fresh initialization; all-position v2 error pool. Initialization seeds{args.model_seeds}; exposure/error RNG fixed0. Token-matched per curriculum stage to p60 200k; p0 262370, p30 226929 steps. Same length loss. p0 uses clean rows, identical vocabulary.')
                arm='matched_clean' if paired and percent==0 else 'correction'
                if paired:
                    notes='Natural-only paired pool. Exact error rates0/30/60%; ALL arms share60% pool /40% ordinary query and variant exposure. p0 is matched_clean for both rates. Init seeds0..3, exposure/error seed0; full loss,400k updates, four equal stages. Context8192, unchanged4096 clean references; mixed positive/negative final tests.'
                if args.supervision_ablation:
                    notes=(f'Natural-only matched exposure: ALL arms60% pool /40% ordinary. Actual error rate{percent}%; '
                           f'max events{cap or "all"}; wrong candidate token loss={not masked}; MISTAKE/repair supervised. '
                           f'{args.uniform_steps} updates, first{args.curriculum_stages} equal stages; init{args.model_seeds}, exposure/error seed0. '
                           'CoT length weights include masked input tokens. Final N100/deep/hard are OOD if only first3 stages trained.')
                if args.continue_from_run:
                    notes+=f' Continuation from {args.continue_from_run/name}: restore model/optimizer/samplers/RNG; retain saved cosine horizon and LR floor.'
                if args.implicit_revisit:
                    notes=(f'Fresh{args.uniform_steps} updates; implicit natural candidate errors, no MISTAKE or duplicate repair record. '
                           'Current first PUSH preserved, missing candidates recover at next return; at most one edit per current node. '
                           f'Actual corruption{percent}%; all arms share60% eligible-pool/40% ordinary coordinates; full loss; seeds{args.model_seeds}.')
                cfg['tracking'].update(mode='disabled',group=args.run_name,name=f'{args.run_name}/{name}',variant=arm,
                    tags=[args.pool_policy,f'layers{depth}',f'error{percent}',f'init{seed}'],
                    notes=notes)
                path=generated/f'l{depth}_{label}_s{seed}.yaml';text=yaml.safe_dump(cfg,sort_keys=False)
                if path.exists():assert path.read_text()==text,f'Config changed: {path}'
                else:path.write_text(text)
                load_config([path]);jobs.append(Job(name,path,[],out/name,schedule['max_steps'],arm=arm,
                    resume_from=args.continue_from_run/name/'checkpoints/latest.pt' if args.continue_from_run else None))
    return out,jobs


def audit(jobs,uniform_steps=None,stages=4,supervision_ablation=False):
    import torch
    from cot_navigation.data.dataset import ContextStore
    from cot_navigation.data.scale_prepared import ScalePreparedRows
    from cot_navigation.data.natural_mistakes import NaturalCorrectionPool,pool_path
    from cot_navigation.protocols.tokenizer import Tokenizer
    from cot_navigation.models.transformer import build_model
    from worker import weight_hash
    torch.set_num_threads(2)
    cfg=load_config([jobs[0].config]);tok=Tokenizer.from_config(cfg)
    assert json.loads((BASE/'trace_weight_policy.json').read_text())==build_policy()
    original=yaml.safe_load(SOURCE.read_text())
    allowed={'output_dir','model.layers','protocol.mistake_cache_root','protocol.mistake_rate','protocol.mistake_seed',
             'train.model_seed','train.exposure_seed','train.max_steps','train.scale_stage_ends','tracking.mode','tracking.group','tracking.name','tracking.variant','tracking.tags','tracking.notes'}
    if cfg.protocol.paired_matched_sampling:
        allowed|={'model.max_seq_len','protocol.mistake_source','protocol.paired_clean_max_seq_len',
                  'protocol.paired_matched_sampling','protocol.paired_pool_fraction'}
    if supervision_ablation:
        allowed|={'protocol.paired_max_events','protocol.mistake_mask_errors'}
    if cfg.protocol.paired_error_style=='implicit_revisit':allowed|={'protocol.paired_error_style','protocol.paired_max_events'}
    if stages!=4:allowed.add('train.scale_stage_weights')
    def flatten(d,prefix=''):
        out={}
        for k,v in d.items():
            key=f'{prefix}.{k}' if prefix else k
            if isinstance(v,dict):out.update(flatten(v,key))
            else:out[key]=v
        return out
    expected=flatten(original);continuations=[]
    for job in jobs:
        actual=flatten(yaml.safe_load(job.config.read_text()))
        differences={k for k in expected.keys()|actual.keys() if expected.get(k)!=actual.get(k)}
        assert differences<=allowed,differences-allowed
        c=load_config([job.config]);s=training_schedule(round(c.protocol.mistake_rate*100),uniform_steps,stages)
        assert c.train.max_steps==s['max_steps'] and list(c.train.scale_stage_ends)==s['stage_ends'] and job.steps==s['max_steps']
        width=len(c.train.scale_roots)
        assert list(c.train.scale_stage_weights)==original['train']['scale_stage_weights'][:width*stages]
        if job.resume_from:
            from cot_navigation.config import to_plain
            from cot_navigation.training.checkpoint import load_checkpoint
            from cot_navigation.training.trainer import _arch_snapshot,_check_resume
            parent=load_config([job.resume_from.parent.parent/'resolved_config.yaml'])
            old,new=flatten(to_plain(parent)),flatten(to_plain(c))
            changed={k for k in old.keys()|new.keys() if old.get(k)!=new.get(k)}
            permitted={'output_dir','train.max_steps','train.scale_stage_ends','train.scale_stage_weights'}
            assert all(k in permitted or k.startswith('tracking.') for k in changed),changed
            blob=load_checkpoint(job.resume_from,map_location='cpu')
            assert blob['step']==parent.train.max_steps<c.train.max_steps
            snapshot={**blob['arch'],**_arch_snapshot(c,tok,blob['arch']['manifest_hash'])}
            changes=_check_resume(dict(blob['arch']),snapshot)
            assert blob['schedule']['updates']==blob['step'] and blob['schedule']['max_steps']==parent.train.max_steps
            assert blob['query_sampler']['step']==blob['step']
            continuations.append(dict(path=str(job.resume_from),sha256=file_sha256(job.resume_from),
                step=blob['step'],target_step=c.train.max_steps,allowed_changes=changes,
                lr_floor=blob['schedule']['min_lr'],saved_cosine_horizon=blob['schedule']['max_steps']))
            del blob
    pools=[]
    for root in ([] if cfg.protocol.paired_matched_sampling else cfg.train.scale_roots):
        store=ContextStore(root);prepared=ScalePreparedRows(store,cfg,tok);pool=NaturalCorrectionPool(store,cfg,tok)
        path=pool_path(store,cfg,tok);header=json.loads(path.with_suffix('.json').read_text())
        assert header['identity']['version']==2 and header['provenance']['settings']['states_per_query']==0
        raw=Path(header['statistics']['raw_error_file']);assert file_sha256(raw)==header['statistics']['raw_error_sha256']
        events=0
        for row in pool.train_rows:
            q=int(row.meta['index']);clean=prepared.row(q,int(row.meta['natural_variant']))
            assert int(store.arrays['split_id'][q])==int(row.meta['split'])==0
            assert row.label==clean.label and row.tokens[:row.prompt_len]==clean.tokens[:clean.prompt_len]
            assert len(row.tokens)<=4096
            for e in row.meta['natural_events']:
                assert row.tokens[e['candidate_start']:e['candidate_end']]==e['predicted']
                assert row.tokens[e['repair_start']:e['repair_end']]==clean.tokens[e['original_start']:e['original_end']]
                events+=1
        pools.append(dict(root=root,path=str(path),sha256=file_sha256(path),train_episodes=len(pool.train_rows),train_events=events))
        del pool,store,prepared
    if cfg.protocol.paired_matched_sampling:
        from paired_audit import audit_pools
        pools=audit_pools(cfg,tok,supervision_ablation=supervision_ablation)
    # Verify all final evaluation caches before launching long training.
    evals=[]
    for name,root in [('main',cfg.data.root)]+[v.split('=',1) for v in cfg.evaluation.extra_sets]:
        ref=cfg if name!='hard' else load_config([ROOT/'outputs/hard_dag_v1/launches/hard_dag_v1_s0/context/curriculum/dfs_state/resolved_config.yaml'])
        store=ContextStore(root);prepared=ScalePreparedRows(store,ref,Tokenizer.from_config(ref));evals.append(dict(name=name,root=root));del store,prepared
    initial={}
    for job in jobs:
        c=load_config([job.config]);key=f'l{c.model.layers}_s{c.train.model_seed}'
        torch.manual_seed(c.train.model_seed);model=build_model(c.model,len(tok),pad_id=tok.pad)
        digest=weight_hash(model)
        if key in initial:assert initial[key]['sha256']==digest
        initial[key]=dict(sha256=digest,parameters=sum(p.numel() for p in model.parameters()));del model
    seeds=sorted({load_config([job.config]).train.model_seed for job in jobs})
    depths=sorted({load_config([job.config]).model.layers for job in jobs})
    assert len(initial)==len(depths)*len(seeds)
    return dict(passed=True,cpu_only=True,pools=pools,evals=evals,initial=initial,continuations=continuations,trace_weight_policy=build_policy(),
                initialization_seeds=seeds,depths=depths,exposure_seed=0,error_seed=0,training_started=False,
                budget_policy=dict(kind='uniform_steps',steps=uniform_steps,stage_ends=training_schedule(60,uniform_steps,stages)['stage_ends']) if uniform_steps is not None else json.loads(BUDGET.read_text()))


def verify(jobs,out,env):
    p=json.loads((out.parent/f'{out.name}.prepared.json').read_text())
    assert p['source_hashes']==sources(),'Sources changed; re-prepare before launch'
    assert p['jobs']==scheduler.plan_record(jobs) and p['audit']['passed']
    for pool in p['audit']['pools']:assert file_sha256(Path(pool['path']))==pool['sha256']
    for item in p['audit'].get('continuations',[]):assert file_sha256(Path(item['path']))==item['sha256']


def cohort_manifest(args,jobs,out,audit_result):
    """Register new models for the shared, versioned behavior workflow."""
    models=[]
    for job in jobs:
        cfg=load_config([job.config]);group=job.name.split('/')[1]
        models.append(dict(id=job.name.replace('/','_'),group=group,layers=cfg.model.layers,
            seed=cfg.train.model_seed,error_rate=cfg.protocol.mistake_rate,
            max_events=cfg.protocol.paired_max_events,mask_wrong_candidates=cfg.protocol.mistake_mask_errors,
            error_style=cfg.protocol.paired_error_style,
            training_arm=job.arm,run=str(job.output),expected_final_step=job.steps,
            continuation_from=str(job.resume_from) if job.resume_from else None,
            initial_sha256=audit_result['initial'][f'l{cfg.model.layers}_s{cfg.train.model_seed}']['sha256']))
    path=P/'cohorts'/f'{args.run_name}.json';path.parent.mkdir(parents=True,exist_ok=True)
    scheduler.write_json(path,dict(schema='navigation_training_cohort_v1',cohort=args.run_name,status='prepared',
        controls='All arms share60% natural-pool /40% ordinary coordinates; same30% corruption slots; 0% matched_clean.',
        exposure_seed=0,error_seed=0,stage_ends=audit_result['budget_policy']['stage_ends'],
        evaluations=('Predefined mixed512 per graph; N100/deep/hard are OOD for the first3-stage curriculum.'
                     if args.curriculum_stages==3 else 'Mixed512 per graph; N32/N64/mainN100 trained scales; deep/hard shape/density transfer.'),
        behavior_note=('Implicit revisit recovery needs a dedicated behavior extension; existing repair_rate counts explicit MISTAKE only.'
                       if args.implicit_revisit else 'Standard explicit correction behavior.'),models=models))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-name',default='dfs_all_positions_tokenmatched_20261102')
    p.add_argument('--gpus',type=int,nargs='+',default=list(range(8)))
    p.add_argument('--share-gpus',type=int,nargs='*',default=[],
                   help='Explicitly allow sharing these GPUs with existing work if at least20GB is free')
    p.add_argument('--model-seeds',type=int,nargs='+',default=[0,1])
    p.add_argument('--layers',type=int,nargs='+',default=[9,6],help='Model depths in scheduling priority order')
    p.add_argument('--pool-policy',choices=['legacy','paired_matched'],default='legacy')
    p.add_argument('--after-run',type=Path,help='Queue behind all pending jobs in this existing launch directory')
    p.add_argument('--continue-from-run',type=Path,
                   help='Resume matching job checkpoints into a new cohort after ALL parent jobs/tests complete')
    p.add_argument('--uniform-steps',type=int,help='Use identical steps and four equal curriculum stages instead of token matching')
    p.add_argument('--curriculum-stages',type=int,choices=[1,2,3,4],default=4,
                   help='Use this prefix of the original curriculum, equally dividing uniform steps')
    p.add_argument('--supervision-ablation',action='store_true',
                   help='Matched 0%% /30%% single-full /30%% all-full /30%% all-masked grid')
    p.add_argument('--implicit-revisit',action='store_true',
                   help='Matched clean /30%% action-preserving natural candidate errors, no retry marker')
    for k in ['launch','background','resume','wait']:p.add_argument('--'+k,action='store_true')
    a=p.parse_args()
    if a.pool_policy=='paired_matched' and a.uniform_steps is None:p.error('paired_matched requires --uniform-steps')
    if a.supervision_ablation and a.pool_policy!='paired_matched':p.error('supervision-ablation requires paired_matched')
    if a.implicit_revisit and (a.pool_policy!='paired_matched' or a.supervision_ablation or a.continue_from_run):
        p.error('implicit-revisit requires a fresh paired_matched run, without supervision-ablation')
    if a.curriculum_stages!=4 and a.uniform_steps is None:p.error('curriculum prefix requires --uniform-steps')
    if len(set(a.model_seeds))!=len(a.model_seeds) or min(a.model_seeds)<0:p.error('Model seeds must be distinct nonnegative integers')
    if len(set(a.layers))!=len(a.layers) or min(a.layers)<1:p.error('Layer counts must be distinct positive integers')
    if a.after_run is not None:
        a.after_run=a.after_run.resolve()
        if not (a.after_run/'launch_plan.json').is_file():p.error('--after-run requires an existing launch plan')
    if a.continue_from_run is not None:
        a.continue_from_run=a.continue_from_run.resolve()
        if not (a.continue_from_run/'launch_plan.json').is_file():p.error('--continue-from-run requires a launch plan')
        if a.after_run is not None:p.error('Use either after-run or continue-from-run')
    import re
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',a.run_name):p.error('Invalid run name')
    if a.background and not a.launch:p.error('--background requires --launch')
    if a.uniform_steps is not None and (a.uniform_steps<a.curriculum_stages or a.uniform_steps%a.curriculum_stages):p.error('--uniform-steps must be positive and divisible by curriculum-stages')
    os.chdir(ROOT);out,jobs=build(a)
    if not a.launch:
        if a.implicit_revisit:
            from concurrent.futures import ProcessPoolExecutor
            from cot_navigation.data.implicit_natural import prepare_member
            cfg=load_config([jobs[0].config])
            with ProcessPoolExecutor(max_workers=6) as pool:
                futures=[pool.submit(prepare_member,str(jobs[0].config),root,
                    'data/natural_correction/paired_natural_full_20261104') for root in cfg.train.scale_roots]
                for f in futures:f.result()
        receipt=dict(jobs=scheduler.plan_record(jobs),source_hashes=sources(),audit=audit(jobs,a.uniform_steps,a.curriculum_stages,a.supervision_ablation))
        out.parent.mkdir(parents=True,exist_ok=True);scheduler.write_json(out.parent/f'{out.name}.prepared.json',receipt)
        if a.supervision_ablation or a.implicit_revisit:cohort_manifest(a,jobs,out,receipt['audit'])
        print(f'ALL SIX DFS V2 POOLS VERIFIED; {len(jobs)} JOBS PREPARED',flush=True)
    else:verify(jobs,out,os.environ)
    a.dry_run=not a.launch
    def prepare_queued(jobs,output,env):
        verify(jobs,output,env)
        dependency=a.continue_from_run or a.after_run
        if dependency is None:return
        import time,fcntl
        # The older launcher keeps priority until it has dispatched every job.
        # Afterwards it cannot claim newly idle GPUs, so independent scheduling is safe.
        while True:
            state=json.loads((dependency/'status.json').read_text())
            pending=state.get('pending',[])
            released=not pending
            if a.continue_from_run:
                expected=set(json.loads((dependency/'launch_plan.json').read_text()))
                released=expected<=set(state.get('completed',[])) and not state.get('running') and not pending
            scheduler.write_json(output/'queue_dependency.json',dict(after_run=str(dependency),pending=pending,
                running=state.get('running',{}),released=released,require_full_completion=bool(a.continue_from_run)))
            if released:
                print('Predecessor completion requirement satisfied; scheduling.',flush=True)
                return
            with (dependency/'.launch.lock').open('a') as handle:
                try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:raise RuntimeError('Predecessor launcher stopped before required completion; refusing to launch')
            print(f'Queued behind {len(pending)} pending / {len(state.get("running",{}))} running predecessor jobs.',flush=True)
            time.sleep(30)
    return scheduler.execute(a,out,jobs,sys.argv[1:],script_path=Path(__file__),data_preparer=prepare_queued)


if __name__=='__main__':raise SystemExit(main())
