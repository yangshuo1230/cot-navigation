"""Rehearse the original BFS coordinators against candidate CPU workers in a disposable directory."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import yaml
from compare_training import state


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj))


class Restart(Exception):
    pass


def child(kind, argv):
    # Interrupt only this disposable worker, after an actual atomic artifact was written.
    from cot_navigation.cli import main
    if kind=='train':
        from cot_navigation.sft.trainer import Trainer
        save_step=Trainer._save
        def stop(trainer):
            save_step(trainer)
            if trainer.completed==2:raise SystemExit(71)
        with patch.object(Trainer,'_save',stop):main(argv)
    else:
        from cot_navigation.evaluation.reachability import milestone
        publish=milestone.atomic_json
        def stop(path,value):
            publish(path,value)
            if path.name.startswith('receipt_'):raise SystemExit(72)
        with patch.object(milestone,'atomic_json',stop):main(argv)


def run(old, scratch, host):
    cand=Path(__file__).resolve().parents[1]
    study=old/'studies/bfs_n64_20261129'
    sys.path[:0]=[str(study),str(old/'src')]
    import matrix,dispatch_bfs,run_queue,eval_queue,storage_recovery
    host_dir=scratch/f'host{host}'
    host_dir.mkdir()
    name='hard/bfs_nodes/L6/s0/large'
    job_out=host_dir/name
    cfgfile=runpy.run_path(str(old/'tests/test_train.py'))['_write_cfg'](host_dir/'config',job_out,4,host_dir/'data')
    cfg=yaml.safe_load(cfgfile.read_text())
    cfg['protocol']['name']='bfs_nodes'
    cfg['train'].update(min_lr=cfg['train']['lr'],save_steps=[2,4],semantic_evaluation=True)
    cfg['evaluation'].update(test_samples=4,save_trace_tokens=True,max_new_tokens=8)
    cfgfile.write_text(yaml.safe_dump(cfg))
    job=dict(name=name,host=host,output=str(job_out),config=str(cfgfile),steps=4)
    formal=host_dir/f'formal_queue_host{host}/status.json'
    ev=host_dir/f'test_queue_host{host}/status.json'
    hosts=[dict(hostname=os.uname().nodename)]*2
    save(host_dir/'manifest.json',dict(jobs=[job],hosts=hosts))
    save(host_dir/f'host{host}_jobs.json',dict(jobs=[job]))
    for f,obj in [('authorization',{'training_authorized':True}),('readiness',{'ready_for_lr_selection':True}),('lr_selection',{'selected_lr':cfg['train']['lr']})]:
        save(host_dir/(f+'.json'),obj)
    panels=[dict(kind='basic',root=cfg['data']['root'],name='tiny_a'),dict(kind='basic',root=cfg['data']['root'],name='tiny_b')]
    save(host_dir/'evaluation_plan.json',dict(base_global_steps=[2,4],structure_global_steps=[],context=256,test_samples=4,positive=2,negative=2,panels=panels))
    base_env=dict(os.environ,CUDA_VISIBLE_DEVICES='',WANDB_MODE='disabled',PYTHONPATH=str(cand/'src'),PYTHONDONTWRITEBYTECODE='1',TORCHINDUCTOR_COMPILE_THREADS='1')
    cli=[sys.executable,str(cand/'nav.py')]
    def invoke(args,env=base_env):
        return subprocess.run(args,cwd=host_dir,env=env,capture_output=True,text=True,check=True)
    invoke([*cli,'data','prepare','--config',str(cfgfile),'--protocols','bfs_nodes'])
    baseline=host_dir/'baseline'
    invoke([sys.executable,'-m','cot_navigation.cli','train','--config',str(cfgfile),'--set',f'output_dir={baseline}'],dict(base_env,PYTHONPATH=str(old/'src')))
    real_popen=subprocess.Popen
    calls=[];procs=[]
    cards=[dict(index=i,uuid=f'sim-{i}',idle=True,memory_used_mb=0,memory_free_mb=80000,util=0) for i in (0,1,2)]
    def launch(cmd,**kw):
        env=kw['env']
        gpu=int(env['CUDA_VISIBLE_DEVICES'])
        assert not (host==0 and gpu==1)
        if 'train' in cmd:
            stage='train';resume='--resume' in cmd
            args=['sft','standard','--out',str(job_out),*cmd[cmd.index('--config'):]]
            assert not resume or Path(args[args.index('--resume')+1])==job_out/'checkpoints/latest.pt'
            fail=not resume
        else:
            assert cmd[1].endswith('/studies/n64_clean/evaluate.py') and read(formal)['completed']==[name]
            stage='eval';step=int(cmd[cmd.index('--step')+1]);resume=False
            folder=host_dir/'evaluations'/name/f'step_{step:08d}'
            args=['evaluation','milestone','--queue-root',str(host_dir),'--job',name,'--step',str(step),'--out',str(folder)]
            fail=not any(c['stage']=='eval' for c in calls)
        calls.append(dict(stage=stage,gpu=gpu,resume=resume,fail=fail))
        kw.update(env=base_env,cwd=host_dir)
        worker=[sys.executable,str(Path(__file__).resolve()),'--interrupt-worker',stage,*args] if fail else [*cli,*args]
        proc=real_popen(worker,**kw);procs.append(proc)
        return proc
    real_sleep=time.sleep
    fake_disk=SimpleNamespace(free=1024**4)
    with ExitStack() as ctx:
        def set_(obj,key,val): ctx.enter_context(patch.object(obj,key,val,create=True))
        set_(matrix,'OUT',host_dir);set_(dispatch_bfs,'OUT',host_dir);set_(dispatch_bfs,'save_state',save)
        set_(run_queue,'OUT',host_dir);set_(eval_queue,'OUT',host_dir);set_(storage_recovery,'OUT',host_dir)
        set_(run_queue,'idle_gpus',lambda:cards);set_(run_queue,'placement',dispatch_bfs.BFSPlacement(host))
        set_(subprocess,'Popen',launch);set_(run_queue.shutil,'disk_usage',lambda p:fake_disk)
        set_(sys,'argv',['run_queue','--host',str(host),'--phase','formal','--adopt'])
        pause=host_dir/'PAUSED_BY_USER.json'
        # The formal coordinator checks permission on entry, so inject PAUSE after it has acquired the lock.
        orig_lock=run_queue.scheduler.file_lock
        def starting_lock(*args,**kwargs):
            pause.touch();return orig_lock(*args,**kwargs)
        checks=[]
        def tick(_):
            s=read(formal)
            if pause.exists():
                assert s['paused'] and not calls
                checks.append('pause');pause.unlink();fake_disk.free=50*1024**3
            elif fake_disk.free<100*1024**3:
                assert not calls;checks.append('low_disk');fake_disk.free=1024**4
            elif procs:
                assert procs[-1].wait(timeout=90)==71,(job_out/'train.log').read_text()[-2000:]
                assert read(formal)['running'] and (job_out/'checkpoints/latest.pt').is_file()
                raise Restart
        with patch.object(run_queue.scheduler,'file_lock',starting_lock),patch.object(run_queue,'time',SimpleNamespace(time=time.time,sleep=tick)):
            try:run_queue.main()
            except Restart:pass
            else:raise AssertionError('expected training controller restart')
        with patch.object(run_queue,'time',SimpleNamespace(time=time.time,sleep=lambda s:real_sleep(.05))):
            run_queue.main()
        assert read(formal)['attempts'][name]==2 and read(formal)['completed']==[name]
        assert state(baseline/'checkpoints/latest.pt')==state(job_out/'checkpoints/latest.pt')
        # Short fixture substitutes two actual milestones (2/4) for the historical schedule.
        set_(eval_queue,'tasks_for',lambda m,p,h:[dict(job=j['name'],output=j['output'],step=s) for j in m['jobs'] if j['host']==h for s in [4,2]])
        set_(eval_queue,'idle_gpus',lambda:[2])
        from cot_navigation.runtime import launch as old_launch, envcheck
        set_(old_launch,'idle_gpus',lambda:cards);set_(envcheck,'compute_apps',lambda:[])
        lease=host_dir/f'eval_cards_h{host}.json'
        save(lease,dict(cards=[2]))
        script=study/'evaluation.py'
        def eval_main():
            with patch.object(sys,'argv',['evaluation.py',str(host)]),patch.dict(os.environ),patch.object(eval_queue,'tasks_for',eval_queue.tasks_for),patch.object(eval_queue,'idle_gpus',eval_queue.idle_gpus):
                runpy.run_path(str(script),run_name='__main__')
        def stop_eval(_):
            assert procs[-1].wait(timeout=90)==72, [p.read_text()[-1500:] for p in ev.parent.glob('logs/*')]
            assert read(ev)['running']
            raise Restart
        with patch.object(eval_queue,'time',SimpleNamespace(time=time.time,sleep=stop_eval)):
            try:eval_main()
            except Restart:pass
            else:raise AssertionError('expected evaluation controller restart')
        first_receipt=host_dir/'evaluations'/name/'step_00000004/receipt_tiny_a.json'
        saved_time=first_receipt.stat().st_mtime_ns
        with patch.object(eval_queue,'time',SimpleNamespace(time=time.time,sleep=lambda s:real_sleep(.05))):
            eval_main()
        es=read(ev)
        assert es['attempts']=={name.replace('/','__')+'__4':2,name.replace('/','__')+'__2':1} and not es['failed']
        assert len(es['completed'])==2 and first_receipt.stat().st_mtime_ns==saved_time
        # Exercise the production storage-recovery event on this fixture, after all children have exited.
        metric=job_out/'metrics.jsonl';prior=metric.read_bytes()
        metric.write_bytes(prior+b'{"step":999}\n{"partial":')
        storage_recovery.recover(host)
        assert metric.read_bytes()==prior
        archived,=list((host_dir/'storage_recovery').glob(f'host{host}_*'))
        assert read(archived/'resume_steps.json')=={name:4} and read(archived/'status.json')['completed']==[name]
    # Damage only a disposable prediction. The worker must regenerate it and retain the intact panel.
    folder=first_receipt.parent
    good=read(first_receipt);pred=folder/'eval/predictions_test_milestone-tiny_a.jsonl'
    raw=pred.read_bytes();pred.write_bytes(raw[:25])
    args=[*cli,'evaluation','milestone','--queue-root',str(host_dir),'--job',name,'--step','4','--out',str(folder)]
    log=invoke(args).stdout
    assert 'EVALUATED tiny_a' in log and 'REUSE tiny_b' in log and pred.read_bytes()==raw
    assert read(first_receipt)['predictions_sha256']==good['predictions_sha256']
    return dict(controls=checks,launches=calls,train_attempts=2,eval_attempts=es['attempts'],intact_receipt_reused=True,
                damaged_prediction_rebuilt=True,recovered_step=4,uninterrupted_old_state_match=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--interrupt-worker']:
        child(sys.argv[2],sys.argv[3:])
    else:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument('old',type=Path);p.add_argument('result',type=Path);args=p.parse_args()
        with tempfile.TemporaryDirectory() as tmp:
            result={host:run(args.old.resolve(),Path(tmp),host) for host in (0,1)}
        args.result.write_text(json.dumps(result,indent=2)+'\n')
