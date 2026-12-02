"""Add every distinct State-only N64 condition and drain the combined queue once per host."""
import fcntl
import os
import sys
import time
from pathlib import Path
import yaml
from matrix import ROOT, OUT, GEN, PROTOCOL, COHORTS, read, load_config, to_plain, digest, atomic_json


def configure():
    previous=read(OUT/'manifest.json')
    jobs=list(previous['jobs'])
    assert len(jobs)==96
    known={j['name'] for j in jobs}
    populations=set()
    for cohort in COHORTS:
        base=ROOT/'outputs'/cohort
        completed={n for h in (0,1) for n in read(base/f'formal_queue_host{h}/status.json')['completed']}
        for item in read(base/'manifest.json')['jobs']:
            family,protocol,depth,seed,pool=item['name'].split('/')
            assert item['name'] in completed
            name='/'.join([family,PROTOCOL,depth,seed,pool]);populations.add(name)
            if name in known:continue
            assert protocol=='dfs_state' and pool in ('k4','k8') and family=='hard'
            assert (Path(item['output'])/'checkpoints/milestone_00300000.pt').is_file()
            cfg=yaml.safe_load(Path(item['config']).read_text())
            assert digest(cfg)==item['config_hash']
            cfg['protocol']['name']=PROTOCOL
            cfg['output_dir']=str(OUT/name)
            cfg['tracking'].update(group=OUT.name,name=f'{OUT.name}/{name}',variant=name.replace('/','-'),tags=[OUT.name,family,PROTOCOL,pool])
            path=GEN/(name.replace('/','__')+'.yaml')
            if path.is_file():assert yaml.safe_load(path.read_text())==cfg
            else:path.write_text(yaml.safe_dump(cfg,sort_keys=False))
            actual,control=(to_plain(load_config([p])) for p in (path,item['config']))
            for d in (actual,control):
                d.pop('tracking');d.pop('output_dir')
            actual['protocol']['name']=protocol
            assert actual==control
            jobs.append(dict(name=name,config=str(path),config_hash=digest(cfg),output=cfg['output_dir'],steps=item['steps'],control=item['output'],host=(len(jobs)+int(seed[1:]))%2))
            known.add(name)
    assert len(jobs)==len(known)==144 and known==populations
    assert all(sum(j['host']==h for j in jobs)==72 for h in (0,1))
    atomic_json(OUT/'manifest_all.json',dict(previous,jobs=jobs))
    for h in (0,1):
        atomic_json(OUT/f'all_host{h}_jobs.json',dict(jobs=[j for j in jobs if j['host']==h]))


def finish_host(h):
    # The base dispatcher owns this lock until its last child is accounted for.
    # Reuse its completion checks and states when expanding to all 72 jobs/host.
    from prepare_matrix import prepare_one
    from train_matrix import run_queue,storage_recovery,eval_done
    assert os.uname().nodename==read(OUT/'manifest_all.json')['hosts'][h]['hostname']
    for n in (16,36,64):
        prepare_one('hard',['k4','k8'][h],n)
    with (OUT/f'host{h}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        while not eval_done() or any(not list((ROOT/f'data/n64_short_v1/hard_n{n}_{pool}/prepared').glob(f'scale_{PROTOCOL}_*.audit.json')) for pool in ('k4','k8') for n in (16,36,64)):
            time.sleep(30)
        atomic_json(OUT/f'host{h}_jobs.json',read(OUT/f'all_host{h}_jobs.json'))
        run_queue.OUT=storage_recovery.OUT=OUT
        save=run_queue.atomic_json
        run_queue.atomic_json=lambda path,v:storage_recovery.retry_write(save,path,v)
        run_queue.storage_exit=storage_recovery.storage_exit
        os.environ.update(COT_N64_COMPILER_SCRATCH=str(Path('/dev/shm')/f'cot-n64-backtrack-{os.getuid()}-h{h}'),NUMPY_MADVISE_HUGEPAGE='0')
        sys.argv=[__file__,'--host',str(h),'--phase','formal','--adopt']
        run_queue.main()


if __name__=='__main__':
    if len(sys.argv)==1:configure()
    else:finish_host(int(sys.argv[1]))
