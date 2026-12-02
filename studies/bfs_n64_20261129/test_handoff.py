"""Exercise the production training-to-evaluation gate without starting a GPU worker."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
import os
import runpy
import sys

import matrix
import dispatch_bfs
import eval_queue
from cot_navigation.runtime import envcheck,launch

def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d))

with TemporaryDirectory() as temp:
    out=Path(temp)
    jobs=[dict(name=n,host=0,output=str(out/n)) for n in ['finished','unfinished']]
    for job in jobs:
        ckpt=Path(job['output'])/'checkpoints';ckpt.mkdir(parents=True)
        for t in [60000,300000]:(ckpt/f'milestone_{t:08d}.pt').touch()
    save(out/'manifest.json',dict(hosts=[{'hostname':os.uname().nodename}],jobs=jobs))
    save(out/'evaluation_plan.json',dict(base_global_steps=[60000,300000],structure_global_steps=[],panels=[dict(kind='basic')]))
    formal=out/'formal_queue_host0/status.json';save(formal,dict(completed=[],running={},pending=['unfinished'],paused=False))
    q=out/'test_queue_host0/status.json'
    dispatch_bfs.OUT=out;dispatch_bfs.save_state=save
    placement=dispatch_bfs.BFSPlacement(0)
    placement.update_grants({},[])
    launches=[]
    class StopTest(Exception):pass
    def fake_popen(cmd,**kwargs):
        job=cmd[cmd.index('--job')+1];step=int(cmd[cmd.index('--step')+1])
        gpu=int(kwargs['env']['CUDA_VISIBLE_DEVICES'])
        assert job=='finished' and gpu in placement.grants and gpu!=1
        launches.append((job,step))
        receipt=out/'evaluations'/job/f'step_{step:08d}'/'receipt_fake.json'
        save(receipt,{'test':True})
        return SimpleNamespace(pid=1234,poll=lambda:0)
    def tick(_):
        state=json.loads(q.read_bytes())
        if not json.loads(formal.read_bytes())['completed']:
            assert not launches
            save(formal,dict(completed=['finished'],running={},pending=['unfinished'],paused=False))
            placement.update_grants({},['finished'])
            assert placement.grants and 1 not in placement.grants and not placement.grants & placement.released_gpus()
        elif len(state['completed'])==2:
            assert state['pending'] and not state['failed']
            assert sorted(launches)==[('finished',60000),('finished',300000)]
            raise StopTest
    cards=[dict(index=g,uuid=str(g),memory_free_mb=80000) for g in range(8)]
    with patch.object(matrix,'OUT',out),patch.object(eval_queue,'idle_gpus',lambda:list(range(8))),patch.object(
        launch,'idle_gpus',lambda:cards),patch.object(envcheck,'compute_apps',lambda:[]),patch.object(
        eval_queue.subprocess,'Popen',fake_popen),patch.object(eval_queue.time,'sleep',tick),patch.object(
        eval_queue.shutil,'disk_usage',lambda _:SimpleNamespace(free=1024**4)),patch.object(sys,'argv',['evaluation.py','0']):
        try:runpy.run_path(str(Path(__file__).with_name('evaluation.py')),run_name='__main__')
        except StopTest:pass
        else:raise AssertionError('handoff did not run')
    print('PASS: 2 final-model evaluations dispatched; unfinished model, unleased cards and RL GPU excluded.')
