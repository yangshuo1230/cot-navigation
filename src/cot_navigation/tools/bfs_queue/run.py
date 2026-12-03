"""Use frozen per-host manifests, placement leases and completion ledgers."""
import argparse
from functools import partial
import os
from pathlib import Path
from cot_navigation.tools.artifacts import artifact_path
from . import evaluate as eval_queue, storage, train
from .placement import BFSPlacement, read


def evaluation(root, host, environment):
    OUT=root
    original=eval_queue.idle_gpus
    from cot_navigation.tools.launch import idle_gpus as inventory
    from cot_navigation.tools.envcheck import compute_apps
    completed=set()
    def released():
        status=OUT/f'formal_queue_host{host}/status.json'
        if not status.exists():return []
        s=read(status)
        completed.clear();completed.update(s['completed'])
        lease=OUT/f'eval_cards_h{host}.json'
        if s['paused'] or (OUT/'PAUSED_BY_USER.json').exists() or not lease.exists() or not completed:return []
        allowed=set(read(lease)['cards'])-({1} if host==0 else set())
        if not allowed:return []
        idle=set(original())
        apps=compute_apps()
        slots=[]
        for row in inventory():
            g=row['index']
            if g not in allowed:continue
            residents=[r for r in s['running'].values() if r['gpu']==g]
            if not residents and g in idle:
                slots.append(g)
            elif len(residents)==1 and row['memory_free_mb']>=32768:
                resident=residents[0]
                proc=Path('/proc')/str(resident['pid'])
                try:
                    ours=proc.stat().st_uid==os.getuid() and resident['config'].encode() in (proc/'cmdline').read_bytes().split(b'\0')
                except (FileNotFoundError,ProcessLookupError):
                    ours=False
                if ours and len([a for a in apps if a['uuid']==row['uuid']])==1:slots.append(g)
        return slots
    def ready(task):
        return task['job'] in completed and eval_queue.task_ready(task)
    eval_queue.main(['--host',str(host)], root=root, cards=released,
                    ready_to_evaluate=ready, environment=environment)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train','evaluate','recover','status'))
    parser.add_argument('--queue-root', type=Path, required=True)
    parser.add_argument('--host', type=int, choices=(0,1), required=True)
    args=parser.parse_args(argv)
    root=artifact_path(args.queue_root).resolve()
    host=args.host
    manifest=read(root/'manifest.json')
    if args.action=='status':
        import json
        states={}
        for kind in ('formal','test'):
            path=root/f'{kind}_queue_host{host}'/'status.json'
            states[kind]=read(path) if path.exists() else None
        print(json.dumps(states,indent=2))
        return 0
    if os.uname().nodename!=manifest['hosts'][host]['hostname']:
        raise ValueError('Host does not match queue manifest')
    if args.action=='recover':
        storage.recover(host,root)
        return 0
    env=dict(os.environ, COT_N64_COMPILER_SCRATCH=str(root/f'compiler_h{host}'),
             COT_N64_EVAL_OUTPUT=str(root))
    if args.action=='evaluate':
        env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',TORCHINDUCTOR_COMPILE_THREADS='1')
        evaluation(root,host,env)
        return 0
    env['NUMPY_MADVISE_HUGEPAGE']='0'
    storage.probe(root)
    placement=BFSPlacement(host,root)
    def publish(path,value):
        if path.name=='status.json' and not value['pending']:
            placement.update_grants({int(k):i for k,i in value['running'].items()},value['completed'],last_wave=True)
        storage.retry_write(train.atomic_json,path,value)
    train.main(['--host',str(host),'--phase','formal','--adopt'],root=root,placement=placement,
               storage_exit=partial(storage.storage_exit,root=root),write_status=publish,environment=env)
    return 0
