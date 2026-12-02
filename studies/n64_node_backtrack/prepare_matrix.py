"""Prepare only new protocol caches, under the graph-pool locks used by n64_clean."""
import fcntl
import os
from pathlib import Path
import sys
from matrix import ROOT, OUT, PROTOCOL, read
sys.path.insert(0,str(ROOT/'studies/n64_clean'))
from prepare import BASE,prepare_cache


def prepare_one(family,pool,n):
    source=BASE/f'{family}_n{n}_{pool}'
    with (BASE/f'.{source.name}_{PROTOCOL}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        prepare_cache(source,PROTOCOL)
        audit,=(source/'prepared').glob(f'scale_{PROTOCOL}_*.audit.json')
        receipt=read(audit)
        splits=read(source/'manifest.json')['splits']
        assert receipt['identity']['protocol']==PROTOCOL
        assert all(receipt['counts'][s]['rows']==4*v['count'] for s,v in splits.items())
        assert all(c['truncated']==0 for c in receipt['counts'].values())
        print('VERIFIED',source,flush=True)


if __name__=='__main__':
    h=int(sys.argv[1])
    assert os.uname().nodename==read(OUT/'manifest.json')['hosts'][h]['hostname']
    tasks=[('hard','small',16),('hard','small',36),('hard','small',64),
           ('hard','medium',16),('hard','medium',36),('hard','medium',64),
           ('hard','large',16),('simple','large',16),('hard','large',36),
           ('simple','large',36),('hard','large',64),('simple','large',64)]
    for task in tasks[h::2]:
        prepare_one(*task)
