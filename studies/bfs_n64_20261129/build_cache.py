"""Build the same four BFS variants as the trainer fallback, once for all protocols."""
from contextlib import ExitStack
import fcntl
import multiprocessing as mp
import os
from pathlib import Path
import sys
import numpy as np
from matrix import CACHE, ROOT, OUT, PROTOCOLS, atomic_json, read, load_config
from cot_navigation.data.bfs_rows import body_for,variant_steps
from cot_navigation.data.dataset import ContextStore
from cot_navigation.protocols.tokenizer import Tokenizer

def block(bounds):
    start,end=bounds
    bodies={p:[] for p in PROTOCOLS};lengths={p:[] for p in PROTOCOLS}
    for i in range(start,end):
        nodes=store.node_vocab_ids(i,tok)
        for variant in range(4):
            steps=variant_steps(store,i,variant)
            for p in PROTOCOLS:
                body=body_for(p,steps,nodes,tok)
                bodies[p].extend(body);lengths[p].append(len(body))
    return {p:(np.asarray(bodies[p],dtype='<u2'),np.asarray(lengths[p],dtype='<u8')) for p in PROTOCOLS}

def build(family,n):
    global store,tok
    store=ContextStore(ROOT/f'data/n64_short_v1/{family}_n{n}_large')
    cfg=load_config([read(OUT/'manifest.json')['jobs'][0]['config']]);tok=Tokenizer.from_config(cfg)
    dest=CACHE/store.root.name/store.fingerprint/tok.hash()
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'builder.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if (dest/'ready.json').exists():return
        workers=24
        with mp.get_context('fork').Pool(workers) as pool, ExitStack() as stack:
            tokens={p:stack.enter_context((dest/(p+'.tokens')).open('wb')) for p in PROTOCOLS}
            offsets={p:stack.enter_context((dest/(p+'.offsets')).open('wb')) for p in PROTOCOLS}
            sizes={p:0 for p in PROTOCOLS}
            for stream in offsets.values():np.asarray([0],dtype='<u8').tofile(stream)
            for wave in range(0,len(store),128*workers*3):
                ranges=[(j,min(j+128,len(store))) for j in range(wave,min(wave+128*workers*3,len(store)),128)]
                for arrays in pool.imap(block,ranges):
                    for p,(ids,lens) in arrays.items():
                        ids.tofile(tokens[p]);(sizes[p]+lens.cumsum(dtype='<u8')).tofile(offsets[p]);sizes[p]+=len(ids)
        for p in PROTOCOLS:
            assert (dest/(p+'.offsets')).stat().st_size==(4*len(store)+1)*8
            assert (dest/(p+'.tokens')).stat().st_size==sizes[p]*2
        atomic_json(dest/'ready.json',dict(queries=len(store),variants=4,tokens=sizes))
        print('CACHE_READY',family,n,sizes,flush=True)

if __name__=='__main__':
    for n in [16,36,64]:build(sys.argv[1],n)
