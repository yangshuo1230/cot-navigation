from itertools import combinations,permutations
import json
import numpy as np
from matrix import ROOT,OUT,PROTOCOLS,read,load_config,atomic_json
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.protocols.clean_audit import audit_clean_trace
from cot_navigation.protocols.render import render_task,truncate_example
from cot_navigation.protocols.trace_audit import validate_trace
from cot_navigation.data.dataset import ContextStore
from cot_navigation.data.flat_cache import load_flat_cache
from cot_navigation.data.scale_prepared import apply_budget_policy
from cot_navigation.training.augmentation import transform

def main():
    tok=Tokenizer(enable_stop=True)
    nodes=[tok.node_id(i) for i in range(4)]
    edges=list(combinations(range(4),2))
    valid=0
    for mask in range(64):
        raw=[[] for _ in nodes]
        for i,(u,v) in enumerate(edges):
            if mask&(1<<i):raw[u].append(v)
        adj={v:[nodes[x] for x in raw[i]] for i,v in enumerate(nodes)}
        for s,t in permutations(range(4),2):
            reach={s}
            for i in range(4):
                if i in reach:reach.update(raw[i])
            y=int(t in reach)
            for proto in PROTOCOLS:
                row=render_task(tok,proto,y,[],raw,s,t,nodes)
                tr=row.tokens[:row.answer_index]
                for body,expected in [(tr,True),(tr[:-1],False),([tok.id('<STOP>')],False)]:
                    c=audit_clean_trace(body,y,proto,adj,nodes[s],nodes[t],tok)
                    assert c['valid']==expected and (expected or c['first']['token_index0'] is not None),(proto,tr,body,c)
                    assert validate_trace(body,y,proto,adj,nodes[s],nodes[t],tok)['valid']==expected
                valid+=1
    rows=truncated=0
    job=read(OUT/'manifest.json')['jobs'][0]
    cfg=load_config([job['config']]);tok=Tokenizer.from_config(cfg)
    for family in ['simple','hard']:
        for n in [16,36,64]:
            store=ContextStore(ROOT/f'data/n64_short_v1/{family}_n{n}_large')
            indices=np.random.default_rng(29).choice(len(store),17,replace=False).tolist()
            indices.append(int(np.argmax(store.arrays['dfs_trace_tokens'][:4000])))
            for proto in PROTOCOLS:
                cfg.protocol.name=proto;cache=load_flat_cache(store,cfg,tok)
                for idx in indices:
                    arr=store.arrays
                    for v in range(4):
                        row=store.render(idx,proto,tok)
                        row=transform(row,proto,tok,store.adj(idx),store.node_vocab_ids(idx,tok),
                            int(arr['s_topo'][idx]),int(arr['t_topo'][idx]),
                            search_rng=np.random.default_rng([20261122,int(arr['sample_id'][idx]),v]))
                        row=apply_budget_policy(truncate_example(row,tok,4096,8),tok,'prefix_only')
                        actual=cache.row(idx,v)
                        assert actual.tokens==row.tokens and actual.trace_indices==row.trace_indices
                        assert actual.meta.get('answer_supervised')==row.meta.get('answer_supervised')
                        rows+=1;truncated+=int(row.meta.get('truncated',False))
    assert truncated>0
    atomic_json(OUT/'readiness.json',dict(ready_for_lr_selection=True,gold_traces=valid,matched_variants=rows,truncated=truncated))
    print('PASS',valid,rows,truncated)

if __name__=='__main__':main()
