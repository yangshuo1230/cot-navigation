"""Paired comparison of autonomous frontier RL and direct SFT on held-out N64 graphs."""
import json
import sys
from pathlib import Path

import numpy as np

from frontier_n64_goal import ROOT
from frontier_rl import ContextStore, Tokenizer, eval_questions, FrontierEpisode, atomic_json

def compare(rl_arm, name, reference='direct_sft'):
    store=ContextStore(ROOT/'hard_n64')
    tok=Tokenizer(256,enable_stop=True)
    qs=eval_questions(store,'test',tok)
    arms=(reference,rl_arm)
    cuts=(2,4,8,15,63)
    values={}
    metadata={}
    for arm in arms:
        run=ROOT/arm
        cfg=json.loads((run/'config.json').read_text())
        data=json.loads((run/f'{name}_test.json').read_text())
        assert cfg['dataset']==store.fingerprint
        metadata[arm]=dict(step=data['step'],source=cfg['source_sha'])
        by_question=[]
        for q,(idx,actions,err,ok) in zip(qs,data['rows'],strict=True):
            assert idx==q.index
            ep=FrontierEpisode(q)
            for a in actions:
                assert not ep.error and not ep.success
                ep.take(a,tok)
            assert ep.error==err and ep.success==ok
            t=len(actions)-1 if ok else 64
            by_question.append([t<=b for b in cuts])
        values[arm]=np.asarray(by_question,dtype=float)
    assert len({m['source'] for m in metadata.values()})==1
    result={}
    for group,keep in [('all',np.ones(len(qs),bool)),('multi_hop',np.array([q.dst not in q.adj[q.src] and q.src!=q.dst for q in qs]))]:
        ids=np.array([store.arrays['graph_id'][q.index] for q in qs])[keep]
        unique,inv=np.unique(ids,return_inverse=True)
        diff=(values[rl_arm]-values[reference])[keep]
        by_graph=np.zeros((len(unique),len(cuts)))
        np.add.at(by_graph,inv,diff)
        draws=np.random.default_rng(117).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=10000)
        bootstrap=(draws@by_graph)/(draws@np.bincount(inv))[:,None]
        group_result={}
        for j,b in enumerate(cuts):
            group_result[b]=dict(n=int(keep.sum()),correct={a:int(values[a][keep,j].sum()) for a in arms},
                                 gained=int((diff[:,j]>0).sum()),lost=int((diff[:,j]<0).sum()),
                                 delta=float(diff[:,j].mean()),ci95=np.quantile(bootstrap[:,j],[.025,.975]).tolist())
        result[group]=group_result
    atomic_json(ROOT/f'paired_{rl_arm}_{name}.json',dict(models=metadata,results=result))

if __name__=='__main__':
    for phase in ('final','best'):
        compare(sys.argv[1],phase,*sys.argv[2:])
