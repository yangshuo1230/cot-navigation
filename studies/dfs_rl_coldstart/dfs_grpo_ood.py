"""Paired greedy evaluation of GRPO and its parent on the original DFS panels."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

import torch
from dfs_outcome_grpo import (BATCH, ContextStore, Decoder, Tokenizer, atomic,
                              audit_clean_trace, build_model, load_config, question)


def worker(shard, shards):
    project = Path(os.environ['DFS_PROJECT'])
    runs = Path('outputs/dfs_joint_grpo_10k')
    out = runs / 'paired_ood'
    panels = []
    for family in ('dfs_n64_short300k_20261122', 'dfs_hard_n120_20261129'):
        plan = project / 'outputs' / family / 'evaluation_plan.json'
        panels.extend(json.loads(plan.read_text())['panels'])
    assert len({p['name'] for p in panels}) == len(panels) == 23
    job = 0
    for proto in ('dfs_nodes','dfs_nodes_backtrack'):
        for depth in (6,12):
            run = runs / f'{proto}_L{depth}'
            meta = json.loads((run/'config.json').read_text())
            parent = Path(meta['parent'])
            cfg = load_config([str(parent.parent.parent/'resolved_config.yaml')])
            tok = Tokenizer.from_config(cfg)
            model = build_model(cfg.model,len(tok),tok.pad).cuda().eval()
            assert hashlib.sha256(parent.read_bytes()).hexdigest()==meta['sha256']
            for role, ckpt in [('sft',parent),('rl',run/'grpo_10000.pt')]:
                state = torch.load(ckpt,map_location='cpu',weights_only=False)
                assert state['step']==(300000 if role=='sft' else 10000)
                model.load_state_dict(state['model'])
                del state
                model.to(torch.bfloat16)
                decoder = Decoder(model,tok)
                for panel in panels:
                    assigned = job % shards == shard
                    job += 1
                    dest = out/run.name/role/(panel['name']+'.json.gz')
                    if not assigned or dest.exists():
                        continue
                    store = ContextStore(panel['root'])
                    ids = store.indices('test')
                    assert len(ids)==1024 and int(store.arrays['label'][ids].sum())==512
                    rows = []
                    for off in range(0,len(ids),BATCH):
                        sub = ids[off:off+BATCH]
                        qs = [question(store,i,tok) for i in sub]
                        traces,_ = decoder.generate(qs,True)
                        for i,q,seq in zip(sub,qs,traces):
                            _,label,adj,src,dst=q
                            answered=seq[-1] in (tok.yes,tok.no)
                            correct=answered and (seq[-1]==tok.yes)==bool(label)
                            audit=audit_clean_trace(seq[:-1] if answered else seq,label,proto,adj,src,dst,tok,not answered)
                            valid=answered and audit['valid'] and not audit['budget_terminated']
                            first=audit['first']
                            kind=first['kind'] if first else ('budget_termination' if audit['budget_terminated'] else 'wrong_answer' if not correct else 'ok')
                            assert (kind=='ok')==bool(valid and correct)
                            rows.append([int(i),label,bool(correct),bool(valid),kind,first['token_index0'] if first else None])
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    data=dict(dataset=store.fingerprint,arm=run.name,panel=panel['name'],role=role,rows=rows)
                    atomic(dest,lambda f:f.write_bytes(gzip.compress(json.dumps(data).encode())))
                    print(run.name,role,panel['name'],flush=True)
                del decoder


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('shard',type=int)
    p.add_argument('shards',type=int)
    a=p.parse_args()
    worker(a.shard,a.shards)
