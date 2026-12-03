"""Rebuild the original 64-query CPU/BF16 batches containing specified archive mismatches."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


@torch.inference_mode()
def greedy(model, qs, tok, limit):
    from cot_navigation.models.attention import KVCache
    if len(qs)!=64 or len({len(q.prompt) for q in qs})!=1:
        raise ValueError('Expected a full, uniform-length historical batch')
    inputs=torch.tensor([q.prompt for q in qs])
    actions=torch.tensor([q.actions for q in qs])
    n=inputs.shape[1]
    assert n+limit<=512
    cache=KVCache(model.n_layers,64,model.n_heads,512,model.d_model//model.n_heads,'cpu',torch.bfloat16)
    cache.valid_length=n
    logits=model(inputs,cache=cache,cache_mode='prefill')[:,-1].float()
    histories=[[] for _ in qs]
    done=set()
    for step in range(limit):
        lp=logits.gather(1,actions).log_softmax(-1)
        tokens=actions.gather(1,lp.argmax(-1,keepdim=True))
        for i,t in enumerate(tokens.flatten().tolist()):
            if i not in done:
                histories[i].append(t)
                if t in (tok.no,tok.yes,tok.id('<EOS>')):
                    done.add(i)
        if len(done)==64:
            return histories
        cache.valid_length=512
        logits=model(tokens,positions=torch.full((64,1),n+step),cache=cache,cache_mode='decode')[:,0].float()
    raise ValueError('At least one sequence reached the diagnostic budget')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','data','archived','panel'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--legacy', type=Path, help='Use the original RL checkout and its reward implementation')
    a=p.parse_args()
    if a.legacy:
        sys.path[:0] = [str(a.legacy/'src'),str(a.legacy/'studies/dfs_rl_coldstart')]
        from pilot import query
        from cot_navigation.data.dataset import ContextStore
        from compare_frontier import legacy_reward
        score = legacy_reward(a.legacy)
    else:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
        from cot_navigation.data.reachability.dataset import ContextStore
        from cot_navigation.data.reachability.frontier import query
        from cot_navigation.rl.reachability.frontier_grpo import score
    from cot_navigation.models.transformer import TransformerLM
    from cot_navigation.protocols.tokenizer import Tokenizer
    import hashlib
    panel=json.loads(a.panel.read_text())
    tok=Tokenizer(256,enable_stop=True)
    model=TransformerLM(len(tok),panel['depth'],1,128,512,4096,dropout=0).eval()
    model.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=False)['model'])
    model.to(torch.bfloat16)
    manifest=json.loads((a.data/'manifest.json').read_text())['splits']
    assert len(manifest['test']['shards'])==1
    offset=manifest['train']['count']+manifest['val']['count']
    with np.load(a.data/'test'/manifest['test']['shards'][0]['file'],allow_pickle=False) as arr:
        store=SimpleNamespace(arrays={k:arr[k] for k in arr.files})
    store.node_vocab_ids=lambda i,t:ContextStore.node_vocab_ids(store,i,t)
    archive={r['index']:r for r in json.loads(a.archived.read_text())['rows']}
    targets={row['index'] for row in panel['archive']['mismatches']}
    batches=[]
    for start in sorted({64*((i-offset)//64) for i in targets}):
        qs=[query(store,i,tok) for i in range(start,start+64)]
        rows=[]
        sequences=greedy(model,qs,tok,256)
        for i,(q,seq) in enumerate(zip(qs,sequences,strict=True),offset+start):
            joint,answer,valid=score(q,seq,tok,panel['protocol']=='explicit')
            cpu=dict(joint=joint,answer=answer,valid=valid,length=len(seq))
            assert archive[i]['label']==q.label
            delta={k:[archive[i][k],v] for k,v in cpu.items() if archive[i][k]!=v}
            if delta or i in targets:
                rows.append(dict(index=i,original_mismatch=i in targets,differences=delta))
        batches.append(dict(start=offset+start,rows=64,tokens_sha256=hashlib.sha256(json.dumps(sequences).encode()).hexdigest(),differences_or_targets=rows))
    print(json.dumps(dict(precision='cpu_bfloat16',batch=64,cache_bucket=512,batches=batches),indent=2))


if __name__=='__main__':
    main()
