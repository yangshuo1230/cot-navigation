"""Terminal-only GRPO for paired frontier SFT, using its original action vocabulary."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .dfs_grpo import BATCH, GROUP, QUERIES, SEED, Decoder, atomic, train_pass
from cot_navigation.data.reachability.frontier import Sampler, query, allowed, parents_of
from cot_navigation.data.reachability.dataset import ContextStore
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.models.transformer import TransformerLM


def score(q, tokens, tok, explicit):
    answer = tokens[-1] in (tok.no, tok.yes)
    correct = answer and ((tokens[-1] == tok.yes) == bool(q.label))
    history = []
    parents = parents_of(q) if explicit else None
    for token in tokens:
        if token not in allowed(q, history, tok, explicit, parents):
            return False, correct, False
        history.append(token)
    return bool(answer and correct), correct, answer


def rollout(decoder, qs, greedy=False):
    # Prefill one prompt length at a time while keeping GRPO question groups intact.
    seq = [None] * len(qs)
    old = []
    for n in sorted({len(q.prompt) for q in qs}):
        ids = [j for j,q in enumerate(qs) if len(q.prompt)==n]
        padded = ids + [ids[-1]] * (BATCH-len(ids))
        probes = [(qs[j].prompt,) for j in padded]
        actions = torch.tensor([qs[j].actions for j in padded],device='cuda')
        tokens, probs = decoder.generate(probes,greedy,actions=actions)
        for row,j in enumerate(ids):
            seq[j] = tokens[row]
        old.append((ids,probs[:len(ids)]))
    width = max(p.size(1) for _,p in old)
    lp = torch.zeros((len(qs),width),device='cuda')
    for ids,p in old:
        lp[ids,:p.size(1)] = p
    return seq,lp


def evaluate_policy(out, step, split, stores, tok, decoder, explicit):
    for n,store in stores.items():
        path=out/f'{split}_n{n}_{step:05}.json'
        if path.exists():continue
        ids=store.indices(split)
        if split=='val':
            rng=np.random.default_rng(SEED)
            ids=np.concatenate([rng.choice(ids[store.arrays['label'][ids]==y],64,replace=False) for y in (0,1)])
        rows=[]
        for off in range(0,len(ids),BATCH):
            sub=ids[off:off+BATCH]
            qs=[query(store,int(i),tok) for i in sub]
            tokens,_=rollout(decoder,qs,True)
            for i,q,t in zip(sub,qs,tokens):
                joint,answer,valid=score(q,t,tok,explicit)
                rows.append(dict(index=int(i),label=q.label,joint=bool(joint),answer=bool(answer),valid=bool(valid),length=len(t)))
        atomic(path,lambda p:p.write_text(json.dumps(dict(step=step,n=len(rows),joint=sum(r['joint'] for r in rows),rows=rows))))


def train(depth, protocol, parent, pools, out, end=50000, entropy_beta=0.):
    tok=Tokenizer(256,enable_stop=True)
    explicit=protocol=='explicit'
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    out.mkdir(parents=True,exist_ok=True)
    stores={n:ContextStore(p) for n,p in pools.items()}
    samplers={n:Sampler(s,'train',tok,SEED,True) for n,s in stores.items()}
    config=dict(protocol=protocol,depth=depth,parent=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
                pools={str(n):s.fingerprint for n,s in stores.items()},queries=QUERIES,rollouts=GROUP,passes=2,
                updates=end,seed=SEED,temperature=1,lr=1e-5,clip=.2,reward='whole_trajectory_legal_and_correct_answer',
                context=4096,curriculum=[[10000,1,0,0],[20000,.3,.7,0],[50000,.15,.15,.7]])
    if entropy_beta:config['entropy_beta']=entropy_beta
    cfg=out/'config.json'
    if cfg.exists():
        saved_config=json.loads(cfg.read_text())
        # Legacy runs stored a relative parent path. Its SHA-256 binds the weights.
        if not isinstance(saved_config.get('parent'),str) or {**saved_config,'parent':str(parent)}!=config:
            raise ValueError(f'Frontier GRPO resume configuration mismatch at {cfg}')
    else:atomic(cfg,lambda p:p.write_text(json.dumps(config,indent=2)))
    model=TransformerLM(len(tok),depth,1,128,512,4096,dropout=0).cuda().eval()
    ck=torch.load(parent,map_location='cpu',weights_only=False)
    assert (ck['updates'],ck['config']['protocol'],ck['config']['depth'],ck['config']['data'])==(40000,protocol,depth,stores[16].fingerprint)
    model.load_state_dict(ck['model'])
    opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=0.)
    step=batch=0
    saved=sorted(out.glob('grpo_?????.pt'))
    if saved:
        ck=torch.load(saved[-1],map_location='cpu',weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        step,batch=ck['step'],ck['batch']
    del ck
    policy=copy.deepcopy(model).to(torch.bfloat16).eval()
    decoder=Decoder(policy,tok)

    def evaluate(split):
        evaluate_policy(out, step, split, stores, tok, decoder, explicit)
    evaluate('val')
    if step==0:evaluate('test')
    while step<end:
        batch+=1
        rng=np.random.default_rng([SEED,batch])
        torch.manual_seed(SEED+batch)
        mix=next(stage[1:] for stage in config['curriculum'] if step<stage[0])
        sizes=rng.choice([16,32,64],QUERIES,p=mix)
        for n in set(sizes):samplers[n].rng=np.random.default_rng([SEED,batch,int(n)])
        questions=[samplers[n].question(j%2) for j,n in enumerate(sizes)]
        qs=[q for q in questions for _ in range(GROUP)]
        seq,old=rollout(decoder,qs)
        rewards=np.array([score(q,t,tok,explicit)[0] for q,t in zip(qs,seq)],dtype=float).reshape(QUERIES,GROUP)
        std=rewards.std(axis=1,keepdims=True)
        mixed=int((std>0).sum())
        entropy=None
        if mixed:
            advantage=((rewards-rewards.mean(axis=1,keepdims=True))/(std+1e-6)).flatten()
            prompts=[(q.prompt,) for q in qs]
            actions=[torch.tensor(q.actions,device='cuda') for q in qs]
            for _ in range(2):
                entropy=train_pass(model,opt,prompts,seq,old,advantage,tok,actions,entropy_beta)
                step+=1
            with torch.no_grad():
                for dest,src in zip(policy.parameters(),model.parameters(),strict=True):dest.copy_(src)
        if batch<=3 or batch%20==0:
            print('batch',batch,'updates',step,'mixed',mixed,'joint',rewards.mean(),'sizes',sizes.tolist(),'entropy',entropy,flush=True)
        if mixed and step%1000==0:
            atomic(out/f'grpo_{step:05}.pt',lambda p:torch.save(dict(step=step,batch=batch,model=model.state_dict(),optimizer=opt.state_dict()),p))
            evaluate('val')
    evaluate('test')


def cli(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('depth',type=int,choices=(6,12))
    parser.add_argument('protocol',choices=('implicit','explicit'))
    parser.add_argument('--end',type=int,choices=(20000,50000),default=50000)
    parser.add_argument('--entropy-beta',type=float,choices=(0.,.01),default=0.)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    for size in (16, 32, 64):
        parser.add_argument(f'--data-{size}', type=Path, required=True)
    a=parser.parse_args(argv)
    pools = {n: getattr(a, f'data_{n}') for n in (16, 32, 64)}
    train(a.depth, a.protocol, a.checkpoint.resolve(), pools, a.out, a.end, a.entropy_beta)
