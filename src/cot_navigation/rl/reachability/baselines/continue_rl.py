"""Continue the N16 pilot by actual optimizer updates, with four samples per query."""
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from .compare_copy import substitutions
from .pilot import ContextStore, Episode, Tokenizer, TransformerLM, evaluate, query


MILESTONES = (5000, 10000, 15000, 20000)


def encode_bank(store, tok, device):
    a = store.arrays
    nodes = a['node_token'].astype(np.int32) + tok.node_lo
    n, m = a['edge_src'].shape
    prompts = np.empty((n, 3*m+4), np.int32)
    prompts[:, :3*m:3] = tok.id('<EDGE>')
    prompts[:, 1:3*m:3] = np.take_along_axis(nodes, a['edge_src'].astype(int), axis=1)
    prompts[:, 2:3*m:3] = np.take_along_axis(nodes, a['edge_dst'].astype(int), axis=1)
    prompts[:, -4] = tok.id('<QUERY>')
    prompts[:, -3] = nodes[np.arange(n), a['s_topo']]
    prompts[:, -2] = nodes[np.arange(n), a['t_topo']]
    prompts[:, -1] = tok.id('|')
    opts = np.empty((n, nodes.shape[1]+2),np.int32)
    opts[:, :-2] = np.sort(nodes,axis=1)
    opts[:, -2:] = [tok.yes,tok.no]
    return tuple(torch.as_tensor(x,device=device,dtype=torch.long) for x in (prompts,opts))


def next_logp(model, tokens, options):
    logits = model(tokens,last_only=True)[:,0].float().gather(1,options)
    return logits.log_softmax(1)


def sample_batch(model, prompts, opts, get_query, tok, arm, alpha):
    """Identical histories share a forward; each of the four actions is sampled independently."""
    device = prompts.device
    logp = next_logp(model,prompts,opts)
    first = logp.detach().exp().multinomial(4,replacement=True)
    seq_lp = logp.gather(1,first).flatten()
    correct = opts.gather(1,first) == prompts[:, -3:-2]
    if arm == 'copy':
        return seq_lp, correct.float(), correct
    episodes = {}
    reused = {}
    for row,sibling in correct.nonzero().tolist():
        if row not in reused:
            reused[row] = get_query(row)
        e = Episode(reused[row])
        e.take(e.q.src,tok)
        episodes[4*row+sibling] = e
    live = list(episodes)
    prefix_rows = len(prompts)
    for _ in range(opts.shape[1]-2):
        if not live:
            break
        shared = {}
        inverse = []
        for item in live:
            key = (item//4, tuple(episodes[item].actions))
            inverse.append(shared.setdefault(key,len(shared)))
        local,history = zip(*shared)
        group = torch.tensor(local,device=device)
        tokens = torch.cat((prompts[group],torch.tensor(history,device=device)),1)
        options = opts[group]
        prefix_rows += len(shared)
        if prefix_rows > 256:
            # Bound retained activations on long DFS traversals. Recompute in backward.
            lp = checkpoint(next_logp,model,tokens,options,use_reentrant=False,preserve_rng_state=False)
        else:
            lp = next_logp(model,tokens,options)
        slots = torch.tensor(inverse,device=device)
        picked = lp.detach().exp()[slots].multinomial(1).flatten()
        seq_lp = seq_lp.index_add(0,torch.tensor(live,device=device),lp[slots,picked])
        still_live = []
        for item,token in zip(live,options[slots,picked].tolist()):
            e = episodes[item]
            e.take(token,tok)
            if e.pred is None and not e.error:
                still_live.append(item)
        live = still_live
    assert not live, 'legal N16 trajectory exceeded 17 actions'
    rewards = np.zeros(first.numel(),np.float32)
    for item,e in episodes.items():
        rewards[item] = e.reward(arm,alpha)
    return seq_lp, torch.as_tensor(rewards,device=device).view_as(first), correct


def objective(seq_lp, rewards):
    # Subtracting a within-group anchor also gives exactly zero for constant rewards.
    centered = rewards - rewards[:, :1]
    k = rewards.shape[1]
    if k < 2:
        raise ValueError("RLOO requires at least two rollouts per query")
    adv = (k*centered - centered.sum(1,keepdim=True))/(k-1)
    return -(seq_lp*adv.flatten()).mean(), (centered != 0).any(1)


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2))
    temp.replace(path)


def main():
    p=argparse.ArgumentParser()
    for key in ('data','pilot','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--resume', action='store_true')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=args.resume)
    old=json.loads((args.pilot/'config.json').read_text())
    assert old['arm'] in ('copy','B') and (args.pilot/'COMPLETE').read_text()=='2000'
    pilot_file=args.pilot/'latest.pt'
    pilot_sha=hashlib.sha256(pilot_file.read_bytes()).hexdigest()
    tok=Tokenizer(256,enable_stop=True)
    model=TransformerLM(len(tok),old['depth'],1,128,512,4096,dropout=0).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=old['lr'],weight_decay=0)
    latest=args.out/'latest.pt'
    blob=torch.load(latest if args.resume else pilot_file,map_location='cpu',weights_only=False)
    model.load_state_dict(blob['model'])
    opt.load_state_dict(blob['optimizer'])
    adam_steps={int(s['step']) for s in opt.state.values()}
    assert len(adam_steps)==1 and opt.param_groups[0]['lr']==3e-4
    updates=adam_steps.pop()
    previous=json.loads((args.pilot/'metrics.jsonl').read_text().splitlines()[-2])
    pilot_updates=previous['optimizer_updates']
    assert previous['step']==old['steps']==2000
    store=ContextStore(args.data)
    assert store.fingerprint==old['fingerprint']
    prompts,opts=encode_bank(store,tok,torch.device('cuda'))
    val=[query(store,i,tok) for i in store.indices('val')]
    for i in (0,len(store)//2,len(store)-1):
        reference=query(store,i,tok)
        assert prompts[i].tolist()==reference.prompt and opts[i].tolist()==reference.actions
    train=store.indices('train')
    pools=[train[store.arrays['label'][train]==label] for label in (0,1)]
    # New batch size begins a common continuation query stream on every arm.
    rng=np.random.default_rng(20261125)
    torch.cuda.manual_seed(20261126)
    batches=0
    arm=old['arm']
    alpha=old.get('alpha',.2)
    revision=subprocess.check_output(['git','-C',str(Path(__file__).resolve().parents[5]),'rev-parse','HEAD'],text=True).strip()
    config=dict(pilot=str(args.pilot),pilot_sha=pilot_sha,pilot_updates=pilot_updates,
                fingerprint=store.fingerprint,git=revision,depth=old['depth'],arm=arm,alpha=alpha,
                query_seed=20261125,action_seed=20261126,queries=64,group=4,lr=old['lr'],
                milestones=MILESTONES,precision='fp32',gpu=torch.cuda.get_device_name())
    if args.resume:
        assert blob['pilot_sha']==pilot_sha and blob['updates']==updates
        rng.bit_generator.state=blob['query_rng']
        torch.cuda.set_rng_state(blob['action_rng'])
        batches=blob['batches']
    else:
        assert updates==pilot_updates and blob['step']==2000
        atomic_json(args.out/'config.json',config)
    del blob
    def snapshot(milestone=False):
        temp=args.out/'writing.pt'
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),updates=updates,
                        batches=batches,query_rng=rng.bit_generator.state,
                        action_rng=torch.cuda.get_rng_state(),pilot_sha=pilot_sha),temp)
        if milestone:
            dest=args.out/f'milestone_{updates}.pt'
            temp.replace(dest)
            os.link(dest,temp)
        temp.replace(latest)
    def emit(event):
        print(json.dumps(dict(**event,updates=updates,batches=batches,unix_time=time.time())),flush=True)
    emit(dict(kind='ready',pilot_updates=pilot_updates))
    clock=time.monotonic()
    start_updates=updates
    start_batches=batches
    window_copies=window_groups=0
    while updates<MILESTONES[-1]:
        ids=rng.permutation(np.concatenate([rng.choice(pool,32,replace=False) for pool in pools]))
        index=torch.as_tensor(ids,device='cuda')
        lp,rewards,correct=sample_batch(model,prompts[index],opts[index],
                                        lambda row:query(store,int(ids[row]),tok),tok,arm,alpha)
        loss,groups=objective(lp,rewards)
        groups_count,copies=torch.stack((groups.sum(),correct.sum())).tolist()
        batches+=1
        window_copies+=copies
        window_groups+=groups_count
        if groups_count:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            updates+=1
        del lp,loss,rewards,groups,correct
        if batches%100==0:
            elapsed=time.monotonic()-clock
            emit(dict(kind='rate',seconds=elapsed,actual_per_second=(updates-start_updates)/elapsed,
                      batches_per_second=(batches-start_batches)/elapsed,
                      informative_query_groups=window_groups,correct_copies=window_copies))
            window_copies=window_groups=0
        if groups_count and updates in MILESTONES:
            result=substitutions(model,val)
            result['validation']=evaluate(model,val,tok,copy_only=arm=='copy')
            assert result['original_correct']==result['validation']['overall']['start_correct']
            result.update(updates=updates,batches=batches,query_exposures=32000+batches*64,
                          rollout_count=128000+batches*256)
            atomic_json(args.out/f'metrics_{updates}.json',result)
            snapshot(milestone=True)
            emit(dict(kind='milestone',correct=result['original_correct'],both=result['both_correct']))
        elif batches%500==0 or batches==1:
            snapshot()
    atomic_json(args.out/'complete.json',dict(updates=updates,batches=batches))


if __name__=='__main__':
    main()
