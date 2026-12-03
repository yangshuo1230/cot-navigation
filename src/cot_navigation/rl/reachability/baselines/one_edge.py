"""Given the start, select any outgoing neighbor using one on-policy action."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .continue_rl import MILESTONES, atomic_json, encode_bank, next_logp, objective
from cot_navigation.data.reachability.graph import sample_edges, structure_hash
from .pilot import ContextStore, Tokenizer, TransformerLM


def new_graph(rng, seen):
    while True:
        edges = sample_edges(2,4,16,rng,'multiscale_dag_v1')
        key = structure_hash(2,4,edges)
        if key not in seen:
            seen.add(key)
            break
    edges = np.array(edges)[rng.permutation(16)]
    return rng.choice(256,8,replace=False), edges[:,0], edges[:,1], key


def make_queries(adj,rng):
    n=len(adj)
    eligible=adj.any(1)[:,None] & ~np.eye(n,dtype=bool)
    pairs=[]
    for neighbors in (True, False):
        pool=np.argwhere(eligible & (adj==neighbors))
        pairs.extend(pool[rng.choice(len(pool),4,replace=False)].tolist())
    return np.array(pairs)[rng.permutation(8)]


def alternate_source(adj,s,t):
    # No node can pass both prompts by remaining the selected answer.
    valid=adj.any(1) & ~np.any(adj & adj[s],axis=1)
    valid[[s,t]]=False
    choices=np.flatnonzero(valid)
    return int(choices[0]) if len(choices) else -1


def prepare(args):
    store=ContextStore(args.data)
    args.out.mkdir(parents=True,exist_ok=False)
    manifest={'n16_graph_source':store.fingerprint,'graph_seed':20261127,'query_seed':20261128,'splits':{}}
    for n in (8,16):
        seen=set()
        rng=np.random.default_rng(20261127)
        for code,split in enumerate(('val','test','train')):
            ids=store.indices(split)
            graph_rows=ids[::8]
            assert np.array_equal(store.arrays['graph_id'][ids].reshape(-1,8),
                                  np.repeat(store.arrays['graph_id'][graph_rows,None],8,axis=1))
            count=len(graph_rows)
            nodes=np.empty((count,n),np.int16)
            edges=np.empty((count,2,2*n),np.int16)
            sources=np.empty((count,8,2),np.int16)
            alt=np.full((count,8),-1,np.int16)
            keys=np.empty(count,np.uint64)
            qrng=np.random.default_rng([20261128,n,code])
            for g,i in enumerate(graph_rows):
                if n==8:
                    names,us,vs,key=new_graph(rng,seen)
                else:
                    names,us,vs,key=(store.arrays[k][i] for k in ('node_token','edge_src','edge_dst','struct_hash'))
                    assert int(key) not in seen
                    seen.add(int(key))
                adj=np.zeros((n,n),dtype=bool)
                adj[us,vs]=True
                assert adj.sum()==2*n
                nodes[g],edges[g,0],edges[g,1],keys[g]=names,us,vs,key
                pairs=make_queries(adj,qrng)
                sources[g]=pairs
                if split!='train':
                    alt[g]=[alternate_source(adj,s,t) for s,t in pairs]
            path=args.out/f'n{n}_{split}.npz'
            np.savez_compressed(path,nodes=nodes,edges=edges,queries=sources,alt=alt,keys=keys)
            manifest['splits'][path.name]=dict(graphs=count,queries=count*8,
                                    sha=hashlib.sha256(path.read_bytes()).hexdigest())
            print(n,split,count,flush=True)
    atomic_json(args.out/'manifest.json',manifest)


def uniform_targets(sources, n, seed):
    draws = np.random.default_rng(seed).integers(n-1, size=sources.shape)
    return draws + (draws >= sources)


class Bank:
    def __init__(self,path,tok,device,uniform_target_seed=None):
        manifest=json.loads((path.parent/'manifest.json').read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['splits'][path.name]['sha']
        with np.load(path) as blob:
            nodes,edges,queries,alt=(blob[k] for k in ('nodes','edges','queries','alt'))
        n=nodes.shape[1]
        if uniform_target_seed is not None:
            queries[:,:,1] = uniform_targets(queries[:,:,0], n, uniform_target_seed)
            if (alt >= 0).any():
                for i, (us, vs) in enumerate(edges):
                    adjacency = np.zeros((n,n), dtype=bool)
                    adjacency[us,vs] = True
                    alt[i] = [alternate_source(adjacency,s,t) for s,t in queries[i]]
        a={'node_token':nodes.repeat(8,axis=0),'edge_src':edges[:,0].repeat(8,axis=0),
           'edge_dst':edges[:,1].repeat(8,axis=0),'s_topo':queries[:,:,0].flatten(),
           't_topo':queries[:,:,1].flatten()}
        prompts,opts=encode_bank(SimpleNamespace(arrays=a),tok,device)
        self.prompt=torch.cat((prompts,prompts[:,-3:-2]),dim=1)
        self.opts=opts[:,:n].contiguous()
        # Output indices follow sorted random token IDs, independently of topology.
        g=np.arange(len(nodes))
        rank=np.argsort(np.argsort(nodes,axis=1),axis=1)
        adj=np.zeros((len(nodes),n,n),dtype=bool)
        adj[g[:,None],edges[:,0],rank[g[:,None],edges[:,1]]]=True
        s,t=queries[:,:,0],queries[:,:,1]
        legal=adj[g[:,None],s].reshape(-1,n)
        self.legal=torch.as_tensor(legal,device=device)
        target=rank[g[:,None],t].flatten()
        self.goal_neighbor_np=legal[np.arange(len(legal)),target]
        assert legal.any(1).all() and np.all(s != t)
        if uniform_target_seed is None:
            assert self.goal_neighbor_np.sum()*2==len(legal)
        self.goal_neighbor=torch.as_tensor(self.goal_neighbor_np,device=device)
        if (alt>=0).any():
            self.alt_valid=torch.as_tensor(alt.flatten()>=0,device=device)
            ix=alt.clip(min=0)
            self.alt_token=torch.as_tensor((nodes[g[:,None],ix]+tok.node_lo).flatten(),device=device)
            self.alt_legal=torch.as_tensor(adj[g[:,None],ix].reshape(-1,n),device=device)
            self.hub=torch.as_tensor(np.repeat(adj.sum(axis=1).argmax(1),8),device=device)


def rename_prompt(prompt, options, permutation, vocab_size):
    # permutation maps old candidate indices to new indices in the same token set.
    mapping = torch.arange(vocab_size, device=prompt.device).expand(len(prompt), -1)
    mapping = mapping.scatter(1, options, options.gather(1, permutation))
    return mapping.gather(1, prompt)


def rename_training_batch(prompt, options, legal, vocab_size, generator):
    permutation = torch.rand(options.shape, device=options.device, generator=generator).argsort(1)
    return (rename_prompt(prompt, options, permutation, vocab_size),
            torch.empty_like(legal).scatter_(1, permutation, legal))


@torch.no_grad()
def score(model,bank,rename_vocab_size=None):
    picks=[]; alternate=[]
    legal_mass = []
    top_probs = []
    for i in range(0,len(bank.prompt),64):
        rows=slice(i,i+64)
        x=bank.prompt[rows]
        logp = next_logp(model,x,bank.opts[rows])
        top_logp, top_id = logp.max(1)
        picks.append(top_id)
        top_probs.append(top_logp.exp())
        legal_mass.append((logp.exp() * bank.legal[rows]).sum(1))
        alt=x.clone()
        alt[:,-4]=bank.alt_token[rows]
        alt[:,-1]=bank.alt_token[rows]
        alternate.append(next_logp(model,alt,bank.opts[rows]).argmax(1))
    picks=torch.cat(picks)
    alt=torch.cat(alternate)
    hit=bank.legal.gather(1,picks[:,None]).flatten()
    alt_hit=bank.alt_legal.gather(1,alt[:,None]).flatten()
    degree=bank.legal.sum(1)
    result={}
    copied = bank.opts.gather(1,picks[:,None]).flatten() == bank.prompt[:,-3]
    result['goal_copy'] = dict(n=len(hit), copied=int(copied.sum()), copied_correct=int((copied & hit).sum()))
    mass = torch.cat(legal_mass).clamp(0, 1)
    wrong = mass[~hit]
    top_wrong = torch.cat(top_probs)[~hit]
    result['errors'] = dict(n=len(wrong), legal_mass_mean=float(wrong.mean()) if len(wrong) else None,
                            legal_mass_median=float(wrong.median()) if len(wrong) else None,
                            legal_mass_below_1pct=int((wrong < .01).sum()),
                            top_wrong_at_least_90pct=int((top_wrong >= .9).sum()))
    result['policy'] = dict(expected_reward=float(mass.mean()), mixed_probability={
        str(k): float((1 - mass.pow(k) - (1-mass).pow(k)).mean()) for k in (4, 16)})
    for label,mask in [('all',degree>0),('goal_non_neighbor',~bank.goal_neighbor),
                       ('goal_neighbor',bank.goal_neighbor),('multi_neighbor',degree>1)]:
        if mask.any():
            result[label]=dict(n=int(mask.sum()),hits=int(hit[mask].sum()),
                               random=float(degree[mask].float().mean()/bank.opts.shape[1]),
                               copy_target=float(bank.goal_neighbor[mask].float().mean()),
                               max_indegree=float(bank.legal.gather(1,bank.hub[:,None]).flatten()[mask].float().mean()))
    result['source_change']=dict(n=int(bank.alt_valid.sum()),
                                both_legal=int((bank.alt_valid & hit & alt_hit).sum()),
                                changed=int((bank.alt_valid & (picks!=alt)).sum()))
    if rename_vocab_size is not None:
        # Match the original audit: four fixed cyclic relabelings per graph.
        rng = np.random.default_rng(191)
        graph_count, n = len(picks) // 8, bank.opts.shape[1]
        same_id = same_node = 0
        for _ in range(4):
            order = rng.random((graph_count, n)).argsort(axis=1)
            perm = np.empty_like(order)
            np.put_along_axis(perm, order, np.roll(order, 1, axis=1), axis=1)
            perm = torch.as_tensor(perm, device=picks.device).repeat_interleave(8, 0)
            for i in range(0, len(picks), 64):
                rows = slice(i, i+64)
                opts = bank.opts[rows]
                x = rename_prompt(bank.prompt[rows], opts, perm[rows], rename_vocab_size)
                new_pick = next_logp(model, x, opts).argmax(1)
                same_id += int((new_pick == picks[rows]).sum())
                same_node += int((new_pick == perm[rows].gather(1, picks[rows,None]).flatten()).sum())
        result['renaming'] = dict(n=4*len(picks), same_id=same_id, same_node=same_node)
    return result


def exact_reward_loss(logp, legal):
    return -(logp.exp() * legal).sum(1).mean()


def log_legal_mass_loss(logp, legal):
    return -logp.masked_fill(~legal, -torch.inf).logsumexp(dim=1).mean()


def train(args):
    args.out.mkdir(parents=True,exist_ok=False)
    tok=Tokenizer(256,enable_stop=True)
    torch.manual_seed(0)
    model=TransformerLM(len(tok),args.depth,1,128,512,4096,dropout=0).cuda()
    sha=hashlib.sha256()
    for p in model.parameters(): sha.update(p.detach().cpu().numpy().tobytes())
    target_seeds = dict(train=20261130, val=20261201, test=20261202) if args.uniform_targets else {}
    banks={s:Bank(args.data/f'n{args.n}_{s}.npz',tok,'cuda',target_seeds.get(s) if s=='train' else None)
           for s in ('train','val','test')}
    uniform_eval = {s:Bank(args.data/f'n{args.n}_{s}.npz',tok,'cuda',target_seeds[s])
                    for s in ('val','test') if args.uniform_targets}
    enumerated = args.exact_reward or args.log_legal_mass
    config = dict(n=args.n,depth=args.depth,seed=0,initial=sha.hexdigest(),
                dataset=hashlib.sha256((args.data/'manifest.json').read_bytes()).hexdigest(),
                git=subprocess.check_output(['git','-C',str(Path(__file__).resolve().parents[5]),'rev-parse','HEAD'],text=True).strip(),queries=64,
                objective='log_legal_mass' if args.log_legal_mass else ('exact_reward' if args.exact_reward else 'rloo'),
                rollouts=None if enumerated else args.rollouts,
                uniform_targets=args.uniform_targets, target_seeds=target_seeds,
                train_goal_neighbor_fraction=float(banks['train'].goal_neighbor_np.mean()),
                max_updates=args.max_updates,lr=3e-4,warmup_updates=100,weight_decay=0,
                rename_nodes=args.rename_nodes,rename_seed=191 if args.rename_nodes else None)
    bank=banks['train']
    pools=[np.flatnonzero(bank.goal_neighbor_np==v) for v in [False,True]]
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=0.)
    rng=np.random.default_rng(20261129)
    rename_rng = torch.Generator(device='cuda').manual_seed(191) if args.rename_nodes else None
    torch.cuda.manual_seed(789)
    updates=batches=0
    if args.resume_from is not None:
        previous = json.loads((args.resume_from.parent/'config.json').read_text())
        previous.setdefault('objective', 'rloo')
        previous.setdefault('uniform_targets', False)
        previous.setdefault('target_seeds', {})
        for key in ('n','depth','initial','dataset','queries','objective','rollouts','lr',
                    'warmup_updates','weight_decay','rename_nodes','rename_seed','uniform_targets','target_seeds'):
            if previous[key] != config[key]:
                raise ValueError(f'Checkpoint configuration mismatch for {key}')
        state = torch.load(args.resume_from, map_location='cpu', weights_only=False)
        updates, batches = state['updates'], state['batches']
        if not 0 < updates < args.max_updates:
            raise ValueError('Resume target must exceed the checkpoint update count')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        if {int(slot['step']) for slot in opt.state.values()} != {updates}:
            raise ValueError('Optimizer steps disagree with checkpoint updates')
        rng.bit_generator.state = state['rng']
        torch.cuda.set_rng_state(state['action_rng'])
        if rename_rng is not None:
            rename_rng.set_state(state['rename_rng'])
        config.update(resume_from=str(args.resume_from.resolve()), start_updates=updates)
        del state
    atomic_json(args.out/'config.json', config)
    start_updates, start_batches = updates, batches
    mixed_queries = torch.zeros((), dtype=torch.long, device='cuda')
    start=time.monotonic()
    def assess():
        vocab_size = len(tok) if args.rename_nodes else None
        metrics=dict(updates=updates,batches=batches,val=score(model,banks['val'],vocab_size))
        if updates in (20000,50000,args.max_updates): metrics['test']=score(model,banks['test'],vocab_size)
        for split, eval_bank in uniform_eval.items():
            if split in metrics:
                metrics['uniform_'+split] = score(model,eval_bank,vocab_size)
        atomic_json(args.out/f'metrics_{updates}.json',metrics)
        print(json.dumps(dict(kind='evaluation',updates=updates,all=metrics['val']['all'])),flush=True)
    assess()
    while updates<args.max_updates:
        if args.uniform_targets:
            ids = rng.choice(len(bank.prompt),64,replace=False)
        else:
            ids=rng.permutation(np.concatenate([rng.choice(p,32,replace=False) for p in pools]))
        ids=torch.as_tensor(ids,device='cuda')
        prompt, options, legal = bank.prompt[ids], bank.opts[ids], bank.legal[ids]
        if rename_rng is not None:
            prompt, legal = rename_training_batch(prompt, options, legal, len(tok), rename_rng)
        lp=next_logp(model,prompt,options)
        if enumerated:
            loss = log_legal_mass_loss(lp, legal) if args.log_legal_mass else exact_reward_loss(lp, legal)
            informative = True
        else:
            actions = lp.detach().exp().multinomial(args.rollouts, replacement=True)
            rewards = legal.gather(1, actions).float()
            loss, groups = objective(lp.gather(1, actions).flatten(), rewards)
            mixed_queries += groups.sum()
            informative = bool(groups.any())
        batches+=1
        if informative:
            opt.param_groups[0]['lr']=3e-4*min((updates+1)/100,1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            updates+=1
        if (batches-start_batches)%200==0:
            rate = dict(kind='rate',updates=updates,batches=batches,updates_s=(updates-start_updates)/(time.monotonic()-start))
            if not enumerated:
                rate['mixed_query_fraction'] = mixed_queries.item() / (len(ids) * 200)
                mixed_queries.zero_()
            print(json.dumps(rate),flush=True)
        if not informative:
            continue
        save = updates in (2000,*MILESTONES,args.max_updates) or updates % 5000 == 0
        if save or ((args.resume_from is not None or args.uniform_targets) and updates % 1000 == 0):
            assess()
        if save:
            temp=args.out/'writing.pt'
            torch.save(dict(updates=updates,batches=batches,model=model.state_dict(),optimizer=opt.state_dict(),
                            rng=rng.bit_generator.state,action_rng=torch.cuda.get_rng_state(),
                            rename_rng=rename_rng.get_state() if rename_rng is not None else None),temp)
            temp.replace(args.out/f'milestone_{updates}.pt')
    atomic_json(args.out/'complete.json',dict(updates=updates,batches=batches))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    subs=parser.add_subparsers(dest='mode',required=True)
    for mode,fn in [('prepare',prepare),('train',train)]:
        sub=subs.add_parser(mode)
        sub.set_defaults(fn=fn)
        sub.add_argument('--data',required=True,type=Path)
        sub.add_argument('--out',required=True,type=Path)
        if mode=='train':
            sub.add_argument('--resume-from',type=Path)
            sub.add_argument('--max-updates',type=int,default=20000)
            estimation = sub.add_mutually_exclusive_group()
            estimation.add_argument('--rollouts',type=int,choices=[4,16],default=4)
            estimation.add_argument('--exact-reward',action='store_true')
            estimation.add_argument('--log-legal-mass',action='store_true')
            sub.add_argument('--rename-nodes',action='store_true')
            sub.add_argument('--uniform-targets',action='store_true')
            sub.add_argument('--depth',type=int,choices=[6,12],required=True)
            sub.add_argument('--n',type=int,choices=[8,16],required=True)
    args=parser.parse_args()
    args.fn(args)
