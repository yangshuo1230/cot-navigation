"""Outcome GRPO on archived N64 DFS models, using the original semantic verifier."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from cot_navigation.config import load_config
from cot_navigation.data.reachability.dataset import ContextStore
from cot_navigation.models.transformer import build_model
from cot_navigation.protocols.clean_audit import audit_clean_trace
from cot_navigation.protocols.render import context_prompt
from cot_navigation.protocols.tokenizer import Tokenizer

QUERIES, GROUP = 8, 8
BATCH = QUERIES * GROUP
SEED = 9117


def question(store, index, tok):
    a = store.arrays
    nodes = store.node_vocab_ids(index, tok)
    edges = list(zip(a['edge_src'][index].tolist(), a['edge_dst'][index].tolist()))
    s, t = int(a['s_topo'][index]), int(a['t_topo'][index])
    adj = {v: set() for v in nodes}
    for u, v in edges:
        adj[nodes[u]].add(nodes[v])
    return (context_prompt(tok, nodes, edges, s, t), int(a['label'][index]),
            adj, nodes[s], nodes[t])


def verdict(q, tokens, protocol, tok):
    _, label, adj, src, dst = q
    answered = tokens[-1] in (tok.no, tok.yes)
    correct = answered and (tokens[-1] == tok.yes) == bool(label)
    trace = tokens[:-1] if answered else tokens
    check = audit_clean_trace(trace, label, protocol, adj, src, dst, tok,
                              budget_terminated=not answered)
    valid = answered and check['valid'] and not check['budget_terminated']
    return bool(valid and correct), bool(correct), bool(valid)


class Decoder:
    """Replay cached single-token forwards with fixed KV span buckets and live weights."""
    def __init__(self, model, tok):
        self.model = model
        self.tok = tok
        self.cache = model.new_cache(BATCH, 'cuda', torch.bfloat16)
        self.pos = torch.zeros((BATCH,1),dtype=torch.long,device='cuda')
        self.token = torch.zeros_like(self.pos)
        self.graphs = {}
        self.stop = tok.id('<STOP>')

    def decode(self, token, pos):
        bound = next(b for b in (512,1024,2048,4096) if b > pos)
        self.token.copy_(token[:,None])
        self.pos.fill_(pos)
        if bound not in self.graphs:
            self.cache.valid_length = bound
            def forward():
                return self.model(self.token,positions=self.pos,cache=self.cache,
                                  cache_mode='decode')[:,0].float()
            # Warm up outside capture; cache writes at the same position are idempotent.
            forward()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                logits = forward()
            self.graphs[bound] = graph, logits
        graph, logits = self.graphs[bound]
        graph.replay()
        return logits

    @torch.no_grad()
    def generate(self, qs, greedy=False, actions=None, limit=None):
        assert len(qs)==BATCH
        x=torch.tensor([q[0] for q in qs],device='cuda')
        n=x.size(1)
        pos=torch.arange(n,device='cuda').expand(BATCH,-1)
        self.cache.valid_length=n
        logits=self.model(x,positions=pos,cache=self.cache,cache_mode='prefill')[:,-1].float()
        width=min(self.model.max_seq_len-n,limit or self.model.max_seq_len)
        ids=torch.empty((BATCH,width),dtype=torch.long,device='cuda')
        old=torch.empty_like(ids,dtype=torch.float)
        done=torch.zeros(BATCH,dtype=torch.bool,device='cuda')
        lengths=torch.full((BATCH,),width,dtype=torch.long,device='cuda')
        pending=torch.zeros_like(done)
        for i in range(width):
            if actions is not None:
                logits=logits.gather(1,actions)
            lp=logits.log_softmax(-1)
            if actions is not None:
                pick=lp.argmax(-1) if greedy else (lp-torch.empty_like(lp).exponential_().log()).argmax(-1)
                action=actions.gather(1,pick[:,None]).flatten()
                chosen=lp.gather(1,pick[:,None]).flatten()
            else:
                action,chosen=self.full_action(lp,logits,pending,greedy)
            ids[:,i]=action
            old[:,i]=chosen
            terminal=(action==self.tok.yes)|(action==self.tok.no)|(action==self.tok.id('<EOS>'))
            lengths=torch.where(~done & terminal,i+1,lengths)
            done|=terminal
            if (i%8==7 and done.all().item()) or i+1==width:
                break
            pending=action==self.stop
            logits=self.decode(action,n+i)
        count=lengths.tolist()
        host=ids[:,:i+1].cpu().tolist()
        return [a[:l] for a,l in zip(host,count)],old[:,:i+1]

    def full_action(self,lp,logits,pending,greedy):
        ans=lp[:,[self.tok.no,self.tok.yes]].log_softmax(-1)
        if greedy:
            action=lp.argmax(-1)
            answer=ans.argmax(-1)
        else:
            action=(lp-torch.empty_like(lp).exponential_().log()).argmax(-1)
            answer=(ans-torch.empty_like(ans).exponential_().log()).argmax(-1)
        action=torch.where(pending,torch.where(answer==1,self.tok.yes,self.tok.no),action)
        return action,torch.where(pending,ans.gather(1,answer[:,None]).flatten(),lp.gather(1,action[:,None]).flatten())


def policy_entropy(log_probs):
    finite_log_probs=log_probs.masked_fill(torch.isneginf(log_probs),0.)
    return -(log_probs.exp()*finite_log_probs).sum(-1)


def train_pass(model,opt,qs,seq,old,adv,tok,actions=None,entropy_beta=0.):
    device = next(model.parameters()).device
    opt.zero_grad(set_to_none=True)
    entropy_sum=0.
    active=sorted(range(len(seq)) if entropy_beta else np.flatnonzero(adv),key=lambda j:len(seq[j]))
    lengths=sorted({len(qs[j][0]) for j in active})
    chunks=[]
    for length in lengths:
        group=[j for j in active if len(qs[j][0])==length]
        chunks.extend(group[k:k+4] for k in range(0,len(group),4))
    for js in chunks:
        n=len(qs[js[0]][0])
        width=max(len(seq[j]) for j in js)
        targets=torch.tensor([seq[j]+[tok.pad]*(width-len(seq[j])) for j in js],device=device)
        x=torch.cat((torch.tensor([qs[j][0] for j in js],device=device),targets[:,:-1]),1)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits=model(x)[:,n-1:].float()
        if actions is not None:
            mask=torch.zeros((len(js),logits.size(-1)),device=device,dtype=torch.bool)
            mask.scatter_(1,torch.stack([actions[j] for j in js]),True)
            logits=logits.masked_fill(~mask[:,None,:],float('-inf'))
            log_probs=logits.log_softmax(-1)
            lp=log_probs.gather(2,targets[:,:,None]).squeeze(2)
            lp=lp.masked_fill(targets==tok.pad,0.)
        else:
            log_probs=logits.log_softmax(-1)
            lp=log_probs.gather(2,targets[:,:,None]).squeeze(2)
            constrained=x[:,n-1:]==tok.id('<STOP>')
            answer_logits=logits[:,:,[tok.no,tok.yes]].log_softmax(-1)
            ans_lp=answer_logits.gather(2,(targets==tok.yes).long()[:,:,None]).squeeze(2)
            lp=torch.where(constrained,ans_lp,lp)
        lens=torch.tensor([len(seq[j]) for j in js],device=device)
        mask=torch.arange(width,device=device)[None,:]<lens[:,None]
        delta=torch.where(mask,lp-old[js,:width],0.)
        ratio=delta.clamp(-20,20).exp()
        a=torch.as_tensor(adv[js],dtype=torch.float32,device=device)[:,None]
        obj=torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a)
        if entropy_beta:
            entropy=policy_entropy(log_probs)
            if actions is None:
                entropy=torch.where(constrained,policy_entropy(answer_logits),entropy)
            obj=obj+entropy_beta*entropy
            entropy_sum+=(entropy.detach()*mask).sum(1).div(lens).sum()/BATCH
        (-(obj*mask).sum(1).div(lens).sum()/BATCH).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return float(entropy_sum)


def atomic(path,save):
    temp=path.with_suffix('.tmp')
    save(temp)
    temp.replace(path)


def validate_run_config(saved, current, *, continuing):
    # parent is a locator. Its independently calculated sha256 binds the weights.
    if not isinstance(saved.get('parent'), str):
        raise ValueError('DFS GRPO run config is missing the parent checkpoint path')
    expected = dict(current)
    if continuing and 'resume' not in expected and 'resume' in saved:
        # A local checkpoint supersedes the original branch initialization path.
        expected['resume'] = saved['resume']
    if {**saved, 'parent': current['parent']} != expected:
        raise ValueError('DFS GRPO resume configuration mismatch')


def main(args):
    if getattr(args, 'deterministic', False):
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
    ckpath = args.checkpoint.resolve()
    cfg = load_config([args.config])
    tok=Tokenizer.from_config(cfg)
    store=ContextStore(args.data)
    assert cfg.data.n_nodes==64 and cfg.protocol.name==args.protocol and cfg.model.layers==args.depth
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    model=build_model(cfg.model,len(tok),tok.pad).cuda().eval()
    ck=torch.load(ckpath,map_location='cpu',weights_only=False)
    assert ck['step']==300000
    model.load_state_dict(ck['model'])
    del ck
    opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=0.)
    step=batch=0
    saved=sorted(out.glob('grpo_?????.pt'))
    resume=saved[-1] if saved else args.resume
    if resume and not args.test_parent:
        if not saved:
            prior=json.loads((resume.parent/'config.json').read_text())
            assert prior['sha256']==hashlib.sha256(ckpath.read_bytes()).hexdigest() and prior['dataset']==store.fingerprint
        ck=torch.load(resume,map_location='cpu',weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        step,batch=ck['step'],ck['batch']
        del ck
    import copy
    policy=copy.deepcopy(model).to(torch.bfloat16).eval()
    decoder=Decoder(policy,tok)
    config=dict(protocol=args.protocol,depth=args.depth,parent=str(ckpath),sha256=hashlib.sha256(ckpath.read_bytes()).hexdigest(),
                dataset=store.fingerprint,queries=QUERIES,rollouts=GROUP,seed=SEED,temperature=1,clip=.2,
                passes=2,lr=1e-5,updates=args.end,reward='completed_semantic_valid_and_correct',context=4096)
    if args.entropy_beta:
        config['entropy_beta']=args.entropy_beta
    if args.resume:
        config['resume']=str(args.resume)
    stop_after = getattr(args, 'stop_after', None)
    if stop_after is not None and not (step < stop_after <= args.end and stop_after % 2 == 0):
        raise ValueError('--stop-after must be an even update after the saved step, up to --end')
    path=out/'config.json'
    if path.exists():
        validate_run_config(json.loads(path.read_text()), config, continuing=bool(saved))
    else:
        atomic(path,lambda p:p.write_text(json.dumps(config,indent=2)))
    train=store.indices('train')
    labels=store.arrays['label']
    pools=[train[labels[train]==label] for label in (0,1)]

    def sync():
        with torch.no_grad():
            for dest,src in zip(policy.parameters(),model.parameters(),strict=True):
                dest.copy_(src)

    def evaluate(step,split):
        path=out/f'{split}_{step:05}.json'
        if path.exists():return
        indices=store.indices(split)
        rng=np.random.default_rng(SEED)
        ids=np.concatenate([rng.choice(indices[labels[indices]==y],64,replace=False)
                            for y in (0,1)]) if split=='val' else indices
        rows=[]
        for off in range(0,len(ids),BATCH):
            sub=ids[off:off+BATCH]
            qs=[question(store,i,tok) for i in sub]
            seq,_=decoder.generate(qs,True)
            for i,q,t in zip(sub,qs,seq):
                joint,ans,valid=verdict(q,t,args.protocol,tok)
                rows.append(dict(index=int(i),label=q[1],joint=joint,answer=ans,valid=valid,length=len(t)))
        counts={key:sum(row[key] for row in rows) for key in ('joint','answer','valid')}
        atomic(path,lambda p:p.write_text(json.dumps(dict(step=step,n=len(rows),**counts,rows=rows))))
        print(split,step,len(rows),counts,flush=True)

    if args.test_parent:
        evaluate(0,'test')
        return
    evaluate(step,'val')
    while step<args.end:
        batch+=1
        rng=np.random.default_rng([SEED,batch])
        torch.manual_seed(SEED+batch)
        ids=np.concatenate([rng.choice(pool,QUERIES//2,replace=False) for pool in pools])
        qs=[question(store,i,tok) for i in ids for _ in range(GROUP)]
        seq,old=decoder.generate(qs)
        outcomes=np.array([verdict(q,t,args.protocol,tok) for q,t in zip(qs,seq)])
        r=outcomes[:,0].astype(float).reshape(QUERIES,GROUP)
        adv=((r-r.mean(1,keepdims=True))/(r.std(1,keepdims=True)+1e-6)).flatten()
        mixed=int((r.std(1)>0).sum())
        entropy=None
        if mixed:
            for _ in range(2):
                entropy=train_pass(model,opt,qs,seq,old,adv,tok,entropy_beta=args.entropy_beta)
                step+=1
            sync()
        if batch<=3 or batch%20==0:
            print('batch',batch,'updates',step,'mixed',mixed,'joint',r.mean(),'answer',outcomes[:,1].mean(),'max_tokens',max(map(len,seq)),'time',time.time(),'entropy',entropy,flush=True)
        if mixed and (step % 1000 == 0 or step == stop_after):
            atomic(out/f'grpo_{step:05}.pt',lambda p:torch.save(dict(step=step,batch=batch,model=model.state_dict(),optimizer=opt.state_dict()),p))
            if step % 1000 == 0:
                evaluate(step,'val')
            if step == stop_after and step < args.end:
                return
    evaluate(step,'test')


def cli(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('protocol',choices=['dfs_nodes','dfs_nodes_backtrack','dfs_state'])
    parser.add_argument('depth',type=int,choices=[6,12])
    parser.add_argument('out')
    parser.add_argument('--end',type=int,choices=(10000,20000,50000),default=10000)
    parser.add_argument('--entropy-beta',type=float,choices=(0.,.01),default=0.)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--test-parent',action='store_true')
    parser.add_argument('--deterministic', action='store_true', help='Use deterministic PyTorch kernels for exact replay')
    parser.add_argument('--stop-after', type=int, help='Save and exit at this optimizer step while preserving the full run configuration')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    main(parser.parse_args(argv))
