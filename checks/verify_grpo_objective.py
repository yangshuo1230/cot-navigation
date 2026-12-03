"""CPU cross-check of the migrated batched GRPO update against a per-token objective."""
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.rl.reachability.dfs_grpo import BATCH, train_pass
from compare_training import digest


def distributions(model, prompt, generated, options, tok):
    x = torch.tensor([prompt + generated[:-1]])
    logits = model(x)[0, len(prompt)-1:]
    for i, token in enumerate(generated):
        if options is not None:
            allowed = options
        elif i and generated[i-1] == tok.id('<STOP>'):
            allowed = [tok.no,tok.yes]
        else:
            allowed = list(range(logits.shape[-1]))
        lp = logits[i,allowed].log_softmax(0)
        yield lp[allowed.index(token)], -(lp.exp()*lp).sum()


def scalar_update(model,opt,prompts,traces,actions,old,adv,tok,beta):
    opt.zero_grad(set_to_none=True)
    objective = []
    entropies = []
    for i,(q,seq) in enumerate(zip(prompts,traces,strict=True)):
        terms, ent = [], []
        for j,(lp,h) in enumerate(distributions(model,q[0],seq,actions[i] if actions else None,tok)):
            ratio = (lp-old[i,j]).clamp(-20,20).exp()
            clipped = torch.clamp(ratio,min=.8,max=1.2)
            terms.append(torch.minimum(ratio*adv[i],clipped*adv[i])+beta*h)
            ent.append(h)
        objective.append(torch.stack(terms).mean())
        entropies.append(torch.stack(ent).mean())
    (-torch.stack(objective).mean()).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return torch.stack(entropies).mean().item() if beta else 0.


def case(restricted,beta):
    torch.manual_seed(203)
    tok = Tokenizer(8,enable_stop=True)
    policy = nn.Sequential(nn.Embedding(len(tok),12),nn.Linear(12,len(tok)))
    reference = copy.deepcopy(policy)
    opts = [torch.optim.AdamW(m.parameters(),lr=.0001,weight_decay=.01) for m in (policy,reference)]
    rewards = np.array([[float(i<k) for i in range(8)] for k in (0,1,2,3,4,5,7,8)])
    adv = ((rewards-rewards.mean(1,keepdims=True))/(rewards.std(1,keepdims=True)+1e-6)).reshape(-1)
    assert len(adv)==BATCH and {-1,0,1}==set(np.sign(adv))
    prompts, seq, options = [], [], []
    for i in range(BATCH):
        node = tok.node_id(i%8)
        answer = tok.label_id(i%2)
        q = [tok.id('<QUERY>')] + [node]*(1+i%3)
        body = [node]*(i%4)
        if i%3==0 and not restricted:
            body += [tok.id('<STOP>')]
        seq.append(body+[answer])
        prompts.append((q,))
        options.append([node,tok.no,tok.yes])
    old = torch.zeros((BATCH,max(map(len,seq))))
    scales = (.67,1.,1.45)
    with torch.no_grad():
        for i,trace in enumerate(seq):
            for j,(lp,_) in enumerate(distributions(policy,prompts[i][0],trace,options[i] if restricted else None,tok)):
                old[i,j] = lp-math.log(scales[(i+j)%3])
    errors = dict(gradient=0.,parameter=0.,adam_moment=0.,entropy=0.)
    for _ in range(2):
        got = train_pass(policy,opts[0],prompts,seq,old,adv,tok,
                         [torch.tensor(x) for x in options] if restricted else None,beta)
        expected = scalar_update(reference,opts[1],prompts,seq,options if restricted else None,old,adv,tok,beta)
        errors['entropy'] = max(errors['entropy'],abs(got-expected))
        assert math.isclose(got,expected,abs_tol=2e-6)
        for a,b in zip(policy.parameters(),reference.parameters(),strict=True):
            pairs = [('gradient',a.grad,b.grad),('parameter',a,b)]
            for key in ('exp_avg','exp_avg_sq'):
                pairs.append(('adam_moment',opts[0].state[a][key],opts[1].state[b][key]))
            for key,left,right in pairs:
                errors[key]=max(errors[key],(left-right).detach().abs().max().item())
                torch.testing.assert_close(left,right,atol=3e-7,rtol=1e-5)
    return dict(restricted=restricted,entropy_beta=beta,updates=2,trajectories=BATCH,
                max_abs_errors=errors,model_sha256=digest(policy.state_dict()),adam_sha256=digest(opts[0].state_dict()))


if __name__ == '__main__':
    torch.set_num_threads(1)
    print(json.dumps([case(r,b) for r in (False,True) for b in (0.,.01)],indent=2))
