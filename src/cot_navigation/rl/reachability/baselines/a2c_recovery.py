"""Resume the random-target N16 L6 actor from its 20k RLOO checkpoint."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .one_edge import Bank, Tokenizer, TransformerLM, atomic_json, next_logp, rename_training_batch, score


START = 20_000
END = 70_000


def new_actor(tok):
    return TransformerLM(len(tok), 6, 1, 128, 512, 4096, dropout=0)


@torch.no_grad()
def panel_predictions(model, panel):
    x, options, legal = (panel[k] for k in ('prompt', 'options', 'legal'))
    lp = torch.cat([next_logp(model, x[i:i+64], options[i:i+64]) for i in range(0,len(x),64)])
    prob = lp.double().exp()
    hit = legal.gather(1, lp.argmax(1, keepdim=True))[:,0]
    return (prob * legal).sum(1).clamp(0,1), hit


def cohort_counts(mass, hit, hard, correct):
    return dict(n=len(hit), originally_hard=int(hard.sum()), originally_correct=int(correct.sum()),
                hard_now_correct=int((hard & hit).sum()),
                hard_now_at_least_1pct=int((hard & (mass >= .01)).sum()),
                originally_correct_now_wrong=int((correct & ~hit).sum()),
                newly_below_1pct=int((~hard & (mass < .01)).sum()),
                hard_all_16_wrong_probability=float((1-mass[hard]).pow(16).mean()))


def reference(args):
    tok = Tokenizer(256, enable_stop=True)
    cfg = json.loads((args.source/'config.json').read_text())
    assert (cfg['objective'],cfg['uniform_targets'],cfg['rename_nodes'],cfg['n'],cfg['depth'],
            cfg['queries'],cfg['rollouts']) == ('rloo',True,True,16,6,64,16)
    assert cfg['dataset'] == hashlib.sha256((args.data/'manifest.json').read_bytes()).hexdigest()
    bank = Bank(args.data/'n16_train.npz',tok,'cpu',cfg['target_seeds']['train'])
    graph_ids = np.random.default_rng(3491).choice(len(bank.prompt)//8,128,replace=False)
    ids = (graph_ids[:,None]*8+np.arange(8)).flatten()
    options = bank.opts[ids]
    x, legal = rename_training_batch(bank.prompt[ids],options,bank.legal[ids],
                                     len(tok),torch.Generator().manual_seed(813))
    del bank
    panel = dict(prompt=x,options=options,legal=legal,ids=torch.from_numpy(ids))
    model = new_actor(tok).eval()
    rows = []
    for step in range(START,END+1,5000):
        path = args.source/f'milestone_{step}.pt'
        state = torch.load(path,map_location='cpu',weights_only=False)
        assert state['updates']==step
        model.load_state_dict(state['model'])
        mass,hit = panel_predictions(model,panel)
        if step == START:
            panel['hard'],panel['correct'] = mass < .01,hit
            assert int(panel['hard'].sum())==583 and int(hit.sum())==180
            panel['start_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            torch.save(panel,args.out/'panel.pt')
        row = dict(updates=step,cohort=cohort_counts(mass,hit,panel['hard'],panel['correct']))
        archived = json.loads((args.source/f'metrics_{step}.json').read_text())
        for split in ('uniform_val','uniform_test'):
            if split in archived:
                row[split] = archived[split]
        rows.append(row)
    atomic_json(args.out/'rloo_reference.json',rows)


def losses(lp, values, actions, rewards, beta):
    advantage = rewards - values.detach()[:,None]
    actor = -(lp.gather(1,actions)*advantage).mean()
    critic = (values-rewards.mean(1)).square().mean()
    entropy = -(lp.exp()*lp).sum(1).mean()
    return actor + .5*critic - beta*entropy


def train(args):
    tok = Tokenizer(256, enable_stop=True)
    panel = torch.load(args.panel,map_location='cuda',weights_only=False)
    path = args.source/f'milestone_{START}.pt'
    assert panel['start_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    cfg = json.loads((args.source/'config.json').read_text())
    assert cfg['dataset']==hashlib.sha256((args.data/'manifest.json').read_bytes()).hexdigest()
    torch.manual_seed(0)
    model = new_actor(tok).cuda()
    critic = torch.nn.Linear(model.d_model,1).cuda()
    torch.nn.init.zeros_(critic.weight)
    torch.nn.init.zeros_(critic.bias)
    state = torch.load(path,map_location='cpu',weights_only=False)
    model.load_state_dict(state['model'])
    opt = torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    opt.load_state_dict(state['optimizer'])
    assert {int(v['step']) for v in opt.state.values()} == {START}
    opt.add_param_group(dict(params=critic.parameters()))
    params = list(model.parameters())+list(critic.parameters())
    banks = {s:Bank(args.data/f'n16_{s}.npz',tok,'cuda',cfg['target_seeds'][s])
             for s in ('train','val','test')}
    train_bank = banks['train']
    rng = np.random.default_rng()
    rng.bit_generator.state = state['rng']
    rename_rng = torch.Generator(device='cuda')
    rename_rng.set_state(state['rename_rng'])
    torch.cuda.set_rng_state(state['action_rng'])
    updates, batches = state['updates'],state['batches']
    del state
    config = dict(cfg, objective='a2c',entropy_beta=args.entropy_beta,critic_weight=.5,
                  critic_initial_value=.5,source=str(path.resolve()),source_sha256=panel['start_sha256'],
                  panel=str(args.panel.resolve()),start_updates=START,max_updates=END,
                  git=subprocess.check_output(['git','-C',str(Path(__file__).resolve().parents[5]),'rev-parse','HEAD'],text=True).strip())
    atomic_json(args.out/'config.json',config)

    def assess():
        mass,hit = panel_predictions(model,panel)
        cohort = cohort_counts(mass,hit,panel['hard'],panel['correct'])
        row = dict(updates=updates,batches=batches,cohort=cohort,
                   uniform_val=score(model,banks['val'],len(tok)))
        if updates in (START,50_000,END):
            row['uniform_test'] = score(model,banks['test'],len(tok))
        if updates==START:
            assert cohort['hard_now_correct']==cohort['originally_correct_now_wrong']==0
            archived = json.loads((args.source/f'metrics_{START}.json').read_text())
            for split in ('uniform_val','uniform_test'):
                assert row[split]['source_change']==archived[split]['source_change']
        atomic_json(args.out/f'metrics_{updates}.json',row)
        print(json.dumps(dict(updates=updates,cohort=cohort)),flush=True)

    assess()
    started=time.monotonic()
    while updates<END:
        ids=torch.as_tensor(rng.choice(len(train_bank.prompt),64,replace=False),device='cuda')
        options=train_bank.opts[ids]
        x,legal=rename_training_batch(train_bank.prompt[ids],options,train_bank.legal[ids],len(tok),rename_rng)
        features=model(x,last_only=True,return_features=True)
        lp=model.lm_head(features)[:,0].float().gather(1,options).log_softmax(1)
        values=critic(features[:,0]).flatten().sigmoid()
        actions=lp.detach().exp().multinomial(16,replacement=True)
        rewards=legal.gather(1,actions).float()
        loss=losses(lp,values,actions,rewards,args.entropy_beta)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        updates+=1
        batches+=1
        if updates%200==0:
            print(json.dumps(dict(updates=updates,updates_s=(updates-START)/(time.monotonic()-started))),flush=True)
        if updates%1000==0:
            assess()
        if updates%5000==0:
            temp=args.out/'writing.pt'
            torch.save(dict(model=model.state_dict(),critic=critic.state_dict(),optimizer=opt.state_dict(),
                            updates=updates,batches=batches,rng=rng.bit_generator.state,
                            action_rng=torch.cuda.get_rng_state(),rename_rng=rename_rng.get_state()),temp)
            temp.replace(args.out/f'milestone_{updates}.pt')
    atomic_json(args.out/'complete.json',dict(updates=updates,batches=batches))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest='mode',required=True)
    for name in ('reference','train'):
        sub=subs.add_parser(name)
        for arg in ('source','data','out'):
            sub.add_argument('--'+arg,type=Path,required=True)
        if name=='train':
            sub.add_argument('--panel',type=Path,required=True)
            sub.add_argument('--entropy-beta',type=float,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    if args.mode=='reference':
        reference(args)
    else:
        train(args)
