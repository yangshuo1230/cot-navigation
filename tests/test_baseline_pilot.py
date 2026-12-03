import pytest
import torch
import numpy as np
from types import SimpleNamespace

from cot_navigation.rl.reachability.baselines.pilot import Episode, Query, advantages, policy_loss, query, summary, rollout
from cot_navigation.rl.reachability.baselines.compare_copy import substitutions
from cot_navigation.rl.reachability.baselines.continue_rl import objective, sample_batch
from cot_navigation.models.transformer import TransformerLM
from cot_navigation.protocols.tokenizer import Tokenizer


tok = Tokenizer(256, enable_stop=True)
s, a, b, t, isolated = [tok.node_id(i) for i in range(5)]
adj = {s:{a,b}, a:set(), b:{t}, t:set(), isolated:set()}


def episode(goal, sequence):
    q = Query(0,[tok.id('<QUERY>'),s,goal,tok.id('|')],list(adj)+[tok.yes,tok.no],
              adj,s,goal,int(goal != isolated))
    e = Episode(q)
    for token in sequence:
        e.take(token,tok)
    return e


def test_prompt_ends_at_query_separator():
    arrays = {k: np.array(v) for k,v in dict(node_token=[list(range(16))],edge_src=[[0]],edge_dst=[[1]],
              s_topo=[0],t_topo=[1],label=[1]).items()}
    nodes = [tok.node_id(i) for i in range(16)]
    store = SimpleNamespace(arrays=arrays, node_vocab_ids=lambda i, tokenizer: nodes)
    q = query(store,0,tok)
    assert q.prompt[-4:] == [tok.id('<QUERY>'),nodes[0],nodes[1],tok.id('|')]
    assert len(q.actions) == 18 and q.src in q.actions


def test_reward_and_backtrack():
    yes = episode(t,[s,a,b,t,tok.yes])
    no = episode(isolated,[s,a,b,t,tok.no])
    wrong = episode(t,[s,a,b,b])
    assert yes.success and no.success and yes.correct_backtracks == 1
    assert yes.reward('A') == no.reward('B') == 1
    assert wrong.prefix == 3 and wrong.reward('A') == 0 and wrong.reward('B') == pytest.approx(.12)
    assert not episode(t,[tok.no]).success
    assert wrong.reward('B', .8) == pytest.approx(.48)
    assert yes.reward('B', .8) == 1.


def test_single_step_copy_and_source_substitutions():
    class Copier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(len(tok), 1)

        def forward(self, ids):
            return torch.nn.functional.one_hot(ids[:, -3:-2],len(tok)).float()

    model = Copier()
    nodes = [tok.node_id(i) for i in range(16)]
    q = Query(0,[tok.id('<QUERY>'),s,t,tok.id('|')],nodes+[tok.yes,tok.no],
              {n:set() for n in nodes},s,t,0)
    e, = rollout(model,[q],1,tok,greedy=True,copy_only=True)
    assert e.actions==[s] and e.reward('copy')==1 and e.error=='' and e.pred is None
    assert episode(t,[a]).reward('copy')==0
    stats = substitutions(model,[q])
    assert stats['original_correct']==1 and stats['output_changed']==stats['both_correct']==14


def test_copy_required_even_for_a_dead_end():
    q = Query(1,[tok.id('<QUERY>'),a,t,tok.id('|')],list(adj)+[tok.yes,tok.no],adj,a,t,0)
    missing, complete, early = [Episode(q) for _ in range(3)]
    missing.take(tok.no,tok)
    assert missing.error == 'wrong_start' and missing.reward('B') == 0
    complete.take(a,tok)
    assert complete.reward('B') == pytest.approx(.2 / len(adj)) and not complete.success
    complete.take(tok.no,tok)
    early.take(a,tok)
    early.take(tok.yes,tok)
    stats = summary([missing,complete,early])
    assert stats['start_copy_rate'] == 2 / 3 and stats['search_success_given_copy'] == .5
    assert complete.success and stats['joint'] == 1 / 3
    assert summary([missing])['search_success_given_copy'] is None


def test_loss_includes_first_error_and_excludes_prompt_and_padding():
    torch.manual_seed(7)
    m = TransformerLM(len(tok),2,1,16,32,64)
    eps = [episode(t,seq) for seq in ([s,a,b,t,tok.yes],[s,a,a],[s,b,t,tok.no],[a])]
    adv, diff = advantages(eps,'B')
    assert diff == 1 and abs(sum(adv)) < 1e-8
    lp = []
    for e in eps:
        prefix = e.q.prompt.copy()
        row = []
        for token in e.actions:
            logits = m(torch.tensor([prefix]))[0,-1,e.q.actions]
            row.append(logits.log_softmax(0)[e.q.actions.index(token)])
            prefix.append(token)
        lp.append(torch.stack(row).sum())
    expected = -(torch.tensor(adv,dtype=torch.float32)*torch.stack(lp)).mean()
    actual = policy_loss(m,eps,adv,tok)
    torch.testing.assert_close(actual,expected)
    before = m.embed.weight.detach().clone()
    actual.backward()
    torch.optim.SGD(m.parameters(),lr=.01).step()
    assert not torch.equal(before,m.embed.weight)


@pytest.mark.parametrize('arm,alpha',[('B',.2),('B',.8),('copy',None)])
def test_shared_histories_preserve_rloo_loss_and_gradients(monkeypatch,arm,alpha):
    paths=[[s,a,b,t,tok.yes],[s,a,a],[s,b,t,tok.no],[a]]
    if arm=='copy':
        paths=[path[:1] for path in paths]
    eps=[episode(t,path) for path in paths]
    q=eps[0].q
    picks=iter([[s,s,s,a],[a,a,b],[b,a,t],[t,tok.no],[tok.yes]])
    def sample(probs,count,replacement=False):
        return torch.tensor([q.actions.index(x) for x in next(picks)]).view(-1,count)
    monkeypatch.setattr(torch.Tensor,'multinomial',sample)
    torch.manual_seed(37)
    model=TransformerLM(len(tok),2,1,16,32,64)
    lp,reward,_=sample_batch(model,torch.tensor([q.prompt]),torch.tensor([q.actions]),
                              lambda _:q,tok,arm,alpha)
    assert reward.tolist()[0]==pytest.approx([e.reward(arm,alpha) for e in eps])
    actual,_=objective(lp,reward)
    adv,_=advantages(eps,arm,alpha)
    expected=policy_loss(model,eps,adv,tok)
    torch.testing.assert_close(actual,expected)
    for x,y in zip(torch.autograd.grad(actual,list(model.parameters())),
                   torch.autograd.grad(expected,list(model.parameters()))):
        torch.testing.assert_close(x,y,rtol=2e-5,atol=2e-6)
