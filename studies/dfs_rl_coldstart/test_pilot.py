import pytest
import torch

from pilot import Episode, Query, advantages, policy_loss
from cot_navigation.models.transformer import TransformerLM
from cot_navigation.protocols.tokenizer import Tokenizer


tok = Tokenizer(256, enable_stop=True)
s, a, b, t, isolated = [tok.node_id(i) for i in range(5)]
adj = {s:{a,b}, a:set(), b:{t}, t:set(), isolated:set()}


def episode(goal, sequence):
    q = Query(0,[tok.id('<QUERY>'),s,goal,tok.id('|'),s],list(adj)+[tok.yes,tok.no],
              adj,s,goal,int(goal != isolated))
    e = Episode(q)
    for token in sequence:
        e.take(token,tok)
    return e


def test_reward_and_backtrack():
    yes = episode(t,[a,b,t,tok.yes])
    no = episode(isolated,[a,b,t,tok.no])
    wrong = episode(t,[a,b,b])
    assert yes.success and no.success and yes.correct_backtracks == 1
    assert yes.reward('A') == no.reward('B') == 1
    assert wrong.prefix == 2 and wrong.reward('A') == 0 and wrong.reward('B') == pytest.approx(.1)
    assert not episode(t,[tok.no]).success


def test_loss_includes_first_error_and_excludes_prompt_and_padding():
    torch.manual_seed(7)
    m = TransformerLM(len(tok),2,1,16,32,64)
    eps = [episode(t,seq) for seq in ([a,b,t,tok.yes],[a,a],[b,t,tok.no],[tok.yes])]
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
