import hashlib
import json

import numpy as np
import torch

from cot_navigation.rl.reachability.baselines.continue_rl import objective
from cot_navigation.rl.reachability.baselines.one_edge import Bank, alternate_source, exact_reward_loss, make_queries, new_graph, rename_training_batch, uniform_targets
from cot_navigation.rl.reachability.baselines.pilot import Tokenizer


def test_edge_bank_matches_physical_edges_after_renaming(tmp_path):
    rng=np.random.default_rng(37)
    nodes,us,vs,_=new_graph(rng,set())
    adj=np.zeros((8,8),bool)
    adj[us,vs]=True
    pairs=make_queries(adj,rng)
    alt=np.array([alternate_source(adj,s,t) for s,t in pairs])
    path=tmp_path/'n8_val.npz'
    np.savez(path,nodes=nodes[None],edges=np.array([[us,vs]]),queries=pairs[None],alt=alt[None])
    (tmp_path/'manifest.json').write_text(json.dumps({'splits':{path.name:{
        'sha':hashlib.sha256(path.read_bytes()).hexdigest()}}}))
    tok=Tokenizer(256,enable_stop=True)
    bank=Bank(path,tok,'cpu')
    assert bank.goal_neighbor.sum()==4 and torch.all(bank.legal.any(1))
    random_bank = Bank(path,tok,'cpu',uniform_target_seed=18)
    assert torch.equal(random_bank.legal,bank.legal)
    assert torch.equal(random_bank.prompt[:,:-3],bank.prompt[:,:-3])
    new_targets = uniform_targets(pairs[:,0],8,18)
    for i, (s,t) in enumerate(zip(pairs[:,0],new_targets)):
        assert s != t and random_bank.prompt[i,-3] == tok.node_id(int(nodes[t]))
        assert bool(random_bank.goal_neighbor[i]) == adj[s,t]
        other = alternate_source(adj,s,t)
        assert bool(random_bank.alt_valid[i]) == (other >= 0)
        if other >= 0:
            assert random_bank.alt_token[i] == tok.node_id(int(nodes[other]))
    for i,(s,t) in enumerate(pairs):
        names=[tok.node_id(int(x)) for x in nodes]
        assert bank.prompt[i,-5:].tolist()==[tok.id('<QUERY>'),names[s],names[t],tok.id('|'),names[s]]
        assert bank.opts[i].tolist()==sorted(names)
        assert set(bank.opts[i][bank.legal[i]].tolist())=={names[v] for v in vs[us==s]}
        if alt[i]>=0:
            assert bank.alt_token[i]==names[alt[i]]
            assert not (bank.alt_legal[i] & bank.legal[i]).any()

    generator = torch.Generator().manual_seed(191)
    for _ in range(2):
        renamed, legal = rename_training_batch(bank.prompt, bank.opts, bank.legal, len(tok), generator)
        assert (renamed != bank.prompt).any()
        for i, row in enumerate(renamed):
            original = bank.prompt[i].tolist()
            mapping = dict(zip(original, row.tolist()))
            assert [mapping[x] for x in original] == row.tolist()
            assert sorted(mapping[x] for x in names) == sorted(names)
            for marker in ('<EDGE>', '<QUERY>', '|'):
                assert mapping[tok.id(marker)] == tok.id(marker)
            edges = row[:-5].reshape(-1, 3)
            neighbors = edges[edges[:,1] == row[-1], 2]
            assert set(bank.opts[i, legal[i]].tolist()) == set(neighbors.tolist())
            assert bool((neighbors == row[-3]).any()) == bool(bank.goal_neighbor[i])


def test_sampled_loss_uses_other_rollouts_as_baseline():
    for k in (4, 16):
        lp = torch.linspace(-3, -1, 2*k, requires_grad=True)
        rewards = torch.zeros(2, k)
        rewards[0, ::3] = 1
        loss, mixed = objective(lp, rewards)
        others = (rewards.sum(1, keepdim=True) - rewards) / (k-1)
        expected = -(rewards - others).flatten() / (2*k)
        torch.testing.assert_close(torch.autograd.grad(loss, lp)[0], expected)
        assert mixed.tolist() == [True, False]


def test_exact_reward_uses_full_legal_probability_and_gradient():
    logits = torch.tensor([[0.4, -0.1, 0.5], [-0.8, 0.2, 0.9]], requires_grad=True)
    legal = torch.tensor([[True, False, True], [False, True, False]])
    loss = exact_reward_loss(logits.log_softmax(1), legal)
    prob = logits.detach().softmax(1)
    mass = (prob * legal).sum(1, keepdim=True)
    torch.testing.assert_close(loss, -mass.mean())
    torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], prob * (mass - legal.float()) / 2)


def test_log_legal_mass_averages_per_query_and_preserves_tiny_mass_gradient():
    from cot_navigation.rl.reachability.baselines.one_edge import log_legal_mass_loss
    logits = torch.tensor([[150., 0., 0.], [0., 1., 2.]], requires_grad=True)
    legal = torch.tensor([[False, True, True], [True, False, True]])
    loss = log_legal_mass_loss(logits.log_softmax(1), legal)
    prob = logits.detach().double().softmax(1)
    mass = (prob * legal).sum(1, keepdim=True)
    torch.testing.assert_close(loss, -mass.log().mean().float())
    torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], ((prob - prob * legal / mass) / 2).float())


def test_a2c_all_wrong_and_entropy_gradients():
    from cot_navigation.rl.reachability.baselines.a2c_recovery import losses
    logits = torch.tensor([[2.,0.]],requires_grad=True)
    values = torch.tensor([.3],requires_grad=True)
    actions = torch.zeros((1,16),dtype=torch.long)
    rewards = torch.zeros_like(actions,dtype=torch.float)
    def gradients(beta):
        loss = losses(logits.log_softmax(1),values,actions,rewards,beta)
        return torch.autograd.grad(loss,(logits,values))
    actor,critic = gradients(0)
    regularized,_ = gradients(.01)
    assert regularized[0,0] > actor[0,0] > 0
    torch.testing.assert_close(critic,values.detach())


def test_a2c_actor_matches_checkpoint_forward():
    from cot_navigation.rl.reachability.baselines.pilot import TransformerLM
    model = TransformerLM(32,2,1,16,32,64,dropout=0)
    tokens = torch.tensor([[3,7,9]])
    hidden = model(tokens,last_only=True,return_features=True)
    torch.testing.assert_close(model.lm_head(hidden),model(tokens,last_only=True))
