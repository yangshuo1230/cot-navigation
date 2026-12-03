import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cot_navigation.data.reachability.frontier import demonstration, query
from cot_navigation.models.transformer import TransformerLM
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.rl.reachability.dfs_grpo import train_pass
from cot_navigation.rl.reachability.frontier_grpo import score
from cot_navigation.sft.reachability.frontier import teacher_loss, probe_logp


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("label", [0, 1])
def test_frontier_sft_and_reward_agree(explicit, label):
    tok = Tokenizer(8, enable_stop=True)
    names = [tok.node_id(i) for i in range(4)]
    store = SimpleNamespace(node_vocab_ids=lambda i, tok: names,
                            arrays=dict(node_token=np.array([[0, 1, 2, 3]]), edge_src=np.array([[0, 1]]),
                                        edge_dst=np.array([[1, 2]]), s_topo=[0], t_topo=[2 if label else 3], label=[label]))
    q = query(store, 0, tok)
    assert q.prompt[-4:] == [tok.id('<QUERY>'), q.src, q.dst, tok.id('|')]
    trace = demonstration(q, tok, random.Random(1), random.Random(2), explicit)
    assert score(q, trace, tok, explicit) == (True, True, True)
    assert not score(q, [q.dst] + trace, tok, explicit)[0]
    model = TransformerLM(len(tok), 1, 1, 16, 32, 64, dropout=0)
    loss, count = teacher_loss(model, [q], [trace], tok)
    assert count == len(trace) and torch.isfinite(loss)
    loss.backward()
    lp, mask = probe_logp(model, [(q, [], {q.src}, '')], tok)
    assert lp.shape == mask.shape and mask.sum().item() == 1


@pytest.mark.parametrize('restricted', [False, True])
def test_grpo_update_on_cpu(restricted):
    torch.manual_seed(42)
    tok = Tokenizer(8, enable_stop=True)
    model = TransformerLM(len(tok), 1, 1, 16, 32, 64, dropout=0)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4)
    before = model.embed.weight.detach().clone()
    prompts = [([tok.id('<QUERY>')],)] * 2
    seq = [[tok.yes], [tok.no]]
    ids = torch.tensor([tok.yes, tok.no])
    actions = [ids, ids] if restricted else None
    with torch.no_grad():
        logits = model(torch.tensor([prompts[0][0]]))[0, -1]
        old = (logits[ids].log_softmax(-1) if restricted else logits.log_softmax(-1)[ids]).view(2, 1)
    entropy = train_pass(model, optim, prompts, seq, old, np.array([1., -1.]), tok, actions, .01)
    assert np.isfinite(entropy) and entropy > 0
    assert torch.isfinite(model.embed.weight).all() and not torch.equal(before, model.embed.weight)


def test_frontier_resume_accepts_relocated_parent_with_matching_digest(tmp_path, monkeypatch):
    import json
    from cot_navigation.rl.reachability import frontier_grpo as grpo

    class ConfigurationAccepted(Exception):
        pass

    def stop_before_model(*args, **kwargs):
        raise ConfigurationAccepted()

    monkeypatch.setattr(grpo, 'ContextStore', lambda path: SimpleNamespace(fingerprint=str(path)))
    monkeypatch.setattr(grpo, 'Sampler', lambda *args: None)
    monkeypatch.setattr(grpo, 'TransformerLM', stop_before_model)
    parent = tmp_path / 'parent.pt'
    parent.write_bytes(b'same checkpoint')
    out = tmp_path / 'run'
    pools = {size: f'pool-{size}' for size in (16, 32, 64)}
    def run():
        grpo.train(6, 'explicit', parent, pools, out)

    with pytest.raises(ConfigurationAccepted):
        run()
    path = out / 'config.json'
    saved = json.loads(path.read_text())
    saved['parent'] = 'outputs/old_location/parent.pt'
    path.write_text(json.dumps(saved))
    with pytest.raises(ConfigurationAccepted):
        run()
    assert json.loads(path.read_text()) == saved
    with pytest.raises(ValueError, match='resume configuration mismatch'):
        grpo.train(6, 'explicit', parent, pools, out, entropy_beta=.01)
    parent.write_bytes(b'different checkpoint')
    with pytest.raises(ValueError, match='resume configuration mismatch'):
        run()
