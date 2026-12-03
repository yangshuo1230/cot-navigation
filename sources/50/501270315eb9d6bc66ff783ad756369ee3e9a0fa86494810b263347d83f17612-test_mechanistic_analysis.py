"""Pure checks for distance correction, causal indices, selection and edits."""
from types import SimpleNamespace

import numpy as np

from cot_navigation.analysis.attention import DistanceBaseline
from cot_navigation.analysis.common import Example, anchors, records
from cot_navigation.analysis.patching import state_case, reachable
from cot_navigation.analysis.probes import metrics, shuffled_labels
from cot_navigation.analysis.selection import select
from cot_navigation.protocols.render import render_task, parametric_prompt
from cot_navigation.protocols.tokenizer import Tokenizer


def example(protocol="dfs_state"):
    tok = Tokenizer(16)
    # Two-step route to t=3 and a dead branch 2->4.
    adj = [[1, 2], [3], [4], [], []]
    nodes = [tok.node_id(i) for i in range(5)]
    prompt = parametric_prompt(tok, nodes, 0, 3)
    row = render_task(tok, protocol, 1, prompt, adj, 0, 3, nodes)
    return tok, Example(7, "test", 1, adj, nodes, 0, 3, row)


def test_distance_means_exclude_noncausal_and_pair_weight_lengths():
    b = DistanceBaseline(1, 1, 4)
    weights = np.array([[[[1., 999., 999.], [.2, .8, 999.], [.1, .3, .6]]]])
    b.add(weights)
    b.add(np.array([[[[1.]]]]))
    assert b.counts.tolist() == [4, 2, 1, 0]
    assert np.allclose(b.mean[0, 0], [.85, .25, .1, 0])
    for d in range(3):
        residual = np.diagonal(weights, -d, axis1=-2, axis2=-1).sum()
        if d == 0:
            residual += 1.
        assert abs(residual-b.mean[0, 0, d]*b.counts[d]) < 1e-10


def test_records_positions_and_probe_anchor_exclude_answer_and_terminal():
    tok, ex = example()
    prefix = ex.row.tokens[:ex.row.answer_index]
    rs = records(prefix, ex.row.prompt_len, tok)
    assert rs and rs[-1]["action"] == [tok.id("<FOUND>")]
    answer, structures = anchors(prefix, ex, "dfs_state", tok)
    terminal = prefix.index(tok.id("<FOUND>"))
    assert all(pos < terminal for _, pos in answer)
    assert all(s["pos"] < terminal for s in structures)
    # Each target describes history at a read position before VIS is emitted.
    assert structures[0]["visited"] == [ex.nodes[ex.source]]
    assert prefix[structures[0]["pos"]] == tok.id("|")


def test_visited_intervention_changes_one_token_and_discards_stale_candidates():
    tok, ex = example()
    am = SimpleNamespace(protocol="dfs_state", tok=tok)
    case = state_case(am, ex, ex.row.tokens[:ex.row.answer_index])
    assert case is not None
    clean, bad, control = [case["prefixes"][k] for k in ["clean", "visited_route", "visited_irrelevant"]]
    assert len(bad) == len(control) == len(clean)+1
    assert clean[-1] == bad[-1] == control[-1] == tok.id("|")
    assert len(records(clean, ex.row.prompt_len, tok)) == case["detail"]["record"]
    inv = {v: i for i, v in enumerate(ex.nodes)}
    assert reachable(ex.adj, inv[case["detail"]["critical"]], ex.target)
    assert not reachable(ex.adj, inv[case["detail"]["control"]], ex.target)


def test_masks_and_f1_do_not_reward_absent_nodes():
    y = np.array([[1., 0., 0., 0.]])
    mask = np.array([[1., 1., 0., 0.]])
    out = metrics(np.array([[1., 1., -1., -1.]]), y, mask)
    assert out["accuracy"] == .5 and out["f1"] == 2/3
    assert out["exact_set_accuracy"] == 0


def test_shuffled_multilabel_targets_keep_graph_mask_and_cardinality():
    data = {"y": np.array([[0., 1., 0., 1., 0.]]), "mask": np.array([[0., 1., 1., 1., 0.]])}
    out = shuffled_labels(data, 1)
    assert out.sum() == 2 and out[0, [0, 4]].sum() == 0


def test_fixed_variant_selection_uses_mean_across_graphs_and_no_test():
    rows = []
    for family in ["direct", "path", "filler", "dfs_state", "bfs_state"]:
        rows.append(dict(run=f"context/base/{family}", protocol=family, kind="context_graph", seed=None, score=.7))
        for seed in range(3):
            rows.append(dict(run=f"fixed/seed{seed}/base/{family}", protocol=family,
                             kind="parametric_graph", seed=seed, score=.8))
    # Huge seed0 result must not hide poor seed1/2 scores.
    for seed, score in enumerate([1., .4, .4]):
        rows.append(dict(run=f"fixed/seed{seed}/alternative/direct", protocol="direct",
                         kind="parametric_graph", seed=seed, score=score))
    result = select(rows)
    fixed_direct = [r for r in result["models"] if r["kind"] == "parametric_graph" and r["family"] == "direct"]
    assert len(result["models"]) == 20 and len(fixed_direct) == 3
    assert all("base" in r["run"] for r in fixed_direct)
    assert result["no_test_used_for_selection"]
