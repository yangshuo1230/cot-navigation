"""Denominators, split checks, and analytical baselines. No navigation-model training."""

from __future__ import annotations

import numpy as np
import torch

from common import PHASES, SET_TASKS, STUDY
from corpus import load_corpus
from edits import MASKS, candidate_matrix, edited_task, expansion_index, pair_index
from metrics_ext import describe_rows, score_probabilities
from paths import AUDIT, CODE_VERSION, HISTORY_TASKS, dump_json, audit_log
from probes import balanced_weights

PARENT_SLICES = (
    "active",
    "down",
    "backtrack_1",
    "backtrack_multi",
    "gold_source",
    "gold_not_source",
    "backtrack_exclude_current",
    "multi_exclude_current_and_disc",
    "oracle_stack",
)


def _accuracy(pred, gold, cand, mask, query, variant):
    pred = np.asarray(pred, dtype=np.int64)
    gold = np.asarray(gold, dtype=np.int64)
    mask = np.asarray(mask, dtype=bool)
    in_cand = np.zeros(len(pred), dtype=bool)
    rows = np.flatnonzero((pred >= 0) & (pred < cand.shape[1]) & mask)
    if rows.size:
        in_cand[rows] = cand[rows, pred[rows]]
    correct = np.zeros(len(pred), dtype=bool)
    correct[rows] = in_cand[rows] & (pred[rows] == gold[rows])
    gold_in = np.zeros(len(pred), dtype=bool)
    grows = np.flatnonzero((gold >= 0) & mask)
    if grows.size:
        gold_in[grows] = cand[grows, gold[grows]]
    weights = balanced_weights(query, variant, mask)
    total = float(weights.sum())
    accuracy = float((correct * weights).sum() / total) if total > 0 else float("nan")
    return {
        "top1": accuracy,
        "n_positions": int(mask.sum()),
        "n_queries": int(np.unique(query[mask]).size) if mask.any() else 0,
        "n_gold_outside": int((mask & ~gold_in).sum()),
    }


def parent_slice_masks(corpus, cand):
    active = corpus["pos_parent_active"].astype(bool) & (corpus["pos_parent_raw"].astype(np.int64) >= 0)
    phase = corpus["pos_phase"].astype(np.int64)
    gold = corpus["pos_parent_raw"].astype(np.int64)
    current = corpus["pos_raw"].astype(np.int64)
    source = corpus["pos_source_raw"].astype(np.int64)
    disc = corpus["pos_disc_raw"].astype(np.int64)
    phase_id = {name: index for index, name in enumerate(PHASES)}
    back = active & np.isin(phase, [phase_id["backtrack_1"], phase_id["backtrack_multi"]])
    multi = active & (phase == phase_id["backtrack_multi"])
    without_current = np.array(cand, copy=True)
    without_current[np.arange(len(current)), current] = False
    without_both = np.array(without_current, copy=True)
    rows = np.flatnonzero(disc >= 0)
    without_both[rows, disc[rows]] = False
    stack = corpus["y"][:, SET_TASKS.index("stack_set")].astype(bool) & cand
    slices = {
        "active": (active, cand),
        "down": (active & (phase == phase_id["down"]), cand),
        "backtrack_1": (active & (phase == phase_id["backtrack_1"]), cand),
        "backtrack_multi": (multi, cand),
        "gold_source": (active & (gold == source), cand),
        "gold_not_source": (active & (gold != source), cand),
        "backtrack_exclude_current": (back, without_current),
        "multi_exclude_current_and_disc": (multi, without_both),
        "oracle_stack": (active, stack),
    }
    return slices, gold, current, source, disc


def _expected_uniform(gold, cand, mask, query, variant):
    count = cand.sum(1).astype(np.float64)
    gold_in = np.zeros(len(gold), dtype=bool)
    rows = np.flatnonzero((gold >= 0) & mask)
    if rows.size:
        gold_in[rows] = cand[rows, gold[rows]]
    weights = balanced_weights(query, variant, mask)
    chance = np.zeros(len(gold), dtype=np.float64)
    hit = np.flatnonzero(mask & gold_in & (count > 0))
    chance[hit] = 1.0 / count[hit]
    total = float(weights.sum())
    return float((chance * weights).sum() / total) if total > 0 else float("nan")


def _rule_table(corpus, cand):
    slices, gold, current, source, disc = parent_slice_masks(corpus, cand)
    query = corpus["pos_query"].astype(np.int64)
    variant = corpus["pos_variant"].astype(np.int64)
    # Discovery parent is recovered from the replay, so this rule sees history.
    rules = {
        "always_current": current,
        "always_discovery_parent": disc,
        "always_source": source,
    }
    out = {}
    for name, pred in rules.items():
        out[name] = {}
        for slice_name, (mask, slice_cand) in slices.items():
            # Evaluate on the test split only. Train is not a score.
            test = mask & (corpus["pos_split"] == 2)
            cell = _accuracy(pred, gold, slice_cand, test, query, variant)
            cell["uniform_expected"] = _expected_uniform(gold, slice_cand, test, query, variant)
            cell["candidate"] = "oracle_stack" if slice_name == "oracle_stack" else (
                "restricted" if slice_name in ("backtrack_exclude_current", "multi_exclude_current_and_disc") else "full_graph"
            )
            out[name][slice_name] = cell
    down = slices["down"][0] & (corpus["pos_split"] == 2)
    violations = int((down & (gold != current)).sum())
    return out, violations


def _constant_scores(kind, corpus, cand):
    n = cand.shape[0]
    score = np.zeros((n, 256), np.float32)
    current = corpus["pos_raw"].astype(np.int64)
    source = corpus["pos_source_raw"].astype(np.int64)
    if kind == "empty":
        return score
    if kind == "full_graph":
        score[cand] = 1
        return score
    if kind == "only_current":
        score[np.arange(n), current] = 1
        return score
    if kind == "only_source":
        score[np.arange(n), source] = 1
        return score
    if kind == "current_or_source":
        score[np.arange(n), current] = 1
        score[np.arange(n), source] = 1
        return score
    raise ValueError(kind)


def _frequency(label, cand, query, variant, split):
    train = split == 0
    weights = balanced_weights(query, variant, train)
    mass = weights[:, None] * cand
    positive = (label * mass).sum(0)
    total = mass.sum(0)
    fallback = float(positive.sum() / max(mass.sum(), 1e-8))
    freq = np.divide(positive, total, out=np.full(256, fallback, np.float64), where=total > 0)
    return np.broadcast_to(freq.astype(np.float32), label.shape).copy()


def _score_np(score, label, cand, corpus, device):
    prob = torch.as_tensor(score, device=device)
    label_t = torch.as_tensor(label, device=device)
    cand_t = torch.as_tensor(cand, device=device)
    active = torch.as_tensor(
        corpus["pos_parent_active"].astype(bool) & (corpus["pos_parent_raw"].astype(np.int64) >= 0),
        device=device,
    )
    eligible = np.ones(label.shape[0], dtype=bool)
    return score_probabilities(
        prob, label_t, cand_t,
        corpus["pos_query"].astype(np.int64), corpus["pos_variant"].astype(np.int64),
        corpus["pos_split"].astype(np.int64), corpus["pos_phase"].astype(np.int64),
        eligible, active, None, device,
    )


def write_size(difficulty, size, device):
    meta, corpus = load_corpus(difficulty, size)
    cand, raws = candidate_matrix(corpus)
    current = corpus["pos_raw"].astype(np.int64)
    stack = corpus["y"][:, SET_TASKS.index("stack_set")]
    visited = corpus["y"][:, SET_TASKS.index("visited")]
    ancestors = corpus["y"][:, SET_TASKS.index("search_ancestors")]
    if not stack[np.arange(len(current)), current].all():
        raise RuntimeError(f"{difficulty} {size} stack misses the current node")
    if not visited[np.arange(len(current)), current].all():
        raise RuntimeError(f"{difficulty} {size} visited misses the current node")
    if ancestors[np.arange(len(current)), current].any():
        raise RuntimeError(f"{difficulty} {size} ancestors include the current node")
    local = corpus["pos_local"].astype(np.int64)
    looked = corpus["seq_raw"][corpus["pos_seq"].astype(np.int64), local]
    if not np.array_equal(looked, current):
        raise RuntimeError(f"{difficulty} {size} raw id is not seq_raw[local]")
    hashes = []
    queries = []
    for split in (0, 1, 2):
        rows = corpus["seq_split"] == split
        hashes.append(set(corpus["seq_struct_hash"][rows].tolist()))
        queries.append(set(corpus["seq_query"][rows].tolist()))
    if hashes[0] & hashes[1] or hashes[0] & hashes[2] or hashes[1] & hashes[2]:
        raise RuntimeError(f"{difficulty} {size} struct_hash crosses splits")
    if queries[0] & queries[1] or queries[0] & queries[2] or queries[1] & queries[2]:
        raise RuntimeError(f"{difficulty} {size} query crosses splits")
    index = pair_index(corpus)
    funnel = {"A": int(index["left"].size)}
    if index["left"].size:
        phase_step = index["same_phase"] & index["same_step"]
        funnel.update({
            "B_same_phase": int(index["same_phase"].sum()),
            "B_and_step": int(phase_step.sum()),
            "B_and_visited_count": int((index["same_phase"] & index["same_visited_count"]).sum()),
            "C_stack": int((phase_step & index["same_visited_count"] & index["same_set_size"]["stack_set"]).sum()),
            "C_visited": int((phase_step & index["same_visited_count"] & index["same_set_size"]["visited"]).sum()),
            "C_ancestors": int((phase_step & index["same_visited_count"] & index["same_set_size"]["search_ancestors"]).sum()),
            "D_same_stack_diff_visited": int((index["same_stack"] & ~index["same_visited"]).sum()),
            "E_same_visited_diff_stack_or_ancestors": int((index["same_visited"] & (~index["same_stack"] | ~index["same_ancestors"])).sum()),
            "F_multi_diff_parent": int((index["both_active"] & index["both_multi"] & index["parent_differ"]).sum()),
            "same_parent_diff_visited": int((index["both_active"] & ~index["parent_differ"] & ~index["same_visited"]).sum()),
        })
    denominators = {}
    baselines = {}
    query = corpus["pos_query"].astype(np.int64)
    variant = corpus["pos_variant"].astype(np.int64)
    split = corpus["pos_split"].astype(np.int64)
    for task in HISTORY_TASKS:
        denominators[task] = {}
        baselines[task] = {}
        for mask in MASKS:
            label, edited = edited_task(corpus, cand, task, mask)
            eligible = np.ones(label.shape[0], dtype=bool)
            denominators[task][mask] = describe_rows(label, edited, query, variant, split, eligible)
            baselines[task][mask] = {}
            for kind in ("only_current", "only_source", "current_or_source", "empty", "full_graph"):
                score = _constant_scores(kind, corpus, edited)
                score[~edited] = 0
                baselines[task][mask][kind] = _score_np(score, label, edited, corpus, device)
            baselines[task][mask]["frequency"] = _score_np(
                _frequency(label, edited, query, variant, split), label, edited, corpus, device,
            )
    rules, down_violations = _rule_table(corpus, cand)
    if down_violations:
        raise RuntimeError(f"{difficulty} {size} has {down_violations} down steps whose parent is not current")
    step = expansion_index(corpus)
    train = split == 0
    phase = corpus["pos_phase"].astype(np.int64)
    mode = {}
    for raw in np.unique(current[train]):
        rows = train & (current == raw)
        values, counts = np.unique(phase[rows], return_counts=True)
        mode[int(raw)] = int(values[counts.argmax()])
    test = split == 2
    predicted = np.array([mode.get(int(raw), -1) for raw in current], np.int64)
    phase_weights = balanced_weights(query, variant, test)
    phase_acc = float(((predicted == phase) * phase_weights).sum() / phase_weights.sum())
    phase_values, phase_counts = np.unique(phase[train], return_counts=True)
    global_mode = int(phase_values[int(phase_counts.argmax())])
    global_acc = float(((phase == global_mode) * phase_weights).sum() / phase_weights.sum())
    payload = {
        "code_version": CODE_VERSION,
        "difficulty": difficulty,
        "size": size,
        "n_nodes": int(meta["n_nodes"]),
        "n_positions": int(meta["n_positions"]),
        "align_sha256": meta["align_sha256"],
        "down_parent_equals_current_violations_test": down_violations,
        "struct_hash_disjoint": True,
        "query_disjoint": True,
        "raw_matches_local": True,
        "pair_funnel_test": funnel,
        "denominators_test": denominators,
        "analytical": baselines,
        "parent_rules_test": rules,
        "phase_from_raw_id_test_accuracy": phase_acc,
        "phase_global_mode_test_accuracy": global_acc,
        "metric_note": (
            "pooled_auprc expands candidates and weights each by its position weight. "
            "position_ap is the average precision inside one position, then a query macro. "
            "Empty positive sets stay in exact match and are excluded only from position_ap, with the count kept."
        ),
        "embedding_definition": {
            "source": "model.embed.weight[raw_id + node_lo]",
            "includes_position": False,
            "includes_graph_or_other_tokens": False,
            "standardize": "unweighted mean and std over train positions, std floor 1e-6",
            "probe": "linear map to 256 logits, sigmoid, graph-node candidate mask",
            "same_as_one_hot_identity": "Both see only the current raw id. A score gap is the probe parameterization, not search history.",
        },
    }
    dump_json(AUDIT / "static" / f"{difficulty}_{size}.json", payload)
    (AUDIT / "pairs").mkdir(parents=True, exist_ok=True)
    np.savez(
        AUDIT / "pairs" / f"{difficulty}_{size}_index.npz",
        left=index["left"], right=index["right"],
        same_phase=index["same_phase"], same_step=index["same_step"],
        same_visited_count=index["same_visited_count"], same_stack=index["same_stack"],
        same_visited=index["same_visited"], same_ancestors=index["same_ancestors"],
        both_active=index["both_active"], parent_differ=index["parent_differ"],
        both_multi=index["both_multi"],
        **{f"size_{task}": index["same_set_size"][task] for task in SET_TASKS},
    )
    audit_log(f"static {difficulty} {size} pairs={funnel['A']} down_violations={down_violations}")
    del corpus
    return payload


def write_all(sizes, device):
    torch.backends.cuda.matmul.allow_tf32 = False
    for difficulty in ("simple", "hard"):
        for size in sizes:
            path = AUDIT / "static" / f"{difficulty}_{size}.json"
            pairs = AUDIT / "pairs" / f"{difficulty}_{size}_index.npz"
            if path.exists() and pairs.exists():
                old = __import__("json").loads(path.read_text())
                if old.get("code_version") == CODE_VERSION:
                    audit_log(f"reuse static {difficulty} {size}")
                    continue
            write_size(difficulty, size, device)
