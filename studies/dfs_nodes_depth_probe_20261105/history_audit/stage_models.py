"""Score frozen probes under edited labels, phases, and matched histories."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from common import PHASES, SET_TASKS, STUDY, TASKS
from corpus import load_corpus
from edits import MASKS, candidate_matrix, condition_mask, edited_task, pair_index
from matched import _macro
from metrics_ext import query_macro, score_probabilities
from paths import AUDIT, CODE_VERSION, HISTORY_TASKS, audit_log, dump_json, load_json
from probes import probe_logits
from stage_static import parent_slice_masks

PAIR_CONDITIONS = ("A", "B", "C", "D", "E", "F", "same_parent_diff_visited")
PAIR_TASKS = (
    "stack_set", "visited", "search_ancestors", "parent_out", "parent_open",
    "out_neighbors_open", "parent_next",
)


def _pack(cells):
    packed = {}
    for key, value in cells[0].items():
        if key.startswith("n_"):
            packed[key] = int(value)
            continue
        vals = []
        for cell in cells:
            item = cell[key]
            if item is None or not np.isfinite(item):
                continue
            vals.append(float(item))
        packed[key] = None if not vals else {
            "mean": float(np.mean(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return packed


def _peak(layers):
    best_layer, best_value = None, None
    for layer_id, cell in layers.items():
        if int(layer_id) <= 0:
            continue
        value = cell.get("val_select")
        if not value or value.get("mean") is None:
            continue
        if best_value is None or value["mean"] > best_value:
            best_value = value["mean"]
            best_layer = int(layer_id)
    return best_layer


def _features(kind, acts, fit, layer, current):
    mu = np.asarray(fit["mu"], np.float32)
    sd = np.asarray(fit["sd"], np.float32)
    if kind == "embedding":
        column = acts["emb"].astype(np.float32)
        if mu.ndim > 1:
            mu, sd = mu[0], sd[0]
    elif kind == "identity":
        column = np.eye(256, dtype=np.float32)[current]
        if mu.ndim > 1:
            mu, sd = mu[0], sd[0]
    else:
        column = acts["h"][:, layer].astype(np.float32)
        mu, sd = mu[layer], sd[layer]
    return (column - mu) / sd


def _same_raw_gap(vectors, raw):
    order = np.argsort(raw, kind="mergesort")
    raw_o = raw[order]
    vec_o = vectors[order]
    same = raw_o[1:] == raw_o[:-1]
    if not np.any(same):
        return 0.0
    delta = np.max(np.abs(vec_o[1:][same].astype(np.float32) - vec_o[:-1][same].astype(np.float32)), axis=1)
    return float(delta.max())


def _macro_values(values, queries):
    values = np.asarray(values, np.float64)
    order = np.argsort(queries, kind="mergesort")
    grouped = queries[order]
    chosen = values[order]
    if grouped.size == 0:
        return float("nan"), 0
    change = np.empty(grouped.size, dtype=bool)
    change[0] = True
    change[1:] = grouped[1:] != grouped[:-1]
    starts = np.flatnonzero(change)
    sums = np.add.reduceat(chosen, starts)
    counts = np.diff(np.append(starts, grouped.size))
    return float((sums / counts).mean()), int(starts.size)


def _pair_stats(logits, label, cand, left, right, queries, parent):
    if left.size == 0:
        return float("nan"), float("nan")
    device = logits.device
    left_i = torch.as_tensor(left, device=device)
    right_i = torch.as_tensor(right, device=device)
    query_t = queries
    if parent:
        masked = logits.masked_fill(~cand, -1e9)
        logp = F.log_softmax(masked, dim=-1)
        gold_l = label[left_i].argmax(dim=1)
        gold_r = label[right_i].argmax(dim=1)
        match = logp[left_i, gold_l] + logp[right_i, gold_r]
        swap = logp[left_i, gold_r] + logp[right_i, gold_l]
        swap_score, _ = _macro(match, swap, query_t)
        node_ok = torch.zeros_like(label[left_i], dtype=torch.bool)
        node_ok[torch.arange(left_i.shape[0], device=device), gold_l] = True
        node_ok[torch.arange(left_i.shape[0], device=device), gold_r] = True
        node_ok = node_ok & (label[left_i] != label[right_i]) & cand[left_i] & cand[right_i]
    else:
        y = label
        log_pos = F.logsigmoid(logits)
        log_neg = F.logsigmoid(-logits)
        yl, yr = y[left_i], y[right_i]
        full_ok = (cand[left_i] & cand[right_i]).to(logits.dtype)
        own = ((yl * log_pos[left_i] + (1 - yl) * log_neg[left_i]) * full_ok).sum(1)
        own = own + ((yr * log_pos[right_i] + (1 - yr) * log_neg[right_i]) * full_ok).sum(1)
        cross = ((yr * log_pos[left_i] + (1 - yr) * log_neg[left_i]) * full_ok).sum(1)
        cross = cross + ((yl * log_pos[right_i] + (1 - yl) * log_neg[right_i]) * full_ok).sum(1)
        swap_score, _ = _macro(own, cross, query_t)
        node_ok = (yl != yr) & cand[left_i] & cand[right_i]
    count = node_ok.sum(1)
    left_logit = logits[left_i]
    right_logit = logits[right_i]
    tie = (left_logit - right_logit).abs() <= 1e-5
    yl = label[left_i]
    higher_left = left_logit > right_logit
    higher_right = right_logit > left_logit
    correct = torch.where(yl > label[right_i], higher_left, higher_right).float()
    correct = torch.where(tie, torch.full_like(correct, 0.5), correct)
    pair_score = (correct * node_ok.float()).sum(1) / count.clamp_min(1).float()
    valid = count > 0
    if not bool(valid.any()):
        return swap_score, float("nan")
    node_score, _ = _macro_values(pair_score[valid].detach().float().cpu().numpy(), query_t[valid.detach().cpu().numpy()])
    return swap_score, node_score


def _exact_on_rows(prob, label, cand, threshold, rows, query, variant):
    if rows.size == 0:
        return float("nan"), 0
    pred = (prob >= threshold) & cand
    true = (label > 0.5) & cand
    exact = ((pred == true) | ~cand).all(dim=1).detach().float().cpu().numpy()
    mask = np.zeros(query.shape[0], dtype=bool)
    mask[np.unique(rows)] = True
    return query_macro(exact, query, variant, mask)


def _top1(logits, gold, cand, mask, query, variant):
    masked = logits.masked_fill(~cand, -1e9)
    pred = masked.argmax(dim=1).detach().cpu().numpy()
    gold_np = gold.detach().cpu().numpy()
    cand_np = cand.detach().cpu().numpy()
    mask_np = mask.detach().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask, dtype=bool)
    from stage_static import _accuracy
    return _accuracy(pred, gold_np, cand_np, mask_np, query, variant)


def _load_index(difficulty, size, corpus):
    path = AUDIT / "pairs" / f"{difficulty}_{size}_index.npz"
    if not path.exists():
        return pair_index(corpus)
    data = np.load(path)
    index = {
        "left": data["left"],
        "right": data["right"],
        "same_phase": data["same_phase"],
        "same_step": data["same_step"],
        "same_visited_count": data["same_visited_count"],
        "same_stack": data["same_stack"],
        "same_visited": data["same_visited"],
        "same_ancestors": data["same_ancestors"],
        "both_active": data["both_active"],
        "parent_differ": data["parent_differ"],
        "both_multi": data["both_multi"],
        "same_set_size": {task: data[f"size_{task}"] for task in SET_TASKS},
    }
    data.close()
    return index


def _active_np(corpus):
    return corpus["pos_parent_active"].astype(bool) & (corpus["pos_parent_raw"].astype(np.int64) >= 0)


def _neighbor_cand(true_neighbors, graph_cand):
    """Candidates are the true out-neighbors, not the whole graph."""

    return (true_neighbors > 0.5) & graph_cand


def _oracle_cells(ready, labels, graph_cand, query, variant, split, phase, eligible_all, active, active_t, device):
    """Score unvisited-vs-visited only inside the true neighbor set.

    ``graph_cand`` is every node in the current graph. The true neighbor label
    replaces it. This does not ask the probe to reject non-neighbors.
    """

    unvisited = (1 - ready["visited"][1]).clamp(0, 1)
    current_cand = _neighbor_cand(labels["out_neighbors"]["full"], graph_cand)
    parent_cand = _neighbor_cand(labels["parent_out"]["full"], graph_cand)
    specs = (
        ("current_open_probe", ready["out_neighbors_open"][1], labels["out_neighbors_open"]["full"], current_cand, eligible_all),
        ("current_one_minus_visited", unvisited, labels["out_neighbors_open"]["full"], current_cand, eligible_all),
        ("parent_open_probe", ready["parent_open"][1], labels["parent_open"]["full"], parent_cand, active),
        ("parent_one_minus_visited", unvisited, labels["parent_open"]["full"], parent_cand, active),
    )
    return {
        name: score_probabilities(score, label, cand, query, variant, split, phase, eligible, active_t, None, device)
        for name, score, label, cand, eligible in specs
    }


def score_arrays(spec, size, kind, fit, feature_bank, bundle, device, want_pairs, task_masks=None, extras=True, pair_label_mask="full"):
    """``feature_bank(layer)`` returns a standardized numpy matrix."""

    tasks = [str(item) for item in fit["tasks"]]
    layer_ids = [int(item) for item in fit["layers"]]
    n_init = int(fit["w1"].shape[2] if "w1" in fit.files else fit["weight"].shape[2])
    query = bundle["query"]
    variant = bundle["variant"]
    split = bundle["split"]
    phase = bundle["phase"]
    eligible_all = np.ones(query.shape[0], dtype=bool)
    active_t = bundle["active_t"]
    labels = bundle["labels"]
    cands = bundle["cands"]
    index = bundle["pairs"]
    out_tasks = {}
    pair_out = {}
    parent_out = {name: {"layers": {}} for name in (
        "active", "down", "backtrack_1", "backtrack_multi", "gold_source", "gold_not_source",
        "backtrack_exclude_current", "multi_exclude_current_and_disc", "oracle_stack",
    )}
    oracle = {name: {"layers": {}} for name in (
        "current_open_probe", "current_one_minus_visited", "parent_open_probe", "parent_one_minus_visited",
    )}
    if task_masks is None:
        task_masks = {
            task: (MASKS if task in HISTORY_TASKS else ("full",))
            for task in list(HISTORY_TASKS) + ["out_neighbors", "out_neighbors_open", "parent_out", "parent_open", "parent_next"]
        }
    for layer, layer_id in enumerate(layer_ids):
        per_task = {task: {mask: [] for mask in masks} for task, masks in task_masks.items()}
        pair_lists = {}
        parent_lists = {name: [] for name in parent_out}
        oracle_lists = {name: [] for name in oracle}
        features = torch.as_tensor(feature_bank(layer), device=device)
        for init in range(n_init):
            ready = {}
            for task in per_task:
                task_i = tasks.index(task)
                logits = probe_logits(fit, features, task_i, layer, init)
                if task == "parent_next":
                    prob = torch.softmax(logits.masked_fill(~cands["parent_next"]["full"], -1e9), dim=-1)
                else:
                    prob = torch.sigmoid(logits)
                ready[task] = (logits, prob)
                for mask in per_task[task]:
                    label = labels[task][mask]
                    cand = cands[task][mask]
                    eligible = bundle["active"] if task in ("parent_out", "parent_open", "parent_next") else eligible_all
                    gold = bundle["gold_t"] if task == "parent_next" else None
                    per_task[task][mask].append(score_probabilities(
                        prob, label, cand, query, variant, split, phase, eligible, active_t, gold, device,
                    ))
            if want_pairs(layer_id):
                thresholds = {task: per_task[task][pair_label_mask if pair_label_mask in per_task[task] else "full"][-1]["threshold"] for task in ready}
                _collect_pairs(
                    ready, labels, cands, index, query, variant, pair_lists, bundle, thresholds, pair_label_mask,
                )
            if extras:
                parent_logits = ready["parent_next"][0]
                for slice_name, (mask_np, cand_np) in bundle["parent_slices"].items():
                    parent_lists[slice_name].append(_top1(
                        parent_logits, bundle["gold_t"], cand_np, torch.as_tensor(mask_np & (split == 2), device=device),
                        query, variant,
                    ))
                for name, cell in _oracle_cells(
                    ready, labels, cands["out_neighbors"]["full"], query, variant, split, phase,
                    eligible_all, bundle["active"], active_t, device,
                ).items():
                    oracle_lists[name].append(cell)
            del ready
        for task, masks in per_task.items():
            out_tasks.setdefault(task, {})
            for mask, cells in masks.items():
                out_tasks[task].setdefault(mask, {"layers": {}})
                out_tasks[task][mask]["layers"][str(layer_id)] = _pack(cells)
        for slice_name, cells in parent_lists.items():
            if cells:
                parent_out[slice_name]["layers"][str(layer_id)] = _pack_plain(cells)
        for name, cells in oracle_lists.items():
            if cells:
                oracle[name]["layers"][str(layer_id)] = _pack(cells)
        if pair_lists:
            for key, bucket in pair_lists.items():
                pair_out.setdefault(key[0], {}).setdefault(key[1], {"layers": {}})
                pair_out[key[0]][key[1]]["n_pairs"] = bucket["n_pairs"]
                pair_out[key[0]][key[1]]["n_differ"] = bucket["n_differ"]
                pair_out[key[0]][key[1]]["n_queries"] = bucket["n_queries"]
                pair_out[key[0]][key[1]]["layers"][str(layer_id)] = {
                    "swap": _range(bucket["swap"]),
                    "differ_nodes": _range(bucket["nodes"]),
                    "exact_on_differ_positions": _range(bucket["exact"]),
                }
        del features
    for task, masks in out_tasks.items():
        for mask, payload in masks.items():
            payload["peak_layer"] = _peak(payload["layers"])
            if payload["peak_layer"] is not None:
                payload["peak_test"] = payload["layers"][str(payload["peak_layer"])]
    return {"tasks": out_tasks, "parent_slices": parent_out, "oracle_neighbor": oracle, "pairs": pair_out}


def _range(values):
    vals = [float(item) for item in values if item is not None and np.isfinite(item)]
    if not vals:
        return None
    return {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}


def _pack_plain(cells):
    """Accuracy dicts from the analytical top-1 helper."""

    packed = {}
    for key in cells[0]:
        vals = [float(cell[key]) for cell in cells if cell[key] is not None and np.isfinite(cell[key])]
        if key.startswith("n_"):
            packed[key] = int(cells[0][key])
        else:
            packed[key] = None if not vals else {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
    return packed


def _collect_pairs(ready, labels, cands, index, query, variant, pair_lists, bundle, thresholds, label_mask="full"):
    left_all, right_all = index["left"], index["right"]
    if left_all.size == 0:
        return
    for task in PAIR_TASKS:
        conditions = list(PAIR_CONDITIONS)
        if task in ("parent_out", "parent_open"):
            conditions.extend(("parent_set_before", "parent_set_after"))
        if task not in ready:
            continue
        logits, prob = ready[task]
        used = label_mask if label_mask in labels[task] else "full"
        label = labels[task][used]
        cand = cands[task][used]
        parent = task == "parent_next"
        label_cpu = label.detach().cpu().numpy()
        cand_cpu = cand.detach().cpu().numpy()
        for name in conditions:
            if task not in ("parent_out", "parent_open") and name.startswith("parent_set"):
                continue
            if task not in ("parent_open", "out_neighbors_open", "visited", "stack_set") and name == "same_parent_diff_visited":
                continue
            chosen = condition_mask(index, name, task)
            if parent:
                differ = chosen & index["both_active"] & index["parent_differ"]
            else:
                differ = chosen & np.any(
                    (label_cpu[left_all] != label_cpu[right_all]) & cand_cpu[left_all] & cand_cpu[right_all],
                    axis=1,
                )
            take = np.flatnonzero(differ)
            key = (name, task)
            bucket = pair_lists.setdefault(key, {"swap": [], "nodes": [], "exact": [], "n_pairs": int(chosen.sum()), "n_differ": int(take.size), "n_queries": 0})
            if take.size == 0:
                bucket["swap"].append(float("nan"))
                bucket["nodes"].append(float("nan"))
                bucket["exact"].append(float("nan"))
                continue
            bucket["n_queries"] = int(np.unique(query[left_all[take]]).size)
            swap_score, node_score = _pair_stats(
                logits, label, cand, left_all[take], right_all[take], query[left_all[take]], parent,
            )
            exact, _ = _exact_on_rows(
                prob, label, cand, float(thresholds[task]),
                np.unique(np.concatenate([left_all[take], right_all[take]])), query, variant,
            )
            bucket["swap"].append(swap_score)
            bucket["nodes"].append(node_score)
            bucket["exact"].append(exact)


def build_bundle(difficulty, size, device):
    meta, corpus = load_corpus(difficulty, size)
    cand, _raws = candidate_matrix(corpus)
    labels, cands = {}, {}
    label_np = {}
    for task in list(HISTORY_TASKS) + ["out_neighbors", "out_neighbors_open", "parent_out", "parent_open"]:
        labels[task] = {}
        cands[task] = {}
        for mask in (MASKS if task in HISTORY_TASKS else ("full",)):
            label, edited = edited_task(corpus, cand, task, mask)
            if mask == "full":
                label_np[task] = label
            labels[task][mask] = torch.as_tensor(label, device=device)
            cands[task][mask] = torch.as_tensor(edited, device=device)
    parent = np.zeros((cand.shape[0], 256), np.float32)
    gold = corpus["pos_parent_raw"].astype(np.int64)
    active = _active_np(corpus)
    rows = np.flatnonzero(active)
    parent[rows, gold[rows]] = 1
    labels["parent_next"] = {"full": torch.as_tensor(parent, device=device)}
    cands["parent_next"] = {"full": torch.as_tensor(cand, device=device)}
    label_np["parent_next"] = parent
    slices, _gold, _current, _source, _disc = parent_slice_masks(corpus, cand)
    slice_torch = {}
    for name, (mask, slice_cand) in slices.items():
        slice_torch[name] = (mask, torch.as_tensor(slice_cand, device=device))
    bundle = {
        "meta": meta,
        "query": corpus["pos_query"].astype(np.int64),
        "variant": corpus["pos_variant"].astype(np.int64),
        "split": corpus["pos_split"].astype(np.int64),
        "phase": corpus["pos_phase"].astype(np.int64),
        "current": corpus["pos_raw"].astype(np.int64),
        "active": active,
        "active_t": torch.as_tensor(active, device=device),
        "gold_t": torch.as_tensor(np.where(gold >= 0, gold, 0), device=device),
        "labels": labels,
        "cands": cands,
        "label_np": label_np,
        "cand_np": cand,
        "pairs": _load_index(difficulty, size, corpus),
        "parent_slices": slice_torch,
        "corpus": corpus,
    }
    return bundle


def _want_factory(kind, n_layers):
    last = n_layers

    def want(layer_id):
        if kind == "linear":
            return True
        if kind == "embedding" or kind == "identity":
            return True
        return int(layer_id) in (1, (n_layers + 1) // 2, last)
    return want


def score_spec(spec, size, bundle, device):
    path = AUDIT / "frozen" / f"{spec['id']}_{size}.json"
    if path.exists():
        old = __import__("json").loads(path.read_text())
        if old.get("code_version") == CODE_VERSION and old.get("complete"):
            audit_log(f"reuse frozen {spec['id']} {size}")
            return
    acts = np.load(STUDY / "acts" / f"{spec['id']}_{size}.npz")
    payload = {
        "code_version": CODE_VERSION,
        "complete": True,
        "id": spec["id"],
        "size": size,
        "difficulty": spec["difficulty"],
        "layers": int(spec["layers"]),
        "role": spec["role"],
        "step": int(spec["step"]),
        "model_seed": int(spec["model_seed"]),
        "budget": spec["budget"],
        "kinds": {},
    }
    if "emb" in acts.files:
        gap = _same_raw_gap(acts["emb"], bundle["current"])
        pair_gap = 0.0
        if bundle["pairs"]["left"].size:
            pair_gap = float(np.max(np.abs(
                acts["emb"][bundle["pairs"]["left"]].astype(np.float32)
                - acts["emb"][bundle["pairs"]["right"]].astype(np.float32)
            )))
        payload["embedding_same_raw_max_abs"] = gap
        payload["embedding_pair_max_abs"] = pair_gap
        if gap > 0 or pair_gap > 0:
            acts.close()
            raise RuntimeError(f"{spec['id']} {size} embedding depends on more than the raw id ({gap}, {pair_gap})")
    for kind in ("linear", "mlp", "embedding"):
        fit_path = STUDY / "fits" / f"{spec['id']}_{size}_{kind}.npz"
        fit = np.load(fit_path)
        epochs = np.asarray(fit["epochs"])
        payload.setdefault("epochs", {})[kind] = {
            "median": float(np.median(epochs)),
            "fraction_at_cap": float(np.mean(epochs >= 80)),
        }

        def bank(layer, fit=fit, kind=kind):
            return _features(kind, acts, fit, layer, bundle["current"])

        n_layers = 1 if kind == "embedding" else int(spec["layers"])
        scored = score_arrays(spec, size, kind, fit, bank, bundle, device, _want_factory(kind, n_layers))
        if kind == "embedding" and scored["pairs"].get("A", {}).get("stack_set", {}).get("n_differ", 0) >= 1:
            layers = scored["pairs"]["A"]["stack_set"]["layers"]
            for cell in layers.values():
                swap = cell["swap"]
                if swap and abs(swap["mean"] - 0.5) > 0.02:
                    fit.close()
                    acts.close()
                    raise RuntimeError(f"{spec['id']} {size} embedding swap is {swap['mean']}")
        payload["kinds"][kind] = scored
        fit.close()
    acts.close()
    dump_json(path, payload)
    audit_log(f"frozen {spec['id']} {size}")
    if device.type == "cuda":
        torch.cuda.empty_cache()


def score_identity(difficulty, size, bundle, device):
    path = AUDIT / "frozen" / f"identity_{difficulty}_{size}.json"
    if path.exists():
        old = __import__("json").loads(path.read_text())
        if old.get("code_version") == CODE_VERSION and old.get("complete"):
            audit_log(f"reuse identity {difficulty} {size}")
            return
    fit = np.load(STUDY / "fits" / f"identity_{difficulty}_{size}_identity.npz")
    spec = {"id": f"identity_{difficulty}", "layers": 1, "difficulty": difficulty}

    def bank(layer, fit=fit):
        return _features("identity", None, fit, layer, bundle["current"])

    scored = score_arrays(spec, size, "identity", fit, bank, bundle, device, _want_factory("identity", 1))
    epochs = np.asarray(fit["epochs"])
    dump_json(path, {
        "code_version": CODE_VERSION,
        "complete": True,
        "id": spec["id"],
        "size": size,
        "difficulty": difficulty,
        "epochs": {"median": float(np.median(epochs)), "fraction_at_cap": float(np.mean(epochs >= 80))},
        "kinds": {"identity": scored},
        "note": "One-hot of the current raw id. It has no search history. A gap versus the embedding probe is parameterization.",
    })
    fit.close()
    audit_log(f"identity {difficulty} {size}")


def _oracle_for_fit(kind, fit, acts, bundle, device, spec):
    tasks = [str(item) for item in fit["tasks"]]
    layer_ids = [int(item) for item in fit["layers"]]
    n_init = int(fit["w1"].shape[2] if "w1" in fit.files else fit["weight"].shape[2])
    needed = ("visited", "out_neighbors_open", "parent_open")
    graph = bundle["cands"]["out_neighbors"]["full"]
    labels = bundle["labels"]
    query, variant, split, phase = bundle["query"], bundle["variant"], bundle["split"], bundle["phase"]
    eligible_all = np.ones(query.shape[0], dtype=bool)
    active_t = bundle["active_t"]
    oracle = {name: {"layers": {}} for name in (
        "current_open_probe", "current_one_minus_visited", "parent_open_probe", "parent_one_minus_visited",
    )}
    for layer, layer_id in enumerate(layer_ids):
        features = torch.as_tensor(_features(kind, acts, fit, layer, bundle["current"]), device=device)
        lists = {name: [] for name in oracle}
        for init in range(n_init):
            ready = {}
            for task in needed:
                logits = probe_logits(fit, features, tasks.index(task), layer, init)
                ready[task] = (logits, torch.sigmoid(logits))
            for name, cell in _oracle_cells(
                ready, labels, graph, query, variant, split, phase, eligible_all, bundle["active"], active_t, device,
            ).items():
                lists[name].append(cell)
        for name, cells in lists.items():
            oracle[name]["layers"][str(layer_id)] = _pack(cells)
        if layer_id == layer_ids[-1]:
            width = oracle["current_open_probe"]["layers"][str(layer_id)]["mean_candidates"]
            n_nodes = int(bundle["meta"]["n_nodes"])
            if width["mean"] > n_nodes * 0.5:
                raise RuntimeError(f"{spec['id']} oracle candidates still look like the whole graph ({width['mean']})")
        del features
    return oracle


def refresh_oracle(spec, size, bundle, device):
    path = AUDIT / "frozen" / f"{spec['id']}_{size}.json"
    doc = load_json(path)
    if doc.get("oracle_candidate") == "true_neighbor_set":
        audit_log(f"reuse oracle {spec['id']} {size}")
        return
    acts = np.load(STUDY / "acts" / f"{spec['id']}_{size}.npz")
    for kind in ("linear", "mlp", "embedding"):
        fit = np.load(STUDY / "fits" / f"{spec['id']}_{size}_{kind}.npz")
        doc["kinds"][kind]["oracle_neighbor"] = _oracle_for_fit(kind, fit, acts, bundle, device, spec)
        fit.close()
    acts.close()
    doc["oracle_candidate"] = "true_neighbor_set"
    dump_json(path, doc)
    audit_log(f"oracle {spec['id']} {size}")
    if device.type == "cuda":
        torch.cuda.empty_cache()


def refresh_oracle_identity(difficulty, size, bundle, device):
    path = AUDIT / "frozen" / f"identity_{difficulty}_{size}.json"
    doc = load_json(path)
    if doc.get("oracle_candidate") == "true_neighbor_set":
        return
    fit = np.load(STUDY / "fits" / f"identity_{difficulty}_{size}_identity.npz")
    spec = {"id": f"identity_{difficulty}", "layers": 1}
    doc["kinds"]["identity"]["oracle_neighbor"] = _oracle_for_fit("identity", fit, None, bundle, device, spec)
    fit.close()
    doc["oracle_candidate"] = "true_neighbor_set"
    dump_json(path, doc)
    audit_log(f"oracle identity {difficulty} {size}")
