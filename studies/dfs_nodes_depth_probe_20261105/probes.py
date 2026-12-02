"""Linear and fixed MLP probes. Test scores never choose a layer or a hyperparameter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import (
    CODE_VERSION,
    LINEAR_LR,
    LINEAR_WD,
    MAX_EPOCHS,
    METRIC_NAMES,
    MLP_DROPOUT,
    MLP_HIDDEN,
    MLP_LR,
    MLP_WD,
    PATIENCE,
    PHASES,
    PROBE_INITS,
    SET_TASKS,
    SLICES,
    SPLITS,
    STUDY,
    TASKS,
    dump_json,
    load_json,
    log,
)
from corpus import load_corpus

PARENT_SET = {"parent_next", "parent_out", "parent_open"}
METRIC_INDEX = {name: index for index, name in enumerate(METRIC_NAMES)}


def balanced_weights(query, variant, mask):
    """Each query sums to 1. Variants that occur in ``mask`` share it, then positions."""

    weights = np.zeros(len(query), np.float64)
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    if idx.size == 0:
        return weights
    q = np.asarray(query, dtype=np.int64)[idx]
    v = np.asarray(variant, dtype=np.int64)[idx]
    key = q * 16 + v
    uniq, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    _, q_inverse, q_counts = np.unique(uniq // 16, return_inverse=True, return_counts=True)
    share = (1.0 / q_counts[q_inverse]) / counts
    weights[idx] = share[inverse]
    return weights


def _auroc(score, label, weight):
    if score.numel() == 0:
        return float("nan")
    order = torch.argsort(score, stable=True)
    label = label[order].bool()
    score = score[order]
    weight = weight[order]
    change = torch.ones(score.shape[0], dtype=torch.bool, device=score.device)
    if score.shape[0] > 1:
        change[1:] = score[1:] != score[:-1]
    group = torch.cumsum(change, 0) - 1
    groups = int(group[-1]) + 1
    pos = torch.zeros(groups, device=score.device)
    neg = torch.zeros(groups, device=score.device)
    pos.scatter_add_(0, group, torch.where(label, weight, torch.zeros_like(weight)))
    neg.scatter_add_(0, group, torch.where(~label, weight, torch.zeros_like(weight)))
    positive = pos.sum()
    negative = neg.sum()
    if float(positive) <= 0 or float(negative) <= 0:
        return float("nan")
    below = torch.cumsum(neg, 0) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (positive * negative))


def _auprc(score, label, weight):
    if score.numel() == 0:
        return float("nan")
    order = torch.argsort(score, descending=True, stable=True)
    label = label[order].bool()
    score = score[order]
    weight = weight[order]
    change = torch.ones(score.shape[0], dtype=torch.bool, device=score.device)
    if score.shape[0] > 1:
        change[1:] = score[1:] != score[:-1]
    group = torch.cumsum(change, 0) - 1
    groups = int(group[-1]) + 1
    pos = torch.zeros(groups, device=score.device)
    tot = torch.zeros(groups, device=score.device)
    pos.scatter_add_(0, group, torch.where(label, weight, torch.zeros_like(weight)))
    tot.scatter_add_(0, group, weight)
    cpos = torch.cumsum(pos, 0)
    ctot = torch.cumsum(tot, 0)
    positive = cpos[-1]
    if float(positive) <= 0:
        return float("nan")
    precision = cpos / ctot.clamp_min(1e-12)
    return float((precision * pos).sum() / positive)


def _candidate_flat(score, label, cand, row_weight):
    mask = cand & (row_weight[:, None] > 0)
    flat_weight = row_weight[:, None].expand_as(score)[mask]
    return score[mask], label[mask], flat_weight


def _best_threshold(score, label, cand, row_weight):
    thresholds = torch.linspace(0.02, 0.98, 49, device=score.device)
    label_b = label > 0.5
    weight = row_weight[:, None] * cand
    best_t, best_f = 0.5, -1.0
    for start in range(0, thresholds.numel(), 7):
        chunk = thresholds[start:start + 7]
        pred = score[None] >= chunk[:, None, None]
        true = label_b[None] & cand[None]
        pred = pred & cand[None]
        ww = weight[None]
        tp = (pred & true).float() * ww
        fp = (pred & ~true).float() * ww
        fn = (~pred & true).float() * ww
        tp_s, fp_s, fn_s = tp.sum((1, 2)), fp.sum((1, 2)), fn.sum((1, 2))
        prec = tp_s / (tp_s + fp_s).clamp_min(1e-12)
        rec = tp_s / (tp_s + fn_s).clamp_min(1e-12)
        f1 = torch.where(prec + rec > 0, 2 * prec * rec / (prec + rec).clamp_min(1e-12), torch.zeros_like(prec))
        for value, threshold in zip(f1.tolist(), chunk.tolist()):
            if value > best_f:
                best_f = value
                best_t = threshold
    return best_t


def _decision_rows(score, label, cand, threshold, gold):
    """Per-position decisions. Slice weights are applied later, so this runs once."""

    pred = (score >= threshold) & cand
    true = (label > 0.5) & cand
    exact = ((pred == true) | ~cand).all(dim=1).float()
    size_error = (pred.float().sum(1) - true.float().sum(1)).abs()
    k = true.float().sum(1).to(torch.long)
    rank = score.masked_fill(~cand, -1e9).argsort(dim=1, descending=True).argsort(dim=1)
    topk = (((rank < k[:, None]) == true) | ~cand).all(dim=1).float()
    tp = (pred & true).float().sum(1)
    fp = (pred & ~true & cand).float().sum(1)
    fn = (~pred & true).float().sum(1)
    hit = None
    if gold is not None:
        if gold.device != score.device:
            gold = gold.to(score.device)
        hit = (score.masked_fill(~cand, -1e9).argmax(dim=1) == gold).float()
    return exact, size_error, topk, tp, fp, fn, hit


def _bce(logits, label, cand, weight, pos_weight):
    loss = F.binary_cross_entropy_with_logits(logits, label, reduction="none", pos_weight=pos_weight)
    mask = cand.float() * weight[:, None]
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def _ce(logits, gold, cand, weight):
    masked = logits.masked_fill(~cand, -1e9)
    loss = F.cross_entropy(masked, gold, reduction="none")
    return (loss * weight).sum() / weight.sum().clamp_min(1.0)


def _loss(net, x, label, cand, weight, pos_weight, parent, gold):
    keep = weight > 0
    if not bool(keep.any()):
        return x.new_zeros(())
    logits = net(x[keep])
    if parent:
        return _ce(logits, gold[keep], cand[keep], weight[keep])
    return _bce(logits, label[keep], cand[keep], weight[keep], pos_weight)


class MLPHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, MLP_HIDDEN)
        self.fc2 = nn.Linear(MLP_HIDDEN, 256)
        self.drop = MLP_DROPOUT

    def forward(self, x):
        hidden = F.gelu(self.fc1(x))
        hidden = F.dropout(hidden, self.drop, self.training)
        return self.fc2(hidden)


def _optimizer(net, mlp):
    decay, plain = [], []
    for parameter in net.parameters():
        (plain if parameter.ndim == 1 else decay).append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": MLP_WD if mlp else LINEAR_WD},
         {"params": plain, "weight_decay": 0.0}],
        lr=MLP_LR if mlp else LINEAR_LR,
    )


def _init_net(width, mlp, seed):
    torch.manual_seed(seed)
    net = MLPHead(width) if mlp else nn.Linear(width, 256)
    return net


def train_matrix(x, label, cand, gold, query, variant, split, phase, eligible, parent_rows, mlp, parent, inits, select_best, device, task_index):
    """Train every layer and init. ``x`` is standardized [N, L, D] on device."""

    n_pos, n_layers, width = x.shape
    thresholds = np.full((n_layers, inits), 0.5, np.float32)
    epochs = np.zeros((n_layers, inits), np.int16)
    metrics = np.full((n_layers, inits, len(SPLITS), len(SLICES), len(METRIC_NAMES)), np.nan, np.float64)
    untrained = np.full_like(metrics, np.nan)
    weights = []
    train_rows = (split == 0) & eligible
    val_rows = (split == 1) & eligible
    train_w = torch.as_tensor(balanced_weights(query.cpu().numpy(), variant.cpu().numpy(), train_rows.cpu().numpy()), device=device, dtype=x.dtype)
    val_w = torch.as_tensor(balanced_weights(query.cpu().numpy(), variant.cpu().numpy(), val_rows.cpu().numpy()), device=device, dtype=x.dtype)
    if parent:
        pos_weight = x.new_tensor(1.0)
    else:
        mask = cand.float() * train_w[:, None]
        positive = (label * mask).sum()
        negative = ((1 - label) * mask).sum()
        ratio = float(negative / positive.clamp_min(1e-8))
        pos_weight = x.new_tensor(float(min(20.0, max(1.0, ratio))))
    for layer in range(n_layers):
        layer_w = []
        features = x[:, layer, :]
        for init in range(inits):
            seed = 1_000_003 * (init + 1) + 97 * task_index + 13 * layer + (5 if mlp else 0)
            net = _init_net(width, mlp, seed).to(device)
            untrained[layer, init] = _eval_net(
                net, features, label, cand, gold, query, variant, split, phase, eligible, parent_rows, parent
            )
            opt = _optimizer(net, mlp)
            best_state = {key: value.detach().clone() for key, value in net.state_dict().items()}
            best_loss = float("inf")
            stall = 0
            ran = 0
            for epoch in range(MAX_EPOCHS):
                net.train()
                opt.zero_grad(set_to_none=True)
                loss = _loss(net, features, label, cand, train_w, pos_weight, parent, gold)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at layer {layer} init {init} epoch {epoch}")
                loss.backward()
                opt.step()
                ran = epoch + 1
                if not select_best:
                    continue
                net.eval()
                with torch.no_grad():
                    val_loss = _loss(net, features, label, cand, val_w, pos_weight, parent, gold)
                if float(val_loss) < best_loss - 1e-6:
                    best_loss = float(val_loss)
                    best_state = {key: value.detach().clone() for key, value in net.state_dict().items()}
                    stall = 0
                else:
                    stall += 1
                    if stall >= PATIENCE:
                        break
            if select_best:
                net.load_state_dict(best_state)
            net.eval()
            epochs[layer, init] = ran
            with torch.no_grad():
                logits = net(features)
                prob = _probabilities(logits, cand, parent)
                row_w = val_w
                if parent:
                    thresholds[layer, init] = 0.5
                else:
                    thresholds[layer, init] = _best_threshold(prob, label, cand, row_w) if bool((row_w > 0).any()) else 0.5
                metrics[layer, init] = evaluate_scores(
                    prob, label, cand, query, variant, split, phase, eligible, parent_rows,
                    gold if parent else None, float(thresholds[layer, init]),
                )
            layer_w.append({key: value.detach().cpu() for key, value in net.state_dict().items()})
            del net, opt
        weights.append(layer_w)
    return {
        "metrics": metrics,
        "untrained": untrained,
        "weights": weights,
        "epochs": epochs,
        "threshold": thresholds,
        "pos_weight": float(pos_weight),
    }


def _probabilities(logits, cand, parent):
    if parent:
        return torch.softmax(logits.masked_fill(~cand, -1e9), dim=-1)
    return torch.sigmoid(logits)


def _eval_net(net, features, label, cand, gold, query, variant, split, phase, eligible, parent_rows, parent):
    net.eval()
    with torch.no_grad():
        prob = _probabilities(net(features), cand, parent)
        # Untrained threshold is the fixed 0.5; it is not chosen on test.
        return evaluate_scores(
            prob, label, cand, query, variant, split, phase, eligible, parent_rows,
            gold if parent else None, 0.5,
        )


def _reduce_slice(score, label, cand, row_weight, exact, size_error, topk, tp, fp, fn, hit, threshold):
    active = row_weight > 0
    flat_score, flat_label, flat_weight = _candidate_flat(score, label, cand, row_weight)
    if not bool(active.any()):
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "positive_rate": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "exact": float("nan"),
            "size_error": float("nan"),
            "topk_exact": float("nan"),
            "threshold": float(threshold),
            "n_positions": 0,
            "top1": float("nan"),
        }
    denom = row_weight[active].sum().clamp_min(1e-12)
    precision = (tp * row_weight).sum() / (tp * row_weight + fp * row_weight).sum().clamp_min(1e-12)
    recall = (tp * row_weight).sum() / (tp * row_weight + fn * row_weight).sum().clamp_min(1e-12)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12) if float(precision + recall) > 0 else score.new_zeros(())
    positive = flat_weight[flat_label > 0.5].sum() if flat_weight.numel() else score.new_zeros(())
    base = positive / flat_weight.sum().clamp_min(1e-12) if flat_weight.numel() else score.new_zeros(())
    top1 = float("nan") if hit is None else float((hit[active] * row_weight[active]).sum() / denom)
    return {
        "auroc": _auroc(flat_score, flat_label, flat_weight) if flat_weight.numel() else float("nan"),
        "auprc": _auprc(flat_score, flat_label, flat_weight) if flat_weight.numel() else float("nan"),
        "positive_rate": float(base),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "exact": float((exact[active] * row_weight[active]).sum() / denom),
        "size_error": float((size_error[active] * row_weight[active]).sum() / denom),
        "topk_exact": float((topk[active] * row_weight[active]).sum() / denom),
        "threshold": float(threshold),
        "n_positions": int(active.sum()),
        "top1": top1,
    }


def evaluate_scores(score, label, cand, query, variant, split, phase, eligible, parent_rows, gold, threshold):
    out = np.full((len(SPLITS), len(SLICES), len(METRIC_NAMES)), np.nan, np.float64)
    exact, size_error, topk, tp, fp, fn, hit = _decision_rows(score, label, cand, threshold, gold)
    query_np = query.detach().cpu().numpy()
    variant_np = variant.detach().cpu().numpy()
    split_codes = {"val": 1, "test": 2}
    phase_of = {name: index for index, name in enumerate(PHASES)}
    for split_i, split_name in enumerate(SPLITS):
        for slice_i, slice_name in enumerate(SLICES):
            mask = (split == split_codes[split_name]) & eligible
            if slice_name == "parent_active":
                mask = (split == split_codes[split_name]) & parent_rows & eligible
            elif slice_name != "all":
                mask = mask & (phase == phase_of[slice_name])
            row_w = torch.as_tensor(
                balanced_weights(query_np, variant_np, mask.detach().cpu().numpy()),
                device=score.device,
                dtype=score.dtype,
            )
            bundle = _reduce_slice(score, label, cand, row_w, exact, size_error, topk, tp, fp, fn, hit, threshold)
            for name, value in bundle.items():
                out[split_i, slice_i, METRIC_INDEX[name]] = value
            active = row_w > 0
            if not bool(active.any()):
                out[split_i, slice_i, METRIC_INDEX["n_queries"]] = 0
            else:
                out[split_i, slice_i, METRIC_INDEX["n_queries"]] = float(torch.unique(query[active]).numel())
    return out


def _pack_linear(weights):
    layers = []
    for layer in weights:
        inits_w, inits_b = [], []
        for state in layer:
            inits_w.append(state["weight"].numpy())
            inits_b.append(state["bias"].numpy())
        layers.append((np.stack(inits_w), np.stack(inits_b)))
    weight = np.stack([item[0] for item in layers])
    bias = np.stack([item[1] for item in layers])
    return weight, bias


def _pack_mlp(weights):
    w1, b1, w2, b2 = [], [], [], []
    for layer in weights:
        w1.append(np.stack([state["fc1.weight"].numpy() for state in layer]))
        b1.append(np.stack([state["fc1.bias"].numpy() for state in layer]))
        w2.append(np.stack([state["fc2.weight"].numpy() for state in layer]))
        b2.append(np.stack([state["fc2.bias"].numpy() for state in layer]))
    return np.stack(w1), np.stack(b1), np.stack(w2), np.stack(b2)


def _candidate_matrix(corpus):
    raws = corpus["seq_raw"][corpus["pos_seq"]].astype(np.int64)
    cand = np.zeros((raws.shape[0], 256), dtype=bool)
    cand[np.arange(raws.shape[0])[:, None], raws] = True
    return cand


def _task_arrays(corpus, task, device):
    n = corpus["y"].shape[0]
    cand = torch.as_tensor(_candidate_matrix(corpus), device=device)
    parent_raw = corpus["pos_parent_raw"].astype(np.int64)
    active = torch.as_tensor(corpus["pos_parent_active"].astype(bool) & (parent_raw >= 0), device=device)
    if task == "parent_next":
        label_np = np.zeros((n, 256), np.float32)
        rows = np.flatnonzero(corpus["pos_parent_active"].astype(bool) & (parent_raw >= 0))
        if len(rows):
            label_np[rows, parent_raw[rows]] = 1
        label = torch.as_tensor(label_np, device=device)
        gold = torch.as_tensor(np.where(parent_raw >= 0, parent_raw, 0), device=device)
        eligible = active
        parent = True
    else:
        task_i = SET_TASKS.index(task)
        label = torch.as_tensor(corpus["y"][:, task_i].astype(np.float32), device=device)
        gold = None
        eligible = active if task in PARENT_SET else torch.ones(n, dtype=torch.bool, device=device)
        parent = False
    if parent:
        safe = parent_raw.copy()
        safe[safe < 0] = 0
        bad = corpus["pos_parent_active"].astype(bool) & (parent_raw >= 0) & ~_candidate_matrix(corpus)[np.arange(n), safe]
        if bad.any():
            raise RuntimeError(f"{task} gold falls outside the graph")
    return label, cand, gold, eligible, parent, active


def _standardize(features, train):
    mu = features[train].mean(axis=0)
    sd = features[train].std(axis=0)
    sd = np.maximum(sd, 1e-6)
    return ((features - mu) / sd).astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


def _done(path, align):
    marker = Path(str(path) + ".json")
    if not path.exists() or not marker.exists():
        return False
    meta = load_json(marker)
    return meta.get("code_version") == CODE_VERSION and meta.get("align_sha256") == align and meta.get("complete")


def fit_hidden(spec, size, kind, device, force=False):
    meta, corpus = load_corpus(spec["difficulty"], size)
    path = STUDY / "fits" / f"{spec['id']}_{size}_{kind}.npz"
    if _done(path, meta["align_sha256"]) and not force:
        log(f"reuse fit {spec['id']} {size} {kind}")
        return
    acts = np.load(STUDY / "acts" / f"{spec['id']}_{size}.npz")
    hidden = acts["h"]
    n_layers = hidden.shape[1]
    train = corpus["pos_split"] == 0
    standardized = np.empty(hidden.shape, np.float32)
    mu = np.empty((n_layers, hidden.shape[2]), np.float32)
    sd = np.empty_like(mu)
    for layer in range(n_layers):
        standardized[:, layer], mu[layer], sd[layer] = _standardize(hidden[:, layer].astype(np.float32), train)
    x = torch.as_tensor(standardized, device=device)
    query = torch.as_tensor(corpus["pos_query"].astype(np.int64), device=device)
    variant = torch.as_tensor(corpus["pos_variant"].astype(np.int64), device=device)
    split = torch.as_tensor(corpus["pos_split"].astype(np.int64), device=device)
    phase = torch.as_tensor(corpus["pos_phase"].astype(np.int64), device=device)
    metrics = np.full((len(TASKS), n_layers, PROBE_INITS, len(SPLITS), len(SLICES), len(METRIC_NAMES)), np.nan, np.float64)
    untrained = np.full_like(metrics, np.nan)
    epochs = np.zeros((len(TASKS), n_layers, PROBE_INITS), np.int16)
    threshold = np.full((len(TASKS), n_layers, PROBE_INITS), 0.5, np.float32)
    pos_weight = np.ones(len(TASKS), np.float32)
    stored = []
    mlp = kind == "mlp"
    for task_i, task in enumerate(TASKS):
        label, cand, gold, eligible, parent, parent_rows = _task_arrays(corpus, task, device)
        log(f"fit {spec['id']} {size} {kind} {task}")
        result = train_matrix(
            x, label, cand, gold, query, variant, split, phase, eligible, parent_rows,
            mlp=mlp, parent=parent, inits=PROBE_INITS, select_best=True, device=device, task_index=task_i,
        )
        metrics[task_i] = result["metrics"]
        untrained[task_i] = result["untrained"]
        epochs[task_i] = result["epochs"]
        threshold[task_i] = result["threshold"]
        pos_weight[task_i] = result["pos_weight"]
        stored.append(result["weights"])
        del label, cand, gold
    payload = {
        "metrics": metrics,
        "untrained": untrained,
        "epochs": epochs,
        "threshold": threshold,
        "pos_weight": pos_weight,
        "mu": mu,
        "sd": sd,
        "tasks": np.array(TASKS),
        "layers": np.arange(1, n_layers + 1),
    }
    if mlp:
        w1, b1, w2, b2 = [], [], [], []
        for task_weights in stored:
            a, b, c, d = _pack_mlp(task_weights)
            w1.append(a); b1.append(b); w2.append(c); b2.append(d)
        payload.update(w1=np.stack(w1), b1=np.stack(b1), w2=np.stack(w2), b2=np.stack(b2))
    else:
        weight, bias = [], []
        for task_weights in stored:
            a, b = _pack_linear(task_weights)
            weight.append(a); bias.append(b)
        payload.update(weight=np.stack(weight), bias=np.stack(bias))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)
    dump_json(Path(str(path) + ".json"), {
        "code_version": CODE_VERSION, "complete": True, "align_sha256": meta["align_sha256"],
        "kind": kind, "id": spec["id"], "size": size,
    })
    del x, acts
    if device.type == "cuda":
        torch.cuda.empty_cache()
    log(f"saved fit {spec['id']} {size} {kind}")


def fit_embedding(spec, size, device, force=False):
    meta, corpus = load_corpus(spec["difficulty"], size)
    path = STUDY / "fits" / f"{spec['id']}_{size}_embedding.npz"
    if _done(path, meta["align_sha256"]) and not force:
        log(f"reuse embedding {spec['id']} {size}")
        return
    acts = np.load(STUDY / "acts" / f"{spec['id']}_{size}.npz")
    features, mu, sd = _standardize(acts["emb"].astype(np.float32), corpus["pos_split"] == 0)
    x = torch.as_tensor(features, device=device)[:, None, :]
    _fit_single_width(spec, size, "embedding", corpus, x, mu[None], sd[None], np.array([0]), meta, device, mlp=False, inits=PROBE_INITS, select_best=True)
    del x, acts


def fit_identity(difficulty, size, device, force=False):
    meta, corpus = load_corpus(difficulty, size)
    path = STUDY / "fits" / f"identity_{difficulty}_{size}_identity.npz"
    if _done(path, meta["align_sha256"]) and not force:
        log(f"reuse identity {difficulty} {size}")
        return
    eye = np.eye(256, dtype=np.float32)
    raw = corpus["pos_raw"].astype(np.int64)
    features = eye[raw]
    z, mu, sd = _standardize(features, corpus["pos_split"] == 0)
    x = torch.as_tensor(z, device=device)[:, None, :]
    spec = {"id": f"identity_{difficulty}", "difficulty": difficulty}
    _fit_single_width(spec, size, "identity", corpus, x, mu[None], sd[None], np.array([0]), meta, device, mlp=False, inits=PROBE_INITS, select_best=True)


def fit_shuffle(spec, size, device, force=False):
    """Full epoch budget on train labels permuted against features. Val does not early-stop this control."""

    if spec["budget"] != "matched":
        return
    meta, corpus = load_corpus(spec["difficulty"], size)
    path = STUDY / "fits" / f"{spec['id']}_{size}_shuffle.npz"
    if _done(path, meta["align_sha256"]) and not force:
        log(f"reuse shuffle {spec['id']} {size}")
        return
    acts = np.load(STUDY / "acts" / f"{spec['id']}_{size}.npz")
    hidden = acts["h"].astype(np.float32)
    train = corpus["pos_split"] == 0
    standardized = np.empty_like(hidden)
    mu = np.empty((hidden.shape[1], hidden.shape[2]), np.float32)
    sd = np.empty_like(mu)
    for layer in range(hidden.shape[1]):
        standardized[:, layer], mu[layer], sd[layer] = _standardize(hidden[:, layer], train)
    rng = np.random.default_rng(20261105)
    order = np.flatnonzero(train)
    perm = rng.permutation(len(order))
    shuffled = {key: corpus[key] for key in corpus.files}
    for key in ("y", "pos_parent_raw", "pos_parent_active"):
        shuffled[key] = np.array(corpus[key], copy=True)
    # Candidate masks move with the label bundle via the sequence raw ids used by _task_arrays.
    shuffled["seq_raw"] = np.array(corpus["seq_raw"], copy=True)
    shuffled["pos_seq"] = np.array(corpus["pos_seq"], copy=True)
    donor = order[perm]
    shuffled["y"][order] = corpus["y"][donor]
    shuffled["pos_parent_raw"][order] = corpus["pos_parent_raw"][donor]
    shuffled["pos_parent_active"][order] = corpus["pos_parent_active"][donor]
    shuffled["pos_seq"][order] = corpus["pos_seq"][donor]
    x = torch.as_tensor(standardized, device=device)
    _fit_from_features(
        spec, size, "shuffle", shuffled, x, mu, sd, np.arange(1, hidden.shape[1] + 1), meta, device,
        mlp=False, inits=1, select_best=False,
    )
    del x, acts


def _fit_single_width(spec, size, kind, corpus, x, mu, sd, layers, meta, device, mlp, inits, select_best):
    _fit_from_features(spec, size, kind, corpus, x, mu, sd, layers, meta, device, mlp, inits, select_best)


def _fit_from_features(spec, size, kind, corpus, x, mu, sd, layers, meta, device, mlp, inits, select_best):
    n_layers = x.shape[1]
    query = torch.as_tensor(corpus["pos_query"].astype(np.int64), device=device)
    variant = torch.as_tensor(corpus["pos_variant"].astype(np.int64), device=device)
    split = torch.as_tensor(corpus["pos_split"].astype(np.int64), device=device)
    phase = torch.as_tensor(corpus["pos_phase"].astype(np.int64), device=device)
    metrics = np.full((len(TASKS), n_layers, inits, len(SPLITS), len(SLICES), len(METRIC_NAMES)), np.nan, np.float64)
    untrained = np.full_like(metrics, np.nan)
    epochs = np.zeros((len(TASKS), n_layers, inits), np.int16)
    threshold = np.full((len(TASKS), n_layers, inits), 0.5, np.float32)
    pos_weight = np.ones(len(TASKS), np.float32)
    stored = []
    for task_i, task in enumerate(TASKS):
        label, cand, gold, eligible, parent, parent_rows = _task_arrays(corpus, task, device)
        log(f"fit {spec['id']} {size} {kind} {task}")
        result = train_matrix(
            x, label, cand, gold, query, variant, split, phase, eligible, parent_rows,
            mlp=mlp, parent=parent, inits=inits, select_best=select_best, device=device, task_index=task_i,
        )
        metrics[task_i] = result["metrics"]
        untrained[task_i] = result["untrained"]
        epochs[task_i] = result["epochs"]
        threshold[task_i] = result["threshold"]
        pos_weight[task_i] = result["pos_weight"]
        stored.append(result["weights"])
    payload = {
        "metrics": metrics, "untrained": untrained, "epochs": epochs, "threshold": threshold,
        "pos_weight": pos_weight, "mu": np.asarray(mu, np.float32), "sd": np.asarray(sd, np.float32),
        "tasks": np.array(TASKS), "layers": np.asarray(layers),
    }
    if mlp:
        w1, b1, w2, b2 = [], [], [], []
        for task_weights in stored:
            a, b, c, d = _pack_mlp(task_weights)
            w1.append(a); b1.append(b); w2.append(c); b2.append(d)
        payload.update(w1=np.stack(w1), b1=np.stack(b1), w2=np.stack(w2), b2=np.stack(b2))
    else:
        weight, bias = [], []
        for task_weights in stored:
            a, b = _pack_linear(task_weights)
            weight.append(a); bias.append(b)
        payload.update(weight=np.stack(weight), bias=np.stack(bias))
    path = STUDY / "fits" / f"{spec['id']}_{size}_{kind}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)
    dump_json(Path(str(path) + ".json"), {
        "code_version": CODE_VERSION, "complete": True, "align_sha256": meta["align_sha256"],
        "kind": kind, "id": spec["id"], "size": size, "select_best": select_best, "inits": inits,
    })
    if device.type == "cuda":
        torch.cuda.empty_cache()


def write_controls(difficulty, size, force=False):
    meta, corpus = load_corpus(difficulty, size)
    path = STUDY / "controls" / f"{difficulty}_{size}.json"
    if path.exists() and not force:
        old = load_json(path)
        if old.get("code_version") == CODE_VERSION and old.get("align_sha256") == meta["align_sha256"]:
            return old
    n = meta["n_positions"]
    cand = _candidate_matrix(corpus)
    query = corpus["pos_query"]
    variant = corpus["pos_variant"]
    split = corpus["pos_split"]
    phase = corpus["pos_phase"]
    active = corpus["pos_parent_active"].astype(bool) & (corpus["pos_parent_raw"] >= 0)
    device = torch.device("cpu")
    controls = {
        "code_version": CODE_VERSION,
        "align_sha256": meta["align_sha256"],
        "n_nodes": meta["n_nodes"],
        "chance_top1": 1.0 / meta["n_nodes"],
        "visited_history_note": "On a legal prefix the visited set is exactly the consumed node tokens. That oracle is not a hidden-state probe.",
        "visited_history_oracle_exact": 1.0,
        "positive_rate_test": {},
        "frequency": {},
        "rules": {},
    }
    # Visited really is the prefix: re-check raw ids.
    visited_i = SET_TASKS.index("visited")
    for seq in range(meta["n_sequences"]):
        rows = np.flatnonzero(corpus["pos_seq"] == seq)
        order = rows[np.argsort(corpus["pos_tok"][rows])]
        seen = set()
        for row in order:
            seen.add(int(corpus["pos_raw"][row]))
            hot = corpus["y"][row, visited_i]
            if set(np.flatnonzero(hot)) != seen:
                raise RuntimeError("visited label is not the consumed token set")
    for task_i, task in enumerate(TASKS):
        if task == "parent_next":
            label = np.zeros((n, 256), np.float32)
            rows = np.flatnonzero(active)
            label[rows, corpus["pos_parent_raw"][rows]] = 1
            eligible = active
        else:
            label = corpus["y"][:, SET_TASKS.index(task)].astype(np.float32)
            eligible = active if task in PARENT_SET else np.ones(n, dtype=bool)
        train = (split == 0) & eligible
        test = (split == 2) & eligible
        w_train = balanced_weights(query, variant, train)
        w_test = balanced_weights(query, variant, test)
        train_mass = (w_train[:, None] * cand)
        positive = float((label * train_mass).sum())
        total = float(train_mass.sum())
        pos = (label * w_train[:, None] * cand).sum(0)
        tot = (w_train[:, None] * cand).sum(0)
        freq = np.divide(pos, tot, out=np.full(256, positive / max(total, 1e-8)), where=tot > 0)
        score = torch.as_tensor(np.broadcast_to(freq.astype(np.float32), (n, 256)).copy())
        label_t = torch.as_tensor(label)
        cand_t = torch.as_tensor(cand)
        eligible_t = torch.as_tensor(eligible)
        gold = None
        if task == "parent_next":
            gold = torch.as_tensor(np.where(corpus["pos_parent_raw"] >= 0, corpus["pos_parent_raw"], 0))
        val_w = torch.as_tensor(balanced_weights(query, variant, (split == 1) & eligible), dtype=torch.float32)
        threshold = 0.5 if task == "parent_next" else _best_threshold(score, label_t, cand_t, val_w)
        table = evaluate_scores(
            score, label_t, cand_t,
            torch.as_tensor(query.astype(np.int64)), torch.as_tensor(variant.astype(np.int64)),
            torch.as_tensor(split.astype(np.int64)), torch.as_tensor(phase.astype(np.int64)),
            eligible_t, torch.as_tensor(active), gold, float(threshold),
        )
        test_i = SPLITS.index("test")
        all_i = SLICES.index("all")
        controls["positive_rate_test"][task] = float((label * w_test[:, None] * cand).sum() / max((w_test[:, None] * cand).sum(), 1e-8))
        controls["frequency"][task] = {
            name: None if not np.isfinite(table[test_i, all_i, METRIC_INDEX[name]]) else float(table[test_i, all_i, METRIC_INDEX[name]])
            for name in ("auroc", "auprc", "f1", "exact", "top1", "n_positions", "n_queries")
        }
    rule_specs = {
        "always_current": corpus["pos_raw"].astype(np.int64),
        "always_direct_parent": np.where(corpus["pos_disc_raw"] >= 0, corpus["pos_disc_raw"], corpus["pos_source_raw"]).astype(np.int64),
        "always_source": corpus["pos_source_raw"].astype(np.int64),
    }
    gold = corpus["pos_parent_raw"].astype(np.int64)
    for name, pred in rule_specs.items():
        controls["rules"][name] = {}
        for slice_name in ("all", "down", "backtrack_1", "backtrack_multi"):
            mask = (split == 2) & active
            if slice_name not in ("all",):
                mask = mask & (phase == PHASES.index(slice_name))
            weights = balanced_weights(query, variant, mask)
            if weights.sum() <= 0:
                controls["rules"][name][slice_name] = {"accuracy": None, "n_positions": 0, "n_queries": 0}
                continue
            correct = (pred == gold) & mask
            acc = float((correct * weights).sum() / weights.sum())
            controls["rules"][name][slice_name] = {
                "accuracy": acc,
                "n_positions": int(mask.sum()),
                "n_queries": int(len(np.unique(query[mask]))),
            }
    path.parent.mkdir(parents=True, exist_ok=True)
    dump_json(path, controls)
    log(f"controls {difficulty} {size}")
    return controls


def probe_logits(fit, features, task_i, layer, init):
    """``features`` is ``[N, D]`` already standardized for ``layer``."""

    def taken(name):
        return torch.as_tensor(fit[name][task_i, layer, init], device=features.device, dtype=features.dtype)

    if "w1" in fit:
        hidden = F.gelu(features @ taken("w1").T + taken("b1"))
        return hidden @ taken("w2").T + taken("b2")
    return features @ taken("weight").T + taken("bias")


def score_saved(fit_path, features, corpus, device):
    """Apply a frozen probe. Standardization and thresholds come from the reference fit."""

    fit = np.load(fit_path)
    mu = np.asarray(fit["mu"], np.float32)
    sd = np.asarray(fit["sd"], np.float32)
    if mu.ndim == 1:
        mu, sd = mu[None], sd[None]
    if features.ndim != 3:
        raise RuntimeError("score_saved expects features [N, L, D]")
    x = torch.as_tensor((features.astype(np.float32) - mu) / sd, device=device)
    n_init = int(fit["w1"].shape[2] if "w1" in fit else fit["weight"].shape[2])
    n_layers = x.shape[1]
    out = np.full((len(TASKS), n_layers, n_init, len(SPLITS), len(SLICES), len(METRIC_NAMES)), np.nan)
    query = torch.as_tensor(corpus["pos_query"].astype(np.int64), device=device)
    variant = torch.as_tensor(corpus["pos_variant"].astype(np.int64), device=device)
    split = torch.as_tensor(corpus["pos_split"].astype(np.int64), device=device)
    phase = torch.as_tensor(corpus["pos_phase"].astype(np.int64), device=device)
    for task_i, task in enumerate(TASKS):
        label, cand, gold, eligible, parent, parent_rows = _task_arrays(corpus, task, device)
        for layer in range(n_layers):
            for init in range(n_init):
                logits = probe_logits(fit, x[:, layer], task_i, layer, init).to(device)
                prob = _probabilities(logits, cand, parent)
                threshold = float(fit["threshold"][task_i, layer, init])
                out[task_i, layer, init] = evaluate_scores(
                    prob, label, cand, query, variant, split, phase, eligible, parent_rows,
                    gold if parent else None, threshold,
                )
    fit.close()
    return out


def synthetic_check(device):
    """A linearly separable toy problem must be recoverable before any model test score is read."""

    probe = balanced_weights(np.array([0, 0, 0, 1]), np.array([0, 0, 1, 0]), np.ones(4, dtype=bool))
    if not np.allclose(probe, [0.25, 0.25, 0.5, 1.0]):
        raise RuntimeError(f"query weights are not balanced: {probe}")
    rng = np.random.default_rng(0)
    n, width = 900, 16
    features = rng.normal(size=(n, width)).astype(np.float32)
    label = np.zeros((n, 256), np.float32)
    label[:, 0] = (features[:, 0] > 0).astype(np.float32)
    label[:, 1] = (features[:, 1] > 0).astype(np.float32)
    cand_np = np.zeros((n, 256), dtype=bool)
    cand_np[:, :8] = True
    split_np = np.zeros(n, np.int64)
    split_np[550:720] = 1
    split_np[720:] = 2
    query_np = np.arange(n) // 2
    variant_np = np.arange(n) % 2
    phase_np = np.zeros(n, np.int64)
    z, _, _ = _standardize(features, split_np == 0)
    x = torch.as_tensor(z, device=device)[:, None, :]
    label_t = torch.as_tensor(label, device=device)
    cand = torch.as_tensor(cand_np, device=device)
    eligible = torch.ones(n, dtype=torch.bool, device=device)
    result = train_matrix(
        x, label_t, cand, None,
        torch.as_tensor(query_np, device=device), torch.as_tensor(variant_np, device=device),
        torch.as_tensor(split_np, device=device), torch.as_tensor(phase_np, device=device), eligible, eligible,
        mlp=False, parent=False, inits=1, select_best=True, device=device, task_index=0,
    )
    test_i = SPLITS.index("test")
    all_i = SLICES.index("all")
    auroc = result["metrics"][0, 0, test_i, all_i, METRIC_INDEX["auroc"]]
    auprc = result["metrics"][0, 0, test_i, all_i, METRIC_INDEX["auprc"]]
    mlp_result = train_matrix(
        x, label_t, cand, None,
        torch.as_tensor(query_np, device=device), torch.as_tensor(variant_np, device=device),
        torch.as_tensor(split_np, device=device), torch.as_tensor(phase_np, device=device), eligible, eligible,
        mlp=True, parent=False, inits=1, select_best=True, device=device, task_index=0,
    )
    mlp_auroc = mlp_result["metrics"][0, 0, test_i, all_i, METRIC_INDEX["auroc"]]
    mlp_auprc = mlp_result["metrics"][0, 0, test_i, all_i, METRIC_INDEX["auprc"]]
    log(f"synthetic linear AUROC {auroc:.3f} AUPRC {auprc:.3f} mlp AUROC {mlp_auroc:.3f} AUPRC {mlp_auprc:.3f}")
    if not (auroc > 0.95 and mlp_auroc > 0.95):
        raise RuntimeError(f"probe optimizer failed the separable check: linear {auroc} mlp {mlp_auroc}")
    dump_json(STUDY / "synthetic_probe.json", {
        "code_version": CODE_VERSION, "max_epochs": MAX_EPOCHS,
        "linear_auroc": auroc, "linear_auprc": auprc,
        "mlp_auroc": mlp_auroc, "mlp_auprc": mlp_auprc, "passed": True,
    })
