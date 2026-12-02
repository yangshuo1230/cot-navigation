"""Pooled candidate AUPRC is not the mean of per-position average precision."""

from __future__ import annotations

import numpy as np
import torch

from probes import _auprc, _auroc, _best_threshold, balanced_weights, evaluate_scores


def position_average_precision(score, label, cand):
    """Stable-sort AP inside each position. Empty positive sets are NaN.

    Non-candidates are placed after every real score, so variable candidate
    counts stay comparable. Ties inside the candidate list are broken by a
    stable descending sort. The pooled AUPRC averages tied scores instead.
    """

    masked = score.masked_fill(~cand, -1e9)
    order = torch.argsort(masked, dim=1, descending=True, stable=True)
    ordered_y = label.gather(1, order) > 0.5
    ordered_c = cand.gather(1, order)
    positive = ordered_y & ordered_c
    npos = positive.sum(1)
    precision = positive.float().cumsum(1) / ordered_c.float().cumsum(1).clamp_min(1)
    ap = (precision * positive.float()).sum(1) / npos.clamp_min(1).float()
    return torch.where(npos > 0, ap, torch.full_like(ap, float("nan")))


def query_macro(values, query, variant, mask):
    """Each query in ``mask`` sums to 1. Variants and positions inside it share that 1."""

    weights = balanced_weights(query, variant, mask)
    queries = np.unique(np.asarray(query)[np.asarray(mask, dtype=bool)]) if np.any(mask) else np.array([], np.int64)
    if weights.sum() <= 0:
        return float("nan"), 0
    return float((values * weights).sum() / weights.sum()), int(queries.size)


def describe_rows(label, cand, query, variant, split, eligible):
    mask = (np.asarray(split) == 2) & np.asarray(eligible, dtype=bool)
    weights = balanced_weights(query, variant, mask)
    label = np.asarray(label)
    cand = np.asarray(cand, dtype=bool)
    positive = label > 0.5
    pos_count = (positive & cand).sum(1)
    cand_count = cand.sum(1)
    empty = mask & (pos_count == 0)
    zero_cand = mask & (cand_count == 0)
    mass = float((weights[:, None] * cand).sum())
    pos_mass = float((weights[:, None] * cand * positive).sum())
    return {
        "n_positions": int(mask.sum()),
        "n_queries": int(np.unique(np.asarray(query)[mask]).size) if mask.any() else 0,
        "n_empty_label": int(empty.sum()),
        "n_zero_candidates": int(zero_cand.sum()),
        "n_positive_positions": int((mask & (pos_count > 0)).sum()),
        "empty_fraction": float(empty.sum() / mask.sum()) if mask.any() else float("nan"),
        "mean_candidates": float(cand_count[mask].mean()) if mask.any() else float("nan"),
        "positive_rate": pos_mass / mass if mass > 0 else float("nan"),
        "pooled_positive_mass": pos_mass,
    }


def score_probabilities(prob, label, cand, query, variant, split, phase, eligible, parent_rows, gold, device):
    """Val chooses the F1 threshold. Test does not choose it or the layer."""

    query_t = torch.as_tensor(query, device=device)
    variant_t = torch.as_tensor(variant, device=device)
    split_t = torch.as_tensor(split, device=device)
    phase_t = torch.as_tensor(phase, device=device)
    eligible_t = torch.as_tensor(eligible, device=device)
    parent_t = torch.as_tensor(parent_rows, device=device)
    val_mask = (split == 1) & eligible
    val_w = torch.as_tensor(balanced_weights(query, variant, val_mask), device=device, dtype=prob.dtype)
    if gold is None:
        threshold = _best_threshold(prob, label, cand, val_w) if bool((val_w > 0).any()) else 0.5
    else:
        threshold = 0.5
    table = evaluate_scores(
        prob, label, cand, query_t, variant_t, split_t, phase_t, eligible_t, parent_t, gold, float(threshold),
    )
    from probes import METRIC_INDEX, SPLITS, SLICES
    test_i = SPLITS.index("test")
    val_i = SPLITS.index("val")
    all_i = SLICES.index("all")
    names = (
        "auroc", "auprc", "positive_rate", "precision", "recall", "f1", "exact",
        "size_error", "topk_exact", "threshold", "n_positions", "n_queries", "top1",
    )
    cell = {name: float(table[test_i, all_i, METRIC_INDEX[name]]) for name in names}
    val_auprc = float(table[val_i, all_i, METRIC_INDEX["auprc" if gold is None else "top1"]])
    ap = position_average_precision(prob, label, cand)
    ap_np = ap.detach().float().cpu().numpy()
    defined = np.isfinite(ap_np) & (split == 2) & eligible
    macro, n_ap_queries = query_macro(np.nan_to_num(ap_np, nan=0.0), query, variant, defined)
    info = describe_rows(label.detach().cpu().numpy(), cand.detach().cpu().numpy(), query, variant, split, eligible)
    cell.update({
        "pooled_auprc": cell["auprc"],
        "pooled_auroc": cell["auroc"],
        "position_ap": macro,
        "n_queries_ap": n_ap_queries,
        "val_select": val_auprc,
        "threshold": float(threshold),
        "oracle_cardinality_topk": cell["topk_exact"],
        **{key: info[key] for key in (
            "n_empty_label", "n_positive_positions", "empty_fraction", "mean_candidates", "n_zero_candidates",
        )},
    })
    return cell
