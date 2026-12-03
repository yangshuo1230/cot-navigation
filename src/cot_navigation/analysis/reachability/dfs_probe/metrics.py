"""Probe and final-answer metrics.

Zero denominators are None, never 0 or 1. Single-label decisions are argmax.
Set decisions are independent sigmoids. Micro pools every masked membership
decision. Macro is the unweighted mean across queries, or across records, of
the same ratio; a query whose ratio is undefined is omitted from that mean
and counted, not filled with zero.

Final-answer positives are reachable queries. Only YES/NO predictions enter
the confusion matrix. Missing and truncated answers stay in their own cells
and count as wrong in full-sample accuracy.
"""
from __future__ import annotations

import numpy as np


def ratio(numerator, denominator):
    if denominator is None or int(denominator) == 0:
        return None
    return float(numerator) / float(denominator)


def _f1(precision, recall):
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return None
    return 2 * precision * recall / (precision + recall)


def _pack_counts(tp, tn, fp, fn):
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    balanced = None if recall is None or specificity is None else 0.5 * (recall + specificity)
    total = tp + tn + fp + fn
    return {
        'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn),
        # F1 is zero for a complete miss, including no predicted positives.
        # It is undefined only when TP=FP=FN=0 (no positives on either side).
        'precision': precision, 'recall': recall, 'f1': ratio(2 * tp, 2 * tp + fp + fn),
        'specificity': specificity, 'balanced_accuracy': balanced,
        'accuracy': ratio(tp + tn, total), 'support_positive': int(tp + fn),
        'support_negative': int(tn + fp), 'n': int(total),
    }


def classification_metrics(y, pred, query, record=None):
    """Argmax labels. ``y`` and ``pred`` are integer class ids."""
    y = np.asarray(y)
    pred = np.asarray(pred)
    query = np.asarray(query)
    if len(y) == 0:
        return {'n': 0, 'accuracy': None, 'balanced_accuracy': None, 'per_class': [],
                'macro_query_accuracy': None, 'macro_record_accuracy': None,
                'n_queries': 0, 'n_records': 0}
    classes = sorted(set(y.tolist()) | set(pred.tolist()))
    per_class = []
    recalls = []
    for cls in classes:
        support = int((y == cls).sum())
        hit = int(((y == cls) & (pred == cls)).sum())
        rec = ratio(hit, support)
        if support:
            recalls.append(rec)
        per_class.append({'class': int(cls), 'support': support, 'correct': hit, 'recall': rec})
    correct = pred == y
    return {
        'n': int(len(y)),
        'accuracy': float(correct.mean()),
        'balanced_accuracy': float(np.mean(recalls)) if recalls else None,
        'majority_accuracy': ratio(int(np.bincount(y).max()), len(y)),
        'per_class': per_class,
        'macro_query_accuracy': _group_mean(correct, query),
        'macro_record_accuracy': None if record is None else _group_mean(correct, record),
        'n_queries': int(len(np.unique(query))),
        'n_records': 0 if record is None else int(len(np.unique(record))),
    }


def _group_mean(correct, group):
    values = []
    for key in np.unique(group):
        take = group == key
        if take.any():
            values.append(float(np.asarray(correct)[take].mean()))
    if not values:
        return None
    return float(np.mean(values))


def set_counts(y, pred, mask):
    y = np.asarray(y, dtype=bool)
    pred = np.asarray(pred, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    tp = int((pred & y & mask).sum())
    tn = int((~pred & ~y & mask).sum())
    fp = int((pred & ~y & mask).sum())
    fn = int((~pred & y & mask).sum())
    return _pack_counts(tp, tn, fp, fn)


def _row_exact(y, pred, mask):
    if len(y) == 0:
        return np.zeros(0, dtype=bool)
    return ((pred == y) | ~mask).all(axis=1)


def set_metrics(y, pred, mask, query, record=None, sizes=None):
    """Membership metrics plus empty-set and query/record aggregates.

    ``sizes`` is the target set size of each row. Empty targets are included
    in micro counts (they contribute true negatives) and are also reported
    alone. Recall over an empty positive class is None.
    """
    y = np.asarray(y, dtype=bool)
    pred = np.asarray(pred, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    query = np.asarray(query)
    if sizes is None:
        sizes = y.sum(axis=1) if len(y) else np.zeros(0, dtype=int)
    sizes = np.asarray(sizes)
    overall = set_counts(y, pred, mask)
    exact = _row_exact(y, pred, mask)
    overall['exact_set_accuracy'] = ratio(int(exact.sum()), len(y))
    overall['mean_set_size'] = float(sizes.mean()) if len(sizes) else None
    empty = sizes == 0
    nonempty = ~empty
    overall['empty_rows'] = int(empty.sum())
    overall['nonempty_rows'] = int(nonempty.sum())
    overall['empty_exact_accuracy'] = ratio(int(exact[empty].sum()), int(empty.sum())) if empty.any() else None
    overall['nonempty_exact_accuracy'] = ratio(int(exact[nonempty].sum()), int(nonempty.sum())) if nonempty.any() else None
    if nonempty.any():
        overall['nonempty'] = set_counts(y[nonempty], pred[nonempty], mask[nonempty])
        overall['nonempty']['exact_set_accuracy'] = ratio(int(exact[nonempty].sum()), int(nonempty.sum()))
    else:
        overall['nonempty'] = None
    overall['macro_query'] = _macro_sets(y, pred, mask, query)
    overall['macro_record'] = None if record is None else _macro_sets(y, pred, mask, record)
    return overall


def _macro_sets(y, pred, mask, group):
    packs = []
    undefined = {'f1': 0, 'precision': 0, 'recall': 0, 'specificity': 0, 'balanced_accuracy': 0}
    keys = []
    for key in np.unique(group):
        take = group == key
        pack = set_counts(y[take], pred[take], mask[take])
        exact = _row_exact(y[take], pred[take], mask[take])
        pack['exact_set_accuracy'] = ratio(int(exact.sum()), int(take.sum()))
        packs.append(pack)
        keys.append(key)
    if not packs:
        return {'n_groups': 0}
    out = {'n_groups': len(packs)}
    for name in ('f1', 'precision', 'recall', 'specificity', 'balanced_accuracy', 'accuracy', 'exact_set_accuracy'):
        values = [pack[name] for pack in packs if pack[name] is not None]
        out[name] = float(np.mean(values)) if values else None
        out[f'{name}_defined_groups'] = len(values)
        out[f'{name}_undefined_groups'] = len(packs) - len(values)
    out['undefined_not_zero'] = undefined
    return out


def choose_threshold(y, prob, mask, query, grid):
    """Pick one threshold by validation macro-F1. Ties prefer the value nearer 0.5."""
    y = np.asarray(y, dtype=bool)
    prob = np.asarray(prob, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    best_t, best_score = None, None
    table = []
    for threshold in grid:
        pred = prob >= threshold
        macro = _macro_sets(y, pred, mask, query)
        score = macro['f1']
        table.append({'threshold': float(threshold), 'macro_f1': score, 'defined_groups': macro['f1_defined_groups']})
        if score is None:
            continue
        closer = best_t is None or abs(threshold - 0.5) < abs(best_t - 0.5) - 1e-12
        better = best_score is None or score > best_score + 1e-12 or (abs(score - best_score) <= 1e-12 and closer)
        if better or (best_score is not None and abs(score - best_score) <= 1e-12 and abs(threshold - 0.5) == abs(best_t - 0.5) and threshold < best_t):
            best_t, best_score = float(threshold), float(score)
    return {'threshold': best_t, 'macro_f1': best_score, 'grid': table}


def answer_metrics(labels, preds):
    """Reachability answers. ``preds`` uses 1, 0, or None for an invalid answer."""
    labels = [int(x) for x in labels]
    preds = [None if x is None else int(x) for x in preds]
    tp = tn = fp = fn = 0
    invalid_positive = invalid_negative = 0
    for label, pred in zip(labels, preds):
        if pred is None:
            if label == 1:
                invalid_positive += 1
            else:
                invalid_negative += 1
        elif label == 1 and pred == 1:
            tp += 1
        elif label == 1 and pred == 0:
            fn += 1
        elif label == 0 and pred == 1:
            fp += 1
        elif label == 0 and pred == 0:
            tn += 1
        else:
            raise ValueError(f'unsupported answer pair {(label, pred)}')
    n = len(labels)
    n_pos = tp + fn + invalid_positive
    n_neg = tn + fp + invalid_negative
    valid = tp + tn + fp + fn
    conventional = _pack_counts(tp, tn, fp, fn)
    return {
        **conventional,
        'invalid_positive': invalid_positive,
        'invalid_negative': invalid_negative,
        'n_queries': n,
        'n_positive_queries': n_pos,
        'n_negative_queries': n_neg,
        'n_valid_answers': valid,
        'answer_coverage': ratio(valid, n),
        'full_accuracy': ratio(tp + tn, n),
        'full_accuracy_denominator': 'all queries; invalid answers count as wrong',
        'recall_denominator': 'valid positive answers TP+FN',
        'positive_support_recall': ratio(tp, n_pos),
        'positive_support_recall_denominator': 'TP+FN+invalid_positive',
        'negative_support_specificity': ratio(tn, n_neg),
        'positive_only': n_neg == 0,
        'negative_only': n_pos == 0,
    }


def subset_answer(labels, preds, keep):
    return answer_metrics([a for a, flag in zip(labels, keep) if flag],
                          [b for b, flag in zip(preds, keep) if flag])


def jsonable(obj):
    """Nested conversion for ``write_json`` (no NaN, no numpy scalars)."""
    if isinstance(obj, dict):
        return {str(key): jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if np.isfinite(value) else None
    return obj
