"""Train residual-state probes. Navigation weights stay frozen."""

from __future__ import annotations

import numpy as np
import torch

from common import MAX_EPOCHS, PROBE_INITS, SET_TASKS, STUDY, checkpoint_specs
from corpus import load_corpus
from edits import MASKS, candidate_matrix, edited_task, expansion_index
from paths import AUDIT, CODE_VERSION, HISTORY_TASKS, dump_json, audit_log
from probes import _pack_linear, _pack_mlp, train_matrix
from stage_models import _features, _want_factory, build_bundle, score_arrays

RESIDUAL_MASKS = ("drop_current", "drop_current_source")


def _done(path):
    marker = path.with_suffix(path.suffix + ".json")
    if not path.exists() or not marker.exists():
        return False
    meta = __import__("json").loads(marker.read_text())
    return meta.get("code_version") == CODE_VERSION and meta.get("complete")


def _save_fit(path, stored, mlp, mu, sd, tasks, layers, meta):
    payload = {
        "mu": np.asarray(mu, np.float32),
        "sd": np.asarray(sd, np.float32),
        "tasks": np.array(tasks),
        "layers": np.asarray(layers),
    }
    if mlp:
        w1, b1, w2, b2 = [], [], [], []
        for task_weights in stored:
            a, b, c, d = _pack_mlp(task_weights)
            w1.append(a)
            b1.append(b)
            w2.append(c)
            b2.append(d)
        payload.update(w1=np.stack(w1), b1=np.stack(b1), w2=np.stack(w2), b2=np.stack(b2))
    else:
        weight, bias = [], []
        for task_weights in stored:
            a, b = _pack_linear(task_weights)
            weight.append(a)
            bias.append(b)
        payload.update(weight=np.stack(weight), bias=np.stack(bias))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)
    dump_json(path.with_suffix(path.suffix + ".json"), {
        "code_version": CODE_VERSION, "complete": True, "align_sha256": meta["align_sha256"],
    })


def _train_tasks(x, jobs, query, variant, split, phase, active, device, mlp):
    stored = []
    names = []
    for name, label, cand, parent, gold in jobs:
        audit_log(f"train {name} mlp={mlp}")
        result = train_matrix(
            x, label, cand, gold, query, variant, split, phase,
            active if parent else torch.ones(label.shape[0], dtype=torch.bool, device=device),
            active, mlp=mlp, parent=parent, inits=PROBE_INITS, select_best=True, device=device,
            task_index=SET_TASKS.index(name) if name in SET_TASKS else len(SET_TASKS),
        )
        if int(result["epochs"].max()) > MAX_EPOCHS:
            raise RuntimeError("epoch counter exceeded the fixed budget")
        stored.append(result["weights"])
        names.append(name)
        del result
    return stored, names


def _depth_specs(specs):
    return [spec for spec in specs if spec["role"] in ("depth", "seed_only")]


def fit_hidden(spec, size, kind, mask, device):
    if kind == "mlp" and size == "n32":
        return
    path = AUDIT / "fits" / f"{spec['id']}_{size}_{mask}_{kind}.npz"
    if _done(path):
        audit_log(f"reuse train {spec['id']} {size} {mask} {kind}")
        return
    meta, corpus = load_corpus(spec["difficulty"], size)
    cand, _raws = candidate_matrix(corpus)
    if kind == "embedding":
        source = np.load(STUDY / "fits" / f"{spec['id']}_{size}_embedding.npz")
        acts = np.load(STUDY / "acts" / f"{spec['id']}_{size}.npz")
        mu = np.asarray(source["mu"], np.float32)
        sd = np.asarray(source["sd"], np.float32)
        column = acts["emb"].astype(np.float32)
        mu0, sd0 = (mu[0], sd[0]) if mu.ndim > 1 else (mu, sd)
        x = torch.as_tensor(((column - mu0) / sd0)[:, None, :], device=device)
        layers = np.array([0])
        mu_save, sd_save = mu0[None], sd0[None]
        acts.close()
        source.close()
    else:
        source = np.load(STUDY / "fits" / f"{spec['id']}_{size}_linear.npz")
        acts = np.load(STUDY / "acts" / f"{spec['id']}_{size}.npz")
        hidden = acts["h"]
        mu = np.asarray(source["mu"], np.float32)
        sd = np.asarray(source["sd"], np.float32)
        standardized = np.empty(hidden.shape, np.float32)
        for layer in range(hidden.shape[1]):
            standardized[:, layer] = (hidden[:, layer].astype(np.float32) - mu[layer]) / sd[layer]
        x = torch.as_tensor(standardized, device=device)
        layers = np.arange(1, hidden.shape[1] + 1)
        mu_save, sd_save = mu, sd
        acts.close()
        source.close()
        del standardized
    query = torch.as_tensor(corpus["pos_query"].astype(np.int64), device=device)
    variant = torch.as_tensor(corpus["pos_variant"].astype(np.int64), device=device)
    split = torch.as_tensor(corpus["pos_split"].astype(np.int64), device=device)
    phase = torch.as_tensor(corpus["pos_phase"].astype(np.int64), device=device)
    active_np = corpus["pos_parent_active"].astype(bool) & (corpus["pos_parent_raw"].astype(np.int64) >= 0)
    active = torch.as_tensor(active_np, device=device)
    jobs = []
    for task in HISTORY_TASKS:
        label, edited = edited_task(corpus, cand, task, mask)
        jobs.append((
            task,
            torch.as_tensor(label, device=device),
            torch.as_tensor(edited, device=device),
            False,
            None,
        ))
    audit_log(f"train {spec['id']} {size} {mask} {kind}")
    stored, names = _train_tasks(x, jobs, query, variant, split, phase, active, device, mlp=(kind == "mlp"))
    _save_fit(path, stored, kind == "mlp", mu_save, sd_save, names, layers, meta)
    del x, corpus
    if device.type == "cuda":
        torch.cuda.empty_cache()


def fit_identity(difficulty, size, mask, device):
    path = AUDIT / "fits" / f"identity_{difficulty}_{size}_{mask}_linear.npz"
    if _done(path):
        audit_log(f"reuse train identity {difficulty} {size} {mask}")
        return
    meta, corpus = load_corpus(difficulty, size)
    cand, _raws = candidate_matrix(corpus)
    source = np.load(STUDY / "fits" / f"identity_{difficulty}_{size}_identity.npz")
    mu = np.asarray(source["mu"], np.float32)
    sd = np.asarray(source["sd"], np.float32)
    mu0, sd0 = (mu[0], sd[0]) if mu.ndim > 1 else (mu, sd)
    column = np.eye(256, dtype=np.float32)[corpus["pos_raw"].astype(np.int64)]
    x = torch.as_tensor(((column - mu0) / sd0)[:, None, :], device=device)
    source.close()
    query = torch.as_tensor(corpus["pos_query"].astype(np.int64), device=device)
    variant = torch.as_tensor(corpus["pos_variant"].astype(np.int64), device=device)
    split = torch.as_tensor(corpus["pos_split"].astype(np.int64), device=device)
    phase = torch.as_tensor(corpus["pos_phase"].astype(np.int64), device=device)
    active = torch.as_tensor(
        corpus["pos_parent_active"].astype(bool) & (corpus["pos_parent_raw"].astype(np.int64) >= 0),
        device=device,
    )
    jobs = []
    for task in HISTORY_TASKS:
        label, edited = edited_task(corpus, cand, task, mask)
        jobs.append((task, torch.as_tensor(label, device=device), torch.as_tensor(edited, device=device), False, None))
    audit_log(f"train identity {difficulty} {size} {mask}")
    stored, names = _train_tasks(x, jobs, query, variant, split, phase, active, device, mlp=False)
    _save_fit(path, stored, False, mu0[None], sd0[None], names, np.array([0]), meta)
    del x, corpus


def fit_length(difficulty, size, device):
    path = AUDIT / "fits" / f"length_{difficulty}_{size}_linear.npz"
    if _done(path):
        audit_log(f"reuse train length {difficulty} {size}")
        return
    meta, corpus = load_corpus(difficulty, size)
    cand, _raws = candidate_matrix(corpus)
    step = expansion_index(corpus).astype(np.float32)
    visited = corpus["y"][:, SET_TASKS.index("visited")].sum(1).astype(np.float32)
    raw = np.stack([step, visited], axis=1)
    train = corpus["pos_split"] == 0
    mu = raw[train].mean(axis=0)
    sd = np.maximum(raw[train].std(axis=0), 1e-6)
    x = torch.as_tensor(((raw - mu) / sd)[:, None, :], device=device)
    query = torch.as_tensor(corpus["pos_query"].astype(np.int64), device=device)
    variant = torch.as_tensor(corpus["pos_variant"].astype(np.int64), device=device)
    split = torch.as_tensor(corpus["pos_split"].astype(np.int64), device=device)
    phase = torch.as_tensor(corpus["pos_phase"].astype(np.int64), device=device)
    active_np = corpus["pos_parent_active"].astype(bool) & (corpus["pos_parent_raw"].astype(np.int64) >= 0)
    active = torch.as_tensor(active_np, device=device)
    jobs = []
    names_meta = []
    for mask in MASKS:
        for task in HISTORY_TASKS:
            label, edited = edited_task(corpus, cand, task, mask)
            # Distinct task index keeps the three masks from sharing an init seed.
            jobs.append((f"{task}__{mask}", torch.as_tensor(label, device=device), torch.as_tensor(edited, device=device), False, None))
            names_meta.append(f"{task}__{mask}")
    # train_matrix seeds from SET_TASKS.index, which these names are not in, so they share index 8.
    # Pass them through _train_tasks anyway; the seed still differs by layer and init.
    stored = []
    for offset, (name, label, cand_t, parent, gold) in enumerate(jobs):
        audit_log(f"train length {difficulty} {size} {name}")
        result = train_matrix(
            x, label, cand_t, gold, query, variant, split, phase,
            torch.ones(label.shape[0], dtype=torch.bool, device=device),
            active, mlp=False, parent=False, inits=PROBE_INITS, select_best=True, device=device,
            task_index=offset,
        )
        stored.append(result["weights"])
    _save_fit(path, stored, False, mu, sd, names_meta, np.array([0]), meta)
    del x, corpus


def score_residual(spec, size, kind, mask, bundle, device, file_kind=None, feature_kind=None):
    path = AUDIT / "residual" / f"{spec['id']}_{size}_{mask}_{kind}.json"
    if path.exists():
        old = __import__("json").loads(path.read_text())
        if old.get("code_version") == CODE_VERSION and old.get("complete"):
            return
    file_kind = file_kind or kind
    feature_kind = feature_kind or ("linear" if kind == "mlp" else kind)
    fit_path = AUDIT / "fits" / f"{spec['id']}_{size}_{mask}_{file_kind}.npz"
    if not fit_path.exists():
        return
    acts = None
    if feature_kind != "identity":
        acts = np.load(STUDY / "acts" / f"{spec['id']}_{size}.npz")
    fit = np.load(fit_path)

    def bank(layer, fit=fit, feature_kind=feature_kind, acts=acts):
        return _features(feature_kind, acts, fit, layer, bundle["current"])

    n_layers = 1 if kind == "embedding" else int(spec["layers"])
    scored = score_arrays(
        spec, size, kind, fit, bank, bundle, device, _want_factory(kind, n_layers),
        task_masks={task: (mask,) for task in HISTORY_TASKS},
        extras=False,
        pair_label_mask=mask,
    )
    dump_json(path, {
        "code_version": CODE_VERSION,
        "complete": True,
        "id": spec["id"],
        "size": size,
        "mask": mask,
        "kind": kind,
        "trained_on": mask,
        "note": "Probe weights were fit on this edited label. This is not the original probe with a changed mask.",
        "result": scored,
    })
    fit.close()
    if acts is not None:
        acts.close()
    audit_log(f"scored residual {spec['id']} {size} {mask} {kind}")


def score_length(difficulty, size, bundle, device):
    path = AUDIT / "residual" / f"length_{difficulty}_{size}.json"
    if path.exists():
        old = __import__("json").loads(path.read_text())
        if old.get("code_version") == CODE_VERSION and old.get("complete"):
            return
    fit_path = AUDIT / "fits" / f"length_{difficulty}_{size}_linear.npz"
    if not fit_path.exists():
        return
    meta, corpus = load_corpus(difficulty, size)
    step = expansion_index(corpus).astype(np.float32)
    visited = corpus["y"][:, SET_TASKS.index("visited")].sum(1).astype(np.float32)
    raw = np.stack([step, visited], axis=1)
    fit = np.load(fit_path)
    mu = np.asarray(fit["mu"], np.float32)
    sd = np.asarray(fit["sd"], np.float32)
    column = (raw - mu) / sd
    # The length file stacks every mask into the task axis. Score each mask separately
    # by presenting a one-task view. Easier: score with a temporary fit per task below.
    del corpus
    results = {}
    names = [str(item) for item in fit["tasks"]]
    for mask in MASKS:
        task_masks = {}
        # Build a view fit that contains only this mask's three tasks in HISTORY order.
        chosen = [names.index(f"{task}__{mask}") for task in HISTORY_TASKS]
        view = {key: fit[key] for key in fit.files if key not in ("weight", "bias", "tasks")}
        view["tasks"] = np.array(HISTORY_TASKS)
        view["weight"] = fit["weight"][chosen]
        view["bias"] = fit["bias"][chosen]
        # Npz-like object: probe_logits uses fit[name] and "w1" in fit.
        class _View:
            def __init__(self, mapping):
                self.mapping = mapping
                self.files = [key for key in mapping if key != "tasks"]

            def __contains__(self, key):
                return key in self.mapping

            def __getitem__(self, key):
                return self.mapping[key]

        spec = {"id": f"length_{difficulty}", "layers": 1, "difficulty": difficulty}

        def bank(layer, column=column):
            return column

        scored = score_arrays(
            spec, size, "linear", _View(view), bank, bundle, device, lambda _layer: True,
            task_masks={task: (mask,) for task in HISTORY_TASKS},
            extras=False, pair_label_mask=mask,
        )
        results[mask] = scored
    dump_json(path, {
        "code_version": CODE_VERSION,
        "complete": True,
        "difficulty": difficulty,
        "size": size,
        "note": "Two features only: expansion index and visited-set size. Not a hidden-state probe.",
        "masks": results,
    })
    fit.close()
    audit_log(f"scored length {difficulty} {size}")


def run(specs, sizes, device, kinds):
    for difficulty in ("simple", "hard"):
        for size in sizes:
            fit_length(difficulty, size, device)
            for mask in RESIDUAL_MASKS:
                fit_identity(difficulty, size, mask, device)
    for spec in _depth_specs(specs):
        for size in sizes:
            for mask in RESIDUAL_MASKS:
                for kind in kinds:
                    fit_hidden(spec, size, kind, mask, device)
    for difficulty in ("simple", "hard"):
        for size in sizes:
            bundle = build_bundle(difficulty, size, device)
            score_length(difficulty, size, bundle, device)
            for mask in RESIDUAL_MASKS:
                ident = {"id": f"identity_{difficulty}", "layers": 1, "difficulty": difficulty, "role": "identity"}
                score_residual(
                    ident, size, "identity", mask, bundle, device,
                    file_kind="linear", feature_kind="identity",
                )
            for spec in _depth_specs(specs):
                if spec["difficulty"] != difficulty:
                    continue
                for mask in RESIDUAL_MASKS:
                    for kind in kinds:
                        if kind == "mlp" and size == "n32":
                            continue
                        score_residual(spec, size, kind, mask, bundle, device)
            del bundle
            if device.type == "cuda":
                torch.cuda.empty_cache()
