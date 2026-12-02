"""Frozen query list and position labels shared by every model in a family.

Reference sequences are the prepared canonical prompt plus the stored search
variant. Online edge shuffling from training is not replayed, so every model
sees the same tokens and the same positions.
"""

from __future__ import annotations

import hashlib

import numpy as np

from common import (
    CODE_VERSION,
    CONFIG_RUN,
    DOUBLE_QUOTA,
    MIN_TEST_MULTI,
    PHASES,
    ROOT,
    SET_TASKS,
    SIZES,
    SPLIT_CODE,
    STUDY,
    VARIANTS,
    dump_json,
    load_json,
    log,
)
from cot_navigation.config import load_config
from cot_navigation.data.dataset import ContextStore
from cot_navigation.data.scale_prepared import ScalePreparedRows, identity as prepared_identity
from cot_navigation.data.shards import is_complete, load_json as load_sidecar, load_npz
from cot_navigation.protocols.bfs import first_expansion_order
from cot_navigation.protocols.dfs import dfs_search
from cot_navigation.protocols.tokenizer import Tokenizer
from labels import (
    expansion_profile,
    isolation_problems,
    label_sets,
    parent_task_active,
    reference_agreement_errors,
    replay_prefix,
)
from sample import allocate, bucket_counts, quota_rng

PHASE_ID = {name: index for index, name in enumerate(PHASES)}


def _variant_seed(index, variant):
    base = int(hashlib.sha256(b"dfs_nodes").hexdigest()[:8], 16)
    return base + int(index) * 104729 + int(variant)


def permuted_adj(adj, index, variant):
    rng = np.random.default_rng(_variant_seed(index, variant))
    return [rng.permutation(np.asarray(vs, dtype=np.int64)).astype(int).tolist() for vs in adj]


def _census_query(store, index):
    arrays = store.arrays
    adj = store.adj(int(index))
    src = int(arrays["s_topo"][index])
    dst = int(arrays["t_topo"][index])
    phases = {name: 0 for name in PHASES}
    has_multi = False
    for variant in range(VARIANTS):
        counts = expansion_profile(permuted_adj(adj, index, variant), src, dst)
        for name, value in counts.items():
            phases[name] += int(value)
        if counts["backtrack_multi"]:
            has_multi = True
    return {
        "index": int(index),
        "sample_id": int(arrays["sample_id"][index]),
        "struct_hash": str(int(arrays["struct_hash"][index])),
        "label": int(arrays["label"][index]),
        "has_multi": bool(has_multi),
        "phases": phases,
    }


def _select(difficulty, size, split_name, rows, doubled):
    from common import BASE_QUOTA
    table = DOUBLE_QUOTA if doubled else BASE_QUOTA
    rng = quota_rng(difficulty, size, split_name, list(SIZES[difficulty]))
    return allocate(rows, table[split_name], rng)


def _body_nodes(row, tok, raws):
    raw_to_local = {int(raw): local for local, raw in enumerate(raws)}
    stop = tok.id("<STOP>")
    eos = tok.id("<EOS>")
    terminal_ids = {tok.yes, tok.no, eos, stop}
    body = row.tokens[row.prompt_len:row.answer_index]
    locals_, terminals = [], []
    saw_stop = False
    for offset, token in enumerate(body):
        if token == stop:
            saw_stop = True
        if token in terminal_ids or not (tok.node_lo <= token < tok.node_lo + tok.n_node_tokens):
            break
        raw = int(token) - tok.node_lo
        if raw not in raw_to_local:
            raise RuntimeError(f"token raw {raw} is not in this graph")
        nxt = body[offset + 1] if offset + 1 < len(body) else row.tokens[row.answer_index]
        locals_.append(raw_to_local[raw])
        terminals.append(nxt in terminal_ids or not (tok.node_lo <= nxt < tok.node_lo + tok.n_node_tokens))
    return locals_, terminals, saw_stop


def _pack_query_record(record):
    return {
        "index": record["index"],
        "sample_id": record["sample_id"],
        "struct_hash": record["struct_hash"],
        "label": record["label"],
        "has_multi": record["has_multi"],
        "phases": record["phases"],
    }


def open_prepared(store, cfg, tok):
    """Read a frozen variant cache. A longer preparation context is accepted.

    Hard graphs above N12 were prepared at 32768 so the reference was not
    truncated. The depth-sweep models use 4096. The token strings are the same
    as long as every selected sequence still fits in the model context; that
    is checked when the row is read. This does not write a new cache.
    """

    try:
        rows = ScalePreparedRows(store, cfg, tok)
        rows.prepared_max_seq_len = int(cfg.model.max_seq_len)
        return rows
    except FileNotFoundError:
        spec = prepared_identity(store, cfg, tok)
    matches = []
    for sidecar in sorted((store.root / "prepared").glob("scale_dfs_nodes_*.json")):
        side = load_sidecar(sidecar)
        path = sidecar.with_suffix(".npz")
        if not is_complete(path):
            continue
        if int(side.get("max_seq_len", 0)) < int(spec["max_seq_len"]):
            continue
        mismatch = [
            key for key in set(side) | set(spec)
            if key != "max_seq_len" and side.get(key) != spec.get(key)
        ]
        if mismatch:
            continue
        matches.append((path, side))
    if len(matches) != 1:
        raise FileNotFoundError(f"no unique dfs_nodes variant cache for {store.root}")
    path, side = matches[0]
    rows = ScalePreparedRows.__new__(ScalePreparedRows)
    rows.protocol = cfg.protocol.name
    rows.arrays = load_npz(path)
    rows.prepared_max_seq_len = int(side["max_seq_len"])
    log(f"using prepared max_seq_len {rows.prepared_max_seq_len} for {store.root.name}")
    return rows


def build_size(difficulty, size, force=False):
    from common import BASE_QUOTA
    sidecar_path = STUDY / "corpus" / f"{difficulty}_{size}.json"
    npz_path = STUDY / "corpus" / f"{difficulty}_{size}.npz"
    if sidecar_path.exists() and npz_path.exists() and not force:
        meta = load_json(sidecar_path)
        if meta.get("code_version") == CODE_VERSION and meta.get("complete"):
            log(f"reuse corpus {difficulty} {size} positions={meta['n_positions']}")
            return meta
    root = ROOT / SIZES[difficulty][size]
    log(f"census {difficulty} {size} {root.name}")
    cfg = load_config([CONFIG_RUN[difficulty]])
    tok = Tokenizer.from_config(cfg)
    store = ContextStore(root)
    prepared = open_prepared(store, cfg, tok)
    model_context = int(cfg.model.max_seq_len)
    n_nodes = int(store.arrays["node_token"].shape[1])
    n_edges = int(store.arrays["edge_src"].shape[1])
    by_split = {}
    for split_name in ("train", "val", "test"):
        rows = []
        indices = store.indices(split_name)
        for done, index in enumerate(indices):
            rows.append(_census_query(store, int(index)))
            if done and done % 5000 == 0:
                log(f"  {split_name} {done}/{len(indices)}")
        by_split[split_name] = rows
        log(f"  {split_name} queries={len(rows)} buckets={bucket_counts(rows)}")
    chosen = {name: _select(difficulty, size, name, rows, False) for name, rows in by_split.items()}
    test_multi = sum(row["phases"]["backtrack_multi"] for row in chosen["test"])
    doubled = False
    if test_multi < MIN_TEST_MULTI:
        doubled = True
        log(f"  {difficulty} {size} test multi positions {test_multi} < {MIN_TEST_MULTI}; doubling quota")
        chosen = {name: _select(difficulty, size, name, rows, True) for name, rows in by_split.items()}
        test_multi = sum(row["phases"]["backtrack_multi"] for row in chosen["test"])
    log(f"  selected test multi positions={test_multi} doubled={doubled} quota={DOUBLE_QUOTA if doubled else BASE_QUOTA}")

    seq_tokens = []
    seq_offsets = [0]
    seq_meta = []
    pos_rows = []
    label_rows = []
    checked = 0
    agreements = 0
    for split_name, queries in chosen.items():
        for query_ord, record in enumerate(queries):
            index = record["index"]
            raws = store.arrays["node_token"][index].astype(int)
            if len(set(raws.tolist())) != n_nodes:
                raise RuntimeError(f"raw ids are not unique at {index}")
            adj = store.adj(index)
            src = int(store.arrays["s_topo"][index])
            dst = int(store.arrays["t_topo"][index])
            if agreements < 5:
                errors = reference_agreement_errors(permuted_adj(adj, index, 0), src, dst)
                if errors:
                    raise RuntimeError(f"reference agreement {difficulty} {size} {index}: {errors}")
                agreements += 1
            for variant in range(VARIANTS):
                row = prepared.row(index, variant)
                if len(row.tokens) > model_context:
                    raise RuntimeError(
                        f"prepared sequence length {len(row.tokens)} exceeds model context {model_context}"
                    )
                locals_, terminals, saw_stop = _body_nodes(row, tok, raws)
                order = first_expansion_order(dfs_search(permuted_adj(adj, index, variant), src, dst))
                if saw_stop:
                    if locals_ != order[:len(locals_)]:
                        raise RuntimeError(f"truncated variant mismatch {index} v{variant}")
                elif locals_ != list(order):
                    raise RuntimeError(
                        f"prepared variant does not match frozen DFS {difficulty} {size} "
                        f"index={index} variant={variant} lens={len(locals_)}/{len(order)}"
                    )
                states, illegal = replay_prefix(adj, src, dst, locals_)
                if illegal is not None or len(states) != len(locals_):
                    raise RuntimeError(f"reference prefix illegal at {illegal} index={index} variant={variant}")
                for prev, nxt in zip(states, states[1:]):
                    if prev.parent_next != nxt.discovery_parent:
                        raise RuntimeError("parent_next drifted from the next discovery parent")
                seen = set()
                for state in states:
                    seen.add(state.local)
                    if state.visited != seen:
                        raise RuntimeError("visited is not the consumed prefix")
                seq_id = len(seq_meta)
                seq_tokens.extend(row.tokens)
                seq_offsets.append(len(seq_tokens))
                seq_meta.append({
                    "store_index": index,
                    "sample_id": record["sample_id"],
                    "struct_hash": int(record["struct_hash"]),
                    "label": record["label"],
                    "split": SPLIT_CODE[split_name],
                    "variant": variant,
                    "prompt_len": int(row.prompt_len),
                    "src": src,
                    "dst": dst,
                    "query": query_ord + SPLIT_CODE[split_name] * 1_000_000,
                    "raws": raws,
                    "edge_src": store.arrays["edge_src"][index].astype(np.int16),
                    "edge_dst": store.arrays["edge_dst"][index].astype(np.int16),
                })
                source_raw = int(raws[src])
                for state, tok_index, terminal in zip(states, range(row.prompt_len, row.prompt_len + len(states)), terminals):
                    sets = label_sets(state)
                    hot = np.zeros((len(SET_TASKS), 256), np.uint8)
                    for task_i, task in enumerate(SET_TASKS):
                        for local in sets[task]:
                            hot[task_i, int(raws[local])] = 1
                    pos_rows.append((
                        seq_id,
                        tok_index,
                        state.local,
                        int(raws[state.local]),
                        PHASE_ID[state.phase],
                        state.n_pops,
                        -1 if state.parent_next is None else int(raws[state.parent_next]),
                        int(parent_task_active(state, terminal)),
                        -1 if state.discovery_parent is None else int(raws[state.discovery_parent]),
                        source_raw,
                        seq_meta[-1]["query"],
                        SPLIT_CODE[split_name],
                        variant,
                        record["sample_id"],
                        index,
                    ))
                    label_rows.append(hot)
                checked += 1
    if not pos_rows:
        raise RuntimeError(f"no positions for {difficulty} {size}")
    packed = np.stack(label_rows, axis=0)
    pos = np.array(pos_rows, dtype=np.int64)
    isolation = []
    inv_split = {value: key for key, value in SPLIT_CODE.items()}
    for row_i in range(len(pos)):
        # sample_id restarts at 0 inside every split. The store index is the
        # global query id; struct_hash is the cross-split leakage check.
        store_index = int(pos[row_i, 14])
        isolation.append({
            "difficulty": difficulty,
            "size": size,
            "split": inv_split[int(pos[row_i, 11])],
            "sample_id": store_index,
            "variant": int(pos[row_i, 12]),
            "struct_hash": str(int(seq_meta[int(pos[row_i, 0])]["struct_hash"])),
            "traj_id": f"{store_index}:{int(pos[row_i, 12])}",
        })
    problems = isolation_problems(isolation)
    if problems:
        raise RuntimeError("split isolation failed: " + "; ".join(problems[:8]))
    n_seq = len(seq_meta)
    seq_raw = np.stack([item["raws"] for item in seq_meta]).astype(np.int16)
    arrays = dict(
        seq_tokens=np.asarray(seq_tokens, dtype=np.int32),
        seq_offsets=np.asarray(seq_offsets, dtype=np.int64),
        seq_prompt_len=np.asarray([item["prompt_len"] for item in seq_meta], dtype=np.int32),
        seq_store_index=np.asarray([item["store_index"] for item in seq_meta], dtype=np.int32),
        seq_sample_id=np.asarray([item["sample_id"] for item in seq_meta], dtype=np.int64),
        seq_struct_hash=np.asarray([item["struct_hash"] for item in seq_meta], dtype=np.uint64),
        seq_label=np.asarray([item["label"] for item in seq_meta], dtype=np.int8),
        seq_split=np.asarray([item["split"] for item in seq_meta], dtype=np.int8),
        seq_variant=np.asarray([item["variant"] for item in seq_meta], dtype=np.int8),
        seq_src=np.asarray([item["src"] for item in seq_meta], dtype=np.int16),
        seq_dst=np.asarray([item["dst"] for item in seq_meta], dtype=np.int16),
        seq_query=np.asarray([item["query"] for item in seq_meta], dtype=np.int32),
        seq_raw=seq_raw,
        seq_edge_src=np.stack([item["edge_src"] for item in seq_meta]),
        seq_edge_dst=np.stack([item["edge_dst"] for item in seq_meta]),
        pos_seq=pos[:, 0].astype(np.int32),
        pos_tok=pos[:, 1].astype(np.int32),
        pos_local=pos[:, 2].astype(np.int16),
        pos_raw=pos[:, 3].astype(np.int16),
        pos_phase=pos[:, 4].astype(np.int8),
        pos_npops=pos[:, 5].astype(np.int16),
        pos_parent_raw=pos[:, 6].astype(np.int16),
        pos_parent_active=pos[:, 7].astype(np.uint8),
        pos_disc_raw=pos[:, 8].astype(np.int16),
        pos_source_raw=pos[:, 9].astype(np.int16),
        pos_query=pos[:, 10].astype(np.int32),
        pos_split=pos[:, 11].astype(np.int8),
        pos_variant=pos[:, 12].astype(np.int8),
        pos_sample_id=pos[:, 13].astype(np.int64),
        pos_store_index=pos[:, 14].astype(np.int32),
        y=packed,
    )
    align = hashlib.sha256()
    align.update(CODE_VERSION.encode())
    align.update(arrays["pos_seq"].tobytes())
    align.update(arrays["pos_tok"].tobytes())
    align.update(arrays["pos_raw"].tobytes())
    align.update(arrays["pos_sample_id"].tobytes())
    phase_hist = {name: {phase: 0 for phase in PHASES} for name in ("train", "val", "test")}
    pop_hist = {name: {} for name in ("train", "val", "test")}
    inv_split = {value: key for key, value in SPLIT_CODE.items()}
    for row_i in range(len(pos)):
        split_name = inv_split[int(pos[row_i, 11])]
        phase_hist[split_name][PHASES[int(pos[row_i, 4])]] += 1
        key = str(int(pos[row_i, 5]))
        pop_hist[split_name][key] = pop_hist[split_name].get(key, 0) + 1
    meta = {
        "code_version": CODE_VERSION,
        "complete": True,
        "difficulty": difficulty,
        "size": size,
        "data_root": str(root),
        "fingerprint": str(store.fingerprint),
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "n_sequences": n_seq,
        "n_positions": int(len(pos)),
        "doubled": doubled,
        "test_multi_positions": int(test_multi),
        "checked_sequences": checked,
        "reference_agreements": agreements,
        "align_sha256": align.hexdigest(),
        "set_tasks": list(SET_TASKS),
        "phases": list(PHASES),
        "phase_hist": phase_hist,
        "pop_hist": pop_hist,
        "census_buckets": {name: bucket_counts(rows) for name, rows in by_split.items()},
        "queries": {name: [_pack_query_record(row) for row in queries] for name, queries in chosen.items()},
        "quota": DOUBLE_QUOTA if doubled else BASE_QUOTA,
        "prompt": "prepared canonical EDGE order; body is the frozen search variant",
        "prepared_max_seq_len": int(prepared.prepared_max_seq_len),
        "model_max_seq_len": model_context,
    }
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, **arrays)
    dump_json(sidecar_path, meta)
    log(f"wrote corpus {difficulty} {size} sequences={n_seq} positions={len(pos)}")
    del store, prepared
    return meta


def load_corpus(difficulty, size):
    path = STUDY / "corpus" / f"{difficulty}_{size}.npz"
    meta = load_json(STUDY / "corpus" / f"{difficulty}_{size}.json")
    if meta.get("code_version") != CODE_VERSION or not meta.get("complete"):
        raise RuntimeError(f"stale corpus {difficulty} {size}")
    return meta, np.load(path)


def write_manifest(sizes):
    """One manifest per difficulty, listing every size built so far."""

    payload = {"code_version": CODE_VERSION, "difficulties": {}}
    for difficulty, table in SIZES.items():
        present = {}
        for size in sizes:
            sidecar = STUDY / "corpus" / f"{difficulty}_{size}.json"
            if sidecar.exists():
                meta = load_json(sidecar)
                present[size] = {
                    "data_root": meta["data_root"],
                    "fingerprint": meta["fingerprint"],
                    "align_sha256": meta["align_sha256"],
                    "doubled": meta["doubled"],
                    "n_positions": meta["n_positions"],
                    "test_multi_positions": meta["test_multi_positions"],
                    "quota": meta["quota"],
                    "phase_hist": meta["phase_hist"],
                    "pop_hist": meta["pop_hist"],
                    "queries": {
                        split: [
                            {key: row[key] for key in ("index", "sample_id", "struct_hash", "label", "has_multi")}
                            for row in rows
                        ]
                        for split, rows in meta["queries"].items()
                    },
                }
        if present:
            payload["difficulties"][difficulty] = present
    dump_json(STUDY / "manifest.json", payload)
    return payload
