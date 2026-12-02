"""First-candidate-error recovery measured at the first real DFS revisit."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cot_navigation.protocols.correction_replay import replay

SCHEMA = "implicit_revisit_recovery_v1"


def recovery(trace, pred, adj, src, dst, tok, *, label):
    result = Counter(n=1)
    start = None
    previous_pop = False
    finished = False
    push, pop = tok.id("<PUSH>"), tok.id("<POP>")

    def observe(record, current, expected, printed, closed, action,
                complete, cancel, legal, priority, errors):
        nonlocal start, previous_pop, finished
        if finished:
            return
        if start is None:
            if not errors:
                return
            first = min(errors, key=lambda error: error["token"])
            if first["field"] != "candidate":
                finished = True
                return
            result["candidate_first_error"] += 1
            if (not closed or not complete or cancel or not legal or not priority
                    or action[0] != push or printed.count(action[1]) != 1
                    or not all(tok.node_lo <= v < tok.node_lo + tok.n_node_tokens for v in printed)):
                finished = True
                return
            start = record, current, expected - set(printed)
            result["action_preserving_candidate_first_error"] += 1
            return
        first_record, node, missing = start
        if cancel:
            result["explicit_cancel_before_recovery"] += 1
            finished = True
        elif current == node and previous_pop and record > first_record + 1:
            result["first_revisit"] += 1
            if missing <= expected:
                result["eligible_first_revisit"] += 1
                if closed:
                    result["closed_candidate_at_revisit"] += 1
                    if len(printed) == len(expected) and set(printed) == expected:
                        result["candidate_recovered"] += 1
                        if complete and legal and priority and not errors:
                            result["record_recovered"] += 1
            finished = True
        previous_pop = complete and legal and action == [pop]

    replay(trace, pred, adj, src, dst, tok, label=label, observe_record=observe)
    return result


def run(args, *, audit=recovery, report=None, audit_schema=SCHEMA,
        audit_source=None):
    import os
    import torch

    from cot_navigation.analysis.common import AnalysisModel
    from cot_navigation.data.dataset import ContextStore
    from cot_navigation.data.scale_prepared import ScalePreparedRows
    from cot_navigation.data.shards import atomic_json, file_sha256
    from cot_navigation.evaluation.rollout import generate
    from cot_navigation.models.compiled_inference import CompiledInference
    from cot_navigation.training.trainer import _generation_chunks

    os.chdir(ROOT)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.20)
    cohort = json.loads(args.cohort.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    caches = {}
    outputs = []
    for member in cohort["models"]:
        run_path = Path(member["run"])
        step = member["expected_final_step"]
        checkpoint = run_path / "checkpoints/latest.pt"
        model_hash = file_sha256(checkpoint)
        model = None
        from cot_navigation.config import load_config
        from cot_navigation.protocols.tokenizer import Tokenizer
        cfg = load_config([run_path / "resolved_config.yaml"])
        tok = Tokenizer.from_config(cfg)
        roots = {"main": cfg.data.root, **dict(s.split("=", 1) for s in cfg.evaluation.extra_sets)}
        for task in args.tasks:
            tag = "last" if task == "main" else f"last-{task}"
            predictions = run_path / "eval" / f"predictions_test_{tag}.jsonl"
            prior = [json.loads(line) for line in predictions.read_text().splitlines()]
            key = roots[task], tok.hash(), cfg.protocol.paired_clean_max_seq_len
            if key not in caches:
                store = ContextStore(roots[task])
                try:
                    prepared = ScalePreparedRows(store, cfg, tok)
                except FileNotFoundError:
                    prepared = None  # Free generation only consumes the graph/query prompt.
                caches[key] = store, prepared
            store, prepared = caches[key]
            provenance = dict(schema=audit_schema, model=member["id"], seed=member["seed"],
                              depth=member["layers"], task=task, group=member["group"],
                              checkpoint_step=step, checkpoint_sha256=model_hash,
                              predictions_sha256=file_sha256(predictions),
                              dataset_fingerprint=store.fingerprint,
                              evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            if audit_source is not None:
                provenance["audit_sha256"] = file_sha256(audit_source)
            dst_file = args.out / f"{member['id']}__{task}.json"
            if dst_file.exists():
                result = json.loads(dst_file.read_text())
                if result["provenance"] != provenance:
                    raise ValueError(f"result identity differs: {dst_file}")
                outputs.append(result)
                continue
            labels = {r["query_id"]: r for r in prior}
            if len(labels) != len(prior) or Counter(r["label"] for r in prior) != {0: 256, 1: 256}:
                raise ValueError(f"unexpected test population: {predictions}")
            if not set(labels) <= set(map(int, store.indices("test"))):
                raise ValueError(f"non-test query in {predictions}")
            size = cfg.evaluation.free_batch_size or cfg.evaluation.batch_size
            if cfg.evaluation.free_max_cache_mb:
                per_row = 4 * cfg.model.layers * cfg.model.d_model * cfg.model.max_seq_len
                size = min(size, max(1, cfg.evaluation.free_max_cache_mb * 1024**2 // per_row))
            rows = (prepared.row(row["query_id"], 0) if prepared is not None
                    else store.render(row["query_id"], "dfs_state", tok) for row in prior)
            counts = {0: Counter(), 1: Counter()}
            for chunk in _generation_chunks(rows, size, cfg.evaluation.free_max_prefill_tokens):
                if all("trace_tokens" in labels[int(r.meta["index"])] for r in chunk):
                    generated = [labels[int(r.meta["index"])] for r in chunk]
                else:
                    if model is None:
                        am = AnalysisModel(dict(run=str(run_path), checkpoint_name="latest.pt",
                                                checkpoint_step=step), ROOT)
                        model = CompiledInference(am.model).eval() if cfg.evaluation.compile_generation else am.model
                    with torch.inference_mode():
                        generated = generate(model, [r.tokens[:r.prompt_len] for r in chunk],
                                             "dfs_state", tok, cfg.train.precision,
                                             max_new_tokens=cfg.evaluation.max_new_tokens,
                                             cot_margin=cfg.protocol.cot_margin)
                for row, gen in zip(chunk, generated, strict=True):
                    query = int(row.meta["index"])
                    old = labels[query]
                    if old["label"] != row.label:
                        raise ValueError(f"test label mismatch: {query}")
                    nodes = store.node_vocab_ids(query, tok)
                    adj = {nodes[u]: [nodes[v] for v in neighbors]
                           for u, neighbors in enumerate(store.adj(query))}
                    c = counts[row.label]
                    c.update(audit(gen["trace_tokens"], gen["pred"], adj,
                                      nodes[int(store.arrays["s_topo"][query])],
                                      nodes[int(store.arrays["t_topo"][query])], tok, label=row.label))
                    c["original_output_agreement"] += all(gen.get(field) == old.get(field) for field in
                        ("pred", "format_fail", "cot_interrupted", "forced_stop"))
            result = dict(provenance=provenance, by_label=counts)
            atomic_json(dst_file, result)
            outputs.append(result)
            print(member["id"], task, dict(counts[0] + counts[1]), flush=True)
        if model is not None:
            del am, model
            torch.cuda.empty_cache()
    (report or summarize)(outputs, args.out)


def summarize(outputs, out):
    groups = {}
    for result in outputs:
        p = result["provenance"]
        for label, c in result["by_label"].items():
            for split in ("all", str(label)):
                key = p["depth"], p["group"], p["task"], split
                groups.setdefault(key, Counter()).update(c)

    lines = [
        "# Implicit DFS revisit recovery",
        "",
        "Each group pools the four seeds. Label 1 is reachable and label 0 is unreachable.",
        "A qualifying first error is a closed incorrect candidate field with an unchanged legal PUSH.",
        "An eligible revisit is the first return by POP to the same node with all omitted candidates still eligible.",
        "Candidate recovery requires exact set membership and no duplicates. Full record recovery also requires correct other fields and action.",
        "The denominator for the conditional recovery rate includes incomplete candidate fields at eligible revisits.",
        "",
        "| Depth | Group | Task | Label | Candidate first errors | Action preserved | Eligible revisits | Candidate recovered / eligible | Record recovered / eligible | Candidate recovered / all |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    def rate(x, n):
        return f"{x}/{n} ({100*x/n:.2f}%)" if n else f"{x}/{n} (N/A)"

    for (depth, group, task, split), c in sorted(groups.items()):
        n = c["eligible_first_revisit"]
        lines.append(f"| {depth} | {group} | {task} | {split} | {c['candidate_first_error']} | "
                     f"{c['action_preserving_candidate_first_error']} | {n} | "
                     f"{rate(c['candidate_recovered'], n)} | {rate(c['record_recovered'], n)} | "
                     f"{rate(c['candidate_recovered'], c['n'])} |")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=["n32", "n64", "main", "deep", "hard"])
    run(parser.parse_args())
