"""Replay stored protocol-v3 natural traces on their original mixed-label queries."""
import argparse
from collections import Counter
import json
from pathlib import Path

from cot_navigation.analysis.reachability.natural_mixed import (
    ROOT, TASKS, analyze, read, result_identity, summary_rows, verify_rows,
)
from cot_navigation.config import load_config
from cot_navigation.data.reachability.dataset import ContextStore
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.tools.artifacts import artifact_path, sha_file


def graphs(task, tok):
    store = ContextStore(artifact_path(ROOT / task["root"]))
    if store.fingerprint != task["fingerprint"]:
        raise ValueError(f"dataset differs from frozen plan: {store.root}")
    queries, labels = task["queries"], task["labels"]
    if (len(set(queries)) != 512 or len(queries) != 512 or Counter(labels) != {0: 256, 1: 256}
            or not set(queries).issubset(store.indices("test")) or store.arrays["label"][queries].tolist() != labels):
        raise ValueError(f"test queries or labels differ: {store.root}")
    result = {}
    for q in queries:
        nodes = store.node_vocab_ids(q, tok)
        adj = {nodes[u]: [nodes[v] for v in vs] for u, vs in enumerate(store.adj(q))}
        result[q] = (adj, nodes[int(store.arrays["s_topo"][q])], nodes[int(store.arrays["t_topo"][q])],
                     int(store.arrays["distance"][q]))
    return result


def audit(folder):
    plan = json.loads((folder / "plan.json").read_bytes())
    summary = json.loads((folder / "summary.json").read_bytes())
    if plan["protocol"] != "natural_behavior_v3_mixed" or not summary["complete"] or set(plan["tasks"]) != set(TASKS):
        raise ValueError("expected a completed mixed-label protocol-v3 study")
    reported = {(r["model"]["id"], r["task"]): r for r in summary["results"]}
    expected = {(m["id"], task) for m in plan["models"] for task in TASKS}
    if not expected or set(reported) != expected or len(reported) != len(summary["results"]) or len(expected) != len(plan["models"])*len(TASKS):
        raise ValueError("missing, duplicate or unexpected model/task cases")
    cached = {}
    labels = Counter()
    for model in plan["models"]:
        run = artifact_path(ROOT / model["run"])
        config = run / "resolved_config.yaml"
        if sha_file(config) != model["config_sha256"]:
            raise ValueError(f"configuration differs: {config}")
        cfg = load_config([config])
        tok = Tokenizer.from_config(cfg)
        for task in TASKS:
            key = model["id"], task
            info = plan["tasks"][task]
            result = read(folder / "results" / f"{model['id']}__{task}.json.gz")
            rows = verify_rows(result, result_identity(plan, model, task))
            if not result["complete"] or reported[key] != dict(model=model, task=task, summaries=summary_rows(rows)):
                raise ValueError(f"summary differs: {key}")
            tag = "last" if task == "main" else "last-" + task
            with (run / "eval" / f"predictions_test_{tag}.jsonl").open() as stream:
                official = [(r["query_id"], r["label"]) for r in map(json.loads, stream)]
            if official != list(zip(info["queries"], info["labels"], strict=True)):
                raise ValueError(f"official population differs: {key}")
            cache_key = task, tok.hash()
            if cache_key not in cached:
                cached[cache_key] = graphs(info, tok)
            for row in rows:
                adj, src, dst, distance = cached[cache_key][row["query_id"]]
                correct = row["pred"] == row["label"] and not row["format_fail"]
                replay = analyze(row["trace"], row["pred"], adj, src, dst, tok, label=row["label"],
                                 prompt_len=row["prompt_len"], max_seq_len=cfg.model.max_seq_len,
                                 interrupted=row["cot_interrupted"])
                if replay != row["audit"] or distance != row["distance"] or correct != row["correct"]:
                    raise ValueError(f"trace differs: {key}, query {row['query_id']}")
                labels[row["label"]] += 1
    return dict(cohort=plan["cohort"], models=len(plan["models"]), cases=len(expected), queries=sum(labels.values()),
                reachable=labels[1], unreachable=labels[0], plan_sha256=sha_file(folder/"plan.json"),
                summary_sha256=sha_file(folder/"summary.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Completed directory containing the frozen plan, summaries and traces")
    print(json.dumps(audit(artifact_path(parser.parse_args().study)), indent=2))
