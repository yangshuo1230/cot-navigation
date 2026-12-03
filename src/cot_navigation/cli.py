"""Command line.

Overrides use ``--set dotted.key=value`` and are parsed as YAML scalars.
``--dry-run`` prints the resolved config and does not generate, train, or launch.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from cot_navigation.tools.artifacts import artifact_path

# Large flat caches otherwise request transparent huge pages during NumPy
# allocation. On fragmented shared hosts this can spend minutes compacting
# memory before the first update. Set this before any NumPy import; callers
# can explicitly opt back in through the environment.
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
if 'sft' in sys.argv or 'train' in sys.argv:
    # PyTorch's local autotune JSON is not safe for concurrent writers from
    # independent trainers. Keep the caller's cache volume, isolate writers.
    for cache_key in ('TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR'):
        if cache_key in os.environ:
            os.environ[cache_key] = str(Path(os.environ[cache_key]) / 'processes' / str(os.getpid()))

from cot_navigation.config import dump_config, load_config
from cot_navigation.data.reachability.generate import generate_context, generate_parametric
from cot_navigation.data.reachability.splits import per_distance_quotas
from cot_navigation.data.reachability.validate import validate_context, validate_parametric
from cot_navigation.tools.benchmark import run_benchmark
from cot_navigation.tools.envcheck import probe_environment
from cot_navigation.tools.launch import plan_launch


def _configs(args) -> list[str]:
    return list(args.config)


def _engine(argv: list[str]) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="nav.py")
    sub = parser.add_subparsers(dest="command", required=True)

    env_p = sub.add_parser("env", help="print host, torch, CUDA, and kernel probe")
    env_p.add_argument("--probe-kernels", action="store_true")

    data = sub.add_parser("data", epilog="Use cot-nav data packed-prepare, mine-natural or audit-natural --help for study data commands.")
    data_sub = data.add_subparsers(dest="data_cmd", required=True)
    for name in ("generate", "validate", "prepare"):
        cmd = data_sub.add_parser(name)
        cmd.add_argument("--config", action="append", required=True)
        cmd.add_argument("--set", action="append", default=[])
        cmd.add_argument("--dry-run", action="store_true")
        if name == "generate":
            cmd.add_argument("--resume", dest="resume", action="store_true", default=True)
            cmd.add_argument("--no-resume", dest="resume", action="store_false")
        if name == "prepare":
            cmd.add_argument("--protocols", nargs="+", choices=("direct", "path", "dfs_state", "bfs_state", "dfs_nodes", "dfs_nodes_backtrack", "bfs_nodes", "bfs_nodes_expand", "filler"),
                             default=["direct", "path", "dfs_state"])
            cmd.add_argument("--force-validate", action="store_true", help="rerun structural audits even if receipt matches")

    train_p = sub.add_parser("train")
    _add_common(train_p)
    train_p.add_argument("--out", required=True, help="Destination of this run")
    train_p.add_argument("--resume", default=None)
    train_p.add_argument("--init-from", default=None)

    eval_p = sub.add_parser("evaluate", prog="cot-nav evaluation",
                            epilog="Use cot-nav evaluation milestone --help for a frozen checkpoint panel.")
    _add_common(eval_p)
    eval_p.add_argument("--out", required=True, help="Destination of evaluation artifacts")
    eval_p.add_argument("--checkpoint", required=True)
    eval_p.add_argument("--split", default="test")
    eval_p.add_argument("--query-view", choices=("full", "balanced", "one_hop", "multi_hop"),
                        help="Fixed-graph evaluation view; one_hop is a train-only diagnostic")

    bench_p = sub.add_parser("benchmark")
    _add_common(bench_p)
    bench_p.add_argument("--batch", type=int, default=8)
    bench_p.add_argument("--length", type=int, default=256)
    bench_p.add_argument("--warmup", type=int, default=3)
    bench_p.add_argument("--steps", type=int, default=10)

    smoke_p = sub.add_parser("smoke", help="ephemeral full pipeline; never persists runs/checkpoints")
    smoke_p.add_argument("--config", action="append", default=[])
    smoke_p.add_argument("--set", action="append", default=[])
    smoke_p.add_argument("--steps", type=int, default=2)

    launch_p = sub.add_parser("launch")
    # dest cannot be "command": that name is the subparser and would be overwritten.
    launch_p.add_argument("--command", dest="jobs", action="append", required=True, help="shell-free argv string, repeat per job")
    launch_p.add_argument("--gpus", default="", help="comma separated GPU indices; default = idle GPUs")
    launch_p.add_argument("--output-root", default="outputs/launch")
    launch_p.add_argument("--execute", action="store_true", help="actually start processes; default is dry-run")

    args = parser.parse_args(argv)
    if args.command == "env":
        print(json.dumps(probe_environment(probe_kernels=args.probe_kernels), indent=2, default=str))
        return 0
    if args.command == "launch":
        gpus = [int(part) for part in args.gpus.split(",") if part.strip()] or None
        report = plan_launch(args.jobs, gpus, args.output_root, dry_run=not args.execute)
        print(json.dumps(report, indent=2))
        return int(report.get("exit_code", 0))
    configs = _configs(args) or [str(Path(__file__).resolve().parents[2] / "configs/experiments/smoke_context.yaml")]
    cfg = load_config(configs, args.set)
    if hasattr(args, "out"):
        cfg.output_dir = str(artifact_path(args.out).resolve())
    if args.command == "smoke":
        from cot_navigation.tools.smoke import run_smoke

        print(json.dumps(run_smoke(cfg, args.steps), indent=2))
        return 0
    if args.dry_run:
        print(dump_config(cfg))
        if args.command == "data" and args.data_cmd == "generate":
            _print_quotas(cfg)
        return 0
    if args.command == "data" and args.data_cmd == "generate":
        if cfg.data.knowledge == "context_graph":
            manifest = generate_context(cfg.data, resume=args.resume)
        else:
            manifest = generate_parametric(cfg.data, resume=args.resume)
        print(json.dumps({"root": str(artifact_path(cfg.data.root)), "kind": manifest["kind"]}, indent=2))
        return 0
    if args.command == "data" and args.data_cmd == "prepare":
        from cot_navigation.data.reachability.prepared import prepare_dataset
        report = prepare_dataset(cfg, args.protocols, force_validate=args.force_validate)
        print(json.dumps({"root": str(artifact_path(cfg.data.root)), "reused": report["reused"],
                          "protocols": report["protocols"], "validation": report["validation"],
                          "caches": report["caches"]}, indent=2))
        return 0
    if args.command == "data" and args.data_cmd == "validate":
        if cfg.data.knowledge == "context_graph":
            report = validate_context(cfg.data)
        else:
            report = validate_parametric(cfg.data)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "benchmark":
        report = run_benchmark(cfg, batch_size=args.batch, length=args.length, warmup=args.warmup, steps=args.steps)
        print(json.dumps({k: report[k] for k in report if k != "env"}, indent=2, default=str))
        return 0
    from cot_navigation.sft.trainer import Trainer

    if args.command == "train":
        trainer = Trainer(cfg, resume=args.resume, init_from=args.init_from)
        try:
            metrics = trainer.fit()
        finally:
            trainer.tracker.finish()
        print(json.dumps({"step": trainer.completed, "last": metrics}, indent=2, default=str))
        return 0
    if args.command == "evaluate":
        trainer = Trainer(cfg, evaluation_checkpoint=args.checkpoint)
        try:
            report = trainer.evaluate_split(args.split, query_view=args.query_view)
        finally:
            trainer.tracker.finish()
        summary = report.get("overall", {})
        print(json.dumps({"split": args.split, "overall": summary, "trace": report.get("trace", {})}, indent=2))
        return 0
    raise SystemExit(f"unhandled command {args.command}")


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")


def _print_quotas(cfg) -> None:
    n_shapes = len(cfg.data.shapes)
    for split, count in ("train", cfg.data.splits.train), ("val", cfg.data.splits.val), ("test", cfg.data.splits.test):
        per_shape = count // n_shapes
        print(f"# {split} total={count} per_shape={per_shape}")
        for name, shape in cfg.data.shapes.items():
            quotas = per_distance_quotas(per_shape, shape.layers - 1)
            print(f"#   {name} " + ", ".join(f"d{d}:{pos}/{neg}" for d, pos, neg in quotas))


def main(argv=None):
    source = str(Path(__file__).resolve().parents[1])
    paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    os.environ["PYTHONPATH"] = os.pathsep.join([source, *(p for p in paths if p and p != source)])
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="cot-nav", description="DAG reachability experiments")
    parser.add_argument("--workspace", type=Path, help="run with this experiment working directory")
    parser.add_argument("stage", choices=("data", "sft", "rl", "evaluation", "analysis", "tools"))
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    options = parser.parse_args(args)
    root = options.workspace
    marker = Path(__file__).resolve().parents[2] / ".cot-workspace"
    if root is None and "COT_ARTIFACT_ROOT" not in os.environ and marker.is_symlink():
        root = marker
    if root is None:
        return _dispatch(options.stage, options.arguments)
    if not root.is_dir():
        parser.error(f"workspace directory is unavailable: {root}")
    root = root.resolve()
    cwd = Path.cwd()
    previous = os.environ.get("COT_ARTIFACT_ROOT")
    os.chdir(root)
    try:
        os.environ["COT_ARTIFACT_ROOT"] = str(root)
        return _dispatch(options.stage, options.arguments)
    finally:
        os.chdir(cwd)
        if previous is None:
            os.environ.pop("COT_ARTIFACT_ROOT", None)
        else:
            os.environ["COT_ARTIFACT_ROOT"] = previous


def _dispatch(stage, rest):
    if stage == "data" and rest[:1] == ["audit-natural"]:
        from cot_navigation.data.reachability.audit_natural import main as audit
        return audit(rest[1:])
    if stage == "data" and rest[:1] == ["mine-natural"]:
        from cot_navigation.data.reachability.mine_natural_candidates import cli as mine
        return mine(rest[1:])
    if stage == "data" and rest[:1] == ["packed-prepare"]:
        from cot_navigation.data.reachability.packed_prepare import main as prepare
        return prepare(rest[1:])
    if stage == "data":
        return _engine(["data", *rest])
    if stage == "evaluation":
        if rest[:1] == ["milestone"]:
            from cot_navigation.evaluation.reachability.milestone import cli
            return cli(rest[1:])
        return _engine(["evaluate", *rest])
    if stage == "analysis" and rest[:1] == ["study"]:
        from cot_navigation.tools.study_entry import main as study
        return study("analysis", rest[1:])
    if stage == "rl" and rest[:1] == ["baseline"]:
        from cot_navigation.tools.study_entry import main as study
        return study("rl", rest[1:])
    if stage == "analysis":
        from cot_navigation.analysis.reachability.run import main as analyze
        return analyze(rest)
    commands = {"sft": ("standard", "frontier", "frontier-curriculum", "packed", "dual-attention", "curriculum-loss-swa", "self-correction"), "rl": ("dfs-grpo", "frontier-grpo", "baseline"),
                "tools": ("env", "smoke", "benchmark", "launch", "bfs-queue", "restore-source", "restore-assets", "restore-evidence", "prepare-workspace", "dfs-checkpoints")}
    sub = argparse.ArgumentParser(prog=f"cot-nav {stage}")
    sub.add_argument("command", choices=commands[stage])
    command = sub.parse_args(rest[:1]).command
    if command == "prepare-workspace":
        from cot_navigation.tools.prepare_workspace import main as prepare
        return prepare(rest[1:])
    if command == "dfs-checkpoints":
        from cot_navigation.tools.dfs_checkpoints import main as checkpoints
        return checkpoints(rest[1:])
    if command == "restore-assets":
        from cot_navigation.tools.restore_assets import main as restore
        return restore(rest[1:])
    if command == "restore-evidence":
        from cot_navigation.tools.historical_evidence import main as restore
        return restore(rest[1:])
    if command == "restore-source":
        from cot_navigation.tools.restore_source import main as restore
        return restore(rest[1:])
    if command == "bfs-queue":
        from cot_navigation.tools.bfs_queue.run import main as queue
        return queue(rest[1:])
    if stage == "tools":
        return _engine([command, *rest[1:]])
    if command == "self-correction":
        from cot_navigation.sft.reachability.self_correction import main as study
        return study(rest[1:])
    if command == "dual-attention":
        from cot_navigation.sft.reachability.dual_attention_study import main as study
        return study(rest[1:])
    if command == "curriculum-loss-swa":
        from cot_navigation.sft.reachability.curriculum_loss_swa import main as study
        return study(rest[1:])
    if command == "standard":
        return _engine(["train", *rest[1:]])
    if command == "packed":
        from cot_navigation.sft.packed import main as packed
        return packed(rest[1:])
    if command == "frontier":
        from cot_navigation.sft.reachability.frontier import cli
    elif command == "frontier-curriculum":
        from cot_navigation.sft.reachability.frontier_curriculum import cli
    elif command == "dfs-grpo":
        from cot_navigation.rl.reachability.dfs_grpo import cli
    else:
        from cot_navigation.rl.reachability.frontier_grpo import cli
    return cli(rest[1:])


if __name__ == "__main__":
    sys.exit(main())
