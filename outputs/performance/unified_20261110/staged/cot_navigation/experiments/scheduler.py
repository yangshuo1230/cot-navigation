#!/usr/bin/env python3
"""Formal single-GPU experiment runner; never runs smoke or a timing job.

Build/validate shared datasets once, schedule independent runs on idle GPUs,
and initialize every fixed-graph protocol from its common knowledge model.
Use --dry-run to inspect the plan without creating files or starting jobs.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from cot_navigation.config import load_config, to_plain
from cot_navigation.runtime.launch import idle_gpus

MODES = ("direct", "path", "dfs_state", "filler")
# Filler is retired from new experiment batches. Keep explicit selection so
# historical four-protocol plans can still be resumed without changing them.
DEFAULT_MODES = ("direct", "path", "dfs_state")


@dataclass
class Job:
    name: str
    config: Path
    overrides: list[str]
    output: Path
    steps: int
    depends_on: str | None = None

    def command(self, checkpoint: Path | None = None, parent: Path | None = None) -> list[str]:
        argv = [sys.executable, "-m", "cot_navigation.cli", "train", "--config", str(self.config)]
        for value in self.overrides:
            argv += ["--set", value]
        if checkpoint is not None:
            argv += ["--resume", str(checkpoint)]
        elif parent is not None:
            argv += ["--init-from", str(parent)]
        return argv


def plan_record(jobs: list[Job]) -> dict:
    return {job.name: {"depends_on": job.depends_on,
                      "config": to_plain(load_config([job.config], job.overrides)),
                      **({'resume_from':str(job.resume_from)} if getattr(job,'resume_from',None) else {})} for job in jobs}


def check_resume_plan(previous: dict, current: dict):
    """Keep model/data/objective fixed; allow step extensions and runtime policy changes."""
    from cot_navigation.runtime.workspace import relocate
    old = relocate(json.loads(json.dumps(previous)))
    new = relocate(json.loads(json.dumps(current)))
    if set(old) != set(new):
        raise ValueError("resume must use the original settings, protocols and graph seeds")
    for name in new:
        a, b = old[name]["config"], new[name]["config"]
        # These newly introduced knobs preserve the historical behavior at
        # their defaults. Old launch plans omitted them, unlike new resolved
        # configs; normalize only these known additions before comparison.
        additions = {
            "protocol": {"negative_random_path": False, "random_search_order": False},
            "model": {"swa_records": 0, "swa_backend": "flex"},
            "train": {"trace_loss_lambda": 1.0, "shuffle_context_edges": False, "query_hops": "all",
                      "curriculum_stage_steps": [], "walk_loss_mode": "fixed",
                      "walk_loss_weight": 1.0, "walk_balance_decay": 0.98,
                      "task_only": False, "skip_knowledge_stage": False,
                      "trace_weight_policy": "fixed"},
            "tracking": {"variant": "baseline"},
        }
        for section, defaults in additions.items():
            for cfg in (a, b):
                for key, value in defaults.items():
                    cfg[section].setdefault(key, value)
        if a["train"]["stage"] == "A" and b["train"]["max_steps"] != a["train"]["max_steps"]:
            raise ValueError("knowledge-stage length is fixed for existing branches; use a new --run-name")
        if b["train"]["max_steps"] < a["train"]["max_steps"]:
            raise ValueError("resume cannot decrease training steps")
        a["train"].pop("max_steps"); b["train"].pop("max_steps")
        for cfg in (a, b):
            cfg["model"].pop("compile"); cfg["model"].pop("compile_mode")
            # These knobs change execution cost/reporting, not the training
            # examples or objective. In particular, updated presets must not
            # prevent resuming a historical run after a throughput upgrade.
            for key in ('eval_interval', 'free_eval_interval', 'save_interval',
                        'log_interval', 'max_tokens_per_microbatch',
                        'max_padding_fraction', 'compile_loss', 'compile_model_loss',
                        'flat_prepared_cache', 'prepared_cache_root', 'render_cache_limit',
                        'semantic_evaluation', 'evaluate_previous_stage'):
                cfg['train'].pop(key, None)
            for key in ('free_batch_size', 'free_max_cache_mb', 'free_max_prefill_tokens',
                        'compile_generation', 'test_samples', 'final_checkpoints',
                        'extra_sets', 'extra_query_views', 'trace_diagnostics'):
                cfg.get('evaluation', {}).pop(key, None)
    if old != new:
        raise ValueError("resume configuration differs; use original options or a new --run-name")


@contextmanager
def file_lock(path: Path, *, blocking=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            raise RuntimeError(f"another launcher owns {path}") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def prepare_data(jobs, output, env):
    groups = {}
    for job in jobs:
        cfg = load_config([job.config], job.overrides)
        root = Path(cfg.data.root)
        entry = groups.setdefault(root, {"job": job, "kind": cfg.data.knowledge, "protocols": set()})
        if cfg.train.stage != "A":
            entry["protocols"].add(cfg.protocol.name)
    for root, entry in groups.items():
        job = entry["job"]
        # prepare owns the dataset lock and reuses a verified receipt. No
        # repeated generation/full DFS audit on every subsequent launch.
        argv = [sys.executable, "-m", "cot_navigation.cli", "data", "prepare",
                "--config", str(job.config), "--protocols", *sorted(entry["protocols"] or {"direct"})]
        for value in job.overrides:
            argv += ["--set", value]
        log = output / f"data_{entry['kind']}_{root.name}_prepare.log"
        print(f"Data prepare/reuse: {root} -> {log}", flush=True)
        with log.open("w") as handle:
            subprocess.run(argv, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)


def checkpoint_step(path):
    from cot_navigation.training.checkpoint import load_checkpoint
    return int(load_checkpoint(path, map_location="cpu")["step"])


def job_complete(job):
    """A full checkpoint is not completion if required test reports failed."""
    receipt = getattr(job, "completion_receipt", None)
    if receipt is not None:
        return receipt.is_file()
    latest = job.output / "checkpoints/latest.pt"
    if not latest.exists() or checkpoint_step(latest) < job.steps:
        return False
    cfg = load_config([job.config], job.overrides)
    if cfg.train.stage != "A":
        for tag in cfg.evaluation.final_checkpoints:
            names = [tag] + [f'{tag}-{spec.split("=", 1)[0]}' for spec in cfg.evaluation.extra_sets]
            for name in names:
                path = job.output / 'eval' / f'free_test_{name}.json'
                try:
                    report = json.loads(path.read_text())
                    if report.get('training_step', -1) < job.steps or report.get('overall', {}).get('n', 0) < 1:
                        return False
                except (OSError, ValueError):
                    return False
    return True


def progress(job, started, resumed_step=0, metrics_mtime=0):
    path = job.output / "metrics.jsonl"
    if not path.exists() or path.stat().st_mtime <= metrics_mtime:
        return f"{job.name}: initializing / compiling"
    try:
        row = json.loads(path.read_text().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return f"{job.name}: waiting for next metrics row"
    step = int(row["step"])
    elapsed = time.monotonic() - started
    message = f"{job.name}: {step}/{job.steps}, elapsed {elapsed/60:.1f} min"
    new_steps = step - resumed_step
    if new_steps >= 100:
        # Includes startup and any validation already seen. Future validation
        # can cost more, so this is explicitly a rough ETA, not a promise.
        remaining = elapsed * max(0, job.steps-step) / new_steps
        message += f", rough ETA {remaining/60:.1f} min"
    return message


def initialization_only(output):
    """Allow retrying a failed constructor, never reset a trained branch.

    The trainer writes its resolved config before constructing the samplers.
    A sampler failure can leave exactly that config and the launcher's log.
    env/metrics/W&B/checkpoint files mean initialization progressed further;
    those directories still require a checkpoint or explicit intervention.
    """
    return ((output / "resolved_config.yaml").is_file()
            and all(p.is_file() and p.name in {"resolved_config.yaml", "train.log"}
                    for p in output.iterdir()))


def gpu_available(row, shared=()):
    """Busy GPUs remain excluded unless explicitly shared with sufficient memory."""
    return row['idle'] or (row['index'] in shared and row['memory_free_mb'] >= 20000)


def run_jobs(args, jobs, output, selected, env):
    done, pending, running = set(), list(jobs), {}
    lookup = {job.name: job for job in jobs}
    checkpoints = {}
    for job in jobs:
        latest = job.output / "checkpoints/latest.pt"
        if args.resume and getattr(job, "completion_receipt", None) is not None:
            if job_complete(job):
                done.add(job.name)
                pending.remove(job)
        elif args.resume and latest.exists():
            checkpoints[job.name] = latest
            if job_complete(job):
                done.add(job.name); pending.remove(job)
                print(f"Already completed: {job.name}", flush=True)
        elif job.output.exists() and any(job.output.iterdir()):
            if args.resume and initialization_only(job.output):
                print(f"Retrying initialization (no training checkpoint/updates): {job.name}", flush=True)
            else:
                raise RuntimeError(f"{job.output} has records but no resumable checkpoint; use a new --run-name")
        if job.name not in done and job.name not in checkpoints and getattr(job,'resume_from',None):
            source=Path(job.resume_from)
            if not source.is_file() or checkpoint_step(source)>=job.steps:
                raise RuntimeError(f'Invalid continuation checkpoint: {source}')
            checkpoints[job.name]=source
    last_status = 0
    try:
        while pending or running:
            for gpu, item in list(running.items()):
                code = item["proc"].poll()
                if code is None:
                    continue
                item["log"].close()
                del running[gpu]
                if code:
                    raise RuntimeError(f"{item['job'].name} exited {code}; see {item['job'].output/'train.log'}")
                latest = item["job"].output / "checkpoints/latest.pt"
                if not job_complete(item["job"]):
                    raise RuntimeError(f"{item['job'].name} did not finish its checkpoint/test reports")
                done.add(item["job"].name)
                print(f"Finished {item['job'].name} in {(time.monotonic()-item['started'])/60:.1f} min", flush=True)
            ready = [job for job in pending if job.depends_on is None or job.depends_on in done]
            idle = [row["index"] for row in idle_gpus() if gpu_available(row,getattr(args,'share_gpus',())) and row["index"] in selected
                    and row["index"] not in running] if ready else []
            for gpu, job in zip(idle, ready):
                parent = lookup[job.depends_on].output / "checkpoints/latest.pt" if job.depends_on else None
                argv = job.command(checkpoints.get(job.name), parent)
                job.output.mkdir(parents=True, exist_ok=True)
                log = (job.output / "train.log").open("a")
                metrics = job.output / "metrics.jsonl"
                metrics_mtime = metrics.stat().st_mtime if metrics.exists() else 0
                resumed_step = checkpoint_step(checkpoints[job.name]) if job.name in checkpoints else 0
                started = time.monotonic()
                try:
                    proc = subprocess.Popen(argv, cwd=ROOT, env={**env, "CUDA_VISIBLE_DEVICES": str(gpu)},
                                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                except BaseException:
                    log.close()
                    raise
                running[gpu] = {"proc": proc, "job": job, "log": log, "started": started,
                                "resumed_step": resumed_step, "metrics_mtime": metrics_mtime}
                pending.remove(job)
                print(f"Started {job.name} on GPU {gpu}, PID {proc.pid}: {shlex.join(argv)}", flush=True)
            if pending and not running and not args.wait:
                raise RuntimeError("No selected GPU is idle. Free a card, choose another --gpus list, or add --wait.")
            if time.monotonic() - last_status >= 30:
                for item in running.values():
                    print(progress(item["job"], item["started"], item["resumed_step"], item["metrics_mtime"]), flush=True)
                if pending and not running:
                    print("Waiting for an idle GPU; existing jobs will not be interrupted.", flush=True)
                write_json(output / "status.json", {"completed": sorted(done),
                    "running": {str(gpu): {"job": x["job"].name, "pid": x["proc"].pid} for gpu,x in running.items()},
                    "pending": [job.name for job in pending]})
                last_status = time.monotonic()
            if pending or running:
                time.sleep(5)
        write_json(output / "status.json", {"completed": sorted(done), "running": {}, "pending": []})
    finally:
        # Only terminate process groups spawned by this invocation.
        for item in running.values():
            if item["proc"].poll() is None:
                os.killpg(item["proc"].pid, signal.SIGTERM)
        for item in running.values():
            try:
                item["proc"].wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(item["proc"].pid, signal.SIGKILL)
                item["proc"].wait()
            item["log"].close()


def start_background(args, output, argv, script_path=None):
    """Open the log after creating its directory, before spawning the launcher.

    External shell redirection happens before this script can run. Owning the
    redirection here makes a fresh checkout work without a manual mkdir/nohup.
    Only the launcher is detached; it retains ownership of its training jobs.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    log = output.parent / f"{args.run_name}.launch.log"
    child_args = [value for value in argv if value != "--background"]
    # Preserve a generated timestamp name across the parent/child boundary.
    child_args += ["--run-name", args.run_name]
    with log.open("a") as handle:
        proc = subprocess.Popen([sys.executable, str(script_path or ROOT / 'scripts/train_first_round.py'), *child_args],
                                cwd=ROOT, env={**os.environ, "PYTHONUNBUFFERED": "1"},
                                stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                                start_new_session=True)
    print(f"Background launcher PID: {proc.pid}\nLog: {log}\n"
          f"Follow: tail -f {shlex.quote(str(log))}", flush=True)
    return 0


def execute(args, output, jobs, argv, *, script_path=None, data_preparer=None):
    """Shared scheduling engine; data suites supply their own immutable plan."""
    inventory = idle_gpus()
    selected = args.gpus if args.gpus is not None else [row["index"] for row in inventory]
    unknown = set(selected) - {row["index"] for row in inventory}
    if unknown:
        raise ValueError(f"GPU indices do not exist: {sorted(unknown)}")
    shared=getattr(args,'share_gpus',())
    if not set(shared)<=set(selected):
        raise ValueError('--share-gpus must be a subset of selected GPUs')
    plan = plan_record(jobs)
    lookup = {job.name: job for job in jobs}
    print(f"Run: {args.run_name}\nOutput: {output}\nJobs: {len(jobs)}", flush=True)
    for job in jobs:
        parent = lookup[job.depends_on].output / "checkpoints/latest.pt" if job.depends_on else None
        print(f"  {job.name}: {job.steps} updates; depends on {job.depends_on or '-'}", flush=True)
        if args.dry_run:
            print("    " + shlex.join(job.command(parent=parent)), flush=True)
    print("Idle selected GPUs: " + str([row["index"] for row in inventory if row["idle"] and row["index"] in selected]), flush=True)
    if args.dry_run:
        return 0
    if shared:print(f'Explicitly shared GPUs: {list(shared)}; require at least20GB free; one cohort job per GPU.',flush=True)
    if not selected or (not args.wait and not any(gpu_available(row,shared) and row["index"] in selected for row in inventory)):
        raise RuntimeError("No selected GPU is idle; nothing started. Use --wait to queue.")
    if output.exists() and not args.resume:
        raise RuntimeError(f"{output} already exists; use --resume with matching options or a new --run-name")
    if args.resume:
        path = output / "launch_plan.json"
        if not path.exists():
            raise RuntimeError("--resume requires an existing launch_plan.json")
        check_resume_plan(json.loads(path.read_text()), plan)
    if args.background:
        return start_background(args, output, argv, script_path)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2"),
           "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "2"),
           "TORCHINDUCTOR_COMPILE_THREADS": os.environ.get("TORCHINDUCTOR_COMPILE_THREADS", "2")}
    with file_lock(output / ".launch.lock", blocking=False):
        write_json(output / "launch_plan.json", plan)
        (data_preparer or prepare_data)(jobs, output, env)
        run_jobs(args, jobs, output, selected, env)
    return 0


