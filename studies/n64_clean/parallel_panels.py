"""Split frozen panels between independent evaluators on one assigned GPU."""

import argparse
import fcntl
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ENTRY = Path(__file__).with_name("evaluate.py")
ROOT = ENTRY.resolve().parents[2]
BASE = ROOT / "outputs/dfs_n64_extend_20261124"
STUDY = BASE / "panel_parallel"
TEST_PANELS = [
    "hard_n48",
    "simple_n48",
    "hard_n64",
    "simple_n64",
    "hard_n100",
    "simple_n100",
]


def read(path):
    return json.loads(path.read_text())


def publish(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def share_log(trainer, folder):
    trainer.tracker.path = folder / "metrics.jsonl"
    log = trainer.tracker.log

    def locked(*args, **kwargs):
        with (folder / ".metrics.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            return log(*args, **kwargs)

    trainer.tracker.log = locked


def groups(job, panels, workers=2):
    historical = BASE / "evaluations" / job / "step_00300000"

    def cost(name):
        receipt = historical / f"receipt_{name}.json"
        if receipt.exists():
            return max(1.0, read(receipt)["seconds"])
        return float(name.rsplit("_n", 1)[-1])

    bins = [[] for _ in range(workers)]
    costs = [0.0] * workers
    for weight, name in sorted([(cost(n), n) for n in panels], reverse=True):
        lane = min(range(workers), key=costs.__getitem__)
        bins[lane].append(name)
        costs[lane] += weight
    return bins


def panels_for(step):
    plan = read(BASE / "evaluation_plan.json")
    return [
        p["name"]
        for p in plan["panels"]
        if p["kind"] == "basic" or step in plan["structure_global_steps"]
    ]


def capacity():
    # Large frozen graph archives can use much more host RAM than GPU memory.
    mem = dict(
        (l.split(":")[0], int(l.split()[1]) * 1024)
        for l in Path("/proc/meminfo").read_text().splitlines()
        if l.startswith("MemAvailable:")
    )
    free = mem["MemAvailable"]
    limit = Path("/sys/fs/cgroup/memory.max")
    if limit.exists() and limit.read_text().strip() != "max":
        free = min(
            free,
            int(limit.read_text()) - int(limit.with_name("memory.current").read_text()),
        )
    return free


def run_workers(job, step, panels, workers, folder=None):
    tasks = groups(job, panels, workers) if workers > 1 else [panels]
    children = []
    start = time.monotonic()
    # Keep the queue's restart lock alive until the last GPU worker exits.
    locks = []
    for fd in Path("/proc/self/fd").iterdir():
        target = fd.resolve()
        if BASE in target.parents and target.suffix == ".lock":
            locks.append(int(fd.name))
    caches = [{} for _ in tasks]
    for lane in range(1, len(tasks)):
        for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
            if key not in os.environ:
                continue
            src = Path(os.environ[key])
            dest = src.with_name(src.name + f"-panel-lane{lane}")
            if not dest.exists() and src.is_dir():
                with tempfile.TemporaryDirectory(dir=src.parent) as tmp:
                    copy = Path(tmp) / "cache"
                    shutil.copytree(
                        src, copy, ignore=shutil.ignore_patterns("locks", "*.tmp")
                    )
                    copy.rename(dest)
            caches[lane][key] = str(dest)
    try:
        for lane, names in enumerate(tasks):
            if not names:
                continue
            env = dict(
                os.environ, COT_PANEL_WORKER=str(lane), COT_PANEL_NAMES=",".join(names)
            )
            env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
            env.update(caches[lane])
            if folder is not None:
                env["COT_PANEL_DEST"] = str(folder)
            p = subprocess.Popen(
                [
                    sys.executable,
                    str(ENTRY),
                    "--job",
                    job,
                    "--step",
                    str(step),
                    "--gpu",
                    "0",
                ],
                env=env,
                pass_fds=tuple(locks),
            )
            children.append(p)
        for p in children:
            if p.wait() != 0:
                raise RuntimeError(f"evaluation worker {p.pid} failed")
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            p.wait()
    return time.monotonic() - start


def bench(benchmark):
    if benchmark == "verify_node_L5_120k":
        job = "hard/dfs_nodes/L5/s0/small"
        step = 120000
        panels = panels_for(step)
        folder = STUDY / "serial_reference_L5_120k"
        matched = {}
        run_workers(job, step, panels, 1, folder)
        canonical = BASE / "evaluations" / job / f"step_{step:08d}"
        for name in panels:
            receipt = f"receipt_{name}.json"
            matched[name] = (
                read(folder / receipt)["predictions_sha256"]
                == read(canonical / receipt)["predictions_sha256"]
            )
        publish(
            STUDY / f"{benchmark}.json",
            {
                "job": job,
                "step": step,
                "matched": matched,
                "serial_reference": str(folder),
            },
        )
        return
    four = benchmark.endswith("_L5_four")
    control = benchmark.endswith("_L5_control")
    saturation = benchmark.endswith("_L5_saturation")
    reverse = benchmark.endswith("_full_reverse")
    protocol = benchmark.split("_full_reverse")[0].split("_L5_")[0]
    depth = "L5" if saturation or four or control else "L4"
    job = f"hard/{protocol}/{depth}/s0/small"
    result = {}
    panels = (
        [
            p["name"]
            for p in read(BASE / "evaluation_plan.json")["panels"]
            if p["kind"] == "basic"
        ]
        if reverse or four or control
        else TEST_PANELS
    )
    if saturation and protocol == "dfs_state":
        panels = [
            f"{family}_n{n}" for n in (16, 24, 48) for family in ("hard", "simple")
        ]
    # Same GPU, same checkpoint, same panel order inside each worker.
    # All predictions stay in temporary benchmark folders, separate from canonical results.
    with tempfile.TemporaryDirectory(prefix=protocol + "-", dir=STUDY) as tmp:
        modes = (
            ("double", "triple", "single")
            if saturation
            else (("double", "single") if reverse else ("single", "double"))
        )
        if four:
            modes = ("quad", "triple")
        if control:
            modes = ("single",)
        for mode in modes:
            folder = Path(tmp) / mode
            seconds = run_workers(
                job,
                300000,
                panels,
                {"single": 1, "double": 2, "triple": 3, "quad": 4}[mode],
                folder,
            )
            receipts = {n: read(folder / f"receipt_{n}.json") for n in panels}
            result[mode] = dict(
                seconds=seconds,
                queries_s=len(panels) * 1024 / seconds,
                hashes={n: r["predictions_sha256"] for n, r in receipts.items()},
                panel_seconds={n: r["seconds"] for n, r in receipts.items()},
            )
            print("PARALLEL_BENCH", protocol, mode, seconds, flush=True)
        baseline = "triple" if four else "single"
        result["identical"] = all(
            result[m]["hashes"] == result[baseline]["hashes"] for m in modes
        )
        ref = BASE / "evaluations" / job / "step_00300000"
        result["archive_matches"] = sum(
            read(ref / f"receipt_{n}.json")["predictions_sha256"]
            == result[baseline]["hashes"][n]
            for n in panels
        )
        result["job"] = job
        result["step"] = 300000
        result["panels"] = panels
        result["host"] = os.uname().nodename
        if not control:
            result["speedup"] = (
                result[baseline]["seconds"]
                / result["quad" if four else "double"]["seconds"]
            )
        publish(STUDY / f"{benchmark}.json", result)


def dispatch(original):
    if (
        os.getenv("COT_PANEL_WORKER") is not None
        or Path(os.getenv("COT_N64_EVAL_OUTPUT", "/")).resolve() != BASE
    ):
        return original()
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--job")
    parser.add_argument("--step", type=int)
    parser.add_argument("--panel")
    args, _ = parser.parse_known_args()
    if args.panel or not args.job:
        return original()
    h = os.uname().nodename
    for protocol, host in (
        read(STUDY / "benchmark_hosts.json").items()
        if (STUDY / "benchmark_hosts.json").exists()
        else []
    ):
        if (
            host not in ("*", h, f"{h}/{os.getenv('CUDA_VISIBLE_DEVICES')}")
            or (STUDY / f"{protocol}.json").exists()
        ):
            continue
        with (STUDY / f"{protocol}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (
                not (STUDY / f"{protocol}.json").exists()
                and not (STUDY / f"{protocol}.error.json").exists()
                and capacity() > 64 * 1024**3
            ):
                print(
                    "BENCH_START",
                    protocol,
                    os.environ.get("CUDA_VISIBLE_DEVICES"),
                    flush=True,
                )
                try:
                    bench(protocol)
                except Exception as exc:
                    publish(STUDY / f"{protocol}.error.json", {"error": repr(exc)})
                    print("BENCH_ERROR", repr(exc), flush=True)
    policy = STUDY / "policy.json"
    family, protocol, depth, seed, pool = args.job.split("/")
    if not policy.is_file():
        return original()
    rules = read(policy)
    if [h, protocol, depth] in rules.get("serial_only", []):
        return original()
    if shutil.disk_usage("/dev/shm").free < rules.get("min_free_shm_gib", 4) * 1024**3:
        return original()
    if [protocol, depth, pool] not in rules["enabled"] or capacity() < rules[
        "min_free_host_gib"
    ] * 1024**3:
        return original()
    names = panels_for(args.step)
    target = BASE / "evaluations" / args.job / f"step_{args.step:08d}"
    if sum(not (target / f"receipt_{n}.json").exists() for n in names) < 2:
        return original()
    for slot in range(rules["concurrent_checkpoints_per_host"]):
        with (STUDY / f"parallel.{h}.{slot}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            workers = (
                3
                if [protocol, depth, pool] in rules.get("three_workers", [])
                and [h, protocol] not in rules.get("two_worker_only", [])
                and capacity() >= rules.get("three_worker_host_gib", 128) * 1024**3
                else 2
            )
            if [protocol, depth, pool] in rules.get(
                "four_workers", []
            ) and capacity() >= 160 * 1024**3:
                workers = 4
            print("PANEL_PARALLEL_START", args.job, args.step, workers, flush=True)
            try:
                elapsed = run_workers(args.job, args.step, names, workers)
            except (RuntimeError, OSError) as exc:
                # All children have exited. The serial evaluator validates and reuses receipts.
                print("PANEL_PARALLEL_SERIAL_RETRY", repr(exc), flush=True)
                return original()
            assert all((target / f"receipt_{n}.json").is_file() for n in names)
            publish(
                target / "parallel_timing.json",
                dict(seconds=elapsed, workers=workers, panels=len(names)),
            )
            return
    return original()
