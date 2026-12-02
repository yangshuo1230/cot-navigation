"""Distribute a frozen recovery cohort across GPUs and publish one report."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import run as recovery

TASKS = ["n32", "n64", "main", "deep", "hard"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    args.cohort, args.out = args.cohort.resolve(), args.out.resolve()
    if args.worker:
        recovery.summarize = lambda *_: None
        recovery.run(SimpleNamespace(cohort=args.cohort, out=args.out, tasks=TASKS))
        return

    manifest = json.loads(args.cohort.read_text())
    models = sorted(manifest["models"],
                    key=lambda m: (-m["layers"], m["seed"], m["error_rate"]))
    if len(set(args.gpus)) != len(args.gpus) or len(args.gpus) > len(models):
        raise ValueError("use distinct GPUs and at least one model per GPU")
    work = args.out / "parallel"
    work.mkdir(parents=True, exist_ok=True)
    children = []
    try:
        for i, gpu in enumerate(args.gpus):
            shard = work / f"gpu{gpu}.json"
            subset = models[i::len(args.gpus)]
            shard.write_text(json.dumps({**manifest, "models": subset}, indent=2))
            command = [sys.executable, "-u", __file__, "--worker",
                       "--cohort", str(shard), "--out", str(args.out)]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "2",
                   "TORCHINDUCTOR_COMPILE_THREADS": "2", "WANDB_MODE": "disabled"}
            with (work / f"gpu{gpu}.log").open("a") as log:
                proc = subprocess.Popen(command, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
            children.append(proc)
            print(f"GPU {gpu}: PID {proc.pid}, models {[m['id'] for m in subset]}", flush=True)
        codes = [p.wait() for p in children]
        if any(codes):
            raise RuntimeError(f"worker exit codes: {codes}; see {work}")
        results = [json.loads((args.out / f"{m['id']}__{t}.json").read_text())
                   for m in models for t in TASKS]
        recovery.summarize(results, args.out)
        print(f"Completed {len(results)} combinations", flush=True)
    finally:
        for proc in children:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)


if __name__ == "__main__":
    main()
