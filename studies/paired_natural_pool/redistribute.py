"""Lend GPUs released by small scales to the original mining workers."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cot_navigation.experiments.scheduler import file_lock
from cot_navigation.runtime.launch import idle_gpus


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--donor-run", type=Path, required=True)
    a = p.parse_args()
    os.chdir(ROOT)
    work = ROOT / "outputs/data_preparation" / a.name
    config = ROOT / "configs/generated" / a.name / "dfs_state.yaml"
    processes = json.loads((work / "processes.json").read_text())
    original = {x["scale"]: x for x in processes}
    helpers = {}
    with file_lock(work / ".redistribute.lock", blocking=False):
        try:
            while True:
                for gpu, (proc, scale) in list(helpers.items()):
                    status = proc.poll()
                    if status is not None:
                        print(f"GPU {gpu} done assisting scale {scale}, exit {status}", flush=True)
                        if status:
                            raise RuntimeError(f"helper failed on GPU {gpu}")
                        del helpers[gpu]
                states = {i: json.loads((work/f"scale{i}/status.json").read_text()) for i in original}
                if all(states[i]["complete"] for i in (4, 5)):
                    break
                free = {x["index"] for x in idle_gpus() if x["idle"]}
                for i in (0, 1, 2, 3, 4, 5):
                    gpu = original[i]["gpu"]
                    if not states[i]["complete"] or gpu not in free or gpu in helpers:
                        continue
                    choices = {}
                    for scale in (4, 5):
                        s = states[scale]
                        if s.get("phase") != "mining" or s.get("complete"):
                            continue
                        total = s["total_chunks"]
                        present = sum(1 for _ in (work/f"scale{scale}/parts").glob("*.json.gz"))
                        outstanding = total-present
                        if outstanding <= 8:
                            continue
                        per_chunk = s["elapsed_seconds"]/max(s["chunks"], 1)
                        assigned = 1 + sum(k == scale for _, k in helpers.values())
                        choices[scale] = outstanding*per_chunk/(assigned+1)
                    if not choices:
                        break
                    scale = max(choices, key=choices.get)
                    command = [sys.executable,"-u",str(Path(__file__).with_name("run.py")),
                               "--name",a.name,"--donor-run",str(a.donor_run),
                               "--config",str(config),"--worker",str(scale),"--assist"]
                    env = {**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),
                           "OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2",
                           "TORCHINDUCTOR_COMPILE_THREADS":"2"}
                    with (work/f"assist_gpu{gpu}_scale{scale}.log").open("a") as log:
                        proc = subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
                    helpers[gpu] = proc, scale
                    print(f"GPU {gpu} assisting scale {scale}, PID {proc.pid}", flush=True)
                if not helpers:
                    for scale in (4, 5):
                        if not states[scale]["complete"] and not Path(f'/proc/{original[scale]["pid"]}').exists():
                            raise RuntimeError(f"original worker for scale {scale} exited before completing")
                time.sleep(10)
            for proc, _ in helpers.values():
                if proc.wait():
                    raise RuntimeError("helper failed")
            print("Both large scales complete", flush=True)
        finally:
            for proc, _ in helpers.values():
                if proc.poll() is None:
                    proc.terminate()


if __name__ == "__main__":
    main()
