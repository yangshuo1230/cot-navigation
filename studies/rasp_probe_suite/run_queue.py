"""Single-worker CPU queue on the shared volume. Resume by invoking again."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from verify import fixtures,verify_result

here=Path(__file__).resolve().parent
out=here/"formal"
out.mkdir(exist_ok=True)
lock=(out/"queue.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
fixtures()
for protocol in ("dfs_nodes","dfs_state"):
    verify_result(here/"gate"/protocol)
cohort=Path("outputs/depth_sweep_4096_20261101")
paths=sorted(cohort.glob("*/*/L*/s*/checkpoints/step_01000000.pt"))
assert len(paths)==20 and sum("hard" in p.parts for p in paths)==16
def priority(p):
    family,protocol,depth,seed=p.relative_to(cohort).parts[:4]
    return (family!="hard",{"L9":0,"L3":1,"L6":2,"L12":3}[depth],seed,protocol)
jobs=[]
for cp in sorted(paths,key=priority):
    run=cp.parent.parent
    jobs.append(dict(run=str(run),name="_".join(run.relative_to(cohort).parts),
                     sha256=hashlib.sha256(cp.read_bytes()).hexdigest()))
manifest=dict(jobs=jobs,worker_pid=os.getpid(),code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in here.glob("*.py")})
def save(name,value):
    p=out/name
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(p)
save("manifest.json",manifest)
status={}
for job in jobs:
    name=job["name"]
    folder=out/name
    for attempt in range(1,4):
        path=folder/f"attempt{attempt}"
        if (path/"VERIFIED.json").exists():
            verify_result(path)
            status[name]={"state":"complete","dir":str(path)}
            break
        if (path/"exit.json").exists():
            continue
        path.mkdir(parents=True,exist_ok=True)
        with (path/"worker.log").open("a") as log:
            proc=subprocess.Popen([sys.executable,"-u",str(here/"run.py"),job["run"],str(path)],
                                    stdout=log,stderr=subprocess.STDOUT)
            status[name]=dict(state="running",pid=proc.pid,attempt=attempt,start=time.time(),dir=str(path))
            save("status.json",status)
            code=proc.wait()
        error=None
        if code==0:
            try:
                coverage=verify_result(path)
                assert json.loads((path/"loaded.json").read_text())["sha256"]==job["sha256"]
                (path/"VERIFIED.json").write_text(json.dumps(coverage))
                status[name]["state"]="complete"
            except Exception as exc:
                error=repr(exc)
        (path/"exit.json").write_text(json.dumps(dict(code=code,error=error)))
        if status[name]["state"]=="complete":
            break
    else:
        status[name]={"state":"failed","dir":str(folder)}
    save("status.json",status)
