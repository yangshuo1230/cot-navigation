"""Finish ordered controls after existing workers exit, without polling."""
import argparse
import fcntl
import json
import os
import select
import sys
import traceback
from pathlib import Path

import torch
from supplement import node,state,edge,out
from supplement_controls import state_controls,correct_edges

def write(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,allow_nan=False,indent=2))
    tmp.replace(path)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--after",type=int,nargs="*",default=[])
    args=ap.parse_args()
    lock=(out/"finish.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    descriptors=[]
    for pid in args.after:
        try:
            fd=os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        descriptors.append(fd)
    write(out/"launch.json",dict(pid=os.getpid(),after=args.after,state="started"))
    # Block on kernel process-exit notifications, not periodic status checks.
    for fd in descriptors:
        watcher=select.poll();watcher.register(fd,select.POLLIN);watcher.poll();os.close(fd)
    torch.set_num_threads(2)
    done=[]
    with torch.inference_mode():
        for task in ("node","state","state_fields","edge","matched"):
            for seed in (0,1):
                for proto in (("dfs_nodes","dfs_state") if task in ("edge","matched") else ("",)):
                    p=out/f"{task}{proto}_s{seed}.json"
                    result=json.loads(p.read_text()) if p.exists() else None
                    if (result is None or task=="node" and "rank_offset_sweep" not in result or
                        task=="state_fields" and ("remaining_matched_cursor" not in result or result["POP_vs_EXHAUST"].get("status")=="insufficient")):
                        fun={"node":node,"state":state,"state_fields":state_controls,
                             "edge":edge,"matched":correct_edges}[task]
                        result=fun(seed,proto) if proto else fun(seed)
                        write(p,result)
                    if task=="node":
                        assert len(result["panels"]["test"])==62 and len(result["panels"]["new"])==146
                    if task=="state":
                        assert result["interventions"] and result["readouts"]["receiver"]["n"]>0
                    if task=="state_fields":
                        assert all("metrics" in result[k] for k in ("remaining_matched_cursor","POP_vs_EXHAUST","FOUND_vs_PUSH"))
                    if task=="edge":
                        assert result["counts"]["graphs"]==96
                    if task=="matched":
                        errors=json.loads((out/f"edge{proto}_s{seed}.json").read_text())["cases"]
                        assert len(result)<=len(errors) and all(x["correct_q"]<x["bad"] for x in result)
                    done.append(p.name)
                    write(out/"finish_progress.json",done)
    write(out/"VERIFIED.json",{"results":done})

if __name__=="__main__":
    try:
        main()
    except Exception:
        (out/"finish_error.txt").write_text(traceback.format_exc())
        raise
