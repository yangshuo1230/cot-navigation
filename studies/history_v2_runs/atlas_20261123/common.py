"""Shared frozen checkpoint, graph panel and graph-paired reporting."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

SUITE=Path.cwd()/"studies/rasp_probe_suite"
sys.path.insert(0,str(SUITE))
from supplement import load,corpus,Trace,annotate
from parent_rank import fit


def read(path):
    return json.loads(path.read_text())


def save(path,value):
    path=Path(path)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,allow_nan=False))
    tmp.replace(path)


def panels(proto,seed):
    cfg,tok,m,prior=load(proto,seed)
    cp=Path(read(prior/"loaded.json")["run"])/"checkpoints/step_01000000.pt"
    digest=hashlib.sha256(cp.read_bytes()).hexdigest()
    assert digest==read(prior/"loaded.json")["sha256"]
    used=set()
    groups={}
    for sp,n in (("train",64),("val",24)):
        groups[sp]=list(corpus(cfg,tok,proto,sp,n,used))
        assert [x[0] for x in groups[sp]]==read(prior/f"{sp}_graphs.json")
    excluded=set()
    for suite in ("division_results","multi_formal"):
        for s in (0,1):
            excluded.update(read(SUITE/suite/f"s{s}.json")["graphs"]["test"])
    for family in ("dfs_nodes","dfs_state"):
        excluded.update(x[0] for x in corpus(cfg,tok,family,"test",128,set()))
    old=read(prior/"test_graphs.json")
    groups.update(old=[],confirm=[])
    try:
        for n,row in enumerate(corpus(cfg,tok,proto,"test",513,used)):
            if n<32:
                assert row[0]==old[n]
                groups["old"].append(row)
            elif row[0] not in excluded:
                groups["confirm"].append(row)
                if len(groups["confirm"])==256:break
    except RuntimeError as error:
        if not str(error).startswith("insufficient graphs:"):raise
    assert len(groups["old"])==32 and groups["confirm"]
    gs={s:[r[0] for r in rows] for s,rows in groups.items()}
    assert len(set(sum(gs.values(),[])))==sum(map(len,gs.values()))
    return tok,m,groups,dict(checkpoint=digest,graphs=gs)


def interval(rows,column):
    by=defaultdict(list)
    for r in rows:
        if r.get(column) is not None:
            by[r["g"]].append(r[column])
    if not by:return None
    a=np.array([np.mean(v) for v in by.values()])
    samples=np.random.default_rng(711).choice(a,(3000,len(a))).mean(1)
    return [float(a.mean()),*np.quantile(samples,[.025,.975]).tolist(),len(by)]
