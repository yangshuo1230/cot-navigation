"""Validate field-level comparisons and fingerprint the inputs needed to replay them."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def tree(root, paths):
    files = sorted(p for p in set(paths) if p.is_file() and '__pycache__' not in p.parts)
    return digest({p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('--legacy',type=Path,required=True)
    p.add_argument('--rl',type=Path,required=True)
    a=p.parse_args()
    folder=a.results
    candidate=Path(__file__).resolve().parents[1]
    def read(name):
        return json.loads((folder/name).read_text())
    protocols=('dfs_nodes','dfs_state','dfs_nodes_backtrack','bfs_nodes','bfs_nodes_expand','bfs_state')
    panels={}
    for name in protocols:
        first=read('n80/'+name+'.json')
        second=read('n80_repeat/'+name+'.json')
        first.setdefault('max_new_tokens',0)
        assert first==second and second['equal'] and len(second['sample_ids'])==12,name
        panels[name]=second
    assert len({tuple(p['sample_ids']) for p in panels.values()})==1
    frontier={}
    for mode in ('implicit','explicit'):
        for step in ('00000','50000'):
            key=f'{mode}_{step}'
            report=read('frontier/'+key+'.json')
            report.setdefault('cached',False)
            report.setdefault('precision','fp32')
            assert report['equal'] and report['archive']['rows']==24
            frontier[key]=report
    objective=read('grpo_objective.json')
    assert len(objective)==4 and objective==read('grpo_repeat.json')
    precision={s:read('precision/'+s+'.json') for s in ('fp32_cached','bf16_full','bf16_cached')}
    assert all(x['equal'] for x in precision.values())
    batch=read('precision/historical_batches_candidate.json')
    assert batch==read('precision/historical_batches_legacy.json')
    checks=read('training.json')
    assert checks['equal']
    budget=read('budget_one.json')
    assert budget['equal'] and budget['reached_limit']==len(budget['sample_ids'])
    regression=(folder/'regression.log').read_text().strip().splitlines()[-1]
    assert ' passed' in regression and 'failed' not in regression
    candidate_sources=[*candidate.glob('src/**/*.py'),*candidate.glob('configs/**/*.yaml'),
                       *candidate.glob('tests/*.py'),*candidate.glob('checks/*.py'),*candidate.glob('checks/*.sh'),
                       candidate/'pyproject.toml',candidate/'uv.lock',candidate/'nav.py']
    def base(path):
        return subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
    evidence=dict(panels=panels, frontier=frontier, training=checks, objective=objective,
                  precision=precision, batch=batch, budget=budget)
    report=dict(scientific_evidence_sha256=digest(evidence),regression=regression,
                legacy_commit=base(a.legacy),rl_commit=base(a.rl),candidate_sources_sha256=tree(candidate,candidate_sources),
                old_core_sources_sha256=tree(a.legacy,[*a.legacy.glob('src/cot_navigation/**/*.py'),a.legacy/'tests/test_train.py']),
                old_rl_sources_sha256=tree(a.rl,[*a.rl.glob('src/cot_navigation/**/*.py'),*a.rl.glob('studies/dfs_rl_coldstart/*.py')]),
                runtime=dict(python=platform.python_version(), platform=platform.platform(),cuda_devices_used=0,
                             packages={k:version(k) for k in ('torch','numpy','pytest','PyYAML')}),
                training=checks['comparisons'],n80=dict(protocols=len(panels),distinct_queries=12,
                model_query_pairs=sum(len(v['sample_ids']) for v in panels.values()),
                generated_tokens=sum(v['generated_tokens'] for v in panels.values()),repeats=2),
                frontier=dict(new_vs_old=sum(len(v['sample_ids']) for v in frontier.values()),
                archive_matches=sum(v['archive']['matched'] for v in frontier.values()),
                per_arm={k:v['archive']['matched'] for k,v in frontier.items()}),
                batch_followup=dict(rows=sum(b['rows'] for b in batch['batches']),
                different_from_archive=sum(bool(x['differences']) for b in batch['batches'] for x in b['differences_or_targets']),
                answer_different=sum('answer' in x['differences'] for b in batch['batches'] for x in b['differences_or_targets'])),
                historical_archive_fully_reproduced=all(v['archive']['matched']==v['archive']['rows'] for v in frontier.values()))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
