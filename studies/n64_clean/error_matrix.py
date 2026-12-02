"""CPU-only first-event analysis of frozen DFS predictions."""
import argparse
import collections
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np

ROOT = Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
OUT = ROOT/'outputs/dfs_n64_short300k_20261122'
DEST = OUT/'error_matrix_v1'
# These are observable deviations. A candidate mismatch alone does not identify a mechanism.
GROUPS = {
    'non_edge':'local_rule', 'non_node_token':'local_rule', 'malformed_action':'local_rule',
    'push_not_first_candidate':'local_rule', 'wrong_start':'query_start',
    'frontier_mismatch':'state_record', 'visited_mismatch':'state_record',
    'repeated_node':'state_record', 'skipped_unexplored_branch':'branch_order',
    'candidate_mismatch':'candidate_set', 'wrong_action':'action_selection',
    'early_stop':'termination', 'goal_stop_error':'termination',
    'continued_after_exhaustion':'termination', 'terminal_inconsistent':'termination',
    'unfinished_record':'incomplete_record', 'budget_termination':'budget',
    'legal':'legal', 'unknown':'unknown'}
META = ['sample_id','graph_id','label','shortest_hops','dfs_steps','dfs_max_stack',
        'dfs_branch_records','reach_count','longest_path','merge_excess_edges']
def atomic_npz(path,**columns):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as stream: np.savez_compressed(stream,**columns)
    tmp.replace(path)
def panel_meta(panel):
    cols=collections.defaultdict(list)
    folder=Path(panel['root'])/'test'
    for shard in sorted(folder.glob('shard-*.npz')):
        with np.load(shard) as data:
            for k in META: cols[k].extend(data[k])
            diameters={}
            for gid,src,dst in zip(data['graph_id'],data['edge_src'],data['edge_dst']):
                if gid not in diameters:
                    n=panel['n'];d=np.full((n,n),n+1);np.fill_diagonal(d,0);d[src,dst]=1
                    for i in range(n):d=np.minimum(d,d[:,i,None]+d[None,i,:])
                    diameters[gid]=int(d[d<=n].max())
                cols['max_finite_directed_distance'].append(diameters[gid])
    assert len(set(cols['sample_id']))==1024 and len(set(cols['graph_id']))==128
    atomic_npz(DEST/(panel['name']+'.npz'),**cols)
    return {int(q):(int(g),int(y),int(h)) for q,g,y,h in zip(*[cols[k] for k in ['sample_id','graph_id','label','shortest_hops']])}
def process(receipt,panel,meta,target):
    rec=json.loads(receipt.read_text());report=Path(rec['report']);folder=report.parent
    fname='predictions_'+report.stem.removeprefix('free_')+'.jsonl'
    columns=collections.defaultdict(list);sha=hashlib.sha256()
    with (folder/fname).open('rb') as stream:
        for line in stream:
            sha.update(line);r=json.loads(line);prefix,num=r['query_uid'].rsplit(':',1);q=int(num)
            assert prefix==f"{panel['family']}:n{panel['n']}" and meta[q]==(r['graph_id'],r['label'],r['shortest_hops'])
            err=r['first_error'] or {};kind=err.get('kind') or ('legal' if r['semantic_valid'] else 'unknown')
            end=len(r['trace_tokens']);pos=err.get('token_index0');step=err.get('search_step0')
            assert pos is None or 0<=pos<=end
            vals=dict(sample_id=q,kind=kind,group=GROUPS.get(kind,'unmapped'),token_index0=-1 if pos is None else pos,
                      step0=-1 if step is None else step,trace_length=end,at_end=pos==end,answer_correct=bool(r['correct']),
                      budget_terminated=r['budget_terminated'],reference_exceeded=r['reference_budget_exceeded'],
                      reference_body_length=r['reference_full_body_tokens'])
            for k,v in vals.items():columns[k].append(v)
    assert sha.hexdigest()==rec['predictions_sha256'] and len(set(columns['sample_id']))==len(columns['sample_id'])==1024
    # Decision positions are 1-based and include the end decision after the last emitted token.
    # Unknown events without a location do not enter the risk set.
    stop=[p+1 if p>=0 else n+1 if k=='legal' else 0 for p,n,k in zip(columns['token_index0'],columns['trace_length'],columns['kind'])]
    hist=np.bincount(stop);risk=np.cumsum(hist[::-1])[::-1];risk[0]=0
    columns['risk_set_by_position1']=risk
    target.parent.mkdir(parents=True,exist_ok=True);atomic_npz(target,**columns)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--watch',action='store_true');ap.add_argument('--example',action='store_true');a=ap.parse_args()
    DEST.mkdir(exist_ok=True);lock=(DEST/'analysis.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=json.loads((OUT/'evaluation_plan.json').read_text());panels={p['name']:p for p in plan['panels']}
    metadata={k:panel_meta(p) for k,p in panels.items()}
    while True:
        n=0
        for receipt in (OUT/'evaluations').glob('*/*/*/*/*/step_*/receipt_*.json'):
            k=receipt.stem.removeprefix('receipt_');target=DEST/receipt.parent.relative_to(OUT/'evaluations')/(k+'.npz')
            if a.example and ('hard/dfs_' not in str(target) or '/L6/s0/large/step_00300000/hard_n64.npz' not in str(target)):continue
            if not target.exists() or target.stat().st_mtime_ns<receipt.stat().st_mtime_ns:process(receipt,panels[k],metadata[k],target)
            n+=1
        print('audited',n,flush=True)
        if not a.watch or n==13056:break
        if all(not any(json.loads((OUT/f'test_queue_host{h}/status.json').read_text())[k] for k in ('pending','running')) for h in (0,1)):
            if n<13056:print('queues ended: incomplete coverage',n,flush=True)
            break
        time.sleep(180)
if __name__=='__main__':main()
