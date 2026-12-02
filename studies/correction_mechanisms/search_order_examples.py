"""Small, frozen natural-search examples for an order-only visualization."""
import argparse
import json
from pathlib import Path
from edge_mixture_study import ROOT,SOURCE,read,ContextStore,Tokenizer,load_config,atomic_json,sha_file


def actions(row,tok,src):
    trace=row['trace'];bar=tok.id('|');stack=[src];result=[]
    for rec in row['audit']['events']:
        seq=trace[rec['start']:rec['end']-1];bars=[i for i,x in enumerate(seq) if x==bar]
        if len(bars)!=3:break
        action=seq[bars[2]+1:];before=stack[-1] if stack else None
        op=action[0] if action else None
        if rec['cancel']:
            kind='MISTAKE';dest=before
        elif not rec['action_legal']:
            kind='INVALID';dest=(action[1]-tok.node_lo if len(action)>1 and tok.node_lo<=action[1]<tok.node_lo+tok.n_node_tokens else None)
        elif op==tok.id('<PUSH>'):
            kind='PUSH';dest=action[1]-tok.node_lo;stack.append(dest)
        elif op==tok.id('<POP>'):
            kind='POP';stack.pop();dest=stack[-1] if stack else None
        else:
            kind='FOUND' if op==tok.id('<FOUND>') else 'EXHAUST';dest=before
        result.append(dict(kind=kind,src=before,dst=dest,stack=list(stack),record=rec['record'],bad=rec['bad']))
        if kind in ['INVALID','FOUND','EXHAUST']:break
    first=row['audit']['first']
    return dict(actions=result,first_error=dict(record=first['record'],kind=first['kind']) if first else None,
                trace_valid=row['audit']['trace_valid'],recorded=len(row['audit']['events']),
                partial=row['audit']['trailing_partial'],unscored_suffix=row['audit']['unscored_suffix_tokens'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    plan=json.loads((SOURCE/'plan.json').read_text());task=plan['tasks']['n32'];store=ContextStore(ROOT/task['root'])
    tok=Tokenizer.from_config(load_config([Path(plan['models'][0]['run'])/'resolved_config.yaml']))
    sources={};models={}
    for m in plan['models']:
        path=SOURCE/'results'/f"{m['id']}__n32.json.gz";d=read(path);assert d['complete']
        models[m['id']]={r['query_id']:r for r in d['rows']};sources[path.name]=sha_file(path)
    selected=[]
    # Deterministic illustrative examples, not used to estimate model quality:
    # first frozen query per label where seed0's 6-layer base/30% both execute a
    # valid complete trace, with different legal PUSH sequences and >=5 pushes.
    for label in [1,0]:
        for q in task['queries']:
            r=models['dfs_state_l6_p0_s0'][q]
            if r['label']!=label:continue
            nodes=store.node_vocab_ids(q,tok);src=nodes[int(store.arrays['s_topo'][q])]-tok.node_lo
            adj=store.adj(q);seen={int(store.arrays['s_topo'][q])};todo=list(seen)
            while todo:
                for v in adj[todo.pop()]:
                    if v not in seen:seen.add(v);todo.append(v)
            if not 6<=len(seen)<=18:continue
            a=actions(r,tok,src);b=actions(models['dfs_state_l6_p30_s0'][q],tok,src)
            aa=[x['dst'] for x in a['actions'] if x['kind']=='PUSH'];bb=[x['dst'] for x in b['actions'] if x['kind']=='PUSH']
            if not(a['trace_valid'] and b['trace_valid'] and aa!=bb and min(len(aa),len(bb))>=5):continue
            selected.append((q,seen));break
        else:raise RuntimeError(f'No illustrative query for label={label}')
    examples=[]
    for q,seen in selected:
        nodes=[int(n-tok.node_lo) for n in store.node_vocab_ids(q,tok)]
        src=nodes[int(store.arrays['s_topo'][q])];dst=nodes[int(store.arrays['t_topo'][q])]
        edges=[[nodes[int(u)],nodes[int(v)]] for u,v in zip(store.arrays['edge_src'][q],store.arrays['edge_dst'][q])]
        results=[]
        for m in plan['models']:
            results.append(dict(layers=m['layers'],rate=m['error_rate'],seed=m['seed'],**actions(models[m['id']][q],tok,src)))
        examples.append(dict(query=q,label=models[plan['models'][0]['id']][q]['label'],src=src,dst=dst,
                             nodes=nodes,edges=edges,shown=sorted({nodes[v] for v in seen}|{dst}),models=results))
    atomic_json(ROOT/args.output,dict(examples=examples,sources=sources,source_plan_sha256=sha_file(SOURCE/'plan.json'),
        selection='First frozen n32 query per label, seed0 l6 baseline and p30 both trace-valid, different PUSH orders, min5 pushes, source-reachable subgraph6..18 nodes. Illustrative, not representative quality comparison.'))
    print([(e['query'],e['label'],len(e['shown'])) for e in examples])


if __name__=='__main__':main()
